"""Keep a Mob's own frame with its points while an animation moves the points.

``ApplyMatrix``, ``Homotopy`` and the like write the points of a Mob's geometry
directly. Its :attr:`~algan.animatable_base.mob.Mob.location` and
:attr:`~algan.animatable_base.mob.Mob.basis` are rows of their own, and stayed
where they were: the next ``rotate`` or ``scale`` worked about the place the Mob
had started from, ``move_to`` missed by as far as it had come, ``get_center``
measured a box reaching back there -- and a flat shape, which is drawn on the
plane its frame gives, was drawn flattened onto the plane it had left.

The frame goes where the affine map nearest to what happened to the points takes
it (:class:`CircuitFrame` for a Bezier circuit, on every frame of the animation;
:func:`carrying_pivots` for the Mobs above one, which only have a pivot to
carry). For a matrix, a translation or a rotation that is the map itself. A
function's own value at the pivot would not do, since it need not have one
(``points / points.norm()`` for a Mob centred on the origin).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from algan.animatable_base.mob import Mob
from algan.errors import UnsupportedFeatureWarning
from algan.mobs.nonplanar_circuit import PLANARITY_TOLERANCE, bent_stroke_plan

#: A pivot is moved, and an orientation changed, when it differs by more than
#: this. Rounding in points that came back to where they were stays under it.
_TOLERANCE = 1e-5

#: Below this ratio of its extents a shape counts as a line, which has no plane
#: of its own to follow.
_COLLINEAR = 1e-4


#: How far from flat, as a fraction of its size, a shape has to be bent for
#: drawing it flat to be worth a warning.
_VISIBLE_BEND = 0.02


def _dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def _length(a):
    return a.norm(p=2, dim=-1, keepdim=True)


def _turned(vector, start, end):
    """``vector`` turned as the shortest turn from unit ``start`` to unit ``end`` does."""
    cosine = _dot(start, end)
    axis = torch.linalg.cross(start, end, dim=-1)
    turned = (
        vector * cosine
        + torch.linalg.cross(axis, vector, dim=-1)
        + axis * _dot(axis, vector) / (1 + cosine).clamp_min(1e-6)
    )
    # Straight back: every half turn about an axis across ``start`` is shortest,
    # and the one that keeps the plane of a shape is about its normal, which
    # negates everything in the plane.
    return torch.where(cosine < -1 + 1e-6, -vector, turned)


class CircuitFrame:
    """Where the frame of each member of a circuit sits among its points.

    Measured once, before an animation moves the points. :meth:`follow` then
    gives the frame that sits the same way among moved ones.
    """

    def __init__(self, member_of, sizes, coordinates, inverse, axis, pivot, basis):
        self.member_of = member_of
        self.sizes = sizes
        #: Each point about its member's mean, along the two in-plane rows.
        self.coordinates = coordinates
        self.inverse = inverse
        #: The direction a collinear member runs in, in the same coordinates,
        #: and which members are collinear.
        self.axis, self.collinear = axis
        self.pivot = pivot
        self.basis = basis

    @classmethod
    def of(cls, circuit: Mob) -> CircuitFrame | None:
        """Measure ``circuit``, or None where its frame does not say how it lies."""
        owner = circuit.control_points
        points = owner.location.as_subclass(torch.Tensor)
        location = circuit.location.as_subclass(torch.Tensor)
        basis = circuit.basis.as_subclass(torch.Tensor)
        members, count = location.shape[-2], points.shape[-2]
        sizes = owner.parent_batch_sizes
        if members == 1:
            sizes = torch.tensor([count])
        if (
            sizes is None
            or sizes.numel() != members
            or basis.shape[-2] != members
            or int(sizes.sum()) != count
            or bool((sizes == 0).any())
        ):
            return None
        rows = basis.reshape(*basis.shape[:-1], 3, 3)
        if bool((_length(rows) < 1e-9).any()):
            # Scaled to nothing: the points no longer say where they sit.
            return None
        sizes = sizes.to(points.device)
        member_of = torch.arange(members, device=points.device).repeat_interleave(sizes)
        frame = cls(
            member_of, sizes.view(1, -1, 1), None, None, (None, None), None, basis
        )
        mean = frame._sum(points) / frame.sizes
        about = points - mean[:, member_of]
        inplane = rows[..., :2, :]
        scale = inplane.square().sum(-1)
        frame.coordinates = (inplane[:, member_of] @ about.unsqueeze(-1)).squeeze(
            -1
        ) / scale[:, member_of]
        moments = frame._sum(
            (frame.coordinates.unsqueeze(-1) * frame.coordinates.unsqueeze(-2)).flatten(
                -2
            )
        ).unflatten(-1, (2, 2))
        values, vectors = torch.linalg.eigh(moments)
        frame.axis = vectors[..., 1]
        frame.collinear = values[..., :1] <= _COLLINEAR**2 * values[..., 1:]
        frame.inverse = torch.linalg.pinv(moments, rtol=_COLLINEAR**2, hermitian=True)
        offset = location - mean
        normal = torch.linalg.cross(rows[..., 0, :], rows[..., 1, :], dim=-1)
        normal = normal / _length(normal)
        frame.pivot = torch.cat(
            (
                (inplane @ offset.unsqueeze(-1)).squeeze(-1) / scale,
                _dot(offset, normal),
            ),
            -1,
        )
        return frame

    def _sum(self, values):
        """Each member's total of ``values``, one row of which belongs to each point."""
        shape = (*values.shape[:-2], self.sizes.shape[-2], values.shape[-1])
        return values.new_zeros(shape).index_add(-2, self.member_of, values)

    def follow(self, points):
        """The members' ``(location, basis)`` once their points are ``points``."""
        location, basis, _, _ = self._fit(points)
        return location, basis

    def _fit(self, points):
        points = points.as_subclass(torch.Tensor)
        mean = self._sum(points) / self.sizes
        about = points - mean[:, self.member_of]
        moved = self._sum(
            (self.coordinates.unsqueeze(-1) * about.unsqueeze(-2)).flatten(-2)
        ).unflatten(-1, (2, 3))
        rows = self.basis.reshape(*self.basis.shape[:-1], 3, 3)
        inplane = rows[..., :2, :]
        images = self._complete(self.inverse @ moved, inplane)

        right, up = images.unbind(-2)
        lengths = _length(images)
        across = torch.linalg.cross(right, up, dim=-1)
        # Squeezed to a line or a point: nothing says which way it faces.
        lost = _length(across) <= 1e-6 * (
            lengths[..., 0, :] * lengths[..., 1, :]
        ).clamp_min(1e-18)
        normal = across / _length(across).clamp_min(1e-30)
        first = torch.linalg.cross(rows[..., 0, :], rows[..., 1, :], dim=-1)
        first = first / _length(first)
        normal = torch.where(lost, first, normal)
        facing = torch.where(_dot(first, rows[..., 2, :]) < 0, -1.0, 1.0)
        forward = normal * facing * _length(rows[..., 2, :])
        # A sheared pair of rows is no frame: straighten it about the middle.
        units = images / lengths.clamp_min(1e-30)
        lean = _dot(units[..., 0, :], units[..., 1, :]).clamp(-1 + 1e-6, 1 - 1e-6)
        wide, narrow = (1 + lean).rsqrt(), (1 - lean).rsqrt()
        own, other = (wide + narrow) / 2, (wide - narrow) / 2
        square = own.unsqueeze(-1) * units + other.unsqueeze(-1) * units.flip(-2)
        basis = torch.cat((square * lengths, forward.unsqueeze(-2)), -2)
        # Unturned rows are kept to the bit, so an outline moved within its
        # plane is drawn on exactly the plane it was.
        size = _length(rows)
        same = (basis - rows).abs().amax(-1, keepdim=True) <= _TOLERANCE * size
        basis = torch.where(same | lost.unsqueeze(-2), rows, basis)
        location = (
            mean
            + self.pivot[..., :1] * right
            + self.pivot[..., 1:2] * up
            + self.pivot[..., 2:] * normal
        )
        return location, basis.flatten(-2), about, normal

    def _complete(self, images, inplane):
        """``images``, with the row a collinear member says nothing about turned along."""
        if not bool(self.collinear.any()):
            return images
        axis = self.axis
        across = torch.stack((-axis[..., 1], axis[..., 0]), -1)
        before = (axis.unsqueeze(-2) @ inplane).squeeze(-2)
        after = (axis.unsqueeze(-2) @ images).squeeze(-2)
        # A single point has no direction either, before or after.
        still = _length(after) <= 1e-9 * _length(before)
        after = torch.where(still, before, after)
        turned = _turned(
            (across.unsqueeze(-2) @ inplane).squeeze(-2),
            before / _length(before),
            after / _length(after),
        )
        whole = axis.unsqueeze(-1) * after.unsqueeze(-2) + across.unsqueeze(
            -1
        ) * turned.unsqueeze(-2)
        return torch.where(self.collinear.unsqueeze(-1), whole, images)

    def bends(self, points, tolerance: float = PLANARITY_TOLERANCE) -> bool:
        """Whether ``points`` leave the plane this frame would follow them to.

        ``tolerance`` is a fraction of the shape's size.
        """
        _, _, about, normal = self._fit(points)
        height = _dot(about, normal[:, self.member_of]).square()
        extent = _dot(about, about)
        return bool(
            (self._sum(height) > tolerance**2 * self._sum(extent) + 1e-12).any()
        )


def place_points(mob: Mob, points, frame: CircuitFrame | None) -> None:
    """Write ``points``, and take the frame of the circuit they belong to along.

    ``mob`` is the circuit where ``frame`` is given, and the Mob whose locations
    are the points where it is not.
    """
    if frame is None:
        mob.location = points
        return
    mob.control_points.location = points
    location, basis = frame.follow(points)
    mob.set_non_recursive(location=location, basis=basis)


def let_bend(circuit: Mob, frame: CircuitFrame, points) -> bool:
    """Prepare ``circuit`` for an animation that takes its points to ``points``.

    A circuit is drawn on one plane. A path that is only stroked can be drawn as
    a chain of short pieces instead, which looks the same while it is flat, so
    one that the animation bends out of any plane is. A filled shape cannot.
    Returns whether it will be drawn flattened.
    """
    if circuit._nonplanar_plan is not None or not frame.bends(points):
        return False
    if not circuit.filled and circuit._stroke_style_key() is None:
        circuit._nonplanar_plan = bent_stroke_plan(points)
        if circuit._nonplanar_plan is not None:
            return False
    return frame.bends(points, _VISIBLE_BEND)


def warn_flattened(mob: Mob) -> None:
    """Say that ``mob`` is about to be bent in a way that will not be seen."""
    warnings.warn(
        f"This animation bends a {type(mob).__name__} out of its plane, but filled "
        "2-D shapes, text, and outlines with line caps or joins of their own are "
        "always drawn flat, so the bend will not be seen. A Surface can be bent, "
        "and so can a shape built with filled=False.",
        UnsupportedFeatureWarning,
        stacklevel=4,
    )


def _affine_image(before, after, location):
    """Where the affine map nearest to ``before -> after`` takes ``location``."""
    start, end = before.mean(-2, keepdim=True), after.mean(-2, keepdim=True)
    about = before - start
    moments = about.mT @ about
    carried = torch.linalg.pinv(moments, rtol=_COLLINEAR**2, hermitian=True) @ (
        about.mT @ (after - end)
    )
    return end + (location - start) @ carried


@contextmanager
def carrying_pivots(mob: Mob, moved: list[Mob], carried: list[Mob]) -> Iterator[None]:
    """Take the pivots of the Mobs above ``moved`` along with what the block does.

    ``moved`` hold the points the block writes. The Mobs in ``carried`` have
    their frames taken along by the block itself.
    """
    skipped = {id(each) for each in carried}
    points = {id(each) for each in moved}
    above: list[tuple[Mob, list[Mob]]] = []

    def owners_below(node) -> list[Mob]:
        if id(node) in points:
            return [node]
        below = [owner for child in node.children for owner in owners_below(child)]
        if below and id(node) not in skipped:
            above.append((node, below))
        return below

    owners_below(mob)

    def read(owners) -> Any:
        return torch.cat(
            [owner.location.as_subclass(torch.Tensor) for owner in owners], -2
        )

    before = [read(owners) for _, owners in above]
    yield
    for (node, owners), start in zip(above, before):
        location = node.location.as_subclass(torch.Tensor)
        target = _affine_image(start, read(owners), location)
        if bool(((target - location).abs() > _TOLERANCE).any()):
            node.set_non_recursive(location=target)

"""An animation of a Mob's points takes the Mob's own frame along.

``ApplyMatrix``, ``ApplyPointwiseFunction``, ``Homotopy`` and ``PhaseFlow`` write
points directly. The Mob's location stayed where it had been, so the next
``rotate`` swung it around its old place, and its orientation did too, so a flat
shape tilted by a matrix was drawn flattened onto its old plane.
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch

import algan.manim as mn
from algan import (
    DOWN,
    GREEN,
    LEFT,
    OUT,
    PREVIEW,
    RED,
    RIGHT,
    UP,
    ApplyMatrix,
    ApplyPointwiseFunction,
    Circle,
    Cube,
    Group,
    Homotopy,
    Line,
    Off,
    PhaseFlow,
    Scene,
    Square,
    Sync,
    Text,
    Triangle,
)
from algan.errors import UnsupportedFeatureWarning
from algan.mobs.nonplanar_circuit import cut_cubics

SETTINGS = PREVIEW.set(resolution=(160, 90), frames_per_second=4)

MOBS = {
    "square": lambda: Square().move(RIGHT),
    "triangle": lambda: Triangle().rotate(20, OUT).move(RIGHT),
    "line": lambda: Line(LEFT, RIGHT + UP),
    "text": lambda: Text("ab").move(RIGHT),
    "cube": lambda: Cube().move(RIGHT),
    "group": lambda: Group(Square().move(RIGHT), Circle().move(RIGHT * 2)),
    "manim": lambda: mn.Square().move(RIGHT),
}

SHIFTS = {
    "ApplyPointwiseFunction": lambda mob: ApplyPointwiseFunction(
        mob, lambda points: points + 3 * UP
    ),
    "ApplyMatrix": lambda mob: ApplyMatrix(
        torch.eye(3), mob, about_point=mob.get_center().reshape(3)
    ).move(3 * UP),
    "Homotopy": lambda mob: Homotopy(mob, lambda points, t: points + 3 * t * UP),
    "PhaseFlow": lambda mob: PhaseFlow(mob, lambda points: 3 * UP.expand_as(points)),
}

#: A turn of 60 degrees about the vertical, as ``mob.rotate(60, UP)`` makes it.
TURN = [
    [math.cos(math.pi / 3), 0, math.sin(math.pi / 3)],
    [0, 1, 0],
    [-math.sin(math.pi / 3), 0, math.cos(math.pi / 3)],
]


def _close(one, other, tolerance=1e-4):
    return torch.allclose(
        one.as_subclass(torch.Tensor), other.as_subclass(torch.Tensor), atol=tolerance
    )


def _frames(scene, start, end):
    return torch.cat([part.cpu() for part in scene.get_frames(start, end)])[..., :3]


@pytest.mark.parametrize("shift", SHIFTS.values(), ids=SHIFTS.keys())
@pytest.mark.parametrize("make", MOBS.values(), ids=MOBS.keys())
def test_a_mob_carried_by_its_points_knows_where_it_is(make, shift):
    with Scene():
        mob = make().spawn(animate=False)
        center, location = mob.get_center(), mob.location

        shift(mob)

        assert _close(mob.get_center(), center + 3 * UP)
        assert _close(mob.location, location + 3 * UP)
        with Off():
            mob.rotate(90, OUT)
        assert _close(mob.location, location + 3 * UP)


@pytest.mark.parametrize("name", ["square", "triangle", "line", "text"])
def test_a_matrix_that_turns_a_flat_shape_turns_its_frame(name):
    with Scene():
        by_matrix, by_rotation = MOBS[name](), MOBS[name]()

        ApplyMatrix(by_matrix, TURN)
        by_rotation.rotate(60, UP, about=torch.zeros(3))

        for one, other in zip(
            by_matrix.get_descendants(), by_rotation.get_descendants()
        ):
            if hasattr(one, "control_points"):
                # A line's points do not say how it turned about itself.
                rows = 3 if name == "line" else 9
                assert _close(one.basis[..., :rows], other.basis[..., :rows])
                assert _close(one.location, other.location)


def test_a_flat_shape_tilted_by_a_matrix_is_drawn_tilted():
    """It cuts through the square it crosses, as the same shape rotated does."""

    def drawn(tilt):
        with Scene(SETTINGS) as scene:
            tilted = Square(color=RED).scale(1.5).spawn(animate=False)
            Square(color=GREEN).scale(1.8).move(RIGHT * 0.3).spawn(animate=False)
            with Off():
                tilt(tilted)
            scene.wait(0.5)
            return _frames(scene, 0, 1).int()

    by_matrix = drawn(lambda mob: ApplyMatrix(mob, TURN))
    by_rotation = drawn(lambda mob: mob.rotate(60, UP))
    assert (by_matrix[..., 0] > 200).any(), "the tilted square was hidden"
    assert int((by_matrix - by_rotation).abs().max()) <= 2


def test_the_frame_is_right_on_the_way_there():
    """The points lie in the plane the frame gives on every frame drawn."""
    heights, tilts = [], []

    def measure(_probe, _t):
        points = square.control_points.location.as_subclass(torch.Tensor)
        normal = square.basis.as_subclass(torch.Tensor)[..., 6:]
        about = points - square.location.as_subclass(torch.Tensor)
        heights.extend((about * normal).sum(-1).abs().amax(-1).tolist())
        tilts.extend(normal[..., 0].abs().amax(-1).tolist())

    with Scene(SETTINGS) as scene:
        square = Square().spawn(animate=False)
        probe = Square().scale(0.01).move(UP * 3).spawn(animate=False)
        probe.add_updater(measure)
        heights.clear()
        tilts.clear()
        ApplyMatrix(square, TURN)
        _frames(scene, 0, 4)

    assert max(heights) < 1e-5
    # Part of the way round on some of them, not only at either end.
    assert any(0.1 < tilt < 0.8 for tilt in tilts), tilts


def test_a_shear_leaves_an_orthogonal_frame():
    with Scene():
        square = Square()
        ApplyMatrix(square, [[1, 0.8], [0, 1.5]])
        rows = square.basis.reshape(3, 3)
        products = rows @ rows.T
        assert _close(products, torch.diag(products.diagonal()))


def test_a_shape_moved_within_its_plane_keeps_its_normal_to_the_bit():
    with Scene():
        square = Square().rotate(20, OUT)
        normal = square.basis[..., 6:]
        ApplyMatrix(square, [[1, 0.8], [-0.2, 1.5]])
        assert torch.equal(square.basis[..., 6:], normal)


def test_a_function_with_no_value_at_the_middle_still_carries_the_pivot():
    with Scene():
        square = Square()
        ApplyPointwiseFunction(
            square, lambda points: points / points.norm(dim=-1, keepdim=True)
        )
        assert _close(square.location, torch.zeros(1, 1, 3))
        assert torch.isfinite(square.basis).all()


def test_squeezing_a_shape_onto_a_line_or_a_point_keeps_its_facing():
    with Scene():
        for matrix in ([[1, 0], [0, 0]], [[0, 0], [0, 0]]):
            square = Square().move(RIGHT)
            basis = square.basis
            ApplyMatrix(square, matrix)
            assert _close(square.basis, basis)
            assert _close(square.location, RIGHT.reshape(1, 1, 3) * matrix[0][0])


def test_a_deformation_that_returns_leaves_the_frame_as_it_was():
    with Scene():
        square = Square().move(RIGHT)
        location, basis = square.location, square.basis
        Homotopy(square, lambda points, t: points + UP * torch.sin(math.pi * t))
        assert _close(square.location, location)
        assert _close(square.basis, basis)


def test_a_move_made_meanwhile_still_counts():
    with Scene():
        square = Square().spawn(animate=False)
        with Sync():
            ApplyMatrix(square, [[2, 0], [0, 2]])
            square.move(RIGHT)
        assert _close(square.location, RIGHT.reshape(1, 1, 3))
        assert _close(square.get_center(), RIGHT.reshape(1, 1, 3))


# --- Bending out of the plane -------------------------------------------------


def _wave(points):
    x, y, _ = points.unbind(-1)
    return torch.stack((x, y, torch.sin(2 * x)), -1)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Line(LEFT * 1.5, RIGHT * 1.5),
        lambda: Circle(filled=False, radius=1.2),
        lambda: Group([Line(LEFT + UP * y, RIGHT + UP * y) for y in (-1, 0, 1)]),
    ],
    ids=["line", "circle", "grid"],
)
def test_an_outline_can_be_bent_out_of_its_plane(make):
    """Seen from above, a wave is a wave rather than the line it was."""
    with Scene(SETTINGS) as scene, warnings.catch_warnings():
        warnings.simplefilter("error", UnsupportedFeatureWarning)
        mob = make().spawn(animate=False)
        with Off():
            ApplyPointwiseFunction(mob, _wave)
            mob.rotate(90, RIGHT)
        scene.wait(0.5)
        lit = _frames(scene, 0, 1)[0].amax(-1) > 60
        rows, columns = lit.nonzero(as_tuple=True)
        assert int(rows.max() - rows.min()) > 7
        # In one piece: nothing is missing between its two ends.
        assert lit.any(0)[int(columns.min()) : int(columns.max()) + 1].all()


def test_an_outline_is_drawn_as_before_until_it_bends():
    def drawn(bend):
        with Scene(SETTINGS) as scene:
            line = Line(LEFT, RIGHT + UP * 0.3, stroke_width=10, opacity=0.5)
            line.spawn(animate=False)
            scene.wait(0.5)
            if bend:
                ApplyPointwiseFunction(line, _wave)
            return _frames(scene, 0, 2)

    # Its pieces overlap where they join, which shows through a clear stroke.
    assert torch.equal(drawn(True), drawn(False))


@pytest.mark.parametrize("make", [Square, lambda: Text("wide text", font_size=90)])
def test_bending_a_filled_shape_says_it_will_not_be_seen(make):
    with Scene(), pytest.warns(UnsupportedFeatureWarning, match="out of its plane"):
        ApplyPointwiseFunction(make(), lambda points: _wave(points * 3) / 3)


def test_a_bend_on_the_way_is_noticed():
    def ripple(points, t):
        x, y, z = points.unbind(-1)
        return torch.stack(
            (x, y, z + (torch.sin(3 * x) * torch.sin(math.pi * t[..., 0]))), -1
        )

    with Scene(), pytest.warns(UnsupportedFeatureWarning, match="out of its plane"):
        Homotopy(Square(), ripple)


@pytest.mark.parametrize(
    "animate",
    [
        lambda mob: ApplyMatrix(mob, TURN),
        lambda mob: ApplyPointwiseFunction(mob, lambda points: points.square() + DOWN),
    ],
    ids=["tilt", "within its plane"],
)
def test_a_shape_that_stays_flat_does_not_warn(animate):
    with Scene(), warnings.catch_warnings():
        warnings.simplefilter("error", UnsupportedFeatureWarning)
        for make in (Square, Circle, lambda: Text("ab"), lambda: Line(LEFT, RIGHT)):
            mob = make()
            animate(mob)
            for part in mob.get_descendants():
                assert getattr(part, "_nonplanar_plan", None) is None


def test_the_pieces_of_a_cubic_trace_it():
    cubics = torch.rand(2, 3, 4, 3, dtype=torch.float64)

    def at(pieces, t):
        weights = torch.stack(
            ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t), t**3), -1
        )
        return weights @ pieces

    t = torch.linspace(0, 1, 5, dtype=torch.float64)
    cut = cut_cubics(cubics, 4)
    assert cut.shape == (2, 12, 4, 3)
    for piece in range(4):
        expected = at(cubics, (piece + t) / 4)
        assert torch.allclose(at(cut[:, piece::4], t), expected)

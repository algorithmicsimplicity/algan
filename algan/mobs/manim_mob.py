"""Wrapping a Manim Mobject as an Algan Mob.

:class:`ManimMob` takes an already-constructed Manim Mobject and converts its
cubic-Bezier vector geometry into Algan control points, producing a first-class
Mob: Algan's animation, materials and renderer all apply to it, and Manim's
renderer is not involved.

One Manim Mobject becomes a whole Algan sub-hierarchy, since Algan collects
render primitives from the Scene's actor list rather than by walking the
hierarchy -- so every renderable part is registered in its own right unless the
conversion is batched, in which case one batched Mob renders in their place.

Image submobjects are converted to :class:`~algan.mobs.image_mob.ImageMob`.
Geometry that is neither bezier nor image raises ``NotImplementedError``: this is
a geometry bridge, not an arbitrary bridge to Manim's renderer.

The compatibility *classes* -- ``Axes``, ``Brace`` and the rest, constructed
without touching ``manim`` yourself -- are in
:mod:`algan.mobs.manim_compat`.

See :doc:`/advanced_user_tutorials/importing_from_manim`.
"""

from __future__ import annotations

import numpy as np
import torch

from algan.animatable_base.animatable import _reports_refused_keywords
from algan.animation_timeline.animation_contexts import active_scene_for_new_mob
from algan.constants.color import BLACK, Color
from algan.mobs.bezier_circuit import BezierCircuitCubic
from algan.mobs.group import Group
from algan.mobs.image_mob import ImageMob
from algan.mobs.stroke_style import _imported_stroke_style, _warn_background_stroke
from algan.settings import SETTINGS
from algan.utils.lazy_import import LazyModule
from algan.utils.mob_utils import batch_mobs
from algan.utils.tensor_utils import unsquish

# Deferred: a ManimMob wraps an already-constructed manim mobject, so manim
# is inevitably imported by the caller first; keeping it lazy here means
# ``import algan`` does not pay manim's ~2 s dependency chain. The svg-cache
# module patches manim, so it must ride along on the first load.
_manim = LazyModule("manim", extras=("algan.utils.manim_svg_cache",))


def _translucent(opacity) -> bool:
    if opacity is None:
        return False
    opacity = torch.as_tensor(opacity, dtype=torch.float32)
    return bool(((opacity > 0) & (opacity < 1)).any())


def _conversion_signature(manim_mob):
    """What converting ``manim_mob`` fixes for the life of the Mob it builds.

    Its class, its point count, whether it is filled and whether it is
    translucent. A Mob converted from one node can be morphed in place into a
    conversion of another node with the same signature: everything else is a
    value on its timeline rows.
    """
    fill_opacity = getattr(manim_mob, "fill_opacity", None)
    filled = (
        not hasattr(manim_mob, "end")
        and fill_opacity is not None
        and bool(torch.as_tensor(fill_opacity).max().item() > 1e-5)
    )
    return (
        type(manim_mob),
        len(manim_mob.points),
        filled,
        _translucent(fill_opacity),
        _translucent(getattr(manim_mob, "stroke_opacity", None)),
    )


def _finite_curves(points):
    """Manim's points without the cubic curves that hold a NaN or infinity.

    A function Manim samples where it is undefined -- ``ax.plot(np.sqrt)`` over
    the negative half of an axis, or ``np.log`` at zero -- leaves non-finite
    points in the path, which Manim's renderer simply does not draw and which
    crashed the conversion. Dropping each curve that holds one leaves a gap
    where the function is undefined, as between two of Manim's subpaths.
    """
    if len(points) % 4 or np.isfinite(points).all():
        return points
    curves = points.reshape(-1, 4, points.shape[-1])
    return curves[np.isfinite(curves).all(axis=(1, 2))].reshape(-1, points.shape[-1])


class ManimMob(BezierCircuitCubic):
    """Constructs an equivalent Algan Mob from a given Manim Mobject.

    Manim's 3-D Mobjects convert too, and arrive as real 3-D geometry rather
    than flattened onto a plane. A ``Surface`` -- and everything built on it,
    ``Sphere``, ``Torus``, ``Cone`` -- is a grid of curved quad tiles in Manim,
    and each tile becomes one of the curved patches Algan's own 3-D shapes are
    made of; a 3-D path such as a helical ``ParametricFunction`` keeps its
    position in space while its stroke keeps a constant width on screen. Both
    are ordinary geometry, so shadows, reflections and materials apply to them.
    See :ref:`limits-nonplanar` for what that costs.

    The two libraries share their axes -- ``OUTWARD``, Manim's ``OUT``, is +z
    and points at the camera in both -- so a converted Mobject keeps the
    coordinates it was built with. A Manim ``Sphere`` has its poles on the z
    axis, so it arrives facing the camera pole-on, as it does in Manim, until
    you rotate it.

    Parameters
    ----------
    manim_mob : manim.Mobject
        The Manim Mobject which will be converted into an Algan Mob. It must be
        a bezier-circuit based object.
    batch
        Whether to pack the converted sub-hierarchy into one batched Mob, which
        renders far faster for a Mobject made of many similar parts (a
        ``Surface``'s tiles, a page of ``Text``). Defaults to ``False``: a
        batch adopts the classification its FIRST member derived from geometry,
        so a group mixing kinds -- a ``Sphere`` and a flat ``Square`` in one
        ``VGroup`` -- currently loses the members that disagree with it.
    **kwargs
        Passed to :class:`~.BezierCircuitCubic` .

    """

    @_reports_refused_keywords
    def __init__(
        self, manim_mob, batch=False, _add_to_scene=None, _part_factory=None, **kwargs
    ):
        if kwargs.get("scene") is None:
            kwargs["scene"] = active_scene_for_new_mob()
        # Retain the source object so compatibility Mobs can delegate Manim-specific
        # query/build methods (for example Axes.plot and NumberLine.n2p) and can
        # resynchronise their converted geometry after a delegated mutation.
        self.manim_mobject = manim_mob
        manim_scale_factor = 1
        children = []
        # One Manim Mobject converts to a whole Algan sub-hierarchy, and Algan
        # collects render primitives from the Scene's actor list rather than by
        # walking the hierarchy, so every renderable part has to be registered
        # in its own right: ``add_to_scene`` governs the entire converted
        # subtree.  ``_add_to_scene`` carries that resolved decision down the
        # recursion.  Batching is the one case where the children stay
        # unregistered, because the single batched Mob renders in their place.
        if _add_to_scene is None:
            _add_to_scene = bool(kwargs.get("add_to_scene", True))
        kwargs["add_to_scene"] = _add_to_scene
        child_add_to_scene = _add_to_scene and not batch
        # Packed, the parts are scaffolding for the one Mob that draws them,
        # and nothing can hand them out: they stay plain conversions.
        part_factory = None if batch else _part_factory
        for submob in manim_mob.submobjects:
            if isinstance(submob, _manim.ImageMobject):
                mob = ImageMob(
                    submob,
                    scene=kwargs["scene"],
                    add_to_scene=child_add_to_scene,
                )
                children.append(mob)
                continue
            if submob.n_points_per_curve != 4 or submob.n_points_per_cubic_curve != 4:
                raise NotImplementedError(
                    "ManimMob does not support Mobjects which do not have n_points_per_curve == 4"
                )
            # A Manim-compatibility Mob builds its parts as compatibility Mobs
            # too (``_part_factory``), so the part it hands back for
            # ``axes.x_axis`` or ``formula[0]`` is the one on screen and still
            # answers Manim's methods.
            children.append(
                ManimMob(
                    submob, batch=False, _add_to_scene=child_add_to_scene, **kwargs
                )
                if part_factory is None
                else part_factory(
                    submob,
                    batch=False,
                    _add_to_scene=child_add_to_scene,
                    _part_factory=part_factory,
                    **kwargs,
                )
            )

        # No coordinate conversion: Manim's OUT and Algan's OUTWARD are both
        # +z, so imported points keep the numbers they were built with.
        empty = False
        points = manim_mob.points
        if len(points) > 4:
            # ``start_new_path`` leaves the point the next curve starts at loose
            # at the end until that curve is added.
            points = points[: len(points) // 4 * 4]
        points = _finite_curves(points)
        if len(points) == 0:
            center = manim_mob.get_center() if len(manim_mob.points) == 0 else None
            if center is None or not np.isfinite(center).all():
                center = np.zeros(3)
            control_points = (
                torch.from_numpy(np.asarray(center))
                .float()
                .to(torch.get_default_device())
            )
            control_points = torch.stack([control_points for _ in range(4)], -2)
            empty = True
        else:
            control_points = torch.from_numpy(points).to(torch.get_default_device())
            if len(control_points) == 1:
                control_points = control_points.expand(
                    *([-1] * (control_points.dim() - 2)), 4, -1
                )
                empty = True
            control_points = unsquish(control_points.float(), -2, 4)

        def convert_manim_color(manim_color, opacity):
            if manim_color is None:
                return BLACK
            rgba = manim_color.to_rgba()
            rgb = rgba[:3]
            a = rgba[-1]
            if opacity is not None:
                a = a * opacity
            return Color(rgb, glow=0, opacity=a)

        fill_opacity = getattr(manim_mob, "fill_opacity", None)
        stroke_opacity = getattr(manim_mob, "stroke_opacity", None)
        stroke_width = getattr(manim_mob, "stroke_width", 0)
        if stroke_width is None:
            stroke_width = 0

        has_visible_fill = fill_opacity is not None and bool(
            torch.as_tensor(fill_opacity).max().item() > 1e-5
        )

        # Manim's own coplanar draw-order key, which its renderer applies as a
        # stable sort over the flattened family. Algan spends it as a depth bias
        # instead (see BezierCircuitCubic.z_index), so a script that stacks
        # Manim Mobjects with ``z_index`` keeps the stacking it asked for.
        # An explicit keyword wins, so ``ManimMob(m, z_index=...)`` can override
        # what the source object carries.
        kwargs.setdefault("z_index", float(getattr(manim_mob, "z_index", 0.0) or 0.0))
        cap_style, joint_type = _imported_stroke_style(manim_mob)
        kwargs.setdefault("cap_style", cap_style)
        kwargs.setdefault("joint_type", joint_type)
        kwargs.setdefault("miter_limit", getattr(manim_mob, "miter_limit", 4))
        _warn_background_stroke(
            getattr(manim_mob, "background_stroke_width", 0),
            getattr(manim_mob, "background_stroke_opacity", 1),
        )

        kwargs.setdefault("opacity", 1)
        super().__init__(
            control_points * manim_scale_factor,
            color=convert_manim_color(manim_mob.fill_color, opacity=fill_opacity),
            stroke_color=convert_manim_color(manim_mob.stroke_color, stroke_opacity),
            # Manim's stroke width is twice Algan's -- or whatever
            # ``SETTINGS.style.manim_stroke_width_ratio`` says, which
            # ``use_manim_defaults`` sets to the exact 2.0202. This is the
            # import side of the conversion ``algan.manim`` owns.
            stroke_width=stroke_width / SETTINGS.style.manim_stroke_width_ratio,
            filled=(not hasattr(manim_mob, "end")) and has_visible_fill,
            # Manim's own "this is 3-D geometry" flag -- the exact one its
            # ThreeDCamera gates get_shaded_rgb on (``modified_rgbas``), set by
            # ThreeDVMobject and Surface. Carrying it across is what lets a flat
            # Cube face be shaded: it is planar, so geometry alone would leave
            # it on the unlit analytic path while Manim shades it.
            shade_in_3d=bool(getattr(manim_mob, "shade_in_3d", False)),
            empty=empty,
            **kwargs,
        )
        # Manim's ``set_color`` keeps a Mobject's opacity. A translucent import
        # keeps its alpha through Algan color writes in the same way.
        for opacity, stroke in ((fill_opacity, False), (stroke_opacity, True)):
            if _translucent(opacity):
                self._mark_explicit_alpha(stroke=stroke)
        self.singleton_batch_indexing = True
        self._converted_from = _conversion_signature(manim_mob)
        self._parts_group = None
        self._parts_holder = None
        if len(children) > 0:
            grouped = (
                batch_mobs(children, add_to_scene=_add_to_scene)
                if batch
                else Group(
                    children,
                    scene=self.scene,
                    add_to_scene=_add_to_scene,
                )
            )
            self.add_children(grouped)
            # The child the parts hang in, or the pack that draws them: any
            # other child is one the user attached (_attached_children).
            self._parts_holder = grouped
            if not batch:
                self._parts_group = grouped
        self.submobjects = children
        # Packed, the parts above are construction scaffolding the one batched
        # Mob draws in place of: none of them is on screen.
        self._parts_packed = batch and bool(children)
        if hasattr(manim_mob, "tex_strings"):
            # A part that is not LaTeX, such as the underline Manim's Title
            # adds to its text, matches only another such part.
            self._matching_tex_keys = tuple(
                getattr(part, "tex_string", None) for part in manim_mob.submobjects
            )
            self._matching_tex_batch = grouped if batch and children else None

    def _drawn_parts(self):
        """The Mobs drawing this conversion's Manim submobjects, in order.

        ``submobjects`` as built, except that a part ``become`` has replaced
        is the replacement: it now draws in that place.
        """
        group = getattr(self, "_parts_group", None)
        if group is None:
            return self.submobjects
        return [
            part
            for part in group.children
            if not part.__dict__.get("_is_morph_padding")
        ]

    def _attached_children(self):
        """The children the user attached to this Mob: Manim knows none of them."""
        holder = getattr(self, "_parts_holder", None)
        children = self.get_non_component_children()
        if holder is not None and not any(child is holder for child in children):
            # A pack of conversions, whose holder is the first member's own.
            return []
        return [
            child
            for child in children
            if child is not holder and not child.__dict__.get("_is_morph_padding")
        ]

    def _stand_for_morph_target(self, target, counterparts):
        """Stand for the target's Manim object, now that this Mob draws it.

        The object is what a compatibility Mob answers Manim's questions from
        and rebuilds itself from at the next Manim edit. Left with its own, axes
        that had become axes over another range plotted in the old one, a formula
        that had become a longer one had no more parts than before, and scaling
        it dropped the letters it had gained.

        Every node of the hierarchy passes through here, each with the node of
        the target it became, and the target is a copy of its own: together they
        hold one consistent Manim hierarchy again.
        """
        super()._stand_for_morph_target(target, counterparts)
        if isinstance(target, ManimMob):
            node = target.manim_mobject
            holder = counterparts.get(id(target._parts_holder))
            group = counterparts.get(id(target._parts_group))
            packed = target._parts_packed
            keys = getattr(target, "_matching_tex_keys", None)
        else:
            from algan.mobs.manim_compat import _algan_bezier_to_manim

            if not isinstance(target, BezierCircuitCubic):
                return
            node = _algan_bezier_to_manim(target)
            holder = group = keys = None
            packed = False
        if target.__dict__.get("_parts_holder") is not None and holder is None:
            return
        self.manim_mobject = node
        self._converted_from = _conversion_signature(node)
        self._parts_holder, self._parts_group = holder, group
        self._parts_packed = packed
        if group is None:
            # Packed, these are the scaffolding the pack was laid out from.
            self.submobjects = target.submobjects if packed else []
        else:
            self.submobjects = self._drawn_parts()
        if keys is None:
            self.__dict__.pop("_matching_tex_keys", None)
            self.__dict__.pop("_matching_tex_batch", None)
        else:
            self._matching_tex_keys = keys
            self._matching_tex_batch = holder if packed else None
        # A morph gives both sides the larger number of curves. The node takes
        # the ones drawn, so that it has as many to be synchronized with.
        if (
            len(node.points) >= node.n_points_per_cubic_curve
            and self.location.shape[-2] == 1
        ):
            points = self.control_points.location.detach().reshape(-1, 3)
            node.points = points.cpu().numpy().copy()

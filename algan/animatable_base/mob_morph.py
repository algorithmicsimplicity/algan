"""Morphing (``become``) and structural batch-alignment machinery."""

from __future__ import annotations

import functools
import math
import warnings
from typing import TYPE_CHECKING

import torch

from algan.animatable_base.animatable import (
    _rejecting_timing_kwargs,
    attr_ranges_for_mob,
)
from algan.animation_timeline.animation_contexts import NoExtra, Off, Seq, Sync
from algan.animation_timeline.timeline import (
    _describe_updater,
    bump_hierarchy_version,
)
from algan.constants import easings
from algan.errors import (
    AlganConfigurationError,
    DespawnedMobWarning,
    UnsupportedFeatureWarning,
    _user_stacklevel,
)
from algan.logging.logger import PERF, get_logger
from algan.utils.mob_utils import BatchedMobViewSequence
from algan.utils.tensor_utils import cast_to_tensor, mid_point, squish, unsquish

if TYPE_CHECKING:
    from algan.animatable_base.mob import Mob


def linear_sum_assignment(*args, **kwargs):
    """Import SciPy's assignment solver only when movement minimization is used."""
    from scipy.optimize import linear_sum_assignment as _lsa

    return _lsa(*args, **kwargs)


def align_part_lists(mine, theirs, *, make_placeholder) -> tuple[list, list]:
    """Evenly align two part lists, filling shortfall from the counterpart.

    The first occurrence of every original short-side part is retained.  Slots
    which the legacy evenly-spread repeat formula would have filled with a
    duplicate instead receive ``make_placeholder(long_side_part, side=...)``.
    This handles an empty side as naturally as any other size.
    """
    mine = list(mine)
    theirs = list(theirs)
    target = max(len(mine), len(theirs))
    if target == 0:
        return mine, theirs

    def pad(short, long, side):
        current = len(short)
        if current == target:
            return short
        if current == 0:
            return [make_placeholder(counterpart, side=side) for counterpart in long]

        repeat_indices = [(slot * current) // target for slot in range(target)]
        seen = set()
        aligned = []
        for slot, source_index in enumerate(repeat_indices):
            if source_index not in seen:
                aligned.append(short[source_index])
                seen.add(source_index)
            else:
                aligned.append(make_placeholder(long[slot], side=side))
        return aligned

    return pad(mine, theirs, "mine"), pad(theirs, mine, "theirs")


def _identity_contains(values, item):
    return any(value is item for value in values)


def _with_reference_swapped(value, old, new):
    """``value``, an attribute of ``old``'s parent, holding ``new`` in its place.

    Besides the Mob itself, that covers a list or tuple it is in
    (``Text.image_mobs``) and a sequence of views into it: ``Text.character_mobs``
    went on showing the glyphs of the hidden template a morph had copied, so
    ``text[0]`` of what a ``Square`` became edited nothing on screen. Returns
    ``value`` itself when it does not hold ``old``.
    """
    if value is old:
        return new
    if isinstance(value, BatchedMobViewSequence) and value.mob is old:
        return value.onto(new, new.__dict__.get("_morph_members"))
    if type(value) in (list, tuple) and _identity_contains(value, old):
        return type(value)(new if item is old else item for item in value)
    return value


#: Parent attributes that hold its children and are kept in step by their own
#: setters.
_HIERARCHY_ATTRS = frozenset(("children", "components", "parents"))


def _link_stand_in(stand_in, author, *, carry_tag=True, within=None):
    """Record that ``stand_in`` draws on behalf of ``author`` (object-ID pass).

    A morph renders through Mobs the author never holds -- a triangle-soup
    stand-in, a target-class replacement spliced into a source's slot, a
    dissolve's replacement -- and
    :func:`algan.rendering.pass_identity.render_identity` follows these links
    so one object keeps one ID across a ``become``. The first link wins (a
    history clone's is set by ``detach_history``). Returns whether
    ``stand_in`` now draws for ``author``.

    A pure grouping node is not linked to anything that is, or sits inside, a
    drawn object: it has no identity of its own to hand on, and linked, every
    member still hanging from it -- a surplus child shrinking away -- would be
    reported as part of that object. Only what the ``become`` produced counts:
    ``within`` is the highest node looked at (``author`` alone by default), so
    a composite the source already sat in does not stop the link.

    With ``carry_tag`` an explicit ``pass_index`` on ``stand_in`` moves to
    ``author`` (linked or not), overriding the author's own: the Mob that
    becomes something is still the one the author tagged, as on the
    same-kind route. Callers whose author may already hold a nearer source's
    tag check that first (:meth:`MobMorphMixin._hand_on_structure_identity`).
    Private attributes only: nothing renders differently.
    """
    from algan.rendering.pass_identity import is_container

    if stand_in is author:
        return True
    if getattr(stand_in, "_pass_identity", None) is None and (
        not is_container(stand_in) or not _drawn_within(author, within)
    ):
        stand_in._pass_identity = author
    if carry_tag and getattr(stand_in, "_pass_index", None) is not None:
        author._pass_index = stand_in._pass_index
    return getattr(stand_in, "_pass_identity", None) is author


def _drawn_within(author, within):
    """Whether ``author``, or a node above it up to ``within``, is drawn."""
    from algan.rendering.pass_identity import (
        is_container,
        pass_parents,
        render_identity,
    )

    node, seen = render_identity(author), set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if not is_container(node):
            return True
        if within is None or node is within:
            return False
        parents = pass_parents(node)
        node = render_identity(parents[0]) if parents else None
    return False


def _keep_pass_parents(root, parents):
    """Let a ``become()`` root that nothing stands in for resolve upward.

    The morph takes ``root`` out of ``parents`` (its place goes to the
    result), but a root no Mob draws for -- a Group that became one of its own
    members -- still holds members, the ones shrinking away, and those must
    still reach the tags and the owner above it
    (:func:`algan.rendering.pass_identity.pass_parents`).
    """
    if getattr(root, "_pass_identity", None) is None and parents:
        root._pass_parents = tuple(parents)


def _resample_texels_as_drawn(value, old_size, new_size):
    """Move per-texel circuit values onto a ``new_size`` grid, drawn the same.

    ``value`` is ``[..., N * width * height, C]`` for ``N`` circuits, laid out
    with the width axis outermost. The renderer draws texel ``i`` of an
    ``n``-texel axis ``i / n`` of the way across the circuit's frame and holds
    the last one out to the far edge (``_circuit_texture_color``), so each new
    texel takes the old grid's value where it will be drawn. A five-channel
    value is a colour, whose RGB the renderer decodes before it blends texels
    in the linear working space, so there its RGB is blended in linear light
    too. Where a new size is a multiple of the old one, the fill is drawn
    exactly as before.
    """
    from algan.rendering.raytracing import settings as rt_settings
    from algan.utils.color_space import linear_to_srgb, srgb_to_linear

    decode = value.shape[-1] == 5 and rt_settings.linear_color_space
    if decode:
        value = torch.cat((srgb_to_linear(value[..., :3]), value[..., 3:]), -1)
    leading, channels = value.shape[:-2], value.shape[-1]
    grid = value.reshape(-1, *old_size, channels)
    for axis, (old, new) in enumerate(zip(old_size, new_size), start=1):
        if old == new:
            continue
        index = torch.arange(new, dtype=value.dtype, device=value.device)
        position = (index * (old / new)).clamp(max=old - 1)
        low = position.floor().long()
        high = (low + 1).clamp(max=old - 1)
        shape = [1] * grid.dim()
        shape[axis] = new
        weight = (position - low).view(shape)
        grid = (
            grid.index_select(axis, low) * (1 - weight)
            + grid.index_select(axis, high) * weight
        )
    resampled = grid.reshape(*leading, -1, channels)
    if decode:
        resampled = torch.cat(
            (linear_to_srgb(resampled[..., :3]), resampled[..., 3:]), -1
        )
    return resampled


def _sample_grid_bilinearly(samples, uv):
    """Bilinearly read ``samples`` (``[W, H, C]``) at ``uv`` (``[..., 2]``).

    The samples are taken on a surface's uniform ``(u, v)`` lattice over
    ``[0, 1]``, so ``(u, v)`` sits ``u * (W - 1)``, ``v * (H - 1)`` grid steps
    from the first one, and every lattice point reads back its own sample.
    """
    width, height = samples.shape[0], samples.shape[1]
    fu = uv[..., 0].clamp(0, 1) * (width - 1)
    fv = uv[..., 1].clamp(0, 1) * (height - 1)
    i0 = fu.floor().clamp(max=max(width - 2, 0)).long()
    j0 = fv.floor().clamp(max=max(height - 2, 0)).long()
    i1 = (i0 + 1).clamp(max=width - 1)
    j1 = (j0 + 1).clamp(max=height - 1)
    s = (fu - i0).unsqueeze(-1).to(samples)
    t = (fv - j0).unsqueeze(-1).to(samples)
    return (
        samples[i0, j0] * (1 - s) * (1 - t)
        + samples[i1, j0] * s * (1 - t)
        + samples[i0, j1] * (1 - s) * t
        + samples[i1, j1] * s * t
    )


def _gather_padded_objects(per_object, sources):
    """Pad an object batch by repeating objects, as one gather.

    ``per_object`` is ``[..., B, P, D]``: ``B`` objects of ``P`` points each.
    Slot ``s`` of the result takes object ``sources[s]``; the first slot to
    take an object gets it whole, and every later one gets it collapsed onto
    its last point, so the padded copy grows out of the end of its source.
    Returns ``[..., len(sources), P, D]``, element for element what selecting,
    collapsing and stacking each slot in turn produces -- a pure copy, so the
    values are the same bits -- in a gather and one write of the repeated
    slots rather than several ops per slot, and without an index as large as
    the result.
    """
    seen = set()
    repeated = []
    for slot, source in enumerate(sources):
        if source in seen:
            repeated.append(slot)
        seen.add(source)
    device = per_object.device
    gathered = per_object.index_select(
        -3, torch.tensor(sources, dtype=torch.long, device=device)
    )
    if repeated:
        # ``gathered`` is a fresh copy, so writing into it is safe; the right
        # side is read out (a copy too) before anything is written.
        slots = torch.tensor(repeated, dtype=torch.long, device=device)
        gathered[..., slots, :, :] = gathered[..., slots, -1:, :]
    return gathered


class MobMorphMixin:
    """``become`` plus the structural helpers used to align arbitrary Mobs."""

    @staticmethod
    def _collect_morph_primitives(root):
        """Return renderable morph units, treating structural Mobs as transparent.

        A renderer primitive owns its geometry (including structural components
        such as a Surface's grid), so traversal stops there. So does an
        aggregate that draws its own descendants (``draws_descendants``, in
        practice Polyhedron): its faces are internals rather than Mobs to pair,
        and the vertex-and-edge graph beside them is geometry it never draws at
        all. Plain Mobs and Groups do not consume a pairing slot.
        """
        primitives = []

        def visit(mob):
            # A Mob that draws its descendants is one unit however many children
            # it keeps: a Polyhedron's twelve faces arrive under a single
            # ``_mesh_key`` and are its internals, not twelve Mobs to pair.
            # Pairing them separately published each face to the Scene as well,
            # so the Polyhedron and the face both drew it -- and did the same
            # for the vertex-and-edge graph the Polyhedron never draws at all.
            if mob._morph_family is not None and (
                mob.is_primitive or mob.draws_descendants
            ):
                primitives.append(mob)
                return
            before = len(primitives)
            for child in mob.get_non_component_children():
                visit(child)
            if mob._morph_family is not None and len(primitives) == before:
                # A custom family may own renderer geometry without opting into
                # the legacy is_primitive marker. Keep it morphable rather than
                # silently dropping it from the hierarchy plan.
                primitives.append(mob)

        visit(root)
        return primitives

    @staticmethod
    def _morph_center(mob):
        center = mob.get_center()
        return center.reshape(-1, center.shape[-1]).mean(0).detach().float().cpu()

    @staticmethod
    def _primitive_compatibility_rank(source, target):
        """Lexicographic pairing preference before position/order costs.

        Each band is doubled to leave room for a **structural penalty**: a pair
        that crosses an untravellable attribute (``filled``, in practice)
        cannot show the crossing happening, so it is worth one whole band of
        compatibility to avoid making that pair at all. Three unfilled frames
        becoming three of five unfilled frames is what this buys -- the
        assignment used to hand one of them to a filled Circle purely on
        position, and the Circle then lost its fill on the morph's first frame.
        """
        rank = MobMorphMixin._primitive_family_rank(source, target)
        return rank * 2 + int(source._morph_structural_break(target))

    @staticmethod
    def _primitive_family_rank(source, target):
        """How compatible two primitives are by type and family alone."""
        if type(source) is type(target):
            return 0
        if source._morph_family == target._morph_family:
            return 1
        if "image" in {source._morph_family, target._morph_family}:
            return 4

        from algan.animatable_base.morph_conversions import get_morph_conversion

        if (
            get_morph_conversion(source._morph_family) is not None
            and get_morph_conversion(target._morph_family) is not None
        ):
            return 2
        return 3

    @staticmethod
    def _morph_extent(mob):
        size = mob.get_bounding_box_size()
        return float(size.reshape(-1, size.shape[-1]).mean(0).norm())

    #: How the default assignment weighs the three things that can distinguish
    #: one candidate pairing from another. They sum to 1 and each term is
    #: normalized to ``[0, 1]``, which is the whole point: the previous rule
    #: added a distance capped at ``1e-3`` to an order gap spanning ``[0, 1]``,
    #: so the geometry could only break exact ties and the assignment was
    #: traversal order and nothing else. Order still leads, because it is what
    #: makes ``Text("abc") -> Text("abd")`` pair a with a; position is close
    #: behind, because a Group's child order is often unrelated to its layout;
    #: size is a lighter nudge toward keeping a big part big.
    _PAIR_ORDER_WEIGHT = 0.35
    _PAIR_POSITION_WEIGHT = 0.5
    _PAIR_SIZE_WEIGHT = 0.15

    #: A size ratio of one decade saturates the size term. Beyond that the two
    #: parts are simply incomparable and a bigger number should not keep buying
    #: influence over position.
    _PAIR_SIZE_DECADE = 2.302585092994046  # log(10)

    #: Largest PN soup, in triangles, that a cross-family morph will pair by
    #: proximity before falling back to build order. See ``_record_pn_morph``
    #: for the timings this was chosen from.
    _REORDER_TRIANGLE_CAP = 2500

    def _primitive_pair_cost(
        self,
        source,
        target,
        *,
        source_index,
        target_index,
        source_count,
        target_count,
        minimize_movement,
        scene_span=None,
        geometry=None,
    ):
        # ``geometry`` memoizes each Mob's centre and extent by identity.
        # Without it every cell of an S x T cost matrix walks both subtrees --
        # twice over, since the size term needs the extent as well -- so a
        # hierarchy of a few dozen parts pays thousands of subtree walks and a
        # ``.cpu()`` sync each. The caller fills it once per assignment.
        source_center, source_extent = self._pair_geometry(source, geometry)
        target_center, target_extent = self._pair_geometry(target, geometry)
        compatibility = self._primitive_compatibility_rank(source, target)
        distance = float((source_center - target_center).norm())
        if minimize_movement:
            # The explicit opt-in stays what it was: pure proximity, so a caller
            # who asks for the least motion gets exactly that.
            secondary = distance
        else:
            source_position = source_index / max(source_count - 1, 1)
            target_position = target_index / max(target_count - 1, 1)
            order_gap = abs(source_position - target_position)
            position_gap = min(distance / (scene_span or 1.0), 1.0)
            size_gap = min(
                abs(math.log(max(target_extent, 1e-4) / max(source_extent, 1e-4)))
                / self._PAIR_SIZE_DECADE,
                1.0,
            )
            secondary = (
                self._PAIR_ORDER_WEIGHT * order_gap
                + self._PAIR_POSITION_WEIGHT * position_gap
                + self._PAIR_SIZE_WEIGHT * size_gap
            )
        return compatibility * 1e6 + secondary

    @classmethod
    def _pair_geometry(cls, mob, cache=None):
        """``(centre, extent)`` for one Mob, memoized by identity when asked."""
        if cache is not None and id(mob) in cache:
            return cache[id(mob)]
        value = (cls._morph_center(mob), cls._morph_extent(mob))
        if cache is not None:
            cache[id(mob)] = value
        return value

    @classmethod
    def _pairing_scene_span(cls, sources, targets):
        """Distance the position term is measured against.

        The spread of the parts being paired, not the frame: what "far" means
        in a morph is relative to the thing morphing, so a diagram spanning ten
        units and a glyph spanning one tenth get the same range of position
        costs and the same balance against order and size.
        """
        centers = [cls._morph_center(mob) for mob in [*sources, *targets]]
        if not centers:
            return 1.0

        stacked = torch.stack(centers)
        return max(float((stacked.amax(0) - stacked.amin(0)).norm()), 1e-3)

    def _pair_primitive_indices(self, sources, targets, minimize_movement):
        if not sources or not targets:
            return [], list(range(len(sources))), list(range(len(targets)))

        geometry = {}
        scene_span = (
            None if minimize_movement else self._pairing_scene_span(sources, targets)
        )
        costs = torch.empty((len(sources), len(targets)), dtype=torch.float64)
        for source_index, source in enumerate(sources):
            for target_index, target in enumerate(targets):
                costs[source_index, target_index] = self._primitive_pair_cost(
                    source,
                    target,
                    source_index=source_index,
                    target_index=target_index,
                    source_count=len(sources),
                    target_count=len(targets),
                    minimize_movement=minimize_movement,
                    scene_span=scene_span,
                    geometry=geometry,
                )
        source_indices, target_indices = linear_sum_assignment(costs.numpy())
        pairs = sorted(
            [
                (int(source_index), int(target_index))
                for source_index, target_index in zip(source_indices, target_indices)
            ],
            key=lambda pair: pair[1],
        )
        paired_sources = {source_index for source_index, _ in pairs}
        paired_targets = {target_index for _, target_index in pairs}
        unmatched_sources = [
            index for index in range(len(sources)) if index not in paired_sources
        ]
        unmatched_targets = [
            index for index in range(len(targets)) if index not in paired_targets
        ]
        return pairs, unmatched_sources, unmatched_targets

    @staticmethod
    def _nearest_geometry_point(sources, target, fallback):
        """Choose an existing source point from which fresh geometry can grow."""
        target_center = target.get_center()
        target_center = target_center.reshape(-1, target_center.shape[-1]).mean(0)
        best_distance = float("inf")
        best_point = None
        for source in sources:
            for descendant in source.get_descendants():
                if not hasattr(descendant, "location"):
                    continue
                location = descendant.location
                points = location.reshape(-1, location.shape[-1])
                if points.numel() == 0:
                    continue
                distances = (points - target_center.to(points)).square().sum(-1)
                point_index = distances.argmin()
                distance = float(distances[point_index].detach().cpu())
                if distance < best_distance:
                    best_distance = distance
                    best_point = points[point_index].detach().clone()
        return fallback if best_point is None else best_point

    @staticmethod
    def _is_stroke_only(mob):
        """A circuit that draws a stroke and no fill.

        Its PN conversion is honest and empty: ``_bezier_to_pn_soup`` converts
        the *interior*, and an unfilled circuit has none, so the soup it
        produces is fully transparent.
        """
        if mob._morph_family != "bezier":
            return False
        return not getattr(mob, "filled", True) or bool(getattr(mob, "empty", False))

    @classmethod
    def _pair_wants_crossfade(cls, source, target):
        """Whether a cross-family pair should dissolve rather than travel.

        The PN medium carries fills. When either end is a stroke-only circuit --
        an ``Arrow``, a ``Line``, an ``Axes``, an unfilled ``Square`` -- its
        side of the soup is transparent, so a geometric morph has nothing to
        show: the solid fades to nothing, several frames are blank, and the
        outline pops in at the end. A cross-fade is what the pair actually
        looks like, so route it there instead of travelling through an empty
        medium. Only for ``strategy="auto"``: a caller who explicitly asks for
        ``"morph"`` has asked for the geometric route and gets it.
        """
        return cls._is_stroke_only(source) or cls._is_stroke_only(target)

    @staticmethod
    def _pair_supports_geometric_morph(source, target):
        if "image" in {source._morph_family, target._morph_family}:
            return False
        if source._morph_kind == target._morph_kind:
            return True

        from algan.animatable_base.morph_conversions import get_morph_conversion

        return (
            get_morph_conversion(source._morph_family) is not None
            and get_morph_conversion(target._morph_family) is not None
        )

    @staticmethod
    def _collapse_hierarchy_at(mob, point, based_on=None):
        """Collapse fresh placeholder geometry without fading its material.

        ``based_on`` is the Mob ``point`` was read from, if that is the one
        becoming something else.
        """
        for descendant in mob.get_descendants():
            if not hasattr(descendant, "location"):
                continue
            location = descendant.location
            collapsed = point.to(location).expand_as(location).clone()
            descendant._setattr_and_rebatch_without_record(
                "location", collapsed, based_on=based_on
            )
        return mob

    @staticmethod
    def _note_laid_out(mob, source, attrs=None):
        """Tell the timeline that a fresh ``mob`` starts from where ``source`` is.

        Only while an updater removed in a block that is still open may yet turn
        out to have left ``source`` somewhere else.
        """
        unsettled = source.scene.timeline_manager.unsettled_removals
        if unsettled is not None:
            unsettled.note_laid_out(mob, source, attrs)

    @staticmethod
    def _zero_hierarchy_opacity(mob):
        for descendant in mob.get_descendants():
            if hasattr(descendant, "opacity"):
                descendant._setattr_and_rebatch_without_record(
                    "opacity", torch.zeros_like(descendant.opacity), based_on=None
                )
        return mob

    @staticmethod
    def _detach_from_parents(mob, *, preserve=()):
        preserve_ids = {id(parent) for parent in preserve}
        for parent in list(mob.parents):
            if id(parent) in preserve_ids:
                continue
            parent.replace_children(
                [child for child in parent.children if child is not mob]
            )
            parent.components = [
                component for component in parent.components if component is not mob
            ]
        return mob

    def _collapsed_child_placeholder(self, counterpart):
        placeholder = counterpart.clone(add_to_scene=False, spawn=False)
        own_parts = self.get_non_component_children()
        based_on = counterpart if own_parts else self
        center = based_on.get_center()
        for mob in placeholder.get_descendants():
            location = mob.location
            collapsed = center.to(location).expand_as(location).clone()
            mob._setattr_and_rebatch_without_record(
                "location", collapsed, based_on=based_on
            )
            if hasattr(mob, "opacity"):
                mob._setattr_and_rebatch_without_record(
                    "opacity", torch.zeros_like(mob.opacity), based_on=None
                )
        return placeholder

    def _replace_non_component_children(self, parts):
        component_ids = {id(component) for component in self.components}
        replacement = []
        inserted = False
        for child in self.children:
            if id(child) in component_ids:
                replacement.append(child)
            elif not inserted:
                replacement.extend(parts)
                inserted = True
        if not inserted:
            replacement.extend(parts)
        self.replace_children(replacement)
        return self

    def _register_hierarchy_for_render(self, mob):
        """Publish ``mob`` to the Scene without publishing what an ancestor draws.

        Under a Mob that draws its descendants (``draws_descendants``, in
        practice ``Polyhedron``), a descendant published in its own right is
        drawn a second time, and one the aggregator deliberately omits -- the
        vertex-and-edge graph -- is drawn for the first time. That is what gave
        a morphed Polyhedron a wireframe and eight vertex beads and a doubled
        rim along every silhouette edge.

        The condition is ``draws_descendants`` and not merely "has
        ``get_render_primitives``": a ``BezierCircuitCubic`` has one and draws
        only its own rows, so its children must still be published. Withholding
        them dropped the tip off an ``Arrow`` grown as a placeholder inside a
        ``Line``.

        An aggregator speaks only for the subtrees it built for itself, which
        ``owned_subtrees`` names: a child a user hangs on a Polyhedron is not
        one of them, and withholding it made the user's geometry disappear.

        The walk seeds from what ``mob`` is already attached to rather than from
        scratch, because ``_expand_n_children`` makes a placeholder a child
        before registering it, and the aggregator that will draw it is an
        ancestor rather than anything inside the walk.
        """
        actors = self.scene.actors

        def owned_by(node):
            """Ids of the subtrees ``node`` speaks for, or None for all of them."""
            if not getattr(node, "draws_descendants", False):
                return None
            owned = node.owned_subtrees()
            if not owned:
                return "all"
            ids = set()
            for root in owned:
                ids.update(id(mob) for mob in root.get_descendants())
            return ids

        def spoken_for(node, owner_ids):
            return owner_ids == "all" or (
                owner_ids is not None and id(node) in owner_ids
            )

        def seed(node, seen=None):
            seen = set() if seen is None else seen
            for parent in getattr(node, "parents", ()):
                if id(parent) in seen:
                    continue
                seen.add(id(parent))
                owner_ids = owned_by(parent)
                if spoken_for(node, owner_ids):
                    return owner_ids
                inherited = seed(parent, seen)
                if inherited is not None:
                    return inherited
            return None

        def visit(node, owner_ids):
            draws_itself = hasattr(node, "get_render_primitives")
            if not (
                draws_itself and spoken_for(node, owner_ids)
            ) and not _identity_contains(actors, node):
                self.scene._register_actor(node)
            child_owner = owner_ids if owner_ids is not None else owned_by(node)
            for child in getattr(node, "children", ()):
                visit(child, child_owner)

        visit(mob, seed(mob))
        return mob

    def _expand_n_list(self, lst, n: int, counterparts=None) -> list:
        """Pad a list of point tensors with counterpart-shaped degenerates.

        ``counterparts`` is optional for callers of the historical helper
        signature.  ``become`` always supplies it, which lets a new path emerge
        from the existing point nearest that target path rather than from an
        arbitrary endpoint.
        """
        lst = list(lst)
        target_count = len(lst) + n
        if n <= 0:
            return lst
        if counterparts is None:
            if lst:
                counterparts = [
                    lst[(slot * len(lst)) // target_count]
                    for slot in range(target_count)
                ]
            else:
                return lst
        counterparts = list(counterparts)
        source_points = (
            torch.cat([value.reshape(-1, value.shape[-1]) for value in lst], dim=0)
            if lst
            else None
        )

        def make_placeholder(counterpart, *, side):
            if source_points is None:
                point = self.get_center().reshape(-1, self.get_center().shape[-1])[0]
                point = point.to(counterpart)
            else:
                centroid = counterpart.reshape(-1, counterpart.shape[-1]).mean(0)
                index = (source_points - centroid).square().sum(-1).argmin()
                point = source_points[index]
            return point.expand_as(counterpart).clone()

        aligned, _ = align_part_lists(
            lst, counterparts, make_placeholder=make_placeholder
        )
        return aligned

    def _expand_n_children(
        self, n: int, counterparts=None, *, pads_target: bool = False
    ) -> Mob:
        """Add ``n`` counterpart-shaped, collapsed children.

        Padding a spawned source registers and instantly spawns the new parts;
        padding an unspawned target keeps every clone out of the actor registry.
        """
        parts = self.get_non_component_children()
        target_count = len(parts) + n
        if n <= 0:
            return self
        if counterparts is None:
            if parts:
                counterparts = [
                    parts[(slot * len(parts)) // target_count]
                    for slot in range(target_count)
                ]
            else:
                from algan.animatable_base.mob import Mob

                counterparts = [
                    Mob(
                        location=self.get_center(),
                        opacity=0,
                        scene=self.scene,
                        add_to_scene=False,
                    )
                    for _ in range(target_count)
                ]
        placeholders = []

        def make_placeholder(counterpart, *, side):
            placeholder = self._collapsed_child_placeholder(counterpart)
            placeholder.__dict__["_is_morph_padding"] = pads_target
            placeholders.append(placeholder)
            return placeholder

        aligned, _ = align_part_lists(
            parts, counterparts, make_placeholder=make_placeholder
        )
        shown = self.is_spawned() and not self.is_despawned()
        rows = self._location_rows() if shown else None
        self._replace_non_component_children(aligned)
        if shown:
            start = self.animation_manager.context.timespan.get_current_time()
            for placeholder in placeholders:
                self._register_hierarchy_for_render(placeholder)
                placeholder.spawn(animate=False)
                self._carry_motion_to(placeholder, start, rows)
        bump_hierarchy_version()
        return self

    def _expand_n_tensor(self, value: torch.Tensor, n: int) -> torch.Tensor:
        """Pad a path's segment tensor with contour-continuous degenerates.

        Repeated slots sit immediately after the source segment selected by the
        even alignment formula.  Collapse each one at that segment's end point:
        this preserves the source contour until the new target segment grows.
        Choosing an unrelated globally-nearest point can make the interpolated
        contour jump across itself even though each individual pairing is short.

        Deliberately blind to the counterpart it is padding towards, unlike its
        sibling ``_expand_n_list`` -- that is what the paragraph above is about.
        It used to *accept* a ``counterparts`` argument and ignore it, which
        read as an oversight rather than a decision; both call sites passed one.
        """
        if n <= 0:
            return value
        current = value.shape[-3]
        target = current + n
        if current == 0:
            return value
        repeat_indices = [((slot * current) // target) for slot in range(target)]
        return _gather_padded_objects(value, repeat_indices)

    def _expand_n_batch(self, n: int, *, points_per_object=None) -> Mob:
        """Grow an object batch by ``n``, re-batching all structural state.

        ``points_per_object`` overrides ``num_points_per_object`` for a Mob
        whose objects are blocks of rows it does not describe itself -- a
        surface grid, whose object is a whole ``grid_width * grid_height``
        grid (see ``_reconcile_grid_members``).
        """
        if n <= 0:
            return self
        if points_per_object is None:
            points_per_object = self.num_points_per_object
        current_batch_size = self.location.shape[-2] // points_per_object
        if current_batch_size <= 0:
            raise RuntimeError(
                "Cannot expand an empty object batch without a counterpart"
            )
        target_batch_size = current_batch_size + n
        repeat_indices = (
            torch.arange(target_batch_size, device=self.location.device)
            * current_batch_size
        ) // target_batch_size
        repeat_indices = repeat_indices.to(torch.long)
        repeat_list = repeat_indices.tolist()

        for attr in self.animatable_attrs:
            if not hasattr(self, attr):
                continue
            value = cast_to_tensor(getattr(self, attr))[0]
            if value.shape[-2] == 1:
                continue
            if value.shape[-2] % points_per_object:
                continue
            value_per_object = unsquish(value, -2, points_per_object)
            if value_per_object.shape[-3] != current_batch_size:
                continue
            # Every animatable attribute reads back as ``[frames, rows, D]``, so
            # ``value`` is one frame's ``[rows, D]`` and the object axis is
            # both dim 0 and dim -3 of ``value_per_object``.
            expanded = _gather_padded_objects(value_per_object, repeat_list)
            self._setattr_and_rebatch_without_record(
                attr,
                squish(expanded, -3, -2).unsqueeze(0),
            )

        self._rebatch_structural_attrs(repeat_indices)
        for parent in list(self.parents):
            parent._rebatch_structural_attrs(repeat_indices, child=self)

        if self.parent_batch_sizes is not None:
            parent_batch_sizes = self.parent_batch_sizes
            if self.singleton_batch_indexing and len(parent_batch_sizes) == 1:
                self.parent_batch_sizes = torch.tensor(
                    (target_batch_size * points_per_object,),
                    dtype=parent_batch_sizes.dtype,
                    device=parent_batch_sizes.device,
                )
            else:
                objects_per_parent = parent_batch_sizes // points_per_object
                if (
                    bool((parent_batch_sizes % points_per_object != 0).any())
                    or int(objects_per_parent.sum()) != current_batch_size
                ):
                    raise RuntimeError(
                        "parent_batch_sizes does not describe the Mob's current batch"
                    )
                repeat_on_device = repeat_indices.to(parent_batch_sizes.device)
                if bool((objects_per_parent == 1).all()):
                    self.parent_batch_sizes = parent_batch_sizes.index_select(
                        0, repeat_on_device
                    )
                else:
                    parent_of_object = torch.repeat_interleave(
                        torch.arange(
                            len(parent_batch_sizes),
                            device=parent_batch_sizes.device,
                        ),
                        objects_per_parent,
                    )
                    expanded_parent = parent_of_object.index_select(0, repeat_on_device)
                    self.parent_batch_sizes = (
                        torch.bincount(
                            expanded_parent, minlength=len(parent_batch_sizes)
                        )
                        * points_per_object
                    ).to(parent_batch_sizes.dtype)
        return self

    def _reorder_batch_to_minimize_movement(self, target: Mob) -> Mob:
        """Re-pair this Mob's objects with the nearest target objects."""
        points_per_object = self.num_points_per_object
        my_points = unsquish(cast_to_tensor(self.location)[0], -2, points_per_object)
        target_points = unsquish(
            cast_to_tensor(target.location)[0], -2, points_per_object
        )
        num_objects = my_points.shape[-3]
        if num_objects <= 1 or target_points.shape[-3] != num_objects:
            return self
        distances = torch.cdist(target_points.mean(-2), my_points.mean(-2))
        target_inds, my_inds = linear_sum_assignment(distances.cpu().numpy())
        permutation = torch.empty(num_objects, dtype=torch.long)
        permutation[torch.as_tensor(target_inds, dtype=torch.long)] = torch.as_tensor(
            my_inds, dtype=torch.long
        )
        permutation = permutation.to(my_points.device)

        self._permute_object_batch(permutation, points_per_object)
        if self._morph_family == "grid":
            # A packed surface's members are its grids as much as its rows:
            # re-pairing only the rows (the anchors, the per-member colour and
            # opacity) left every sphere of a ``from_batches`` pack travelling
            # to its old counterpart anyway, and ending with its anchor -- the
            # point it turns and scales about -- on another member's sphere.
            self.grid._permute_object_batch(
                permutation, self.grid_width * self.grid_height
            )
        self._reorder_structural_attrs(permutation)
        for parent in list(self.parents):
            parent._reorder_structural_attrs(permutation, child=self)
        return self

    def _permute_object_batch(self, permutation, points_per_object):
        """Reorder this Mob's per-object rows, ``points_per_object`` rows each."""
        num_objects = len(permutation)
        for attr in self.animatable_attrs:
            if not hasattr(self, attr):
                continue
            value = cast_to_tensor(getattr(self, attr))[0]
            if value.shape[-2] == 1 or value.shape[-2] % points_per_object:
                continue
            per_object = unsquish(value, -2, points_per_object)
            if per_object.shape[-3] != num_objects:
                continue
            self._setattr_and_rebatch_without_record(
                attr,
                squish(per_object.index_select(-3, permutation), -3, -2).unsqueeze(0),
            )
        return self

    #: How far a surface's grid may sit from its own parametric function, as a
    #: fraction of the grid's diagonal, and still be resampled through that
    #: function. Rounding leaves an untouched grid about 1e-6 of it away; a
    #: grid reshaped point by point is off by a visible fraction of its size.
    _SURFACE_FUNCTION_TOLERANCE = 1e-3

    @staticmethod
    def _sampled_surface_function(surface):
        """``None`` while ``surface``'s own function still describes its grid.

        Otherwise an evaluator that reads the grid's current samples
        bilinearly over the ``(u, v)`` lattice they were taken on, for
        ``Surface._change_resolution`` to resample from in place of the
        function. ``None`` keeps ``_change_resolution`` on its own path, so a
        surface nothing has reshaped is resampled exactly as it always was.
        """
        width, height = surface.grid_width, surface.grid_height
        current = surface.grid.location.reshape(-1, width * height, 3)[0]
        function = surface._current_surface_function()
        evaluated = function(surface.get_base_grid()).reshape(-1, 3)
        error = float((evaluated - current).norm(dim=-1).amax())
        extent = float((current.amax(0) - current.amin(0)).norm())
        if error <= MobMorphMixin._SURFACE_FUNCTION_TOLERANCE * extent:
            return None
        samples = current.reshape(width, height, 3).detach().clone()
        return lambda uv: _sample_grid_bilinearly(samples, uv)

    def get_non_component_children(self) -> list[Mob]:
        """Return direct user children, excluding a Mob's structural components."""
        return [
            child
            for child in self.children
            if not _identity_contains(self.components, child)
        ]

    @staticmethod
    def _resample_surface_to(surface, width, height):
        old_width, old_height = surface.grid_width, surface.grid_height
        if (old_width, old_height) == (width, height):
            return surface

        # RESAMPLE THE SURFACE, NOT ITS SAMPLES, WHENEVER IT CAN SAY WHAT IT IS.
        # Reconciliation moves both sides to the finer grid, so whichever side
        # was coarser gets INTERPOLATED UP -- and interpolating a coarse grid
        # does not reproduce the surface those samples came from. A 6x6 plane
        # becoming a 4x9 wave used to end 0.161 away from the wave on a surface
        # one unit across, because the wave it ended on was a bilinear
        # re-sampling of four columns rather than the wave itself. A Surface
        # knows its own parametric function, and `_change_resolution` evaluates
        # it on the new grid (interpolating only the per-vertex attributes,
        # which is the honest thing to do with colors). Packed surfaces keep
        # the interpolating path: `_change_resolution` describes one grid, not a
        # block of them.
        #
        # The function only says what the surface is while the grid is still
        # that function under the Mob's transform. A grid reshaped point by
        # point (ApplyPointwiseFunction, Homotopy) no longer is, and the
        # transform `_current_surface_function` fits cannot hold the change: a
        # plane bumped 0.4 high snapped back to a plane on the first frame of
        # its morph into a finer surface, and a bumped target coarser than the
        # source was never reached at all. Such a grid is resampled from its
        # own samples instead (`_sampled_surface_function`).
        if surface.grid.parent_batch_sizes is None:
            surface._change_resolution(
                int(width),
                int(height),
                MobMorphMixin._sampled_surface_function(surface),
            )
            return surface

        old_count = old_width * old_height
        new_count = width * height
        parent_sizes = surface.grid.parent_batch_sizes
        packed_count = None if parent_sizes is None else len(parent_sizes)
        for attr in dict.fromkeys(surface.grid.animatable_attrs):
            if not hasattr(surface.grid, attr):
                continue
            value = getattr(surface.grid, attr)
            expected = old_count if packed_count is None else packed_count * old_count
            if value.shape[-2] != expected:
                continue
            if packed_count is not None:
                value = value.reshape(
                    *value.shape[:-2], packed_count, old_count, value.shape[-1]
                )
            value = surface._resample_grid_value(
                value, old_width, old_height, width, height
            )
            if packed_count is not None:
                value = value.flatten(-3, -2)
            surface.grid._setattr_and_rebatch_without_record(attr, value)

        surface.grid_width = int(width)
        surface.grid_height = int(height)
        surface.resolution = (int(width) - 1, int(height) - 1)
        surface.__dict__.pop("_cached_base_grid", None)
        surface.__dict__.pop("_cached_base_grid_key", None)
        surface.grid.batch_size = new_count * (packed_count or 1)
        if parent_sizes is not None:
            surface.grid.parent_batch_sizes = torch.full_like(parent_sizes, new_count)
        surface._memory_per_timestep_cache = None
        return surface

    def _reconcile_grid_pair(self, mine, theirs):
        width = max(mine.grid_width, theirs.grid_width)
        height = max(mine.grid_height, theirs.grid_height)
        self._resample_surface_to(mine, width, height)
        self._resample_surface_to(theirs, width, height)
        self._reconcile_grid_members(mine, theirs)

    @staticmethod
    def _reconcile_texture_grids(mine, theirs):
        """Give two circuits' fill textures one ``width x height`` grid.

        A circuit painted per texel (``set_color_by_function``,
        ``wave_color``) draws its fill from a grid of texels whose size is
        plain metadata, read once per render, while the morph pairs the two
        grids' texels row by row. A plain Square, one texel, becoming a painted
        8 x 8 one had its texel padded out to 64 and morphed into the target's,
        then drew them as the one texel it still declared: the morph ended one
        flat colour and stayed that way. A 4 x 4 painting becoming an 8 x 8 one
        ended drawing the target's first 16 texels as its own grid. Both sides
        are now resampled to the finer grid along each axis first
        (``_resample_texels_as_drawn``), so the morph starts on what the source
        drew and ends on what the target draws -- exactly, where the finer size
        is a multiple of the coarser one.

        A side without a texture grid, or a packed view into another Mob's
        rows, keeps the row-by-row pairing.
        """
        sides = (mine, theirs)
        for side in sides:
            if (
                side.num_texture_points < 1
                or side.data_sub_inds is not None
                or side.grid.data_sub_inds is not None
                or side.border_grid.data_sub_inds is not None
                or side.grid.location.shape[-2]
                != side.location.shape[-2] * side.num_texture_points
            ):
                return
        width = max(side.grid_width for side in sides)
        height = max(side.grid_height for side in sides)
        for side in sides:
            if (side.grid_width, side.grid_height) != (width, height):
                side._set_texture_grid_resolution(
                    width, height, _resample_texels_as_drawn
                )

    @staticmethod
    def _reconcile_grid_members(mine, theirs):
        """Pad whichever surface holds fewer grids with whole grids.

        A surface's grid component holds one ``grid_width * grid_height``
        block per member -- several for a ``from_batches`` pack or a point
        cloud's dots, one for a lone surface. Left to the generic padding, the
        component was padded ONE ROW at a time, which spreads the new rows
        through every member's grid: a pack of 3 spheres becoming 5 had grid
        blocks of 294, 293 and 293 rows where a sphere has 176, so the morph
        drew scrambled grids and rendering it raised, and a lone sphere
        becoming a pack ended as one surface stitched across all of them.

        The added grids collapse onto the last point of the grid they repeat,
        as every other padded object does (``_expand_n_batch``), and the short
        side is described as a pack from here on so that what ends the morph
        indexes like its target. The pack root's own rows, one per member, are
        padded by the caller.
        """
        per_grid = mine.grid_width * mine.grid_height
        counts = [side.grid.location.shape[-2] // per_grid for side in (mine, theirs)]
        if counts[0] == counts[1] or 0 in counts:
            return
        short, count, target_count = (
            (mine, counts[0], counts[1])
            if counts[0] < counts[1]
            else (theirs, counts[1], counts[0])
        )
        grid = short.grid
        device = grid.location.device
        if grid.parent_batch_sizes is None:
            grid.parent_batch_sizes = torch.full(
                (count,), per_grid, dtype=torch.long, device=device
            )
        if short.parent_batch_sizes is None:
            # The compressed encoding ``pack_animatable_rows`` gives a pack's
            # root: one entry holding the member count.
            short.parent_batch_sizes = torch.tensor(
                (count,), dtype=torch.long, device=device
            )
            short.singleton_batch_indexing = True
        grid._expand_n_batch(target_count - count, points_per_object=per_grid)
        short._memory_per_timestep_cache = None

    @staticmethod
    def _describe_as_pack(circuit):
        """Give a circuit its pack encoding, if nothing has yet.

        A lone circuit carries no ``parent_batch_sizes`` and needs none: it is
        one member. The encoding is the one ``batch_mobs`` writes -- the member
        count on the circuit, and on each component how many of its rows belong
        to each member -- so a circuit described here is indexed, scaled and
        padded like any other pack.
        """
        count = circuit.location.shape[-2]
        if circuit.parent_batch_sizes is None:
            circuit.parent_batch_sizes = torch.tensor((count,), dtype=torch.long)
            circuit.singleton_batch_indexing = True
        for component in circuit.components:
            rows = component.location.shape[-2]
            if component.parent_batch_sizes is None and rows % count == 0:
                component.parent_batch_sizes = torch.full(
                    (count,), rows // count, dtype=torch.long
                )

    def _reconcile_circuit_members(self, mine, theirs):
        """Describe and pad two circuits as packs, when either one is a pack.

        A lone shape becoming the glyphs of a Text ends the morph holding one
        row per glyph. Left undescribed it was still a lone circuit by every
        account but its rows: indexing it, or scaling it, raised, and so did
        the next ``become`` -- ``Square`` to ``Text`` to anything.

        The texture grids are padded here, a whole grid per added member, for
        the reason :meth:`_reconcile_grid_members` gives; padded row by row, a
        painted shape's texels would run together across the members.

        Returns whether the two are described as packs now.
        """
        sides = (mine, theirs)
        if all(side.parent_batch_sizes is None for side in sides) or any(
            node.data_sub_inds is not None
            for side in sides
            for node in (side, *side.components)
        ):
            return False
        counts = [side.location.shape[-2] for side in sides]
        if 0 in counts:
            return False
        for side in sides:
            self._describe_as_pack(side)
        short, target_count = (
            (mine, counts[1]) if counts[0] < counts[1] else (theirs, counts[0])
        )
        count = min(counts)
        for grid in (short.grid, short.border_grid):
            rows = grid.location.shape[-2]
            # A lone texel is one row every member reads, and stays that.
            if rows > 1 and rows % count == 0:
                grid._expand_n_batch(
                    target_count - count, points_per_object=rows // count
                )
        return True

    def _pair_circuit_members(self, mine, theirs, counts, minimize_movement):
        """Settle which member of ``mine`` becomes which member of ``theirs``.

        Both are packs of one member count by now, the short side padded.
        ``counts`` is how many members each had before. Notes on ``mine`` which
        of its members end as the target's own (``_morph_members``), in the
        target's order: the rest are padding that has shrunk away, and
        ``text[1]`` after ``"hello"`` became ``"abc"`` was one of those.

        With ``minimize_movement`` the target's members are first re-paired
        with the nearest of ``mine``. A member is its outline and its texels as
        much as its row. Only the rows used to move, so glyphs still travelled
        to their old counterparts, and ended there wearing the colour, and
        turning about the point, of another glyph.
        """
        my_count, their_count = counts
        total = max(counts)
        # Where ``_expand_n_batch`` and ``align_part_lists`` put each original
        # member when they pad: the first slot that repeats it.
        kept = [-(-i * total // their_count) for i in range(their_count)]
        if minimize_movement and total > 1:
            my_kept = [-(-i * total // my_count) for i in range(my_count)]
            order = self._nearest_member_order(mine, my_kept, theirs, kept, total)
            permutation = torch.tensor(order, dtype=torch.long)
            theirs._permute_object_batch(permutation.to(theirs.location.device), 1)
            for grid in (theirs.grid, theirs.border_grid):
                texels = grid.location.shape[-2] // total
                if texels and grid.location.shape[-2] == texels * total:
                    grid._permute_object_batch(
                        permutation.to(grid.location.device), texels
                    )
            # The outlines are padded, and so re-paired, further on
            # (``_align_cubic_geometry``).
            theirs.control_points.__dict__["_morph_member_order"] = order
            slot_of = {member: slot for slot, member in enumerate(order)}
            kept = [slot_of[member] for member in kept]
        object.__setattr__(
            mine, "_morph_members", None if kept == list(range(total)) else kept
        )

    @staticmethod
    def _nearest_member_order(mine, my_kept, theirs, their_kept, total):
        """The member of ``theirs`` to put in each slot, closest pairs together.

        Only members that were there before padding are matched by distance.
        Padding has no place of its own, so it goes where a partner is missing.
        """
        my_points = cast_to_tensor(mine.location)[0][my_kept]
        their_points = cast_to_tensor(theirs.location)[0][their_kept]
        rows, columns = linear_sum_assignment(
            torch.cdist(my_points, their_points).cpu().numpy()
        )
        order = [None] * total
        for row, column in zip(rows, columns):
            order[my_kept[row]] = their_kept[column]
        used = set(order)
        spare = iter(member for member in range(total) if member not in used)
        return [next(spare) if member is None else member for member in order]

    def _align_cubic_geometry(self, mine, theirs):
        def get_sub_circuits(value):
            starts = (
                (
                    (value[..., 0, :] - value.roll(1, -3)[..., -1, :]).abs().sum(-1)
                    > 1e-6
                )
                .nonzero(as_tuple=False)
                .flatten()
                .tolist()
            )
            if not starts:
                return [value]
            return [
                value[
                    starts[index] : starts[index + 1]
                    if index + 1 < len(starts)
                    else value.shape[-3]
                ]
                for index in range(len(starts))
            ]

        def get_parent_circuits(mob):
            segments = unsquish(mob.location, -2, 4).squeeze(0)
            sizes = mob.parent_batch_sizes
            if sizes is None:
                return [segments]
            if (
                bool((sizes % 4 != 0).any())
                or int(sizes.sum()) != mob.location.shape[-2]
            ):
                raise RuntimeError(
                    "parent_batch_sizes does not match cubic control points"
                )
            return list(segments.split((sizes // 4).tolist(), dim=-3))

        had_parent_batches = (
            mine.parent_batch_sizes is not None or theirs.parent_batch_sizes is not None
        )
        my_parents = get_parent_circuits(mine)
        their_parents = get_parent_circuits(theirs)
        # Which member goes in each slot, when ``_pair_circuit_members`` has
        # re-paired them. Padding takes its shape from the counterpart it ends
        # up beside.
        order = theirs.__dict__.pop("_morph_member_order", None)
        difference = len(their_parents) - len(my_parents)
        if difference < 0:
            counterparts = my_parents
            if order is not None:
                slots = sorted(range(len(order)), key=order.__getitem__)
                counterparts = [my_parents[slot] for slot in slots]
            their_parents = theirs._expand_n_list(
                their_parents, -difference, counterparts=counterparts
            )
        if order is not None:
            their_parents = [their_parents[member] for member in order]
        if difference > 0:
            my_parents = mine._expand_n_list(
                my_parents, difference, counterparts=their_parents
            )

        my_parent_batches = []
        their_parent_batches = []
        parent_batch_sizes = []
        for my_parent, their_parent in zip(my_parents, their_parents):
            my_paths = get_sub_circuits(my_parent)
            their_paths = get_sub_circuits(their_parent)
            difference = len(their_paths) - len(my_paths)
            if difference > 0:
                my_paths = mine._expand_n_list(
                    my_paths, difference, counterparts=their_paths
                )
            elif difference < 0:
                their_paths = theirs._expand_n_list(
                    their_paths, -difference, counterparts=my_paths
                )

            aligned_mine = []
            aligned_theirs = []
            for my_path, their_path in zip(my_paths, their_paths):
                difference = their_path.shape[-3] - my_path.shape[-3]
                if difference > 0:
                    my_path = mine._expand_n_tensor(my_path, difference)
                elif difference < 0:
                    their_path = theirs._expand_n_tensor(their_path, -difference)
                aligned_mine.append(my_path)
                aligned_theirs.append(their_path)
            my_batch = torch.cat(aligned_mine, dim=-3)
            their_batch = torch.cat(aligned_theirs, dim=-3)
            my_parent_batches.append(my_batch)
            their_parent_batches.append(their_batch)
            parent_batch_sizes.append(my_batch.shape[-3] * 4)

        segment_count = sum(parent_batch_sizes) // 4
        my_count = mine.location.shape[-2] // 4
        their_count = theirs.location.shape[-2] // 4
        if segment_count > my_count:
            mine._expand_n_batch(segment_count - my_count)
        if segment_count > their_count:
            theirs._expand_n_batch(segment_count - their_count)
        mine._setattr_and_rebatch_without_record(
            "location",
            squish(torch.cat(my_parent_batches, dim=-3), -3, -2).unsqueeze(0),
        )
        theirs._setattr_and_rebatch_without_record(
            "location",
            squish(torch.cat(their_parent_batches, dim=-3), -3, -2).unsqueeze(0),
        )
        if had_parent_batches:
            reference = (
                mine.parent_batch_sizes
                if mine.parent_batch_sizes is not None
                else theirs.parent_batch_sizes
            )
            metadata = torch.tensor(
                parent_batch_sizes,
                dtype=reference.dtype,
                device=reference.device,
            )
            mine.parent_batch_sizes = metadata
            theirs.parent_batch_sizes = metadata.clone()

    def _prepare_same_kind_node(self, mine, theirs, minimize_movement):
        if mine._morph_family == "grid":
            self._reconcile_grid_pair(mine, theirs)
        elif mine._morph_family == "bezier":
            self._reconcile_texture_grids(mine, theirs)
            member_counts = [side.location.shape[-2] for side in (mine, theirs)]
            packed = self._reconcile_circuit_members(mine, theirs)

        my_children = mine.get_non_component_children()
        their_children = theirs.get_non_component_children()
        difference = len(their_children) - len(my_children)
        if difference > 0:
            mine.scene.timeline_manager.refuse_new_parts(mine, difference)
            mine._expand_n_children(difference, counterparts=their_children)
        elif difference < 0:
            theirs._expand_n_children(
                -difference, counterparts=my_children, pads_target=True
            )

        if mine.num_points_per_object == 4:
            self._align_cubic_geometry(mine, theirs)
        else:
            difference = (
                theirs.location.shape[-2] - mine.location.shape[-2]
            ) // mine.num_points_per_object
            if difference > 0:
                mine._expand_n_batch(difference)
            elif difference < 0:
                theirs._expand_n_batch(-difference)
            if mine._morph_family == "bezier":
                if packed:
                    self._pair_circuit_members(
                        mine, theirs, member_counts, minimize_movement
                    )
            elif minimize_movement:
                theirs._reorder_batch_to_minimize_movement(mine)

    @staticmethod
    def _path_starts(mob):
        """Which segments of a mob of cubic control points start a new path."""
        points = unsquish(mob.location, -2, 4)[0]
        count = points.shape[0]
        previous = torch.arange(-1, count - 1)
        sizes = mob.parent_batch_sizes
        lengths = torch.tensor([count]) if sizes is None else sizes.cpu() // 4
        ends = lengths.cumsum(0)
        occupied = lengths > 0
        # The first segment of each member follows its last.
        previous[(ends - lengths)[occupied]] = ends[occupied] - 1
        gaps = points[:, 0] - points[previous.to(points.device), -1]
        return gaps.abs().sum(-1) > 1e-6

    @classmethod
    def _rows_correspond(cls, mine, theirs):
        """Whether ``mine`` can morph into ``theirs`` on the rows it has.

        True when both, and each of their components, hold equally many points
        in equal paths, so that nothing has to be padded.
        """
        if mine.location.shape[-2] != theirs.location.shape[-2]:
            return False
        if mine.num_points_per_object == 4:
            count = mine.location.shape[-2]
            sizes = [
                [count]
                if side.parent_batch_sizes is None
                else side.parent_batch_sizes.tolist()
                for side in (mine, theirs)
            ]
            if (
                sizes[0] != sizes[1]
                or sum(sizes[0]) != count
                or not torch.equal(cls._path_starts(mine), cls._path_starts(theirs))
            ):
                return False
        return len(mine.components) == len(theirs.components) and all(
            cls._rows_correspond(*pair)
            for pair in zip(mine.components, theirs.components)
        )

    def _keep_what_was_drawn(self, mine, theirs):
        """Before ``mine`` is given other rows in place, set its history aside.

        A morph into something with more points pads ``mine``, which takes new
        rows, and what was recorded on the old ones was lost with them: a move
        that had finished before the morph never played, and the Mob stood where
        it ended from the first frame. ``detach_history`` leaves the earlier
        frames to a clone, while ``mine`` stays the object it is.
        """
        if (
            mine.scene.timeline_manager.is_replaying()
            or not mine.is_spawned()
            or mine.is_despawned()
            # One of these is drawn by the Mob it belongs to, which came first.
            or any(
                component is mine
                for parent in mine.parents
                for component in parent.components
            )
            or any(node.data_sub_inds is not None for node in mine.get_descendants())
            or self._rows_correspond(mine, theirs)
        ):
            return
        mine.detach_history()

    def _record_same_kind_morph(
        self,
        mine,
        theirs,
        *,
        minimize_movement,
        strategy,
        replacement_allowed,
    ):
        am = mine.animation_manager
        if not replacement_allowed:
            self._keep_what_was_drawn(mine, theirs)
        with Seq(animation_manager=am):
            with (
                Off(spawn_at_end=False, animation_manager=am),
                NoExtra(priority_level=1, animation_manager=am),
            ):
                self._prepare_same_kind_node(mine, theirs, minimize_movement)

            my_children = mine.get_non_component_children()
            their_children = theirs.get_non_component_children()
            with Sync(animation_manager=am):
                if minimize_movement and my_children:
                    my_locations = torch.stack(
                        [
                            mid_point(child.location, -2).squeeze()
                            for child in my_children
                        ]
                    )
                    their_locations = torch.stack(
                        [
                            mid_point(child.location, -2).squeeze()
                            for child in their_children
                        ]
                    )
                    row_inds, column_inds = linear_sum_assignment(
                        torch.cdist(my_locations, their_locations).cpu().numpy()
                    )
                    child_pairs = [
                        (my_children[i], their_children[j])
                        for i, j in zip(row_inds, column_inds)
                    ]
                else:
                    child_pairs = list(zip(my_children, their_children))

                settled = [
                    (
                        self._dispatch_become(
                            my_child,
                            their_child,
                            minimize_movement=minimize_movement,
                            strategy=strategy,
                            replacement_allowed=replacement_allowed,
                        ),
                        their_child,
                    )
                    for my_child, their_child in child_pairs
                ]
                for my_component, their_component in zip(
                    list(mine.components), list(theirs.components)
                ):
                    # Surface grid rows are a fixed UV topology, not an
                    # unordered point batch. Reordering a collapsed grid by
                    # distance makes every assignment equally good and
                    # scrambles the target's triangle adjacency. A circuit's
                    # texels are such a grid too, and its members are already
                    # paired, whole (``_pair_circuit_members``).
                    component_minimize_movement = (
                        minimize_movement
                        and mine._morph_family not in ("grid", "bezier")
                    )
                    self._dispatch_become(
                        my_component,
                        their_component,
                        minimize_movement=component_minimize_movement,
                        strategy=strategy,
                        replacement_allowed=replacement_allowed,
                    )

                values = {
                    attr: getattr(theirs, attr)
                    for attr in mine.animatable_attrs
                    if hasattr(mine, attr) and hasattr(theirs, attr)
                }
                if values:
                    mine.set_non_recursive(**values)

            with (
                Off(spawn_at_end=False, animation_manager=am),
                NoExtra(priority_level=1, animation_manager=am),
            ):
                mine._adopt_structural_attrs(theirs)
                self._settle_children(
                    mine, theirs, settled, drop_surplus=replacement_allowed
                )
                # A frame being replayed only shows the hierarchy as authored.
                if not mine.scene.timeline_manager.is_replaying():
                    mine._stand_for_morph_target(
                        theirs, {id(theirs_): result for result, theirs_ in settled}
                    )
        return mine

    @staticmethod
    def _settle_children(mine, theirs, settled, *, drop_surplus):
        """Leave ``mine`` with the target's children, in the target's order.

        ``settled`` pairs each child of ``mine`` with the target child it was
        morphed into. One that shrank away has nothing left to draw: it leaves
        the hierarchy and the video. Where the morph must keep this Mob's rows
        and parts (``drop_surplus=False``) it stays, behind the others and marked
        so that nothing takes it for a part of what the Mob now is. It then
        waits inside the box of the others: measured where it shrank, it kept a
        shorter formula as wide as the longer one it had been.
        """
        by_target = {id(their_child): result for result, their_child in settled}
        kept, surplus = [], []
        for their_child in theirs.get_non_component_children():
            result = by_target.get(id(their_child))
            if result is None:
                continue
            pads = bool(their_child.__dict__.get("_is_morph_padding"))
            (surplus if pads else kept).append(result)
        order = kept + surplus
        current = mine.get_non_component_children()
        if {id(child) for child in current} != {id(child) for child in order}:
            return
        if surplus and not drop_surplus and kept:
            low = functools.reduce(
                torch.minimum, [part.get_bounding_box_min() for part in kept]
            )
            high = functools.reduce(
                torch.maximum, [part.get_bounding_box_max() for part in kept]
            )
            for part in surplus:
                center = part.get_center()
                inside = torch.maximum(torch.minimum(center, high), low)
                part.set_location(part.location + (inside - center))
        if mine.scene.timeline_manager.is_replaying():
            return
        for part in kept:
            part.__dict__.pop("_is_morph_padding", None)
        for part in surplus:
            part.__dict__["_is_morph_padding"] = True
            if drop_surplus:
                parents = list(part.parents)
                MobMorphMixin._detach_from_parents(part)
                _keep_pass_parents(part, parents)
                part.despawn(animate=False)
        if drop_surplus and surplus:
            order = kept
        elif all(child is wanted for child, wanted in zip(current, order)):
            return
        mine._replace_non_component_children(order)
        bump_hierarchy_version()

    def _splice_replacement(self, source, replacement, *, carry_identity=True):
        """Put ``replacement`` in every slot ``source`` holds in its parents.

        ``carry_identity`` also records that ``replacement`` now stands where
        ``source`` stood, for the object-ID pass (:func:`_link_stand_in`). It
        is False only where ``source`` is a target-side template being swapped
        for the morph result that already carries the source's identity.
        """
        parents = list(source.parents)
        if carry_identity:
            _link_stand_in(source, replacement)
            _keep_pass_parents(source, parents)
        for parent in parents:
            children = [
                replacement if child is source else child for child in parent.children
            ]
            parent.replace_children(children)
            parent.components = [
                replacement if component is source else component
                for component in parent.components
            ]
            for name, value in list(parent.__dict__.items()):
                if name in _HIERARCHY_ATTRS:
                    continue
                swapped = _with_reference_swapped(value, source, replacement)
                if swapped is not value:
                    object.__setattr__(parent, name, swapped)
        return replacement

    def _morphs_through_stand_in(self):
        """Whether ``become`` morphs a copy of this Mob instead of detaching it.

        True when the subtree holds a packed selection -- ``text[0]``, a
        ``get_segment``, a Group of either -- whose rows its pack shares.
        """
        return any(node.data_sub_inds is not None for node in self.get_descendants())

    def _morph_stand_in(self):
        """A copy of this Mob, drawn as it is drawn, for ``become`` to morph."""
        return self.clone(spawn=False)

    def _leave_updaters_behind(self):
        """Stop the updaters of this Mob, which ``become`` is about to replace.

        What an updater writes is not recorded, so a morph recorded over it would
        start from where the Mob was before: a label that followed a dot jumped
        back to where it had been when the updater was added. Removing the
        updater records where it has brought the Mob.
        """
        timeline = self.scene.timeline_manager
        updaters = timeline.function_timeline.updaters
        if not updaters or timeline.is_running_updater() or timeline.is_replaying():
            return
        members = {id(mob) for mob in self.get_descendants()}
        running = [
            index
            for index, event in enumerate(updaters)
            if event.time.end_event is None and id(event.caller) in members
        ]
        if not running:
            return
        for index in running:
            self.remove_updater(index)
        described = " and ".join(_describe_updater(updaters[i]) for i in running)
        them, stop = ("it", "stops") if len(running) == 1 else ("them", "stop")
        warnings.warn(
            f"{described[0].upper()}{described[1:]} {stop} here: become() replaces the Mob with the one it "
            f"returns, which has no updaters. To keep {them} going, add {them} to "
            "the returned Mob (mob = mob.become(...), then mob.add_updater(...)); "
            f"if {them} should stop, call remove_updater() before become().",
            DespawnedMobWarning,
            stacklevel=_user_stacklevel(),
        )

    def _location_rows(self):
        """The ``location`` rows of this Mob and everything below it, each once."""
        location = self.scene.timeline_manager.attr_to_timeline["location"]
        rows = [
            attr_ranges_for_mob(location, mob).tensor()
            for mob in self.get_descendants()
            if mob.id in location.mob_id_to_inds
        ]
        return torch.unique(torch.cat(rows)) if rows else torch.empty(0).long()

    def _carry_motion_to(self, stand_in, start, rows=None):
        """Keep a move of this Mob that is still running going on ``stand_in``.

        ``stand_in`` was made from this Mob as its animations will leave it, and
        is on screen in its place, or beside it, from ``start``, which one started
        earlier in the same ``Sync`` or ``Lag`` may not have reached the end of.
        ``rows`` are this Mob's :meth:`_location_rows`, if they were read before
        ``stand_in`` became part of it.
        """
        timeline = self.scene.timeline_manager
        location = timeline.attr_to_timeline["location"]
        if rows is None:
            rows = self._location_rows()
        if not rows.numel():
            return
        timeline.carry_unfinished(
            stand_in,
            [
                (mob, "location", rows)
                for mob in stand_in.get_descendants()
                if mob.id in location.mob_id_to_inds
            ],
            start,
            {mob.id for mob in self.get_descendants()},
        )

    @staticmethod
    def _capture_parent_slots(source):
        slots = []
        for parent in list(source.parents):
            slots.append(
                (
                    parent,
                    [
                        index
                        for index, child in enumerate(parent.children)
                        if child is source
                    ],
                    [
                        index
                        for index, component in enumerate(parent.components)
                        if component is source
                    ],
                    [
                        name
                        for name, value in list(parent.__dict__.items())
                        if value is source
                    ],
                )
            )
        return slots

    @staticmethod
    def _fill_captured_parent_slots(slots, replacement):
        for parent, child_indices, component_indices, attr_names in slots:
            children = list(parent.children)
            for index in child_indices:
                children[index] = replacement
            parent.replace_children(children)

            components = list(parent.components)
            for index in component_indices:
                components[index] = replacement
            parent.components = components
            for name in attr_names:
                object.__setattr__(parent, name, replacement)
        return replacement

    @staticmethod
    def _fit_bbox(mob, reference):
        size = mob.get_bounding_box_size()
        target_size = reference.get_bounding_box_size().to(size)
        epsilon = torch.finfo(size.dtype).eps
        scale = torch.ones_like(size)
        valid = (size > epsilon) & (target_size > epsilon)
        scale[valid] = target_size[valid] / size[valid]
        mob.scale(scale)
        mob.move_center_to(reference.get_center())
        return mob

    def _prepare_piecewise_dissolve(self, source, replacement, target):
        source_parts = source.get_non_component_children()
        replacement_parts = replacement.get_non_component_children()
        target_parts = target.get_non_component_children()
        piecewise = (
            source._morph_family is None
            and target._morph_family is None
            and source_parts
            and target_parts
        )
        if not piecewise:
            self._fit_bbox(replacement, source)
            # A SCALAR, NOT ``zeros_like(root.opacity)``. This ``set`` recurses,
            # and on a packed Mob the root carries one opacity row per member
            # while its descendants carry one per point -- so a tensor shaped
            # like the root's meets a descendant of a different width and the
            # subtraction that records the change raises. Every dissolve into a
            # Text or a Tex hit it. A scalar broadcasts to whatever each
            # descendant's rows are.
            replacement.set(opacity=0.0)
            return False

        for index, part in enumerate(replacement_parts):
            source_part = source_parts[
                (index * len(source_parts)) // len(replacement_parts)
            ]
            self._fit_bbox(part, source_part)
            part.set(opacity=0.0)
        replacement.set_non_recursive(opacity=torch.zeros_like(replacement.opacity))
        return True

    def _animate_source_dissolve(self, source, target, piecewise):
        source_parts = source.get_non_component_children()
        target_parts = target.get_non_component_children()
        if piecewise:
            for index, part in enumerate(source_parts):
                target_part = target_parts[
                    (index * len(target_parts)) // len(source_parts)
                ]
                self._fit_bbox(part, target_part)
                part.set(opacity=0.0)
            source.set_non_recursive(opacity=torch.zeros_like(source.opacity))
        else:
            self._fit_bbox(source, target)
            source.set(opacity=0.0)

    @staticmethod
    def _lone_object(node):
        """``(object, containers above it)`` for what ``node`` stands for.

        ``node`` itself if it is not a pure grouping node; otherwise the one
        object it holds, found by walking down through pure grouping nodes,
        with the grouping nodes strictly between, outermost first. ``(None,
        [])`` when a grouping node holds no object or several.
        """
        from algan.rendering.pass_identity import is_container

        if not is_container(node):
            return node, []
        found, pending, via = [], [node], {}
        while pending and len(found) < 2:
            parent = pending.pop()
            for child in parent.get_non_component_children():
                via[id(child)] = parent
                (pending if is_container(child) else found).append(child)
        if len(found) != 1:
            return None, []
        chain, step = [], via[id(found[0])]
        while step is not node:
            chain.append(step)
            step = via[id(step)]
        return found[0], chain[::-1]

    @staticmethod
    def _link_dissolve_identity(source, replacement, *, spliced):
        """Record, for the object-ID pass, who a dissolve's replacement is.

        Two pure grouping nodes are paired part by part, the way the
        dissolve animates them -- source part ``i`` of ``S`` fades toward
        replacement part ``i * R // S`` -- made one-to-one: the first source
        part to reach a replacement part is paired with it, and a surplus part
        on either side is another object, keeping its own ID and
        ``pass_index`` as a hierarchy morph's sinks and surrogates do. Any
        other pair is one object each side, looking through a grouping node
        that holds a single object (:meth:`_lone_object`): that object
        continues as the other side's, and a composite is never split into
        its parts. A side holding several objects hands on its tag only.

        Spliced (the replacement takes ``source``'s place), each source-side
        object is linked to its counterpart and hands it its ``pass_index``,
        the tags of the grouping nodes above it first so the nearest wins; the
        caller splices the root itself. Unspliced, the replacement stays
        beside ``source`` and resolves through its own hierarchy: a
        counterpart object is linked to its source object, and otherwise the
        replacement node reaches its source node's tags through
        ``_pass_tag_parents``, a tags-only route. See :func:`_link_stand_in`.
        """
        from algan.rendering.pass_identity import is_container

        if not spliced:
            replacement._pass_tag_parents = (source,)
        pending = [(source, replacement)]
        while pending:
            part, counterpart = pending.pop()
            is_root = part is source
            if is_container(part) and is_container(counterpart):
                if not is_root:
                    if spliced:
                        _link_stand_in(part, counterpart)
                    else:
                        counterpart._pass_tag_parents = (part,)
                parts = part.get_non_component_children()
                counterparts = counterpart.get_non_component_children()
                taken = set()
                for index, child in enumerate(parts if counterparts else ()):
                    other = counterparts[(index * len(counterparts)) // len(parts)]
                    if id(other) not in taken:
                        taken.add(id(other))
                        pending.append((child, other))
                continue
            obj, chain = MobMorphMixin._lone_object(part)
            other, _ = MobMorphMixin._lone_object(counterpart)
            if not spliced:
                if obj is not None and other is not None:
                    _link_stand_in(other, obj, carry_tag=False)
                elif not is_root:
                    counterpart._pass_tag_parents = (part,)
                continue
            if not is_root:
                if is_container(part):
                    # Its tag; linked only if the counterpart is a grouping
                    # node too, which here it is not.
                    _link_stand_in(part, counterpart)
                elif other is None and part._pass_index is not None:
                    counterpart._pass_index = part._pass_index
            if obj is not None and other is not None:
                for node in chain:
                    if node._pass_index is not None:
                        other._pass_index = node._pass_index
                _link_stand_in(obj, other)

    def _record_dissolve(
        self,
        source,
        target,
        *,
        minimize_movement,
        replacement_allowed,
    ):
        from algan.rendering.pass_identity import is_container

        am = source.animation_manager
        if replacement_allowed:
            source._leave_updaters_behind()
        elif am.scene.timeline_manager.is_replayed_over(source):
            warnings.warn(
                f"An updater turned {source._describe()} into "
                f"{target._describe()} while frames were being rendered. That "
                "is another kind of Mob, which has to be built before the "
                f"render, so nothing is drawn in place of the {source._describe()} "
                "in those frames. Spawn both beforehand and have the updater set "
                "their opacity instead.",
                UnsupportedFeatureWarning,
                stacklevel=_user_stacklevel(),
            )
        replacement = target.clone(add_to_scene=False, spawn=False)
        with Off(animation_manager=am):
            piecewise = self._prepare_piecewise_dissolve(source, replacement, target)
            self._note_laid_out(replacement, source, attrs=("location", "basis"))
            self._register_hierarchy_for_render(replacement)
            if not replacement_allowed:
                self._link_dissolve_identity(source, replacement, spliced=False)
            elif is_container(source):
                # The root first, so a member's own tag, handed on after,
                # outranks the group's that the splice carries.
                self._splice_replacement(source, replacement)
                self._link_dissolve_identity(source, replacement, spliced=True)
            else:
                # The object first, so that the link to what it continues as
                # -- the replacement, or the one object a replacement Group
                # holds -- is the one the splice finds already made.
                self._link_dissolve_identity(source, replacement, spliced=True)
                self._splice_replacement(source, replacement)

        with Seq(animation_manager=am):
            start = am.context.timespan.get_current_time()
            with (
                Off(spawn_at_end=False, animation_manager=am),
                NoExtra(priority_level=1, animation_manager=am),
            ):
                replacement.spawn(animate=False)
            source._carry_motion_to(replacement, start)
            with Sync(animation_manager=am):
                self._animate_source_dissolve(source, target, piecewise)
                # The replacement is a copy of the target: each part has its
                # own to become, and the parts of one shrunk to a point are all
                # equally near each other.
                self._record_same_kind_morph(
                    replacement,
                    target,
                    minimize_movement=False,
                    strategy="auto",
                    replacement_allowed=True,
                )
            with (
                Off(spawn_at_end=False, animation_manager=am),
                NoExtra(priority_level=1, animation_manager=am),
            ):
                source.despawn(animate=False)
        if not replacement_allowed and not am.scene.timeline_manager.is_replaying():
            source._note_replaced_by(replacement, returned=False)
        return replacement if replacement_allowed else source

    def _record_pn_morph(
        self,
        source,
        target,
        *,
        minimize_movement,
    ):
        from algan.animatable_base.morph_conversions import (
            convert_to_pn_soup,
            get_morph_conversion,
        )

        am = source.animation_manager
        source._leave_updaters_behind()
        source_conversion = get_morph_conversion(source._morph_family)
        target_conversion = get_morph_conversion(target._morph_family)
        source_soup = convert_to_pn_soup(source, add_to_scene=False)
        target_soup = convert_to_pn_soup(target, add_to_scene=False)
        self._note_laid_out(source_soup, source)
        # The two soups are diced as one primitive, so they have to agree on
        # the bound: the finer of the two, which cannot over-relax either.
        pixel_tolerance = min(
            source_soup.render_tolerance_pixels, target_soup.render_tolerance_pixels
        )
        source_soup.render_tolerance_pixels = pixel_tolerance
        target_soup.render_tolerance_pixels = pixel_tolerance

        difference = (
            target_soup.location.shape[-2] - source_soup.location.shape[-2]
        ) // 3
        if difference > 0:
            source_soup._expand_n_batch(difference)
        elif difference < 0:
            target_soup._expand_n_batch(-difference)

        # The soups are paired triangle by triangle, and by default that pairing
        # was the order they happened to be built in -- so a solid morphing into
        # a solid tore into visibly separated strips while independent triangles
        # crossed each other on their way to unrelated counterparts. Pairing
        # each with its nearest counterpart keeps the surface together.
        #
        # It is a Hungarian solve over an N x N distance matrix, so it is capped
        # rather than unconditional. Measured on this CPU: 0.07s at 1024
        # triangles, 0.66s at 2048, 0.97s at 2500, 2.2s at 3200, 3.3s at 4096 --
        # a 2x in size costs 5-6x in time. The cap sits where a morph still pays
        # about a second, and covers every solid measured (Sphere 462, Torus
        # 1716, a Square's triangulation 2178) while leaving out text-sized
        # soups (Text("hello") is 4379) where the solve runs away.
        triangles = source_soup.location.shape[-2] // 3
        if minimize_movement or triangles <= self._REORDER_TRIANGLE_CAP:
            target_soup._reorder_batch_to_minimize_movement(source_soup)
        else:
            get_logger().log(
                PERF,
                "become: %d triangles is over the %d cap for proximity pairing; "
                "the morph may show seams. Pass minimize_movement=True to pair "
                "anyway.",
                triangles,
                self._REORDER_TRIANGLE_CAP,
            )

        replacement = target.clone(add_to_scene=False, spawn=False)
        target_border = None
        if target_conversion.post_animate is not None and hasattr(
            replacement, "stroke_width"
        ):
            target_border = target.stroke_width.clone()
            replacement.set_non_recursive(
                stroke_width=torch.zeros_like(replacement.stroke_width)
            )

        self._register_hierarchy_for_render(source_soup)
        self._register_hierarchy_for_render(replacement)
        # The soup draws the morph frames of ``source``, which the splice
        # below hands on to ``replacement``: one object throughout.
        _link_stand_in(source_soup, source, carry_tag=False)
        self._splice_replacement(source, replacement)

        source_has_border = (
            source_conversion.pre_animate is not None
            and hasattr(source, "stroke_width")
            and bool((source.stroke_width.abs() > 1e-8).any())
        )
        target_has_border = target_border is not None and bool(
            (target_border.abs() > 1e-8).any()
        )
        border_fraction = 0.3
        border_phases = int(source_has_border) + int(target_has_border)
        morph_fraction = 1.0 - border_fraction * border_phases
        if morph_fraction <= 0:
            morph_fraction = 0.4
        unit = am.context.runtime_per_part

        with Seq(animation_manager=am):
            if source_has_border:
                with Sync(
                    runtime=border_fraction * unit,
                    easing=easings.identity,
                    animation_manager=am,
                ):
                    source_conversion.pre_animate(source, target)
            with (
                Off(spawn_at_end=False, animation_manager=am),
                NoExtra(priority_level=1, animation_manager=am),
            ):
                start = am.context.timespan.get_current_time()
                source.despawn(animate=False)
                source_soup.spawn(animate=False)
            source._carry_motion_to(source_soup, start)
            with Sync(runtime=morph_fraction * unit, animation_manager=am):
                values = {
                    attr: getattr(target_soup, attr)
                    for attr in source_soup.animatable_attrs
                    if hasattr(source_soup, attr) and hasattr(target_soup, attr)
                }
                source_soup.set_non_recursive(**values)
            with (
                Off(spawn_at_end=False, animation_manager=am),
                NoExtra(priority_level=1, animation_manager=am),
            ):
                source_soup.despawn(animate=False)
                replacement.spawn(animate=False)
            if target_has_border:
                with Sync(
                    runtime=border_fraction * unit,
                    easing=easings.identity,
                    animation_manager=am,
                ):
                    target_conversion.post_animate(replacement, target)
        return replacement

    @staticmethod
    def _structural_members(source, source_primitives, source_hierarchy):
        """The structural nodes strictly between ``source`` and its primitives.

        ``[(node, {primitive indices below it}, depth)]``, deepest first, read
        before the morph rearranges anything; ``depth`` counts the steps up to
        ``source``. Each primitive is walked up through the parent that
        belongs to ``source``'s hierarchy, so a Mob also parented elsewhere is
        still counted where the author put it in ``source``.
        """
        hierarchy_ids = {id(mob) for mob in source_hierarchy}
        members = {}
        depths = {}
        for index, primitive in enumerate(source_primitives):
            chain, node = [], primitive
            while node is not None and node is not source:
                node = next(
                    (
                        parent
                        for parent in getattr(node, "parents", None) or ()
                        if id(parent) in hierarchy_ids
                    ),
                    None,
                )
                if node is None or _identity_contains(chain, node):
                    chain = None
                    break
                if node is not source:
                    chain.append(node)
            for steps, node in enumerate(reversed(chain or ()), start=1):
                members.setdefault(id(node), set()).add(index)
                depths.setdefault(id(node), steps)
        # A parent precedes its descendants in a traversal, so the reverse
        # lists every node after all of those below it.
        return [
            (node, members[id(node)], depths[id(node)])
            for node in reversed(source_hierarchy)
            if id(node) in members
        ]

    @staticmethod
    def _hand_on_structure_identity(
        source,
        final_root,
        final_ids,
        structure,
        source_primitives,
        paired,
        external_parents,
        grown_results=(),
        source_object=None,
    ):
        """Record, for the object-ID pass, what the source's structure became.

        The pairs are linked already: a replacement's splice carries its
        source primitive's ``pass_index``. What a hierarchy morph also retires
        is structure -- ``source`` and the nodes between it and its primitives
        (an inner Group, a Text inside a Group) -- in favour of the target's
        nesting. Deepest first, so the nearest tag wins as it did in the
        source, each such node goes to its counterpart: the final node at its
        own depth when all its results share that node and no other source's
        results lie below it, else the lowest final node below the root that
        holds only its results. Grouping nodes wrapped around a single object
        are looked through on both sides (:meth:`_lone_object`): a Group
        holding one Text that becomes a Text hands the Text on to the Text,
        and depths below are counted from those objects. A node's
        ``pass_index`` goes along unless a nearer source's tag (a primitive's
        own, a deeper node's) already holds the counterpart, in which case a
        composite is linked for ownership only (``_pass_owner_identity``: it
        is still the same object, but its other members must not take that
        tag). A node with no counterpart -- its results land among others' --
        links nowhere and puts its tag on the highest nodes below the root
        that hold only its results and nothing grown for a surplus target
        instead, and a node still parented outside ``source`` has not been
        retired, so only its tag moves.

        ``source`` itself goes to ``final_root``: its tag, unless a nearer
        source's already holds it, and a link unless ``source`` is still in
        the result (a leaf kept in the Group it became did not stop existing).
        :func:`_link_stand_in` declines the link for a Group that became a
        drawn Mob -- the members left shrinking away in it are other objects
        -- and then, like a root left unlinked because a nearer tag holds the
        result, it keeps resolving through the parents it was taken out of
        (:func:`_keep_pass_parents`).

        ``paired`` is ``[(source primitive index, its result)]``;
        ``external_parents`` are the parents ``source`` had outside itself;
        ``grown_results`` are the Mobs grown for surplus targets;
        ``source_object`` is ``_lone_object(source)`` read before the morph
        moved anything out of ``source``. Private attributes only: nothing
        renders differently.
        """
        from algan.rendering.pass_identity import is_container

        def final_parent(node):
            return next(
                (
                    parent
                    for parent in getattr(node, "parents", None) or ()
                    if id(parent) in final_ids
                ),
                None,
            )

        # Final nodes that hold a source-side tag, which nothing farther from
        # the geometry may overwrite. A target-side tag (one the target's
        # clone brought) is fair game: the source's tag wins.
        claimed = set()
        paths = {}
        below = {}
        for source_index, result in paired:
            if (
                getattr(source_primitives[source_index], "_pass_index", None)
                is not None
            ):
                claimed.add(id(result))
            path, node = [], result
            while node is not None and not _identity_contains(path, node):
                path.append(node)
                if node is final_root:
                    break
                node = final_parent(node)
            paths[source_index] = path
            for node in path:
                below.setdefault(id(node), set()).add(source_index)

        # Final nodes on the way up from a Mob the morph grew for a surplus
        # target: a tag handed down from a node with no counterpart must not
        # climb onto them, since that Mob was never below it.
        grown = set()
        for result in grown_results:
            node, seen = result, set()
            while node is not None and id(node) not in seen:
                seen.add(id(node))
                grown.add(id(node))
                node = None if node is final_root else final_parent(node)

        # Pure grouping wrappers around a single object on either side (a
        # Group holding one Text becoming a Text) are looked through: the
        # object inside the source becomes the object of the result, and
        # depths below it are counted from there.
        depth_of = {id(node): depth for node, _, depth in structure}
        result_object, _ = MobMorphMixin._lone_object(final_root)
        through = (
            source_object is not source
            and source_object is not None
            and id(source_object) in depth_of
            and result_object is not None
            and id(result_object) in final_ids
        )
        object_depth = depth_of[id(source_object)] if through else 0
        anchor = result_object if through else final_root

        structural_ids = {id(source)} | set(depth_of)
        for node, members, depth in structure:
            covered = [paths[index] for index in sorted(members) if index in paths]
            if not covered:
                # Every primitive below it shrinks away still hanging from it.
                continue
            counterpart = None
            if through and depth <= object_depth:
                counterpart = result_object
            else:
                steps = depth - object_depth
                level = {}
                for path in covered:
                    at = next(
                        (i for i, step in enumerate(path) if step is anchor), None
                    )
                    if at is None or at < steps:
                        level = None
                        break
                    level[id(path[at - steps])] = path[at - steps]
                if level and len(level) == 1:
                    (candidate,) = level.values()
                    if below[id(candidate)] <= members:
                        counterpart = candidate
            if counterpart is None:
                shared = set.intersection(
                    *({id(step) for step in path} for path in covered)
                )
                lowest = next((step for step in covered[0] if id(step) in shared), None)
                if (
                    lowest is not None
                    and lowest is not final_root
                    and below[id(lowest)] <= members
                ):
                    counterpart = lowest
            tag = getattr(node, "_pass_index", None)
            if counterpart is not None:
                shared_elsewhere = any(
                    id(parent) not in structural_ids
                    for parent in getattr(node, "parents", None) or ()
                )
                if id(counterpart) in claimed:
                    # A nearer tag holds it: a link would hand that tag to
                    # this node's other members. A composite is still the same
                    # object, so ownership alone follows.
                    if not shared_elsewhere and not is_container(node):
                        node._pass_owner_identity = counterpart
                elif shared_elsewhere:
                    if tag is not None:
                        counterpart._pass_index = tag
                else:
                    _link_stand_in(node, counterpart, within=final_root)
                if tag is not None:
                    claimed.add(id(counterpart))
                continue
            if tag is None:
                continue
            # The tag goes on the highest node below the root holding only
            # this node's results, not on each result: a deeper node linked to
            # its own counterpart hands its leftover members on through that
            # counterpart, so they must meet the tag on its way up. A
            # target-side tag stops the climb and is overridden.
            for path in covered:
                level = 0
                while (
                    level + 2 < len(path)
                    and not (
                        getattr(path[level], "_pass_index", None) is not None
                        and id(path[level]) not in claimed
                    )
                    and below[id(path[level + 1])] <= members
                    and id(path[level + 1]) not in grown
                ):
                    level += 1
                if id(path[level]) not in claimed:
                    path[level]._pass_index = tag
                    claimed.add(id(path[level]))

        kept = id(source) in final_ids
        if id(final_root) not in claimed:
            if not kept:
                _link_stand_in(source, final_root, within=final_root)
            elif (
                source is not final_root
                and getattr(source, "_pass_index", None) is not None
            ):
                final_root._pass_index = source._pass_index
        elif not kept and not is_container(source):
            source._pass_owner_identity = final_root
        if not kept:
            _keep_pass_parents(source, external_parents)

    def _record_primitive_hierarchy_morph(
        self,
        source,
        target,
        *,
        minimize_movement,
        strategy,
    ):
        """Morph renderer-facing units independently, then install target nesting."""
        source_primitives = self._collect_morph_primitives(source)
        target_primitives = self._collect_morph_primitives(target)
        if (
            not source_primitives
            and not target_primitives
            and source._morph_kind == target._morph_kind
        ):
            # Neither side draws anything -- two empty Groups, say. There is no
            # pair to record, and a context whose block records no event never
            # advances its cursor, so this morph alone used to take zero time
            # and pull everything after it in a Seq a second early. The roots
            # still have attributes of their own (location, opacity, color):
            # morphing those is both the right thing to animate and what makes
            # the morph occupy its runtime like every other route. Guarded on
            # the kinds matching because ``_record_same_kind_morph`` is only
            # defined for a matching pair; anything else falls through to the
            # ordinary path, which is what it did before.
            return self._record_same_kind_morph(
                source,
                target,
                minimize_movement=minimize_movement,
                strategy=strategy,
                replacement_allowed=True,
            )
        pairs, unmatched_sources, unmatched_targets = self._pair_primitive_indices(
            source_primitives, target_primitives, minimize_movement
        )

        planned_pairs = [
            (source_primitives[source_index], target_primitives[target_index])
            for source_index, target_index in pairs
        ]
        planned_pairs.extend(
            (
                target_primitives[target_index],
                target_primitives[target_index],
            )
            for target_index in unmatched_targets
        )
        planned_pairs.extend(
            (source_primitives[source_index], source_primitives[source_index])
            for source_index in unmatched_sources
        )
        for planned_source, planned_target in planned_pairs:
            if self._pair_supports_geometric_morph(planned_source, planned_target):
                continue
            if strategy == "auto" and "image" in {
                planned_source._morph_family,
                planned_target._morph_family,
            }:
                continue
            raise NotImplementedError(
                "A geometric hierarchy morph cannot pair "
                f"{type(planned_source).__name__} "
                f"({planned_source._morph_family!r}) with "
                f"{type(planned_target).__name__} "
                f"({planned_target._morph_family!r})"
            )

        am = source.animation_manager
        source_hierarchy = list(source.get_descendants())
        structure = self._structural_members(
            source, source_primitives, source_hierarchy
        )
        # Read now: the morph moves the members it keeps out of ``source``.
        source_object, _ = self._lone_object(source)
        parent_slots = self._capture_parent_slots(source)
        external_parents = [slot[0] for slot in parent_slots]
        pair_specs = []

        with Seq(animation_manager=am):
            with (
                Off(spawn_at_end=False, animation_manager=am),
                NoExtra(priority_level=1, animation_manager=am),
            ):
                pair_specs.extend(
                    (
                        source_primitives[source_index],
                        target_primitives[target_index],
                        target_index,
                    )
                    for source_index, target_index in pairs
                )

                for target_index in unmatched_targets:
                    target_primitive = target_primitives[target_index]
                    surrogate = target_primitive.clone(add_to_scene=False, spawn=False)
                    anchor = self._nearest_geometry_point(
                        source_primitives,
                        target_primitive,
                        source.get_center(),
                    )
                    self._collapse_hierarchy_at(surrogate, anchor, based_on=source)
                    # A COLLAPSED SEED IS A POINT, AND A POINT AT FULL OPACITY
                    # IS A BRIGHT SPECK THAT CAME FROM NOWHERE. The seed carries
                    # the target's color and material, so at zero size it
                    # rendered as a hard dot sitting at an unrelated source
                    # vertex for a third of the morph before inflating into a
                    # solid. Growth still says where the new geometry comes
                    # from; the fade is what makes it arrive rather than pop.
                    # Its counterpart is the sink below, which fades as it
                    # shrinks for the same reason.
                    self._zero_hierarchy_opacity(surrogate)
                    self._register_hierarchy_for_render(surrogate)
                    start = am.context.timespan.get_current_time()
                    surrogate.spawn(animate=False)
                    source._carry_motion_to(surrogate, start)
                    pair_specs.append((surrogate, target_primitive, target_index))

                for source_index in unmatched_sources:
                    source_primitive = source_primitives[source_index]
                    sink = source_primitive.clone(add_to_scene=False, spawn=False)
                    if target_primitives:
                        anchor = min(
                            target_primitives,
                            key=lambda candidate: float(
                                (
                                    self._morph_center(source_primitive)
                                    - self._morph_center(candidate)
                                ).norm()
                            ),
                        ).get_center()
                    else:
                        anchor = target.get_center()
                    self._collapse_hierarchy_at(sink, anchor)
                    # Symmetric with the surrogate above: a surplus source that
                    # only shrinks ends as a full-brightness speck and then is
                    # despawned, so the last thing the viewer sees of it is a
                    # dot blinking out. Fading it as it shrinks is the same
                    # treatment images already got here.
                    self._zero_hierarchy_opacity(sink)
                    pair_specs.append((source_primitive, sink, None))

            results_by_target = {}
            cleanup_results = []
            with Sync(animation_manager=am):
                for pair_source, pair_target, target_index in pair_specs:
                    # "morph" here is this route forcing the geometric path on
                    # its own pairs, not the caller asking for it -- so a pair
                    # the caller left on "auto" still gets the cross-fade when
                    # one end is a stroke-only circuit whose PN soup is empty.
                    if (
                        "image"
                        in {
                            pair_source._morph_family,
                            pair_target._morph_family,
                        }
                        or (
                            strategy == "auto"
                            and pair_source._morph_kind != pair_target._morph_kind
                            and self._pair_wants_crossfade(pair_source, pair_target)
                        )
                        # A same-kind pair that crosses an untravellable
                        # attribute is the other case this route must not force
                        # onto the geometric path: forcing it plays the whole
                        # morph in the endpoint's version of the shape.
                        or (
                            strategy == "auto"
                            and pair_source._morph_structural_break(pair_target)
                        )
                    ):
                        pair_strategy = "dissolve"
                    else:
                        pair_strategy = "morph"
                    result = self._dispatch_become(
                        pair_source,
                        pair_target,
                        minimize_movement=minimize_movement,
                        strategy=pair_strategy,
                        replacement_allowed=True,
                    )
                    if target_index is None:
                        cleanup_results.append(result)
                    else:
                        results_by_target[target_index] = result

            with (
                Off(spawn_at_end=False, animation_manager=am),
                NoExtra(priority_level=1, animation_manager=am),
            ):
                final_root = target
                for target_index, target_primitive in enumerate(target_primitives):
                    result = results_by_target[target_index]
                    self._detach_from_parents(result, preserve=external_parents)
                    if target_primitive is target:
                        final_root = result
                    else:
                        self._splice_replacement(
                            target_primitive, result, carry_identity=False
                        )

                self._fill_captured_parent_slots(parent_slots, final_root)
                final_ids = {id(mob) for mob in final_root.get_descendants()}
                self._hand_on_structure_identity(
                    source,
                    final_root,
                    final_ids,
                    structure,
                    source_primitives,
                    [
                        (source_index, results_by_target[target_index])
                        for source_index, target_index in pairs
                    ],
                    external_parents,
                    [results_by_target[index] for index in unmatched_targets],
                    source_object,
                )
                obsolete_ids = {
                    id(mob) for mob in source_hierarchy if id(mob) not in final_ids
                }
                obsolete_roots = [
                    mob
                    for mob in source_hierarchy
                    if id(mob) in obsolete_ids
                    and not any(id(parent) in obsolete_ids for parent in mob.parents)
                ]
                for obsolete in obsolete_roots:
                    obsolete.despawn(animate=False)
                for cleanup in cleanup_results:
                    cleanup.despawn(animate=False)

                self._register_hierarchy_for_render(final_root)
                final_root.spawn(animate=False)
                bump_hierarchy_version()
        return final_root

    def _dispatch_become(
        self,
        source,
        target,
        *,
        minimize_movement,
        strategy,
        replacement_allowed,
    ):
        same_kind = source._morph_kind == target._morph_kind
        if strategy == "dissolve":
            return self._record_dissolve(
                source,
                target,
                minimize_movement=minimize_movement,
                replacement_allowed=replacement_allowed,
            )
        image_pair = "image" in {source._morph_family, target._morph_family}
        if image_pair:
            if strategy == "morph":
                raise NotImplementedError(
                    "ImageMob transitions do not have a geometric morph adapter"
                )
            return self._record_dissolve(
                source,
                target,
                minimize_movement=minimize_movement,
                replacement_allowed=replacement_allowed,
            )
        requires_grid_conversion = (
            same_kind
            and source._morph_family == "grid"
            and type(source) is not type(target)
        )
        if (
            strategy == "auto"
            and replacement_allowed
            and source._morph_structural_break(target)
        ):
            # An untravellable attribute cannot be shown changing (see
            # ``Mob._MORPH_UNTRAVELLABLE_ATTRS``), so a geometric morph across
            # one plays entirely in the endpoint's version of the shape. The
            # cross-fade is what the pair actually looks like: the source keeps
            # its fill while it fades, and the target arrives with its own.
            # Gated on ``replacement_allowed`` because the endpoint has to be a
            # target-class Mob; ``detach_history=False`` keeps identity and
            # therefore keeps the old behaviour.
            return self._record_dissolve(
                source,
                target,
                minimize_movement=minimize_movement,
                replacement_allowed=replacement_allowed,
            )
        if (
            strategy == "auto"
            and (not same_kind or requires_grid_conversion)
            and self._pair_wants_crossfade(source, target)
        ):
            return self._record_dissolve(
                source,
                target,
                minimize_movement=minimize_movement,
                replacement_allowed=replacement_allowed,
            )
        if same_kind and not requires_grid_conversion:
            return self._record_same_kind_morph(
                source,
                target,
                minimize_movement=minimize_movement,
                strategy=strategy,
                replacement_allowed=replacement_allowed,
            )

        from algan.animatable_base.morph_conversions import get_morph_conversion

        source_conversion = get_morph_conversion(source._morph_family)
        target_conversion = get_morph_conversion(target._morph_family)
        can_convert = source_conversion is not None and target_conversion is not None
        if strategy == "morph" and not can_convert:
            raise NotImplementedError(
                "A forced geometric morph requires PN converters for both "
                f"{source._morph_family!r} and {target._morph_family!r}"
            )
        if replacement_allowed and can_convert:
            # A MorphConversionError from a registered converter propagates:
            # it names a Mob that should convert and could not, which a
            # silent dissolve would hide.
            return self._record_pn_morph(
                source,
                target,
                minimize_movement=minimize_movement,
            )
        if not replacement_allowed:
            return self._record_dissolve(
                source,
                target,
                minimize_movement=minimize_movement,
                replacement_allowed=False,
            )
        raise NotImplementedError(
            "A geometric morph requires PN converters for both "
            f"{source._morph_family!r} and {target._morph_family!r}; "
            "only ImageMob falls back to a dissolve automatically"
        )

    def _warn_if_already_gone(self):
        """Warn when ``become`` is called on a Mob that has left the video.

        It draws the target from nothing. After an earlier ``become`` whose
        result was thrown away that is two shapes on screen, the first of which
        nothing refers to any more.
        """
        timeline = self.scene.timeline_manager
        if (
            "_warned_off_screen" in self.__dict__
            or timeline.is_replaying()
            or timeline.is_running_updater()
            or not self._has_left_the_video()
        ):
            return
        object.__setattr__(self, "_warned_off_screen", True)
        reference = self.__dict__.get("_replaced_by")
        replacement = None if reference is None else reference()
        stays = (
            ""
            if replacement is None or replacement._has_left_the_video()
            else ", which stays on screen beside the new shape"
        )
        warnings.warn(
            f"become() on {self._describe()} starts from a Mob that is not on "
            f"screen: {self._describe_departure()}{stays}.{self._departure_advice()}",
            DespawnedMobWarning,
            stacklevel=_user_stacklevel(),
        )

    @_rejecting_timing_kwargs
    def become(
        self,
        other_mob: Mob,
        *,
        detach_history: bool | None = None,
        minimize_movement: bool = False,
        strategy: str = "auto",
    ) -> Mob:
        """Morph this Mob, and everything under it, into the shape of another Mob.

        Pieces are paired up by type and by order (or by distance, with
        ``minimize_movement=True``) and each piece morphs into its partner.
        Groups and plain container Mobs do not count as pieces: only the things
        that draw do. Pieces of the same kind morph point by point; different
        kinds (for example a curve and a 3D surface) morph through a triangle
        mesh. Images cross-dissolve instead, and so does a pair where one piece
        is filled and the other is not, because fill cannot change mid-morph;
        pairing prefers partners that avoid this. Extra target pieces grow in
        from nearby source points while fading in; extra source pieces shrink
        to points while fading out. Part of a text (``text[0]``,
        ``tex.get_segment(1)``) morphs the same way while the rest of the text
        stays on screen, and a :class:`~algan.mobs.numeric_display.DecimalNumber`
        morphs from the glyphs it currently shows.

        Animation
        ---------
        Recorded over the current context's runtime (1 second by default). Wrap
        the call in ``with Seq(runtime=3): ...`` to change timing, or in
        ``with Off(): ...`` to make it immediate. Passing ``runtime=`` or other
        timing keywords directly is rejected with an error naming the context to
        use instead. ``other_mob`` itself is never changed or shown: a copy of it
        is used.

        Parameters
        ----------
        other_mob
            The Mob to turn into. Must be in the same Scene; it need not be
            spawned (``add_to_scene=False`` is typical).
        detach_history
            If True, the result is a new Mob with ``other_mob``'s class and
            hierarchy that takes this Mob's place under its parent; keep the
            returned Mob for later animation. If False, this Mob keeps its
            identity and class, and pairs that would need a different class
            dissolve instead of morphing: what they dissolve into is not part of
            this Mob, and stays where it is when this Mob is animated afterwards.
            Defaults to ``None``, meaning True
            normally and False inside an updater. Passing True inside an updater
            raises, because the updater would keep driving this Mob rather than
            the replacement.
        minimize_movement
            Pair pieces by spatial proximity (minimizing total travel distance)
            instead of by traversal order. Requires SciPy. Defaults to ``False``.
        strategy
            ``"auto"`` morphs geometry where possible and dissolves otherwise;
            ``"morph"`` forces a geometric morph and raises for any pair that
            cannot morph; ``"dissolve"`` cross-dissolves the whole Mob. Defaults
            to ``"auto"``.

        Returns
        -------
        :class:`~.Mob`
            The Mob now on screen in the target's shape. With
            ``detach_history=True`` this is a new Mob replacing this one; use it
            for subsequent animation. Otherwise it is usually this Mob. Animating
            or despawning a Mob that was replaced changes nothing on screen, and
            raises a :class:`~algan.errors.DespawnedMobWarning`.

        Raises
        ------
        AlganConfigurationError
            If ``other_mob`` is not a Mob, belongs to a different Scene,
            ``strategy`` is not one of the three values, or
            ``detach_history=True`` is passed inside an updater.
        NotImplementedError
            If ``strategy="morph"`` is used for a pair that has no geometric
            morph, or for a change of piece kind with ``detach_history=False``.

        Notes
        -----
        Cross-kind morphs move independent triangles, so a surface can show
        seams mid-morph, and a curve outline is triangulated at the moment it
        swaps kind, so its silhouette at that instant is approximate. A
        mesh-to-curve morph passes through the target's filled triangulation
        rather than growing curves. Updaters are not moved to a replacement: one
        that runs on this Mob, or on something below it, stops when it is
        replaced, with a :class:`~algan.errors.DespawnedMobWarning`, and the morph
        starts from where the updater brought it. Add it to the returned Mob to
        keep it going. Another Mob's updater that reads this one through a
        variable goes on with the replacement once the variable is assigned to it
        (``dot = dot.become(...)``). Glyph views taken from text before the
        morph still refer to the old text; take them again from the returned Mob,
        whose ``text[i]`` is glyph ``i`` of the target.

        Examples
        --------
        Morph a square into a circle and keep animating the result:

        .. algan:: Example1MobBecome

            from algan import *

            shape = Square().spawn()
            shape = shape.become(Circle(add_to_scene=False))
            shape.move(RIGHT)
            Scene.save_video()
        """
        if strategy not in {"auto", "morph", "dissolve"}:
            raise AlganConfigurationError(
                f"strategy must be 'auto', 'morph', or 'dissolve'; got {strategy!r}"
            )
        # Checked before anything is read off it: `become(None)` otherwise
        # surfaces as an AttributeError about `.scene`, which names neither
        # become nor the argument that was wrong.
        from algan.animatable_base.mob import Mob as _Mob

        if not isinstance(other_mob, _Mob):
            raise AlganConfigurationError(
                "become() takes the Mob to turn into; got "
                f"{other_mob!r}. To make a Mob vanish, use despawn()."
            )
        if other_mob.scene is not self.scene:
            raise AlganConfigurationError(
                "become requires source and target Mobs in the same Scene"
            )
        timeline = self.scene.timeline_manager
        in_updater = timeline.is_running_updater()
        if detach_history is None:
            detach_history = not in_updater
        elif detach_history and in_updater:
            raise AlganConfigurationError(
                "become(..., detach_history=True) cannot run inside an updater: "
                "it hands the screen to a new Mob, while the updater stays on "
                "this one and runs again every frame. Leave detach_history out, "
                "or pass False, to morph this Mob in place."
            )
        if (
            strategy == "morph"
            and self._morph_kind != other_mob._morph_kind
            and not detach_history
        ):
            raise NotImplementedError(
                "A cross-kind geometric morph requires detach_history=True "
                "so become can return and splice the target-class replacement"
            )

        self._warn_if_already_gone()
        am = self.animation_manager
        if detach_history and self._morphs_through_stand_in():
            # A packed selection's history is rows its pack shares with
            # members outside it, which detach_history would hand away with
            # it. A copy takes its place instead -- the selection despawns,
            # leaving the rest of the pack on screen -- and the copy morphs.
            self._leave_updaters_behind()
            start = am.context.timespan.get_current_time()
            with Off(animation_manager=am):
                stand_in = self._morph_stand_in()
                stand_in.spawn(animate=False)
                self.despawn(animate=False)
                self._splice_replacement(self, stand_in)
            self._carry_motion_to(stand_in, start)
            result = stand_in.become(
                other_mob,
                minimize_movement=minimize_movement,
                strategy=strategy,
            )
            self._note_replaced_by(result)
            timeline.register_updater_successor(self, result, history=(self,))
            return result
        with Off(animation_manager=am):
            source = self
            if detach_history:
                source = self.detach_history()
            target = other_mob.clone(add_to_scene=False, spawn=False)
        if (
            detach_history
            and strategy != "dissolve"
            and (
                source._morph_family is None
                or target._morph_family is None
                or not source.is_primitive
                or not target.is_primitive
            )
        ):
            source._leave_updaters_behind()
            result = self._record_primitive_hierarchy_morph(
                source,
                target,
                minimize_movement=minimize_movement,
                strategy=strategy,
            )
        else:
            result = self._dispatch_become(
                source,
                target,
                minimize_movement=minimize_movement,
                strategy=strategy,
                replacement_allowed=detach_history,
            )
        # The object-ID pass needs no link here: every route that replaces
        # this Mob has already recorded who stands where (a replacement's
        # splice, a hierarchy morph's _hand_on_structure_identity), and the
        # others return this Mob itself.
        if result is not self:
            self._note_replaced_by(result)
            timeline.register_updater_successor(self, result)
        return result

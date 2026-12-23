"""Collecting Mobs so they can be treated as one.

:class:`Group` creates an invisible Mob at the centre of a collection and adds
everything to it as children, so every parent/child propagation rule applies:
move, rotate, scale or color the Group and the whole collection follows. Its
``mobs`` attribute is an alias for ``children``.

On top of that it adds layout: :meth:`Group.arrange_in_line` spreads members
along a direction and :meth:`Group.arrange_in_grid` lays them out in rows and
columns, both as ordinary animations, so members slide into place. Both use a
uniform cell size taken from the largest member.

Groups are indexable and iterable, and slicing returns a view rather than
registering new actors with the Scene.

See :doc:`/new_user_tutorials/child_mobs`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from algan.animatable_base.animatable import Animatable, _rejecting_timing_kwargs
from algan.animatable_base.mob import _BOUNDARY_FLAG_VERSION, Mob
from algan.animation_timeline.animation_contexts import Off, Sync
from algan.animation_timeline.timeline import AttributeTimeline, RowRanges
from algan.constants.spatial import DOWN, ORIGIN, RIGHT
from algan.errors import AlganConfigurationError
from algan.settings import SETTINGS
from algan.utils.python_utils import integer_or_none, traverse
from algan.utils.tensor_utils import cast_to_direction


def midpoint(x):
    """Internal: get the center of the box enclosing several point sets.

    Parameters
    ----------
    x
        Iterable of point tensors, each ``[..., N, 3]``.

    Returns
    -------
    torch.Tensor
        The midpoint of their combined extent, ``[..., 1, 3]``.
    """
    mn = torch.stack([_.amin(-2, keepdim=True) for _ in x], -1).amin(-1)
    mx = torch.stack([_.amax(-2, keepdim=True) for _ in x], -1).amax(-1)
    return (mn + mx) / 2


#: Rows :meth:`Group._member_box` reads and reduces at a time: a few thousand
#: three-channel rows stay under the size at which torch hands an elementwise
#: op or a reduction to its thread pool.
_BOX_READ_ROWS = 8192


def _row_bounds(timeline, mask, first, last):
    """The per-chunk corners of the rows ``mask`` selects in ``[first, last)``."""
    for begin in range(first, last, _BOX_READ_ROWS):
        end = min(begin + _BOX_READ_ROWS, last)
        selected = mask[begin:end].view(1, -1, 1)
        if not bool(selected.any()):
            continue
        values = timeline.get(RowRanges([(begin, end)]), copy=False)
        yield (
            torch.where(selected, values, math.inf).amin(-2, keepdim=True),
            torch.where(selected, values, -math.inf).amax(-2, keepdim=True),
        )


def _layout_direction(name, value):
    """Use a direction's orientation, never its magnitude, for layout spacing."""
    direction = cast_to_direction(name, value)
    scale = direction.abs().amax(dim=-1, keepdim=True)
    if bool((scale == 0).any()):
        raise AlganConfigurationError(f"{name} must be a non-zero 3-D direction")
    return F.normalize(direction / scale, p=2, dim=-1)


def _holds_materialized_frames(timeline_manager):
    location = timeline_manager.attr_to_timeline.get("location")
    return location is not None and location.active_state is not location.current_state


class Group(Mob):
    r"""Combine a collection of Mobs into a single Mob.

    Specifically, creates an empty mob at the mid-point of the bounding box of the
    given mob collection and adds the mobs as children.

    Parameters
    ----------
    *mobs
        The Mobs to group, as separate arguments or as one iterable --
        ``Group(a, b)`` and ``Group([a, b])`` are the same call, and nested
        iterables are flattened. They must all belong to the same Scene.
    link_children
        Whether the Mobs become real children of the Group, so that they carry
        it as a parent and follow its transforms. Defaults to True. ``False``
        makes an observational view: transforms still recurse over the members,
        but their ``parents`` are untouched, which is what ``group[1:3]``
        returns.
    **kwargs
        Passed to :class:`~algan.animatable_base.mob.Mob` -- notably ``scene``,
        which must be the members' own Scene, and ``name``.

    Raises
    ------
    TypeError
        If a member is not an :class:`~.Animatable` instance.
    :class:`.AlganConfigurationError`
        If the members belong to different Scenes, or ``scene`` is passed and is
        not the members' Scene.

    Examples
    --------
    Arrange 3 mobs horizontally in a line, left to right.

    .. algan:: Example1Group

        from algan import *

        group = Group([Square() for _ in range(3)]).arrange_in_line(RIGHT).spawn()
        group.rotate(90, OUT)

        Scene.save_video()

    """

    def __init__(self, *mobs, link_children: bool = True, **kwargs):
        initial_mobs = list(traverse(mobs))
        for mob in initial_mobs:
            if not isinstance(mob, Animatable):
                raise TypeError(
                    f"Group members must be Animatable instances, "
                    f"got {type(mob).__name__}"
                )
        self._link_children = bool(link_children)
        if initial_mobs:
            scenes = {id(mob.scene): mob.scene for mob in initial_mobs}
            if len(scenes) != 1:
                raise AlganConfigurationError(
                    "A Group cannot contain Mobs from multiple Scenes"
                )
            child_scene = next(iter(scenes.values()))
            requested_scene = kwargs.setdefault("scene", child_scene)
            if requested_scene is not child_scene:
                raise AlganConfigurationError(
                    "A Group and its children must belong to the same Scene"
                )

        def mean(values):
            values = [value for value in values if value is not None]
            if not values:
                return None
            return torch.stack(
                [value.mean(-2, keepdim=True) for value in values], -1
            ).mean(-1)

        self.traversable = False
        super().__init__(
            self._midpoint_for(initial_mobs),
            color=mean(
                list(
                    traverse(
                        [mob.color for mob in initial_mobs if hasattr(mob, "color")]
                    )
                )
            ),
            **kwargs,
        )

        unsettled = self.scene.timeline_manager.unsettled_removals
        if unsettled is not None:
            # The members may turn out to be elsewhere (updater_settlement).
            unsettled.note_laid_out(
                self,
                self._midpoint_parts(initial_mobs),
                ("location",),
                lambda locations: midpoint([locations]),
            )
        if self._link_children:
            self.add_children(initial_mobs)
        else:
            # Group slices are non-owning views: operations still recurse over
            # these children, but creating the view does not mutate parent
            # links. The bump is still owed -- ``super().__init__`` above writes
            # this Mob's location and color, and a recursive write caches the
            # descendant set it saw, which at that point was empty.
            self.children[:] = initial_mobs
            self._note_hierarchy_change()
        if (
            self._link_children
            and initial_mobs
            and all(
                mob.is_spawned() and not mob._has_pending_spawn_rows()
                for mob in initial_mobs
            )
        ):
            self.spawn(animate=False)

    @staticmethod
    def _center_member_at(mob, point, origin):
        """Center ``mob`` at ``point``, which was laid out from where the Mob
        ``origin`` is.
        """

        def center_on(member, center):
            # loc + (disp_to_center) = l
            return center + (member.location - member.get_center())

        unsettled = mob.scene.timeline_manager.unsettled_removals
        if unsettled is None:
            mob.location = center_on(mob, point)
            return
        # ``origin`` may turn out to be elsewhere (updater_settlement).
        offset = point - origin.location
        with mob._aiming(
            lambda member: center_on(member, origin.location + offset), origin
        ):
            mob.location = center_on(mob, point)

    def _follow_members_from_here(self):
        """Internal: keep this Group's pivot where its members are, from now on.

        A Group's pivot is a row of its own, moved only by the Group's own
        transforms. Members that something else moves leave it behind -- a
        selection of a packed text's glyphs, whose rows move whenever the text
        does -- and every later ``move_to``, ``rotate`` or ``scale`` of the
        Group then works about a point the glyphs are no longer at.

        Called once the Group is built, this remembers the pivot in the frame of
        its members (their mean location and the first member's basis), which
        the Group's own transforms carry along unchanged. Every authoring read
        of the pivot afterwards (:meth:`_follow_members`) puts it back there
        first, so the Group follows its members however they were moved.
        """
        frame = self._member_frame()
        if frame is None:
            return
        anchor, basis = frame
        offset = self.get_animated_attribute("location").reshape(1, 3) - anchor
        self._pivot_in_member_frame = offset @ torch.linalg.inv(basis)

    def _member_frame(self):
        """Internal: the members' mean location and first basis, or None."""
        locations = [
            child.get_animated_attribute("location").reshape(-1, 3)
            for child in self.children
        ]
        if not locations:
            return None
        basis = self.children[0].get_animated_attribute("basis").reshape(-1, 3, 3)[0]
        if not bool(torch.linalg.det(basis).abs() > 1e-12):
            return None
        return torch.cat(locations).mean(0, keepdim=True), basis

    def _follow_members(self):
        """Internal: move the pivot back to its place among the members.

        Instant (inside ``Off()``) and only while the script is authoring, at
        the top level: recorded animation, updaters and replay read the rows
        as they stand.
        """
        offset = self.__dict__.get("_pivot_in_member_frame")
        if offset is None or self.__dict__.get("_following_members"):
            return
        tm = self.scene.timeline_manager
        if (
            tm._materialization_times is not None
            or tm._active_replay_event is not None
            or tm._active_updater_trace is not None
            # Inside a recorded function's body, which is re-run at replay
            # without this: an instant write here would hold over its replay.
            or tm._active_edit_event is not None
            # Buffers still holding materialized frames rather than the
            # authoring state.
            or _holds_materialized_frames(tm)
        ):
            return
        object.__setattr__(self, "_following_members", True)
        try:
            frame = self._member_frame()
            if frame is None:
                return
            anchor, basis = frame
            target = (anchor + offset @ basis).reshape(1, 1, 3)
            pivot = self.get_animated_attribute("location")
            if torch.allclose(pivot, target, rtol=1e-5, atol=1e-6):
                return
            with Off(animation_manager=self.animation_manager):
                self.set_non_recursive(location=target)
        finally:
            object.__setattr__(self, "_following_members", False)

    def _before_recorded_call(self):
        self._follow_members()

    def get_animated_attribute(self, key, include_descendants=False, *args, **kwargs):
        """Internal: read an attribute, re-centering ``location`` on the members first."""
        if key == "location" and not include_descendants:
            self._follow_members()
        return super().get_animated_attribute(key, include_descendants, *args, **kwargs)

    # Every other attribute reads exactly as the base implementation reads it,
    # which is what lets an unrecorded write skip its second read
    # (Mob._writes_immediately).
    get_animated_attribute._intercepted_attributes = frozenset({"location"})

    @staticmethod
    def _midpoint_parts(mobs):
        """The Mobs of ``mobs``' subtrees whose locations make up their midpoint."""
        return [
            descendant
            for mob in mobs
            for descendant in mob.get_descendants()
            # Internal helper mobs (e.g. a bezier circuit's grid) sit at
            # off-geometry locations; boundary queries already skip them, and
            # including them here corrupts the midpoint.
            if not descendant.exclude_from_boundary
        ]

    @classmethod
    def _midpoint_for(cls, mobs):
        if not mobs:
            return ORIGIN
        locations = [part.location for part in cls._midpoint_parts(mobs)]
        return midpoint(locations) if locations else ORIGIN

    def _get_bounding_box_recursive(self, lower_corner, upper_corner, axes=None):
        # A Group's anchor is a transform pivot, not geometry. Its members
        # can move through another parent (including a packed Text owner)
        # without moving this pivot, so measure only their live bounds.
        if not self.children:
            return super()._get_bounding_box_recursive(lower_corner, upper_corner, axes)
        for child in self.children:
            lower_corner, upper_corner = child._get_bounding_box_recursive(
                lower_corner, upper_corner, axes
            )
        return lower_corner, upper_corner

    def _get_mob_midpoint(self) -> torch.Tensor:
        """Get the middle of the Group's members' combined extent.

        The center of the box enclosing every member, which is where the Group
        places its own anchor. Internal helper geometry is excluded, so the answer
        matches what the viewer sees.

        Returns
        -------
        torch.Tensor
            The midpoint, shape ``(*, 1, 3)``, or ``ORIGIN`` for an empty Group.
        """
        box = self._member_box()
        if box is None:
            return self._midpoint_for(self.children)
        return (box[0] + box[1]) / 2

    def _member_box(self):
        """Internal: the corners :meth:`_midpoint_for` takes the middle of, or None.

        The same rows as reading ``.location`` on every boundary descendant of
        every member, and so exactly the same corners. Read one Mob at a time,
        they made a loop of ``group.add`` quadratic: 2,000 adds took minutes,
        against well under a second for one ``Group(mobs)``.

        Which rows belong to the members is kept as a mask over the location
        buffer, extended by each add with just the new members' rows. When
        nothing has been written to any timeline since the last add measured
        the box (:meth:`add` notes the write count after its own write), the
        old corners still hold and only the new rows are read. Otherwise every
        row is read, as slices of the buffer between the first and last of
        them a few thousand at a time: a gather or a reduction over more than
        that goes to torch's thread pool, which on a loaded machine cost more
        than the whole add did.

        Returns None where that would not read what ``.location`` reads: an
        empty Group, a member whose rows are not allocated yet, a packed view,
        a materialized frame window, or a read inside replay or an updater.
        """
        if not self.children:
            return None
        tm = self.scene.timeline_manager
        if tm._active_replay_event is not None or tm._active_updater_trace is not None:
            return None
        timeline = tm.attr_to_timeline.get("location")
        if timeline is None or timeline.active_state is not timeline.current_state:
            return None
        descendants = self._cached_descendants()
        if descendants is None:
            self.get_descendants()
            descendants = self._cached_descendants()
            if descendants is None:
                return None
        cache = self.__dict__.get("_member_box_cache")
        if not (
            cache is not None
            and cache["descendants"] is descendants
            and cache["timeline"] is timeline
            and cache["rows_version"] == timeline.rows_version
            and cache["flag_version"] == _BOUNDARY_FLAG_VERSION[0]
        ):
            cache = {
                "descendants": descendants,
                "timeline": timeline,
                "rows_version": timeline.rows_version,
                "flag_version": _BOUNDARY_FLAG_VERSION[0],
                # Index 0 is this Group: its own pivot is not one of its members.
                "done": 1,
                "mask": torch.zeros(timeline.pointer, dtype=torch.bool),
                "first": None,
                "last": None,
                "rows": 0,
                "groups": [],
                "box": None,
                "write_count": None,
            }
            object.__setattr__(self, "_member_box_cache", cache)
        inds = timeline.mob_id_to_inds
        new_runs = []
        for mob in descendants[cache["done"] :]:
            # From here on a change to the flag drops the cache.
            mob.__dict__["_boundary_measured"] = True
            if mob.exclude_from_boundary:
                continue
            if mob.id not in inds or getattr(mob, "data_sub_inds", None) is not None:
                self.__dict__.pop("_member_box_cache", None)
                return None
            pairs = timeline.ranges_for(mob.id).pairs
            if pairs is None:
                self.__dict__.pop("_member_box_cache", None)
                return None
            new_runs.extend(pairs)
            if isinstance(mob, Group):
                cache["groups"].append(mob)
        cache["done"] = len(descendants)
        mask = cache["mask"]
        for begin, end in new_runs:
            if end > mask.shape[0]:
                grown = torch.zeros(max(end, 2 * mask.shape[0]), dtype=torch.bool)
                grown[: mask.shape[0]] = mask
                mask = cache["mask"] = grown
            cache["rows"] += int((~mask[begin:end]).sum())
            mask[begin:end] = True
            first, last = cache["first"], cache["last"]
            cache["first"] = begin if first is None else min(first, begin)
            cache["last"] = end if last is None else max(last, end)
        if cache["first"] is None:
            return None
        # Reading a nested Group's ``.location`` re-centers its pivot on its
        # own members first, and so does this -- before the write count is
        # compared, since that can write.
        for group in cache["groups"]:
            group._follow_members()
        box = cache["box"]
        if box is not None and cache["write_count"] == AttributeTimeline.write_count:
            # Nothing written since the box was measured: extend it.
            lower, upper = [box[0]], [box[1]]
            for begin, end in new_runs:
                for lo, hi in _row_bounds(timeline, mask, begin, end):
                    lower.append(lo)
                    upper.append(hi)
        else:
            lower, upper = [], []
            first, last = cache["first"], cache["last"]
            if last - first > 4 * cache["rows"] + 2 * _BOX_READ_ROWS:
                # Members scattered through a much larger buffer: gather their
                # rows rather than scan everything between them.
                selected = mask[first:last].nonzero().view(-1) + first
                values = timeline.get(RowRanges(None, tensor=selected), copy=False)
                lower.append(values.amin(-2, keepdim=True))
                upper.append(values.amax(-2, keepdim=True))
            else:
                for lo, hi in _row_bounds(timeline, mask, first, last):
                    lower.append(lo)
                    upper.append(hi)
        box = (torch.stack(lower, -1).amin(-1), torch.stack(upper, -1).amax(-1))
        cache["box"] = box
        cache["write_count"] = None
        return box

    def _note_box_current(self):
        """Internal: say the box :meth:`_member_box` measured still holds after this write."""
        cache = self.__dict__.get("_member_box_cache")
        if cache is not None and cache["box"] is not None:
            cache["write_count"] = AttributeTimeline.write_count

    def __getitem__(self, item):
        """Get a member by index, or a sub-Group by slice.

        ``group[0]`` is the member itself. A slice returns a **view**: a Group that
        recurses over the selected members without becoming their parent, so
        ``group[1:3].move(UP)`` moves those two members and nothing else. The view
        is not added to the scene and never needs spawning.

        Animation
        ---------
        Not animated: indexing only selects. Animate the result to move what it
        covers.

        Parameters
        ----------
        item
            Index of a single member, or a slice selecting several.

        Returns
        -------
        :class:`~algan.animatable_base.mob.Mob` or
        :class:`~algan.mobs.group.Group`
            The member at an integer index, otherwise a non-owning Group view.
        """
        mobs = self.children[item]
        if isinstance(mobs, Mob):
            return mobs
        # Slicing is observational: the view is not an actor and does not add
        # itself as a parent of the selected children. Empty slices remain Group.
        return Group(
            *list(mobs),
            scene=self.scene,
            add_to_scene=False,
            link_children=False,
        )

    def __setitem__(self, item, value):
        """Replace a member, or a slice of members, with other Mobs.

        The replaced Mobs are detached from the Group but stay in the scene; they are
        not despawned.

        Animation
        ---------
        Not animated: the membership change is immediate and affects only animation
        recorded from here on.

        Parameters
        ----------
        item
            Index or slice to replace.
        value
            Replacement Mob, or iterable of Mobs for a slice.
        """
        replacement = list(self.children)
        if isinstance(item, slice):
            replacement[item] = list(traverse((value,)))
        else:
            replacement[item] = value
        self.replace_children(replacement, link_parents=self._link_children)
        return self

    def __iter__(self):
        """Iterate over the Group's members, so ``for mob in group`` works.

        Returns
        -------
        Iterator[:class:`~algan.animatable_base.mob.Mob`]
            An iterator over the members, in order.
        """
        return iter(self.children)

    def __len__(self):
        """Get the number of members, so ``len(group)`` works.

        Returns
        -------
        int
            How many Mobs are in the Group.
        """
        return len(self.children)

    def add(self, *mobs):
        """Add Mobs to the Group.

        The added Mobs become children, so the Group's transforms carry them along,
        and the Group's anchor moves to the middle of the enlarged collection.
        Re-adding an existing member does nothing.

        Animation
        ---------
        Not animated: membership and the Group's re-centering both happen instantly
        (the re-centering is done inside ``Off()``, so it costs no video time and
        does not drag the existing members around).

        Parameters
        ----------
        *mobs
            Mobs to add. Nested iterables are flattened, so ``group.add([a, b])`` and
            ``group.add(a, b)`` are the same.

        Returns
        -------
        :class:`~algan.mobs.group.Group`
            This Group, so calls can be chained.

        Raises
        ------
        :class:`.HierarchyError`
            If a Mob is added twice, belongs to another Scene, or the change would
            create a cycle.
        """
        mobs = list(traverse(mobs))
        if not mobs:
            return self
        if self._link_children:
            self.add_children(mobs)
        else:
            # A non-owning view takes no parent links, but everything else has
            # to match ``add_children``: re-adding a member is a no-op rather
            # than a duplicate-child error, and the structure version has to be
            # bumped or ``get_descendants`` goes on serving the cache it filled
            # before the member arrived -- leaving the new member behind when
            # the view is moved, while ``len(view)`` says it is there.
            candidates = self._not_yet_children(mobs)
            if candidates:
                self._validate_new_children(candidates)
                self.children[:] = [*self.children, *candidates]
                self._note_hierarchy_change()
        with Off(animation_manager=self.animation_manager):
            self.set_non_recursive(location=self._get_mob_midpoint())
        # The only write since the box was measured moved this Group's own
        # pivot, which is not one of the rows it measures.
        self._note_box_current()
        return self

    def get_parts_as_mobs(self):
        """Get the Group's members as a list.

        Returns
        -------
        list[:class:`~algan.animatable_base.mob.Mob`]
            The members. Unlike
            :meth:`~algan.animatable_base.mob.Mob.get_parts_as_mobs`,
            the Group itself is
            not included -- it carries no geometry of its own.
        """
        return self.children

    @_rejecting_timing_kwargs
    def arrange_in_line(
        self,
        direction: torch.Tensor = RIGHT,
        buffer: float | None = None,
        start_at_first: bool = False,
        equal_widths: bool = False,
        align_to: torch.Tensor | None = None,
    ):
        """Lay the members out in a line.

        Members are placed edge to edge with ``buffer`` between them, so differently
        sized Mobs still end up evenly gapped rather than evenly centred.

        Animation
        ---------
        Recorded as an animation: every member moves at once inside a
        :class:`~.Sync`, over the current context's runtime (1 second by default).
        Call it before spawning to lay a Group out for free.

        Parameters
        ----------
        direction
            Non-zero direction the line runs in; its magnitude is ignored.
            Defaults to ``RIGHT``.
        buffer
            Gap between neighbouring members, in world units; ``0`` puts them edge to
            edge. Defaults to ``None``, meaning ``SETTINGS.style.buffer`` (``0.6``).
        start_at_first
            Whether to keep the first member where it is and build the line out from
            it. Defaults to False, which centers the line on the Group's location.
        equal_widths
            Whether to space members by a constant pitch (that of the largest member)
            rather than by their own sizes. Defaults to False. True gives evenly
            spaced centers, which is what you want for a row of labelled cells.
        align_to
            Direction along which to additionally align members, e.g. ``DOWN`` to sit
            them all on a shared baseline. Defaults to ``None``, meaning no secondary
            alignment.

        Returns
        -------
        :class:`~algan.mobs.group.Group`
            This Group, so calls can be chained.

        Raises
        ------
        :class:`.AlganConfigurationError`
            If ``direction`` or ``align_to`` is zero or not a finite 3-D vector.

        See Also
        --------
        :meth:`~algan.mobs.group.Group.arrange_in_grid`
            Lay members out in rows and columns.
        :meth:`~algan.mobs.group.Group.arrange_between_points`
            Space members evenly between two points.
        """
        if not self.children:
            return self
        direction = _layout_direction("direction", direction)
        if align_to is not None:
            align_to = _layout_direction("align_to", align_to)
        if buffer is None:
            buffer = SETTINGS.style.buffer

        mob_sizes = [
            (m.get_boundary_point(direction) - m.get_boundary_point(-direction)).norm(
                p=2, dim=-1, keepdim=True
            )
            for m in self.children
        ]
        if align_to is not None:
            alignment_dists = [
                (m.get_boundary_point(align_to) - m.get_center()).norm(p=2, dim=-1)
                for m in self.children
            ]
            max_dist = max(alignment_dists)
            alignment_offsets = [max_dist - _ for _ in alignment_dists]
        if equal_widths:
            max_size = max(mob_sizes)
            mob_sizes = [max_size for _ in range(len(mob_sizes))]
        total_size = sum(mob_sizes) + (buffer * (len(mob_sizes) - 1))

        start = (
            (self.children[0].get_center() - direction * (mob_sizes[0] / 2))
            if start_at_first
            else (self.location - direction * total_size / 2)
        )
        with Sync(animation_manager=self.animation_manager):
            for i, mob in enumerate(self.children):
                start = start + direction * (mob_sizes[i] / 2)
                location = start
                if align_to is not None:
                    alignment = alignment_offsets[i]
                    if start_at_first:
                        alignment = alignment - alignment_offsets[0]
                    location = location + alignment * align_to
                self._center_member_at(
                    mob, location, self.children[0] if start_at_first else self
                )
                start = start + direction * (mob_sizes[i] / 2 + buffer)
        return self

    @_rejecting_timing_kwargs
    def arrange_between_points(self, start: torch.Tensor, end: torch.Tensor):
        """Space the members evenly along the segment between two points.

        Members are placed at equal fractions of the way from ``start`` to ``end``,
        both endpoints excluded, so ``n`` members divide the segment into ``n + 1``
        equal steps. Sizes are ignored -- it is the centers that are evenly spaced.

        Animation
        ---------
        Recorded as an animation: every member moves at once inside a
        :class:`~.Sync`, over the current context's runtime (1 second by default).

        Parameters
        ----------
        start
            Start of the segment, shape ``(*, 3)``.
        end
            End of the segment, shape ``(*, 3)``.

        Returns
        -------
        :class:`~algan.mobs.group.Group`
            This Group, so calls can be chained.
        """
        start = cast_to_direction("start", start)
        end = cast_to_direction("end", end)
        if not self.children:
            return self
        dif = end - start
        with Sync(animation_manager=self.animation_manager):
            for i, mob in enumerate(self.children):
                center = start + dif * ((i + 1) / (len(self.children) + 1))
                mob.location = center + (mob.location - mob.get_center())
        return self

    @_rejecting_timing_kwargs
    def arrange_in_grid(
        self,
        num_rows: int = None,
        row_direction: torch.Tensor = RIGHT,
        column_direction: torch.Tensor = DOWN,
        row_buffer=None,
        column_buffer=None,
        tight_axis=None,
    ):
        """Lay the members out in a grid, filling row by row.

        Cells are sized to the largest member so the grid stays regular, and the whole
        grid is centered on the Group's location. Members fill along
        ``row_direction`` first, wrapping to the next line along ``column_direction``.

        Animation
        ---------
        Recorded as an animation: every member moves at once inside a
        :class:`~.Sync`, over the current context's runtime (1 second by default).
        Call it before spawning to lay a Group out for free.

        Parameters
        ----------
        num_rows
            Number of rows; columns follow from the member count. When the
            count does not fill that many rows (4 members in 3 rows need only
            2 columns, so fill 2 rows), the grid has, and is centred on, the
            rows it fills. Defaults to ``None``, meaning
            ``ceil(sqrt(len(mobs)))`` -- as square a grid as the count allows.
        row_direction
            Non-zero direction along which a row runs; its magnitude is ignored.
            Defaults to ``RIGHT``.
        column_direction
            Non-zero direction in which successive rows are stacked; its magnitude
            is ignored. Defaults to ``DOWN``.
        row_buffer
            Gap between members within a row, in world units. Defaults to ``None``,
            meaning ``SETTINGS.style.buffer`` (``0.6``).
        column_buffer
            Gap between rows, in world units. Defaults to ``None``, meaning use
            ``row_buffer``.
        tight_axis
            Which axis sizes its cells per row/column rather than uniformly across
            the whole grid: ``0`` for columns, ``1`` for rows. Defaults to ``None``,
            meaning every cell is the same size. Use it to close up the gaps when
            members vary a lot in size.

        Returns
        -------
        :class:`~algan.mobs.group.Group`
            This Group, so calls can be chained.

        Raises
        ------
        :class:`.AlganConfigurationError`
            If ``num_rows`` is not a positive integer, a direction is zero or
            invalid, or ``tight_axis`` is not ``0``, ``1`` or ``None``.

        Examples
        --------

        Arrange mobs in a 3x3 grid slanted at a 45 degrees angle.

        .. algan:: Example1ArrangeInGrid

            from algan import *

            group = Group([Square() for _ in range(9)]).scale(1/3).arrange_in_grid(3, RIGHT+UP, RIGHT+DOWN).spawn()
            group.rotate(90, OUT)

            Scene.save_video()

        """
        # Validate before the empty-Group early return, so a bad argument is
        # refused whether or not the Group has members yet.
        if num_rows is not None:
            rows = None if isinstance(num_rows, bool) else integer_or_none(num_rows)
            if rows is None or rows <= 0:
                raise AlganConfigurationError("num_rows must be a positive integer")
            num_rows = rows
        if tight_axis is not None and tight_axis not in (0, 1):
            raise AlganConfigurationError("tight_axis must be 0, 1, or None")
        row_direction = _layout_direction("row_direction", row_direction)
        column_direction = _layout_direction("column_direction", column_direction)
        if not self.children:
            return self
        if row_buffer is None:
            row_buffer = SETTINGS.style.buffer
        if column_buffer is None:
            column_buffer = row_buffer
        if num_rows is None:
            num_rows = max(1, math.ceil(math.sqrt(len(self.children))))
        num_cols = len(self.children) // num_rows
        if num_rows * num_cols < len(self.children):
            num_cols += 1
        # The rows that columns of that length actually fill: 4 members asked
        # for 3 rows take 2 columns, and so 2 rows. Sized and centred for the
        # 3 asked for, the grid sat half a row off the Group's location.
        num_rows = math.ceil(len(self.children) / num_cols)
        # Dimensions do not change until the moves below. Query each member
        # once per direction, including when tight cells reuse those lengths.
        row_lengths = [m.get_length_in_direction(row_direction) for m in self.children]
        column_lengths = [
            m.get_length_in_direction(column_direction) for m in self.children
        ]
        buf_dist1 = [max(row_lengths) + row_buffer for _ in range(num_cols)]
        buf_dist2 = [max(column_lengths) + column_buffer for _ in range(num_rows)]
        if tight_axis is not None:
            if tight_axis == 0:
                buf_dist1 = [
                    max(
                        row_lengths[i + j * num_cols]
                        for j in range(num_rows)
                        if i + j * num_cols < len(self.children)
                    )
                    + row_buffer
                    for i in range(num_cols)
                ]
            elif tight_axis == 1:
                buf_dist2 = [
                    max(
                        column_lengths[i + j * num_cols]
                        for i in range(num_cols)
                        if i + j * num_cols < len(self.children)
                    )
                    + column_buffer
                    for j in range(num_rows)
                    if j * num_cols < len(self.children)
                ]

        start = self.location - (
            row_direction * sum(buf_dist1) * 0.5
            + column_direction * sum(buf_dist2) * 0.5
        )
        with Sync(animation_manager=self.animation_manager):
            for i, mob in enumerate(self.children):
                x = i % num_cols
                y = i // num_cols
                x_dist = sum(buf_dist1[:x]) + buf_dist1[x] * 0.5
                y_dist = sum(buf_dist2[:y]) + buf_dist2[y] * 0.5
                self._center_member_at(
                    mob,
                    start + row_direction * x_dist + column_direction * y_dist,
                    self,
                )
        return self

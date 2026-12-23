"""The per-Scene timeline: where every recorded animation is stored.

Mobs hold no animation storage of their own. Each Scene's ``TimelineManager``
owns one :class:`AttributeTimeline` per animatable attribute (location, basis,
color, opacity, ...), and each of those is a shared ``[1, N, W]`` buffer of every
Mob's current values -- each Mob owning rows keyed by its id -- plus a log of
timestamped :class:`EditRecord` entries describing how those rows changed.

``set_state_to_times(times)`` materializes the whole Scene at the requested frame
times in one batched pass per attribute: a flat ``searchsorted`` selects each
row's state, recorded function applications are re-executed with per-frame
interpolated arguments, and updaters run last.

Edits of the same rows may overlap in time, so replay windows are resolved rather
than assumed: an edit's effective end is extended over the windows of
earlier-executed edits that overlap it, transitively, and functions replay through
that extended window held at their final parameters. That is what makes
overlapping and same-end edits rematerialize in execution order.

:class:`Lifespan` is a Mob's ``[spawn, despawn)`` interval; opacity is zeroed
outside it during materialization. Sub-Mobs obtained by indexing share their
source's id, and therefore its rows and its lifespan; a clone gets a new id.
"""

from __future__ import annotations

import bisect
import contextlib
import copy
import inspect
import math
import os
import warnings
import weakref

import numpy as np
import torch

from algan.animation_timeline.carried_rows import (
    BlockEdits,
    CarriedRows,
    CarriedSpan,
    follow_replaced_rows,
)
from algan.environment import env_flag, env_str
from algan.errors import (
    DivergentReplayWarning,
    HierarchyChangedDuringUpdaterWarning,
    UnsupportedFeatureError,
    _user_stacklevel,
)
from algan.settings._startup import render_device
from algan.utils.tensor_utils import cast_to_tensor

#: Torch -> numpy dtypes for :func:`_sparsely_written_zeros`. Only the dtypes an
#: attribute buffer actually uses; anything else falls back to ``torch.zeros``.
_NUMPY_DTYPES = {
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.float16: np.float16,
    torch.int64: np.int64,
    torch.int32: np.int32,
    torch.bool: np.bool_,
}

#: Name of the special kwarg that animated functions receive the per-frame
#: elapsed time through (see :meth:`AnimationTimeline.set_state_to_times`).
TIME_PARAMETER_NAME = "time_elapsed"


#: ``_positional_parameters``'s memo, held weakly. A strong cache (it was an
#: ``lru_cache``) kept each function alive, and with it its ``__globals__``:
#: for an ``@animated_function`` defined in a script that is the script's
#: namespace, which holds its Scene, every Mob and every timeline buffer, so
#: the warm daemon kept every earlier run's Scene. Keying on ``__code__``
#: instead would be wrong: ``inspect.signature`` follows ``__wrapped__``,
#: ``__signature__`` and ``functools.partial``, so two functions with one code
#: object -- two functions wrapped by one decorator -- can name different
#: parameters.
_POSITIONAL_PARAMETERS = weakref.WeakKeyDictionary()


def _positional_parameters(function):
    """Name ``function``'s positional parameters after its first, and its
    ``*args`` parameter (``None`` when it has none).
    """
    try:
        return _POSITIONAL_PARAMETERS[function]
    except KeyError:
        pass
    except TypeError:
        # Unhashable, or not weakly referenceable: nothing to key a weak memo
        # on, so read the signature every time.
        return _read_positional_parameters(function)
    result = _read_positional_parameters(function)
    _POSITIONAL_PARAMETERS[function] = result
    return result


def _read_positional_parameters(function):
    params = list(inspect.signature(function).parameters.values())[1:]
    named = tuple(
        param.name
        for param in params
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
    )
    var_positional = next(
        (param.name for param in params if param.kind is param.VAR_POSITIONAL),
        None,
    )
    return named, var_positional


def _arguments_by_name(function, args):
    """Key a recorded call's positional ``args`` by the parameters they fill.

    A recorded call is kept as keyword arguments, so replay can swap in each
    frame's value by name. Arguments past the named parameters belong to the
    ``*args`` parameter, which cannot be passed by keyword: they are kept as a
    tuple under ``"*"`` and its name, which no keyword argument can collide
    with, and :func:`_call_recorded` passes them back by position.
    """
    named, var_positional = _positional_parameters(function)
    by_name = dict(zip(named, args))
    if len(args) > len(named):
        if var_positional is None:
            # Python's own message, counting the Mob as a direct call does.
            takes = len(named) + 1
            raise TypeError(
                f"{function.__qualname__}() takes {takes} positional "
                f"argument{'' if takes == 1 else 's'} but {len(args) + 1} were given"
            )
        by_name["*" + var_positional] = tuple(args[len(named) :])
    return by_name


def _call_recorded(function, caller, kwargs):
    """Call ``function`` on ``caller`` with arguments recorded by name."""
    named, var_positional = _positional_parameters(function)
    extra = None if var_positional is None else "*" + var_positional
    if extra not in kwargs:
        return function(caller, **kwargs)
    # Passing *args by position means passing every parameter before it so.
    kwargs = dict(kwargs)
    extra_args = kwargs.pop(extra)
    leading = [kwargs.pop(name) for name in named]
    return function(caller, *leading, *extra_args, **kwargs)


def _rows_of(value, keep, row_count):
    """``value``'s entries for the rows at positions ``keep`` of a write of
    ``row_count`` rows (a value broadcast over the rows is returned as is).
    """
    if torch.is_tensor(value) and value.dim() >= 2 and value.shape[-2] == row_count:
        return value.index_select(-2, keep.to(value.device))
    return value


#: Sentinel timestamp for "not yet spawned/despawned".
def _never():
    return -1


#: Timestamp used as the end of an updater that was never removed.
UPDATER_FOREVER = 1e12

#: Global structure version, bumped whenever the mob hierarchy or any
#: attribute timeline's row allocation changes. Version-checked caches of
#: concatenated descendant row indexes (see
#: :meth:`~algan.animatable_base.animatable.Animatable._get_attr_inds`) are
#: invalidated by comparing against it, so they never have to be cleared
#: explicitly.
STRUCTURE_VERSION = [0]

#: Global hierarchy version, bumped only when the mob hierarchy (any mob's
#: ``children``) changes -- NOT on attribute-buffer row allocation. The
#: descendant-*list* cache
#: (:meth:`~algan.animatable_base.mob_hierarchy.MobHierarchyMixin.get_descendants`)
#: depends only on the hierarchy, so keying it on this version lets it survive
#: the row allocations that happen constantly during construction (every mob's
#: first attribute write allocates rows and bumps STRUCTURE_VERSION). Every
#: hierarchy mutation bumps both versions (via :func:`bump_hierarchy_version`),
#: so the row-index caches stay correct too.
HIERARCHY_VERSION = [0]

#: Bumped by every hierarchy change that does not say which Mob's children
#: changed (a bare :func:`bump_hierarchy_version`). A change that does say --
#: :meth:`~algan.animatable_base.mob_hierarchy.MobHierarchyMixin._note_hierarchy_change`
#: -- stamps that Mob with the new :data:`HIERARCHY_VERSION` instead, which lets
#: a descendant list built before the change be kept when nothing in it was
#: stamped since (see ``MobHierarchyMixin.get_descendants``). Without that,
#: growing one Group rebuilt the descendant list of every Mob in the Scene.
UNSCOPED_HIERARCHY_VERSION = [0]

#: Global spawn version, bumped whenever any mob's spawn time is (re)assigned
#: (:class:`Lifespan.start`). Together with :data:`HIERARCHY_VERSION` it keys
#: the subtree-spawn cache of
#: :meth:`~algan.animatable_base.animatable.Animatable.is_spawned_in_subtree`,
#: whose answer can only change when the hierarchy changes or something spawns.
SPAWN_VERSION = [0]

#: Global timing version, bumped whenever a TimelineSpan is rescaled or a
#: lifespan endpoint is reassigned. Opacity timelines use it to retain their
#: materialized spawn/despawn tensor until one of the live TimelineEvent
#: values it contains can actually have changed.
TIMING_VERSION = [0]


def bump_structure_version():
    STRUCTURE_VERSION[0] += 1


def bump_spawn_version():
    SPAWN_VERSION[0] += 1


#: Bumped whenever recording changes the timeline in place instead of
#: appending to it: a lifespan stamped (spawn, despawn), a packed member's
#: pending reveal, a topology split's migrated edits, an updater removal that
#: re-ran an animation. AnimationTimeline.roll_back_recording undoes only an
#: appended tail, so it refuses a stretch in which this moved.
RECORDING_REWRITE_VERSION = [0]


def bump_recording_rewrite_version():
    RECORDING_REWRITE_VERSION[0] += 1


def bump_timing_version():
    TIMING_VERSION[0] += 1


def bump_hierarchy_version(changed=None):
    """Bump both the hierarchy and structure versions. Call this (instead of
    :func:`bump_structure_version`) for any change to a mob's ``children``: it
    invalidates both the descendant-list cache and the descendant-row-index
    caches, since a hierarchy change alters both.

    ``changed`` is the Mob whose ``children`` changed, when the caller knows
    it. It is stamped with the new version (``_hierarchy_changed_at``), so only
    the descendant lists that contain it are rebuilt. Without it every
    descendant list in the process is.
    """
    HIERARCHY_VERSION[0] += 1
    STRUCTURE_VERSION[0] += 1
    if changed is None:
        UNSCOPED_HIERARCHY_VERSION[0] += 1
    else:
        object.__setattr__(changed, "_hierarchy_changed_at", HIERARCHY_VERSION[0])


_OPT_DISABLED = None


def _opt_disabled(name):
    """Bisect aid: ALGAN_OPT_DISABLE=fastpath,ranges,desccache,windows,torchquery,
    timeslice,lazyzeros,compactstate,rowdedup,clonememo,collate,gridnormals,
    gridcross,gridsoup,audiomix,audioprobe,staticbg,margindecay,strokesheets,
    strokepixels,solobands,packedfragsort,binfragsort,fusedbinkeys,hostbackoff,
    writerrepeats,writerview,unrecordedset,clonedattrs,unchangedbasis,rendergc,
    arenareuse,tilesync,loopsync,bgupload,exactfills,glossfuse,adaptivepool,
    acceldedup,densepricing disables individual optimizations (read once, first
    use). Two more, optixshadow and optixgather, keep one half of the OptiX side path
    (SETTINGS.raytracing.experimental.optix) on the software walk.
    ``benchmarks/_prep_timeslice_ab.py`` and its s05 companion A/B
    timeslice/lazyzeros through this; ``benchmarks/_query_rowdedup_parity.py``
    A/Bs rowdedup; ``benchmarks/_updater_clone_memo_parity.py`` A/Bs clonememo;
    ``benchmarks/_collated_fanout_parity.py`` A/Bs collate;
    ``benchmarks/_grid_normals_ab.py`` A/Bs gridnormals.

    Batch preparation's own: framewindows (replay windows located on the
    host), broadcastall, mergeshapes, circuitscale and replaybodies;
    ``tests/unit_tests/test_batch_build_*.py`` pin each against the path it
    disables.
    """
    global _OPT_DISABLED
    if _OPT_DISABLED is None:
        _OPT_DISABLED = frozenset(env_str("ALGAN_OPT_DISABLE", "").split(","))
    return name in _OPT_DISABLED


#: Event counts at or below which a plain scan beats the interval index, whose
#: tensor build is dominated by fixed per-op overhead at small sizes.
_SMALL_EVENT_SCAN = 64


def _event_interval_index(starts, ends):
    """Index ``[start, end)`` events so a window query need not scan them all.

    Both event lookups in :class:`FunctionTimeline` used to test every event the
    scene ever recorded against every queried time. That is O(scene) per batch
    and there are O(scene) batches, so O(n^2) over a render -- the same shape
    ``_by_caller`` exists to avoid, and the same one that makes the cost
    invisible on a short scene and dominant on a long one.

    Two bounds, both implied by the activity test rather than heuristics:

    * **From above**, via starts sorted ascending: an event that starts after
      the last queried time cannot contain any of them.
    * **From below**, via the running maximum end over that same order: it is
      non-decreasing, so at any position where it is still at or below the
      first queried time, *every* event up to there has already finished.

    So the survivors are a superset of the answer and the exact test still
    decides -- which keeps the result identical for unsorted ``times`` too,
    since only the min and max are used here.

    Kept in float64: the bounds are float32 and widening is exact, so neither
    comparison can round a boundary the wrong way and drop a live event.
    """
    order = torch.argsort(starts, stable=True)
    return (
        order,
        starts[order].double(),
        torch.cummax(ends[order], 0).values.double(),
    )


def _events_overlapping(index, times):
    """Event indices that may be active at ``times``, **ascending**.

    The ascending sort is load-bearing, not tidiness: replay re-executes
    functions in the order they were recorded, and this index works in
    start-sorted order.
    """
    order, sorted_starts, running_max_end = index
    hi = int(torch.searchsorted(sorted_starts, times.max().double(), right=True))
    lo = int(torch.searchsorted(running_max_end, times.min().double(), right=True))
    if lo >= hi:
        return order[:0]
    return order[lo:hi]


#: Torch -> numpy scalar types for :class:`_SortedFrameTimes`: the dtypes whose
#: comparison against a Python number it reproduces exactly.
_FRAME_TIME_SCALAR = {torch.float32: np.float32, torch.float64: np.float64}


class _SortedFrameTimes:
    """A batch's ascending frame times, for locating replay windows on the host.

    Replay re-executes every recorded function over the frames inside its
    window ``[start, replay_end)``. Finding them took a mask, ``nonzero``, two
    scalar reads (the slice test in :func:`_contiguous_time_selector`) and a
    gather per function application -- ten-odd small tensor ops, and on a CUDA
    animation device three host syncs, each -- and an explainer batch replays
    hundreds. Over ascending times the window is one contiguous run, located
    here by bisection on a host copy of the times read once per batch.

    Exact, not approximate: a comparison between a tensor and a Python number
    rounds the number to the tensor's dtype first (``s <= times`` is
    ``float32(s) <= times`` for float32 times), so comparing the same rounded
    bound against the times' exact values reproduces every mask bit for bit.
    :meth:`window` returns ``None`` for a bound it cannot round that way, and
    :meth:`for_times` declines unsorted times or other dtypes; both fall back
    to the tensor path.
    """

    __slots__ = ("values", "scalar")

    def __init__(self, values, scalar):
        self.values = values
        self.scalar = scalar

    @classmethod
    def for_times(cls, times):
        scalar = _FRAME_TIME_SCALAR.get(times.dtype)
        if scalar is None or times.dim() != 1 or _opt_disabled("framewindows"):
            return None
        values = times.tolist()
        # ``not a <= b`` also rejects a NaN, which no mask ever selects.
        if any(not a <= b for a, b in zip(values, values[1:])) or any(
            v != v for v in values[:1]
        ):
            return None
        return cls(values, scalar)

    def window(self, start, end):
        """``(first, stop)``: the frames with ``start <= t < end``, or ``None``."""
        if not (isinstance(start, (int, float)) and isinstance(end, (int, float))):
            return None
        if start != start:
            # A NaN start selects nothing in the mask (``nan <= t`` is False),
            # but bisects to 0; leave it to the tensor path.
            return None
        first = bisect.bisect_left(self.values, float(self.scalar(start)))
        stop = bisect.bisect_left(self.values, float(self.scalar(end)))
        return first, max(first, stop)


def _contiguous_time_selector(inds):
    """``inds`` as a ``slice`` when it selects one contiguous run of frames.

    :meth:`AttributeTimeline.get` / :meth:`~AttributeTimeline.modify` read the
    frame axis through ``active_time_inds``, and both already branch on it: a
    ``slice`` reads a view and writes a slice-assign, a tensor pays an
    advanced-index gather and a scatter. Outside replay the selector is
    ``slice(None)``; the tensor path exists only while
    :meth:`AnimationTimeline.set_state_to_times` is replaying recorded
    functions, which is where the great majority of the calls are.

    A replay window is the interval ``[start, replay_end)`` over the batch's
    ascending frame times, so the selected indices are contiguous. That is
    *tested* here rather than assumed, so a public caller passing unsorted
    ``times`` -- or an updater's clone-grouped frame set, which is genuinely
    scattered -- still gets the tensor path and the same answer.

    ``inds`` must be **ascending**, which is what makes the span test exact: a
    permutation of a contiguous run (``[0, 2, 1, 3]``) has the same first, last
    and length as the run itself and would convert wrongly. Both call sites
    satisfy it -- ``Tensor.nonzero`` returns indices in ascending order, and the
    updater's per-signature groups are appended while iterating those same
    ascending indices. Anything else plumbed in here needs checking against
    that, not against the shape.
    """
    if inds.shape[0] == 0:
        return inds
    first = int(inds[0])
    last = int(inds[-1])
    if last - first + 1 == inds.shape[0]:
        return slice(first, last + 1)
    return inds


class RowRanges:
    """A set of attribute-buffer rows stored as ordered [begin, end) runs.

    Every mob's rows are allocated as one contiguous block
    (:meth:`AttributeTimeline.add`), so the union of a subtree's rows is
    usually a handful of runs. Storing runs instead of one index per row keeps
    the per-mob descendant caches O(runs) rather than O(rows), and a
    single-run set lets the attribute buffers be read and written through
    plain slices instead of index gathers/scatters (see
    :meth:`AttributeTimeline.get` / :meth:`AttributeTimeline.modify`).

    ``pairs`` may be None for an uncompressible index set, in which case the
    materialized ``tensor()`` is the only representation. Adjacent runs are
    merged by the builders; duplicate or out-of-order runs are kept verbatim
    so the materialized tensor always equals the uncompressed concatenation.
    """

    __slots__ = ("pairs", "numel", "_tensor")

    def __init__(self, pairs, tensor=None):
        self.pairs = pairs
        self.numel = (
            sum(e - b for b, e in pairs) if pairs is not None else tensor.numel()
        )
        self._tensor = tensor

    def tensor(self):
        if self._tensor is None:
            if len(self.pairs) == 1:
                b, e = self.pairs[0]
                self._tensor = torch.arange(b, e)
            else:
                self._tensor = torch.cat([torch.arange(b, e) for b, e in self.pairs])
        return self._tensor

    @staticmethod
    def from_contiguous_blocks(inds_list):
        """Build from per-mob index tensors, each of which is a contiguous
        arange (how ``AttributeTimeline.add`` allocates). Returns None when a
        block is not contiguous (caller falls back to plain concatenation).
        """
        if len(inds_list) == 1:
            inds = inds_list[0]
            n = inds.numel()
            if n == 0:
                return RowRanges([])
            b = int(inds[0])
            e = int(inds[-1]) + 1
            if e - b != n:
                return None
            return RowRanges([(b, e)])
        pairs = []
        inds_list = sorted(inds_list, key=lambda x: x[0])
        for inds in inds_list:
            n = inds.numel()
            if n == 0:
                continue
            b = int(inds[0])
            e = int(inds[-1]) + 1
            if e - b != n:
                return None
            if pairs and pairs[-1][1] == b:
                pairs[-1] = (pairs[-1][0], e)
            else:
                pairs.append((b, e))
        return RowRanges(pairs)

    @staticmethod
    def from_runs(runs):
        """Build from a list of already-known ``(begin, end)`` integer runs
        (e.g. each mob's cached single-run range). Coalesces adjacent runs,
        equivalent to :meth:`from_contiguous_blocks` but without any per-row
        tensor indexing/conversion. ``runs`` must contain no empty runs.
        """
        if len(runs) == 1:
            return RowRanges([runs[0]])
        pairs = []
        for b, e in sorted(runs):
            if pairs and pairs[-1][1] == b:
                pairs[-1] = (pairs[-1][0], e)
            else:
                pairs.append((b, e))
        return RowRanges(pairs)


class Lifespan:
    """The [spawn, despawn) interval of one mob on its Scene timeline.

    ``start`` and ``end`` are zero-argument callables returning the spawn /
    despawn timestamp in seconds, or -1 when the mob has not (yet) spawned /
    despawned. They are stored as callables (:class:`TimelineEvent` s) because
    animation contexts rescale timestamps retroactively, so the final value is
    only known at render time.

    Lifespans are owned by the :class:`AnimationTimeline`
    (:meth:`AnimationTimeline.get_lifespan`), keyed by mob id.
    """

    __slots__ = ("_start", "_end")

    def __init__(self):
        self._start = _never
        self._end = _never

    @property
    def start(self):
        return self._start

    @start.setter
    def start(self, value):
        # Spawning (and un-spawning, see Mob.refresh_history) invalidates every
        # cached "is anything in this subtree spawned?" answer, so every
        # assignment -- not just the ones going through
        # TimelineManager.register_spawn -- bumps the global spawn version.
        self._start = value
        bump_spawn_version()
        bump_timing_version()
        bump_recording_rewrite_version()

    @property
    def end(self):
        return self._end

    @end.setter
    def end(self, value):
        self._end = value
        bump_timing_version()
        bump_recording_rewrite_version()


class EditRecord:
    """One recorded modification of an attribute's buffer rows.

    Stores the rows' *pre-modification* values together with the end time of
    the animation that made the modification: materialization reconstructs a
    row's base state at time ``t`` as the pre-value of the earliest-executed
    edit still unfinished at ``t``, then re-applies the functions active at
    ``t`` on top of it, in execution order.

    ``seq`` is the global execution (recording) order across all attributes,
    and ``event`` is the :class:`FunctionApplicationEvent` whose function made
    the modification (None for edits recorded outside animated functions).
    ``replay_end`` is the edit's *effective* end used for base selection: its
    own end time, extended over the replay windows of every earlier-executed
    edit that overlaps it in time on shared rows (see
    :meth:`AnimationTimeline._resolve_replay_windows`). It is resolved to a
    float at render time, once context rescaling is final.

    ``replay_value`` is set only on an edit recorded outside any animated
    function (``event`` None, e.g. an ``Off()`` assignment) whose window was
    extended over an earlier-executed animation still running on its rows: the
    values the edit wrote, which replay re-applies on top of that animation
    from the edit's own end, in execution order (see
    :meth:`AnimationTimeline._take_plain_write_values`). Without it nothing re-applied
    such an edit while the window was open, so the earlier animation's replay
    overwrote it until it finished -- hiding glyphs mid-entrance only took
    effect once the entrance was over.

    ``authored_target`` is optional: the exact value the author assigned,
    when the recording site can supply it (``Surface.color_texture``'s
    setter does). The state the write STORES is ``pre + (target - pre)``,
    which is an ulp off the authored value per element -- enough to void
    the ``k / 255`` provenance u8 texture storage needs. A segment window
    uses the authored value as its interpolation TARGET (only ever sampled
    through a weight, so the substitution stays inside the description's
    qualified tolerance); the states constant frames read remain the stored
    ones, bit for bit.
    """

    __slots__ = (
        "indexes",
        "values",
        "time",
        "seq",
        "event",
        "replay_end",
        "replay_value",
        "authored_target",
    )

    def __init__(self, indexes, values, time, seq=0, event=None):
        self.indexes = indexes
        self.values = values
        self.time = time
        self.seq = seq
        self.event = event
        self.replay_end = None
        self.replay_value = None
        self.authored_target = None


def _replay_window_end(f):
    """End of a function application's replay window: its context end time,
    extended to its edits' resolved ``replay_end`` when they overlap
    earlier-executed edits (never shrunk below the context end).
    """
    end = f.time.end
    if f.replay_end is None:
        return end
    return max(f.replay_end, end)


class EditQueryIndex:
    """Search structure over one attribute's edit log, on ``times``' device.

    ``head``/``sorted_edit_ids``/``sorted_values`` are the CSR form of the edit
    table: the edits touching row ``j`` occupy ``[head[j], head[j+1])``, in
    execution order (and therefore in non-decreasing ``edit_timestamps`` order,
    which :meth:`AttributeTimeline.prepare_for_queries` guarantees).
    Materializing a row's state at time ``t`` is an upper-bound search for
    ``t`` inside that row's segment.

    ``keys`` linearizes those per-row searches into a single globally sorted
    array so one :func:`torch.searchsorted` answers all of them:
    ``keys[m] = row(m) * n_ranks + rank(timestamp(m))``, where ``rank`` indexes
    the sorted unique timestamps. Integer ranks (rather than the timestamps
    themselves) keep the composite key exact, and the key is sorted because
    ``row`` is non-decreasing across the table and the rank is non-decreasing
    within every row.

    The edit log is immutable while frames are rendered, so this is built once
    per attribute per render job and cached (:meth:`AttributeTimeline._prepared_queries`).
    """

    __slots__ = (
        "head",
        "sorted_edit_ids",
        "edit_timestamps",
        "sorted_values",
        "unique_timestamps",
        "keys",
    )

    def __init__(
        self,
        head,
        sorted_edit_ids,
        edit_timestamps,
        sorted_values,
        unique_timestamps,
        keys,
    ):
        self.head = head
        self.sorted_edit_ids = sorted_edit_ids
        self.edit_timestamps = edit_timestamps
        self.sorted_values = sorted_values
        self.unique_timestamps = unique_timestamps
        self.keys = keys


class _EndpointLayout:
    """Mutable, over-allocated row ownership table for lifespan endpoints."""

    __slots__ = ("lifespans", "rows", "owners", "blocks", "used")

    def __init__(self, lifespans, rows, owners, blocks, used):
        self.lifespans = lifespans
        self.rows = rows
        self.owners = owners
        self.blocks = blocks
        self.used = used


class SegmentWindow:
    """One mob's rows of one attribute over one frame window, described as
    endpoint states plus per-frame interpolation instead of a materialized
    ``[T, rows, C]`` buffer.

    Produced by :meth:`AnimationTimeline._describe_segment_windows` for
    attributes that opted in (:meth:`AnimationTimeline.enable_segment_windows`)
    when the window's writers are all plain recorded assignments -- currently
    ``Surface.color_texture``, whose per-frame materialization is a whole
    image. Frame ``t``'s state is
    ``endpoints[index0[t]] + (endpoints[index1[t]] - endpoints[index0[t]]) *
    weights[t]``; the weights are the exact per-frame rate-function values the
    dense replay would have computed (same tensors, same ops, same shapes), so
    the only difference from the dense buffer is the lerp's re-association
    (``(post - pre) * a`` against the replay's ``change * a``) -- at most an
    ulp per texel, which is why the consumer's flip is a qualified exception
    rather than byte-identical.

    ``cache_key`` identifies the endpoint stack across batches (it is a tuple
    over the edit records the endpoints came from), so consumers can reuse
    per-stack work (u8 provenance, the stacked upload) while the same
    animation spans several frame windows. It is ``None`` when an endpoint was
    read from the mutable current state (the window runs past the last edit),
    which must not be cached.
    """

    __slots__ = ("rows", "endpoints", "index0", "index1", "weights", "cache_key")

    def __init__(self, rows, endpoints, index0, index1, weights, cache_key):
        self.rows = rows
        self.endpoints = endpoints
        self.index0 = index0
        self.index1 = index1
        self.weights = weights
        self.cache_key = cache_key

    def evaluate(self):
        """The window's dense ``[T, rows, C]`` state, for fallback fills.

        Only the escape hatch reads this (an updater discovering the mob
        mid-window, see :meth:`AnimationTimeline.trace_updater_mob_access`);
        ordinary consumption samples the endpoints in the render kernel.
        """
        e0 = self.endpoints[self.index0]
        e1 = self.endpoints[self.index1]
        return (e0 + (e1 - e0) * self.weights.view(-1, 1)).unsqueeze(1)


def _prepare_array_state_queries(times, N, edits):
    """Build the CSR representation of an attribute's edits, plus the sorted
    composite search key described on :class:`EditQueryIndex`.

    The edit log is immutable while frames are rendered.  Keeping this work
    separate from the actual time query lets :class:`AttributeTimeline` cache
    the concatenation, stable sort and row-boundary construction across frame
    batches.
    """
    device = times.device
    edit_timestamps = torch.tensor(
        [edit["timestamp"] for edit in edits], dtype=times.dtype, device=device
    )
    edit_sizes = torch.tensor(
        [edit["indexes"].shape[0] for edit in edits], dtype=torch.int64, device=device
    )
    flat_indices = torch.cat([edit["indexes"].to(device) for edit in edits])
    flat_values = torch.cat([edit["values"].to(device) for edit in edits])
    flat_edit_ids = torch.repeat_interleave(edit_sizes).to(torch.int32)
    perm = torch.argsort(flat_indices, stable=True)
    sorted_indices = flat_indices[perm]
    sorted_edit_ids = flat_edit_ids[perm]
    sorted_values = flat_values[perm]
    grid = torch.arange(N + 1, dtype=torch.int64, device=device)
    head = torch.searchsorted(sorted_indices, grid)

    unique_timestamps = torch.unique(edit_timestamps)
    # rank(timestamp) is exact: every edit timestamp is present in the sorted
    # unique values, so searchsorted returns its index there.
    edit_ranks = torch.searchsorted(unique_timestamps, edit_timestamps)
    row_of = torch.repeat_interleave(head[1:] - head[:-1])
    keys = row_of.mul_(unique_timestamps.shape[0]).add_(
        edit_ranks[sorted_edit_ids.to(torch.int64)]
    )
    return EditQueryIndex(
        head,
        sorted_edit_ids,
        edit_timestamps,
        sorted_values,
        unique_timestamps,
        keys,
    )


#: Cap on the temporary index buffer one :func:`_query_row_states` chunk builds
#: (bytes). Frame windows are split so the composite-key gather stays cache
#: friendly and its peak is bounded independently of the window size.
_QUERY_CHUNK_BYTES = 32 << 20


def _sparsely_written_zeros(shape, dtype, device):
    """Zeros for a buffer only a minority of which will be written.

    ``torch.zeros`` is ``empty`` + an explicit ``memset`` over the whole
    allocation. The rematerialization buffer is ``[T, N, D]`` where ``N`` is
    every row the scene ever allocated, and a render window writes ~30% of them
    -- so the memset touches (and resident-faults) three times the pages the
    batch will ever look at. ``np.zeros`` is ``calloc``, and an allocation this
    size comes straight from the OS page allocator already zeroed, so only the
    pages actually touched are ever charged. Measured on the reference scene's
    shapes (``benchmarks/_p1_zerofill_ab.py``): the fill goes from 8-77 ms to
    ~0.1 ms, and fill + scatter together 1.14-1.31x.

    Byte-identical -- both produce zeros. CPU only: on CUDA the fill is a
    device memset and numpy has nothing to offer. Falls back to ``torch.zeros``
    for any dtype numpy cannot express (``bfloat16``), so the caller never has
    to know which it got.
    """
    if device.type != "cpu" or _opt_disabled("lazyzeros"):
        return torch.zeros(shape, dtype=dtype, device=device)
    try:
        return torch.from_numpy(np.zeros(shape, dtype=_NUMPY_DTYPES[dtype]))
    except KeyError:
        return torch.zeros(shape, dtype=dtype, device=device)


def _query_row_states(times, index, rows=None):
    """Materialize ``rows`` (all rows when None) of one attribute at ``times``.

    Returns the compact ``[T, R, D]`` result; the caller places it in whatever
    layout it needs. See :class:`EditQueryIndex` for the search key.
    """
    head = index.head
    keys = index.keys
    sorted_values = index.sorted_values
    T = times.shape[0]
    N = head.shape[0] - 1
    U = keys.shape[0]
    D = sorted_values.shape[1]
    R = N if rows is None else rows.shape[0]

    # The search runs where the (small) index lives; the values -- and so the
    # result -- may live on the render device for a wide attribute (see
    # AttributeTimeline._prepared_queries), where every gather below indexes
    # a device tensor with animation-device indices, which torch allows.
    out_device = sorted_values.device
    if U == 0 or R == 0 or T == 0:
        return torch.zeros((T, R, D), dtype=sorted_values.dtype, device=out_device)

    if rows is None:
        ends = head[1:]
        bases = torch.arange(N, dtype=torch.int64, device=head.device)
    else:
        ends = head[rows + 1]
        bases = rows
    # Row j's keys live in [j * n_ranks, (j + 1) * n_ranks), so searching for
    # j * n_ranks + rank lands inside row j's segment (or on its end).
    bases = bases * index.unique_timestamps.shape[0]
    # Number of distinct timestamps <= t; an edit outlives t exactly when its
    # rank is >= this, which is what the composite-key search finds.
    query_ranks = torch.searchsorted(
        index.unique_timestamps, times.contiguous(), right=True
    )

    # A frame's answer depends on its time ONLY through that rank, so two
    # frames of the window with no edit boundary between them read exactly the
    # same rows of ``sorted_values``. A render window is a few seconds of a
    # scene whose edits are authored in blocks, so it usually covers far fewer
    # distinct boundaries than it has frames -- do the search and the (random
    # access) value gather once per distinct rank and expand the result back
    # over the frames, which is a contiguous per-frame copy. Bit-identical by
    # construction: equal ranks select equal ``low``.
    unique_ranks, inverse = torch.unique(query_ranks, return_inverse=True)
    ranks = query_ranks
    if int(unique_ranks.shape[0]) < T:
        ranks = unique_ranks
    else:
        inverse = None
    S = int(ranks.shape[0])
    # Every element is written below: constant rows by the broadcast
    # assignment, the rest by the chunked loop.
    out = torch.empty((S, R, D), dtype=sorted_values.dtype, device=out_device)

    # A row's answer depends on the rank only through where the search lands
    # among its own few edits, and that landing index is monotone in the rank.
    # Search every row once at the window's lowest and highest rank: where the
    # two land on the same key position, every intermediate rank lands there
    # too, so the row's value is constant across the whole window -- gather it
    # once and broadcast. Only rows with an edit boundary strictly inside the
    # window pay the per-rank search, and a batch window is a few seconds of a
    # scene whose edits are authored in blocks, so those are a small minority
    # of the rows the scene has accumulated. Bit-identical by construction:
    # equal ``low`` selects equal values. The threshold is the search-count
    # break-even (2R endpoint searches against S * n_const saved), so a window
    # in which most rows are changing keeps the dense path.
    chg_cols = None
    if S > 1 and not _opt_disabled("rowdedup"):
        low_lo = torch.searchsorted(keys, bases + ranks.amin())
        low_hi = torch.searchsorted(keys, bases + ranks.amax())
        const_mask = low_lo == low_hi
        chg_cols = (~const_mask).nonzero().view(-1)
        if int(chg_cols.shape[0]) * S > R * (S - 2):
            chg_cols = None
        else:
            const_cols = const_mask.nonzero().view(-1)
            low_c = low_lo.index_select(0, const_cols)
            empty_c = low_c >= ends.index_select(0, const_cols)
            vals_c = sorted_values[low_c.clamp_(max=U - 1)]
            vals_c.masked_fill_(empty_c.unsqueeze(-1).to(out_device), 0.0)
            out[:, const_cols] = vals_c
            bases = bases.index_select(0, chg_cols)
            ends = ends.index_select(0, chg_cols)

    Rq = int(bases.shape[0])
    if Rq:
        chunk = max(1, min(S, _QUERY_CHUNK_BYTES // max(1, Rq * 8)))
        for start in range(0, S, chunk):
            stop = min(start + chunk, S)
            low = torch.searchsorted(
                keys, (bases.unsqueeze(0) + ranks[start:stop].unsqueeze(1)).view(-1)
            ).view(stop - start, Rq)
            empty = low >= ends
            values = sorted_values[low.clamp_(max=U - 1)]
            # Rows with no edit still live at t read as zero, exactly as the
            # kernel wrote them (masked_fill, not a multiply, so non-finite
            # recorded values cannot leak in as NaN).
            values.masked_fill_(empty.unsqueeze(-1).to(out_device), 0.0)
            if chg_cols is None:
                out[start:stop] = values
            else:
                out[start:stop, chg_cols] = values
    if inverse is not None:
        out = out.index_select(0, inverse.to(out_device))
    return out


def generate_array_states(times, N, edits, *, active_rows=None, prepared=None):
    """
    Generates the state of an array given its history of edits.

    Parameters
    ----------
    times : torch.Tensor
        Shape [T], the inquiry times.
    N : int
        Length of the output vector.
    edits : list of dict
        Each dict contains 'indexes' (tensor of shape [M_i], values in
        [0, N-1]), 'values' (tensor of shape [M_i, D]) and 'timestamp'
        (float scalar). Timestamps must be non-decreasing along every row
        (i.e. among the edits containing any given index) — the per-row
        upper-bound search relies on it. prepare_for_queries guarantees this
        by passing edits in execution order with their replay-extended end
        times.
    """
    device = times.device
    T = times.shape[0]

    if len(edits) == 0:
        return torch.zeros((T, N, 1), dtype=torch.float32, device=device)

    if prepared is None:
        prepared = _prepare_array_state_queries(times, N, edits)
    D = prepared.sorted_values.shape[1]
    dtype = prepared.sorted_values.dtype

    if active_rows is not None:
        active_rows = active_rows.to(device=device, dtype=torch.int64)

    if _opt_disabled("torchquery"):
        return _generate_array_states_taichi(
            times, N, prepared, active_rows, T, D, dtype, device
        )

    if active_rows is None:
        return _query_row_states(times, prepared)
    # Keep the full global row layout for animated-function replay. Rows
    # outside this window's working set stay zero and are never consumed by
    # primitive preparation for this batch.
    out = _sparsely_written_zeros((T, N, D), dtype, device)
    if active_rows.numel():
        out.index_copy_(
            1, active_rows, _query_row_states(times, prepared, active_rows).to(device)
        )
    return out


def _generate_array_states_taichi(times, N, prepared, active_rows, T, D, dtype, device):
    """Original Taichi implementation of :func:`generate_array_states`, kept as
    the A/B reference for the torch query (``ALGAN_OPT_DISABLE=torchquery``).

    Not used by default: Taichi's arch is the *render* device, so launching
    these kernels with the CPU animation tensors makes Taichi stage every
    argument -- including the whole ``[T, N, D]`` result -- through VRAM, on
    the batch-prep worker thread that is deliberately kept off the GPU. The
    import is deferred so the animation timeline no longer pulls Taichi in.
    """
    from algan.animation_timeline.utils_taichi import (
        _query_selected_state_from_edits,
        _query_state_from_edits,
    )

    if active_rows is None:
        out = torch.empty((T, N, D), dtype=dtype, device=device)
        _query_state_from_edits(
            times,
            prepared.head,
            prepared.sorted_edit_ids,
            prepared.edit_timestamps,
            prepared.sorted_values,
            out,
        )
    else:
        out = torch.zeros((T, N, D), dtype=dtype, device=device)
        if active_rows.numel():
            _query_selected_state_from_edits(
                times,
                active_rows,
                prepared.head,
                prepared.sorted_edit_ids,
                prepared.edit_timestamps,
                prepared.sorted_values,
                out,
            )
    return out


#: Ceiling on the *speculative* row capacity an :class:`AttributeTimeline`
#: reserves before any Mob has claimed a row, in bytes. The reservation used to
#: be a flat 256 rows, which is the right shape for the attributes the engine
#: registers (``location`` D=3, ``color`` D=5, ``basis`` D=9) but is a *row*
#: budget, so its cost scales with channel width. ``Surface.color_texture`` is
#: ``H * W * 5`` channels wide, so 256 rows is gigabytes of speculative capacity
#: for the one or two rows a textured Mob ever uses. Budgeting bytes instead
#: leaves every narrow attribute at exactly 256 rows -- the break-even is
#: D=1024, two orders of magnitude above the widest one registered -- and lets
#: :meth:`AttributeTimeline.add` grow the wide ones on demand.
_INITIAL_RESERVATION_BYTES = 1 << 20


#: Attributes at least this wide materialize their per-frame state on the render
#: device (see :func:`_wide_attr_materialize_device`). A color texture is
#: ``H * W * 5`` channels -- 7.9M for a 1774x887 image -- while every geometric
#: or material attribute is under 16, so the threshold only ever selects
#: textures and leaves the ordinary attributes exactly where they were.
WIDE_ATTR_MIN_CHANNELS = 1 << 16


def _wide_attr_materialize_device(channels):
    """Device a materialized ``[T, rows, channels]`` window should live on.

    The edit log and the authoring state of every attribute stay on the
    animation device (the CPU by default): they are written once and read by
    a binary search. What a frame batch *materializes* is different -- for a
    texture it is a whole image per frame per row, and replaying the
    assignment that animates it is one lerp over all of those texels (``base
    + change * a(t)``), then a copy into the buffer, then the premultiply the
    primitive build does, and every one of those is a T x 31 MB pass that on a
    two-core box costs ~150 ms per frame -- more than the whole rest of batch
    preparation. On the render device the same passes are memory-bound at
    hundreds of GB/s, and the result is where the renderer wanted it anyway
    (the scene merge runs there by default), so the per-frame upload
    disappears too. Returns ``None`` for the animation device.

    ``ALGAN_WIDE_ATTR_RENDER_DEVICE=0`` keeps every attribute on the
    animation device (A/B; the GPU lerp can differ from the CPU one in the
    last ulp, so the arms are only expected to agree to within the usual
    rounding tolerance).
    """
    if channels < WIDE_ATTR_MIN_CHANNELS:
        return None
    device = render_device()
    if device.type not in ("cuda", "mps"):
        return None
    if not env_flag("ALGAN_WIDE_ATTR_RENDER_DEVICE", True):
        return None
    return device


#: The render device a wide attribute has already been placed on, or ``None``
#: while no such attribute exists. A texture's ``[T, rows, channels]`` window is
#: allocated where :func:`_wide_attr_materialize_device` said at construction
#: time, so once one exists the render device can no longer move under it;
#: ``SETTINGS.computing.set(render_device=...)`` reads this and refuses.
#:
#: Process-global rather than Scene-owned because the device it guards is:
#: attribute timelines belong to Scenes, but a change would invalidate the wide
#: ones in *every* live Scene, not just the active one.
_WIDE_ATTR_DEVICE_PIN = None


def wide_attribute_device_pin():
    """The render device a wide attribute is pinned to, or ``None``."""
    return _WIDE_ATTR_DEVICE_PIN


def _note_wide_attribute(device):
    """Record that an attribute timeline placed a window on ``device``."""
    global _WIDE_ATTR_DEVICE_PIN
    if device is not None:
        _WIDE_ATTR_DEVICE_PIN = device


def clear_wide_attribute_device_pin():
    """Forget the pin, because the timelines holding it are gone.

    Called from :meth:`SceneManager.reset`, which is what tears every Scene --
    and so every ``AttributeTimeline`` -- down. The daemon runs it between
    scripts, so one script's texture cannot freeze the next one's device.
    """
    global _WIDE_ATTR_DEVICE_PIN
    _WIDE_ATTR_DEVICE_PIN = None


def _initial_buffer_rows(channels, requested):
    """Rows to reserve up front for an attribute ``channels`` wide.

    Never fewer than 2: ``add`` grows when ``new_pointer >= buffer_size``, so a
    buffer of ``B`` rows holds ``B - 1`` and a 1-row reservation would
    reallocate on the very first Mob.
    """
    row_bytes = max(1, int(channels)) * 4
    return max(2, min(int(requested), _INITIAL_RESERVATION_BYTES // row_bytes))


_COUNT_WITH_A_DECIMAL_NUMBER = (
    "Updaters can set any animatable attribute (location, color, opacity, ...) "
    "but not restructure a Mob. For a value that counts up, use Algan's "
    "DecimalNumber, whose digits animate without rebuilding geometry, with room "
    "for the largest value it will show:\n\n"
    "    display = DecimalNumber(0.0, integer_places=2).spawn()\n"
    "    display.add_updater(lambda m, t: m.set_value(10 * t))\n"
)


def _reshaped_during_render(mob, needs, advice=_COUNT_WITH_A_DECIMAL_NUMBER):
    """The error for an updater that restructures a Mob while frames render."""
    name = type(mob).__name__
    subject = "A Mob" if name == "Mob" else f"A {name}"
    return UnsupportedFeatureError(
        f"{subject} tried to rebuild its own geometry from inside an updater, "
        f"{needs} is fixed when the scene is authored, so a Mob cannot reshape "
        f"itself while frames are being rendered.\n\n{advice}"
    )


class _ReplayUpdaterOneFrameAtATime(BaseException):
    """Abandons a batched updater call that began building a Mob.

    Raised by :meth:`AnimationTimeline.add_mob_attr` and caught by the replay
    loop, which then runs the updater once per frame. A ``BaseException`` so an
    ``except Exception`` in the updater cannot swallow it.
    """


class AttributeTimeline:
    """
    A Scene-owned timeline recording every Mob row for one attribute.

    Edits (:class:`EditRecord` s) are kept in execution order; materialization
    sets each row's base state at time ``t`` to the pre-modification value of
    the row's earliest-executed edit whose (replay-extended) end is after
    ``t``, over which :meth:`AnimationTimeline.set_state_to_times` re-applies
    the functions whose replay windows cover ``t``, in execution order. This
    makes edits that overlap in time (including edits ending at the same
    time) rematerialize to the same chain of states they produced when
    recorded.
    """

    def __init__(
        self, channels, buffer_size=256, attr_name=None, record_end_points=False
    ):
        self.attr_name = attr_name
        self.record_end_points = record_end_points
        # Where a materialized frame window lives; None = wherever the query
        # built it (the animation device). See _wide_attr_materialize_device.
        self.materialize_device = _wide_attr_materialize_device(channels)
        _note_wide_attribute(self.materialize_device)
        self.current_state = torch.empty(
            (1, _initial_buffer_rows(channels, buffer_size), channels)
        )  # latest state after all edits.
        self.active_state = (
            self.current_state
        )  # pointer to active state used to fulfil get requests.
        # Global row -> column in ``active_state``, or -1 for a row this window
        # did not materialize. ``None`` means active_state is in global row
        # order and no translation is needed (current_state, and the all-rows
        # materialization public callers get). See _set_active_row_map.
        self._active_row_map = None
        # Backing store for that map, grown in place across batches so a
        # window costs O(active rows) rather than O(every row ever allocated).
        self._row_map_buffer = None
        # Zero-copy numpy view of that buffer for scalar reads; see
        # _set_active_row_map. None when the map is not on the CPU.
        self._row_map_np = None
        # The rows currently written into the map, so the next window can clear
        # just those instead of rewriting the whole buffer.
        self._mapped_rows = None
        self.active_time_inds = slice(None, None, None)
        self.rematerialized_times = None
        # First row claimed after the current replay began, or None outside a
        # replay. Rows at or above it belong to Mobs an updater built while
        # frames were materializing: they have no history in this window, so
        # they are read and written through ``current_state`` (see
        # _replay_born_rows) and released when the replay ends.
        self._replay_row_floor = None
        self.pointer = 0
        self.edits = []
        self._is_ready_for_queries = False
        self._prepared_edit_count = 0
        self._edits_sorted = []
        self._query_cache = {}
        self.mob_id_to_inds = {}
        self.mob_id_to_ranges = {}
        # mob id -> the CarriedRows of its latest split, while they are its rows.
        self.carried = {}
        # Bumped whenever a Mob's rows are handed over, dropped or re-allocated
        # -- every change to ``mob_id_to_inds`` except a new Mob's first rows --
        # so a cache of which rows belong to which Mobs can tell it still holds
        # (``Group._member_box``).
        self.rows_version = 0
        self.mob_id_to_starts = {}
        self.mob_id_to_ends = {}
        self._endpoint_layout_revision = 0
        self._endpoint_layout_cache = None
        self._pending_start_endpoints = []
        self._pending_end_endpoints = []
        self._dirty_endpoint_rows = set()
        self._dirty_start_endpoints = set()
        self._dirty_end_endpoints = set()
        self._end_points = None
        self._end_points_version = None

    def set_start_point(self, mob, starts):
        replacing = mob.id in self.mob_id_to_starts
        self.mob_id_to_starts[mob.id] = starts
        if replacing:
            self._dirty_start_endpoints.add(mob.id)
            self._invalidate_endpoint_values()
        else:
            self._pending_start_endpoints.append((mob.id, starts))
            self._invalidate_endpoint_values()

    def set_end_point(self, mob, ends):
        replacing = mob.id in self.mob_id_to_ends
        self.mob_id_to_ends[mob.id] = ends
        if replacing:
            self._dirty_end_endpoints.add(mob.id)
            self._invalidate_endpoint_values()
        else:
            self._pending_end_endpoints.append((mob.id, ends))
            self._invalidate_endpoint_values()

    def invalidate_prepared_queries(self, *, retain_edit_prefix=False):
        """Drop data derived from the recorded edit log.

        The temporary ``active_state`` produced while rendering is deliberately
        not part of this cache.  Normal recording-time writes, row allocation,
        topology migration, and rollback of transient replay-window timestamps
        call this method; merely returning to ``current_state`` does not.

        Ordinary recording and row growth are append-only, so they can retain
        the already-normalized edit dictionaries. Topology migration and
        replay-window rollback mutate earlier records and request a full reset.
        """
        self._is_ready_for_queries = False
        self._query_cache.clear()
        if not retain_edit_prefix:
            self._prepared_edit_count = 0
            self._edits_sorted.clear()

    def _invalidate_endpoint_layout(self):
        self._endpoint_layout_revision += 1
        self._endpoint_layout_cache = None
        self._pending_start_endpoints.clear()
        self._pending_end_endpoints.clear()
        self._dirty_endpoint_rows.clear()
        self._dirty_start_endpoints.clear()
        self._dirty_end_endpoints.clear()
        self._end_points_version = None

    def _invalidate_endpoint_values(self):
        self._endpoint_layout_revision += 1
        self._end_points_version = None

    def get_current_values(self):
        return self.current_state[:, : self.pointer]

    def _set_active_row_map(self, active_rows):
        """Point global rows at their columns in a compact ``active_state``.

        ``active_state`` holds only the window's live rows, so every reader has
        to go through this. The map itself is the one thing that stays
        full-width -- but at 8 bytes a row against ``T * D * 4``, it is ~150x
        smaller than the buffer it replaces on the reference scene, and it is
        grown in place and rewritten only where it changed, so a batch costs
        O(active rows) rather than O(every row ever allocated).

        ``active_rows`` must be ascending (``rows_for_mob_ids`` coalesces runs
        and the ``extra_rows`` union sorts), which is what makes the map
        monotone -- and monotonicity is what lets :meth:`_compact_span` decide a
        whole contiguous range from its two endpoints.
        """
        width = self.pointer + 1
        rows = active_rows.to(dtype=torch.int64)
        buffer = self._row_map_buffer
        if buffer is None or buffer.shape[0] < width or buffer.device != rows.device:
            buffer = torch.full(
                (max(width, 1 if buffer is None else buffer.shape[0] * 2),),
                -1,
                dtype=torch.int64,
                device=rows.device,
            )
            self._mapped_rows = None
        if self._mapped_rows is not None and self._mapped_rows.numel():
            buffer[self._mapped_rows] = -1
        if rows.numel():
            buffer[rows] = torch.arange(
                rows.numel(), dtype=torch.int64, device=rows.device
            )
        self._row_map_buffer = buffer
        self._mapped_rows = rows
        self._active_row_map = buffer
        # A zero-copy numpy view of the same memory, purely so _compact_span
        # can read two scalars per accessor call without paying torch's
        # ~10 us-per-element scalar extraction. That cost is invisible on the
        # reference scene and dominates a suite of small scenes: it put the
        # fast suite from 130 s to 184 s before this went in. Rebuilt here
        # because a reallocation above invalidates the view; in-place writes
        # (materialize_additional_rows) stay visible through it.
        self._row_map_np = buffer.numpy() if buffer.device.type == "cpu" else None

    def _clear_active_row_map(self):
        """Return to global row order (``active_state`` indexed by row id)."""
        if self._mapped_rows is not None and self._mapped_rows.numel():
            self._row_map_buffer[self._mapped_rows] = -1
        self._mapped_rows = None
        self._active_row_map = None
        self._row_map_np = None

    def _compact_span(self, b, e):
        """Columns for global rows ``[b, e)``, or ``None`` if not one run.

        Endpoints are enough: the map is the rank of each row within the
        ascending ``active_rows``, so if row ``b`` is live and row ``e - 1``
        sits exactly ``e - 1 - b`` columns later, every row between them is
        live and consecutive too.
        """
        row_map = self._active_row_map
        if row_map is None:
            return b, e
        if e <= b:
            return 0, 0
        if e > row_map.shape[0]:
            # Rows allocated after this window was materialized. The full-width
            # buffer answered these with a silently truncated slice; the gather
            # path below reads them as zero, which is what an unmaterialized
            # row means everywhere else here.
            return None
        scalars = self._row_map_np if self._row_map_np is not None else row_map
        first = int(scalars[b])
        if first < 0 or int(scalars[e - 1]) != first + (e - 1 - b):
            return None
        return first, first + (e - b)

    def _compact_index(self, rows):
        """``(columns, live_mask)`` for arbitrary global ``rows``.

        ``live_mask`` is ``None`` when every row is live (the common case), and
        otherwise marks the rows this window did not materialize -- which read
        as zero, exactly as they did when the buffer was full width and those
        rows were left zeroed.
        """
        row_map = self._active_row_map
        if row_map is None:
            return rows, None
        try:
            mapped = row_map[rows]
        except IndexError:
            # See _compact_span: rows allocated after this materialization are
            # not in the map at all, and read as zero rather than raising.
            # Handled on the exception rather than by a bounds check, so the
            # ordinary path does not pay a reduction over `rows` every call.
            width = row_map.shape[0]
            mapped = torch.where(
                rows < width,
                row_map[rows.clamp(max=width - 1)],
                torch.full_like(rows, -1),
            )
        live = mapped >= 0
        if bool(live.all()):
            return mapped, None
        # Left unclamped on purpose: every caller selects the live entries
        # before indexing, and a clamped -1 would silently read column 0 --
        # which is not even a valid index when the window materialized no rows
        # at all and the buffer is [T, 0, D].
        return mapped, live

    def _effective_time_inds(self):
        """The frame selector to read/write with, or all of them.

        ``active_time_inds`` selects frames of a *materialized window*. It is
        set on every attribute timeline the replay touches, but a timeline
        that never materialized one is still pointing at ``current_state``,
        which holds a single timeless frame -- every frame of the batch reads
        the same values. Slicing that with a window's selector (``slice(4, 6)``
        of a one-frame buffer) yields no frames at all, which reaches callers
        as an empty tensor a long way from here. Only that empty case is
        rewritten, so a selector that does address the buffer is left alone.
        """
        t = self.active_time_inds
        if self.active_state is not self.current_state:
            return t
        frames = self.active_state.shape[0]
        if isinstance(t, slice):
            start, stop, step = t.indices(frames)
            selects_nothing = len(range(start, stop, step)) == 0
        else:
            selects_nothing = t.numel() > 0 and int(t.min()) >= frames
        return slice(None, None, None) if selects_nothing else t

    def _modify_time_inds(self):
        """``_effective_time_inds`` for the write path, identity-checked first."""
        if self.active_state is self.current_state:
            return self._effective_time_inds()
        return self.active_time_inds

    def _replay_born_rows(self, rows):
        """Mask of ``rows`` claimed after the current replay began, or ``None``.

        Only meaningful while a window is materialized: with ``active_state``
        still pointing at ``current_state`` every row already reads and writes
        the authoritative buffer, which is what these rows want anyway.
        """
        floor = self._replay_row_floor
        # ``pointer <= floor`` is the overwhelmingly common case -- it means no
        # updater in this render has built anything -- and it is checked first
        # so the hot read path never pays for the elementwise comparison.
        if (
            floor is None
            or self.pointer <= floor
            or self.active_state is self.current_state
        ):
            return None
        born = rows >= floor
        return born if bool(born.any()) else None

    def _current_state_rows(self, rows, n_times):
        """``rows`` of ``current_state``, broadcast over ``n_times`` frames."""
        block = self.current_state[0, rows].unsqueeze(0)
        if block.device != self.active_state.device:
            block = block.to(self.active_state.device)
        return block.expand(n_times, -1, -1)

    def get(self, key, copy=True):
        if isinstance(key, RowRanges):
            if (
                not _opt_disabled("ranges")
                and key.pairs is not None
                and len(key.pairs) == 1
                # A span reaching into replay-born rows has to go through the
                # gather path below, which reads them from current_state.
                and not (
                    self._replay_row_floor is not None
                    and key.pairs[0][1] > self._replay_row_floor
                )
            ):
                # Contiguous rows: slice instead of index-gather. The clone
                # keeps the copy semantics of advanced indexing (callers may
                # mutate the result in place); read-only callers that only feed
                # the value into out-of-place arithmetic pass copy=False to skip
                # it (the dominant cost during mob construction).
                b, e = key.pairs[0]
                span = self._compact_span(b, e)
                if span is not None:
                    t = self.active_time_inds
                    if self.active_state is self.current_state:
                        t = self._effective_time_inds()
                    # Frames and rows in one indexing op: the same view (or
                    # gather) as slicing the rows first and the frames after,
                    # for one op's dispatch instead of two on the hottest read.
                    if isinstance(t, slice):
                        block = self.active_state[t, span[0] : span[1]]
                        return block.clone() if copy else block
                    return self.active_state[t.view(-1), span[0] : span[1]]
            key = key.tensor()
        columns, live = self._compact_index(key)
        t = self.active_time_inds
        if self.active_state is self.current_state:
            t = self._effective_time_inds()
        born = self._replay_born_rows(key)
        if live is None and born is None:
            return self.active_state[t, columns]
        # Rows this window did not materialize read as zero, exactly as they
        # did when the buffer was full width and those rows were left zeroed.
        # Built as zeros and filled, rather than gathered and masked, because
        # a window whose working set is empty leaves a [T, 0, D] buffer with no
        # column to gather from at all.
        n_times = self.active_state[t].shape[0] if isinstance(t, slice) else t.numel()
        out = self.active_state.new_zeros(
            (n_times, key.shape[0], self.active_state.shape[2])
        )
        if born is not None:
            # A born row has no column in the window, however wide it is.
            live = ~born if live is None else live & ~born
        kept = (
            torch.arange(key.shape[0], device=columns.device)
            if live is None
            else live.nonzero().view(-1)
        )
        if kept.numel():
            out[:, kept] = self.active_state[t, columns[kept]]
        if born is not None:
            # Built by an updater during this very replay, so the frame window
            # holds nothing for it: its constructed values are the answer.
            born_rows = born.nonzero().view(-1)
            out[:, born_rows] = self._current_state_rows(key[born_rows], n_times)
        return out

    #: Writes made through :meth:`modify`, by any timeline: whether a replayed
    #: updater has written anything yet (see AnimationTimeline.add_mob_attr).
    write_count = 0

    def modify(self, key, value):
        AttributeTimeline.write_count += 1
        # Replaying an animation modifies the temporary materialized buffer,
        # not the recorded edit log/current state.  Invalidating the prepared
        # CSR query data here made every frame batch rebuild and re-sort the
        # identical edit history. Recording-time writes still invalidate it.
        if self.active_state is self.current_state:
            self.invalidate_prepared_queries(retain_edit_prefix=True)
        elif torch.is_tensor(value) and value.device != self.active_state.device:
            # A window materialized on the render device (materialize_device)
            # takes replayed writes computed wherever the recorded arguments
            # live; the authoring state never moves, so this is replay-only.
            value = value.to(self.active_state.device)
        if isinstance(key, RowRanges):
            if (
                not _opt_disabled("ranges")
                and key.pairs is not None
                and len(key.pairs) == 1
            ):
                # Contiguous rows: slice-assign instead of index-scatter.
                b, e = key.pairs[0]
                span = (
                    None
                    # As in get: a span reaching replay-born rows takes the
                    # scatter path, which sends them to current_state.
                    if (
                        self._replay_row_floor is not None
                        and e > self._replay_row_floor
                    )
                    else self._compact_span(b, e)
                )
                if span is not None:
                    t = self.active_time_inds
                    if self.active_state is self.current_state:
                        t = self._effective_time_inds()
                    if isinstance(t, slice):
                        self.active_state[t, span[0] : span[1]] = value
                    else:
                        self.active_state[t.view(-1), span[0] : span[1]] = value
                    return self
            key = key.tensor()
        columns, live = self._compact_index(key)
        born = self._replay_born_rows(key)
        if born is not None:
            # A Mob built by this replay keeps its state in current_state, so
            # the updater that built it can go on to move or recolor it.
            self._modify_replay_born(key, born, value)
            if bool(born.all()):
                return self
            live = ~born if live is None else live & ~born
        if live is None:
            self.active_state[self._modify_time_inds(), columns] = value
            return self
        # Rows this window did not materialize have no column to write to.
        # Dropping those writes matches the full-width buffer, where they
        # landed in a row nothing would read: primitive preparation consumes
        # only the working set, and a row discovered late comes back through
        # materialize_additional_rows, which gives it a column first.
        kept = live.nonzero().view(-1)
        if kept.numel() == 0:
            return self
        if (
            torch.is_tensor(value)
            and value.dim() >= 2
            and value.shape[-2] == live.shape[0]
        ):
            # Per-row values: drop the rows whose writes are being discarded.
            # A broadcast value (scalar, or a singleton row axis) passes through.
            value = value.index_select(-2, kept)
        self.active_state[self._modify_time_inds(), columns[kept]] = value
        return self

    def _modify_replay_born(self, rows, born, value):
        """Write ``value``'s replay-born rows straight into ``current_state``.

        ``current_state`` carries no time axis, so a per-frame value collapses
        to its last frame -- the state the Mob is left in, which is what the
        next read inside the same updater call wants.
        """
        born_rows = rows[born.nonzero().view(-1)]
        if not born_rows.numel():
            return
        if torch.is_tensor(value):
            if value.dim() >= 2 and value.shape[-2] == born.shape[0]:
                value = value.index_select(-2, born.nonzero().view(-1))
            while value.dim() > 2 and value.shape[0] > 1:
                value = value[-1:]
            value = value.reshape(-1, value.shape[-1])
            if value.device != self.current_state.device:
                value = value.to(self.current_state.device)
        self.current_state[0, born_rows] = value

    def reassign_inds(self, mob_id, inds):
        """Point ``mob_id`` at ``inds``, invalidating the cached
        :class:`RowRanges` (:meth:`ranges_for`) so callers don't read stale
        rows. Use this for any direct row hand-over that bypasses :meth:`add`
        (e.g. :meth:`~algan.animatable_base.mob.Mob.detach_history`'s history
        swap). Bumps the structure
        version so per-mob descendant-row caches (``Mob._attr_inds_cache``) that
        may reference the old ownership are rebuilt.
        """
        self.mob_id_to_inds[mob_id] = inds
        self.mob_id_to_ranges.pop(mob_id, None)
        self.rows_version += 1
        self._dirty_endpoint_rows.add(mob_id)
        self._invalidate_endpoint_values()
        bump_structure_version()

    def carry_to_new_rows(self, mob_id):
        """Have an animation carried over a split reach the rows ``mob_id`` has now.

        For the re-sampling of a Mob right after a split, whose rows have no
        history but that (see :mod:`~algan.animation_timeline.carried_rows`).
        """
        carried = self.carried.get(mob_id)
        if carried is not None and self._replay_row_floor is None:
            rows = self.mob_id_to_inds[mob_id]
            bump_recording_rewrite_version()
            carried.moved_to(rows, self.current_state[:, rows])
            self.invalidate_prepared_queries()

    def drop_mob(self, mob_id):
        """Forget ``mob_id``'s rows and cached ranges."""
        self.mob_id_to_inds.pop(mob_id, None)
        self.mob_id_to_ranges.pop(mob_id, None)
        self.rows_version += 1
        self._dirty_endpoint_rows.add(mob_id)
        self._invalidate_endpoint_values()
        bump_structure_version()

    def ranges_for(self, mob_id):
        """The mob's own rows as a (cached) single-run :class:`RowRanges`."""
        ranges = self.mob_id_to_ranges.get(mob_id)
        if ranges is None:
            inds = self.mob_id_to_inds[mob_id]
            ranges = RowRanges.from_contiguous_blocks([inds])
            if ranges is None:  # non-contiguous (defensive; add() never does this)
                ranges = RowRanges(None, tensor=inds)
            self.mob_id_to_ranges[mob_id] = ranges
        return ranges

    def record(self, key, value, time, seq=0, event=None):
        old_value = self.get(key)
        # Edits store materialized index tensors: the replay machinery
        # (prepare_for_queries, _resolve_replay_windows) consumes them
        # directly, and recording happens once per edit, not once per batch.
        indexes = key.tensor() if isinstance(key, RowRanges) else key
        edit = EditRecord(indexes, old_value, time, seq, event)
        self.edits.append(edit)
        self.modify(key, value)
        return edit

    def add(self, mob, values, overwrite=False):
        mob_id = mob.id
        replacing_rows = mob_id in self.mob_id_to_inds
        if (not overwrite) and replacing_rows:
            return
        if replacing_rows:
            self.rows_version += 1
        if replacing_rows and self._replay_row_floor is not None:
            existing = self.mob_id_to_inds[mob_id]
            if existing.numel() and int(existing[0]) < self._replay_row_floor:
                # An updater running during the render asked a Mob that existed
                # when the batch began for a different number of rows. The
                # batch's window was materialized against the rows it had, so
                # there is nowhere for the new ones to live and no way for this
                # frame to draw them.
                raise _reshaped_during_render(
                    mob,
                    f"which needs a different number of '{self.attr_name}' "
                    "timeline rows than it owns. Row layout",
                )

        self.invalidate_prepared_queries(retain_edit_prefix=True)

        # New (or re-allocated) rows invalidate cached concatenated row
        # indexes.
        bump_structure_version()
        values = cast_to_tensor(values)
        if (
            self._replay_row_floor is not None
            and values.dim() > 2
            and values.shape[0] != 1
        ):
            # A Mob built by a replayed updater takes its initial values from
            # reads that carry the batch's frame axis. ``current_state`` has no
            # frame axis, so keep the state the Mob is left in -- the last
            # frame -- exactly as _modify_replay_born does for later writes. An
            # updater whose frame selector is empty leaves no frame to keep.
            values = (
                values[-1:]
                if values.shape[0] > 0
                else values.new_zeros((1, *values.shape[1:]))
            )
        n = values.shape[-2]
        new_pointer = self.pointer + n
        buffer_size = self.current_state.shape[-2]
        if new_pointer >= buffer_size:
            # A materialized window must survive the growth. Rows are claimed
            # mid-render whenever a replayed updater builds a Mob, and pointing
            # active_state back at current_state there would silently discard
            # the batch's frame window: every later read would answer with the
            # single timeless frame, so the primitives would come out one frame
            # deep while the lights stayed the batch's depth.
            windowed = self.active_state is not self.current_state
            while new_pointer >= buffer_size:
                buffer_size *= 2
            new_buffer = torch.empty((1, buffer_size, self.current_state.shape[-1]))
            new_buffer[:, : self.pointer] = self.get_current_values()
            self.current_state = new_buffer
            if not windowed:
                self.active_state = self.current_state
        self.current_state[:, self.pointer : new_pointer] = values
        inds = torch.arange(self.pointer, new_pointer)
        self.mob_id_to_inds[mob_id] = inds
        # The block is contiguous by construction, so cache its single-run
        # RowRanges directly instead of re-deriving it (with tensor->int
        # conversions) on the first ranges_for() query.
        self.mob_id_to_ranges[mob_id] = RowRanges([(self.pointer, new_pointer)])
        self.pointer = new_pointer
        if replacing_rows:
            self.carry_to_new_rows(mob_id)
        if replacing_rows or (
            mob_id in self.mob_id_to_starts or mob_id in self.mob_id_to_ends
        ):
            self._dirty_endpoint_rows.add(mob_id)
        # Existing endpoint ownership is unchanged for an ordinary new Mob;
        # register_spawn appends it to the start layout later. Until then the
        # new rows retain the default "not visible" bounds.
        self._invalidate_endpoint_values()
        return inds

    def discard_mobs(self, mob_ids):
        """Forget ``mob_ids`` entirely, rewinding the buffer past their rows.

        Used to undo the row claims of Mobs a replayed updater built (see
        :meth:`AnimationTimeline._discard_replay_born_mobs`). The buffer is
        rewound to one past the highest row any surviving Mob still owns rather
        than to a remembered watermark, so it stays correct even if something
        else re-allocated rows during the same replay.
        """
        dropped = False
        self.rows_version += 1
        for mob_id in mob_ids:
            if self.mob_id_to_inds.pop(mob_id, None) is not None:
                dropped = True
            self.mob_id_to_ranges.pop(mob_id, None)
            self.mob_id_to_starts.pop(mob_id, None)
            self.mob_id_to_ends.pop(mob_id, None)
            self._dirty_endpoint_rows.discard(mob_id)
        if not dropped:
            return self
        self.pointer = max(
            (
                int(inds[-1]) + 1
                for inds in self.mob_id_to_inds.values()
                if inds.numel()
            ),
            default=0,
        )
        self.invalidate_prepared_queries(retain_edit_prefix=True)
        self._invalidate_endpoint_values()
        return self

    def begin_replay_scope(self):
        """Mark every row claimed from now on as replay-born."""
        self._replay_row_floor = self.pointer

    def end_replay_scope(self):
        self._replay_row_floor = None

    def prepare_for_queries(self):
        if self._is_ready_for_queries:
            return self
        self._is_ready_for_queries = True

        # Edits are kept in execution order, timestamped with their
        # replay-extended end times (AnimationTimeline._resolve_replay_windows
        # guarantees these are non-decreasing along every buffer row), so the
        # per-row binary search in _query_state_from_edits stays valid even
        # when edits overlap in time. When several edits on a row end at the
        # same (extended) time, the search returns the earliest-executed one,
        # whose pre-modification value is the correct base for re-applying
        # all of them in execution order.
        # Normal authoring only appends edits. Retain the normalized prefix
        # (including its flattened index/value views) and normalize only the
        # suffix recorded since the previous still. The old final-state
        # sentinel is the one entry after ``_prepared_edit_count``.
        if self._prepared_edit_count > len(self.edits):
            self._prepared_edit_count = 0
            self._edits_sorted.clear()
        del self._edits_sorted[self._prepared_edit_count :]
        self._edits_sorted.extend(
            {
                "indexes": e.indexes.view(-1),
                "values": e.values.squeeze(0),
                "timestamp": e.replay_end if e.replay_end is not None else e.time.end,
            }
            for e in self.edits[self._prepared_edit_count :]
        )
        self._prepared_edit_count = len(self.edits)
        self._edits_sorted.append(
            {
                "indexes": torch.arange(self.pointer),
                "values": self.current_state[:, : self.pointer].squeeze(0),
                "timestamp": math.inf,
            }
        )
        self._query_cache.clear()

        return self

    @staticmethod
    def _build_endpoint_layout(endpoint_map, mob_id_to_inds):
        lifespans = []
        row_blocks = []
        row_counts = []
        blocks = {}
        row_start = 0
        for mob_id, lifespan in endpoint_map.items():
            inds = mob_id_to_inds.get(mob_id)
            if inds is None or inds.numel() == 0:
                continue
            lifespans.append(lifespan)
            row_blocks.append(inds.view(-1))
            row_counts.append(inds.numel())
            blocks[mob_id] = (
                len(lifespans) - 1,
                row_start,
                row_start + inds.numel(),
            )
            row_start += inds.numel()
        if not row_blocks:
            empty = torch.empty((0,), dtype=torch.long)
            return _EndpointLayout(lifespans, empty, empty, blocks, 0)
        flat_rows = torch.cat(row_blocks)
        flat_owners = torch.repeat_interleave(
            torch.arange(len(row_blocks), dtype=torch.long),
            torch.tensor(row_counts, dtype=torch.long),
        )
        used = flat_rows.numel()
        capacity = max(16, 1 << (used - 1).bit_length())
        rows = torch.empty((capacity,), dtype=torch.long)
        owners = torch.empty((capacity,), dtype=torch.long)
        rows[:used] = flat_rows
        owners[:used] = flat_owners
        return _EndpointLayout(lifespans, rows, owners, blocks, used)

    def _endpoint_layouts(self):
        cached = self._endpoint_layout_cache
        if (
            cached is not None
            and not self._pending_start_endpoints
            and not self._pending_end_endpoints
            and not self._dirty_endpoint_rows
            and not self._dirty_start_endpoints
            and not self._dirty_end_endpoints
        ):
            return cached
        if cached is None:
            starts = self._build_endpoint_layout(
                self.mob_id_to_starts, self.mob_id_to_inds
            )
            ends = self._build_endpoint_layout(self.mob_id_to_ends, self.mob_id_to_inds)
        else:
            starts, ends = cached
            starts = self._patch_endpoint_layout(
                starts,
                self.mob_id_to_starts,
                self._pending_start_endpoints,
                self._dirty_start_endpoints,
                self._dirty_endpoint_rows,
                self.mob_id_to_inds,
            )
            ends = self._patch_endpoint_layout(
                ends,
                self.mob_id_to_ends,
                self._pending_end_endpoints,
                self._dirty_end_endpoints,
                self._dirty_endpoint_rows,
                self.mob_id_to_inds,
            )
            if starts is None or ends is None:
                starts = self._build_endpoint_layout(
                    self.mob_id_to_starts, self.mob_id_to_inds
                )
                ends = self._build_endpoint_layout(
                    self.mob_id_to_ends, self.mob_id_to_inds
                )
        self._pending_start_endpoints.clear()
        self._pending_end_endpoints.clear()
        self._dirty_endpoint_rows.clear()
        self._dirty_start_endpoints.clear()
        self._dirty_end_endpoints.clear()
        if cached is None or starts is not cached[0] or ends is not cached[1]:
            self._endpoint_layout_cache = (starts, ends)
        return starts, ends

    @classmethod
    def _patch_endpoint_layout(
        cls,
        layout,
        endpoint_map,
        pending,
        dirty_values,
        dirty_rows,
        mob_id_to_inds,
    ):
        """Apply same-sized history row swaps to a cached endpoint layout.

        ``detach_history`` changes thousands of Mob-to-row mappings between
        stills, but almost all are swaps of equal-sized blocks. Patching those
        blocks lazily avoids rebuilding every unchanged Mob's layout. A true
        row-count change returns ``None`` and lets the caller use the safe full
        rebuild path.
        """
        lifespans = layout.lifespans
        rows = layout.rows
        blocks = layout.blocks
        additions = dict(pending)
        for mob_id in dirty_values:
            block = blocks.get(mob_id)
            lifespan = endpoint_map.get(mob_id)
            if block is None:
                if lifespan is not None:
                    additions[mob_id] = lifespan
            elif lifespan is None:
                return None
            else:
                lifespans[block[0]] = lifespan

        for mob_id in dirty_rows:
            block = blocks.get(mob_id)
            inds = mob_id_to_inds.get(mob_id)
            lifespan = endpoint_map.get(mob_id)
            if block is None:
                if lifespan is not None and inds is not None and inds.numel():
                    additions[mob_id] = lifespan
                continue
            _, start, stop = block
            if inds is None or inds.numel() != stop - start:
                return None
            rows[start:stop] = inds.view(-1)

        return cls._extend_endpoint_layout(layout, additions.items(), mob_id_to_inds)

    @staticmethod
    def _extend_endpoint_layout(layout, pending, mob_id_to_inds):
        entries = []
        lifespans = []
        row_blocks = []
        row_counts = []
        for mob_id, lifespan in pending:
            block = layout.blocks.get(mob_id)
            if block is not None:
                layout.lifespans[block[0]] = lifespan
                continue
            inds = mob_id_to_inds.get(mob_id)
            if inds is None or inds.numel() == 0:
                continue
            entries.append((mob_id, lifespan))
            lifespans.append(lifespan)
            row_blocks.append(inds.view(-1))
            row_counts.append(inds.numel())
        if not row_blocks:
            return layout

        new_rows = torch.cat(row_blocks)
        old_lifespan_count = len(layout.lifespans)
        new_owners = torch.repeat_interleave(
            torch.arange(
                old_lifespan_count,
                old_lifespan_count + len(lifespans),
                dtype=torch.long,
            ),
            torch.tensor(row_counts, dtype=torch.long),
        )
        new_used = layout.used + new_rows.numel()
        if new_used > layout.rows.numel():
            capacity = max(16, 1 << (new_used - 1).bit_length())
            rows = torch.empty((capacity,), dtype=torch.long)
            owners = torch.empty((capacity,), dtype=torch.long)
            rows[: layout.used] = layout.rows[: layout.used]
            owners[: layout.used] = layout.owners[: layout.used]
            layout.rows = rows
            layout.owners = owners
        layout.rows[layout.used : new_used] = new_rows
        layout.owners[layout.used : new_used] = new_owners

        row_start = layout.used
        for offset, ((mob_id, _lifespan), row_count) in enumerate(
            zip(entries, row_counts)
        ):
            layout.blocks[mob_id] = (
                old_lifespan_count + offset,
                row_start,
                row_start + row_count,
            )
            row_start += row_count
        layout.lifespans.extend(lifespans)
        layout.used = new_used
        return layout

    def _refresh_end_points(self):
        """Materialize live spawn/despawn bounds for the next state query.

        Lifespans contain :class:`TimelineEvent` callables whose values can be
        rescaled after a still is rendered from inside an open animation
        context. A global timing revision catches that rescaling; a local
        layout revision catches row ownership and endpoint-map changes. The
        expensive row expansion is cached and each column is written in one
        vectorized operation rather than one indexed assignment per Mob.
        """
        version = (TIMING_VERSION[0], self._endpoint_layout_revision)
        if self._end_points_version == version:
            return self

        self._end_points = torch.full((1, self.pointer, 2), 1e12)
        starts, ends = self._endpoint_layouts()
        for column, endpoint_name, layout in (
            (0, "start", starts),
            (1, "end", ends),
        ):
            if layout.used == 0:
                continue
            lifespans = layout.lifespans
            rows = layout.rows[: layout.used]
            owners = layout.owners[: layout.used]
            values = torch.tensor(
                [getattr(lifespan, endpoint_name)() for lifespan in lifespans],
                dtype=self._end_points.dtype,
            )
            self._end_points[0, rows, column] = values[owners]
        self._end_points_version = version
        return self

    def rows_for_mob_ids(self, mob_ids):
        """Return the global rows owned by ``mob_ids`` as coalesced runs."""
        runs = []
        loose = []
        for mob_id in mob_ids:
            ranges = self.mob_id_to_ranges.get(mob_id)
            if ranges is None and mob_id in self.mob_id_to_inds:
                ranges = self.ranges_for(mob_id)
            if ranges is None:
                continue
            if ranges.pairs is None:
                # Structural rebatching can defensively produce an
                # uncompressible set. Preserve it verbatim.
                loose.append(ranges.tensor())
            else:
                runs.extend(ranges.pairs)
        if not runs and not loose:
            return torch.empty((0,), dtype=torch.long)
        compressed = (
            RowRanges.from_runs(runs).tensor()
            if runs
            else torch.empty((0,), dtype=torch.long)
        )
        if loose:
            return torch.unique(torch.cat([compressed, *loose]), sorted=True)
        return compressed

    def _prepared_queries(self, times):
        key = (str(times.device), times.dtype)
        prepared = self._query_cache.get(key)
        if prepared is None:
            prepared = _prepare_array_state_queries(
                times, self.pointer, self._edits_sorted
            )
            device = self.materialize_device
            if device is not None and not _opt_disabled("torchquery"):
                # A wide attribute's window materializes on the render device
                # (materialize_device); gathering its values there too turns
                # the per-batch T x width copy out of the edit log -- and the
                # upload that followed it -- into one move of the log per
                # render job. The index stays where the search runs. The
                # Taichi reference query (ALGAN_OPT_DISABLE=torchquery) takes
                # its arguments as one set, so it keeps the log where it was.
                prepared.sorted_values = prepared.sorted_values.to(device)
            self._query_cache[key] = prepared
        return prepared

    def rematerialize_state_at_times(
        self, times, active_mob_ids=None, extra_rows=None, exclude_rows=None
    ):
        self.prepare_for_queries()
        if self.record_end_points:
            self._refresh_end_points()
        active_rows = (
            None if active_mob_ids is None else self.rows_for_mob_ids(active_mob_ids)
        )
        if active_rows is not None and extra_rows is not None:
            extra_rows = extra_rows.view(-1)
            if extra_rows.numel():
                active_rows = torch.unique(
                    torch.cat((active_rows, extra_rows)), sorted=True
                )
        if exclude_rows is not None and active_rows is not None and active_rows.numel():
            # Rows whose window is described as a SegmentWindow instead of
            # materialized (see AnimationTimeline._describe_segment_windows).
            # Dropping them from the working set is what saves the per-frame
            # image copies; every reader already treats an absent row as
            # zero and every writer drops writes to it, and the one
            # legitimate late reader (an updater discovering the mob
            # mid-window) goes through trace_updater_mob_access, which
            # rematerializes these rows densely from the description.
            active_rows = active_rows[
                ~torch.isin(active_rows, exclude_rows.to(active_rows.device))
            ]
        compact = active_rows is not None and not _opt_disabled("compactstate")
        if compact:
            # Materialize only the window's live rows. The full-width
            # [T, N, D] buffer this replaces was ~70% dead weight, and its
            # commit is O(every row the scene ever allocated) per attribute per
            # batch -- O(n^2) across a render even after the zero-fill itself
            # stopped costing time. _set_active_row_map is what lets every
            # reader keep addressing rows by global id.
            active_rows = active_rows.to(device=times.device, dtype=torch.int64)
            self.active_state = _query_row_states(
                times, self._prepared_queries(times), active_rows
            )
            self._set_active_row_map(active_rows)
        else:
            # ``pointer`` is the number of rows in use, and it is also the
            # exclusive bound on every row id in circulation: ``add`` hands out
            # ``arange(pointer, new_pointer)`` and every edit, range and
            # endpoint layout is built from those. Materializing ``pointer + 1``
            # rows -- as this did -- appended a row nothing can address, which
            # for a color-texture timeline is a whole spare image per frame.
            #
            # The compact path above needs no equivalent: it is handed the live
            # rows explicitly rather than a count.
            self.active_state = generate_array_states(
                times,
                self.pointer,
                self._edits_sorted,
                active_rows=active_rows,
                prepared=self._prepared_queries(times),
            )
            self._clear_active_row_map()
        device = self.materialize_device
        if device is not None and self.active_state.device != device:
            # The query gathers on the animation device (its edit log lives
            # there); the materialized window moves once, as one contiguous
            # copy, and everything that reads or replays over it works there.
            self.active_state = self.active_state.to(device)
        if self.record_end_points:
            t = times.view(-1, 1)
            if active_rows is None:
                self.active_state *= (
                    ((self._end_points[..., 0] <= t) & (t < self._end_points[..., 1]))
                    .unsqueeze(-1)
                    .to(self.active_state.device)
                )
            elif active_rows.numel():
                rows = active_rows.to(self._end_points.device)
                endpoint = self._end_points[:, rows]
                mask = (
                    ((endpoint[..., 0] <= t) & (t < endpoint[..., 1]))
                    .unsqueeze(-1)
                    .to(self.active_state.device)
                )
                if compact:
                    # The compact buffer is already in active_rows order, so
                    # the mask lines up with it column for column -- no
                    # gather-modify-scatter through the global layout.
                    self.active_state *= mask
                else:
                    self.active_state[:, rows] *= mask
        self.rematerialized_times = times
        self.active_time_inds = slice(None, None, None)
        return self

    def reapply_lifespan_mask(self, times):
        """Zero the rows of Mobs outside their lifespan, after replay wrote them.

        :meth:`rematerialize_state_at_times` masks the base state, but a replayed
        animation or an updater that writes this attribute (``opacity``) then
        writes over the zeros, so a despawned Mob would stay visible. The mask is
        0 or 1, so applying it again leaves every row inside its lifespan exactly
        as it was left.
        """
        if not self.record_end_points or self.active_state is self.current_state:
            return
        t = times.view(-1, 1)
        if self._active_row_map is not None:
            # Compact buffer: its columns are _mapped_rows, in order, including
            # rows an updater's dependency trace appended mid-batch.
            rows = self._mapped_rows
            if rows is None or not rows.numel():
                return
            endpoint = self._end_points[:, rows.to(self._end_points.device)]
        else:
            endpoint = self._end_points[:, : self.active_state.shape[1]]
        mask = ((endpoint[..., 0] <= t) & (t < endpoint[..., 1])).unsqueeze(-1)
        self.active_state *= mask.to(self.active_state.device)

    def show_past_lifespan(self, times, rows, start, end):
        """Undo the lifespan mask of ``rows`` for the frames in ``[start, end)``.

        For an animation of a Mob that has despawned but whose rows are still
        read, which adds its change to what they would hold.
        """
        if not self.record_end_points or self.active_state is self.current_state:
            return
        frames = ((start <= times) & (times < end)).nonzero().view(-1)
        if frames.numel() == 0:
            return
        times = times[frames]
        self.set_active_time_inds(frames.view(-1, 1))
        self.modify(rows, _query_row_states(times, self._prepared_queries(times), rows))
        self.set_active_time_inds(slice(None, None, None))

    def set_active_time_inds(self, time_inds):
        self.active_time_inds = time_inds

    def materialize_additional_rows(self, times, rows):
        """Fill selected rows in an already materialized sparse state.

        Updater dependency tracing can discover a previously unseen mob while
        the updater is executing. Materializing those rows lazily keeps that
        first frame correct; the dependency is retained on the updater so
        subsequent frame windows include it in their initial working set.
        """
        rows = rows.view(-1)
        if rows.numel() == 0 or self.active_state is self.current_state:
            return self
        self.prepare_for_queries()
        # Kept on the rows' own (animation) device: they index the row map,
        # which lives there, and torch accepts CPU indices into a buffer that
        # materialized on the render device (materialize_device).
        device_rows = rows.to(dtype=torch.long)
        if _opt_disabled("torchquery"):
            queried = generate_array_states(
                times,
                self.pointer,
                self._edits_sorted,
                active_rows=rows,
                prepared=self._prepared_queries(times),
            )[:, device_rows]
        else:
            # Only these rows are wanted, so query them compactly instead of
            # materializing (and discarding) the whole global-row buffer.
            queried = _query_row_states(
                times, self._prepared_queries(times), device_rows
            )
        if self.record_end_points:
            t = times.view(-1, 1)
            endpoint = self._end_points[:, rows].to(queried.device)
            mask = ((endpoint[..., 0] <= t) & (t < endpoint[..., 1])).unsqueeze(-1)
            queried = queried * mask
        if queried.device != self.active_state.device:
            queried = queried.to(self.active_state.device)
        if self._active_row_map is None:
            self.active_state[:, device_rows] = queried
            return self
        # Compact buffer: a row discovered here has no column yet. Append the
        # ones that are new (this is the lazily-traced updater dependency path,
        # so it is rare and small) and point the map at them; rows that already
        # have a column are overwritten in place.
        columns = self._active_row_map[device_rows]
        existing = (columns >= 0).nonzero().view(-1)
        if existing.numel():
            self.active_state[:, columns[existing]] = queried[:, existing]
        fresh = (columns < 0).nonzero().view(-1)
        if fresh.numel():
            width = int(self.active_state.shape[1])
            new_rows = device_rows[fresh]
            self.active_state = torch.cat((self.active_state, queried[:, fresh]), dim=1)
            self._active_row_map[new_rows] = torch.arange(
                width, width + int(fresh.numel()), dtype=torch.int64
            )
            self._mapped_rows = torch.cat((self._mapped_rows, new_rows))
        return self

    def clear_buffers(self):
        self.active_state = self.current_state
        self._clear_active_row_map()
        self.active_time_inds = slice(None, None, None)
        self.rematerialized_times = None
        return self


class TimelineEvent:
    """One timestamp on the timeline, resolved through its span's rescaling.

    The resolved value is memoized against the global timing revision. A
    render reads a mob's spawn and despawn timestamps for every actor of every
    frame batch (and again for every attribute's endpoint table), and the value
    cannot move unless something rescales a span -- which nothing does once the
    scene is authored. Every writer of a span's timings bumps that revision, so
    a stale entry is not reachable.
    """

    def __init__(self, time, span):
        self.span = span
        self._time = time
        self._cached_version = -1
        self._cached_value = 0.0

    def __call__(self):
        return self.time

    @property
    def end(self):
        return self.time

    @property
    def time(self):
        version = TIMING_VERSION[0]
        if self._cached_version == version:
            return self._cached_value
        value = self.span.get_rescaled_time(self._time)
        self._cached_value = value
        self._cached_version = version
        return value

    @time.setter
    def time(self, time):
        self._time = time
        self._cached_version = -1


class TimelineSpan:
    def __init__(self, start_time=0, end_time=0, current_time=0):
        self._rescaled_start = start_time
        self._rescaled_end = end_time
        self._original_start = start_time
        self._original_end = end_time
        self.current_time = current_time

    # The four timing fields are properties rather than plain attributes so
    # that every write is caught by the global timing revision: TimelineEvent
    # memoizes its resolved timestamp against that revision, and the original
    # bounds are part of the rescaling it resolves through. Writes that do not
    # change the value do not bump, so the ratio-of-one rescale every replayed
    # animation context performs leaves derived caches valid.
    @property
    def original_start(self):
        return self._original_start

    @original_start.setter
    def original_start(self, value):
        if value != self._original_start:
            self._original_start = value
            bump_timing_version()

    @property
    def original_end(self):
        return self._original_end

    @original_end.setter
    def original_end(self, value):
        if value != self._original_end:
            self._original_end = value
            bump_timing_version()

    def __call__(self):
        return self.original_start

    def rescale(self, new_start, ratio):
        self.start = (self.start - new_start) * ratio + new_start
        self.end = (self.end - new_start) * ratio + new_start

    def get_rescaled_time(self, t):
        a = (t - self.original_start) / max(
            self.original_end - self.original_start, 1e-6
        )
        return self.start + (self.end - self.start) * a

    def get_time(self, time):
        return TimelineEvent(time, self)

    def get_current_time(self):
        return self.get_time(self.current_time)

    @property
    def start(self):
        return self._rescaled_start

    @start.setter
    def start(self, value):
        # Only a change of value can invalidate anything derived from it, and
        # rescaling by a ratio of one (what every context entered during
        # animation replay does) writes the value back unchanged. Bumping
        # regardless made the derived caches -- notably the per-attribute
        # spawn/despawn endpoint table -- miss on every frame batch of a
        # render, rebuilding a table that had not moved since the scene was
        # authored.
        if value != self._rescaled_start:
            self._rescaled_start = value
            bump_timing_version()

    @property
    def end(self):
        return self._rescaled_end

    @end.setter
    def end(self, value):
        if value != self._rescaled_end:
            self._rescaled_end = value
            bump_timing_version()


def _outermost_combining_context(context):
    """The outermost context enclosing ``context`` that sets ``combine_easing``.

    ``None`` when no enclosing context does. The outermost wins because its
    rate function is the one meant to span everything inside it.
    """
    found = None
    while context is not None:
        if getattr(context, "combine_easing", False):
            found = context
        context = context.prev_context
    return found


def _eased_over_block(rate_function, own_span, block_span):
    """Evaluate ``rate_function`` across a whole block, not one animation.

    The returned function takes the animation's own progress in ``[0, 1]`` and
    reads ``rate_function`` over the block's span instead, renormalized so the
    animation still starts at its start state and ends at its target. Spans are
    read when the function is evaluated, so the block's retroactive rescaling
    (``runtime=`` on exit) is already applied by then.
    """

    def eased(progress):
        progress = torch.as_tensor(progress)
        block_start, block_end = block_span.start, block_span.end
        length = block_end - block_start
        if not length > 0:
            return rate_function(progress)
        at_start = (own_span.start - block_start) / length
        at_end = (own_span.end - block_start) / length
        first = rate_function(torch.full_like(progress, at_start))
        last = rate_function(torch.full_like(progress, at_end))
        current = rate_function(at_start + (at_end - at_start) * progress)
        change = last - first
        moves = change.abs() > 1e-12
        safe_change = torch.where(moves, change, torch.ones_like(change))
        return torch.where(moves, (current - first) / safe_change, progress)

    return eased


class FunctionApplicationEvent:
    def __init__(
        self,
        function,
        caller,
        animated_args=None,
        kwargs=None,
        easing=None,
        time=None,
    ):
        self.function = function
        self.caller = caller
        self.animated_args = animated_args
        self.kwargs = kwargs
        self.easing = easing
        self.time = time
        # The timeline's edit counter when this was recorded: every edit made
        # before it has seq <= this, and its own and later edits have more.
        # Places it in execution order against edits recorded outside any
        # function (see AnimationTimeline._plain_writes_for_times).
        self.seq = None
        # The Scene's next Mob id when this was recorded: a Mob with an id at
        # least this was made later, so its replay cannot have written it
        # (see AnimationTimeline.note_unrecorded_replay_write).
        self.mob_id_bound = None
        # Resolved replay-window end (see
        # AnimationTimeline._resolve_replay_windows); None until resolved or
        # when the function recorded no attribute edits.
        self.replay_end = None
        # Exact attribute rows modified while this function was recorded, in
        # execution order. A mob can be structurally rebatched later, so
        # replay must not rediscover its rows from the current hierarchy.
        self.recorded_edits = []
        # The EditRecord behind each of those entries, positionally aligned.
        # Only a topology split reads it (see Surface's boundary capture); it
        # is kept here so that split does not have to find them by searching
        # the attribute's entire edit log.
        self.recorded_edit_records = []
        #: ``(value, include_descendants)`` when the event is the change an
        #: absolute assignment was turned into (``Mob._note_absolute_target``),
        #: else ``None``. Read only when an updater's removal re-bases the event.
        self.absolute_target = None
        # (attribute name, rows) this function reads that are not its Mob's own:
        # an earlier animation still writing them has to run first, for as long
        # as this does. Only :func:`follow_replaced_rows` has any.
        self.reads = ()
        # Values a write inside this function's body decided at authoring
        # time and its replay must reuse, keyed by (key, number of edits
        # recorded before it). See AnimationTimeline.keep_for_replay.
        self.kept_for_replay = {}


def _describe_mob(mob):
    """``Square``, or ``Square 'axis'`` when the author named it.

    ``Animatable.__init__`` defaults ``name`` to ``"_"``, which says nothing.
    """
    name = getattr(mob, "name", None)
    if name and name != "_":
        return f"{type(mob).__name__} {name!r}"
    return type(mob).__name__


def _describe_updater(event):
    """``the updater on Square (spin, scene.py:42)``."""
    where = ""
    code = getattr(event.function, "__code__", None)
    if code is not None:
        name = getattr(event.function, "__name__", "the update function")
        where = f" ({name}, {os.path.basename(code.co_filename)}:{code.co_firstlineno})"
    return f"the updater on {_describe_mob(event.caller)}{where}"


_AMBIGUOUS_TENSOR_BOOL = "Boolean value of Tensor with more than one value is ambiguous"


def _annotate_updater_error(exc, event):
    """Say which updater raised during replay, without changing the exception type."""
    if getattr(exc, "_algan_updater_noted", False):
        return
    note = f"Raised while replaying {_describe_updater(event)}."
    if _AMBIGUOUS_TENSOR_BOOL in str(exc):
        note += (
            " An updater's `t` holds one time per frame of the batch being"
            " rendered, so `if t > 1:` cannot branch on it; compute both sides"
            " and select with `torch.where(t > 1, a, b)`."
        )
    try:
        if hasattr(exc, "add_note"):
            exc.add_note(note)
        elif len(exc.args) == 1 and isinstance(exc.args[0], str):
            # Python 3.10 has no exception notes; extend the message in place.
            exc.args = (f"{exc.args[0]}\n{note}",)
        else:
            return
        exc._algan_updater_noted = True
    except Exception:  # noqa: BLE001 - annotation must never mask the real error
        pass


class UpdaterSpan:
    """The [added, removed) interval of one updater. ``start``/``end`` expose
    the (lazily rescaled) timestamps as numbers, matching the protocol of the
    context timespans carried by ordinary :class:`FunctionApplicationEvent` s.
    An updater that was never removed ends at :data:`UPDATER_FOREVER`.
    """

    __slots__ = ("start_event", "end_event")

    def __init__(self, start_event):
        self.start_event = start_event
        self.end_event = None

    @property
    def start(self):
        return self.start_event.time

    @property
    def end(self):
        return UPDATER_FOREVER if self.end_event is None else self.end_event.time


class UpdaterEvent:
    """An updater: ``function(mob, time_elapsed, *args, **kwargs)`` is applied
    at every frame in ``time.start <= t < time.end``, with ``time_elapsed``
    equal to ``t - time.start``.
    """

    __slots__ = (
        "function",
        "caller",
        "args",
        "kwargs",
        "time",
        "dependency_mob_ids",
        "recursive_dependency_mob_ids",
        "_history_clones",
        "_invocation_cache",
        "_known_clone_ids",
        "_known_clone_version",
        "one_frame_at_a_time",
    )

    def __init__(self, function, caller, args, kwargs, time):
        self.function = function
        self.caller = caller
        self.args = args
        self.kwargs = kwargs
        self.time = time
        self.dependency_mob_ids = set()
        # The subset of the above this updater addressed *as a subtree* -- an
        # access that asked for descendants, so its row set is whatever
        # ``get_descendants`` returns at the time it runs. Only these are
        # sensitive to a hierarchy change (see
        # AnimationTimeline.note_hierarchy_change); a Mob the updater only ever
        # touches on its own rows is not, even though it is a dependency.
        self.recursive_dependency_mob_ids = set()
        # ``Mob.detach_history`` leaves the live Python object on the newest
        # timeline rows and hands each earlier interval to a clone. Persistent
        # updaters still need to address whichever incarnation is visible in a
        # queried frame, including replacements nested below their caller.
        self._history_clones = {}
        self._invocation_cache = {}
        # Per-mob memo of the clone ids the manager's registry holds for a
        # dependency, so tracing an access does not re-walk the registry (see
        # AnimationTimeline._register_known_history_clones).
        self._known_clone_ids = {}
        self._known_clone_version = -1
        # Replay it once per frame rather than once over a batch: it reads a
        # value its code uses as a Python number. See
        # AnimationTimeline.replay_running_updater_one_frame_at_a_time.
        self.one_frame_at_a_time = False

    def register_history_clone(self, original, clone):
        entry = self._history_clones.setdefault(id(original), (original, []))
        if not any(existing is clone for existing in entry[1]):
            entry[1].append(clone)
            self._invocation_cache.clear()
        self.dependency_mob_ids.add(clone.id)

    def replacement_signature_at(self, time):
        """Return ``(original, visible historical clone)`` pairs at ``time``."""
        replacements = []
        for original, clones in self._history_clones.values():
            replacement = next(
                (
                    clone
                    for clone in clones
                    if clone.lifespan.start() <= time < clone.lifespan.end()
                ),
                None,
            )
            if replacement is not None:
                replacements.append((original, replacement))
        replacements.sort(key=lambda pair: id(pair[0]))
        return tuple(replacements)

    def replacement_signature_as_of(self, mob_id):
        """Return ``(original, clone)`` pairs standing for the Mobs as they were
        before any Mob with an id of ``mob_id`` or more was made: the first
        clone a later ``detach_history`` made has kept the rows of that moment.
        """
        replacements = []
        for original, clones in self._history_clones.values():
            later = [clone for clone in clones if clone.id >= mob_id]
            if later and original.id < mob_id:
                replacements.append((original, min(later, key=lambda clone: clone.id)))
        replacements.sort(key=lambda pair: id(pair[0]))
        return tuple(replacements)

    def invocation_for_signature(self, signature):
        """Build a view of the caller graph containing historical Mobs.

        The view shares every untouched Mob's timeline id. Only references to
        objects replaced by ``detach_history`` point at the independent clone,
        so ordinary updater code can keep navigating user attributes and child
        lists without knowing that ownership changed.
        """
        if not signature:
            return self.caller, self.args, self.kwargs
        key = tuple((id(original), id(clone)) for original, clone in signature)
        cached = self._invocation_cache.get(key)
        if cached is not None:
            return cached
        memo = {
            "___copy_add_to_scene___": False,
            "___copy_spawn___": False,
            "___copy_animate_creation___": False,
            "___copy_recursive___": True,
            "___clone_data___": False,
            **{id(original): clone for original, clone in signature},
        }
        invocation = (
            copy.deepcopy(self.caller, memo),
            copy.deepcopy(self.args, memo),
            copy.deepcopy(self.kwargs, memo),
        )
        self._invocation_cache[key] = invocation
        return invocation


class FunctionTimeline:
    def __init__(self):
        self.function_applications = []
        self.updaters = []
        # (num_events, starts [E], replay ends [E]): the resolved window of
        # every recorded event, rebuilt when events are added or replay
        # windows re-resolved (see AnimationTimeline._resolve_replay_windows).
        # Event windows are lazy (contexts rescale timestamps retroactively),
        # so evaluating them for every event on every frame batch is a
        # per-batch O(events) property-call cost otherwise.
        self._window_cache = None
        self._updater_window_cache = None
        # id(caller) -> the events recorded against it. A topology split
        # (Mob.detach_history) has to re-target every event belonging to the
        # subtree it replaces, and finding them by scanning the whole log is
        # quadratic in the length of the scene -- one wave_color over a coarsely
        # sampled mob splits once per part, and each split then walked every
        # event authored so far. Keys stay live by construction: a bucket is
        # dropped as soon as it empties, and while it is non-empty its events
        # hold the caller they are keyed by.
        self._by_caller = {}

    def add(self, function_application):
        # Its position in ``function_applications``, so the replay-window
        # resolver can say *which* events it touched instead of invalidating
        # the whole bounds cache (see :meth:`invalidate_window_cache`).
        function_application._window_slot = len(self.function_applications)
        self.function_applications.append(function_application)
        self._by_caller.setdefault(id(function_application.caller), []).append(
            function_application
        )

    def events_for_caller(self, caller):
        """The recorded events whose caller *is* ``caller`` (identity)."""
        return self._by_caller.get(id(caller), ())

    def retarget_caller(self, event, new_caller):
        """Hand one recorded event to a different caller, keeping the index."""
        bucket = self._by_caller.get(id(event.caller))
        if bucket is not None:
            for index, existing in enumerate(bucket):
                if existing is event:
                    del bucket[index]
                    break
            if not bucket:
                del self._by_caller[id(event.caller)]
        event.caller = new_caller
        self._by_caller.setdefault(id(new_caller), []).append(event)

    def add_updater(self, updater):
        self.updaters.append(updater)

    def invalidate_window_cache(self, from_index=0):
        """Drop cached event bounds from ``from_index`` on.

        ``from_index`` is the lowest position in ``function_applications``
        whose window may have moved; everything before it keeps its bounds and
        :meth:`_windows` rebuilds only the tail. ``None`` means no function
        window changed at all.

        This exists because the resolver runs on *every* batch of a render (a
        render records edits of its own, which un-resolves the timeline), so a
        full invalidation meant re-walking every recorded event's span every
        batch -- 58 ms a batch at 26 000 events, which was the entire cost of
        the function lookup and swamped the query it feeds.

        The updater cache is dropped wholesale regardless: the resolver does
        not touch updater spans, but a context exit can rescale them without
        changing their count, and the resolver running is the signal that
        authoring happened. Rebuilding it is O(updaters), which is why this
        stays cheap in practice and would want the same treatment on a scene
        with very many updaters.
        """
        if from_index is not None:
            cache = self._window_cache
            if from_index <= 0 or cache is None or cache[0] <= from_index:
                if from_index <= 0:
                    self._window_cache = None
            else:
                # Keep the verified prefix; index set to None forces a rebuild.
                self._window_cache = (
                    from_index,
                    cache[1][:from_index],
                    cache[2][:from_index],
                    None,
                )
        self._updater_window_cache = None

    def _windows(self):
        # Length plus explicit invalidation, NOT the timing revision. Keying on
        # TIMING_VERSION looks safer and is a trap: it is bumped whenever any
        # timespan is configured, including for the transient mobs a render
        # builds, so it changes *during* a render and rebuilt this on every
        # batch. Recording invalidates through _resolve_replay_windows instead.
        #
        # Grown incrementally, because a render *does* record new events as it
        # goes (the reference scene appends ~30-100 per batch). Rebuilding from
        # scratch means walking every recorded event's TimelineEvent to resolve
        # its span, which measured 53 ms a batch at 26 000 events and was the
        # real cost of this lookup all along -- far more than the window test
        # it was feeding. Only the appended tail is walked now; the tensor
        # concat and the index rebuild over the whole array are vectorized and
        # cost ~0.5 ms at that size.
        n = len(self.function_applications)
        cache = self._window_cache
        if cache is not None and cache[0] == n and cache[3] is not None:
            return cache[1], cache[2], cache[3]
        # float32 to match the dtype the per-event scalar comparisons
        # used (python-float scalars compare in the tensor's dtype).
        if cache is None or cache[0] > n:
            appended = self.function_applications
            prefix_starts = prefix_ends = None
        else:
            appended = self.function_applications[cache[0] :]
            prefix_starts, prefix_ends = cache[1], cache[2]
        starts = torch.tensor([f.time.start for f in appended], dtype=torch.float32)
        ends = torch.tensor(
            [_replay_window_end(f) for f in appended], dtype=torch.float32
        )
        if prefix_starts is not None:
            starts = torch.cat((prefix_starts, starts))
            ends = torch.cat((prefix_ends, ends))
        cache = self._window_cache = (
            n,
            starts,
            ends,
            _event_interval_index(starts, ends),
        )
        return cache[1], cache[2], cache[3]

    def _updater_windows(self):
        # float32 like _windows, and for the same reason: the per-event scalar
        # comparison this replaces promoted each python-float bound into the
        # queried times' dtype, which is float32 for every frame window the
        # render loop builds. A caller passing float64 times now compares
        # against a float32-rounded bound, exactly as the function lookup has
        # always done.
        #
        # Same validity rule as _windows (length + invalidate_window_cache),
        # and see the trap documented there about TIMING_VERSION.
        key = len(self.updaters)
        cache = self._updater_window_cache
        if cache is None or cache[0] != key:
            starts = torch.tensor(
                [f.time.start for f in self.updaters], dtype=torch.float32
            )
            ends = torch.tensor(
                [f.time.end for f in self.updaters], dtype=torch.float32
            )
            cache = self._updater_window_cache = (
                key,
                starts,
                ends,
                _event_interval_index(starts, ends),
            )
        return cache[1], cache[2], cache[3]

    @staticmethod
    def _active_in_window(events, starts, ends, times, index):
        """The members of ``events`` active at ``times``, in recorded order.

        ``index`` narrows the exact test to the events that can possibly be
        active (see :func:`_event_interval_index`); ``None`` runs it over all of
        them, which is what ``ALGAN_OPT_DISABLE=eventindex`` restores.
        """
        t = times.view(1, -1)
        if index is None:
            active = ((starts.view(-1, 1) <= t) & (t < ends.view(-1, 1))).any(1)
            selected = active.nonzero().view(-1)
        else:
            candidates = _events_overlapping(index, times)
            if candidates.numel() == 0:
                return []
            active = (
                (starts[candidates].view(-1, 1) <= t)
                & (t < ends[candidates].view(-1, 1))
            ).any(1)
            selected = candidates[active].sort().values
        return [events[i] for i in selected.tolist()]

    def get_functions_for_times(self, times):
        if not self.function_applications:
            return []
        if _opt_disabled("windows"):
            return [
                f
                for f in self.function_applications
                if ((f.time.start <= times) & (times < _replay_window_end(f))).any()
            ]
        starts, ends, index = self._windows()
        return self._active_in_window(
            self.function_applications,
            starts,
            ends,
            times,
            None if _opt_disabled("eventindex") else index,
        )

    def get_updaters_for_times(self, times):
        if len(self.updaters) <= _SMALL_EVENT_SCAN or _opt_disabled("windows"):
            # Below the threshold the index costs more than it saves: building
            # and sorting its tensors is dominated by fixed per-op overhead,
            # and most scenes have a handful of updaters or none. Measured at
            # one updater: 0.45 ms a batch indexed against 0.14 ms scanned.
            return [
                f
                for f in self.updaters
                if ((f.time.start <= times) & (times < f.time.end)).any()
            ]
        starts, ends, index = self._updater_windows()
        return self._active_in_window(
            self.updaters,
            starts,
            ends,
            times,
            None if _opt_disabled("eventindex") else index,
        )


class AnimationTimeline:
    def __init__(self):
        self.attr_to_timeline = {}
        self.function_timeline = FunctionTimeline()
        self.mob_id_to_lifespan = {}
        # Packed members share one lifespan. Partial spawns hide the remaining
        # opacity rows and retain their targets until those members are spawned.
        self._pending_packed_spawns = {}
        # The mirror for despawns: opacity rows a despawned selection hid while
        # the rest of its pack stayed on screen, one flag per row.
        self._despawned_packed_rows = {}
        # Edit attribution state: a global execution counter for edits, the
        # function application the currently-executing animated function was
        # recorded as (edits made while it runs attach to it), and the most
        # recently recorded function application (consumed by the
        # animated_function wrapper to scope the former).
        self._edit_seq = 0
        # Global edit order, maintained as edits are recorded.  Attribute
        # timelines keep their own per-attribute logs for state queries, but
        # replay-window resolution needs the interleaved execution order.  A
        # central list avoids rebuilding and sorting that order for every
        # still render.
        self._edits_in_order = []
        self._edit_order_dirty = False
        # The edits of the open block, once something in it splits a Mob's rows.
        self._block_edits = None
        # Every UpdaterSpan end_updater closed, in order, so a failed block's
        # removals can be reopened (roll_back_recording).
        self._updater_end_log = []
        # What was recorded since an updater was removed inside a block that is
        # still open, so its state can be corrected once the block's length is
        # known; None when there is no such removal (updater_settlement.py).
        self.unsettled_removals = None
        # The EditRecords of the call _rerun_at_its_end is running, whose
        # pre-values are taken again as it reaches each write; else None.
        self._retaken_edits = None
        # A resolved prefix is immutable once all contexts containing it have
        # exited: later edits depend on its per-row ends, but can never change
        # an earlier edit's replay window.  Reusing this checkpoint turns a
        # sequence of save_frame calls from a repeated full-history scan into
        # an incremental suffix scan.
        self._resolved_prefix_count = 0
        self._resolved_prefix_seq = -1
        self._resolved_row_ends = {}
        # Backing storage for _resolved_row_ends, kept across resolves so the
        # checkpoint is grown in place instead of reallocated and copied on
        # every batch. The dict above holds views into these. Whenever
        # _resolved_row_ends is replaced from outside this class' incremental
        # path, this MUST be cleared alongside it, or the views and their
        # backing store disagree.
        self._row_ends_capacity = {}
        # (seq, attr, edit) for every edit recorded outside a function whose
        # replay window the resolver extended (EditRecord.replay_value), in
        # execution order. Rebuilt alongside the resolved prefix: entries past
        # the prefix are dropped and re-derived whenever it is.
        self._plain_write_replays = []
        self._plain_write_window_cache = None
        self._active_edit_event = None
        self.last_recorded_event = None
        self._replay_windows_resolved = True
        self._active_replay_event = None
        self._active_replay_edit_index = 0
        # Replay every recorded function and updater one frame at a time (see
        # _replay_frame_groups). Set by the render loop around a still batch's
        # materialization; off, replay is batched over the window as always.
        self.replay_frame_by_frame = False
        self._active_updater_trace = None
        # AttributeTimeline.write_count when the replayed updater call began.
        self._updater_call_write_count = 0
        self._active_updater_write_capture = None
        # (id(updater event), parent mob id) pairs already warned about, so a
        # loop that re-parents the same Mob every iteration says it once.
        self._hierarchy_change_warnings = set()
        # Functions already warned about for writing, when replayed, to a Mob
        # made after they were recorded (note_unrecorded_replay_write).
        self._divergent_replay_warnings = set()
        self._materialization_times = None
        self._materialized_mob_ids = None
        self._traced_paths = weakref.WeakValueDictionary()
        self._sampling_traced_paths = False
        # Replay scope (see _replay_state_to_times). An updater re-executed
        # while frames materialize may construct Mobs -- the Manim
        # compatibility layer rebuilds its whole tree on every ``set_value``,
        # so a counting DecimalNumber does it on every frame. Those Mobs are
        # ephemeral: they exist for the runtime of the updater call and are
        # rolled back afterwards, so rendering leaves the Scene exactly as it
        # was authored.
        self._replay_depth = 0
        self._replay_born_mob_ids = set()
        self._updater_history_clones = {}
        # The (replacement id, clone id) pairs among them that come from
        # register_updater_successor: those two can differ in class and parts.
        self._updater_successors = set()
        # While set, updaters replay on the Mobs as they were before this id
        # was given out (replaying_mobs_as_of).
        self._replay_mobs_as_of = None
        # Bumped whenever register_updater_history_split actually adds an
        # entry; invalidates every UpdaterEvent's _known_clone_ids memo.
        self._updater_clone_version = 0
        # Segment-window state (see _describe_segment_windows): the attributes
        # that opted in, the current batch's descriptions
        # ({attr: {mob_id: SegmentWindow}}), and two per-render caches -- the
        # recomputed post-state of an edit (its pre-values plus its event's
        # recorded change; one image add per animated edit, reused across
        # every batch the animation spans) and the per-(attr, mob) list of
        # that mob's edits, keyed by the log length it was built at. Both are
        # dropped when a render that preserves authoring state ends (see
        # preserving_authoring_state); a resetting render discards the Scene.
        self._segment_window_attrs = set()
        self._segment_windows = {}
        self._segment_post_cache = {}
        self._segment_edit_cache = {}
        # Set while the batch sizer prices actors (RenderLoopMixin.
        # _price_actors_per_timestep): the (attr, mob id) of every color
        # texture whose estimate read its previous build as cheap, and whether
        # those estimates should answer for a dense window instead. See
        # Surface._texture_window_will_be_dense.
        self._sizing_keys = None
        self._sizing_dense = False

    def set_active_edit_event(self, event):
        """Set the function application that subsequently recorded attribute
        edits are attributed to, returning the previous one (so callers can
        restore it).
        """
        previous = self._active_edit_event
        self._active_edit_event = event
        return previous

    def begin_updater_dependency_trace(self, event):
        """Trace Mob state read or written by ``event`` until restored."""
        previous = self._active_updater_trace
        self._active_updater_trace = event
        return previous

    def end_updater_dependency_trace(self, previous):
        self._active_updater_trace = previous

    def replay_running_updater_one_frame_at_a_time(self):
        """Replay the updater that is running now once per frame from here on.

        For a Mob whose value an updater reads as a plain Python number --
        Manim's ``ValueTracker``, whose ``get_value()`` goes into ``math.sin``,
        an f-string or an ``if``. Replayed over a batch, such a value can only
        hold the batch's first frame; one frame at a time, it holds each frame's.
        Does nothing outside an updater. An updater that first reads such a
        value while a render replays it is replayed one frame at a time from
        its next batch on.
        """
        event = self._active_updater_trace
        if event is not None:
            event.one_frame_at_a_time = True

    def begin_updater_write_capture(self, event):
        """Capture attribute writes made by one updater during replay."""
        previous = self._active_updater_write_capture
        writes = []
        self._active_updater_write_capture = (event, writes)
        return previous, writes

    def end_updater_write_capture(self, previous):
        self._active_updater_write_capture = previous

    def capture_updater_write(self, attr_name, indexes, value):
        """Save one replayed write when its updater is being finalized."""
        capture = self._active_updater_write_capture
        if capture is None or capture[0] is not self._active_updater_trace:
            return
        if isinstance(indexes, RowRanges):
            indexes = indexes.tensor()
        timeline = self.attr_to_timeline.get(attr_name)
        born = None if timeline is None else timeline._replay_born_rows(indexes)
        if born is not None:
            # Rows of a Mob this replay built, which is discarded when the
            # replay ends: there is nothing left for the write to land on.
            kept = (~born).nonzero().view(-1)
            if kept.numel() == 0:
                return
            if (
                torch.is_tensor(value)
                and value.dim() >= 2
                and value.shape[-2] == born.shape[0]
            ):
                value = value.index_select(-2, kept)
            indexes = indexes[kept]
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        capture[1].append((attr_name, indexes.detach().clone(), value.detach().clone()))

    def trace_updater_mob_access(self, mob, include_descendants=False):
        """Record one updater Mob access and materialize newly seen rows.

        The initial updater invocation records the common dependency set at
        authoring time. The same trace remains active during materialization,
        so time-dependent branches can safely discover extra Mobs on demand.
        """
        event = self._active_updater_trace
        if event is None:
            return
        mob_ids = self._collect_mob_ids((mob,)) if include_descendants else {mob.id}
        if self._replay_born_mob_ids:
            # A Mob this very replay constructed has no recorded history to
            # materialize -- its rows were claimed after the batch's buffers
            # were sized, so asking for them would index past their end. It is
            # also not a dependency worth keeping: it is discarded when the
            # replay finishes.
            mob_ids -= self._replay_born_mob_ids
            if not mob_ids:
                return
        event.dependency_mob_ids.update(mob_ids)
        if include_descendants:
            event.recursive_dependency_mob_ids.update(mob_ids)
        mob_ids.update(self._register_known_history_clones(event, mob_ids))

        if self._materialized_mob_ids is None or self._materialization_times is None:
            return
        if self._segment_windows:
            # A time-dependent updater branch touching a mob whose window was
            # described as segments (nothing else reaches here for such a mob:
            # a dependency known when the batch began declines the
            # description). Rematerialize those rows densely from the
            # description -- base state plus the claimed events' writes, which
            # the description carries -- and drop it, so the primitive build
            # consumes the buffer like any dense window.
            for attr, per_mob in self._segment_windows.items():
                for hit_id in [m for m in per_mob if m in mob_ids]:
                    seg = per_mob.pop(hit_id)
                    timeline = self.attr_to_timeline[attr]
                    timeline.materialize_additional_rows(
                        self._materialization_times, seg.rows
                    )
                    columns, live = timeline._compact_index(seg.rows)
                    if live is not None:
                        columns = columns[live]
                    timeline.active_state[:, columns] = seg.evaluate().to(
                        timeline.active_state.device
                    )
        missing = mob_ids.difference(self._materialized_mob_ids)
        if not missing:
            return
        for timeline in self.attr_to_timeline.values():
            rows = timeline.rows_for_mob_ids(missing)
            timeline.materialize_additional_rows(self._materialization_times, rows)
        self._materialized_mob_ids.update(missing)

    def _register_known_history_clones(self, event, mob_ids):
        # Registering a clone adds its id to the same dependency set. This
        # runs on every traced updater access -- an updater body makes
        # thousands per window -- so the walk over the registry is memoized
        # per (event, mob): registration is idempotent, and
        # register_updater_history_split (the only writer of the registry)
        # bumps _updater_clone_version to invalidate the memo. The cached ids
        # are still returned so the caller's materialization check sees the
        # same set the walk produced.
        if _opt_disabled("clonememo"):
            registered_ids = set()
            for mob_id in tuple(mob_ids):
                for original, clone in self._updater_history_clones.get(mob_id, ()):
                    event.register_history_clone(original, clone)
                    registered_ids.add(clone.id)
            return registered_ids
        if event._known_clone_version != self._updater_clone_version:
            event._known_clone_ids = {}
            event._known_clone_version = self._updater_clone_version
        cache = event._known_clone_ids
        registered_ids = set()
        for mob_id in tuple(mob_ids):
            ids = cache.get(mob_id)
            if ids is None:
                ids = set()
                for original, clone in self._updater_history_clones.get(mob_id, ()):
                    event.register_history_clone(original, clone)
                    ids.add(clone.id)
                cache[mob_id] = ids
            registered_ids.update(ids)
        return registered_ids

    def register_updater_successor(self, replaced, replacement, history=()):
        """Have updaters find ``replaced`` where ``replacement`` now is, in the
        frames before ``become`` put it there.

        The script rebinds its variable to what ``become`` returned
        (``dot = dot.become(...)``), and the Mob takes its predecessor's place
        in a Group, so an updater that reads either reaches the new Mob on every
        frame, those before the morph included. ``history`` is the predecessor
        itself, when it was not detached from its history but despawned.
        """
        clones = [
            clone
            for original, clone in self._updater_history_clones.get(replaced.id, ())
            if original is replaced
        ]
        clones.extend(history)
        if not clones:
            return
        entries = self._updater_history_clones.setdefault(replacement.id, [])
        for clone in clones:
            entries.append((replacement, clone))
            self._updater_successors.add((replacement.id, clone.id))
        self._updater_clone_version += 1
        successor_ids = None
        for event in self.function_timeline.updaters:
            if replaced.id not in event.dependency_mob_ids:
                continue
            if successor_ids is None:
                successor_ids = self._collect_mob_ids((replacement,))
            event.dependency_mob_ids.update(successor_ids)
            if replaced.id in event.recursive_dependency_mob_ids:
                event.recursive_dependency_mob_ids.update(successor_ids)
            self._register_known_history_clones(event, successor_ids)

    def register_updater_history_split(self, descendant_map):
        """Teach persistent updaters about rows handed to historical clones."""
        changed = False
        for original, clone in descendant_map.items():
            entries = self._updater_history_clones.setdefault(original.id, [])
            if not any(
                known_original is original and known_clone is clone
                for known_original, known_clone in entries
            ):
                entries.append((original, clone))
                changed = True
        if changed:
            self._updater_clone_version += 1
        for event in self.function_timeline.updaters:
            self._register_known_history_clones(event, event.dependency_mob_ids)

    def get_lifespan(self, mob_id):
        """The :class:`Lifespan` of the mob with the given id, created on
        first access (start = end = "never").
        """
        lifespan = self.mob_id_to_lifespan.get(mob_id)
        if lifespan is None:
            lifespan = self.mob_id_to_lifespan[mob_id] = Lifespan()
        return lifespan

    def register_spawn(self, mob, lifespan):
        # Visibility masking: the opacity timeline zeroes a mob's opacity
        # outside its [spawn, despawn) interval when materializing state.
        timeline = self.attr_to_timeline.get("opacity")
        if timeline is not None:
            timeline.set_start_point(mob, lifespan)

    def register_despawn(self, mob, lifespan):
        timeline = self.attr_to_timeline.get("opacity")
        if timeline is not None:
            timeline.set_end_point(mob, lifespan)

    def add_mob_attr(self, mob, attr, value, add_mob=True):
        if attr not in self.attr_to_timeline:
            timeline = AttributeTimeline(
                value.shape[-1], attr_name=attr, record_end_points=attr == "opacity"
            )
            if self._replay_depth > 0:
                # An attribute first seen mid-replay is entirely replay-born.
                timeline.begin_replay_scope()
            self.attr_to_timeline[attr] = timeline
        if not add_mob:
            return
        timeline = self.attr_to_timeline[attr]
        if self._replay_depth > 0 and mob.id not in timeline.mob_id_to_inds:
            self.replay_running_call_one_frame_at_a_time()
            # Built by an updater re-executed to materialize frames; rolled
            # back when the replay ends.
            self.note_replay_born_mob(mob.id)
        timeline.add(mob, value)
        return

    def replay_running_call_one_frame_at_a_time(self):
        """Have the updater call running now made once per frame instead.

        For a call that needs something only one frame at a time can give: it
        builds a Mob, or hands a position to Manim, whose geometry has no frame
        axis. A Mob built while frames are replayed holds one pose -- its rows lie
        outside the batch's window and have no frame axis -- so an updater that
        builds one from per-frame values, as ``Line(a.get_center(),
        b.get_center())``, gave it the batch's last frame on every frame, and
        morphing into it failed outright. One frame at a time, each frame's
        Mob is that frame's. A batched call that has written nothing yet is
        abandoned here and replayed per frame at once; one that has would apply
        those writes twice, so its next batch is the first replayed per frame.
        """
        event = self._active_updater_trace
        if event is None or event.one_frame_at_a_time:
            return
        event.one_frame_at_a_time = True
        if (
            AttributeTimeline.write_count == self._updater_call_write_count
            and len(self.replay_frames()) > 1
        ):
            raise _ReplayUpdaterOneFrameAtATime

    def get_inds(self, attr, mob, value=None):
        if attr not in self.attr_to_timeline:
            if value is None:
                # A bare AttributeError here used to surface as an empty
                # traceback, which reads as an engine crash rather than as
                # "that attribute is not timeline-backed".
                raise AttributeError(
                    f"No mob in this Scene has an animatable attribute named "
                    f"'{attr}', so there is no value to read. Attributes in "
                    f"use: {', '.join(sorted(self.attr_to_timeline)) or 'none'}."
                )
            else:
                self.attr_to_timeline[attr] = AttributeTimeline(value.shape[-1])
        timeline = self.attr_to_timeline[attr]
        if mob.id not in timeline.mob_id_to_inds:
            if value is None:
                raise AttributeError(
                    f"{type(mob).__name__} owns no rows of the '{attr}' "
                    f"attribute timeline, so it has no value to read. A Mob "
                    f"loses its rows when the Scene that held them is torn "
                    f"down -- save_video(reset=True) does that, and Mobs "
                    f"created before such a render cannot be used after it -- "
                    f"or when it was built by an updater during a render, "
                    f"which lasts only for that frame."
                )
            else:
                timeline.add(mob, value)
        return self.attr_to_timeline[attr].mob_id_to_inds[mob.id]

    def get_attr(self, attr, inds, copy=True):
        timeline = self.attr_to_timeline[attr]
        return timeline.get(inds, copy=copy)

    def record_function(
        self, function, caller, animated_args, kwargs, animation_context
    ):
        c = animation_context
        self.last_recorded_event = None
        if c.runtime_per_part <= 0 or not c.record_funcs:
            return kwargs
        easing = c.easing
        composed_easing = c.composed_easing
        rf = easing
        if composed_easing is not None:

            def rf(x, rf=easing, rfc=composed_easing):
                return rf(rfc(x))

        block = _outermost_combining_context(c)
        if block is not None:
            rf = _eased_over_block(rf, c.timespan, block.timespan)

        event = FunctionApplicationEvent(
            function, caller, animated_args, kwargs, rf, c.timespan
        )
        event.seq = self._edit_seq
        event.mob_id_bound = getattr(getattr(caller, "scene", None), "id_count", None)
        self.function_timeline.add(event)
        self.last_recorded_event = event
        return kwargs

    def carry_unfinished(self, mob, replaced, start, sources=()):
        """Keep animations unfinished at a split running on the rows since.

        ``replaced`` lists ``(owner, attribute name, rows)``: the rows each Mob
        under ``mob`` had, which had its present values when ``start``, a
        :class:`TimelineEvent`, was now. ``sources`` are the ids of the Mobs those
        rows still belong to, if any do. See
        :mod:`~algan.animation_timeline.carried_rows`.
        """
        for owner, attr, _ in replaced:
            self.attr_to_timeline[attr].carried.pop(owner.id, None)
        context = mob.animation_manager.context
        contexts = []
        while context.prev_context is not None:
            contexts.append(context)
            context = context.prev_context
        if not contexts:
            # Only a block runs things at once.
            self._block_edits = None
            return
        if self._block_edits is None or self._block_edits.block is not contexts[-1]:
            self._block_edits = BlockEdits(contexts[-1])
        self._block_edits.note(self._edits_in_order, self.attr_to_timeline)
        times = {}
        moving = {}
        for owner, attr, rows in replaced:
            if attr in self._segment_window_attrs:
                continue
            unfinished = self._block_edits.unfinished(attr, rows, contexts, start._time)
            if unfinished:
                times.update((id(time), time) for time in unfinished)
                moving.setdefault(owner.id, set()).add(attr)
        if not moving:
            return
        span = CarriedSpan(start, tuple(times.values()))
        carried = []
        # Location first: it says which rows stand for which.
        for owner, attr, rows in sorted(replaced, key=lambda r: r[1] != "location"):
            if owner.id not in moving:
                continue
            attribute = self.attr_to_timeline[attr]
            location = self.attr_to_timeline["location"].carried.get(owner.id)
            if attr != "location" and (
                attr not in moving[owner.id] or location is None
            ):
                continue
            attribute.carried[owner.id] = entry = CarriedRows(
                attr,
                rows,
                attribute.get(rows),
                location if attr != "location" else None,
            )
            carried.append((owner, entry))
            for source in sources:
                written = attribute.carried.get(source)
                if written is not None and written is not entry:
                    written.readers.append(entry)
        if not carried:
            return
        event = FunctionApplicationEvent(
            follow_replaced_rows,
            mob,
            {},
            {"carried": tuple(entry for _, entry in carried)},
            lambda x: x,
            span,
        )
        event.seq = self._edit_seq
        event.reads = tuple((entry.attr, entry.old_rows) for _, entry in carried)
        self.function_timeline.add(event)
        previous = self.set_active_edit_event(event)
        try:
            for owner, entry in carried:
                attribute = self.attr_to_timeline[entry.attr]
                rows = attribute.mob_id_to_inds[owner.id]
                self.modify_attribute_and_record(
                    entry.attr, owner.id, False, rows, attribute.get(rows), span
                )
                entry.event = event
                entry.edit = event.recorded_edit_records[-1]
        finally:
            self.set_active_edit_event(previous)

    def record_updater(self, function, caller, args, kwargs, animation_context):
        """Register an updater starting at the context's current time and
        lasting until :meth:`end_updater` (or forever). Returns its id.
        """
        span = UpdaterSpan(animation_context.timespan.get_current_time())
        event = UpdaterEvent(function, caller, args, kwargs, span)
        event.dependency_mob_ids.update(self._collect_mob_ids((caller, args, kwargs)))
        self._register_known_history_clones(event, event.dependency_mob_ids)
        self.function_timeline.add_updater(event)
        return len(self.function_timeline.updaters) - 1

    def end_updater(self, updater_id, animation_context):
        span = self.function_timeline.updaters[updater_id].time
        span.end_event = animation_context.timespan.get_current_time()
        self._updater_end_log.append(span)
        return span

    def recording_checkpoint(self):
        """Where the recording stands: what :meth:`roll_back_recording` needs
        to take the timeline back here. Cheap; every entered context takes one.
        """
        functions = self.function_timeline
        return (
            len(self._edits_in_order),
            self._edit_seq,
            len(functions.function_applications),
            len(functions.updaters),
            len(self._updater_end_log),
            self.last_recorded_event,
            RECORDING_REWRITE_VERSION[0],
            self.unsettled_count(),
        )

    def unsettled_count(self):
        """How much :attr:`unsettled_removals` has logged so far."""
        unsettled = self.unsettled_removals
        return 0 if unsettled is None else len(unsettled.log)

    def roll_back_recording(self, checkpoint):
        """Drop everything recorded since ``checkpoint``
        (:meth:`recording_checkpoint`): attribute edits, with the authoring
        state they wrote, function applications, updaters added, and updater
        removals. A context whose body raised calls this, so a caught
        exception leaves no half of a block on the timeline.

        Returns False, changing nothing, when something since the checkpoint
        rewrote the recording in place rather than adding to it (a spawn or
        despawn, a topology split, a removal that re-ran an animation): those
        cannot be taken back from the log alone.
        """
        (
            edit_count,
            edit_seq,
            function_count,
            updater_count,
            end_count,
            last_event,
            version,
            unsettled_count,
        ) = checkpoint
        functions = self.function_timeline
        if (
            len(self._edits_in_order) == edit_count
            and len(functions.function_applications) == function_count
            and len(functions.updaters) == updater_count
            and len(self._updater_end_log) == end_count
        ):
            return True
        if version != RECORDING_REWRITE_VERSION[0]:
            return False
        if self._materialization_times is not None:
            # Frames are being materialized: nothing records then, and the
            # buffers are windows, not the authoring state.
            return False
        # The block's edits are the tail of the execution order (seqs only
        # grow, and an out-of-order insertion bumps the version above). Undo
        # them latest first, each writing back what its rows held before it.
        tail = self._edits_in_order[edit_count:]
        for _, attr_name, edit in reversed(tail):
            timeline = self.attr_to_timeline[attr_name]
            timeline.modify(edit.indexes.view(-1), edit.values)
            edits = timeline.edits
            if edits and edits[-1] is edit:
                edits.pop()
            else:
                for k in range(len(edits) - 1, -1, -1):
                    if edits[k] is edit:
                        del edits[k]
                        break
        del self._edits_in_order[edit_count:]
        self._block_edits = None
        self._edit_seq = edit_seq
        for event in functions.function_applications[function_count:]:
            bucket = functions._by_caller.get(id(event.caller))
            if bucket is None:
                continue
            for k in range(len(bucket) - 1, -1, -1):
                if bucket[k] is event:
                    del bucket[k]
                    break
            if not bucket:
                del functions._by_caller[id(event.caller)]
        del functions.function_applications[function_count:]
        del functions.updaters[updater_count:]
        for span in self._updater_end_log[end_count:]:
            span.end_event = None
        del self._updater_end_log[end_count:]
        if self.unsettled_removals is not None:
            self.unsettled_removals.roll_back(unsettled_count)
        self.last_recorded_event = last_event
        if self._resolved_prefix_count > edit_count:
            self._resolved_prefix_count = 0
            self._resolved_prefix_seq = -1
            self._resolved_row_ends = {}
            self._row_ends_capacity = {}
        replays = self._plain_write_replays
        while replays and replays[-1][0] > self._resolved_prefix_seq:
            replays.pop()
        self._plain_write_window_cache = None
        self._replay_windows_resolved = False
        for timeline in self.attr_to_timeline.values():
            timeline.invalidate_prepared_queries()
        functions.invalidate_window_cache()
        return True

    @contextlib.contextmanager
    def replaying_mobs_as_of(self, mob_id):
        """Replay updaters on every Mob as it was before the Mob with the id
        ``mob_id`` was made, whatever has been done to its structure since.
        """
        # Those clones end where the Mob was detached, which may be the very
        # time that is materialized.
        lifespans = {
            clone.lifespan: clone.lifespan.end
            for clone in (
                next((clone for _, clone in entries if clone.id >= mob_id), None)
                for entries in self._updater_history_clones.values()
            )
            if clone is not None
        }
        previous = self._replay_mobs_as_of
        self._replay_mobs_as_of = mob_id
        try:
            for lifespan in lifespans:
                lifespan.end = _never
            yield
        finally:
            for lifespan, end in lifespans.items():
                lifespan.end = end
            self._replay_mobs_as_of = previous

    def updater_writes_at(
        self, event, time, animation_manager, preserve_replay_resolution=True
    ):
        """What updater ``event`` writes at ``time``: ``(attr, rows, value)`` each.

        The whole updater chain is materialized, not only this one: an updater
        may read state written by an earlier one (a satellite following a
        rotating hub), and replaying it alone against authoring-time state would
        make it read the hub's stale orientation. ``event`` must not have ended.
        """
        # Deferred: animation_contexts imports TimelineSpan from this module.
        from algan.animation_timeline.animation_contexts import Off

        # Its own start, for one removed as it is added: resolved through
        # another span, the two may differ by a rounding.
        time = max(float(time), float(event.time.start))
        previous_capture, writes = self.begin_updater_write_capture(event)
        try:
            with (
                self.preserving_authoring_state(
                    preserve_replay_resolution=preserve_replay_resolution
                ),
                Off(
                    record_attr_modifications=False,
                    record_funcs=False,
                    priority_level=math.inf,
                    animation_manager=animation_manager,
                ),
            ):
                self.set_state_to_times(cast_to_tensor(time).reshape(1))
        finally:
            self.end_updater_write_capture(previous_capture)
            self.clear_buffers()
        return writes

    def record_updater_removal(
        self, writes, mob_id, end_event, removal_time, removal=None
    ):
        """Record the state a removed updater left behind (``writes``, as
        :meth:`begin_updater_write_capture` collected them) at ``end_event``.

        The state is the base every later animation of those rows starts from,
        including one written *before* the removal that starts at the removal
        time: ``dot.move(UP)`` then ``dot.remove_updater(...)`` in one ``Sync``
        moves the dot up from where the updater left it, as the two lines the
        other way round do. Recorded after such an animation, the write would
        hold its value over it (an instant write overrides an earlier-executed
        animation still running on its rows) and cancel it. So for those rows
        the write goes into execution order just before the animation, the
        animation's recorded pre-values become the boundary state, and the
        animation is re-run at its final parameters, as replay runs it, to
        rebuild the authoring state it leaves.

        That needs everything recorded on those rows since the animation began
        to be animations that start at the removal time. Rows where something
        else runs (an animation that started earlier and is still going, an
        instant write after it) get the write after everything, as before,
        which holds its value over what is still running. Returns the
        functions it cancels that way, for the caller to report.

        ``removal``, a :class:`~.RemovalRecord`, is told what is written, so the
        removal can be taken back and recorded again once the block it is in
        has rescaled.
        """
        if not writes:
            return []

        def hold(attr_name, rows, value):
            self.modify_attribute_and_record(
                attr_name, mob_id, False, rows, value, end_event
            )
            if removal is not None:
                removal.note_hold(*self._edits_in_order[-1])

        # The first function application recorded on each written row that is
        # still running at the removal, and everything recorded after it.
        by_attr = {}
        for attr_name, indexes, value in writes:
            by_attr.setdefault(attr_name, []).append((indexes.view(-1), value))
        written_rows = {
            attr_name: torch.cat([rows for rows, _ in entries])
            for attr_name, entries in by_attr.items()
        }
        touched = {}
        for attr_name, rows in written_rows.items():
            for edit in self.attr_to_timeline[attr_name].edits:
                event = edit.event
                # To within a rounding: in a block that has rescaled, two
                # animations' times are not resolved through the same span.
                if event is None or not (
                    event.time.start - 1e-9 <= removal_time < event.time.end - 1e-9
                ):
                    continue
                if torch.isin(edit.indexes.view(-1), rows).any():
                    touched[id(event)] = event
        if not touched:
            if removal is not None:
                removal.note_state(self, written_rows)
            for attr_name, indexes, value in writes:
                hold(attr_name, indexes, value)
            return []

        running = sorted(touched.values(), key=lambda e: e.seq)
        first_seq = running[0].seq
        # Every function recorded since the first running one that writes
        # those rows (or rows of one of them, transitively) is re-run. They
        # all have to start no earlier than the removal: one that started
        # before it, or a plain write among them, has a recorded past the
        # updater's state cannot be put under.
        involved = dict(written_rows)
        events = []
        event_ids = set()
        rebase = True
        tail = sorted(
            (entry for entry in self._edits_in_order if entry[0] > first_seq),
            key=lambda entry: entry[0],
        )
        for _, attr_name, edit in tail:
            event = edit.event
            if event is not None and id(event) in event_ids:
                continue
            rows = involved.get(attr_name)
            if rows is None or not bool(torch.isin(edit.indexes.view(-1), rows).any()):
                continue
            if event is None or event.reads or event.time.start < removal_time - 1e-9:
                rebase = False
                break
            events.append(event)
            event_ids.add(id(event))
            own = {}
            for (attr, *_), record in zip(
                event.recorded_edits, event.recorded_edit_records
            ):
                rows = record.indexes.view(-1)
                if attr in own and bool(torch.isin(rows, own[attr]).any()):
                    # Writes the same rows twice: the second write's
                    # pre-values are the first's result, which the re-run
                    # below does not take.
                    rebase = False
                    break
                own[attr] = rows if attr not in own else torch.cat([own[attr], rows])
                held = involved.get(attr)
                involved[attr] = rows if held is None else torch.cat([held, rows])
            if not rebase:
                break
        if not rebase:
            if removal is not None:
                removal.note_state(self, written_rows)
            for attr_name, indexes, value in writes:
                hold(attr_name, indexes, value)
            return running
        event_rows = {}
        for event in events:
            for (attr_name, *_), edit in zip(
                event.recorded_edits, event.recorded_edit_records
            ):
                event_rows.setdefault(attr_name, []).append(edit.indexes.view(-1))
        event_rows = {a: torch.cat(r) for a, r in event_rows.items()}

        bump_recording_rewrite_version()
        if removal is not None:
            removal.note_state(self, involved)
        # Roll the running functions' rows back to what they held before the
        # first of them ran (their recorded pre-values, latest first).
        records = [
            (attr_name, edit)
            for event in events
            for (attr_name, *_), edit in zip(
                event.recorded_edits, event.recorded_edit_records
            )
        ]
        for attr_name, edit in reversed(records):
            self.attr_to_timeline[attr_name].modify(edit.indexes.view(-1), edit.values)
        # The boundary write: rows a running function covers are inserted
        # before it in execution order, the rest are recorded as usual. The
        # inserted edit's seq sits between the edits recorded before the first
        # running function and that function itself (whose place among plain
        # writes is its seq + 0.5).
        boundary_seq = first_seq + 0.25
        for attr_name, entries in by_attr.items():
            timeline = self.attr_to_timeline[attr_name]
            covered_rows = event_rows.get(attr_name)
            for rows, value in entries:
                covered = (
                    torch.zeros_like(rows, dtype=torch.bool)
                    if covered_rows is None
                    else torch.isin(rows, covered_rows)
                )
                if not bool(covered.all()):
                    keep = (~covered).nonzero().view(-1)
                    hold(attr_name, rows[keep], _rows_of(value, keep, rows.numel()))
                if not bool(covered.any()):
                    continue
                keep = covered.nonzero().view(-1)
                inserted_rows = rows[keep]
                edit = EditRecord(
                    inserted_rows,
                    timeline.get(inserted_rows),
                    end_event,
                    boundary_seq,
                    None,
                )
                timeline.modify(inserted_rows, _rows_of(value, keep, rows.numel()))
                position = next(
                    (k for k, e in enumerate(timeline.edits) if e.seq > boundary_seq),
                    len(timeline.edits),
                )
                timeline.edits.insert(position, edit)
                self._edits_in_order.append((boundary_seq, attr_name, edit))
                if removal is not None:
                    removal.note_hold(boundary_seq, attr_name, edit)
        # Re-run the functions from the boundary state at their final
        # parameters, exactly as a one-frame replay at their end does, taking
        # each edit's new pre-values on the way.
        for event in events:
            if removal is not None:
                for edit in event.recorded_edit_records:
                    removal.note_rebased_edit(edit)
                if event.absolute_target is not None:
                    removal.note_rebased_change(event)
            self._aim_at_absolute_target(event)
            self._rerun_at_its_end(event)
        # Edits were inserted and earlier pre-values rewritten: what was
        # prepared or resolved from the log no longer describes it.
        self._edit_order_dirty = True
        self._forget_resolved_windows()
        self._recording_was_rewritten(bump=False)
        return []

    def _aim_at_absolute_target(self, event):
        """Work an assignment's recorded change out again from the current state.

        The line asked for a value, not a change: reach it from the state its
        caller is in now, not from the one the line saw. Leaves an event that
        has no ``absolute_target`` alone.
        """
        if event.absolute_target is None:
            return
        target, include_descendants = event.absolute_target
        current = event.caller.get_animated_attribute(
            event.kwargs["attr"],
            include_descendants=include_descendants,
            copy=False,
        )
        event.kwargs["change"] = target.to(current.device) - current

    def _rerun_at_its_end(self, event):
        """Run a recorded call on the authoring state at its final parameters,
        exactly as a one-frame replay at its end does, taking each of its
        edits' pre-values again as it reaches that write.
        """
        kwargs = dict(event.kwargs.items())
        if event.animated_args:
            a = event.easing(torch.ones((1, 1, 1)))
            for k in event.animated_args:
                kwargs[k] = torch.lerp(
                    cast_to_tensor(event.animated_args[k]), event.kwargs[k], a
                )
        if TIME_PARAMETER_NAME in kwargs and getattr(event, "time", None) is not None:
            kwargs[TIME_PARAMETER_NAME] = cast_to_tensor(
                event.time.end - event.time.start
            ).view(-1, 1, 1)
        records = event.recorded_edit_records
        for (attr_name, *_), edit in zip(event.recorded_edits, records):
            edit.values = self.attr_to_timeline[attr_name].get(edit.indexes.view(-1))
        previous = (
            self._active_replay_event,
            self._active_replay_edit_index,
            self._retaken_edits,
        )
        self._active_replay_event = event
        self._active_replay_edit_index = 0
        # A topology split replaces a call's entries without their records.
        self._retaken_edits = (
            records if len(records) == len(event.recorded_edits) else None
        )
        try:
            _call_recorded(event.function, event.caller, kwargs)
        finally:
            (
                self._active_replay_event,
                self._active_replay_edit_index,
                self._retaken_edits,
            ) = previous

    def _forget_resolved_windows(self):
        """Resolve every replay window from the start next time: an edit the
        resolver had already passed has changed.
        """
        self._resolved_prefix_count = 0
        self._resolved_prefix_seq = -1
        self._resolved_row_ends = {}
        self._row_ends_capacity = {}

    def _recording_was_rewritten(self, bump=True):
        """Drop what was derived from the recording, which was changed in place.

        ``bump`` also says so to a block that would otherwise take the recording
        back by dropping its tail (:meth:`roll_back_recording`).
        """
        if bump:
            bump_recording_rewrite_version()
        self._replay_windows_resolved = False
        self._plain_write_window_cache = None
        for timeline in self.attr_to_timeline.values():
            timeline.invalidate_prepared_queries()
        self.function_timeline.invalidate_window_cache()

    def note_hierarchy_change(self, parent):
        """Warn if ``parent``'s children just changed underneath a live updater.

        A recorded animation stores the rows it resolved
        (:meth:`modify_attribute_and_record`), and replay hands them straight
        back (:meth:`replay_inds`), so re-parenting after the fact cannot touch
        it. The updater loop in :meth:`set_state_to_times` sets no replay event,
        so every write inside an updater re-resolves its rows from the hierarchy
        as it stands when the frames are materialized -- which is the hierarchy
        at the *end* of the script, not the one in force at the frame being
        drawn. Editing a subtree a live updater addresses therefore rewrites
        frames that updater already covered, including frames before the edit.

        Nothing here changes what is rendered. It says so at the line that did
        it, while the script is still being authored and the fix is one move of
        an ``add_updater`` / ``remove_updater`` pair.
        """
        updaters = self.function_timeline.updaters
        if not updaters:
            return
        if (
            self._active_updater_trace is not None
            or self._active_replay_event is not None
            or self._materialization_times is not None
        ):
            # An updater building Mobs of its own, or a replayed function doing
            # the same, is not the situation this is about: it edits the
            # hierarchy on every frame by construction, and its Mobs are
            # discarded when the replay ends.
            return
        parent_id = parent.id
        for event in updaters:
            if event.time.end_event is not None:
                continue  # already removed, so no frames of its are at stake
            if parent_id not in event.recursive_dependency_mob_ids:
                continue
            key = (id(event), parent_id)
            if key in self._hierarchy_change_warnings:
                continue
            self._hierarchy_change_warnings.add(key)
            warnings.warn(
                f"The children of {_describe_mob(parent)} changed while "
                f"{_describe_updater(event)} was still running. An updater "
                f"re-resolves which Mobs it covers when the frames are "
                f"rendered, not when it was added, so this change applies to "
                f"every frame that updater covers -- including the frames "
                f"before this line, which have already gone by. Remove the "
                f"updater before the change and add it again after, if you "
                f"meant the change to start here.",
                HierarchyChangedDuringUpdaterWarning,
                stacklevel=_user_stacklevel(),
            )

    def get_timeline_inds(self, mob, new_value, attr_name):
        timeline = self.attr_to_timeline[attr_name]
        inds = None
        if mob.id not in timeline.mob_id_to_inds:
            inds = timeline.add(mob, new_value)
        return timeline, inds

    def modify_attribute_and_record(
        self, attr_name, mob_id, include_descendants, mob_inds, new_value, time
    ):
        timeline = self.attr_to_timeline[attr_name]
        self._edit_seq += 1
        event = self._active_edit_event
        edit = timeline.record(mob_inds, new_value, time, self._edit_seq, event)
        self._edits_in_order.append((edit.seq, attr_name, edit))
        if event is not None:
            event.recorded_edits.append(
                (attr_name, mob_id, include_descendants, edit.indexes)
            )
            # The EditRecord each entry came from, positionally aligned with
            # recorded_edits. Recovering it by searching the attribute's whole
            # edit log (which is what a topology split used to do, once per
            # entry) is quadratic in how much the scene has recorded.
            event.recorded_edit_records.append(edit)
        elif self.unsettled_removals is not None:
            self.unsettled_removals.note_plain_edit(
                attr_name, mob_id, include_descendants, edit
            )
        self._replay_windows_resolved = False
        return self

    def replay_inds(self, attr_name, mob_id, include_descendants, consume=False):
        """Return the next recorded row set while replaying one function."""
        event = self._active_replay_event
        if event is None:
            return None
        index = self._active_replay_edit_index
        if index >= len(event.recorded_edits):
            return None
        edit_attr, edit_mob_id, edit_recursive, inds = event.recorded_edits[index]
        if (
            edit_attr != attr_name
            or edit_mob_id != mob_id
            or edit_recursive != include_descendants
        ):
            return None
        if consume:
            self._active_replay_edit_index += 1
        elif self._retaken_edits is not None:
            # The write that asks is about to be made (_rerun_at_its_end).
            edit = self._retaken_edits[index]
            edit.values = self.attr_to_timeline[attr_name].get(edit.indexes.view(-1))
        return inds

    def note_unrecorded_replay_write(self, mob):
        """Warn once if a replayed function writes a Mob made after its recording.

        Called for a write that matched none of the rows the replayed function
        recorded. Most such writes are benign -- a Mob whose recorded rows a
        topology split handed to a clone writes through the clone -- but a Mob
        created after the call was recorded cannot have been written by it:
        the function read something the script changed later, and its frames
        now animate that Mob instead of the one it animated when it ran.
        """
        event = self._active_replay_event
        bound = getattr(event, "mob_id_bound", None)
        if bound is None or mob.id < bound:
            return
        if mob.id in self._replay_born_mob_ids or (
            getattr(mob, "_pass_identity", None) is not None
        ):
            # Built during this replay, or a history clone / morph stand-in
            # that took over rows the recording wrote.
            return
        function = getattr(event.function, "__wrapped__", event.function)
        while hasattr(function, "__wrapped__"):
            function = function.__wrapped__
        if function in self._divergent_replay_warnings:
            return
        self._divergent_replay_warnings.add(function)
        name = getattr(function, "__name__", "an animated function")
        code = getattr(function, "__code__", None)
        message = (
            f"{name}() was re-run to render its frames and wrote to "
            f"{_describe_mob(mob)}, which did not exist yet when that call was "
            f"recorded (at {float(event.time.start):.2f} s). Algan renders a "
            f"recorded call by running it again, so it has to reach the same "
            f"Mobs every time: this one read something the script changed "
            f"after the call -- an object passed in or kept outside it -- and "
            f"its frames, in stills and video alike, now show the later Mob "
            f"while the one it animated gets nothing. Copy what the call "
            f"addresses into its arguments when you make it, rather than "
            f"reading it from an object the script keeps changing."
        )
        if code is None:
            warnings.warn(message, DivergentReplayWarning, stacklevel=2)
            return
        # Raised while frames render, long after the script ran: reported at
        # the function's own definition, which is what has to change.
        warnings.warn_explicit(
            message,
            DivergentReplayWarning,
            code.co_filename,
            code.co_firstlineno,
            module=getattr(function, "__module__", None),
        )

    def peek_replay_inds(self, attr_name, mob_id, include_descendants):
        """Rows a *read* must use while replaying one function.

        A replayed function has to read the same rows it will write, or the
        value it computes is indexed differently from the buffer slots it
        lands in. :meth:`replay_inds` only answers for the edit at the cursor,
        which is right for writes -- they consume the recorded edits in
        order -- but wrong for reads, because a function need not read its
        attributes in the order it writes them.
        :meth:`~algan.animatable_base.mob.Mob._apply_basis_change` reads the
        recursive ``basis`` before writing the recursive ``location``, so an
        at-the-cursor match misses and the read silently falls back to the
        *current* hierarchy's rows.

        That fallback is only harmless while the two agree. They stop
        agreeing as soon as anything reallocates a descendant's rows after the
        function was recorded -- ``detach_history`` (and so every
        :meth:`~.Mob.wave_color` auto-resolution restore) hands the old rows
        to a clone and appends fresh ones at the end of the buffer, which
        reorders the sorted descendant union. The read then returns some other
        Mob's values, and the write scatters them across unrelated rows.

        So search forward from the cursor for the edit this read pairs with,
        without consuming it. Returns ``None`` when the function records no
        matching write, in which case the caller's live-topology rows are the
        correct answer.
        """
        event = self._active_replay_event
        if event is None:
            return None
        recorded_edits = event.recorded_edits
        for index in range(self._active_replay_edit_index, len(recorded_edits)):
            edit_attr, edit_mob_id, edit_recursive, inds = recorded_edits[index]
            if (
                edit_attr == attr_name
                and edit_mob_id == mob_id
                and edit_recursive == include_descendants
            ):
                return inds
        return None

    def keep_for_replay(self, key, value):
        """Hand ``value`` to the replay of the function whose body is recording.

        A write that decides something at authoring time records it as a
        keyword of its own function application -- but a write made inside
        another recorded function's body is not recorded on its own: replay
        re-runs that body, and the write decides afresh against the state of
        each frame. Where the decision cannot be remade from that state
        (:meth:`~algan.animatable_base.mob.Mob._apply_basis_change`'s
        remembered shape, which exists because the state has lost it), it is
        kept here, on the enclosing application, under ``key`` and the number
        of edits recorded before it -- which is where the replay's edit cursor
        stands when it reaches the same write (:meth:`kept_for_replay`).
        Does nothing outside such a body.
        """
        event = self._active_edit_event
        if event is None or self._active_replay_event is not None:
            return
        event.kept_for_replay[key, len(event.recorded_edits)] = value

    def kept_for_replay(self, key):
        """The value :meth:`keep_for_replay` kept for this point of the replay, or None."""
        event = self._active_replay_event
        if event is None:
            return None
        return event.kept_for_replay.get((key, self._active_replay_edit_index))

    def modify_attribute(self, attr_name, mob_inds, new_value):
        timeline = self.attr_to_timeline[attr_name]
        timeline.modify(mob_inds, new_value)
        return self

    def _resolve_replay_windows(self):
        """Resolve the effective replay window of every edit and function
        application, making materialization robust to multiple edits of the
        same attribute overlapping in time.

        An edit's recorded pre-modification snapshot is only a valid base
        state once every *earlier-executed* edit of the same rows has fully
        finished (until then the base must stay at the earliest-executed
        unfinished edit's pre-values, and the later edits' functions must be
        re-applied on top, at their final parameters once past their own end,
        to rebuild the recorded chain of states). To that effect each edit's
        ``replay_end`` is its own end time extended over the replay windows of
        all earlier-executed edits that overlap it on any row, propagated
        transitively; all edits recorded by one function application share one
        window (the function is re-executed as a whole), which is also stored
        on the event to extend its replay interval in
        :meth:`set_state_to_times`.

        By construction ``replay_end`` is non-decreasing along every buffer
        row in execution order, which is what lets
        :meth:`AttributeTimeline.prepare_for_queries` keep edits in execution
        order for the per-row binary search. For edits that do not overlap,
        ``replay_end`` equals the edit's own end time and behavior is
        unchanged.
        """
        if self._replay_windows_resolved:
            return
        self._replay_windows_resolved = True
        # Replay-window ends feed the cached event-window tensors, but this
        # runs on every batch of a render and resumes from _resolved_prefix_count
        # -- so it only ever assigns windows to events at the tail. The lowest
        # slot it touches is collected below and handed to the cache, which
        # keeps the (much larger) verified prefix.
        touched_slot = None

        if self._edit_order_dirty:
            # Migration records reuse their source edit's sequence number and
            # therefore have to be inserted beside it. Python's stable sort
            # preserves source-before-migration order for the tie, matching
            # the former per-attribute gather-and-sort implementation.
            self._edits_in_order.sort(key=lambda x: x[0])
            self._edit_order_dirty = False
        all_edits = self._edits_in_order

        # Latest replay-window end per buffer row, per attribute (float64 so
        # timestamps round-trip exactly).
        #
        # Grown in place rather than cloned. This runs on every batch of a
        # render, and cloning the checkpoint allocated one float64 buffer per
        # attribute sized by that attribute's *total* row count every time --
        # 7.2 MB a batch on the reference scene across 9 attributes, and O(n^2)
        # over a render, since both the row count and the batch count grow with
        # the scene. Capacity doubles, so growth is amortized O(1) per row
        # added and a steady-state batch allocates nothing at all.
        #
        # Mutating the checkpoint in place is safe because the update is a
        # monotone max-assign: re-running a group over rows that already hold
        # its result recomputes the same end, so a partially-applied suffix is
        # simply re-applied. What it is *not* safe against is
        # preserving_authoring_state's rollback, which snapshots this dict --
        # that snapshot now copies (see there), moving one O(N) copy from every
        # batch to once per render.
        row_ends = {}
        capacity = self._row_ends_capacity
        for attr, timeline in self.attr_to_timeline.items():
            pointer = timeline.pointer
            previous = self._resolved_row_ends.get(attr)
            used = 0 if previous is None else previous.shape[0]
            rows = capacity.get(attr)
            if rows is None:
                # No backing store: first resolve for this attribute, or a
                # rollback dropped it and left the checkpoint values behind.
                rows = torch.full(
                    (max(pointer, used, 1),), -math.inf, dtype=torch.float64
                )
                if used:
                    rows[:used] = previous
            elif rows.shape[0] < pointer:
                grown = torch.full(
                    (max(pointer, rows.shape[0] * 2),), -math.inf, dtype=torch.float64
                )
                grown[:used] = rows[:used]
                rows = grown
            if used < pointer:
                rows[used:pointer] = -math.inf
            capacity[attr] = rows
            row_ends[attr] = rows[:pointer]

        i = min(self._resolved_prefix_count, len(all_edits))
        # Everything past the resolved prefix is about to be resolved again.
        replays = self._plain_write_replays
        while replays and replays[-1][0] > self._resolved_prefix_seq:
            replays.pop()
        self._plain_write_window_cache = None
        overtaken = []
        while i < len(all_edits):
            # Edits recorded by one function application are consecutive in
            # execution order; group them so they share one window.
            event = all_edits[i][2].event
            j = i + 1
            while (
                event is not None
                and j < len(all_edits)
                and all_edits[j][2].event is event
            ):
                j += 1
            group = all_edits[i:j]

            end = max(e.time.end for _, _, e in group)
            for _, attr, e in group:
                rows = e.indexes.view(-1)
                if rows.numel():
                    end = max(end, row_ends[attr][rows].max().item())
            if event is not None:
                for attr, rows in event.reads:
                    end = max(end, row_ends[attr][rows].max().item())
            for _, attr, e in group:
                e.replay_end = end
                row_ends[attr][e.indexes.view(-1)] = end
            if event is None:
                # A plain write (no function to re-execute) landing inside an
                # earlier animation of its rows: the base search holds those
                # rows at that animation's pre-values until the window closes,
                # and its replay writes over them, so the write has to be
                # re-applied on top -- or it only shows once the animation ends.
                for position, (seq, attr, e) in enumerate(group, i):
                    e.replay_value = None
                    if end > e.time.end and e.indexes.numel():
                        overtaken.append((position, attr, e))
                        replays.append((seq, attr, e))
            if event is not None:
                event.replay_end = end
                slot = getattr(event, "_window_slot", None)
                if slot is None:
                    # Predates _window_slot (or was built outside add()): fall
                    # back to invalidating everything rather than guessing.
                    touched_slot = 0
                elif touched_slot is None or slot < touched_slot:
                    touched_slot = slot
            i = j
        self._take_plain_write_values(overtaken)

        self.function_timeline.invalidate_window_cache(touched_slot)
        self._resolved_prefix_count = len(all_edits)
        self._resolved_prefix_seq = all_edits[-1][0] if all_edits else -1
        self._resolved_row_ends = row_ends

    def _take_plain_write_values(self, writes):
        """Set ``replay_value``, ``[1, R, D]``, on each of ``writes``.

        ``writes`` are ``(position, attr, edit)``, by position in the execution
        order. An edit stores only what its rows held before it. What it left
        behind is what the next edit of each row found there -- that edit's
        pre-values -- or, for a row nothing wrote afterwards, the row's
        authoring state. So one walk back from the end of the recording, holding
        what each row's next edit found in it, answers for all of the writes;
        looking ahead from each in turn made a resolve quadratic in how many
        rows are written once each while an animation of them runs (4 s for 800
        glyphs recolored one by one).
        """
        if not writes:
            return
        by_attr = {}
        for _, attr, edit in writes:
            by_attr.setdefault(attr, []).append(edit.indexes.view(-1))
        # Per attribute: where each buffer row's value is held (-1 for a row
        # none of the writes touch), and the values.
        held = {}
        for attr, indexes in by_attr.items():
            state = self.attr_to_timeline[attr].current_state
            rows = torch.unique(torch.cat(indexes).to(torch.long))
            slots = torch.full((state.shape[1],), -1, device=rows.device)
            slots[rows] = torch.arange(rows.numel(), device=rows.device)
            held[attr] = slots, state[0, rows.to(state.device)].clone()

        edits = self._edits_in_order
        pending = {id(edit) for _, _, edit in writes}
        first = writes[0][0]
        end = len(edits)
        while end > first:
            # A migrated edit shares the seq of the one it was split from:
            # neither comes after the other, and the first listed is found first.
            start = end - 1
            while start > first and edits[start - 1][0] == edits[start][0]:
                start -= 1
            for _, attr, edit in edits[start:end]:
                if id(edit) in pending:
                    slots, values = held[attr]
                    rows = slots[edit.indexes.view(-1).to(slots.device, torch.long)]
                    edit.replay_value = values[rows.to(values.device)].unsqueeze(0)
            for _, attr, edit in reversed(edits[start:end]):
                if attr not in held or edit.indexes.numel() == 0:
                    continue
                slots, values = held[attr]
                rows = slots[edit.indexes.view(-1).to(slots.device, torch.long)]
                found = edit.values.reshape(-1, values.shape[-1])
                kept = (rows >= 0).nonzero().view(-1)
                if kept.numel() < rows.numel():
                    if kept.numel() == 0:
                        continue
                    rows, found = rows[kept], found[kept.to(found.device)]
                values[rows.to(values.device)] = found.to(values)
            end = start

    def _plain_writes_for_times(self, times):
        """The plain writes (:attr:`EditRecord.replay_value`) active at ``times``.

        Each is ``(seq, attr, edit, frame_inds)``: the frames from the edit's
        own end to its extended replay end, where it has to be re-applied.
        """
        replays = self._plain_write_replays
        if not replays:
            return []
        cache = self._plain_write_window_cache
        if cache is None or cache[0] != len(replays):
            starts = torch.tensor(
                [float(e.time.end) for _, _, e in replays], dtype=torch.float64
            )
            ends = torch.tensor(
                [e.replay_end for _, _, e in replays], dtype=torch.float64
            )
            cache = self._plain_write_window_cache = (len(replays), starts, ends)
        _, starts, ends = cache
        t = times.detach().to(device="cpu", dtype=torch.float64).view(1, -1)
        # Compared in the frame times' own precision, as a function window is.
        starts = starts.to(times.dtype).to(torch.float64).view(-1, 1)
        ends = ends.to(times.dtype).to(torch.float64).view(-1, 1)
        active = (starts <= t) & (t < ends)
        out = []
        for k in active.any(1).nonzero().view(-1).tolist():
            seq, attr, edit = replays[k]
            frames = active[k].nonzero().to(times.device)
            out.append((seq, attr, edit, frames))
        return out

    @contextlib.contextmanager
    def preserving_authoring_state(self, preserve_replay_resolution=True):
        """Render frames without leaving derived state on the timeline.

        Materializing frames resolves replay windows
        (:meth:`_resolve_replay_windows`), which freezes every edit's and
        event's context-rescaled end time into a plain ``replay_end`` float.
        That is correct once authoring is finished, but a render started from
        *inside* an unfinished context bakes in timestamps the enclosing
        contexts have not rescaled yet (a ``runtime`` rescales its block
        retroactively, on exit). Nothing invalidates those floats afterwards --
        only recording a new edit does -- so the stale, too-early ends survive
        into the next render, where :meth:`AttributeTimeline.prepare_for_queries`
        uses them verbatim as edit timestamps and the affected animations stop
        advancing early.

        Every render that leaves the Scene re-renderable wraps itself in this:
        :meth:`~algan.scene.Scene.save_frame`,
        :meth:`~algan.scene.Scene.show_frame`, and
        :meth:`~algan.scene.Scene.save_video` with ``reset=False``. The frames
        come out of the timeline as it stands, and the Scene carries nothing
        away from the render, so authoring can continue and render again --
        including from inside a block that has not finished yet. Lifespans
        created for the transient mobs a render builds are dropped for the same
        reason.
        """
        resolved = self._replay_windows_resolved
        edit_windows = []
        event_windows = []
        prefix_state = None
        if preserve_replay_resolution:
            edit_windows = [
                (edit, edit.replay_end)
                for timeline in self.attr_to_timeline.values()
                for edit in timeline.edits
            ]
            event_windows = [
                (event, event.replay_end)
                for event in self.function_timeline.function_applications
            ]
            prefix_state = (
                self._resolved_prefix_count,
                self._resolved_prefix_seq,
                # Copied, not aliased: _resolve_replay_windows grows this
                # checkpoint in place across the render's batches, so keeping
                # the dict alone would hand back views the render has since
                # overwritten. This is the one O(rows) copy that pays for
                # dropping the per-batch one -- once per render, not per batch.
                {attr: rows.clone() for attr, rows in self._resolved_row_ends.items()},
            )
        known_mob_ids = frozenset(self.mob_id_to_lifespan)
        try:
            yield self
        finally:
            if preserve_replay_resolution:
                for edit, replay_end in edit_windows:
                    edit.replay_end = replay_end
                for event, replay_end in event_windows:
                    event.replay_end = replay_end
                self._replay_windows_resolved = resolved
                (
                    self._resolved_prefix_count,
                    self._resolved_prefix_seq,
                    self._resolved_row_ends,
                ) = prefix_state
                # Plain writes the render resolved past the restored prefix go
                # with it; the next resolve re-derives them.
                replays = self._plain_write_replays
                while replays and replays[-1][0] > self._resolved_prefix_seq:
                    replays.pop()
                self._plain_write_window_cache = None
                # The restored checkpoint is a set of standalone copies, not
                # views into the backing store the render just mutated, so that
                # store has to go with it. The next resolve rebuilds it from
                # these values.
                self._row_ends_capacity = {}
                # Prepared edit dictionaries and CSR indexes embed the
                # transient replay_end values resolved by this render.  They
                # must not survive after those values are rolled back; the
                # next render will rebuild them from the final rescaled times.
                for timeline in self.attr_to_timeline.values():
                    timeline.invalidate_prepared_queries()
                # Any edit or event recorded during the render (there should
                # be none) is outside the snapshot, so drop cached windows
                # rather than trust them.
                self.function_timeline.invalidate_window_cache()
            # The segment-window caches live for one render: each post-state
            # entry is a whole texture image, and nothing else drops them, so
            # every animated texture edit a render described kept its image
            # for the Scene's life.
            self._segment_post_cache = {}
            self._segment_edit_cache = {}
            for mob_id in [
                mob_id
                for mob_id in self.mob_id_to_lifespan
                if mob_id not in known_mob_ids
            ]:
                del self.mob_id_to_lifespan[mob_id]

    @staticmethod
    def _collect_mob_ids(values):
        """Collect mob ids reachable from roots/event arguments.

        Only ordinary Python containers are traversed; tensors and arbitrary
        iterables are deliberately treated as leaves. This keeps dependency
        discovery cheap even when an animated argument contains large data.
        """
        mob_ids = set()
        seen = set()
        stack = list(values)
        while stack:
            value = stack.pop()
            oid = id(value)
            if oid in seen:
                continue
            seen.add(oid)
            if hasattr(value, "lifespan") and hasattr(value, "id"):
                mob_ids.add(value.id)
                children = getattr(value, "children", None)
                if children is not None:
                    stack.extend(children)
                else:
                    get_descendants = getattr(value, "get_descendants", None)
                    if get_descendants is None:
                        continue
                    with contextlib.suppress(AttributeError, TypeError):
                        stack.extend(get_descendants(include_self=False))
                continue
            if isinstance(value, dict):
                stack.extend(value.values())
            elif isinstance(value, (list, tuple, set, frozenset)):
                stack.extend(value)
        return mob_ids

    def _active_mob_ids(self, active_mobs, functions, updaters):
        """Resolve a conservative working set for one frame window.

        Built-in animation dependencies come from their caller and arguments.
        Updaters additionally retain the Mob reads/writes observed by their
        dependency trace, including dependencies discovered lazily in a
        time-dependent branch.
        """
        if active_mobs is None:
            return None
        custom_entry_points = {"animate_function", "animate_function_of_time"}
        for event in functions:
            fn = event.function
            if getattr(fn, "__name__", "") in custom_entry_points or not getattr(
                fn, "__module__", ""
            ).startswith("algan."):
                return None
        roots = list(active_mobs)
        for event in functions:
            roots.extend((event.caller, event.kwargs, event.animated_args))
        mob_ids = self._collect_mob_ids(roots)
        for event in updaters:
            mob_ids.update(event.dependency_mob_ids)
        return mob_ids

    def enable_segment_windows(self, attr_name):
        """Opt ``attr_name`` into segment-window description.

        Called by the attribute's owner (``Surface.color_texture``'s setter)
        because eligibility is a property of how the attribute is consumed:
        the primitive build must know how to sample endpoint states, which
        only the texture path does. Idempotent.
        """
        self._segment_window_attrs.add(attr_name)

    def _unbounded_texture_memory_per_timestep(self, start, end):
        """Dense texture scratch when callbacks defeat actor working sets.

        The render loop normally prices live actors. A custom callback can
        read any mob, including a despawned panel, so its window materializes
        every allocated texture row. Price that fallback before allocating it.
        Return animation-device and render-device bytes per frame, including
        the base state and two assignment-replay temporaries.
        """
        if not self._segment_window_attrs:
            return 0, 0
        self._resolve_replay_windows()
        functions = []
        if self.function_timeline.function_applications:
            starts, ends, _ = self.function_timeline._windows()
            # Interval overlap, not just evaluation at the two endpoints: a
            # callback can begin and finish entirely inside the requested span.
            indices = ((starts < end) & (ends > start)).nonzero().view(-1)
            functions = [
                self.function_timeline.function_applications[i]
                for i in indices.tolist()
            ]
        if (
            not _opt_disabled("compactstate")
            and self._active_mob_ids([], functions, []) is not None
        ):
            return 0, 0
        animation_bytes = render_bytes = 0
        for attr in self._segment_window_attrs:
            timeline = self.attr_to_timeline.get(attr)
            if timeline is None:
                continue
            state = timeline.current_state
            cost = 3 * timeline.pointer * state.shape[-1] * state.element_size()
            if timeline.materialize_device is None:
                animation_bytes += cost
            else:
                render_bytes += cost
        return animation_bytes, render_bytes

    def dense_window_changes(self, attr_name, mob_id, times):
        """Whether ``mob_id``'s rows of ``attr_name`` will be materialized
        over ``times`` as one image per frame *and* change inside the window.

        Asked by the batch sizer, of a window it has not fetched yet. A
        Surface prices its color texture off its previous primitive build
        (``Surface._texture_window_collapsed`` / ``_texture_window_lerp``): a
        window that build found constant, or described as segments, costs one
        image a batch rather than five a frame. That says nothing about the
        next window. The first window of a cross-fade this gate declines (an
        updater depends on the Mob, say) is dense and animated, so nothing
        downstream collapses it: priced as the still window before it, it was
        sized two or three times too long, and its per-frame texels, their
        decode, their mips and the merge's copy of all of them overran the
        device. A card under WDDM does not fail there, it pages into shared
        system memory, and each such batch took tens of seconds instead of a
        fraction of one.

        True only where the recording proves both halves: the window is not
        described (the gate itself, run as a probe on the frame times the
        fetch will materialize), and something recorded writes the rows while
        it lasts -- a function application active in it, or an edit that lands
        between its first and last frame. Anything else answers False and
        leaves the previous build's price alone, updater writes included:
        what an updater will write is not in the recording, and the build's
        own equality probe is what prices those, one batch late as before.
        """
        tl = self.attr_to_timeline.get(attr_name)
        if tl is None or attr_name not in self._segment_window_attrs:
            return False
        rows = tl.mob_id_to_inds.get(mob_id)
        if rows is None or times.numel() == 0:
            return False
        rows = rows.view(-1)
        self._resolve_replay_windows()
        functions = self.function_timeline.get_functions_for_times(times)
        first, last = float(times.min()), float(times.max())
        changes = any(
            edit_attr == attr_name and bool(torch.isin(e_inds.view(-1), rows).any())
            for fev in functions
            for edit_attr, _mid, _rec, e_inds in fev.recorded_edits
        )
        if not changes:
            # An edit whose step lands strictly after the first frame and no
            # later than the last one: the window holds both of its states.
            # Scanned latest first, since the log is in execution order and a
            # render walks forward through it; an edit of other rows is one
            # tensor comparison.
            for ed in reversed(tl.edits):
                end = float(ed.time.end)
                if first < end <= last and bool(
                    torch.isin(ed.indexes.view(-1), rows).any()
                ):
                    changes = True
                    break
        if not changes:
            return False
        if tl.record_end_points or bool((times[1:] < times[:-1]).any()):
            return True
        from algan.rendering.raytracing import settings as rt_settings

        if not rt_settings.texture_time_lerp_active():
            return True
        updaters = self.function_timeline.get_updaters_for_times(times)
        if self._active_mob_ids([], functions, updaters) is None:
            return True
        return (
            self._describe_one_segment_window(
                attr_name, tl, mob_id, times, functions, updaters, probe=True
            )
            is None
        )

    def segment_window_for(self, attr_name, mob_id):
        """The current batch's :class:`SegmentWindow` for one mob's rows of
        ``attr_name``, or None when the window was materialized densely.
        Valid between one :meth:`set_state_to_times` and the next.
        """
        per_mob = self._segment_windows.get(attr_name)
        return None if per_mob is None else per_mob.get(mob_id)

    def _describe_segment_windows(self, times, functions, updaters, active_mob_ids):
        """Describe opted-in attributes' windows as segments where possible.

        Populates ``self._segment_windows`` and returns ``(exclude_rows,
        claimed_event_ids)``: the rows each attribute must NOT materialize,
        and the ``id()`` of every function application whose replay the
        descriptions fully account for (each writes exactly one described
        row set, so skipping its re-execution is what removes the per-frame
        lerp-and-write pass).

        The gate is deliberately conservative -- any condition it cannot
        prove falls back to the dense path, which is the behaviour every
        other attribute keeps:

        - ``active_mob_ids`` must be known (a custom animated function makes
          the working set unknowable, and materialization goes full-width);
        - the window's times must be ascending (render batches always are);
        - every event active in the window that touches the rows must be a
          plain recorded assignment: its undecorated function is marked
          ``_algan_replay_is_plain_lerp`` (``Mob._apply_change``), it
          recorded exactly one edit covering exactly these rows, its
          interpolation runs the default 0 -> 1 with no scope and no
          recursion, and its replay window was not extended by an
          overlapping earlier edit;
        - the rows' edits must not overlap in time (overlap replays a chain
          of writes that is not a single lerp);
        - no active updater depends on the mob (an updater may read or
          overwrite the rows mid-window; the dense buffer is what makes
          that well-defined).
        """
        self._segment_windows = {}
        if not self._segment_window_attrs or active_mob_ids is None:
            return {}, frozenset()
        if times.numel() == 0 or bool((times[1:] < times[:-1]).any()):
            return {}, frozenset()
        from algan.rendering.raytracing import settings as rt_settings

        if not rt_settings.texture_time_lerp_active():
            return {}, frozenset()
        exclude = {}
        claimed = set()
        for attr in self._segment_window_attrs:
            tl = self.attr_to_timeline.get(attr)
            if tl is None or tl.record_end_points:
                continue
            for mob_id in tl.mob_id_to_inds.keys() & active_mob_ids:
                described = self._describe_one_segment_window(
                    attr, tl, mob_id, times, functions, updaters
                )
                if described is None:
                    continue
                seg, events = described
                self._segment_windows.setdefault(attr, {})[mob_id] = seg
                claimed.update(id(e) for e in events)
                exclude.setdefault(attr, []).append(seg.rows)
        return (
            {a: torch.unique(torch.cat(r)) for a, r in exclude.items()},
            frozenset(claimed),
        )

    @staticmethod
    def _plain_lerp_event(fev, attr, row):
        """Whether one active function application is a plain assignment of
        ``row`` of ``attr`` -- i.e. its replay writes exactly
        ``pre + change * a`` there and nothing anywhere else. See
        :meth:`_describe_segment_windows` for the conditions.
        """
        if not getattr(fev.function, "_algan_replay_is_plain_lerp", False):
            return False
        if len(fev.recorded_edits) != 1:
            return False
        edit_attr, _mid, _rec, e_inds = fev.recorded_edits[0]
        flat = e_inds.view(-1)
        if edit_attr != attr or flat.numel() != 1 or int(flat[0]) != row:
            return False
        kwargs = fev.kwargs or {}
        if kwargs.get("scope") is not None:
            return False
        # recursive replay re-distributes the change over the subtree; only
        # the non-recursive write is the recorded lerp verbatim.
        if kwargs.get("recursive", True) is not False:
            return False
        if TIME_PARAMETER_NAME in kwargs:
            return False
        interp = kwargs.get("interpolation")
        if not (
            torch.is_tensor(interp) and interp.numel() == 1 and float(interp) == 1.0
        ):
            return False
        initial = fev.animated_args or {}
        if set(initial) != {"interpolation"} or float(initial["interpolation"]) != 0.0:
            return False
        if fev.easing is None or not torch.is_tensor(kwargs.get("change")):
            return False
        start, end = fev.time.start, fev.time.end
        if not end > start:
            return False
        # An extended replay window means an earlier-executed edit overlaps
        # this one on shared rows; the rebuilt chain of states is not a lerp.
        return not _replay_window_end(fev) > end

    def _segment_post_value(self, ed):
        """The value ``ed``'s recorded assignment interpolates towards, flat.

        The authored target when the recording site stamped it
        (:attr:`EditRecord.authored_target` -- exact, so u8 provenance
        survives); otherwise recomputed exactly as authoring computed the
        stored state -- the edit's pre-modification snapshot plus the
        event's recorded ``change`` (the recorded ``interpolation``
        multiplier is exactly 1.0 by the gate, and ``x * 1.0`` is bitwise
        ``x``). Either way this endpoint is only ever sampled through an
        interpolation weight (constant frames read the STORED states), so
        the two differ inside the description's qualified tolerance. Cached
        per edit, since the same animation spans every batch of its
        runtime.
        """
        cached = self._segment_post_cache.get(id(ed))
        if cached is None:
            target = ed.authored_target
            if target is not None:
                cached = target.reshape(-1)
            else:
                cached = (ed.values + ed.event.kwargs["change"]).reshape(-1)
            self._segment_post_cache[id(ed)] = cached
        return cached

    def _describe_one_segment_window(
        self, attr, tl, mob_id, times, functions, updaters, *, probe=False
    ):
        """One (attribute, mob) description; ``(SegmentWindow, claimed
        events)`` or None. See :meth:`_describe_segment_windows`.

        ``probe`` runs the gate alone: it answers ``True`` where a description
        would be returned and builds none of it (no endpoint image is read or
        stacked), so the batch sizer can ask what a window it has not
        materialized yet will turn out to be
        (:meth:`dense_window_changes`).
        """
        rows = tl.mob_id_to_inds.get(mob_id)
        if rows is None:
            return None
        rows = rows.view(-1)
        # One row is a whole image for the attributes that opt in; the
        # endpoint-sampling consumer is built for exactly that shape.
        if rows.numel() != 1:
            return None
        for updater in updaters:
            if mob_id in updater.dependency_mob_ids:
                return None
        row = int(rows[0])

        # The mob's edits, in execution order. The log only grows during a
        # render (and any growth re-runs this), so the filtered list is
        # cached against its length.
        cache_key = (attr, mob_id)
        cached = self._segment_edit_cache.get(cache_key)
        if cached is not None and cached[0] == len(tl.edits):
            mob_edits = cached[1]
        else:
            mob_edits = []
            for ed in tl.edits:
                flat = ed.indexes.view(-1)
                if not bool((flat == row).any()):
                    continue
                if flat.numel() != 1:
                    # A write covering this row among others has replay
                    # semantics the per-row description cannot express.
                    self._segment_edit_cache[cache_key] = (len(tl.edits), None)
                    return None
                mob_edits.append(ed)
            self._segment_edit_cache[cache_key] = (len(tl.edits), mob_edits)
        if mob_edits is None:
            return None

        relevant = []
        for fev in functions:
            touches = any(
                edit_attr == attr and bool((e_inds.view(-1) == row).any())
                for edit_attr, _mid, _rec, e_inds in fev.recorded_edits
            )
            if not touches:
                continue
            if not self._plain_lerp_event(fev, attr, row):
                return None
            relevant.append(fev)

        # Per-edit spans, validated non-overlapping. An edit whose event is
        # not active at any frame contributes only its completed step, which
        # lands at the edit's end -- exactly an instant edit.
        spans = []
        prev_end = -math.inf
        for ed in mob_edits:
            own_end = float(ed.time.end)
            resolved = ed.replay_end if ed.replay_end is not None else own_end
            if resolved > own_end:
                return None
            ev = ed.event
            if ev is not None and any(ev is r for r in relevant):
                start = float(ev.time.start)
            else:
                ev = None
                start = own_end
            if start < prev_end:
                return None
            prev_end = max(prev_end, own_end)
            spans.append((start, own_end, ed, ev))

        # The dense base search compares frame times against float32 edit
        # ends while replay activity compares against the python-float ends,
        # so a frame landing exactly on a downward-rounded float32 end sits
        # in different regimes for the two. Decline that (measure-zero)
        # boundary rather than describe it.
        ends32 = torch.tensor([s[1] for s in spans], dtype=times.dtype)
        for (_, own_end, _, _), end32 in zip(spans, ends32.tolist()):
            if end32 < own_end and bool((times == end32).any()):
                return None

        pos = torch.searchsorted(ends32, times, right=True)
        T = times.numel()
        index0 = torch.zeros(T, dtype=torch.int64)
        index1 = torch.zeros(T, dtype=torch.int64)
        weights = torch.zeros(T, dtype=times.dtype)
        emitted = {}
        tensors = []
        key_parts = []

        def emit(key, build):
            slot = emitted.get(key)
            if slot is None:
                slot = len(tensors)
                emitted[key] = slot
                tensors.append(None if probe else build())
                key_parts.append(key)
            return slot

        claimed = []
        for i, (start, own_end, ed, ev) in enumerate(spans):
            sel = pos == i
            if not bool(sel.any()):
                continue
            pre_slot = emit(("pre", id(ed)), lambda ed=ed: ed.values.reshape(-1))
            outside = sel
            if ev is not None:
                in_span = sel & (start <= times) & (times < own_end)
                if bool(in_span.any()):
                    post_slot = emit(
                        ("post", id(ed)), lambda ed=ed: self._segment_post_value(ed)
                    )
                    # The exact expression the dense replay evaluates for this
                    # event (set_state_to_times), on the same tensors with the
                    # same shapes -- torch CPU kernels round differently for
                    # different shapes, so bit-parity of the weights requires
                    # bit-parity of the computation.
                    elapsed = times[in_span] - start
                    a = (elapsed / (own_end - start + 1e-6)).view(-1, 1, 1)
                    if self.replay_frame_by_frame:
                        # As the dense replay then evaluates it: per frame.
                        a = torch.cat([ev.easing(frame) for frame in a.split(1)])
                    else:
                        a = ev.easing(a)
                    index0[in_span] = pre_slot
                    index1[in_span] = post_slot
                    weights[in_span] = a.view(-1).to(weights.dtype)
                    claimed.append(ev)
                    outside = sel & ~in_span
            if bool(outside.any()):
                index0[outside] = pre_slot
                index1[outside] = pre_slot
        tail_sel = pos == len(spans)
        cacheable = True
        if bool(tail_sel.any()):
            # Past the last edit the dense base is the final-state sentinel.
            # Read from the mutable current state, so the stack must not be
            # reused across renders (cache_key None says so).
            cacheable = False
            tail_slot = emit(
                ("tail",), lambda: tl.current_state[0, row].reshape(-1).clone()
            )
            index0[tail_sel] = tail_slot
            index1[tail_sel] = tail_slot

        # An event active in the window whose frames all classified elsewhere
        # cannot be skipped safely; with the span/pos consistency above this
        # does not happen, but verify rather than assume.
        if len(claimed) != len(relevant):
            return None

        if len(tensors) > max(2, T // 2) + 1:
            # More endpoint images than half the window's frames: the dense
            # path is no bigger, so keep its exactness.
            return None
        if probe:
            return True

        endpoints = torch.stack(tensors)
        seg = SegmentWindow(
            rows,
            endpoints,
            index0,
            index1,
            weights,
            tuple(key_parts) if cacheable else None,
        )
        return seg, claimed

    def set_state_to_times(self, times, active_mobs=None):
        """Materialize animated state at ``times``.

        ``active_mobs`` is the render window's conservative actor working set.
        When supplied, built-in animations query only rows reachable from that
        set while keeping the full global-row buffer layout used by replay.
        Omitting it preserves the original all-row behavior for public callers.

        Replay runs inside a non-recording context, because it calls each
        recorded function's *undecorated* body: the ``record_funcs=False`` wrap
        that ``animated_function`` normally applies is absent, so a recorded
        function whose body calls another animated function
        (``Cylinder.set_start_point`` -> ``_move_between_points`` ->
        ``move_to``) would record a **new** event on every replay -- growing the
        timeline without bound as batches are prepared, and re-resolving replay
        windows every time. A render never saw this because its batch loop runs
        inside the same context (:meth:`~algan.render_loop.RenderLoopMixin
        ._batch_prep_context`); doing it here means every caller is safe,
        including the benchmarks and probes that drive prep directly.

        The context matches the render's exactly, so entering it inside a
        render is inert -- the values are already set and inherited.
        """
        # Deferred: animation_contexts imports TimelineSpan from this module.
        from algan.animation_timeline.animation_contexts import Off

        manager = None
        for mob in active_mobs or ():
            manager = getattr(mob, "animation_manager", None)
            if manager is not None:
                break
        if manager is None and self._traced_paths:
            manager = next(iter(self._traced_paths.values())).animation_manager
        replay_context = Off(
            record_attr_modifications=False,
            record_funcs=False,
            priority_level=math.inf,
            animation_manager=manager,
        )
        try:
            with replay_context:
                self._prepare_traced_paths(times, active_mobs)
                return self._replay_state_to_times(times, active_mobs)
        finally:
            # Entered outside a render or another replay, the context is
            # linked into the authoring tree like any block, and stays there:
            # one more child of the current context per call, for the Scene's
            # life. It recorded nothing and takes no time, so nothing rescales
            # through it; unlink it.
            replay_context._unlink_from_parent()

    def _prepare_traced_paths(self, times, active_mobs):
        if (
            not self._traced_paths
            or self._sampling_traced_paths
            or self._active_updater_write_capture is not None
        ):
            return
        active_ids = None if active_mobs is None else self._collect_mob_ids(active_mobs)
        self._sampling_traced_paths = True
        try:
            for trail in list(self._traced_paths.values()):
                trail._trace_points = None
                if active_ids is not None and trail.id not in active_ids:
                    continue
                sample_times = trail._sample_times(times)
                if sample_times is None:
                    continue
                unique_times, inverse = torch.unique(
                    sample_times, sorted=True, return_inverse=True
                )
                chunks = []
                # Never materialize more historical frames than this render's
                # own window can afford, or more than 32 at once. Wide textures
                # otherwise turn a long trace's history into an unbounded batch.
                for chunk, replacements in self._trace_sample_windows(
                    unique_times, max(1, min(32, times.numel()))
                ):
                    self._replay_state_to_times(chunk)
                    # Point callables can close over Mobs, hold bound methods,
                    # or navigate a Group. Present the historical incarnation
                    # through those same Python references while reading them.
                    # Updaters have already run with their own historical views.
                    with self._presenting_history(replacements):
                        chunks.append(trail._point_source.points(chunk.numel()))
                points = torch.cat(chunks)
                trail._trace_points = points[inverse.to(points.device)]
        except BaseException:
            self.clear_buffers()
            raise
        finally:
            self._sampling_traced_paths = False

    @contextlib.contextmanager
    def _presenting_history(self, replacements):
        """Have each ``(original, clone)``'s original be its historical clone
        for the duration, for code that holds a reference to the original.
        """
        if not replacements:
            yield
            return
        saved = [(original, original.__dict__) for original, _ in replacements]
        views = [(original, clone, clone.__dict__) for original, clone in replacements]
        classes = []
        # A successor has other parts than what it replaced, so lists of a
        # Group's descendants made with one do not hold for the other.
        successors = [
            original
            for original, clone in replacements
            if (original.id, clone.id) in self._updater_successors
        ]
        try:
            for original, clone, historical in views:
                object.__setattr__(original, "__dict__", historical)
                if type(original) is not type(clone):
                    own_class = type(original)
                    # Refused between classes of different __slots__, which no
                    # Mob has; the attributes alone are then the best there is.
                    with contextlib.suppress(TypeError):
                        object.__setattr__(original, "__class__", type(clone))
                        classes.append((original, own_class))
            for original in successors:
                bump_hierarchy_version(original)
            yield
        finally:
            for original, own_class in classes:
                object.__setattr__(original, "__class__", own_class)
            for original, current in saved:
                object.__setattr__(original, "__dict__", current)
            for original in successors:
                bump_hierarchy_version(original)

    def _trace_sample_windows(self, times, batch_size):
        # detach_history (including become) moves old rows to hidden clones.
        # Partition at those boundaries so a callback sees one consistent Mob
        # topology throughout each batch. Resolve lazily: enclosing contexts
        # can still rescale these lifespans after an authoring-time preview.
        histories = [
            (original, clone, clone.lifespan.start(), clone.lifespan.end())
            for entries in self._updater_history_clones.values()
            for original, clone in entries
        ]
        boundaries = sorted(
            {time for _, _, start, end in histories for time in (start, end)}
        )
        cuts = {0, times.numel()}
        if boundaries:
            # A context boundary may lie just past a float32 sample. Rounding
            # it down first would put that sample and the next one in the
            # same window even though they use different incarnations.
            cuts.update(
                torch.searchsorted(
                    times.detach().to(device="cpu", dtype=torch.float64),
                    torch.tensor(boundaries, device="cpu", dtype=torch.float64),
                ).tolist()
            )
        cuts = sorted(cuts)
        for first, last in zip(cuts, cuts[1:]):
            time = float(times[first])
            replacements = [
                (original, clone)
                for original, clone, start, end in histories
                if start <= time < end
            ]
            for chunk in times[first:last].split(batch_size):
                yield chunk, replacements

    def is_running_updater(self) -> bool:
        """Whether an updater is running now: applied as it is added, or replayed."""
        return self._active_updater_trace is not None

    def is_replaying(self) -> bool:
        """Whether frames are currently being materialized from the timeline.

        True inside :meth:`set_state_to_times`, which re-executes recorded
        animations and updaters to rebuild the state of a batch of frames.
        Authoring is over by then, so anything an updater does here must not
        change the Scene: see :meth:`_discard_replay_born_mobs`.
        """
        return self._replay_depth > 0

    def replay_frames(self) -> list[int]:
        """The frames the replay is writing at the moment, as batch indices.

        Inside an updater these are the frames of the batch it was called for,
        in order. Empty when nothing is being replayed.
        """
        times = self._materialization_times
        timeline = next(iter(self.attr_to_timeline.values()), None)
        if self._replay_depth == 0 or times is None or timeline is None:
            return []
        selector = timeline.active_time_inds
        if isinstance(selector, slice):
            return list(range(*selector.indices(len(times))))
        return [int(index) for index in selector.reshape(-1).tolist()]

    @contextlib.contextmanager
    def replaying_one_frame(self, frame: int):
        """Narrow every attribute's reads and writes to one frame of the replay.

        For work that can only be done for one pose at a time, such as asking
        the Manim object behind a compatibility Mob where a coordinate lands.
        ``frame`` is one of :meth:`replay_frames`.
        """
        timelines = list(self.attr_to_timeline.values())
        selectors = [timeline.active_time_inds for timeline in timelines]
        for timeline in timelines:
            timeline.set_active_time_inds(slice(frame, frame + 1))
        try:
            yield
        finally:
            for timeline, selector in zip(timelines, selectors):
                timeline.set_active_time_inds(selector)

    def note_replay_born_mob(self, mob_id):
        """Mark ``mob_id`` as a Mob that a replayed updater has just built."""
        if self._replay_depth > 0:
            self._replay_born_mob_ids.add(mob_id)

    def is_replayed_over(self, mob):
        """Whether frames are being replayed onto ``mob`` as the script left it.

        False outside a replay, and for a Mob the replay itself built, which can
        still be given any shape: nothing on screen depends on it.
        """
        return self._replay_depth > 0 and mob.id not in self._replay_born_mob_ids

    def refuse_new_parts(self, mob, count):
        """Raise if ``mob`` would be given ``count`` more parts during a replay.

        The batch's list of what to draw was made before the updater ran, so the
        parts would not be drawn, and their rows go when the replay ends while
        ``mob`` keeps them as children: the next batch then failed on a part
        that "owns no rows".
        """
        if self.is_replayed_over(mob):
            parts = "part" if count == 1 else "parts"
            raise _reshaped_during_render(
                mob,
                f"which needs {count} more {parts} than it has. The number of parts",
                "It can have parts to spare, though: spawn it with the most it "
                "will need, and the updater can turn it into something with fewer.",
            )

    def _discard_replay_born_mobs(self):
        """Release the rows of Mobs an updater built during this replay.

        An updater runs once per frame of every batch, so a Mob it constructs
        would otherwise claim a fresh block of timeline rows on every frame of
        the render and never give them back. These Mobs are also invisible to
        the render: the batch's primitives were built from the mobs the Scene
        had when the batch began, and nothing re-reads the actor list mid-batch.
        Dropping them keeps a render non-mutating, which is what lets
        ``save_video`` be called twice and get the same video.
        """
        born, self._replay_born_mob_ids = self._replay_born_mob_ids, set()
        if not born:
            return
        for timeline in self.attr_to_timeline.values():
            timeline.discard_mobs(born)
        bump_structure_version()

    def _replay_state_to_times(self, times, active_mobs=None):
        """:meth:`set_state_to_times`' body, run under its non-recording context."""
        self._replay_depth += 1
        if self._replay_depth == 1:
            for timeline in self.attr_to_timeline.values():
                timeline.begin_replay_scope()
        try:
            return self._replay_state_to_times_inner(times, active_mobs)
        except BaseException:
            # Leave the timeline in authoring state: a half-finished batch
            # would otherwise keep its times and batched buffers, and later
            # authoring would record against them.
            self._materialization_times = None
            self._materialized_mob_ids = None
            self.clear_buffers()
            raise
        finally:
            self._replay_depth -= 1
            if self._replay_depth == 0:
                self._discard_replay_born_mobs()
                for timeline in self.attr_to_timeline.values():
                    timeline.end_replay_scope()

    def _replay_state_to_times_inner(self, times, active_mobs=None):
        self._resolve_replay_windows()
        functions = self.function_timeline.get_functions_for_times(times)
        plain_writes = self._plain_writes_for_times(times)
        updaters = self.function_timeline.get_updaters_for_times(times)
        active_mob_ids = self._active_mob_ids(active_mobs, functions, updaters)
        self._materialization_times = times
        self._materialized_mob_ids = (
            None if active_mob_ids is None else set(active_mob_ids)
        )
        exclude_rows, claimed_events = self._describe_segment_windows(
            times, functions, updaters, active_mob_ids
        )
        replay_rows = {}
        if active_mob_ids is not None:
            for function in functions:
                for attr_name, _, _, inds in function.recorded_edits:
                    replay_rows.setdefault(attr_name, []).append(inds.view(-1))
                for attr_name, inds in function.reads:
                    replay_rows.setdefault(attr_name, []).append(inds)
            for _, attr_name, edit, _ in plain_writes:
                replay_rows.setdefault(attr_name, []).append(edit.indexes.view(-1))
        for attr_name, timeline in self.attr_to_timeline.items():
            rows = replay_rows.get(attr_name)
            extra_rows = torch.cat(rows) if rows else None
            timeline.rematerialize_state_at_times(
                times,
                active_mob_ids,
                extra_rows=extra_rows,
                exclude_rows=exclude_rows.get(attr_name),
            )
        for function in functions:
            for attr_name, inds in function.reads:
                self.attr_to_timeline[attr_name].show_past_lifespan(
                    times, inds, function.time.start, _replay_window_end(function)
                )

        # Replay windows located on the host (see _SortedFrameTimes); None
        # keeps the tensor path, as do still batches replayed frame by frame
        # and the timeslice bisect switch, which both need index tensors.
        frame_times = (
            None
            if self.replay_frame_by_frame or _opt_disabled("timeslice")
            else _SortedFrameTimes.for_times(times)
        )
        for f in self._in_execution_order(functions, plain_writes):
            if isinstance(f, tuple):
                # A plain write inside an earlier animation's window: its
                # values, on top of everything executed before it.
                _, attr_name, edit, frames = f
                timeline = self.attr_to_timeline[attr_name]
                timeline.set_active_time_inds(
                    frames
                    if _opt_disabled("timeslice")
                    else _contiguous_time_selector(frames)
                )
                timeline.modify(edit.indexes.view(-1), edit.replay_value)
                timeline.set_active_time_inds(slice(None, None, None))
                continue
            if id(f) in claimed_events:
                # Its whole effect -- one plain lerp over one described row
                # set -- is carried by a SegmentWindow; re-executing it would
                # only rebuild (dense) what the description already says.
                continue
            s = f.time.start
            e = f.time.end
            replay_end = _replay_window_end(f)
            window = None if frame_times is None else frame_times.window(s, replay_end)
            if window is not None:
                # One contiguous run of frames: the slice the tensor path's
                # _contiguous_time_selector would have made, read off the host.
                first, stop = window
                groups = (
                    ((slice(first, stop), times[first:stop]),) if stop > first else ()
                )
            else:
                all_time_inds = ((s <= times) & (times < replay_end)).nonzero()
                groups = (
                    (
                        active_time_inds
                        if _opt_disabled("timeslice")
                        else _contiguous_time_selector(active_time_inds),
                        times[active_time_inds.squeeze(-1)],
                    )
                    for active_time_inds in self._replay_frame_groups(all_time_inds)
                )
            for time_selector, group_times in groups:
                for timeline in self.attr_to_timeline.values():
                    timeline.set_active_time_inds(time_selector)

                elapsed = group_times - s
                a = (elapsed / (e - s + 1e-6)).view(-1, 1, 1)
                if replay_end > e:
                    # Frames past the function's own end (reachable only while
                    # an earlier-executed animation overlapping this one's rows
                    # is still running) replay it at its final parameters,
                    # keeping its finished contribution in the rebuilt state.
                    runtime = e - s
                    a = torch.where(
                        elapsed.view(-1, 1, 1) >= runtime, torch.ones_like(a), a
                    )
                    elapsed = elapsed.clamp(max=runtime)
                a = f.easing(a)

                kwargs = dict(f.kwargs.items())
                for k in f.animated_args:
                    kwargs[k] = torch.lerp(
                        cast_to_tensor(f.animated_args[k]), f.kwargs[k], a
                    )
                if TIME_PARAMETER_NAME in kwargs:
                    # Functions of time (animate_function_of_time) receive the
                    # per-frame elapsed seconds instead of an interpolated value.
                    kwargs[TIME_PARAMETER_NAME] = elapsed.view(-1, 1, 1)

                previous_event = self._active_replay_event
                previous_edit_index = self._active_replay_edit_index
                self._active_replay_event = f
                self._active_replay_edit_index = 0
                try:
                    _call_recorded(f.function, f.caller, kwargs)
                finally:
                    self._active_replay_event = previous_event
                    self._active_replay_edit_index = previous_edit_index

        if functions or plain_writes:
            # A fade still running when its Mob was despawned adds its change to
            # the zeros the state was given there.
            for timeline in self.attr_to_timeline.values():
                timeline.reapply_lifespan_mask(times)

        for f in updaters:
            active_time_inds = (
                (f.time.start <= times) & (times < f.time.end)
            ).nonzero()
            if active_time_inds.numel() == 0:
                continue
            groups = [((), active_time_inds)]
            if f._history_clones:
                grouped = {}
                flat_inds = active_time_inds.squeeze(-1)
                queried_times = times[flat_inds].detach().cpu().tolist()
                for index, time in zip(flat_inds.tolist(), queried_times):
                    signature = (
                        f.replacement_signature_at(time)
                        if self._replay_mobs_as_of is None
                        else f.replacement_signature_as_of(self._replay_mobs_as_of)
                    )
                    key = tuple(
                        (id(original), id(clone)) for original, clone in signature
                    )
                    grouped.setdefault(key, [signature, []])[1].append(index)
                groups = [
                    (
                        signature,
                        torch.tensor(
                            indexes,
                            dtype=torch.long,
                            device=active_time_inds.device,
                        ).unsqueeze(-1),
                    )
                    for signature, indexes in grouped.values()
                ]

            for signature, group_time_inds in (
                (signature, frames)
                for signature, time_inds in groups
                for frames in self._replay_frame_groups(
                    time_inds, f.one_frame_at_a_time
                )
            ):
                try:
                    self._replay_updater(f, signature, group_time_inds, times)
                except _ReplayUpdaterOneFrameAtATime:
                    # It began building a Mob; see
                    # replay_running_call_one_frame_at_a_time.
                    for frame in group_time_inds.split(1):
                        self._replay_updater(f, signature, frame, times)

        for timeline in self.attr_to_timeline.values():
            timeline.set_active_time_inds(slice(None, None, None))
            if updaters:
                # An updater writing opacity must not outlive the Mob's lifespan.
                timeline.reapply_lifespan_mask(times)
        self._materialization_times = None
        self._materialized_mob_ids = None
        return self

    def _replay_updater(self, f, signature, group_time_inds, times):
        """Run updater ``f`` over one ``[k, 1]`` group of the batch's frames."""
        group_selector = (
            group_time_inds
            if _opt_disabled("timeslice")
            else _contiguous_time_selector(group_time_inds)
        )
        for timeline in self.attr_to_timeline.values():
            timeline.set_active_time_inds(group_selector)
        elapsed = times[group_time_inds.squeeze(-1)] - f.time.start
        caller, args, kwargs = f.invocation_for_signature(signature)
        previous_trace = self.begin_updater_dependency_trace(f)
        self._updater_call_write_count = AttributeTimeline.write_count
        try:
            # The arguments are historical already; what the function reaches
            # through a variable, a bound method or a Group is made so here.
            with self._presenting_history(signature):
                f.function(caller, elapsed.view(-1, 1, 1), *args, **kwargs)
        except Exception as exc:
            _annotate_updater_error(exc, f)
            raise
        finally:
            self.end_updater_dependency_trace(previous_trace)

    @staticmethod
    def _in_execution_order(functions, plain_writes):
        """``functions`` (in recorded order) with ``plain_writes`` interleaved
        where each was executed. A function's ``seq`` counts the edits made
        before it, so a plain write with that seq or less came first.
        """
        if not plain_writes:
            return functions
        steps = []
        key = -math.inf
        for f in functions:
            if f.seq is not None:
                key = f.seq + 0.5
            steps.append((key, f))
        steps.extend((write[0], write) for write in plain_writes)
        steps.sort(key=lambda step: step[0])
        return [step for _, step in steps]

    def _replay_frame_groups(self, active_time_inds, one_frame_at_a_time=False):
        """The ``[k, 1]`` frame-index groups a replay runs over, in order.

        One group of every active frame, or -- under
        ``replay_frame_by_frame``, or for an updater marked
        ``one_frame_at_a_time`` -- one group per frame. A recorded function
        rebuilds each frame from that frame's state alone, but its arithmetic
        is not shape-blind: a basis change spreads over a large subtree through
        an einsum whose GEMM rounds a frame's rows differently for a different
        number of frames, an easing's transcendentals round differently in a
        vectorized loop. Replayed one frame at a time, every frame's state is
        bit for bit what materializing that frame alone gives, which stills
        sharing a render batch need (``RenderLoopMixin.get_frames``).
        """
        if active_time_inds.numel() == 0:
            return []
        if not (self.replay_frame_by_frame or one_frame_at_a_time):
            return [active_time_inds]
        return list(active_time_inds.split(1))

    def clear_buffers(self):
        self._segment_windows = {}
        for trail in self._traced_paths.values():
            trail._trace_points = None
        for t in self.attr_to_timeline.values():
            t.clear_buffers()

    def release_wide_windows(self):
        """Drop the materialized windows of the wide attributes.

        A window materialized on the render device (see
        :func:`_wide_attr_materialize_device`) is a whole image per frame of
        the batch, and nothing reads it once the batch's primitives are built:
        the primitive holds its own copy (the legacy premultiply's clone, or
        under texture_opacity_in_kernel a one-frame clone of a collapsed
        window -- an UNCOLLAPSED window is deliberately aliased there, so for
        an animating texture this release only drops the timeline's reference
        and the memory follows the primitive's lifetime instead), the merge
        decodes that into the buffer the arena is filled from, and the next
        batch's preparation replaces the window outright. Left in place it would sit
        beside the *next* batch's window while this one renders -- two batches
        of texture frames on the device for one batch of pixels. The narrow
        attributes are untouched: their windows are small, and the render
        thread still reads camera and light state from them.
        """
        for t in self.attr_to_timeline.values():
            if (
                t.materialize_device is not None
                and t.active_state is not t.current_state
            ):
                t.clear_buffers()


class TimelineManager(AnimationTimeline):
    """Per-scene animation timeline.

    Unlike the historical singleton accessor, this is an ordinary class. Each
    :class:`~algan.scene.Scene` constructs and owns one instance.
    """

    pass

"""Correcting removed updaters once the block they were removed in is rescaled.

``remove_updater`` leaves the Mob in the state the updater had reached, and it
records that state when the line runs. Inside a block whose length is only known
when it exits (``Seq(runtime=...)``, ``Audio``, ``Speech``,
``equalize_runtimes``) that is too early: the block's timestamps are the ones
before the rescale, so the updater is evaluated at the wrong elapsed time. The
frames then run it up to its real end while the recorded state holds an earlier
(or later) one, and the Mob jumped at the removal.

How far the block will be stretched depends on what is still to come in it, so
the state cannot be predicted at the line. :class:`UnsettledRemovals` keeps what
is needed to take every such removal back, and :meth:`UnsettledRemovals.settle`,
called when a block has rescaled what is inside it, rewinds the recording to the
first of them and plays it forward again: each updater is evaluated at the time
it now ends, and what was recorded afterwards on the rows that changed is run
again from the corrected state, so a ``move`` starts and ends further along
while a ``move_to`` still lands where the line said.

Nothing here runs, and nothing is kept, unless an updater has been removed
inside a block that is still open.
"""

from __future__ import annotations

import contextlib

import torch

from algan.animation_timeline.carried_rows import follow_replaced_rows
from algan.geometry.geometry import invert_row_basis

#: How far a captured value may move before it counts as changed. A block that
#: rescales to its own length, or an updater that did not depend on the time,
#: leaves every value within rounding, and its recording is then kept as it was.
_TOLERANCE = 1e-6


#: Rows that hold a direction or a place rather than a plain value: when the Mob
#: they were worked out from turns, they turn with it.
_GEOMETRIC_ATTRS = ("location", "basis", "normals")

#: ``based_on`` of a value a Mob worked out from its own rows.
_ITSELF = object()


def _changed(new, old):
    """Which rows of ``new`` ([1, R, D]) differ from ``old`` by more than rounding."""
    old = old.to(new.device)
    return ((new - old).abs() > _TOLERANCE * (1 + old.abs())).any(-1).any(0)


class _UnrecordedCall:
    """One animated call applied at once (inside ``Off()``, or an updater's first
    application), with what is needed to run it again.

    It stands in for a :class:`~.FunctionApplicationEvent`, which such a call does
    not have: its writes are plain edits, which by themselves only say what value
    they left, not that ``Off(): mob.move(UP)`` meant "one further up".
    """

    def __init__(self, function, caller, kwargs):
        self.function = function
        self.caller = caller
        self.kwargs = kwargs
        self.animated_args = {}
        self.recorded_edits = []
        self.recorded_edit_records = []
        self.absolute_target = None
        self.kept_for_replay = {}
        self.mob_id_bound = None


class _AffectedRows:
    """The rows, per attribute, whose state differs from the recorded one."""

    def __init__(self, timeline):
        self.timeline = timeline
        self.masks = {}

    def __bool__(self):
        return any(bool(mask.any()) for mask in self.masks.values())

    def touches(self, attr, rows):
        mask = self.masks.get(attr)
        return mask is not None and bool(mask[rows].any())

    def touches_mob(self, mob):
        """Whether anything of ``mob`` or below it is among the rows."""
        for part in mob.get_descendants():
            for attr in self.masks:
                rows = self.timeline.attr_to_timeline[attr].mob_id_to_inds.get(part.id)
                if rows is not None and self.touches(attr, rows.view(-1)):
                    return True
        return False

    def compare(self, attr, rows, recorded):
        """Note which of ``rows`` hold something other than ``recorded`` now."""
        timeline = self.timeline.attr_to_timeline[attr]
        mask = self.masks.get(attr)
        if mask is None:
            mask = self.masks[attr] = torch.zeros(
                timeline.current_state.shape[1], dtype=torch.bool, device=rows.device
            )
        mask[rows] = _changed(timeline.get(rows), recorded).to(mask.device)


class _EditGroup:
    """Consecutive edits made by one call, or one edit no call accounts for."""

    def __init__(self, owner):
        self.owner = owner
        #: Of a call that carries a running animation over a split, the rows it
        #: carries it to (:mod:`~algan.animation_timeline.carried_rows`).
        self.carried = () if owner is None else owner.kwargs.get("carried", ())
        if getattr(owner, "function", None) is not follow_replaced_rows:
            self.carried = ()
        self.rests = [rows.old_rest for rows in self.carried]
        self.entries = []
        self.before = []
        self.after = []

    def undo(self, timeline):
        for _, attr, edit in reversed(self.entries):
            rows = edit.indexes.view(-1)
            values = timeline.attr_to_timeline[attr]
            self.after.append(values.get(rows))
            self.before.append(edit.values)
            values.modify(rows, edit.values)
        self.after.reverse()
        self.before.reverse()

    def reinstate(self, timeline):
        """Put the edits back exactly as they were recorded."""
        for (_, attr, edit), before, after in zip(
            self.entries, self.before, self.after
        ):
            edit.values = before
            timeline.attr_to_timeline[attr].modify(edit.indexes.view(-1), after)
        for rows, rest in zip(self.carried, self.rests):
            rows.old_rest = rest
        self._log(timeline)

    def _log(self, timeline):
        for entry in self.entries:
            timeline.attr_to_timeline[entry[1]].edits.append(entry[2])
            timeline._edits_in_order.append(entry)

    def redo(self, log, affected):
        timeline = log.timeline
        owner = self.owner
        aims = () if owner is None else log._aims.get(id(owner), ())
        touched = any(
            affected.touches(attr, edit.indexes.view(-1))
            for _, attr, edit in self.entries
        ) or any(affected.touches(rows.attr, rows.old_rows) for rows in self.carried)
        if not touched and owner is not None and affected:
            # A call can depend on a Mob it does not write: a label put next to
            # the Mob the updater was on follows it to where it now is.
            reads = [mob for _, _, mobs in aims for mob in mobs]
            reads.extend(owner.kwargs.values())
            touched = any(
                affected.touches_mob(value)
                for value in reads
                if hasattr(value, "animatable_attrs")
            )
        if not touched:
            self.reinstate(timeline)
            return
        for _, attr, edit in self.entries:
            edit.values = timeline.attr_to_timeline[attr].get(edit.indexes.view(-1))
        for rows in self.carried:
            rows.rest_again(timeline.attr_to_timeline[rows.attr])
        if owner is None:
            # Nothing says how the value came about, so it is what was asked for.
            for (_, attr, edit), after in zip(self.entries, self.after):
                timeline.attr_to_timeline[attr].modify(edit.indexes.view(-1), after)
        else:
            self._rerun(timeline, owner, aims)
        for (_, attr, edit), after in zip(self.entries, self.after):
            affected.compare(attr, edit.indexes.view(-1), after)
        self._log(timeline)

    def _rerun(self, timeline, owner, aims):
        kwargs = dict(owner.kwargs)
        try:
            timeline._aim_at_absolute_target(owner)
            for _, work_out, _ in aims:
                owner.kwargs.update(work_out(owner.caller))
            # Rows that a split has since taken out of the call's hands keep what
            # they held.
            written = {}
            for attr, _, _, rows in owner.recorded_edits:
                written.setdefault(attr, []).append(rows.view(-1))
            for (_, attr, edit), after in zip(self.entries, self.after):
                rows = edit.indexes.view(-1)
                if attr in written:
                    kept = ~torch.isin(rows, torch.cat(written[attr]))
                    rows, after = rows[kept], after[:, kept]
                if rows.numel():
                    timeline.attr_to_timeline[attr].modify(rows, after)
            timeline._rerun_at_its_end(owner)
        except BaseException:
            owner.kwargs.clear()
            owner.kwargs.update(kwargs)
            raise


class _RowCopy:
    """A Mob's rows copied into a new Mob's (``clone``, and so
    ``detach_history`` and ``become``), which no edit records.
    """

    def __init__(self, seq, attr, source, copied):
        self.seq = seq
        self.attr = attr
        self.source = source
        self.copied = copied
        self.source_value = None
        self.copied_value = None

    def undo(self, timeline):
        values = timeline.attr_to_timeline[self.attr]
        self.source_value = values.get(self.source)
        self.copied_value = values.get(self.copied)

    def reinstate(self, timeline):
        timeline.attr_to_timeline[self.attr].modify(self.copied, self.copied_value)

    def redo(self, log, affected):
        self.reinstate(log.timeline)
        if not affected.touches(self.attr, self.source):
            return
        if bool(_changed(self.copied_value, self.source_value).any()):
            # Changed before it spawned, which nothing recorded: what it holds
            # is no longer only a copy.
            return
        values = log.timeline.attr_to_timeline[self.attr]
        values.modify(self.copied, values.get(self.source))
        affected.compare(self.attr, self.copied, self.copied_value)


class _LaidOutRows:
    """Rows given a value worked out from the state a Mob was in, with no edit
    saying so: a texture grid rebuilt around its Mob (``wave_color``), the parts
    ``become`` adds or converts before it animates them.

    ``source`` holds, per attribute, the rows the value came from. Corrected, the
    value keeps its place relative to them, or moves as far as what ``measure``
    makes of them does.
    """

    def __init__(self, seq, attr, rows, source, before, measure=None):
        self.seq = seq
        self.attr = attr
        self.rows = rows
        self.source = source
        #: What ``rows`` held, if the value was written over theirs.
        self.before = before
        self.measure = measure
        self.value = None
        self.source_values = None

    def undo(self, timeline):
        values = timeline.attr_to_timeline[self.attr]
        self.value = values.get(self.rows)
        if self.before is not None:
            values.modify(self.rows, self.before)
        self.source_values = self._read_source(timeline)

    def _read_source(self, timeline):
        return {
            attr: timeline.attr_to_timeline[attr].get(rows)
            for attr, rows in self.source.items()
        }

    def reinstate(self, timeline):
        timeline.attr_to_timeline[self.attr].modify(self.rows, self.value)

    def redo(self, log, affected):
        timeline = log.timeline
        # Read first: a value written over its own source replaces it.
        now = self._read_source(timeline)
        moved = any(affected.touches(attr, rows) for attr, rows in self.source.items())
        self.reinstate(timeline)
        if moved:
            timeline.attr_to_timeline[self.attr].modify(
                self.rows, self._follow(self.source_values, now)
            )
            log.note_rewritten(self.attr, self.rows)
        if moved or self.before is not None:
            affected.compare(self.attr, self.rows, self.value)

    def _follow(self, was, now):
        """The value, with its source gone from ``was`` to ``now``."""
        if self.measure is not None:
            return (
                self.value + self.measure(now[self.attr]) - self.measure(was[self.attr])
            )
        value = self.value.clone()
        rest = torch.ones(value.shape[-2], dtype=torch.bool, device=value.device)
        if self.attr in was:
            # A value the source held is that row's, whatever it holds now.
            index = _find_rows(value[0], was[self.attr][0])
            rest = index < 0
            value[:, ~rest] = now[self.attr][:, index[~rest]]
        if (
            self.attr not in _GEOMETRIC_ATTRS
            or "basis" not in was
            or not bool(rest.any())
        ):
            return value
        # Any of the source's parts says how far it has turned.
        inverse = invert_row_basis(was["basis"][:, :1].unflatten(-1, (3, 3)))
        turn = inverse @ now["basis"][:, :1].unflatten(-1, (3, 3))
        other = self.value[:, rest]
        if self.attr == "location":
            near = _nearest_rows(other[0], was["location"][0])
            offset = (other - was["location"][:, near]).unsqueeze(-2) @ turn
            value[:, rest] = now["location"][:, near] + offset.squeeze(-2)
        elif self.attr == "basis":
            value[:, rest] = (other.unflatten(-1, (3, 3)) @ turn).flatten(-2)
        else:
            length = other.norm(dim=-1, keepdim=True)
            turned = other.unsqueeze(-2) @ invert_row_basis(turn).transpose(-1, -2)
            turned = torch.nn.functional.normalize(turned.squeeze(-2), dim=-1)
            value[:, rest] = turned * length
        return value


def _find_rows(rows, among):
    """For each of ``rows`` ([N, D]), the first equal row of ``among``, or -1."""
    count = among.shape[0]
    _, label = torch.unique(torch.cat((among, rows)), dim=0, return_inverse=True)
    labels, order = torch.sort(label[:count], stable=True)
    first = torch.searchsorted(labels, label[count:]).clamp(max=count - 1)
    return torch.where(labels[first] == label[count:], order[first], -1)


def _nearest_rows(points, among, sample=256):
    """For each of ``points``, a row of ``among`` near it: the nearest of at most
    ``sample`` of them, spread over all.
    """
    count = among.shape[0]
    chosen = torch.arange(0, count, max(1, -(-count // sample)), device=among.device)
    return chosen[torch.cdist(points, among[chosen]).argmin(-1)]


class RemovalRecord:
    """One ``remove_updater``, and how to take back what it recorded.

    ``state``, ``pre_values`` and ``changes`` hold the other side of the
    removal: what was there before it while it stands, and what it left while it
    is taken back (:meth:`swap`).
    """

    def __init__(self, timeline, event):
        self.event = event
        self.seq = self.seq_after = timeline._edit_seq
        self.function_count = len(timeline.function_timeline.function_applications)
        self.updater_count = len(timeline.function_timeline.updaters)
        self.end_count = len(timeline._updater_end_log)
        #: Mobs made from here on have at least this id.
        self.next_mob_id = event.caller.scene.id_count
        self.end_event = None
        self.writes = []
        self._clear()

    def _clear(self):
        self.holds = []
        self.state = []
        self.pre_values = []
        self.changes = []

    # Called by AnimationTimeline.record_updater_removal as it records.

    def note_state(self, timeline, rows_by_attr):
        """Keep what ``rows_by_attr`` hold before the removal writes them."""
        for attr, rows in rows_by_attr.items():
            rows = torch.unique(rows)
            self.state.append((attr, rows, timeline.attr_to_timeline[attr].get(rows)))

    def note_hold(self, seq, attr, edit):
        self.holds.append((seq, attr, edit))

    def note_rebased_edit(self, edit):
        self.pre_values.append((edit, edit.values))

    def note_rebased_change(self, event):
        self.changes.append((event, event.kwargs["change"]))

    def swap(self, timeline):
        for index, (attr, rows, value) in enumerate(self.state):
            values = timeline.attr_to_timeline[attr]
            self.state[index] = (attr, rows, values.get(rows))
            values.modify(rows, value)
        for index, (edit, value) in enumerate(self.pre_values):
            self.pre_values[index] = (edit, edit.values)
            edit.values = value
        for index, (event, change) in enumerate(self.changes):
            self.changes[index] = (event, event.kwargs["change"])
            event.kwargs["change"] = change

    undo = swap

    def reinstate(self, timeline):
        self.event.time.end_event = self.end_event
        self.swap(timeline)
        for entry in self.holds:
            seq, attr, edit = entry
            edits = timeline.attr_to_timeline[attr].edits
            position = len(edits)
            while position and edits[position - 1].seq > seq:
                position -= 1
            edits.insert(position, edit)
            timeline._edits_in_order.append(entry)

    def _wrote(self, writes):
        """Whether ``writes`` is what this removal recorded, up to rounding."""
        return len(writes) == len(self.writes) and all(
            attr == own_attr
            and torch.equal(rows, own_rows)
            and value.shape == own_value.shape
            and not bool(
                _changed(value.reshape(1, -1, 1), own_value.reshape(1, -1, 1)).any()
            )
            for (attr, rows, value), (own_attr, own_rows, own_value) in zip(
                writes, self.writes
            )
        )

    def redo(self, log, affected):
        timeline = log.timeline
        time = self.end_event.time
        writes = log._capture(self, time)
        if self._wrote(writes) and not any(
            affected.touches(attr, rows) for attr, rows, _ in self.state
        ):
            self.reinstate(timeline)
            return
        self.event.time.end_event = self.end_event
        left = self.state
        self._clear()
        timeline._edit_seq = self.seq
        timeline.record_updater_removal(
            writes, self.event.caller.id, self.end_event, time, self
        )
        self.writes = writes
        self._place_holds(timeline)
        # Against what the removal left when it was recorded, or for rows it did
        # not write then, what they held.
        for attr, rows, value in self.state:
            affected.compare(attr, rows, value)
        for attr, rows, value in left:
            affected.compare(attr, rows, value)

    def _place_holds(self, timeline):
        """Give the new holds places in execution order between what was
        recorded before the removal and what was recorded after it, however many
        there are now.
        """
        entries = [entry for entry in self.holds if entry[0] > self.seq]
        room = self.seq_after - self.seq or 0.2
        moved = {}
        for index, (_, attr, edit) in enumerate(entries):
            edit.seq = self.seq + (index + 1) * room / len(entries)
            moved[id(edit)] = (edit.seq, attr, edit)
        self.holds = [moved.get(id(entry[2]), entry) for entry in self.holds]
        order = timeline._edits_in_order
        for index in range(len(order) - 1, -1, -1):
            if not moved:
                break
            entry = moved.pop(id(order[index][2]), None)
            if entry is not None:
                order[index] = entry


class UnsettledRemovals:
    """What was recorded since an updater was removed inside a block still open.

    Lives on :class:`~.AnimationTimeline` as ``unsettled_removals`` from the
    first such removal until the outermost block exits.
    """

    def __init__(self, timeline):
        self.timeline = timeline
        #: Removals, and rows filled in without an edit, in the order they
        #: happened.
        self.log = []
        # id(edit) -> the unrecorded call that made it. The calls hold their
        # edits, so an id cannot be reused while it is a key here.
        self._calls = {}
        # id(event or call) -> [(event or call, how to work arguments of it out
        # again from its caller's current state, the other Mobs that reads)].
        self._aims = {}
        self._active_call = None
        self.last_call = None
        self._settling = False
        # While settling, the CarriedRows of the splits being played again.
        self._carried = ()

    def begin(self, event):
        """Open the record of a removal about to be recorded."""
        return RemovalRecord(self.timeline, event)

    def add(self, record, end_event, writes):
        """Keep a removal that has been recorded."""
        record.end_event = end_event
        record.writes = writes
        record.seq_after = self.timeline._edit_seq
        self.log.append(record)

    def note_copy(self, source, copy):
        """``copy`` has just been given ``source``'s current values."""
        if self._settling:
            return
        for attr, values in self.timeline.attr_to_timeline.items():
            if source.id not in values.mob_id_to_inds:
                continue
            copied = values.mob_id_to_inds.get(copy.id)
            if copied is None:
                continue
            rows = source._get_attr_ranges(attr).tensor().view(-1)
            copied = copied.view(-1)
            if rows.numel() == copied.numel():
                self.log.append(_RowCopy(self.timeline._edit_seq, attr, rows, copied))

    def _source_rows(self, mobs, attr):
        """The rows of ``mobs`` a value of ``attr`` worked out from them, or laid
        out around them, depends on.
        """
        attrs = {attr, "location", "basis"} if attr in _GEOMETRIC_ATTRS else {attr}
        source = {}
        for name in attrs:
            values = self.timeline.attr_to_timeline.get(name)
            if values is None:
                continue
            rows = [values.mob_id_to_inds.get(mob.id) for mob in mobs]
            rows = [each.view(-1) for each in rows if each is not None]
            if rows:
                source[name] = torch.cat(rows)
        return source

    @contextlib.contextmanager
    def laying_out(self, mob, attr, based_on):
        """``mob``'s rows of ``attr`` are given, inside, a value worked out from
        the state of ``based_on``: a Mob and its parts, the Mobs of a list,
        :data:`_ITSELF`, or ``None`` for a value that depends on nothing.
        """
        if self._settling or self.timeline.is_replaying():
            yield
            return
        if based_on is _ITSELF:
            mobs = [mob]
        elif based_on is None or isinstance(based_on, list):
            mobs = based_on or []
        else:
            mobs = based_on.get_descendants()
        source = self._source_rows(mobs, attr)
        values = self.timeline.attr_to_timeline.get(attr)
        rows = None if values is None else values.mob_id_to_inds.get(mob.id)
        before = None if rows is None else values.get(rows.view(-1))
        yield
        values = self.timeline.attr_to_timeline[attr]
        written = values.mob_id_to_inds[mob.id].view(-1)
        if rows is None or not torch.equal(written, rows.view(-1)):
            before = None
        self.log.append(
            _LaidOutRows(self.timeline._edit_seq, attr, written, source, before)
        )

    def note_laid_out(self, mob, based_on, attrs=None, measure=None):
        """What ``mob`` and its parts hold (of ``attrs``, or all of it) was
        worked out from the state ``based_on`` (as for :meth:`laying_out`) is in
        now: as ``measure`` of its rows, if that is given.
        """
        if self._settling or self.timeline.is_replaying():
            return
        mobs = based_on if isinstance(based_on, list) else based_on.get_descendants()
        for attr, values in list(self.timeline.attr_to_timeline.items()):
            if attrs is not None and attr not in attrs:
                continue
            source = None
            for part in mob.get_descendants():
                rows = values.mob_id_to_inds.get(part.id)
                if rows is None:
                    continue
                if source is None:
                    source = self._source_rows(mobs, attr)
                self.log.append(
                    _LaidOutRows(
                        self.timeline._edit_seq,
                        attr,
                        rows.view(-1),
                        source,
                        None,
                        measure,
                    )
                )

    @contextlib.contextmanager
    def noting_call(self, function, caller, kwargs):
        """Attribute the plain edits recorded inside to one unrecorded call."""
        if (
            self._settling
            or self._active_call is not None
            or self.timeline._active_edit_event is not None
            or self.timeline.is_replaying()
        ):
            yield
            return
        call = self._active_call = _UnrecordedCall(function, caller, kwargs)
        try:
            yield
        finally:
            self._active_call = None
            self.last_call = call

    def note_plain_edit(self, attr, mob_id, where, edit):
        call = self._active_call
        if call is not None:
            call.recorded_edits.append((attr, mob_id, where, edit.indexes))
            call.recorded_edit_records.append(edit)
            self._calls[id(edit)] = call

    def note_aim(self, event, work_out, reads=()):
        """``work_out(caller)`` gives the arguments of ``event`` that its line
        worked out from the state it saw, worked out from the caller's current
        state instead. ``reads`` are the other Mobs it looks at.
        """
        if not self._settling:
            self._aims.setdefault(id(event), []).append((event, work_out, reads))

    def roll_back(self, count):
        """Forget what was logged past ``count``, with a block that raised."""
        del self.log[count:]

    def settle(self, count):
        """Correct every removal logged past ``count``, now that the block they
        were made in has rescaled what is inside it.
        """
        first = next(
            (
                index
                for index in range(count, len(self.log))
                if isinstance(self.log[index], RemovalRecord)
            ),
            None,
        )
        if first is None or self._settling:
            return
        self._settling = True
        try:
            self._play_again(self.log[first:])
        finally:
            self._settling = False

    def note_rewritten(self, attr, rows):
        """``rows`` of ``attr`` have been given another value at a split: an
        animation carried over it goes on from that one.
        """
        values = self.timeline.attr_to_timeline[attr]
        for carried in self._carried:
            if carried.attr == attr and torch.equal(carried.edit.indexes, rows):
                carried.rewritten(values)

    def _items(self, log):
        """What was recorded from the first of ``log`` on, in execution order,
        and the edits it consists of.
        """
        timeline = self.timeline
        if timeline._edit_order_dirty:
            timeline._edits_in_order.sort(key=lambda entry: entry[0])
            timeline._edit_order_dirty = False
        holds = {
            id(edit)
            for record in log
            if isinstance(record, RemovalRecord)
            for _, _, edit in record.holds
        }
        tail = [
            entry
            for entry in timeline._edits_in_order
            if entry[0] > log[0].seq or id(entry[2]) in holds
        ]
        steps = []
        group = None
        for entry in tail:
            edit = entry[2]
            if id(edit) in holds:
                continue
            owner = edit.event
            if owner is None:
                owner = self._calls.get(id(edit))
            if group is None or owner is None or owner is not group.owner:
                group = _EditGroup(owner)
                steps.append((entry[0], group))
            group.entries.append(entry)
        # After every edit made before it, and before the next.
        steps.extend((record.seq + 0.5, record) for record in log)
        steps.sort(key=lambda step: step[0])
        return [step for _, step in steps], {id(entry[2]) for entry in tail}

    def _play_again(self, log):
        timeline = self.timeline
        functions = timeline.function_timeline
        first = log[0]
        items, edits = self._items(log)
        self._carried = [
            rows
            for item in items
            if isinstance(item, _EditGroup)
            for rows in item.carried
        ]
        for item in reversed(items):
            item.undo(timeline)
        for values in timeline.attr_to_timeline.values():
            if any(id(edit) in edits for edit in values.edits):
                values.edits[:] = [e for e in values.edits if id(e) not in edits]
        timeline._edits_in_order[:] = [
            entry for entry in timeline._edits_in_order if id(entry[2]) not in edits
        ]
        self._functions = list(functions.function_applications)
        self._updaters = list(functions.updaters)
        ends = [
            (span, span.end_event)
            for span in timeline._updater_end_log[first.end_count :]
        ]
        for span, _ in ends:
            span.end_event = None
        last_seq = timeline._edit_seq
        if timeline._resolved_prefix_seq > min(
            [first.seq, *(entry[0] for entry in first.holds)]
        ):
            timeline._forget_resolved_windows()
        affected = _AffectedRows(timeline)
        failure = None
        try:
            for item in items:
                if failure is None:
                    try:
                        item.redo(self, affected)
                        continue
                    except Exception as exc:  # noqa: BLE001 - raised below
                        failure = exc
                item.reinstate(timeline)
        finally:
            functions.function_applications[:] = self._functions
            functions.updaters[:] = self._updaters
            for span, end_event in ends:
                span.end_event = end_event
            timeline._edit_seq = last_seq
            # Nothing is rewritten when every updater left what it did before.
            timeline._recording_was_rewritten(bump=bool(affected.masks))
            self._functions = self._updaters = None
            self._carried = ()
        if failure is not None:
            raise failure

    def _capture(self, record, time):
        """What ``record``'s updater writes at ``time``, with the timeline as it
        stood when the updater was removed.
        """
        timeline = self.timeline
        functions = timeline.function_timeline
        functions.function_applications[:] = self._functions[: record.function_count]
        functions.updaters[:] = self._updaters[: record.updater_count]
        timeline._recording_was_rewritten(bump=False)
        # A Mob detached from its history since (``become``) has other rows now,
        # and maybe other parts: the updater has to run on the one it had then.
        with timeline.replaying_mobs_as_of(record.next_mob_id):
            return timeline.updater_writes_at(
                record.event, time, record.event.caller.animation_manager
            )

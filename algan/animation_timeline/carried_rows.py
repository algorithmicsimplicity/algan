"""Keep a Mob in step with animations that are still running when its rows change.

:meth:`~algan.animatable_base.mob.Mob.detach_history` gives a Mob new timeline
rows, and leaves the old ones, with every animation recorded on them, to a clone
that despawns at that moment. An animation that has not finished by then goes on
writing the old rows, where nobody sees it: in ::

    with Sync():
        text.move(RIGHT)
        text.wave_color(RED)

the wave splits the text's rows before the move's first frame, and the text used
to stand at the end of the move from the start.

So a split made while an animation is unfinished records one more function,
:func:`follow_replaced_rows`, placed after that animation in the execution order.
From the split until the animation ends, it writes to the new rows what the old
ones have done since, and whatever the script records afterwards builds on that.
A split with nothing unfinished on its rows records nothing here.
"""

from __future__ import annotations

import torch


class CarriedSpan:
    """From a split to the end of the last of ``times`` (both as rescaled)."""

    __slots__ = ("start_event", "times")

    def __init__(self, start_event, times):
        self.start_event = start_event
        self.times = times

    @property
    def start(self):
        return self.start_event.time

    @property
    def end(self):
        return max(self.start, *(time.end for time in self.times))


def _edits_before(context):
    """How many edits had been recorded when ``context`` was entered."""
    checkpoint = getattr(context, "_recording_checkpoint", None)
    return checkpoint[0][0] if checkpoint else 0


class BlockEdits:
    """The edits recorded in an open ``with`` block, found by the rows they wrote.

    ``block`` is the outermost context: nothing recorded before it is still
    running in it. The edits are gone through once however many splits it makes.
    """

    __slots__ = ("block", "_last", "_noted", "_seen")

    def __init__(self, block):
        self.block = block
        self._seen = _edits_before(block)
        # (place in the recording, time, rows, the ones that wrote a row before)
        self._noted = []
        # attribute name -> for each row the last of _noted that wrote it, or -1.
        self._last = {}

    def note(self, edits, attributes):
        """Take in what has been recorded since; ``edits`` is the whole log."""
        for place in range(self._seen, len(edits)):
            _, attr, edit = edits[place]
            rows = edit.indexes.view(-1)
            if not rows.numel():
                continue
            size = attributes[attr].pointer
            last = self._last.get(attr)
            if last is None or last.shape[0] < size:
                grown = torch.full((2 * size,), -1)
                if last is not None:
                    grown[: last.shape[0]] = last
                last = self._last[attr] = grown
            before = last[rows].unique().tolist()
            last[rows] = len(self._noted)
            self._noted.append((place, edit.time, rows, [k for k in before if k >= 0]))
        self._seen = len(edits)

    def unfinished(self, attr, rows, contexts, now):
        """The times of the edits of ``rows`` that may end after ``now``.

        ``contexts`` are the open ones, innermost first. Their spans say when
        things happen only once they close, so until then times are compared on
        the clock they run on. One with a runtime of its own stretches what is in
        it as it closes: what was recorded before it opened, and ends after that,
        may still be running at ``now`` when it has.
        """
        last = self._last.get(attr)
        if last is None:
            return []
        spans = {id(context.timespan) for context in contexts}
        stretched = [
            (_edits_before(context), context.timespan.original_start)
            for context in reversed(contexts[:-1])
            if context.runtime is not None
        ]

        def moment(time):
            if isinstance(time, CarriedSpan):
                return max(map(moment, (time.start_event, *time.times)))
            if id(getattr(time, "span", None)) in spans:
                return time._time
            return time.end

        rows = rows[rows < last.shape[0]]
        found = []
        pending = last[rows].unique().tolist()
        visited = {-1}
        while pending:
            index = pending.pop()
            if index in visited:
                continue
            visited.add(index)
            place, time, written, before = self._noted[index]
            if not torch.isin(written, rows).any():
                continue
            pending.extend(before)
            since = next((start for first, start in stretched if place < first), now)
            if moment(time) > since + 1e-6:
                found.append(time)
        return found


class CarriedRows:
    """One attribute of one Mob: its rows before a split, and those since.

    ``edit`` is the :class:`~algan.animation_timeline.timeline.EditRecord` of the
    new rows. The two sets of rows held the same values at the split, but not
    always the same number of them: what made the split usually goes on to
    re-sample the Mob (:meth:`moved_to`).
    """

    __slots__ = (
        "attr",
        "edit",
        "event",
        "location",
        "old_rest",
        "old_rows",
        "readers",
        "_nearest",
    )

    def __init__(self, attr, old_rows, old_rest, location=None):
        self.attr = attr
        self.old_rows = old_rows
        self.old_rest = old_rest
        # The same Mob's CarriedRows of ``location``, which say which of the
        # old rows a new one stands for.
        self.location = self if location is None else location
        self.edit = None
        self.event = None
        # The CarriedRows whose old rows are, among others, these new ones.
        self.readers = []
        self._nearest = None

    def moved_to(self, rows, values):
        """Follow the Mob to the rows it was re-allocated, holding ``values``."""
        edit = self.edit
        values = values.reshape(1, rows.numel(), -1).clone()
        for reader in self.readers:
            reader._read_instead(edit.indexes, rows, values)
        self.event.recorded_edits = [
            (attr, mob_id, recursive, rows if indexes is edit.indexes else indexes)
            for attr, mob_id, recursive, indexes in self.event.recorded_edits
        ]
        edit.indexes = rows
        edit.values = values
        self._nearest = None

    def _read_instead(self, before, rows, values):
        """Follow ``rows``, holding ``values``, in place of the rows ``before``."""
        kept = ~torch.isin(self.old_rows, before)
        self.old_rows = torch.cat([self.old_rows[kept], rows])
        self.old_rest = torch.cat(
            [self.old_rest[:, kept.to(self.old_rest.device)], values], -2
        )
        self._nearest = None
        self.event.reads = tuple(
            (carried.attr, carried.old_rows) for carried in self.event.kwargs["carried"]
        )

    def rest_again(self, attribute):
        """Take what the old rows hold now for what they held at the split.

        For a recording corrected and played again
        (:mod:`~algan.animation_timeline.updater_settlement`), as it reaches the
        split: the old rows then stand somewhere else than when it was recorded.
        """
        self.old_rest = attribute.get(self.old_rows)
        self._nearest = None

    def rewritten(self, attribute):
        """Take what the new rows hold now for what they were given at the split,
        and have the later splits that read them do the same.
        """
        rows = self.edit.indexes.view(-1)
        self.edit.values = attribute.get(rows)
        self._nearest = None
        for reader in self.readers:
            read = torch.isin(reader.old_rows, rows)
            if read.any():
                rest = reader.old_rest.clone()
                rest[:, read] = attribute.get(reader.old_rows[read]).to(rest)
                reader.old_rest = rest
                reader._nearest = None

    def states(self, attribute):
        """What the new rows hold in each frame being replayed, ``[T, R, D]``."""
        now = attribute.get(self.old_rows)
        old_rest = self.old_rest.to(now)
        rest = self.edit.values.to(now)
        nearest = self._nearest_old_rows()
        if nearest is None:
            return rest + (now - old_rest)
        nearest = nearest.to(now.device)
        states = rest + (now - old_rest)[:, nearest]
        if self.attr == "location":
            # Where the old rows turned or grew, so does the way from each to
            # the new rows around it.
            old = (old_rest - old_rest.mean(-2, keepdim=True)).double()
            new = (now - now.mean(-2, keepdim=True)).double()
            fit = torch.linalg.pinv(old, rtol=1e-4)
            turn = (fit @ new - fit @ old).to(now)
            states = states + (rest - old_rest[:, nearest]) @ turn
        return states

    def _nearest_old_rows(self):
        """For each new row the old row it stands for, ``[R]``; None if they are
        the same rows in the same order.
        """
        if self._nearest is not None:
            return self._nearest
        count, old_count = self.edit.values.shape[-2], self.old_rest.shape[-2]
        old_places = self.location.old_rest[0]
        places = self.location.edit.values[0]
        if places.shape[0] == count and old_places.shape[0] == old_count:
            if torch.equal(places, old_places):
                return None
            self._nearest = torch.cat(
                [
                    torch.cdist(some, old_places).argmin(-1)
                    for some in places.split(max(1, 2**22 // old_count))
                ]
            )
        elif count == old_count:
            return None
        else:
            # Stored otherwise than one row per point: in order.
            self._nearest = torch.arange(count) * old_count // count
        return self._nearest


def follow_replaced_rows(mob, carried):
    """Write to each of ``carried``'s new rows what its old rows have done since."""
    attributes = mob.scene.timeline_manager.attr_to_timeline
    for rows in carried:
        attribute = attributes[rows.attr]
        attribute.modify(rows.edit.indexes, rows.states(attribute))

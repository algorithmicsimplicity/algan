"""Tests that removing an updater leaves the rest of the recording as it was.

Run directly: .venv/Scripts/python.exe -m pytest tests/unit_tests/test_updater_removal.py -q

The Mob must also stay where the updater left it when the block the updater was
removed in gets its final length only as it exits
(``algan/animation_timeline/updater_settlement.py``).

``remove_updater`` materializes the timeline at the removal time while the
script is still authoring, so that the Mob keeps the state the updater left it
in. That materialization must not leave anything behind that changes how the
other recorded animations replay. These are logic-level checks: scenes are
recorded and the timeline is materialized at chosen times, as the render loop
does it, with no rendering.
"""

import math
import warnings
from types import SimpleNamespace

import pytest
import torch

from algan import Circle, Group, Mob, Sphere, Square
from algan.animation_timeline.animation_contexts import (
    Audio,
    Lag,
    Off,
    Seq,
    Speech,
    Sync,
)
from algan.constants import easings
from algan.constants.color import RED
from algan.constants.spatial import DOWN, LEFT, OUT, RIGHT, UP
from algan.errors import AlganWarning
from algan.scene_manager import SceneManager


@pytest.fixture(autouse=True)
def fresh_scene():
    SceneManager.reset()


def _materialize(times, mob, attr="location"):
    """The values of ``mob``'s ``attr`` at ``times`` ([T, rows, channels])."""
    timeline = mob.scene.timeline_manager
    with Off(
        record_attr_modifications=False, record_funcs=False, priority_level=math.inf
    ):
        timeline.set_state_to_times(torch.tensor(times, dtype=torch.float32))
        out = mob.get_animated_attribute(attr).clone()
    timeline.clear_buffers()
    return out


def _x(times, mob):
    return _materialize(times, mob)[:, 0, 0].tolist()


def _stretched_block(block, with_updater):
    """Two one-second moves in ``block``, which stretches them to two seconds
    each, with an updater on an unrelated Mob added and removed between them.
    """
    mob = Mob().spawn(animate=False)
    other = Mob().spawn(animate=False)
    with block():
        mob.move(RIGHT)
        if with_updater:
            other.remove_updater(other.add_updater(lambda _mob, _t: None))
        mob.move(RIGHT)
    SceneManager.instance().current_scene.wait(1)
    return mob


def _speech(duration):
    """A ``Speech`` line whose generated clip lasts ``duration`` seconds."""
    scene = SceneManager.instance().current_scene
    scene.audio_manager.set_speech_source(
        lambda _text: SimpleNamespace(duration=duration)
    )
    return Speech("A line of narration.", wait_at_end=0, easing=easings.identity)


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(lambda: Seq(runtime=4, easing=easings.identity), id="Seq"),
        # Both moves run over the whole block, which lands on the same x as
        # the two in sequence: x = t / 2.
        pytest.param(lambda: Sync(runtime=4, easing=easings.identity), id="Sync"),
        # Stands in for a four-second clip: Audio only reads its duration
        # while authoring, and Speech times its block the same way.
        pytest.param(
            lambda: Audio(SimpleNamespace(duration=4.0), easing=easings.identity),
            id="Audio",
        ),
        pytest.param(lambda: _speech(4.0), id="Speech"),
    ],
)
def test_removing_an_updater_in_a_block_rescaled_later_keeps_earlier_animations(
    block,
):
    """``remove_updater`` inside a block whose length is set when it exits (a
    ``runtime``, an ``Audio`` or ``Speech`` clip) used to freeze the replay
    windows of the block's earlier animations at their unscaled times. The
    first move was then applied twice over its whole span: the Mob raced
    ahead to x = 1.5 at t = 1 and snapped back at t = 2.
    """
    times = [0.0, 1.0, 1.5, 2.0, 3.0, 4.0]
    no_updater = _x(times, _stretched_block(block, with_updater=False))
    SceneManager.reset()
    actual = _x(times, _stretched_block(block, with_updater=True))
    assert actual == pytest.approx([0.0, 0.5, 0.75, 1.0, 1.5, 2.0], abs=1e-5)
    assert actual == pytest.approx(no_updater, abs=1e-6)


def test_removing_an_updater_in_a_compressed_block_keeps_its_instant_writes():
    """The compressed case: in ``Seq(runtime=1)`` the instant opacity write
    between the first two moves never showed after an updater was removed
    between them.
    """
    mob = Mob().spawn(animate=False)
    other = Mob().spawn(animate=False)
    with Seq(runtime=1, easing=easings.identity):
        mob.move(RIGHT)
        with Off():
            mob.opacity = 0.3
        other.remove_updater(other.add_updater(lambda _mob, _t: None))
        mob.move(RIGHT)
        with Off():
            mob.opacity = 0.6
        mob.move(RIGHT)
    SceneManager.instance().current_scene.wait(1)
    opacity = _materialize([0.0, 0.25, 0.4, 0.5, 0.75, 1.5], mob, "opacity")
    assert opacity[:, 0, 0].tolist() == pytest.approx(
        [1.0, 1.0, 0.3, 0.3, 0.6, 0.6], abs=1e-5
    )


def _follow_then_animate(remove_first, animate):
    """A dot follows a leader through an updater, then in one ``Sync`` the
    updater is removed and ``animate(dot)`` runs.
    """
    scene = SceneManager.instance().current_scene
    leader = Mob().spawn(animate=False)
    dot = Mob().spawn(animate=False)
    updater = dot.add_updater(lambda mob, _t: mob.move_to(leader.location + UP))
    leader.move(RIGHT)
    with Sync(easing=easings.identity):
        if remove_first:
            dot.remove_updater(updater)
            animate(dot)
        else:
            animate(dot)
            dot.remove_updater(updater)
    scene.wait(1)
    return dot


def _move_then_move_on(dot):
    with Seq():
        dot.move(UP)
        dot.move(RIGHT)


@pytest.mark.parametrize(
    "animate",
    [
        pytest.param(lambda dot: dot.move(UP), id="move"),
        # The second move is recorded after the first and starts after the
        # removal: it is rebuilt from the first one's new end.
        pytest.param(_move_then_move_on, id="Seq"),
        pytest.param(lambda dot: (dot.move(UP), dot.rotate(90, OUT)), id="rotate"),
        # A destination, not a displacement: it is reached from where the
        # updater left the dot, not missed by how far the updater had moved it.
        pytest.param(lambda dot: dot.move_to(RIGHT * 3 + UP * 3), id="move_to"),
        pytest.param(
            lambda dot: setattr(dot, "location", RIGHT * 3 + UP * 3), id="assignment"
        ),
        pytest.param(lambda dot: dot.set(location=RIGHT * 3 + UP * 3), id="set"),
    ],
)
def test_an_animation_written_before_remove_updater_in_a_sync_still_runs(animate):
    """In one ``Sync`` the removal and the animation start together, so their
    order must not decide whether the animation exists. Written after the
    move, the removal's write of the updater's state used to be recorded
    after it and hold its value over it: the dot never moved, and a warning
    said to swap the lines. Now the animation starts from where the updater
    left the dot either way, and nothing warns.
    """
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", AlganWarning)
        dot = _follow_then_animate(remove_first=False, animate=animate)
    after = _materialize(times, dot)
    after_basis = _materialize(times, dot, "basis")
    after_location = dot.location.clone()

    SceneManager.reset()
    dot = _follow_then_animate(remove_first=True, animate=animate)
    assert after == pytest.approx(_materialize(times, dot), abs=1e-5)
    assert after_basis == pytest.approx(_materialize(times, dot, "basis"), abs=1e-5)
    assert after_location == pytest.approx(dot.location, abs=1e-5)


def test_the_move_written_before_remove_updater_completes():
    """The finding's scenario, as numbers: the dot follows the leader to
    x = 1, then moves up from y = 1 to y = 2 over the ``Sync``.
    """
    dot = _follow_then_animate(remove_first=False, animate=lambda d: d.move(UP))
    xy = _materialize([1.0, 1.5, 2.0, 2.5], dot)[:, 0, :2]
    assert xy[:, 0].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0], abs=1e-5)
    assert xy[:, 1].tolist() == pytest.approx([1.0, 1.5, 2.0, 2.0], abs=1e-5)


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(lambda d: d.move_to(RIGHT * 3 + UP * 3), id="move_to"),
        pytest.param(lambda d: setattr(d, "location", RIGHT * 3 + UP * 3), id="assign"),
    ],
)
def test_a_destination_written_before_remove_updater_is_reached(write):
    """``move_to`` records a change from the state the line saw. Under a live
    updater that state is stale: here the dot is authored at the origin while
    the updater holds it at (1, 1). Re-based onto the updater's state with the
    recorded change, the dot ended at (4, 4) instead of (3, 3).
    """
    dot = _follow_then_animate(remove_first=False, animate=write)
    xy = _materialize([1.0, 1.5, 2.0, 2.5], dot)[:, 0, :2]
    assert xy[:, 0].tolist() == pytest.approx([1.0, 2.0, 3.0, 3.0], abs=1e-5)
    assert xy[:, 1].tolist() == pytest.approx([1.0, 2.0, 3.0, 3.0], abs=1e-5)
    assert dot.location.view(-1)[:2].tolist() == pytest.approx([3.0, 3.0], abs=1e-5)


def test_removing_an_updater_in_the_middle_of_a_running_animation_warns():
    """A move that started before the removal and is still running cannot be
    put under the updater's state (it was running under the updater until
    then), so the removal still holds that state over it, and says so.
    """
    scene = SceneManager.instance().current_scene
    leader = Mob().spawn(animate=False)
    dot = Mob().spawn(animate=False)
    updater = dot.add_updater(lambda mob, _t: mob.move_to(leader.location + UP))
    leader.move(RIGHT)
    with Sync(easing=easings.identity):
        dot.move(UP)
        with Seq():
            scene.wait(0.5)
            with pytest.warns(AlganWarning, match="cancels its"):
                dot.remove_updater(updater)


def _seq(runtime):
    return Seq(runtime=runtime, easing=easings.identity)


def _removal_time(index=-1):
    """When the updater added at ``index`` ends, with every block closed."""
    timeline = SceneManager.instance().current_scene.timeline_manager
    return float(timeline.function_timeline.updaters[index].time.end)


def _glide(mob, t):
    mob.set(location=RIGHT * t)


def _in_block(block):
    def record(mob):
        with block():
            updater = mob.add_updater(_glide)
            mob.scene.wait(1)
            mob.remove_updater(updater)
            mob.scene.wait(1)

    return record


def _nested(mob):
    with _seq(9):
        mob.scene.wait(1)
        _in_block(lambda: _seq(6))(mob)


def _beside_a_longer_sequence(mob):
    with Sync(equalize_runtimes=True):
        _in_block(Seq)(mob)
        with Seq():
            mob.scene.wait(7)


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(_in_block(lambda: _seq(6)), id="stretched"),
        pytest.param(_in_block(lambda: _seq(0.5)), id="compressed"),
        pytest.param(_in_block(lambda: Seq(runtime=6)), id="eased"),
        pytest.param(
            _in_block(
                lambda: Audio(SimpleNamespace(duration=6.0), easing=easings.identity)
            ),
            id="Audio",
        ),
        pytest.param(_in_block(lambda: _speech(6.0)), id="Speech"),
        pytest.param(_nested, id="nested"),
        pytest.param(_beside_a_longer_sequence, id="equalize_runtimes"),
    ],
)
def test_an_updater_removed_in_a_block_rescaled_later_leaves_the_mob_there(record):
    """The state the updater left was evaluated at the time the removal had
    before the block was rescaled. In ``Seq(runtime=6)`` a Mob gliding right for
    what became three seconds reached x = 3 and snapped back to x = 1.
    """
    mob = Mob().spawn(animate=False)
    mob.scene.wait(0.5)
    record(mob)
    mob.scene.wait(1)
    end = _removal_time()
    start = float(mob.scene.timeline_manager.function_timeline.updaters[-1].time.start)
    before, after, later = _x([end - 1e-3, end + 1e-3, end + 0.2], mob)
    assert before == pytest.approx(end - start, abs=5e-3)
    assert after == pytest.approx(end - start, abs=5e-3)
    assert later == pytest.approx(end - start, abs=5e-3)
    assert mob.scene.timeline_manager.unsettled_removals is None


def _off(write):
    def instantly(mob, other):
        with Off():
            write(mob, other)

    return instantly


def _climb_again(mob, _other):
    updater = mob.add_updater(lambda m, t: m.move(UP * t))
    mob.scene.wait(1)
    mob.remove_updater(updater)
    mob.move(LEFT)


_AFTERWARDS = {
    "nothing": lambda mob, other: None,
    "move": lambda mob, other: mob.move(UP),
    "move_to": lambda mob, other: mob.move_to(UP * 2),
    "move_to along an arc": lambda mob, other: mob.move_to(UP * 2, arc_angle=90),
    "set_x": lambda mob, other: setattr(mob, "x", 5.0),
    "move_next_to": lambda mob, other: mob.move_next_to(other, DOWN),
    "another Mob next to it": lambda mob, other: other.move_next_to(mob, UP),
    "rotate about a point": lambda mob, other: mob.rotate(90, OUT, about=RIGHT),
    "scale": lambda mob, other: mob.scale(2),
    "set_scale": lambda mob, other: mob.set_scale(2),
    "look_at": lambda mob, other: mob.look_at(UP * 5),
    "instant move": _off(lambda mob, other: mob.move(UP)),
    "instant move_to": _off(lambda mob, other: mob.move_to(UP * 2)),
    "another updater": _climb_again,
    "clone": lambda mob, other: mob.clone().move(UP),
    "become": lambda mob, other: mob.become(Circle(add_to_scene=False)).move(UP),
    "wave_color": lambda mob, other: mob.wave_color(RED),
    "new Group": lambda mob, other: Group(mob, other).scale(2),
    "arrange_in_line": lambda mob, other: Group(mob, other).arrange_in_line(RIGHT),
    "despawn": lambda mob, other: mob.despawn(),
}


def _all_states(times, afterwards, scale, runtime=7.0):
    """Every attribute of the Scene at ``times``: two seconds of updater and
    ``afterwards`` in a block stretched to ``runtime``, or (given the ``scale``
    that stretches it by) with the same timing written out, so that nothing
    before the removal is rescaled.
    """
    SceneManager.reset()
    scene = SceneManager.instance().current_scene
    other = Circle(radius=0.4).move(LEFT * 3).spawn(animate=False)
    mob = Square().spawn(animate=False)

    def glide_and_fade(m, t):
        m.set(location=RIGHT * t, opacity=1 - 0.1 * t)

    def record(wait):
        updater = mob.add_updater(glide_and_fade)
        scene.wait(wait)
        mob.remove_updater(updater)

    if scale is None:
        with _seq(runtime):
            record(2)
            afterwards(mob, other)
            scene.wait(1)
    else:
        record(2 * scale)
        with _seq(runtime - 2 * scale):
            afterwards(mob, other)
            scene.wait(1)
    timeline = scene.timeline_manager
    with Off(
        record_attr_modifications=False, record_funcs=False, priority_level=math.inf
    ):
        timeline.set_state_to_times(torch.tensor(times, dtype=torch.float32))
        states = {
            attr: values.active_state[:, : values.pointer].clone()
            for attr, values in timeline.attr_to_timeline.items()
        }
    timeline.clear_buffers()
    return states


def _natural_length(afterwards):
    SceneManager.reset()
    scene = SceneManager.instance().current_scene
    other = Circle(radius=0.4).spawn(animate=False)
    mob = Square().spawn(animate=False)
    with Seq() as block:
        updater = mob.add_updater(_glide)
        scene.wait(2)
        mob.remove_updater(updater)
        afterwards(mob, other)
        scene.wait(1)
    return block.timespan.original_end - block.timespan.original_start


@pytest.mark.fast
@pytest.mark.parametrize("afterwards", _AFTERWARDS.values(), ids=_AFTERWARDS)
def test_what_follows_a_removal_in_a_rescaled_block_starts_where_the_updater_ended(
    afterwards,
):
    """What the block does after the removal was recorded from the state the
    updater had not yet reached. It has to come out as if the block had been
    written with its final timing: a ``move`` goes on from where the Mob now is,
    a ``move_to`` still ends where the line said, and a Mob placed next to it
    is next to it.
    """
    # Off the edges of every animation, where a rounding of the time decides.
    times = [0.113 + 0.237 * index for index in range(31)]
    scale = 7.0 / _natural_length(afterwards)
    expected = _all_states(times, afterwards, scale)
    actual = _all_states(times, afterwards, None)
    assert actual.keys() == expected.keys()
    for attr, values in expected.items():
        assert actual[attr].shape == values.shape, attr
        assert (actual[attr] - values).abs().max() < 2e-3, attr


_RUNNING = {
    "move": lambda mob: mob.move(UP * 1.5),
    "rotate": lambda mob: mob.rotate(70, OUT),
    "scale": lambda mob: mob.scale(1.7),
}
_SPLITS = {
    "wave_color": lambda mob: mob.wave_color(RED),
    "detach_history": lambda mob: mob.detach_history(),
    "become": lambda mob: mob.become(Circle(add_to_scene=False)),
}


@pytest.mark.parametrize("context", [Sync, lambda: Lag(0.4)], ids=["Sync", "Lag"])
@pytest.mark.parametrize("split", _SPLITS.values(), ids=_SPLITS)
@pytest.mark.parametrize("animate", _RUNNING.values(), ids=_RUNNING)
def test_an_animation_carried_over_a_split_is_corrected_with_a_removal_before_it(
    animate, split, context
):
    """A Mob whose rows are split while it moves goes on moving from what the
    rows held at the split (``carried_rows.py``), which the removal corrects.
    """

    def afterwards(mob, _other):
        with context():
            animate(mob)
            split(mob)

    times = [0.113 + 0.237 * index for index in range(31)]
    expected = _all_states(times, afterwards, 7.0 / _natural_length(afterwards))
    actual = _all_states(times, afterwards, None)
    for attr, values in expected.items():
        assert actual[attr].shape == values.shape, attr
        assert (actual[attr] - values).abs().max() < 2e-3, attr


def test_become_with_other_parts_after_a_removal_in_a_rescaled_block_is_continuous():
    """``become`` lays the parts it adds out around the Mob as it stands, which
    no recorded edit says. A follower with a different number of parts must
    start its morph where the updater left it.
    """
    group = Group([Square(), Circle().move(RIGHT * 2)]).spawn(animate=False)
    with _seq(6):
        updater = group.add_updater(lambda m, t: m.move(RIGHT * t))
        group.scene.wait(1)
        group.remove_updater(updater)
        group.become(
            Group(
                [Circle(add_to_scene=False) for _ in range(3)],
                add_to_scene=False,
            )
        )
    group.scene.wait(1)
    end = _removal_time()
    history = [
        clone
        for entries in group.scene.timeline_manager._updater_history_clones.values()
        for original, clone in entries
        if original is group
    ]
    ran = end - float(
        group.scene.timeline_manager.function_timeline.updaters[-1].time.start
    )
    (before,) = _x([end - 1e-3], history[0])
    (after,) = _x([end + 1e-3], group)
    assert ran == pytest.approx(3.0, abs=1e-4)
    # The Group's own row, in the middle of its members.
    assert before == pytest.approx(1.0 + ran, abs=5e-3)
    assert after == pytest.approx(before, abs=1e-2)


def test_become_another_kind_after_a_removal_in_a_rescaled_block_is_continuous():
    """A flat shape becomes a solid through a triangle mesh made from where it
    stands, a new Mob that has to start where the updater left the old one.
    """
    square = Square().spawn(animate=False)
    with _seq(6):
        updater = square.add_updater(_glide)
        square.scene.wait(1)
        square.remove_updater(updater)
        square.become(Sphere(radius=0.4, add_to_scene=False))
    square.scene.wait(1)
    end = _removal_time()
    (mesh,) = [
        actor for actor in square.scene.actors if type(actor).__name__ == "PNMesh"
    ]
    # The outline fades before the mesh takes over.
    start = float(mesh.lifespan.start())
    assert start > end
    corners = _materialize([start + 1e-3], mesh)[0, :, 0]
    middle = (corners.min() + corners.max()) / 2
    assert end == pytest.approx(3.0, abs=1e-4)
    assert float(middle) == pytest.approx(end, abs=2e-2)


def test_an_updater_following_another_is_corrected_with_it():
    """The state a removed updater left is read from the whole chain at the time
    the removal ends up at, not only its own updater.
    """
    leader = Mob().spawn(animate=False)
    follower = Mob().spawn(animate=False)
    with _seq(8):
        leading = leader.add_updater(_glide)
        following = follower.add_updater(
            lambda m, _t: m.set(location=leader.location + UP)
        )
        leader.scene.wait(1)
        follower.remove_updater(following)
        leader.scene.wait(1)
        leader.remove_updater(leading)
    leader.scene.wait(1)
    assert _x([3.9, 4.1, 8.5], follower) == pytest.approx([3.9, 4.0, 4.0], abs=1e-3)
    assert _x([4.1, 7.9, 8.5], leader) == pytest.approx([4.1, 7.9, 8.0], abs=1e-3)


def test_a_removal_in_a_block_that_raises_is_forgotten_with_it():
    """An inner block that raises takes its recording back, its removals
    included; those of the block around it are still corrected.
    """
    mob = Mob().spawn(animate=False)
    other = Mob().spawn(animate=False)

    def fail_halfway():
        with Seq(runtime=3):
            mob.move(UP)
            other.remove_updater(other.add_updater(_glide))
            raise ValueError("stop")

    with _seq(6):
        updater = mob.add_updater(_glide)
        mob.scene.wait(1)
        mob.remove_updater(updater)
        with pytest.raises(ValueError, match="stop"):
            fail_halfway()
        mob.scene.wait(1)
    mob.scene.wait(1)
    assert _x([2.9, 3.1, 6.5], mob) == pytest.approx([2.9, 3.0, 3.0], abs=1e-3)
    assert _x([2.9, 6.5], other) == pytest.approx([0.0, 0.0], abs=1e-6)
    assert mob.scene.timeline_manager.unsettled_removals is None


def test_a_removal_the_rescale_does_not_change_keeps_its_recording():
    """An updater that does not depend on the time left the right state at the
    line already: nothing is recorded again.
    """
    mob = Mob().spawn(animate=False)
    timeline = mob.scene.timeline_manager
    with _seq(6):
        updater = mob.add_updater(lambda m, _t: m.set(location=RIGHT * 2))
        mob.scene.wait(1)
        mob.remove_updater(updater)
        mob.move(UP)
        edits = [
            (id(edit), edit.values.clone())
            for edit in timeline.attr_to_timeline["location"].edits
        ]
        # Only the rows in use: the buffer's spare ones are uninitialized memory,
        # which can hold a NaN, and that equals nothing.
        used = timeline.attr_to_timeline["location"].pointer
        authored = timeline.attr_to_timeline["location"].current_state[:, :used].clone()
    kept = timeline.attr_to_timeline["location"].edits
    assert [id(edit) for edit in kept] == [identity for identity, _ in edits]
    for edit, (_, values) in zip(kept, edits):
        assert torch.equal(edit.values, values)
    assert timeline.attr_to_timeline["location"].pointer == used
    assert torch.equal(
        timeline.attr_to_timeline["location"].current_state[:, :used], authored
    )

"""Tests that updaters read, and leave, each Mob as it is drawn when it morphs.

Run directly:
.venv/Scripts/python.exe -m pytest tests/unit_tests/test_updaters_across_morphs.py -q

``become`` and ``detach_history`` give a Mob new timeline rows and leave the
earlier frames to a hidden clone. An updater runs again for every frame, so one
that reads the Mob has to find that clone in the frames it covers, however it
holds the Mob; and a Mob whose own updater moved it morphs from where the
updater had brought it. These are logic-level checks, with no rendering.
"""

import math
import warnings

import pytest
import torch

from algan import (
    Circle,
    DecimalNumber,
    Dot,
    Group,
    Sphere,
    Square,
    Star,
    Text,
    TracedPath,
)
from algan.animation_timeline.animation_contexts import Off, Seq
from algan.constants import easings
from algan.constants.spatial import LEFT, RIGHT, UP
from algan.errors import DespawnedMobWarning
from algan.scene_manager import SceneManager


@pytest.fixture(autouse=True)
def fresh_scene():
    SceneManager.reset()


def _positions(mob, times):
    """``(x, y)`` of ``mob``'s centre at each of ``times``."""
    timeline = mob.scene.timeline_manager
    with Off(
        record_attr_modifications=False, record_funcs=False, priority_level=math.inf
    ):
        timeline.set_state_to_times(torch.tensor(times, dtype=torch.float32))
        centers = mob.get_center().clone()
    timeline.clear_buffers()
    return centers.view(len(times), -1)[:, :2]


def _pair(size=0.3):
    return Group(
        Square().scale(size).move(LEFT * 0.5), Square().scale(size).move(RIGHT * 0.5)
    )


# What the followed Mob is, and what it becomes: the same Mob on new rows, a Mob
# of another kind, a Group with other parts, and glyphs.
MORPHS = {
    "same kind": (lambda: Square().scale(0.3), lambda: Circle().scale(0.3)),
    "dissolve": (lambda: Square().scale(0.3), lambda: Star().scale(0.3)),
    "mesh": (lambda: Square().scale(0.3), lambda: Sphere(radius=0.3)),
    "group": (lambda: Group(Square().scale(0.3)), _pair),
    "text": (lambda: Text("o"), lambda: Text("oxo")),
    "number": (lambda: DecimalNumber(8), lambda: DecimalNumber(88)),
}


@pytest.mark.parametrize("morph", MORPHS)
def test_a_follower_tracks_a_mob_in_the_frames_before_it_morphs(morph):
    """The updater reads a variable that ``become``'s result is assigned to."""
    make, make_target = MORPHS[morph]
    leader = make().spawn(animate=False)
    start = leader.get_center().view(-1)[0].item()
    follower = Dot().spawn(animate=False)
    follower.add_updater(lambda mob, t: mob.move_to(leader.get_center() + UP))
    with Seq(easing=easings.linear):
        leader.move(RIGHT * 2)
        target = make_target()
        target.move(leader.get_center() - target.get_center())
        leader = leader.become(target)
        leader.move(LEFT * 4)

    x = _positions(follower, [0, 0.5, 1.5, 2.5])[:, 0]
    expected = torch.tensor([0.0, 1.0, 2.0, 0.0]) + start
    # A number's centre counts the sign it is not showing, so it drifts a little.
    torch.testing.assert_close(x.cpu(), expected, atol=0.1, rtol=0)


@pytest.mark.parametrize("held", ["variable", "bound method", "argument", "group"])
def test_a_follower_finds_the_history_of_a_mob_however_it_holds_it(held):
    leader = Dot().spawn(animate=False)
    group = Group(leader)
    read_center = leader.get_center
    follower = Dot().spawn(animate=False)
    if held == "argument":
        follower.add_updater(lambda mob, t, x: mob.move_to(x.get_center()), leader)
    else:
        source = {
            "variable": lambda: leader.get_center(),
            "bound method": read_center,
            "group": lambda: group[0].get_center(),
        }[held]
        follower.add_updater(lambda mob, t: mob.move_to(source()))
    with Seq(easing=easings.linear):
        leader.move(RIGHT)
        leader.detach_history()
        leader.move(UP)
        leader.detach_history()
        leader.move(RIGHT)

    torch.testing.assert_close(
        _positions(follower, [0.5, 1.5, 2.5]).cpu(),
        torch.tensor([[0.5, 0.0], [1.0, 0.5], [1.5, 1.0]]),
        atol=1e-3,
        rtol=0,
    )
    # Looking at the past leaves the Mob as the script has it.
    torch.testing.assert_close(
        leader.get_center().view(-1).cpu(), (RIGHT * 2 + UP).cpu()
    )
    assert type(leader) is Dot


def test_a_group_updater_covers_a_member_before_it_was_replaced():
    guide = Dot().spawn(animate=False)
    group = Group(Square().scale(0.3)).spawn(animate=False)
    group.add_updater(lambda mob, t: mob.move_to(guide.get_center()))
    member = group[0]
    with Seq(easing=easings.linear):
        guide.move(RIGHT * 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            member.become(Star().scale(0.3))
    clone = group.scene.timeline_manager._updater_history_clones[member.id][0][1]
    x = _positions(clone, [0, 0.5, 0.9])[:, 0]
    torch.testing.assert_close(
        x.cpu(), torch.tensor([0.0, 1.0, 1.8]), atol=0.02, rtol=0
    )


def test_a_trail_follows_a_variable_that_is_reassigned_by_become():
    leader = Square().scale(0.3).spawn(animate=False)
    trail = TracedPath(lambda: leader.get_center(), sample_interval=0.25)
    trail.spawn(animate=False)
    with Seq(easing=easings.linear):
        leader.move(RIGHT * 2)
        target = Star().scale(0.3)
        target.move(leader.get_center() - target.get_center())
        leader = leader.become(target)
    timeline = trail.scene.timeline_manager
    with Off(
        record_attr_modifications=False, record_funcs=False, priority_level=math.inf
    ):
        timeline.set_state_to_times(torch.tensor([0.5]))
        points = trail._trace_points.clone()
    timeline.clear_buffers()
    xs = points.reshape(-1, 3)[:, 0]
    assert xs.min().item() == pytest.approx(0, abs=0.02)
    assert xs.max().item() == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("morph", ["dissolve", "mesh", "group", "text", "number"])
def test_a_mob_morphs_from_where_its_updater_brought_it(morph):
    """It jumped back to where it was when the updater was added."""
    make, make_target = MORPHS[morph]
    guide = Dot().spawn(animate=False)
    label = make().spawn(animate=False)
    label.add_updater(lambda mob, t: mob.move_to(guide.get_center()))
    guide.move(RIGHT * 2)
    target = make_target()
    target.move(guide.get_center() - target.get_center())
    with pytest.warns(DespawnedMobWarning, match="updater on .* stops here"):
        result = label.become(target)
    guide.move(LEFT * 4)

    # The target is where the updater brought the Mob, so nothing should move.
    x = _positions(result, [1.001, 1.3, 2, 3])[:, 0]
    torch.testing.assert_close(x.cpu(), torch.full((4,), 2.0), atol=0.1, rtol=0)


def test_an_updater_goes_on_when_the_mob_is_kept_or_its_updater_was_removed():
    guide = Dot().spawn(animate=False)
    label = Square().scale(0.3).spawn(animate=False)
    label.add_updater(lambda mob, t: mob.move_to(guide.get_center()))
    guide.move(RIGHT * 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert label.become(Circle().scale(0.3)) is label
        guide.move(LEFT * 2)
        assert _positions(label, [2.999])[0, 0].item() == pytest.approx(0, abs=0.02)
        label.remove_all_updaters()
        label.become(Star().scale(0.3))

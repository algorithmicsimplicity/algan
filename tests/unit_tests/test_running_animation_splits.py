"""A Mob whose rows change mid-animation goes on with that animation.

``wave_color``, ``become`` and ``detach_history`` give a Mob new timeline rows
and leave the old ones to a hidden clone. An animation still running on the old
rows -- ``Sync`` and ``Lag`` run others alongside -- used to carry on there,
unseen, while the Mob itself stood where the animation would leave it.
"""

from __future__ import annotations

import pytest
import torch

from algan import (
    GREEN,
    OUT,
    PREVIEW,
    RED,
    RIGHT,
    UP,
    Circle,
    DecimalNumber,
    Group,
    Lag,
    Off,
    Scene,
    Seq,
    Sphere,
    Square,
    Sync,
    Text,
)
from algan.animation_timeline.carried_rows import follow_replaced_rows
from algan.errors import UnsupportedFeatureError

MOBS = {
    "square": Square,
    "text": lambda: Text("Hello"),
    "group": lambda: Group(Square(), Circle()).arrange_in_line(RIGHT),
    "sphere": lambda: Sphere(radius=0.6, grid_height=5),
}
SPLITS = {
    "wave_color": lambda mob: mob.wave_color(RED),
    "detach_history": lambda mob: mob.detach_history(),
    "become": lambda mob: mob.become(mob.clone(add_to_scene=False)),
}
MOVES = {
    "move": lambda mob: mob.move(RIGHT * 2),
    "rotate": lambda mob: mob.rotate(80, OUT),
    "scale": lambda mob: mob.scale(0.3),
}


def _drawn_boxes(build, animate, then=None, *, context=Sync, seconds=1.0):
    """The box of lit pixels, in fractions of the frame, at 10 frames a second."""
    settings = PREVIEW.set(resolution=(160, 90), frames_per_second=10)
    with Scene(settings) as scene:
        with Off():
            mob = build().spawn()
        with context():
            animate(mob)
            if then is not None:
                then(mob)
        frames = torch.cat(
            [part.cpu() for part in scene.get_frames(0, int(seconds * 10))]
        )
    boxes = []
    for lit in frames[..., :3].float().amax(-1) > 40:
        rows, columns = lit.nonzero(as_tuple=True)
        assert rows.numel(), "nothing was drawn"
        boxes.append(
            [rows.min(), rows.max(), columns.min(), columns.max()],
        )
    return torch.tensor(boxes).float() / 90


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("move", MOVES)
@pytest.mark.parametrize("mob", MOBS)
def test_an_animation_goes_on_over_a_split_made_as_it_starts(mob, move, split):
    alone = _drawn_boxes(MOBS[mob], MOVES[move])
    with_split = _drawn_boxes(MOBS[mob], MOVES[move], SPLITS[split])
    assert (alone - with_split).abs().max() < 0.04


@pytest.mark.parametrize("split", SPLITS)
def test_an_animation_goes_on_over_a_split_made_half_way(split):
    build = MOBS["text"]
    alone = _drawn_boxes(build, MOVES["move"], context=lambda: Lag(0.4))
    with_split = _drawn_boxes(
        build, MOVES["move"], SPLITS[split], context=lambda: Lag(0.4)
    )
    assert (alone - with_split).abs().max() < 0.04


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(lambda: Text("Hello you"), id="more_glyphs"),
        pytest.param(lambda: DecimalNumber(3.5), id="number"),
        pytest.param(lambda: Group(Square(), Circle(), Square()), id="group"),
        pytest.param(lambda: Sphere(radius=0.6, grid_height=5), id="surface"),
    ],
)
def test_parts_a_morph_adds_travel_with_the_move_it_was_started_in(target):
    """The morph with the move is the morph alone, displaced as the move goes."""

    def morph(mob):
        mob.become(target().scale(0.4).move_to(mob.get_center()))

    def build():
        return Text("Hi")

    move = _drawn_boxes(Square, lambda mob: mob.move(UP * 1.5))
    morphed = _drawn_boxes(build, morph)
    both = _drawn_boxes(build, lambda mob: mob.move(UP * 1.5), morph)
    expected = morphed[:, :2] + (move - move[:1])[:, :2]
    assert (both[:, :2] - expected).abs().max() < 0.05


@pytest.mark.parametrize("attribute", ["color", "opacity", "location"])
def test_every_attribute_in_flight_is_followed(attribute):
    times = torch.linspace(0, 0.95, 9)
    states = []
    for split in (False, True):
        with Scene() as scene:
            with Off():
                square = Square().spawn()
            with Sync():
                square.set(color=GREEN, opacity=0.2)
                square.move(RIGHT)
                if split:
                    square.detach_history()
            scene.timeline_manager.set_state_to_times(times)
            states.append(getattr(square, attribute).clone())
    assert torch.allclose(states[0], states[1], atol=1e-5)
    assert (states[0][0] - states[0][-1]).abs().max() > 0.1


def test_what_is_recorded_after_the_split_builds_on_what_is_carried_over():
    """The end of the block is where both animations leave the Mob."""
    ends = []
    for split in (False, True):
        with Scene() as scene:
            with Off():
                square = Square().spawn()
            with Sync():
                square.move(RIGHT)
                if split:
                    square.detach_history()
                square.move(UP)
            square.rotate(45, OUT)
            scene.timeline_manager.set_state_to_times(torch.tensor([0.5, 0.99, 2.0]))
            ends.append(square.location.clone())
    assert torch.allclose(ends[0], ends[1], atol=1e-5)


def _first_branch_moves(first, second, split):
    with Sync():
        with Seq(runtime=3):
            second.move(RIGHT)
        with Seq():
            Scene.wait(4)
            first.detach_history()
        with Seq():
            # Recorded after a later split, by which the move was over.
            Scene.wait(1)
            if split:
                second.detach_history()


def _split_in_a_block_that_is_sped_up(first, second, split):
    with Sync():
        second.move(RIGHT)
        with Seq(runtime=0.5):
            # At 2 seconds as it is recorded, at 0.5 once the block closes.
            Scene.wait(2)
            if split:
                second.detach_history()


def _split_in_a_block_that_is_slowed_down(first, second, split):
    with Sync():
        second.move(RIGHT)
        with Seq(runtime=4):
            Scene.wait(0.1)
            if split:
                second.detach_history()
            Scene.wait(0.1)


@pytest.mark.parametrize(
    ("author", "after"),
    [
        (_first_branch_moves, [1.1, 1.5, 2.0, 2.9, 3.5]),
        (_split_in_a_block_that_is_sped_up, [0.51, 0.7, 0.9, 1.5]),
        (_split_in_a_block_that_is_slowed_down, [2.1, 3.0]),
    ],
)
def test_what_is_running_is_judged_by_when_things_end_up_happening(author, after):
    places = []
    for split in (False, True):
        with Scene() as scene:
            with Off():
                first, second = Circle().spawn(), Square().spawn()
            author(first, second, split)
            scene.timeline_manager.set_state_to_times(torch.tensor(after))
            places.append(second.location.clone())
    assert torch.allclose(places[0], places[1], atol=1e-5)


def test_a_split_with_nothing_running_records_no_carrying_over():
    with Scene() as scene:
        square = Square().spawn()
        square.move(RIGHT)
        square.wave_color(RED)
        with Sync():
            # Another Mob's animation is none of this one's business.
            Circle().spawn()
            square.detach_history()
        with Seq():
            square.move(UP)
            square.detach_history()
        with Sync(), Seq(runtime=0.5):
            square.move(UP)
            square.detach_history()
        events = scene.timeline_manager.function_timeline.function_applications
        assert not any(event.function is follow_replaced_rows for event in events)


@pytest.mark.parametrize("before", ["Hi", "Hello you"])
def test_morphing_in_place_keeps_the_animation_before_it(before):
    """A finished move played nowhere once a morph gave the Mob more points."""

    def build():
        return Text(before)

    def morph(text):
        result = text.become(
            Text("Hello").move_to(text.get_center()), detach_history=False
        )
        assert result is text

    alone = _drawn_boxes(build, MOVES["move"], context=Seq)
    then_morphed = _drawn_boxes(build, MOVES["move"], morph, context=Seq)
    assert (alone - then_morphed).abs().max() < 0.04


def test_a_part_of_a_text_cannot_be_split_or_reshaped_in_place():
    """Both used to break the whole text, which failed only once rendered."""
    with Scene():
        text = Text("ab cd").spawn()
        with pytest.raises(UnsupportedFeatureError, match="Call it on the whole Mob"):
            text[0].detach_history()
        with pytest.raises(UnsupportedFeatureError, match="leave detach_history out"):
            text[0].become(Text("W")[0], detach_history=False)

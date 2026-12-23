"""Animating a Mob that has left the video says so.

``mob.become(other)`` usually puts a new Mob on screen and retires ``mob``.
A script that throws the returned Mob away goes on animating the retired one:
every call is recorded, takes its second and draws nothing, and a second
``become`` leaves the first result on screen for good.
"""

from __future__ import annotations

import linecache
import warnings

import pytest
import torch

from algan import (
    DOWN,
    OUT,
    RED,
    RIGHT,
    UP,
    Circle,
    Group,
    Off,
    Scene,
    Sphere,
    Square,
    Sync,
    Text,
    Triangle,
)
from algan.errors import DespawnedMobWarning


@pytest.fixture
def scene():
    with Scene() as active:
        yield active


def _text_of_the_one_warning(caught, line):
    (warning,) = [w for w in caught if w.category is DespawnedMobWarning]
    assert warning.filename == __file__
    assert linecache.getline(__file__, warning.lineno).strip() == line
    return str(warning.message)


def test_moving_a_mob_that_become_replaced(scene):
    group = Group(Square(), Circle()).spawn()
    group.become(Circle(add_to_scene=False))
    with pytest.warns(DespawnedMobWarning) as caught:
        group.rotate(90, OUT)
    # Once is enough.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DespawnedMobWarning)
        group.move(RIGHT)
    message = _text_of_the_one_warning(caught, "group.rotate(90, OUT)")
    assert "rotate() on Group draws nothing" in message
    assert "become() replaced it with the Mob it returned, a Circle" in message
    assert "mob = mob.become(other)" in message


def test_setting_an_attribute_of_a_mob_that_become_replaced(scene):
    group = Group(Square(), Circle()).spawn()
    square = group[0]
    group.become(Text("a", add_to_scene=False))
    with pytest.warns(DespawnedMobWarning) as caught:
        group.color = RED
    _text_of_the_one_warning(caught, "group.color = RED")
    # A member kept from before went with it.
    if square.is_despawned():
        with pytest.warns(DespawnedMobWarning, match="become"):
            square.color = RED


def test_becoming_twice_without_keeping_the_result(scene):
    text = Text("ab").spawn()
    text.become(Text("cd", add_to_scene=False))
    with pytest.warns(DespawnedMobWarning) as caught:
        text.become(Triangle(add_to_scene=False))
    message = _text_of_the_one_warning(
        caught, "text.become(Triangle(add_to_scene=False))"
    )
    assert "stays on screen beside the new shape" in message


def test_despawning_a_mob_that_become_replaced(scene):
    text = Text("ab").spawn()
    result = text.become(Text("cd", add_to_scene=False))
    with pytest.warns(DespawnedMobWarning) as caught:
        text.despawn()
    message = _text_of_the_one_warning(caught, "text.despawn()")
    assert "which stays on screen" in message
    assert not result.is_despawned()


def test_animating_a_despawned_mob(scene):
    square = Square(name="box").spawn()
    square.despawn()
    with pytest.warns(DespawnedMobWarning) as caught:
        square.move(UP)
    message = _text_of_the_one_warning(caught, "square.move(UP)")
    assert "Animating Square 'box' draws nothing: it has been despawned" in message
    assert "become" not in message


def test_what_is_still_on_screen_does_not_warn(scene):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DespawnedMobWarning)

        text = Text("abc").spawn()
        text = text.become(Square(add_to_scene=False))
        text = text.become(Text("xy", add_to_scene=False))
        text.move(UP)
        text[0].move(DOWN)

        # The same kind of primitive stays the same Mob.
        circle = Circle().spawn()
        circle.become(Square(add_to_scene=False))
        circle.move(UP)

        # The group that holds what a member became still draws it.
        group = Group(Text("a"), Text("b")).spawn()
        group[0].become(Circle(add_to_scene=False))
        group.move(UP)

        # A container that left, with a live Mob attached to it since.
        empty = Group(Square()).spawn()
        empty.despawn()
        empty.add_children(Circle().spawn())
        empty.move(UP)

        # Leaving and moving at once: the exit has not finished.
        square = Square().spawn()
        word = Text("abc").spawn()
        with Sync():
            square.despawn()
            square.move(UP)
            word[0].despawn()
            word[0].move(UP)
        word.move(UP)

        # Twice is harmless, and nothing is animated in Off().
        for mob in (text, circle, group, square, word):
            mob.despawn()
            mob.despawn()
        with Off():
            square.move(UP)


def test_an_updater_of_a_mob_that_left_does_not_warn(scene):
    square = Square().spawn()
    square.add_updater(lambda mob, t: mob.set_location(RIGHT * t))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DespawnedMobWarning)
        square.despawn()
        scene.wait(1)
        scene.timeline_manager.set_state_to_times(torch.tensor([0.5, 1.5]))
        scene.timeline_manager.clear_buffers()


def test_a_mob_that_could_not_keep_its_identity_through_a_morph(scene):
    """It returned itself, off screen, and nothing said what had happened."""
    square = Square().spawn()
    sphere = Sphere(radius=0.5, grid_height=5, add_to_scene=False)
    assert square.become(sphere, detach_history=False) is square
    with pytest.warns(DespawnedMobWarning) as caught:
        square.move(RIGHT)
    message = _text_of_the_one_warning(caught, "square.move(RIGHT)")
    assert "detach_history=False) could not turn it into another kind" in message
    assert "a new one, a Sphere" in message
    assert "Leave detach_history out." in message

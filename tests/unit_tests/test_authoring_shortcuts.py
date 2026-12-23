"""Authoring shortcuts leave what the long way round left.

Copying a Mob, writing an orientation it already has, and asking whether
anything under a Group has spawned each skip work whose result is known. These
tests hold each to the path it skips.
"""

from __future__ import annotations

import pytest
import torch

import algan.animation_timeline.timeline as timeline_module
import algan.manim as mn
from algan import (
    BLUE,
    OUT,
    RED,
    RIGHT,
    UP,
    Circle,
    Cube,
    DecimalNumber,
    Group,
    MeshStandardMaterial,
    Off,
    PointLight,
    Scene,
    Square,
    Text,
)
from algan.animatable_base.animatable import Animatable

SOURCES = {
    "square": Square,
    "text": lambda: Text("ab"),
    "number": lambda: DecimalNumber(2.5),
    "group": lambda: Group(Square(), Circle().move(RIGHT)),
    "cube": lambda: Cube().set_material(MeshStandardMaterial(color=RED, roughness=0.3)),
    "light": lambda: PointLight(location=UP),
    "glyph": lambda: Text("abc")[1],
    "manim": lambda: mn.VGroup(mn.Square(), mn.Circle()).arrange(RIGHT),
}


def _disable(monkeypatch, *names):
    monkeypatch.setattr(timeline_module, "_OPT_DISABLED", frozenset(names))


def _rows(mob):
    return [
        {name: getattr(part, name) for name in part.animatable_attrs}
        for part in mob.get_descendants()
    ]


def _assert_same_rows(one, other, tolerance):
    assert len(one) == len(other)
    for mine, theirs in zip(one, other):
        assert mine.keys() == theirs.keys()
        for name, value in mine.items():
            if not isinstance(value, torch.Tensor):
                assert value == theirs[name]
                continue
            assert value.shape == theirs[name].shape, name
            assert torch.allclose(value, theirs[name], atol=tolerance, rtol=0), name


@pytest.mark.parametrize("spawned", [False, True], ids=["unspawned", "spawned"])
@pytest.mark.parametrize("source", SOURCES.values(), ids=SOURCES.keys())
def test_a_clone_holds_what_the_setters_would_give_it(monkeypatch, source, spawned):
    with Scene():
        mob = source()
        mob.rotate(33, UP + RIGHT)
        mob.scale(0.7)
        mob.move(UP * 0.5)
        if spawned:
            mob.spawn(animate=False)
            mob.move(RIGHT)
        _disable(monkeypatch, "clonedattrs")
        long_way = mob.clone()
        _disable(monkeypatch)
        clone = mob.clone()

        _assert_same_rows(_rows(clone), _rows(long_way), 2e-6)
        assert [part.is_spawned() for part in clone.get_descendants()] == [
            part.is_spawned() for part in long_way.get_descendants()
        ]


def test_a_clone_is_exactly_where_its_source_is():
    with Scene():
        square = Square().rotate(33, UP + RIGHT).scale(0.7)
        clone = square.clone()

        assert torch.equal(clone.basis, square.basis)
        clone.move(RIGHT)
        assert not torch.equal(clone.location, square.location)


def test_an_orientation_written_over_itself_leaves_an_unspawned_mob_alone():
    with Scene():
        group = Group(Square().rotate(20, OUT), Circle().move(RIGHT))
        before = _rows(group)

        group.basis = group.basis
        group.scale_coefficient = group.scale_coefficient

        _assert_same_rows(_rows(group), before, 0)
        apart = group[1].location - group[0].location
        group.basis = group.basis * 2
        assert torch.allclose(
            group[1].location - group[0].location, apart * 2, atol=1e-6
        )


def test_an_orientation_written_over_itself_on_screen_still_takes_its_time():
    with Scene() as scene:
        square = Square().spawn(animate=False)
        context = scene.animation_manager.context
        start = float(context.timespan.current_time)

        square.basis = square.basis

        assert float(context.timespan.current_time) == pytest.approx(start + 1)


def test_a_group_built_one_mob_at_a_time_asks_each_member_once(monkeypatch):
    with Scene():
        members = [Square() for _ in range(40)]
        asked = []
        original = Animatable.is_spawned
        monkeypatch.setattr(
            Animatable,
            "is_spawned",
            lambda self: asked.append(id(self)) or original(self),
        )
        group = Group()
        for member in members:
            group.add(member)

        first = {id(member) for member in members[:10]}
        assert sum(each in first for each in asked) < 10 * 10


@pytest.mark.parametrize("depth", ["member", "part of a member"])
def test_a_group_knows_when_an_added_or_old_member_spawns(depth):
    with Scene():
        first = Group(Square(), Circle())
        group = Group(first)
        group.add(Square())
        assert not group.is_spawned_in_subtree()

        (first if depth == "member" else first[1]).spawn(animate=False)
        assert group.is_spawned_in_subtree()

        other = Group(Square())
        assert not other.is_spawned_in_subtree()
        with Off():
            shown = Square(color=BLUE).spawn()
        assert not other.is_spawned_in_subtree()
        other.add(shown)
        assert other.is_spawned_in_subtree()
        other.remove_child(shown)
        assert not other.is_spawned_in_subtree()

"""A Manim-compatibility Mob after ``become``, and the children users attach to one.

Such a Mob answers Manim's questions from a Manim object it keeps, and rebuilds
itself from that object at a Manim edit. Both have to hold what is on screen:
after a morph that is the target, and a child the user attached is nothing Manim
knows of.
"""

from __future__ import annotations

import pytest
import torch

import algan.manim as mn
from algan import (
    DOWN,
    LEFT,
    ORIGIN,
    OUT,
    RED,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Brace,
    Dot,
    Group,
    Line,
    MathTex,
    Matrix,
    NumberLine,
    Off,
    RegularPolygon,
    Scene,
    Square,
    Star,
)


@pytest.fixture
def scene():
    with Scene() as active:
        yield active


def _box(mob):
    """Lower-left and upper-right corner of what is drawn of ``mob``."""
    outlines = [
        part.control_points.location[0]
        for part in mob.get_descendants()
        if hasattr(part, "control_points") and float(part.opacity.max()) > 0
    ]
    points = torch.cat([o for o in outlines if float((o - o[:1]).norm()) > 1e-3])
    return torch.stack([points.amin(0), points.amax(0)])


def _center(mob):
    return mob.get_center().reshape(-1, 3)[0]


def _became(source, target, **kwargs):
    with Off():
        return source.spawn().become(target, **kwargs)


def _assert_same(got, wanted, atol=0.02):
    torch.testing.assert_close(
        torch.as_tensor(got, dtype=torch.float32).reshape(-1),
        torch.as_tensor(wanted, dtype=torch.float32).reshape(-1),
        atol=atol,
        rtol=0,
    )


# ---------------------------------------------------------------------------
# What a morphed Mob answers, and what the next Manim edit makes of it
# ---------------------------------------------------------------------------


def test_axes_that_became_others_plot_in_the_new_ranges(scene):
    """REGRESSION. They answered in the ranges they were built with."""

    def new():
        return Axes((0, 10), (0, 5))

    axes = _became(Axes((-1, 1), (-1, 1)), new())
    _assert_same(axes.c2p(5, 2), new().c2p(5, 2))
    _assert_same(
        _box(axes.plot(lambda x: x / 2)), _box(new().plot(lambda x: x / 2)), atol=0.03
    )


def test_a_number_line_that_became_another_counts_along_the_new_one(scene):
    line = _became(NumberLine((0, 2)), NumberLine((0, 10)))
    _assert_same(line.n2p(5), NumberLine((0, 10)).n2p(5))


def test_a_formula_that_became_a_longer_one_has_its_parts(scene):
    """REGRESSION. ``formula[2]`` raised, and scaling dropped the new letters."""

    def target():
        return MathTex("a", "b", "c")

    formula = _became(MathTex("x"), target())
    assert len(formula) == 3
    with Off():
        formula[2].move(UP)
        wanted = target()
        wanted[2].move(UP)
        _assert_same(_box(formula), _box(wanted))
        formula.scale(2)
        wanted.scale(2)
        _assert_same(_box(formula), _box(wanted), atol=0.03)
        formula.set_color_by_tex("b", RED)
    _assert_same(formula[1][0].color.reshape(-1)[:3], RED.reshape(-1)[:3])


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize(
    ("long", "short"),
    [
        (lambda: MathTex("a", "b", "c"), lambda: MathTex("a")),
        (lambda: Matrix([[1, 2], [3, 4]]), lambda: Matrix([[1]])),
    ],
    ids=["formula", "matrix"],
)
def test_what_lost_parts_is_measured_without_them(scene, long, short, in_place):
    """REGRESSION. Parts that had shrunk away still counted where they had stood:
    a formula of one letter was as wide as the three it came from, and centering
    it or putting something next to it went wrong accordingly.
    """
    kept = _became(
        long(),
        short().move(RIGHT * 3),
        **({"detach_history": False} if in_place else {}),
    )
    wanted = short().move(RIGHT * 3)
    assert len(kept) == len(wanted)
    _assert_same(kept.get_width(), wanted.get_width())
    _assert_same(_center(kept), _center(wanted))
    with Off():
        kept.scale(2)
        wanted.scale(2)
    _assert_same(_box(kept), _box(wanted), atol=0.03)


def test_a_part_that_shrank_away_is_not_brought_back(scene):
    """What a morph removed is no part of the result: writing the opacity of the
    whole used to reach it.
    """
    first, second = MathTex("a", "b"), MathTex("x")
    lost = first[1]
    formula = _became(first, second)
    with Off():
        formula.opacity = 0.5
    assert lost not in formula.get_descendants()
    assert lost.is_despawned()
    assert float(lost.opacity.max()) == 0


def test_a_shape_keeps_the_outline_it_took_through_a_manim_edit(scene):
    """REGRESSION. The two outlines have different numbers of curves, and scaling
    the star an arc had become drew an arc.
    """

    def target():
        return Star().move(RIGHT)

    with Off():
        star = mn.Arc().spawn().become(target())
        star.scale(2)
        # About the middle of its box, as every Mob from Manim is.
        wanted = target()
        middle = wanted.get_center()
        wanted.scale(2).move(middle - wanted.get_center())
    _assert_same(_box(star), _box(wanted), atol=0.03)


def test_a_line_from_manim_that_became_an_arrow_keeps_its_tip(scene):
    def target():
        return Arrow(LEFT, RIGHT * 2)

    arrow = _became(mn.Arc(), target())
    with Off():
        arrow.scale(2)
        wanted = target()
        wanted.scale(2)
    _assert_same(_box(arrow), _box(wanted), atol=0.03)
    _assert_same(arrow.get_end(), wanted.get_end())


def test_minimize_movement_does_not_pair_the_parts_of_a_dissolve(scene):
    """REGRESSION. The parts of what fades in start on one point, each as near
    to every other, and a pair of different kinds raised.
    """
    result = _became(Arrow(LEFT, UP), mn.Dodecahedron(), minimize_movement=True)
    assert result.is_spawned()


# ---------------------------------------------------------------------------
# Children the user attached
# ---------------------------------------------------------------------------


def _hosts():
    return {
        "arrow": lambda: Arrow(LEFT, RIGHT),
        "formula": lambda: MathTex("a", "b"),
        "packed": lambda: MathTex("a", "b", batch=True),
        "brace": lambda: Brace(Line(LEFT, RIGHT), DOWN),
    }


@pytest.mark.parametrize("host", list(_hosts()))
@pytest.mark.parametrize(
    ("edit", "carried"),
    [
        (lambda mob: mob.move(UP), lambda box, middle: box + UP),
        (lambda mob: mob.shift(LEFT), lambda box, middle: box + LEFT),
        (
            lambda mob: mob.stretch(2, 0),
            lambda box, middle: (
                (box - middle) * torch.tensor([2.0, 1.0, 1.0]) + middle
            ),
        ),
    ],
    ids=["move", "shift", "stretch"],
)
def test_an_attached_child_goes_where_an_edit_takes_its_parent(
    scene, host, edit, carried
):
    """REGRESSION. The child shrank to nothing: Manim's copy of the parent has no
    such part, and the edit morphed it away with the ones it had removed.
    """
    with Off():
        mob = _hosts()[host]()
        middle = _center(mob)
        label = Square().scale(0.2).move(UP * 2 + RIGHT)
        mob.add_children(label)
        mob.spawn()
        before = _box(label)
        edit(mob)
    assert label in mob.get_descendants()
    assert float(label.opacity.min()) == 1
    _assert_same(_box(label), carried(before, middle.cpu()))


def test_a_child_attached_to_a_part_goes_along_too(scene):
    with Off():
        formula = MathTex("a", "b").spawn()
        middle = _center(formula)
        mark = Square().scale(0.1).move(UP).spawn()
        formula[1].add_children(mark)
        before = _box(mark)
        formula.scale(2)
    _assert_same(_box(mark), (before - middle.cpu()) * 2 + middle.cpu())


def test_an_edit_that_grafts_new_parts_keeps_the_attached_child(scene):
    with Off():
        line = mn.Line(LEFT, RIGHT).spawn()
        label = Square().scale(0.2).move(UP).spawn()
        line.add_children(label)
        line.add_tip()
        line.move(UP)
    assert label in line.get_descendants()
    assert float(label.opacity.min()) == 1
    _assert_same(_center(label), UP * 2)


def test_an_attached_child_follows_an_arrow_an_updater_aims(scene):
    with Off():
        arrow = Arrow(LEFT, RIGHT)
        label = Square().scale(0.2).move(UP)
        arrow.add_children(label)
        arrow.spawn()
        end = Dot().move(RIGHT).spawn()
    arrow.add_updater(
        lambda mob, t: mob.put_start_and_end_on(LEFT, end.location.reshape(-1, 3)[0])
    )
    start = float(scene.animation_manager.context.timespan.current_time)
    end.move(RIGHT * 2)
    # Halfway between the arrow's ends, at -1 and from 1 to 3.
    for time, x in ((start, 0.0), (start + 0.5, 0.5), (start + 1, 1.0)):
        scene.timeline_manager.set_state_to_times(torch.tensor([time]))
        assert float(label.opacity.min()) == 1
        assert float(_center(label)[0]) == pytest.approx(x, abs=0.05)


def test_a_group_member_that_became_another_shape_is_edited_as_that(scene):
    """The members of a Group are morphed without a ``become`` of their own."""

    def target():
        return Group(Star().move(LEFT * 2), RegularPolygon(5).move(RIGHT * 2))

    with Off():
        group = Group(mn.Arc(), mn.Arc()).spawn().become(target())
        wanted = target()
        for mob in (group, wanted):
            mob[0].rotate(90, OUT)
            mob[0].move_to(ORIGIN)
    _assert_same(_box(group), _box(wanted), atol=0.1)

"""Manim idioms a ported script writes on a compatibility Mob, answered usefully.

Each case is a line verbatim Manim code is full of -- ``x.animate``,
``b.set_color(a.get_color())``, a corner radius taken from a width -- that the
compatibility layer used to answer with an opaque error or a silently wrong
picture. A feature test, outside the fast suite: each case breaks only when the
compatibility layer changes.
"""

from __future__ import annotations

import re

import cv2
import numpy as np
import pytest
import torch

import algan
import algan.manim as mn
from algan import (
    BLUE,
    DOWN,
    LEFT,
    ORIGIN,
    RED,
    RIGHT,
    SMOKE_TEST,
    UP,
    Arc,
    Axes,
    Group,
    Off,
    Scene,
    Square,
)
from algan.animatable_base.mob import _MANIM_METHOD_HINTS
from algan.errors import (
    AlganConfigurationError,
    UnsupportedFeatureError,
    UnsupportedFeatureWarning,
)
from algan.scene_manager import SceneManager
from algan.utils.manim_names import MANIM_NAME_HINTS, MANIM_SCENE_HINTS


@pytest.fixture(autouse=True)
def _fresh_scenes():
    SceneManager.reset()
    yield
    SceneManager.reset()


def _row(color):
    return color.reshape(-1, color.shape[-1])[0]


@pytest.mark.parametrize(
    "build",
    [lambda: Arc(angle=90), lambda: Axes(), lambda: mn.Square()],
    ids=["root Arc", "root Axes", "mn.Square"],
)
def test_animate_names_the_algan_spelling(build):
    """REGRESSION. ``.animate`` was delegated to Manim's ``_AnimationBuilder``,
    which ``functools.wraps`` could not wrap: ``TypeError: __annotations__ must
    be set to a dict object``. A native Square answers with the migration hint.
    """
    mob = build()
    with pytest.raises(AttributeError, match="Algan records animations"):
        mob.animate
    assert not hasattr(mob, "animate")


def test_matching_an_unfilled_mobs_color_keeps_the_target_visible():
    """REGRESSION. ``get_color`` on an unfilled compatibility Mob returned its
    fill row, whose alpha is the fill opacity of 0, so ``set_color`` with it
    made the target's stroke invisible.
    """
    arc = Arc(angle=90, color=RED)
    color = arc.get_color()
    torch.testing.assert_close(_row(color)[:3], _row(arc.stroke_color)[:3])
    assert float(_row(color)[4]) == 1.0
    square = mn.Square()
    square.set_color(color)
    stroke = _row(square.stroke_color)
    torch.testing.assert_close(stroke[:3], _row(RED)[:3])
    assert float(stroke[4]) == 1.0


def test_get_color_of_a_filled_mob_is_its_fill():
    square = mn.Square(color="#58C4DD", fill_color="#FC6255", fill_opacity=0.5)
    color = _row(square.get_color())
    torch.testing.assert_close(color[:3], _row(square.color)[:3])
    assert float(color[4]) == 1.0


def test_a_scalar_from_algan_reaches_manim_as_a_number():
    """REGRESSION. A ``(1, 1, 1)`` tensor such as ``get_width()`` reached Manim
    as a one-element array, and ``RoundedRectangle`` (which tests
    ``isinstance(corner_radius, float)``) failed with ``zip() argument 2 is
    longer than argument 1``.
    """
    width = Square().get_width()
    mob = algan.RoundedRectangle(corner_radius=width * 0.1)
    assert mob.manim_mobject.corner_radius == pytest.approx(0.2)


def _picture(scene, tmp_path):
    """One still, as RGB."""
    path = tmp_path / "still.png"
    scene.save_frame(str(path), SMOKE_TEST.set(resolution=(320, 180)), overwrite=True)
    return cv2.imread(str(path))[..., ::-1].astype(int)


@pytest.mark.parametrize("name", ["Cube", "Prism"])
def test_manims_flat_faced_solids_render(name, tmp_path):
    """REGRESSION. Manim gives each face of a ``Cube`` beveled joins, which a
    shaded shape's stroke cannot have, so any render of one raised.
    """
    with Scene(SMOKE_TEST) as scene:
        getattr(mn, name)().spawn(animate=False)
        assert (_picture(scene, tmp_path).max(-1) > 30).sum() > 200


def test_a_stroke_style_a_shaded_shape_cannot_have_is_reported():
    from algan.external_libraries import manim

    face = manim.Square(
        shade_in_3d=True,
        stroke_width=4,
        joint_type=manim.LineJointType.MITER,
    )
    warned = pytest.warns(UnsupportedFeatureWarning, match="round caps and joins")
    with Scene(SMOKE_TEST), warned:
        algan.ManimMob(face)


@pytest.mark.parametrize("build", [lambda: Square(), lambda: mn.Square()])
def test_manims_pivot_keywords_name_algans(build):
    mob = build()
    with pytest.raises(AlganConfigurationError, match="Pass `about=`"):
        mob.rotate(90, about_point=ORIGIN)
    with pytest.raises(AlganConfigurationError, match="get_edge_point"):
        mob.rotate(90, about_edge=LEFT)


@pytest.mark.parametrize("build", [lambda: Square(), lambda: Group(Square(), Arc())])
def test_the_recipe_for_scaling_about_a_point_does_that(build):
    """What ``scale(about_point=...)`` answers with has to work."""
    with Scene(SMOKE_TEST):
        mob = build().move(RIGHT * 2 + UP).spawn(animate=False)
        with pytest.raises(AlganConfigurationError, match="move it at the same time"):
            mob.scale(2, about_point=ORIGIN)
        parts = mob.get_descendants()
        before = [part.location.clone() for part in parts]
        k, p = 0.5, RIGHT
        with algan.Sync():
            mob.scale(k)
            mob.move_to(p + (mob.location - p) * k)
        for part, was in zip(parts, before):
            torch.testing.assert_close(part.location, p + (was - p) * k)


def test_the_setters_take_manims_keywords_or_say_what_to_write():
    square = Square()
    square.set_color(color=RED)
    torch.testing.assert_close(_row(square.color)[:3], _row(RED)[:3])
    with pytest.raises(AlganConfigurationError, match="Pass `recursive=`"):
        square.set_opacity(0.5, family=False)
    with pytest.raises(AlganConfigurationError, match=r"move_to\(\) has no"):
        square.move_to(ORIGIN, aligned_edge=LEFT)
    with pytest.raises(TypeError, match=r"set_color\(\) needs the value"):
        square.set_color()
    with pytest.raises(AlganConfigurationError, match=r"mob\.location"):
        square.move_to(Square())


def test_every_method_hint_names_something_that_exists():
    group = Group(Square())
    for name, hint in _MANIM_METHOD_HINTS.items():
        if name == "animate":
            # Quotes Manim's own ``self.play(mob.animate.shift(...))``.
            continue
        for called in re.findall(r"(\w+)\(", hint):
            assert hasattr(group, called) or hasattr(algan, called), (name, hint)


@pytest.mark.parametrize("graph", ["Graph", "DiGraph"])
@pytest.mark.parametrize("spawned", [True, False])
def test_a_graphs_edges_follow_a_new_layout(graph, spawned):
    """REGRESSION. Manim moves the edges in an updater its own renderer runs, so
    ``change_layout`` left them where the vertices had been.
    """
    with Scene(SMOKE_TEST):
        mob = getattr(mn, graph)([1, 2], [(1, 2)], layout="circular")
        if spawned:
            mob.spawn(animate=False)
        mob.change_layout({1: [-3, 1, 0], 2: [3, 1, 0]})
        edge = mob.edges[(1, 2)]
        start, end = (edge.get_edge_point(d).reshape(-1) for d in (LEFT, RIGHT))
        assert float(start[0]) == pytest.approx(-3, abs=0.15)
        assert float(end[0]) == pytest.approx(3, abs=0.15)
        assert float(edge.get_center().reshape(-1)[1]) == pytest.approx(1, abs=0.05)


def test_an_updater_keeps_a_graphs_edges_on_a_moving_vertex(tmp_path):
    """What the Manim import guide says to write."""
    with Scene(SMOKE_TEST.set(frames_per_second=10)) as scene:
        graph = mn.Graph([1, 2], [(1, 2)], layout={1: [-2, 0, 0], 2: [2, 0, 0]}).spawn(
            animate=False
        )
        graph.add_updater(lambda graph, t: graph.update_edges(graph))
        graph.vertices[1].move(UP * 2)
        frames = torch.cat([part.cpu() for part in scene.get_frames(0, 10)])
    lit = frames[..., :3].float().mean(-1) > 40
    middle = lit.shape[2] // 2
    heights = [np.nonzero(frame[:, middle].numpy())[0].mean() for frame in lit]
    # The middle of the edge rises half as far as the vertex, frame by frame.
    assert heights == sorted(heights, reverse=True)
    assert heights[0] - heights[-1] == pytest.approx(lit.shape[1] / 8, abs=1.5)


def test_a_variables_tracker_says_what_counts_instead():
    variable = mn.Variable(0, "x")
    with pytest.raises(UnsupportedFeatureError, match="use Algan's DecimalNumber"):
        variable.tracker
    variable.value.set_value(5)
    tracker = mn.from_manim(variable.manim_mobject.tracker)
    assert isinstance(tracker, mn.ValueTracker)
    assert tracker.get_value() == 0


@pytest.mark.parametrize("spawned", [True, False])
def test_a_path_built_up_a_line_at_a_time_is_drawn(spawned, tmp_path):
    """REGRESSION. A path begun with ``start_new_path`` was written back to Manim
    as a finished curve with a transparent stroke, so nothing added to it showed.
    """
    with Scene(SMOKE_TEST) as scene:
        path = mn.VMobject(color=RED)
        if spawned:
            path.spawn(animate=False)
        path.start_new_path(np.array([-2.0, 0, 0]))
        path.add_line_to(np.array([0.0, 1, 0]))
        path.start_new_path(np.array([1.0, 0, 0]))
        path.add_line_to(np.array([2.0, 1, 0]))
        path.spawn(animate=False)
        assert len(path.manim_mobject.points) == 8
        picture = _picture(scene, tmp_path)
    red = picture[..., 0] > picture[..., 2] + 60
    assert red[:, :160].sum() > 20
    assert red[:, 160:].sum() > 20


def _set_color(mob):
    mob.set_color(RED)


def _set_attribute(mob):
    mob.color = RED


def _color_a_group_of_it(mob):
    Group(mob).color = RED


@pytest.mark.parametrize("recolor", [_set_color, _set_attribute, _color_a_group_of_it])
def test_a_number_keeps_the_color_it_was_given_when_its_value_changes(recolor):
    """REGRESSION. Manim gives rebuilt digits the number's own style, which Algan
    never wrote back, so a red number turned white at its next value.
    """
    with Scene(SMOKE_TEST), Off():
        number = mn.Integer(5).spawn()
        recolor(number)
        number.set_value(1234)
        digits = [part for part in number.get_family() if part.has_points()]
        assert len(digits) >= 4
        for digit in number.submobjects:
            torch.testing.assert_close(_row(digit.color)[:3], _row(RED)[:3])
        recolored = number.set_color(BLUE).set_value(56)
        for digit in recolored.submobjects:
            torch.testing.assert_close(_row(digit.color)[:3], _row(BLUE)[:3])


def test_a_faded_number_stays_as_faded_through_several_values(tmp_path):
    with Scene(SMOKE_TEST) as scene, Off():
        number = mn.Integer(5).scale(4).spawn()
        number.set_opacity(0.5)
        half = _picture(scene, tmp_path).max()
        for value in (12, 3, 4567, 89):
            number.set_value(value)
            assert _picture(scene, tmp_path).max() == pytest.approx(half, abs=2)
        number.set_opacity(1)
        number.set_value(345)
        assert _picture(scene, tmp_path).max() > 250


def test_a_path_given_its_points_late_keeps_its_color_and_opacity():
    with Scene(SMOKE_TEST), Off():
        path = mn.VMobject()
        path.set_color(RED)
        path.set_opacity(0.5)
        path.set_points_as_corners([LEFT, UP, RIGHT, DOWN])
        stroke = _row(path.stroke_color)
        torch.testing.assert_close(stroke[:3], _row(RED)[:3])
        assert float(stroke[4]) * float(path.opacity) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("name", "answer"),
    [
        ("Create", "mob.spawn()"),
        ("ReplacementTransform", "mob.become(other)"),
        ("always_redraw", "mob.become(Line("),
        ("LaggedStart", "with Lag("),
        ("ThreeDScene", "with Scene()"),
        ("Indicate", "from algan import Indicate"),
        ("smooth", "easings.smooth"),
    ],
)
def test_a_manim_name_that_does_not_come_across_says_what_does(name, answer):
    with pytest.raises(AttributeError, match=re.escape(answer)):
        getattr(mn, name)


def test_a_name_nobody_knows_is_only_missing():
    with pytest.raises(AttributeError) as raised:
        mn.no_such_name
    assert str(raised.value) == "module 'algan.manim' has no attribute 'no_such_name'"
    assert not hasattr(Scene, "no_such_name")
    assert getattr(Scene.current(), "no_such_name", None) is None


@pytest.mark.parametrize("ask", [lambda: Scene, lambda: Scene.current()])
def test_manims_scene_methods_say_what_algan_writes(ask):
    with pytest.raises(AttributeError, match=re.escape("square.move(RIGHT)")):
        ask().play
    with pytest.raises(AttributeError, match=re.escape("mob.spawn(animate=False)")):
        ask().add


def test_every_manim_name_hint_names_something_that_exists():
    owners = (algan, Scene, Scene.current().get_camera(), algan.Text("a"))
    owners += (algan.DecimalNumber(0), Scene.current(), algan.SETTINGS.video)
    for table in (MANIM_NAME_HINTS, MANIM_SCENE_HINTS):
        for name, hint in table.items():
            assert not hasattr(mn if table is MANIM_NAME_HINTS else Scene, name), name
            for quoted in re.findall("`([^`]+)`", hint):
                for called in re.findall(r"(\w+)\(", quoted):
                    assert any(hasattr(owner, called) for owner in owners), (
                        name,
                        called,
                    )


def _flat(u, v):
    return np.array([u, v, 0.0])


def _swirl(point):
    return np.array([point[1], -point[0], 0.0])


_FIELD = {"x_range": [-1, 1, 1], "y_range": [-1, 1, 1]}


@pytest.mark.parametrize(
    "make",
    [
        lambda: mn.Surface(_flat, checkerboard_colors=False, resolution=2),
        lambda: mn.Cone(checkerboard_colors=False),
    ],
)
def test_a_surface_can_have_no_checkerboard(make):
    """REGRESSION. ``False`` was read as a color, and refused as one."""
    assert make().manim_mobject.checkerboard_colors is False


@pytest.mark.parametrize("cls", [mn.ArrowVectorField, mn.StreamLines])
def test_a_vector_fields_color_range_is_numbers(cls):
    """REGRESSION. Having "color" in their names, 0 and 2 became hex colors."""
    cls(_swirl, min_color_scheme_value=0, max_color_scheme_value=2, **_FIELD)


def test_several_colors_are_still_read_as_colors():
    surface = mn.Surface(_flat, checkerboard_colors=[RED, "#58C4DD"], resolution=2)
    names = [str(color) for color in surface.manim_mobject.checkerboard_colors]
    assert names == ["#FC6255", "#58C4DD"]
    mn.ArrowVectorField(_swirl, colors=[RED, BLUE], **_FIELD)

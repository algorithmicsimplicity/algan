"""Contracts of the indication animations.

These are the most-used "look here" helpers, and they share two failure modes
that produce no error at all:

* the helper geometry several of them build (``Flash``'s spokes, ``FocusOn``'s
  spotlight, ``Circumscribe``'s frame) has to be registered as an actor on the
  owning Scene -- the render loop iterates ``scene.actors`` rather than walking
  the hierarchy, so unregistered geometry is simply invisible;
* they each take an explicit ``runtime`` that must win over the enclosing
  context, and must leave the Mob in the state they found it (that is what
  makes them safe to drop into an existing animation).
"""

from __future__ import annotations

import warnings

import pytest
import torch

from algan import (
    ApplyWave,
    Blink,
    Circle,
    Circumscribe,
    Color,
    Cube,
    DecimalNumber,
    DrawBorderThenFill,
    Flash,
    FocusOn,
    Group,
    Indicate,
    Line,
    MathTex,
    NumberPlane,
    Off,
    Scene,
    Seq,
    ShowPassingFlash,
    ShowPassingFlashWithThinningStrokeWidth,
    Square,
    Sync,
    Wiggle,
)
from algan.constants.color import BLUE, PURE_GREEN
from algan.constants.spatial import RIGHT
from algan.errors import UnsupportedFeatureWarning


def _elapsed(scene):
    return float(scene.animation_manager.context.timespan.current_time)


def _state(mob, scene, times):
    scene.timeline_manager.set_state_to_times(torch.tensor(times))
    return (
        mob.location.clone(),
        mob.basis.clone(),
        mob.color.clone(),
        mob.scale_coefficient.clone(),
    )


@pytest.fixture
def scene():
    with Scene() as active:
        yield active


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "animation",
    [
        lambda mob: Indicate(mob, runtime=0.75),
        lambda mob: Wiggle(mob, n_wiggles=2, runtime=0.75),
        lambda mob: Circumscribe(mob, runtime=0.75),
        lambda mob: Flash(mob, num_lines=4, runtime=0.75),
        lambda mob: FocusOn(mob, runtime=0.75),
        lambda mob: ShowPassingFlash(mob, runtime=0.75),
        lambda mob: ShowPassingFlashWithThinningStrokeWidth(
            mob, n_segments=3, runtime=0.75
        ),
        lambda mob: ApplyWave(mob, runtime=0.75),
    ],
    ids=[
        "Indicate",
        "Wiggle",
        "Circumscribe",
        "Flash",
        "FocusOn",
        "ShowPassingFlash",
        "ShowPassingFlashWithThinningStrokeWidth",
        "ApplyWave",
    ],
)
def test_indication_runtime_wins_over_the_enclosing_context(scene, animation):
    with Off():
        square = Square(stroke_width=4).spawn()
    start = _elapsed(scene)
    with Seq(runtime=None):
        animation(square)
    assert _elapsed(scene) - start == pytest.approx(0.75, abs=1e-6)


def test_blink_runtime_comes_from_its_on_and_off_times(scene):
    with Off():
        square = Square().spawn()
    start = _elapsed(scene)
    Blink(square, time_on=0.2, time_off=0.1, blinks=2)
    # Two on/off cycles, plus a final "on" so the Mob is left visible.
    assert _elapsed(scene) - start == pytest.approx(0.2 * 3 + 0.1 * 2, abs=1e-6)


# --------------------------------------------------------------------------
# Helper geometry has to reach the renderer
# --------------------------------------------------------------------------
def _actors_of_type(scene, kind):
    return [actor for actor in scene.actors if type(actor) is kind]


def test_flash_registers_every_spoke_it_draws(scene):
    with Off():
        square = Square().spawn()
    before = len(_actors_of_type(scene, Line))
    Flash(square, num_lines=7, runtime=0.5)
    assert len(_actors_of_type(scene, Line)) - before == 7


def test_focus_on_registers_its_spotlight_and_leaves_it_despawned(scene):
    with Off():
        square = Square().spawn()
    spotlight = FocusOn(square, runtime=0.5)
    assert spotlight in scene.actors
    assert spotlight.is_despawned()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"fade_in": True},
        {"fade_out": True},
        {"fade_in": True, "fade_out": True},
    ],
    ids=["passing-flash", "fade-in", "fade-out", "fade-both"],
)
def test_circumscribe_registers_its_frame_for_every_fade_combination(scene, kwargs):
    with Off():
        square = Square().spawn()
    before = len(scene.actors)
    Circumscribe(square, runtime=0.5, **kwargs)
    assert len(scene.actors) > before, "the frame never became renderable"


def test_circumscribe_rejects_a_shape_it_cannot_build(scene):
    with Off():
        square = Square().spawn()
    with pytest.raises(ValueError, match="Rectangle, Square, Circle or None"):
        Circumscribe(square, shape=Group, runtime=0.5)


def test_flash_accepts_a_bare_point_as_well_as_a_mob(scene):
    with Off():
        Square().spawn()
    before = len(_actors_of_type(scene, Line))
    Flash(torch.tensor([0.5, 0.5, 0.0]), num_lines=5, runtime=0.5)
    assert len(_actors_of_type(scene, Line)) - before == 5


def test_show_passing_flash_uses_stroke_clones_and_restores_source(scene):
    with Off():
        circle = Circle(color=BLUE, stroke_width=6).spawn()
    start = _elapsed(scene)
    original_points = circle.control_points.location.clone()
    original_opacity = circle.opacity.clone()
    actors_before = set(scene.actors)

    ShowPassingFlash(circle, time_width=0.2, runtime=0.5)
    ShowPassingFlash(circle, time_width=0.2, runtime=0.5)
    end = _elapsed(scene)

    flashes = [
        actor
        for actor in scene.actors
        if actor not in actors_before and type(actor) is Circle
    ]
    assert len(flashes) == 2
    assert all(not flash.filled for flash in flashes)
    assert all(flash.is_despawned() for flash in flashes)
    for flash in flashes:
        assert torch.allclose(flash.stroke_color, circle.color)

    assert circle.is_spawned()
    assert not circle.is_despawned()
    assert torch.allclose(circle.control_points.location, original_points)
    assert torch.allclose(circle.opacity, original_opacity)

    scene.timeline_manager.set_state_to_times(
        torch.tensor([start + 0.25, start + 0.75, end])
    )
    assert torch.allclose(
        circle.control_points.location,
        original_points.expand(3, -1, -1),
    )
    assert torch.allclose(circle.opacity[:2], torch.zeros_like(circle.opacity[:2]))
    assert torch.allclose(circle.opacity[2:], original_opacity)
    assert torch.allclose(
        flashes[0].control_points.location[0],
        flashes[1].control_points.location[1],
        atol=1e-6,
    )


def _new_circuits(scene, before):
    from algan.mobs.bezier_circuit import BezierCircuitCubic

    return [
        actor
        for actor in scene.actors
        if actor not in before and isinstance(actor, BezierCircuitCubic)
    ]


def test_show_passing_flash_lights_up_text_that_has_no_stroke(scene):
    """REGRESSION. The flash is a stroke-only clone, and a Text is drawn by its
    fill alone with a stroke width of 0, so flashing one showed nothing at all
    while the Text itself was hidden: it simply vanished for the runtime.
    """
    from algan import Text

    with Off():
        text = Text("Hi", color=BLUE).spawn()
    before = set(scene.actors)
    ShowPassingFlash(text, runtime=0.5)

    (flash,) = _new_circuits(scene, before)
    assert bool((flash.stroke_width > 0).all())
    assert torch.allclose(flash.stroke_color, text._character_batch.color)
    # The Text keeps the stroke it had.
    assert bool((text._character_batch.stroke_width == 0).all())


def test_thinning_flash_tapers_every_curve_of_a_composite(scene):
    """REGRESSION. Unlike ShowPassingFlash it took only a single curve, so a
    Text, or any Group, raised ``AttributeError: ... no attribute 'filled'``.
    """
    from algan import Text

    with Off():
        text = Text("Hi").spawn()
        square = Square(stroke_width=4).spawn()
    before = set(scene.actors)
    ShowPassingFlashWithThinningStrokeWidth(
        Group([text, square]), n_segments=3, runtime=0.5
    )

    layers = _new_circuits(scene, before)
    widths = sorted(
        (type(layer).__name__, float(layer.stroke_width.reshape(-1)[0]))
        for layer in layers
    )
    # Each curve tapers from its own width; the Text from 1, having none.
    assert widths == [
        ("BezierCircuitCubic", 0.0),
        ("BezierCircuitCubic", 0.5),
        ("BezierCircuitCubic", 1.0),
        ("Square", 0.0),
        ("Square", 2.0),
        ("Square", 4.0),
    ]


# --------------------------------------------------------------------------
# The Mob is left as it was found
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "animation",
    [
        lambda mob: Indicate(mob, runtime=0.5),
        lambda mob: Wiggle(mob, n_wiggles=2, runtime=0.5),
        lambda mob: ApplyWave(mob, runtime=0.5),
    ],
    ids=["Indicate", "Wiggle", "ApplyWave"],
)
def test_indication_restores_the_mob_it_decorated(scene, animation):
    with Off():
        square = Square(color=BLUE).spawn()
    start = _elapsed(scene)
    animation(square)
    end = _elapsed(scene)

    before = _state(square, scene, [start])
    after = _state(square, scene, [end])
    for original, restored in zip(before, after):
        assert torch.allclose(original, restored, atol=1e-4)


def test_indicate_flashes_the_colour_in_the_middle(scene):
    """A restored end state is only meaningful if something happened first."""
    with Off():
        square = Square(color=BLUE).spawn()
    start = _elapsed(scene)
    Indicate(square, scale_factor=1.5, runtime=1.0)

    scene.timeline_manager.set_state_to_times(torch.tensor([start, start + 0.5]))
    assert not torch.allclose(square.color[0], square.color[1], atol=1e-3)


def test_indicate_grows_the_mob_in_the_middle(scene):
    with Off():
        square = Square(color=BLUE).spawn()
    start = _elapsed(scene)
    Indicate(square, scale_factor=1.5, runtime=1.0)

    scene.timeline_manager.set_state_to_times(torch.tensor([start, start + 0.5]))
    assert float(square.basis[1].abs().max()) > float(square.basis[0].abs().max())


def test_indicate_scales_a_composite_around_its_anchor(scene):
    with Off():
        group = Group(
            Square().move(torch.tensor([-1.0, 0.0, 0.0])),
            Square().move(torch.tensor([1.0, 0.0, 0.0])),
        ).spawn()
    start = _elapsed(scene)
    Indicate(group, scale_factor=1.5, runtime=1.0)

    scene.timeline_manager.set_state_to_times(torch.tensor([start, start + 0.5]))
    left = group[0].location[:, 0, 0]
    right = group[1].location[:, 0, 0]
    assert right[1] - left[1] == pytest.approx(
        1.5 * float(right[0] - left[0]), abs=1e-4
    )


@pytest.mark.parametrize(
    "make",
    [lambda: MathTex("x^2"), lambda: NumberPlane(x_range=[-2, 2], y_range=[-1, 1])],
    ids=["MathTex", "NumberPlane"],
)
def test_indicate_pulses_a_manim_backed_mob(scene, make):
    """Manim's ``scale`` takes one number; a render replays the pulse per frame.

    Four frames at once, as a render batch replays them: with three, the
    factor would have read as a per-axis stretch instead of failing.
    """
    with Off():
        mob = make().spawn()
    start = _elapsed(scene)
    Indicate(mob, scale_factor=1.5, runtime=1.0)
    end = _elapsed(scene)

    times = [start, start + 0.25, start + 0.5, end]
    scene.timeline_manager.set_state_to_times(torch.tensor(times))
    size = mob.basis.abs().amax(dim=(-2, -1))
    assert float(size[2]) == pytest.approx(1.5 * float(size[0]), rel=1e-3)
    assert float(size[3]) == pytest.approx(float(size[0]), rel=1e-4)


def _alpha(mob):
    """The alpha the Mob is drawn with: its color's, times its ``opacity``."""
    return float((mob.color[..., -1:] * mob.opacity).max())


def test_blink_leaves_the_mob_visible_unless_asked_to_hide_it(scene):
    with Off():
        visible = Square().spawn()
        hidden = Square().move(torch.tensor([3.0, 0.0, 0.0])).spawn()
    with Seq():
        Blink(visible, time_on=0.1, time_off=0.1, blinks=1)
    end = _elapsed(scene)
    with Seq():
        Blink(hidden, time_on=0.1, time_off=0.1, blinks=1, hide_at_end=True)

    scene.timeline_manager.set_state_to_times(torch.tensor([end - 1e-3]))
    assert _alpha(visible) > 0.5
    scene.timeline_manager.set_state_to_times(torch.tensor([_elapsed(scene) - 1e-3]))
    assert _alpha(hidden) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("translucent", ["opacity", "fill_opacity", "color"])
def test_blink_brings_each_part_back_as_it_was(scene, translucent):
    """It set every alpha to 1, and a part whose own opacity was set stayed at 0."""
    with Off():
        square = Square(color=BLUE)
        if translucent == "color":
            square.color = Color("#0000FF").set_opacity(0.4)
        else:
            setattr(square, translucent, 0.4)
        group = Group(square, Circle(color=PURE_GREEN)).spawn()
    before = [(_alpha(part.grid), _alpha(part.border_grid)) for part in group]
    start = _elapsed(scene)
    Blink(group, time_on=0.1, time_off=0.1, blinks=2, hide_at_end=True)
    Blink(group, time_on=0.1, time_off=0.1, blinks=1)
    # Each blink's middle: shown, hidden, shown, hidden, shown, hidden, shown.
    for index in range(7):
        scene.timeline_manager.set_state_to_times(
            torch.tensor([start + 0.05 + 0.1 * index])
        )
        now = [(_alpha(part.grid), _alpha(part.border_grid)) for part in group]
        expected = [(0.0, 0.0)] * 2 if index % 2 else before
        assert now == [pytest.approx(pair, abs=1e-5) for pair in expected]


@pytest.mark.parametrize("attribute", ["fill_opacity", "stroke_opacity"])
def test_a_fade_through_color_brings_back_a_part_whose_opacity_was_set(
    scene, attribute
):
    """A color of alpha 1 keeps the alpha of such a part, which was 0 by then."""
    with Off():
        faded, drawn = (Square(color=BLUE, stroke_width=4) for _ in range(2))
        for square in (faded, drawn):
            setattr(square, attribute, 1)
            square.spawn()
    before = [(_alpha(m.grid), _alpha(m.border_grid)) for m in (faded, drawn)]
    faded.set_opacity_via_color(0)
    faded.set_opacity_via_color(1)
    DrawBorderThenFill(drawn)
    scene.timeline_manager.set_state_to_times(torch.tensor([_elapsed(scene) + 0.01]))
    after = [(_alpha(m.grid), _alpha(m.border_grid)) for m in (faded, drawn)]
    assert after == [pytest.approx(pair, abs=1e-5) for pair in before]


@pytest.mark.parametrize(
    "flash", [ShowPassingFlash, ShowPassingFlashWithThinningStrokeWidth]
)
def test_a_flash_along_a_mob_without_curves_says_so(scene, flash):
    """It did nothing at all, silently."""
    with Off():
        cube = Cube().spawn()
        group = Group(Cube(), Square()).spawn()
    with pytest.warns(UnsupportedFeatureWarning, match="Cube has none") as caught:
        flash(cube, runtime=0.5)
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flash(group, runtime=0.5)


def test_a_number_is_drawn_through_the_glyphs_it_shows(scene):
    """It traced all ten digits of each place, and lost its sign and point."""
    with Off():
        number = DecimalNumber(-3.14).spawn()
    shown = len(number._drawn_glyphs())
    assert shown == 5
    assert len(DrawBorderThenFill(number)) == shown
    assert len(number._drawn_glyphs()) == shown


# --------------------------------------------------------------------------
# Composites
# --------------------------------------------------------------------------
def test_indication_animations_accept_a_group(scene):
    with Off():
        group = Group(
            Square(color=BLUE),
            Circle(color=PURE_GREEN),
        ).spawn()
    start = _elapsed(scene)
    Indicate(group, runtime=0.5)
    ApplyWave(group, runtime=0.5)
    assert _elapsed(scene) - start == pytest.approx(1.0, abs=1e-6)


def test_wiggle_composes_with_a_move_running_alongside_it(scene):
    """``Wiggle`` used to rebuild the Mob from the basis and location it had
    when it was recorded -- after the move beside it in the ``Sync`` -- and
    wrote them back on every frame: the square sat at x = 3 from the start
    and never travelled. Rocking the Mob as each frame finds it lets the move
    through, as ``Indicate`` does.
    """
    with Off():
        square = Square().spawn()
    start = _elapsed(scene)
    with Sync():
        square.move(RIGHT * 3)
        Wiggle(square, runtime=1.0)
    times = [start, start + 0.5, start + 1.0]
    location, basis, _, _ = _state(square, scene, times)
    assert location[:, 0, 0].tolist() == pytest.approx([0.0, 1.5, 3.0], abs=1e-4)
    # And the wiggle still happens: halfway through, the square is at its
    # largest.
    assert not torch.allclose(basis[1], basis[0], atol=1e-3)

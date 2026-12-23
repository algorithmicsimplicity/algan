"""A Mob built with ``add_to_scene=False`` is raw material until it is copied.

It never renders itself, but ``template.clone()`` is an ordinary Mob, and
``Scene.add_actor(template)`` makes the template one. The render loop draws the
Scene's actors and never walks a hierarchy, so both have to register every part
of a composite, and none of the parts one draws itself or withholds.
"""

from __future__ import annotations

from collections import Counter

import pytest

from algan import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Brace,
    Cone,
    Cube,
    Cylinder,
    DashedLine,
    DecimalNumber,
    Group,
    MathTex,
    Matrix,
    Scene,
    Square,
    Tetrahedron,
    Text,
)

COMPOSITES = {
    "square": Square,
    "text": lambda **k: Text("abc", **k),
    "math": lambda **k: MathTex("x^2", **k),
    "arrow": lambda **k: Arrow(LEFT, UP, **k),
    "axes": lambda **k: Axes((-1, 1), (-1, 1), **k),
    "matrix": lambda **k: Matrix([[1]], **k),
    "group": lambda **k: Group(Text("a", **k), Square(**k), **k),
    "dashed line": lambda **k: DashedLine(LEFT, RIGHT, **k),
    "brace": lambda **k: Brace(Square(add_to_scene=False), DOWN, **k),
    # These draw their own faces and withhold their vertex graph.
    "cube": Cube,
    "tetrahedron": Tetrahedron,
    # An open cone keeps its base without showing it.
    "open cone": lambda **k: Cone(closed=False, **k),
    "closed cylinder": lambda **k: Cylinder(closed=True, **k),
}


def _drawn(scene):
    return Counter(
        type(actor).__name__
        for actor in scene.actors
        if hasattr(actor, "get_render_primitives") and actor.is_spawned()
    )


@pytest.mark.parametrize("make", COMPOSITES.values(), ids=COMPOSITES.keys())
def test_a_copied_or_added_template_draws_what_an_ordinary_mob_does(make):
    """REGRESSION. Only the outermost Mob was registered, so a copy of a Text
    built with ``add_to_scene=False`` drew nothing, without a word.
    """
    with Scene() as scene:
        make().spawn(animate=False)
        wanted = _drawn(scene)
    assert wanted

    with Scene() as scene:
        make(add_to_scene=False).clone().spawn(animate=False)
        assert _drawn(scene) == wanted

    with Scene() as scene:
        template = make(add_to_scene=False)
        scene.add_actor(template)
        scene.add_actor(template)
        template.spawn(animate=False)
        assert _drawn(scene) == wanted


def test_a_decimal_number_template_draws_every_digit():
    def visible(scene):
        return sum(
            int((actor.opacity * actor.grid.color[..., -1:].amax(-2, True) > 0).sum())
            for actor in scene.actors
            if hasattr(actor, "control_points") and actor.is_spawned()
        )

    with Scene() as scene:
        DecimalNumber(-3.14).spawn(animate=False)
        wanted = visible(scene)
    with Scene() as scene:
        DecimalNumber(-3.14, add_to_scene=False).clone().spawn(animate=False)
        assert visible(scene) == wanted


def test_a_template_itself_still_stays_out_of_the_render():
    with Scene() as scene:
        template = Text("abc", add_to_scene=False)
        template.spawn(animate=False)
        template.clone(add_to_scene=False)
        assert not _drawn(scene)

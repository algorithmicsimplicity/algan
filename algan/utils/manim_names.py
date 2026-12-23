"""What a Manim name that is not a Mobject is called in Algan.

Manim's Mobjects come across, under :mod:`algan.manim`. Its animations, its
Scene methods and its configuration do not: Algan records an animation when a
Mob's method is called, so there is nothing for ``Create`` or ``self.play`` to
be. A ported script still reaches for them -- ``mn.Create``, ``Scene.play`` --
and "has no attribute" does not say what to write instead. These tables do, in
the same spirit as ``_MANIM_METHOD_HINTS`` in ``algan/animatable_base/mob.py``,
which covers a Mob's methods.
"""

from __future__ import annotations

_SPAWN = "`mob.spawn()`, which plays the Mob's own entrance"
_DESPAWN = "`mob.despawn()`"
_BECOME = "`mob = mob.become(other)`"
_UPDATER = (
    "`mob.add_updater(lambda mob, t: ...)`, with `t` in seconds since it was added"
)
_SCENE = (
    "`Scene`, used as it is: `with Scene() as scene:`, or just `Scene.save_video()`"
)
_CAMERA = (
    "a Mob method on `Scene.get_camera()`: `move`, `rotate` and `orbit` record "
    "camera animations"
)

#: Names from ``manim``'s own namespace -> what does that job in Algan.
MANIM_NAME_HINTS: dict[str, str] = {
    **dict.fromkeys(
        (
            "AddTextLetterByLetter",
            "Create",
            "FadeIn",
            "GrowArrow",
            "GrowFromCenter",
            "GrowFromEdge",
            "GrowFromPoint",
            "ShowIncreasingSubsets",
            "SpinInFromNothing",
            "SpiralIn",
        ),
        _SPAWN,
    ),
    "Write": f"{_SPAWN}; for text, `text.write()` draws the letters by hand",
    **dict.fromkeys(
        (
            "FadeOut",
            "RemoveTextLetterByLetter",
            "ShrinkToCenter",
            "Uncreate",
            "Unwrite",
        ),
        _DESPAWN,
    ),
    **dict.fromkeys(
        (
            "ClockwiseTransform",
            "CounterclockwiseTransform",
            "CyclicReplace",
            "FadeTransform",
            "FadeTransformPieces",
            "ReplacementTransform",
            "Swap",
            "Transform",
            "TransformAnimations",
        ),
        _BECOME,
    ),
    "FadeToColor": "`mob.color = RED`",
    "TransformFromCopy": "`copy = mob.clone().spawn(animate=False).become(other)`",
    "MoveToTarget": f"{_BECOME}, with the target a clone you changed",
    "Restore": f"{_BECOME}, with `other` a clone kept from before",
    "ApplyMethod": "the method itself: `mob.move(RIGHT)` records the animation",
    "ScaleInPlace": "`mob.scale(2)`",
    **dict.fromkeys(("Rotate", "Rotating"), "`mob.rotate(90, OUT)`, in degrees"),
    "ChangeDecimalToValue": "`number.set_value(5)` on a `DecimalNumber`",
    "ChangingDecimal": "`DecimalNumber` with an updater that calls `set_value`",
    "AnimationGroup": "`with Sync():` around the calls that play together",
    "Succession": "`with Seq():` around the calls that play in order",
    **dict.fromkeys(
        ("LaggedStart", "LaggedStartMap"),
        "`with Lag(0.1):` around the calls that start one after another",
    ),
    "Wait": "`Scene.wait(1)`",
    "ChangeSpeed": "the context's `easing=`: `with Seq(runtime=3, easing=easings.smooth):`",
    "always_redraw": (
        "an updater that redraws the Mob in place: "
        "`line.add_updater(lambda mob, t: mob.become(Line(a.location, b.location)))`"
    ),
    **dict.fromkeys(
        (
            "UpdateFromAlphaFunc",
            "UpdateFromFunc",
            "always",
            "always_rotate",
            "always_shift",
            "cycle_animation",
            "f_always",
            "turn_animation_into_updater",
        ),
        _UPDATER,
    ),
    **dict.fromkeys(
        (
            "LinearTransformationScene",
            "MovingCameraScene",
            "Scene",
            "SpecialThreeDScene",
            "ThreeDScene",
            "VectorScene",
            "ZoomedScene",
        ),
        _SCENE,
    ),
    **dict.fromkeys(
        ("config", "tempconfig"),
        "`SETTINGS`, such as `SETTINGS.video.set(HD)`, or a preset for one render: "
        "`Scene.save_video('name', HD)`",
    ),
    "rate_functions": "`easings`: `with Seq(easing=easings.linear):`",
    "ManimColor": "`Color`",
}

#: Names a Manim ``Scene`` has -> what does that job in Algan.
MANIM_SCENE_HINTS: dict[str, str] = {
    "play": (
        "nothing -- calling the Mob's method records the animation, so write "
        "`square.move(RIGHT)`, or put several inside `with Sync():` to play them "
        "together"
    ),
    "add": "`mob.spawn(animate=False)`",
    "remove": "`mob.despawn(animate=False)`",
    "clear": "`Scene.despawn_mobs()`",
    "pause": "`Scene.wait(1)`",
    "wait_until": "`Scene.wait(1)`, with the time worked out beforehand",
    "add_sound": '`with Audio("sound.wav"):` around the animations it plays with',
    "render": "`Scene.save_video()`",
    "camera": "`Scene.get_camera()`",
    "mobjects": "`scene.actors`",
    **dict.fromkeys(("move_camera", "set_camera_orientation"), _CAMERA),
    "begin_ambient_camera_rotation": (
        "an updater on the camera: `Scene.get_camera().add_updater("
        "lambda camera, t: camera.rotate(t * 5, UP, about=ORIGIN))`"
    ),
    "stop_ambient_camera_rotation": "`camera.remove_updater(updater)`",
    **dict.fromkeys(
        ("add_fixed_in_frame_mobjects", "add_fixed_orientation_mobjects"),
        "`Scene.get_camera().add_children([mob])`, which keeps it in place on screen",
    ),
}

_SEE = "See the Manim migration guide for the full table."


def missing_manim_name(name: str) -> str:
    """The message for ``algan.manim.<name>``, which does not exist."""
    message = f"module 'algan.manim' has no attribute {name!r}"
    if name.startswith("_"):
        return message
    hint = MANIM_NAME_HINTS.get(name)
    if hint is not None:
        return (
            f"{message}. That is Manim's name for something Algan does another "
            f"way: use {hint}. {_SEE}"
        )
    import algan

    if name in algan.__all__:
        return f"{message}. It is Algan's own: `from algan import {name}`."
    if name in algan.easings.__all__:
        return f"{message}. In Algan it is `easings.{name}`."
    return message


def missing_scene_attribute(owner: str, name: str) -> str:
    """The message for a name ``Scene`` does not have."""
    message = f"{owner} has no attribute {name!r}"
    hint = MANIM_SCENE_HINTS.get(name)
    if hint is None:
        return message
    return f"{message}. That is Manim's name for it; in Algan use {hint}. {_SEE}"

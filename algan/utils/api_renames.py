"""Superseded argument spellings, and the degrees-not-radians check beside them.

The root namespace does not accept Manim's keyword spellings today; they work
under :mod:`algan.manim`. A reader arriving from Manim still writes
``mobject=`` and ``element_to_mobject=`` at the root, though, and a bare
``TypeError: got an unexpected keyword argument 'mobject'`` does not say that
``mob=`` is right there. These helpers word that error, in the same spirit as
``_MANIM_METHOD_HINTS`` in ``algan/animatable_base/mob.py``.

:func:`_warn_if_angle_looks_like_radians` is the other half of the same
migration problem. Algan states angles in degrees everywhere, so
``Arc(angle=PI / 2)`` is a 1.57 degree sliver rather than the quarter arc the
author meant -- a wrong picture with no error anywhere. A supplied angle that
is a non-integer float no larger than a full turn (``TAU`` included) is almost
certainly radians, so it warns and says what the degree spelling would be.
Whole numbers never warn: ``Arc(angle=5)`` is a legitimate five-degree arc.
``rotate`` and ``orbit`` run the same check (``mob_orientation.py``).
"""

from __future__ import annotations

import functools
import math
import warnings

from algan.errors import (
    AlganConfigurationError,
    ApproximationWarning,
    _user_stacklevel,
)

#: Manim's spelling -> Algan's, for arguments that reach the root namespace.
#: Both are Mobject-valued: ``mobject`` on the animations and the Mob-taking
#: constructors, ``element_to_mobject`` on the table classes.
_ROOT_KEYWORD_RENAMES: dict[str, str] = {
    "mobject": "mob",
    "element_to_mobject": "element_to_mob",
}

_FULL_TURN_RADIANS = 2 * math.pi
_RADIANS_TO_DEGREES = 180.0 / math.pi


def _reject_renamed_keywords(
    owner: str,
    kwargs,
    renames=None,
    *,
    manim_alternative: str | None = None,
    hints: dict[str, str] | None = None,
) -> None:
    """Raise if ``kwargs`` carries a superseded spelling, naming the new one.

    ``owner`` is the name to quote in the message -- the root spelling of the
    class or function the caller actually typed. ``manim_alternative`` is the
    ``algan.manim`` name to point at, for the root spellings of Manim classes
    that have one; Algan's own animations do not, and must not claim to.
    ``hints`` adds one sentence per old name, for the renames where the new
    spelling does not take the same *kind* of value as the old one and so needs
    saying outright.
    """
    for old, new in (renames or _ROOT_KEYWORD_RENAMES).items():
        if old in kwargs:
            pointer = (
                f", or reach for `algan.manim.{manim_alternative}`, where "
                "Manim's conventions -- and Manim's spellings -- apply"
                if manim_alternative is not None
                else ""
            )
            hint = f" {hints[old]}" if hints and old in hints else ""
            raise AlganConfigurationError(
                f"{owner}() has no `{old}` argument: Algan spells it `{new}`. "
                f"Pass `{new}=` instead{pointer}.{hint}"
            )


def _renamed_keywords(**renames):
    """Decorate a root callable so a superseded keyword raises rather than TypeErrors.

    The wrapped function keeps its own signature, so ``help()`` and the
    reference show only the current spelling.
    """

    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _reject_renamed_keywords(func.__name__, kwargs, renames)
            return func(*args, **kwargs)

        return wrapper

    return decorate


def _answers_manim_keywords(**answers):
    """Decorate a method so a Manim keyword it does not take says what to write.

    For the keywords with no Algan spelling to rename them to, where
    :func:`_renamed_keywords` would have nothing to name: each value is the whole
    sentence that follows "has no `keyword` argument".
    """

    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for name in kwargs:
                if name in answers:
                    raise AlganConfigurationError(
                        f"{func.__name__}() has no `{name}` argument: {answers[name]}"
                    )
            return func(*args, **kwargs)

        return wrapper

    return decorate


#: What ``rotate`` answers to Manim's two ways of naming its pivot.
_ROTATE_MANIM_KEYWORDS = {
    "about_point": "Algan spells it `about`. Pass `about=` instead.",
    "about_edge": (
        "pass the point to turn about instead, such as "
        "`about=mob.get_edge_point(LEFT)`."
    ),
}


def _looks_like_radians(value) -> bool:
    """Whether a supplied angle is more plausibly radians than Algan's degrees.

    True for a non-integer float within one turn, the full turn included:
    ``TAU`` and ``2 * PI`` are how Manim writes a whole circle, and as degrees
    they are a 6.28-degree sliver. Integers are left alone in both directions:
    ``5`` is a real five-degree angle, and nobody writes a radian measure as a
    whole number on purpose.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    value = float(value)
    if not math.isfinite(value) or value == 0.0 or value.is_integer():
        return False
    # A whisker over the full turn, so ``TAU`` still counts when it arrives
    # by float arithmetic a rounding step above ``2 * math.pi``.
    return abs(value) <= _FULL_TURN_RADIANS * (1 + 1e-9)


def _format_number(value: float) -> str:
    degrees = round(value, 6)
    if float(degrees).is_integer():
        return f"{int(degrees)}"
    return f"{degrees:g}"


def _warn_if_angle_looks_like_radians(parameter: str, value) -> None:
    """Warn that ``parameter`` was probably written in radians, and say the fix."""
    if not _looks_like_radians(value):
        return
    warnings.warn(
        f"`{parameter}={float(value):g}` looks like radians; Algan takes "
        f"degrees (did you mean "
        f"`{parameter}={_format_number(float(value) * _RADIANS_TO_DEGREES)}`?)",
        ApproximationWarning,
        stacklevel=_user_stacklevel(),
    )

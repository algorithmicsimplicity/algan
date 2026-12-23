"""Validation shared by native and imported vector stroke styles."""

from __future__ import annotations

import math
import warnings

from algan.errors import (
    AlganConfigurationError,
    UnsupportedFeatureWarning,
    _user_stacklevel,
)


def _style_name(value, choices, name):
    value = getattr(value, "name", value)
    if value is None or (isinstance(value, str) and value.lower() == "auto"):
        return "round"
    if isinstance(value, str) and value.lower() in choices:
        return value.lower()
    raise AlganConfigurationError(f"{name} must be one of {', '.join(choices)}")


def _stroke_style(cap_style, joint_type, miter_limit):
    cap = _style_name(cap_style, ("round", "butt", "square"), "cap_style")
    join = _style_name(joint_type, ("round", "bevel", "miter"), "joint_type")
    try:
        limit = float(miter_limit)
        if not math.isfinite(limit) or limit < 1:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise AlganConfigurationError(
            "miter_limit must be finite and at least 1"
        ) from exc
    return cap, join, limit


def _imported_stroke_style(manim_mob):
    """The cap and join to import from a Manim Mobject.

    A shaded boundary is only drawn with round ones, and Manim's own ``Cube``
    asks for beveled joins on each face, so taking them as they are made every
    ``mn.Cube`` and ``mn.Prism`` fail at the render. Its stroke is transparent or
    a few pixels wide, where the two look alike; anything else says so.
    """
    cap = getattr(manim_mob, "cap_style", None)
    join = getattr(manim_mob, "joint_type", None)
    if not getattr(manim_mob, "shade_in_3d", False):
        return cap, join
    names = {getattr(cap, "name", None), getattr(join, "name", None)}
    visible = float(getattr(manim_mob, "stroke_width", 0) or 0) > 0
    if visible and names - {None, "AUTO", "ROUND", "BEVEL"}:
        warnings.warn(
            f"{type(manim_mob).__name__} is shaded as a 3-D shape, whose stroke is "
            "only drawn with round caps and joins, so its cap_style and joint_type "
            "are not used.",
            UnsupportedFeatureWarning,
            stacklevel=_user_stacklevel(),
        )
    return None, None


def _warn_background_stroke(width, opacity=1):
    if float(width or 0) > 0 and float(opacity or 0) > 0:
        warnings.warn(
            "Background strokes are not rendered. Use a separate wider path behind "
            "the foreground path for a background stroke.",
            UnsupportedFeatureWarning,
            stacklevel=_user_stacklevel(),
        )

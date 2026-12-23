"""Manim's signature animations, as Algan animated functions.

:func:`DrawBorderThenFill` is the hand-drawing effect: the outline is traced
as though by a pen, then the fill washes in behind it. It takes any iterable of
Mobs, so it works on shapes as readily as on text.

:meth:`~algan.mobs.text.Tex.write` and :meth:`~algan.mobs.text.Text.write` are
the glyph-wise shorthand for the same effect, staggering it across characters.
"""

from __future__ import annotations

from algan.animation_timeline.animation_contexts import *
from algan.constants.color import to_color


def _with_opacity(color, opacity):
    """Set a color's alpha whether it is a ``Color`` or a plain tensor.

    ``Color`` keeps opacity in its last channel and exposes ``set_opacity``,
    but a border color assigned as a raw tensor (as ``Square`` and friends do)
    has no such method, so write that channel directly.
    """
    set_opacity = getattr(color, "set_opacity", None)
    if set_opacity is not None:
        return set_opacity(opacity)
    color = color.clone()
    color[..., -1:] = opacity
    return color


def _outlines(mob):
    """The curves :func:`DrawBorderThenFill` traces for ``mob``, in order.

    A curve is traced as itself, a text glyph by glyph, and anything else
    through its parts: iterating a Text gives a Group per glyph, a Group's
    children may be Groups too, and a ``MathTex`` is an empty curve holding
    its glyphs -- none of which has an outline of its own to trace. A
    ``DecimalNumber`` holds ten glyphs per digit; those it shows are traced.
    """
    from algan.mobs.bezier_circuit import BezierCircuitCubic
    from algan.mobs.numeric_display import DecimalNumber
    from algan.mobs.text import Tex

    if isinstance(mob, Tex):
        return list(mob.character_mobs)
    if isinstance(mob, DecimalNumber):
        return mob._drawn_glyphs()
    if isinstance(mob, BezierCircuitCubic) and not (mob.empty and mob.children):
        return [mob]
    return [outline for child in mob.children for outline in _outlines(child)]


def DrawBorderThenFill(
    mobs,
    runtime=None,
    lag_ratio=None,
    stroke_width=1,
    stroke_color=None,
    easing=easings.identity,
    reverse=False,
):
    """Animate mobs appearing as if hand-drawn: outline first, then fill.

    Each mob's border is traced out, then its fill fades in. Mobs are animated
    in iteration order, each starting slightly before the previous one
    finishes, which reads as a hand moving across the screen.

    Parameters
    ----------
    mobs
        A Mob, or any iterable of Mobs: a :class:`~algan.mobs.text.Text`, whose
        glyphs are drawn one by one, a :class:`~algan.mobs.group.Group`'s
        children, or a list you assembled yourself. Drawn in iteration order;
        a Mob that is not a curve itself, such as a Group, is drawn curve by
        curve.
    runtime
        Total seconds for the whole sequence. Defaults to 1 second, or 2 for
        15 curves or more.
    lag_ratio
        Fraction of one mob's animation that elapses before the next begins.
        Defaults to a value that keeps the whole sequence legible.
    stroke_width
        Temporary outline width while the border is drawn. The original widths are
        restored as the fills appear. If None, the existing widths are used.
        Defaults to 1, equivalent to Manim's stroke width of 2.
    stroke_color
        Temporary outline color. Defaults to each Mob's existing border color.
        :meth:`~algan.mobs.text.Text.write` supplies white for an ordinary
        stroke-free ``Text``, matching Manim's Pango text style.
    easing
        Easing applied to each glyph. Defaults to linear timing, as Manim's
        :class:`~manim.animation.creation.Write` does.
    reverse
        Draw the Mobs in reverse iteration order. Defaults to False.

    Returns
    -------
    list of :class:`~.Mob`
        The curves that were traced, in the order they were drawn.

    Examples
    --------

    .. algan:: Example1MAnimationsDrawBorderThenFill

        from algan import *

        squares = Group([Square() for _ in range(3)]).arrange_in_line(RIGHT).spawn()
        DrawBorderThenFill(squares.children)

        Scene.save_video()

    See Also
    --------
    :meth:`~algan.mobs.text.Tex.write` : the same animation over a text's glyphs.
    """
    from algan.animatable_base.mob import Mob, _writing_alpha

    if isinstance(mobs, Mob):
        mobs = [mobs]
    traced = []
    for mob in mobs:
        outlines = _outlines(mob)
        if not outlines:
            raise TypeError(
                f"DrawBorderThenFill traces outlines, and {type(mob).__name__} "
                "has no curves to trace."
            )
        traced.extend(outlines)
    mobs = traced
    if reverse:
        mobs.reverse()
    if not mobs:
        return mobs
    # Any color spelling a Mob's ``stroke_color`` takes; ``_with_opacity`` below
    # needs a tensor.
    stroke_color = to_color(stroke_color)

    animation_manager = mobs[0].animation_manager
    length = len(mobs)
    if runtime is None:
        runtime = 1 if length < 15 else 2
    if lag_ratio is None:
        lag_ratio = min(4.0 / max(1.0, length), 0.2)

    original_styles = []
    # The fills go to alpha 0 and back, which a plain color write leaves alone on
    # a Mob whose fill opacity was set: its fill never came back.
    with _writing_alpha(mobs[0].scene), Off(animation_manager=animation_manager):
        for mob in mobs:
            colors = [
                (descendant, descendant.color.clone())
                for descendant in mob.get_descendants()
            ]
            original_stroke_width = mob.stroke_width.clone()
            original_stroke_color = mob.stroke_color.clone()
            outline_color = (
                original_stroke_color if stroke_color is None else stroke_color
            )
            original_styles.append((colors, original_stroke_width, outline_color))

            for descendant, color in colors:
                descendant.set_non_recursive(color=_with_opacity(color, 0))
            mob.stroke_color = _with_opacity(outline_color, 0)
            if stroke_width is not None:
                mob.stroke_width = stroke_width

    with (
        _writing_alpha(mobs[0].scene),
        Lag(
            lag_ratio,
            runtime=runtime,
            easing=easing,
            animation_manager=animation_manager,
        ),
    ):
        for mob, (colors, original_stroke_width, outline_color) in zip(
            mobs, original_styles
        ):
            with Seq(animation_manager=animation_manager):
                with Off(animation_manager=animation_manager):
                    mob.stroke_color = outline_color
                mob.draw(1.0)
                with Sync(animation_manager=animation_manager):
                    for descendant, color in colors:
                        descendant.set_non_recursive(color=color)
                    mob.stroke_width = original_stroke_width

    return mobs

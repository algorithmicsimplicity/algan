"""Animation contexts -- the ``with`` blocks that decide *when* things happen.

Recording an animation says what changes; the surrounding context says how the
changes are laid out in time. There are four:

:class:`Seq`
    One after another. The default outside any context.
:class:`Sync`
    All at once.
:class:`Lag`
    Overlapping -- each change starts when the previous is ``ratio`` of the way
    through. ``Lag(0)`` is :class:`Sync`, ``Lag(1)`` is :class:`Seq`.
:class:`Off`
    Instantly, in a single frame, recording no animation.

Contexts nest, and a nested context counts as a single animation to its parent,
which is what makes complex multi-Mob choreography readable. Unset parameters are
inherited from the enclosing context. ``runtime`` sets a context's total
runtime and is applied **retroactively** on ``__exit__``, by rescaling every
child timestamp -- which is why an event recorded outside any entered-and-exited
context evaluates to time zero.

:class:`~algan.animation_timeline.animation_contexts.Audio` and
:class:`~algan.animation_timeline.animation_contexts.Speech` are the same
mechanism with their runtime taken from a sound clip instead of a number.

:class:`AnimationManager` is the per-Scene owner of the context stack.

See :doc:`/new_user_tutorials/combining_animations`.
"""

from __future__ import annotations

import copy
import math
import os
import typing
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from algan.animation_timeline.timeline import TimelineSpan
from algan.constants import easings
from algan.errors import (
    AlganConfigurationError,
    AlganWarning,
    ContextReuseError,
    _user_stacklevel,
)
from algan.scene_manager import SceneManager
from algan.sound.audio_effect import AudioEffect
from algan.utils.audio_utils import (
    _FFMPEG_PROTOCOL,
    _cached_audio_file_clip,
    _is_ffmpeg_protocol,
)
from algan.utils.file_utils import resolve_asset_path
from algan.utils.python_utils import callable_signature

# Not ``from typing import TYPE_CHECKING``: this module is star-exported, and
# an upper-case name would land in ``from algan import *``.
if typing.TYPE_CHECKING:
    from moviepy import AudioClip

DEFAULT_RUNTIME = 1
DEFAULT_EASING = easings.smooth


class _TimingParameterError(AlganConfigurationError, TypeError):
    """Raised when a timing parameter reaches a call that cannot take it.

    Both bases carry weight. It is an :class:`~algan.errors.AlganConfigurationError`
    like every other bad-argument error Algan raises, and a ``TypeError``
    because an unexpected keyword argument has always been one -- so code that
    catches either still catches this.
    """

    code = "ALGAN_TIMING_PARAMETER"


# AnimationContext parameters -- not method arguments. Manim spells timing per
# call (``mob.shift(RIGHT, run_time=2)``); Algan spells it with a with-block, so
# one of these names arriving at a Mob method is always the same mistake. The
# value is the context class to point the user at.
_CONTEXT_ONLY_PARAMS = {
    "runtime": "Seq",
    "runtime_per_part": "Seq",
    "equalize_runtimes": "Sync",
    "ratio": "Lag",
    "easing": "Seq",
    "composed_easing": "ComposedEasing",
    "combine_easing": "Seq",
    "priority_level": "Off",
    "record_funcs": "Off",
    "record_attr_modifications": "Off",
    "spawn_at_end": "Seq",
}

#: Manim's spelling of a context parameter -> Algan's. A reader arriving from
#: Manim writes ``run_time`` and ``lag_ratio``, so the same mistake has to be
#: caught under those names and answered with the name Algan actually takes.
_MANIM_CONTEXT_PARAM_SPELLINGS = {
    "run_time": "runtime",
    "lag_ratio": "ratio",
}

#: Names Algan used to spell differently, or that a reader guesses from Manim
#: or from a video library, mapped to the one Algan name for the same thing.
#: These are rejected *everywhere* -- on a context, on ``Scene.wait`` and on an
#: animated Mob method -- because none of them is a parameter of anything, so
#: leaving one through means the value is silently ignored or the call dies
#: several frames down in a setter the user never typed.
_LEGACY_PARAM_SPELLINGS = {
    "duration": "runtime",
    "run_time": "runtime",
    "rate_func": "easing",
    "rate_functions": "easings",
}


#: Every name the guards below answer for, as one set. Checked first, with a
#: single ``isdisjoint``, because ``animated_function`` and every
#: ``AnimationContext`` construction run this on the authoring hot path --
#: mob construction performs thousands of both.
_GUARDED_PARAM_NAMES = frozenset(
    (*_CONTEXT_ONLY_PARAMS, *_MANIM_CONTEXT_PARAM_SPELLINGS, *_LEGACY_PARAM_SPELLINGS)
)

_LEGACY_PARAM_NAMES = frozenset(_LEGACY_PARAM_SPELLINGS)


def _show_value(value):
    """A short literal for ``value``, for quoting back in an error message."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return "..."
    return repr(value)


def _reject_legacy_timing_kwargs(kwargs, *, context_name=None):
    """Raise if ``kwargs`` uses a name Algan does not have for a timing thing.

    ``duration``/``run_time``/``rate_func`` are the natural wrong guesses --
    the README teaches ``runtime`` and ``easing`` -- and every one of them
    otherwise surfaces as an internal traceback. ``context_name`` words the
    suggestion as a constructor call when the mistake was made on a context.
    """
    if _LEGACY_PARAM_NAMES.isdisjoint(kwargs):
        return
    for name in kwargs:
        replacement = _LEGACY_PARAM_SPELLINGS.get(name)
        if replacement is None:
            continue
        shown = _show_value(kwargs[name])
        if context_name is None:
            fix = f"    with Seq({replacement}={shown}):\n        ...\n"
        else:
            fix = f"    with {context_name}({replacement}={shown}):\n        ...\n"
        raise _TimingParameterError(
            f"'{name}' is not an Algan parameter; Algan spells it "
            f"'{replacement}'. Write:\n\n{fix}"
        )


def _reject_context_kwargs(kwargs):
    """Raise a useful error if ``kwargs`` carries animation-context timing.

    Mob methods do not take ``runtime`` and friends; the surrounding
    :class:`AnimationContext` does. Without this, such a call dies inside a
    generated closure with a traceback that names neither the method the user
    wrote nor the thing they should have written instead.
    """
    if _GUARDED_PARAM_NAMES.isdisjoint(kwargs):
        return
    _reject_legacy_timing_kwargs(kwargs)
    for name in kwargs:
        # ``run_time``/``lag_ratio`` are Manim's spellings; they are caught here
        # and answered with Algan's name, not echoed back.
        algan_name = _MANIM_CONTEXT_PARAM_SPELLINGS.get(name, name)
        context = _CONTEXT_ONLY_PARAMS.get(algan_name)
        if context is None:
            continue
        value = kwargs[name] if isinstance(kwargs, dict) else None
        # Lag takes its ratio positionally; Seq/Sync hard-code it, so
        # ``with Seq(ratio=...)`` would itself raise.
        if algan_name == "ratio":
            call = f"Lag({value!r})" if value is not None else "Lag(0.5)"
        elif algan_name == "runtime" and value == 0:
            call = "Off()"
        elif value is not None:
            call = f"{context}({algan_name}={value!r})"
        else:
            call = f"{context}({algan_name}=...)"
        raise _TimingParameterError(
            f"'{name}' sets the timing of an animation context, not of a "
            f"single call. Wrap the call instead:\n\n"
            f"    with {call}:\n"
            f"        ...\n"
        )


def _reject_invalid_easing(context, easing, parameter="easing"):
    """Refuse an easing the replay cannot call, at the line that gave it.

    An easing is first called when its animations are replayed for a render,
    so a name, a number or a function that cannot take the progress failed
    there, inside the timeline -- ``'str' object is not callable`` -- naming
    neither the context nor the easing.
    """
    if easing is None:
        return
    owner = f"{type(context).__name__}'s {parameter}"
    if not callable(easing):
        hint = (
            f" Pass the function itself: easings.{easing}."
            if isinstance(easing, str) and easing in easings.__all__
            else ""
        )
        raise AlganConfigurationError(
            f"{owner} is {easing!r} ({type(easing).__name__}), but an easing is "
            f"a function of the progress t, such as easings.smooth.{hint}"
        )
    try:
        # Not following __wrapped__: the call binds to the outermost signature.
        signature = callable_signature(easing, follow_wrapped=False)
    except (TypeError, ValueError):
        # A builtin may not say what it takes; the call itself will.
        return
    try:
        signature.bind(None)
    except TypeError as error:
        name = getattr(easing, "__name__", None) or type(easing).__name__
        raise AlganConfigurationError(
            f"{owner}, {name}, cannot be called as easing(t): {error}. Algan "
            f"calls an easing with the progress t, a tensor of values from 0 to "
            f"1, and plays the animation at the progress it returns."
        ) from None


def _finite_number(name, value, what="a finite number of seconds"):
    """``value`` as a Python float, or an error naming ``name``.

    A NaN or an infinity does not rewind the clock so much as destroy it: every
    later time computed from it is NaN, and the frame window that comes out is
    nonsense rather than short. It does not raise on its own, which is why it
    is caught here, at the authoring line that supplied the value.

    The float is the point as much as the check. Times are computed from Mob
    positions, which are tensors, so a 0-d tensor or a NumPy scalar is an easy
    thing to hand over -- and either one, written into the timeline's float64
    buffers, failed several calls down on a dtype mismatch.
    """
    try:
        finite = math.isfinite(value)
    except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
        raise AlganConfigurationError(f"{name} must be {what}; got {value!r}") from exc
    if not finite:
        raise AlganConfigurationError(f"{name} must be {what}; got {value!r}")
    return float(value)


def _reject_invalid_runtime(name, value):
    """Return ``value`` as a float, rejecting non-finite or negative seconds.

    Time only moves forward. A negative runtime rewinds the scene clock, which
    then silently shortens or empties the render rather than failing -- and
    ``scene.wait(target - now)`` coming out negative is an easy thing to write.
    See ``_finite_number`` for the rest.
    """
    if value is None:
        return value
    value = _finite_number(name, value)
    if value < 0:
        raise AlganConfigurationError(
            f"{name}={value!r} is negative, and a runtime is a number of "
            f"seconds, so it must be zero or more. Time in Algan only moves "
            f"forward: to animate something backwards, reverse the animation "
            f"itself rather than its runtime."
        )
    return value


def _compose_easings(outer, inner):
    """``outer(inner(t))``: ``inner`` bends the progress first, then ``outer``.

    Nested :class:`ComposedEasing` blocks build their rate function this way,
    so the innermost block's function is applied first and every enclosing one
    still applies on top, before the base easing.
    """

    def composed(t):
        return outer(inner(t))

    return composed


def _guard_context_init(cls):
    """Make ``cls``'s generated ``__init__`` reject legacy timing spellings.

    ``AnimationContext`` is a dataclass, so its ``__init__`` is generated and
    cannot simply be written by hand; wrapping it after the fact is what lets
    ``Sync(duration=1)`` answer with ``runtime`` instead of dying on an
    unexpected keyword argument. Every subclass funnels through ``super()``,
    so guarding the base guards all of them.
    """
    original = cls.__init__

    @wraps(original)
    def __init__(self, *args, **kwargs):
        if kwargs and not _LEGACY_PARAM_NAMES.isdisjoint(kwargs):
            _reject_legacy_timing_kwargs(kwargs, context_name=type(self).__name__)
        original(self, *args, **kwargs)

    cls.__init__ = __init__
    return cls


def _recording_checkpoint(am):
    """What a context needs to undo its recording if its body raises: the
    timeline's :meth:`~.AnimationTimeline.recording_checkpoint` and how far the
    Scene's audio lists reach.
    """
    scene = getattr(am, "scene", None)
    timeline = getattr(scene, "timeline_manager", None)
    if timeline is None:
        return None
    audio = scene.audio_manager
    return (
        timeline.recording_checkpoint(),
        len(scene.effects),
        len(audio._speech_blocks),
        len(audio._subcaptions),
        len(audio.video_transcript),
    )


def _settle_updater_removals(am, context, rescaled):
    """Correct the updaters removed inside ``context``, which has just exited, if
    it ``rescaled`` what is inside it: each was evaluated at the time its removal
    had before that. Forgets them once no block is left to rescale them.
    """
    timeline = getattr(getattr(am, "scene", None), "timeline_manager", None)
    unsettled = getattr(timeline, "unsettled_removals", None)
    if unsettled is None:
        return
    checkpoint = getattr(context, "_recording_checkpoint", None)
    if rescaled and checkpoint is not None:
        # Where the log stood when the block was entered.
        count = checkpoint[0][-1]
        if len(unsettled.log) > count:
            with Off(
                record_attr_modifications=False,
                record_funcs=False,
                priority_level=float("inf"),
                animation_manager=am,
            ) as correction:
                unsettled.settle(count)
            correction._unlink_from_parent()
    if am.context.prev_context is None:
        timeline.unsettled_removals = None


def _roll_back_recording(am, checkpoint):
    """Drop what was recorded since ``checkpoint`` (:func:`_recording_checkpoint`),
    for a block whose body raised. Warns, and keeps the recording, when the
    block changed it in a way the timeline cannot take back.
    """
    if checkpoint is None:
        return
    scene = am.scene
    timeline_checkpoint, effects, speech_blocks, subcaptions, transcript = checkpoint
    if not scene.timeline_manager.roll_back_recording(timeline_checkpoint):
        warnings.warn(
            "A 'with' block or animated call raised after it had spawned or "
            "despawned a Mob (or otherwise changed what was recorded before "
            "it), so what it recorded before the error stays on the timeline "
            "and plays alongside what comes next. Re-run the script, or "
            "Scene.reset(), to start from a clean recording.",
            AlganWarning,
            stacklevel=_user_stacklevel(),
        )
        return
    audio = scene.audio_manager
    del scene.effects[effects:]
    del audio._speech_blocks[speech_blocks:]
    del audio._subcaptions[subcaptions:]
    audio.video_transcript = audio.video_transcript[:transcript]


class AnimationManager:
    """Per-Scene owner of the active animation-context stack.

    Each Scene has one. It holds whichever :class:`~.AnimationContext` is currently
    in effect, which is what decides how the next recorded animation is timed. The
    outermost context is a :class:`~.Seq` with a one-second unit, which is why
    top-level statements in a script play one after another for a second each.

    Parameters
    ----------
    scene
        The Scene that owns this manager. Defaults to ``None``.
    """

    def __init__(self, scene=None):
        self.scene = scene
        self.context = Seq(
            runtime_per_part=1.0,
            priority_level=0,
            easing=easings.smooth,
            record_funcs=True,
            record_attr_modifications=True,
            spawn_at_end=False,
            animation_manager=self,
        )
        self.execution_count = 0

    def get_execution_count(self) -> int:
        """Get the next recording sequence number, and advance the counter.

        Recorded events carry this so replay can reproduce the order they were
        authored in, which is what makes overlapping edits resolve consistently.

        Returns
        -------
        int
            The count before incrementing.
        """
        count = self.execution_count
        self.execution_count += 1
        return count

    def wait(self, t: float | None = None):
        """Hold still in the current context, leaving a pause.

        Animation
        ---------
        Recorded on the timeline: it consumes video time and nothing else.

        Parameters
        ----------
        t
            How long to wait, in seconds. Must be finite and zero or more. Defaults to
            ``None``, meaning one animation's runtime (1 second by default).

        Returns
        -------
        :class:`~.AnimationManager`
            This manager, so calls can be chained.
        """
        self.context.wait(t)
        return self


_ANIMATION_MANAGER_OVERRIDE = ContextVar(
    "algan_animation_manager_override", default=None
)


@contextmanager
def animation_manager_context(animation_manager):
    """Temporarily bind implicit AnimationContexts to one scene manager."""
    token = _ANIMATION_MANAGER_OVERRIDE.set(animation_manager)
    try:
        yield animation_manager
    finally:
        _ANIMATION_MANAGER_OVERRIDE.reset(token)


def animation_manager_bound(function):
    """Run an initialized Animatable method with its Scene manager bound."""

    @wraps(function)
    def wrapped(self, *args, **kwargs):
        scene = getattr(self, "scene", None)
        manager = getattr(scene, "animation_manager", None)
        if manager is None:
            # Some constructors call animated helpers before Animatable.__init__.
            # Those fast-path calls have no scene state to bind yet.
            return function(self, *args, **kwargs)
        with animation_manager_context(manager):
            return function(self, *args, **kwargs)

    return wrapped


def _active_animation_manager():
    override = _ANIMATION_MANAGER_OVERRIDE.get()
    if override is not None:
        return override
    return SceneManager.instance().current_scene.animation_manager


def active_scene_for_new_mob():
    """Return the SceneManager's current active scene."""
    return SceneManager.instance().current_scene


def animation_manager_for(*owners):
    """Resolve the one animation manager associated with ``owners``.

    Owners may be scenes, mobs, or nested Python collections containing them.
    A context cannot coherently combine mobs from different scenes, so mixed
    managers are rejected instead of silently recording into whichever scene
    happens to be globally active.
    """
    managers = []

    def collect(owner):
        if owner is None:
            return
        manager = getattr(owner, "animation_manager", None)
        if manager is not None:
            if not any(existing is manager for existing in managers):
                managers.append(manager)
            return
        scene = getattr(owner, "scene", None)
        manager = getattr(scene, "animation_manager", None)
        if manager is not None:
            if not any(existing is manager for existing in managers):
                managers.append(manager)
            return
        if isinstance(owner, dict):
            for value in owner.values():
                collect(value)
        elif isinstance(owner, (list, tuple, set, frozenset)):
            for value in owner:
                collect(value)

    for owner in owners:
        collect(owner)
    if len(managers) > 1:
        raise AlganConfigurationError(
            "One animation context cannot span multiple Scenes"
        )
    return managers[0] if managers else _active_animation_manager()


# Plain, rather than `@dataclass(kw_only=True)` with `runtime` opted back out of
# it. `kw_only` is 3.10, on both the decorator and `field()`, and it is evaluated
# when the class body runs -- so it made `import algan` a TypeError on 3.9, which
# `requires-python` claims to support. Every field here has a default, so nothing
# but the keyword-only constraint is lost, and that constraint only ever applied
# to this base class: `Sync`, `Lag`, `Seq`, `Off` and the rest declare their own
# `__init__` and take `runtime` positionally through it, which is the spelling
# users actually write.
@_guard_context_init
@dataclass
class AnimationContext:
    """Base class for the ``with`` blocks that control animation timing.

    A context decides *when* the animations recorded inside it happen: together,
    one after another, overlapping, or not at all. Use the subclasses
    rather than this class directly: :class:`~.Sync`, :class:`~.Seq`,
    :class:`~.Lag`, :class:`~.Off`, :class:`~.Audio`, :class:`~.Speech`.

    Contexts nest, and a nested context inherits every parameter left as ``None``
    from its parent, overriding only what it sets. On exit, a context with a
    ``runtime`` retroactively rescales all the timestamps recorded inside it, which
    is how you give a whole block a fixed runtime without timing its parts.

    A block whose body raises records nothing: what it recorded before the error
    is taken back off the timeline, so catching the exception (in a notebook, say)
    leaves the recording as if the block had not run. Python state the body
    changed (a Mob it built, a parent it gave one) stays. A block that spawned or
    despawned a Mob before raising cannot be taken back; it keeps its recording
    and warns with :class:`.AlganWarning`.

    Parameters
    ----------
    runtime
        Total runtime of this context, in seconds; the animations inside are
        rescaled to fit. Must be finite and zero or more. Defaults to ``None``, meaning the
        runtime follows from the animations themselves.
    runtime_per_part
        Runtime of each individual animation inside, in seconds. Must be finite
        and zero or more. Defaults to ``None``, meaning inherit from the parent context
        (``1.0`` at the top level). ``runtime`` overrides this.
    equalize_runtimes
        Whether to stretch every animation inside to the runtime of the longest one.
        Defaults to ``None`` (inherited; effectively False).
    lag_ratio
        Fraction of one animation's runtime to wait before starting the next: ``0``
        plays them together, ``1`` strictly in sequence, in between overlaps them.
        Defaults to ``None``, meaning inherit from the parent.
    priority_level
        Priority of this context. A context can only be overridden by one of equal or
        higher priority, which is what lets :class:`~.Off` resist an enclosing
        ``runtime``. Defaults to ``None``, meaning inherit (``0`` at the top level).
    easing
        Easing function mapping progress in ``[0, 1]`` to adjusted progress, e.g.
        ``easings.identity``. Replaces the parent's. Defaults to ``None``, meaning
        inherit (``easings.smooth`` at the top level).
    composed_easing
        Easing function to compose *with* the parent's rather than replace it. Defaults
        to ``None``. See :class:`~.ComposedEasing`.
    combine_easing
        Whether the rate function spans the whole block rather than each animation
        in it. With True, every animation inside takes its own slice of the curve
        across this context's runtime, rescaled so it still ends on its target:
        with the default easing, a :class:`~.Seq` of moves reads as one motion
        that eases in at the start of the block and out at its end, instead of
        stopping between moves. Defaults to False.
    record_funcs
        Whether animated functions inside are recorded on the Scene timeline.
        Defaults to ``None``, meaning inherit (True at the top level;
        :class:`~.Off` sets it False).
    record_attr_modifications
        Whether attribute changes inside are recorded on the Scene timeline. Defaults
        to ``None``, meaning inherit (True at the top level).
    prev_context
        The context this one was created inside. Defaults to ``None``; it is filled in
        on entry.
    spawn_at_end
        Whether Mobs created inside are held back and spawned together when the block
        ends. Defaults to ``None``, meaning inherit (False at the top level).
    new_animation
        Whether the enclosing context counts this whole block as one animation of
        its own, so its next animation starts after the block's runtime times its
        ``lag_ratio``; when False it carries on from wherever the block stopped.
        :class:`~.Lag` and its subclasses, and :class:`~.Off`, set it. Defaults to
        False.
    finished
        Internal: set when the block exits. Leave it unset. Defaults to False.
    new_mobs
        Internal: the Mobs created inside the block. Leave it unset. Defaults to
        ``None``, an empty list.
    child_contexts
        Internal: the contexts nested directly inside this one. Leave it unset.
        Defaults to ``None``, an empty list.
    kwargs
        Internal: keywords a nested context inherits, merged with its parent's on
        entry. Leave it unset. Defaults to ``None``, an empty dict.
    animation_manager
        The :class:`~.AnimationManager` to record against. Defaults to ``None``,
        meaning the active Scene's -- pass one explicitly when authoring a Scene that
        is not currently active.

    Raises
    ------
    :class:`.AlganConfigurationError`
        If ``runtime`` or ``runtime_per_part`` is not finite and non-negative,
        or a parameter is
        spelled the way Manim or an older Algan spelled it (``duration``,
        ``run_time``, ``rate_func``). Also if ``easing`` or ``composed_easing``
        is not a function that can be called with the progress alone.
    :class:`.ContextReuseError`
        If the same context object is entered by a second ``with`` block.
    """

    runtime: float | None = None
    runtime_per_part: float | None = None
    equalize_runtimes: bool | None = None
    lag_ratio: float | None = None
    priority_level: float | None = None
    easing: Callable[[], float] | None = None
    composed_easing: Callable[[], float] | None = None
    combine_easing: bool = False
    record_funcs: bool | None = None
    record_attr_modifications: bool | None = None
    # Out of the generated repr: these reach the whole context tree, every
    # Mob made in it and the Scene, so printing one context printed all of
    # them (megabytes for a real scene, from one debugger hover).
    prev_context: AnimationContext | None = field(default=None, repr=False)
    spawn_at_end: bool | None = None
    new_animation: bool | None = False
    finished: bool = False
    new_mobs: list | None = field(default=None, repr=False)
    child_contexts: list | None = field(default=None, repr=False)
    kwargs: Any = field(default=None, repr=False)
    animation_manager: Any = field(default=None, repr=False)

    def __post_init__(self):
        self.runtime = _reject_invalid_runtime("runtime", self.runtime)
        self.runtime_per_part = _reject_invalid_runtime(
            "runtime_per_part", self.runtime_per_part
        )
        if self.lag_ratio is not None:
            self.lag_ratio = _finite_number("ratio", self.lag_ratio, "a finite number")
            if self.lag_ratio < 0:
                # A negative ratio moves the cursor backwards, so each later
                # animation starts before the one recorded ahead of it -- and
                # before the block itself began, overlapping whatever came
                # earlier, or at the top level at a negative scene time whose
                # opening part is never shown.
                raise AlganConfigurationError(
                    f"ratio={self.lag_ratio!r} is negative, which would start "
                    f"each animation before the block began. Use a ratio of "
                    f"zero or more: 0 plays them together, 1 one after another."
                )
        _reject_invalid_easing(self, self.easing)
        _reject_invalid_easing(self, self.composed_easing, "composed_easing")
        if self.new_mobs is None:
            self.new_mobs = []
        if self.child_contexts is None:
            self.child_contexts = []
        if self.kwargs is None:
            self.kwargs = {}
        self.exit_callbacks = []
        self.timespan = TimelineSpan()
        # One context object, one ``with`` block.  See _reject_reuse.
        self._entered = False
        self._exited = False

    def _reject_reuse(self):
        """Refuse a second ``with`` on this object.

        A context is single-use: its timespan, its child list and its
        ``ContextVar`` reset token all describe one block. Entering the same
        object twice overwrites the token, so the first entry's override is
        never undone and every later context in the process resolves against
        the wrong :class:`~.AnimationManager` -- which silently turns every
        subsequent ``Sync`` and ``Lag`` into a sequence. Nesting an object in
        itself additionally makes ``prev_context`` self-referential, so the
        stack can never unwind.

        Contexts are cheap, so the fix is always to construct a new one.
        """
        if not (self._entered or self._exited):
            return
        name = type(self).__name__
        detail = (
            "is already being used by an enclosing 'with' block"
            if self._entered
            else "has already been used by a 'with' block that finished"
        )
        raise ContextReuseError(
            f"This {name} {detail}, and an animation context can only be "
            f"entered once. Construct a new one for each block:\n\n"
            f"    with {name}(...):\n"
            f"        ...\n"
            f"    with {name}(...):   # a second object, not the same one\n"
            f"        ...\n\n"
            f"A context's timing describes one block, so reusing the object "
            f"would carry the first block's cursor and children into the second."
        )

    def __enter__(self):
        self._reject_reuse()
        self._entered = True
        am = self.animation_manager or _active_animation_manager()
        self.animation_manager = am
        if self.priority_level is None:
            self.priority_level = am.context.priority_level
        if am.context.priority_level > self.priority_level:
            self.ignored = True
            self._manager_override_token = _ANIMATION_MANAGER_OVERRIDE.set(am)
            return am.context

        self.ignored = False
        self.prev_context = am.context
        am.context = self
        self.prev_context.add_child_context(self)

        def inherit_missing_value(attr):
            if self.__getattribute__(attr) is None:
                self.__setattr__(attr, self.prev_context.__getattribute__(attr))

        # A composed easing layers on top of the one already in effect, and
        # that includes one an enclosing context composed: inheriting only
        # when unset made an inner ComposedEasing silently replace an outer.
        own_composed_easing = self.composed_easing
        enclosing_composed_easing = self.prev_context.composed_easing
        for attr in [
            "runtime_per_part",
            "lag_ratio",
            "priority_level",
            "easing",
            "composed_easing",
            "record_funcs",
            "record_attr_modifications",
            "spawn_at_end",
        ]:
            inherit_missing_value(attr)
        if own_composed_easing is not None and enclosing_composed_easing is not None:
            self.composed_easing = _compose_easings(
                enclosing_composed_easing, own_composed_easing
            )

        self.easing = copy.deepcopy(self.easing)
        self.composed_easing = copy.deepcopy(self.composed_easing)
        new_kwargs = self.kwargs
        self.kwargs = self.prev_context.kwargs | new_kwargs

        t = self.prev_context.timespan.current_time
        self.timespan = TimelineSpan(t, t, t)
        self._recording_checkpoint = _recording_checkpoint(am)
        self._manager_override_token = _ANIMATION_MANAGER_OVERRIDE.set(am)
        return self

    @property
    def current_time(self):
        """Where the authoring cursor sits within this context, in seconds.

        The time the next animation recorded in this context will start at.
        Assign any finite number -- a 0-d tensor or NumPy scalar too -- to move
        it; a NaN or an infinity raises :class:`.AlganConfigurationError`.
        """
        return self.timespan.current_time

    @current_time.setter
    def current_time(self, value):
        """Move the authoring cursor to ``value`` seconds."""
        self.timespan.current_time = _finite_number("current_time", value)

    @property
    def end_time(self):
        """The furthest time anything recorded in this context reaches, in seconds.

        Like :attr:`current_time`, it takes any finite number.
        """
        return self.timespan.original_end

    @end_time.setter
    def end_time(self, value):
        """Set this context's end time to ``value`` seconds."""
        self.timespan.original_end = _finite_number("end_time", value)

    def add_exit_callback(self, callback):
        """Register work to run once this block has finished, at its end time.

        The callback runs after everything inside the block has been recorded
        and rescaled, with the authoring cursor placed at this context's end, so
        anything the callback records lands after the whole block. Callbacks run
        in reverse registration order, so nested set-up unwinds the way it was
        applied.

        This exists for changes that have to outlive the statement that asked for
        them: :meth:`~.Mob.wave_color` refines a Mob's sampling so its color
        wave renders smoothly, and can only drop that resolution again once
        nothing further will be recorded alongside the wave.

        Parameters
        ----------
        callback
            Zero-argument callable.
        """
        self.exit_callbacks.append(callback)

    def add_child_context(self, c):
        """Register a nested context, so this one's rescaling reaches it.

        Called when a context is entered inside this one.

        Parameters
        ----------
        c
            The child :class:`~.AnimationContext`.
        """
        self.child_contexts.append(c)

    def _unlink_from_parent(self):
        """Internal: drop this exited context from its parent's children.

        Only for a context that recorded nothing and took no time, such as
        the one frame materialization runs in: nothing then rescales through
        it, and left linked it would be kept for the Scene's life. Searched
        from the end by identity, since it is normally the last child, and
        the generated ``__eq__`` compares every field.
        """
        if getattr(self, "ignored", True) or self.prev_context is None:
            return
        siblings = self.prev_context.child_contexts
        for i in range(len(siblings) - 1, -1, -1):
            if siblings[i] is self:
                del siblings[i]
                return

    def get_timespan(self):
        """Get this context's timespan object.

        Returns
        -------
        :class:`~algan.animation_timeline.timeline.TimelineSpan`
            The span holding this context's start, cursor and end times.
        """
        return self.timespan

    def get_end_time(self):
        """Get the time this context ends, in seconds, after any rescaling.

        Returns
        -------
        float
            End time on the Scene timeline.
        """
        return self.timespan.get_time(self.timespan.original_end)

    def get_current_time(self):
        """Get the current authoring time, in seconds, after any rescaling.

        Returns
        -------
        float
            The time the next recorded animation starts at.
        """
        return self.timespan.get_current_time()

    def get_current_end_time(self):
        """Get the time an animation started now would finish, in seconds.

        Returns
        -------
        float
            The current time plus one animation's runtime.
        """
        return self.timespan.current_time + self.runtime_per_part

    def add_mob(self, mob):
        """Record that a Mob was created in this context.

        Bubbles up to enclosing contexts too, which is how :class:`~.SlideShow` knows
        what to clear at the end.

        Parameters
        ----------
        mob
            The Mob that was created.

        Returns
        -------
        :class:`~.AnimationContext`
            This context, so calls can be chained.
        """
        self.new_mobs.append(mob)
        if self.prev_context is not None:
            self.prev_context.add_mob(mob)
        return self

    def get_descendants(self, include_self: bool = True):
        """Get this context and every context nested inside it, flattened.

        Parameters
        ----------
        include_self
            Whether this context is the first element. Defaults to True.

        Returns
        -------
        list[:class:`~.AnimationContext`]
            This context (unless excluded) followed by all nested contexts.
        """
        # Context trees can be both broad and deeply nested (a neural-network
        # activation records tens of thousands of small contexts).  Building
        # one recursively nested list per child and then feeding it through
        # the generic ``traverse`` helper made each query visit the tree twice
        # and perform an ``Iterable``/tensor check for every intermediate
        # list.  A stack gives the same depth-first, authoring-order result in
        # one pass without recursion or temporary trees.
        descendants = []
        stack = [self] if include_self else list(reversed(self.child_contexts))
        while stack:
            context = stack.pop()
            descendants.append(context)
            stack.extend(reversed(context.child_contexts))
        return descendants

    def rewind(self, num_frames: float):
        """Move the authoring cursor backwards, so what follows is recorded earlier.

        Animation
        ---------
        Not animated: this moves the cursor, not any Mob. Animation recorded after
        this call overlaps what was recorded before it.

        Parameters
        ----------
        num_frames
            How far back to move the cursor, in the context's own time units.
        """
        self.timespan.current_time = self.timespan.current_time - num_frames

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self._entered = False
        self._exited = True
        token = getattr(self, "_manager_override_token", None)
        if self.ignored:
            if token is not None:
                _ANIMATION_MANAGER_OVERRIDE.reset(token)
                self._manager_override_token = None
            return False

        am = self.animation_manager or _active_animation_manager()
        try:
            if exc_type is not None:
                # The failed context must not participate in later rescaling.
                if (
                    self.prev_context is not None
                    and self in self.prev_context.child_contexts
                ):
                    self.prev_context.child_contexts.remove(self)
                # Nor may what it recorded before the error: a caught exception
                # (a notebook, a REPL) would leave half of the block playing
                # alongside whatever is written next.
                _roll_back_recording(am, getattr(self, "_recording_checkpoint", None))
                return False

            def rescale(x, b=self.timespan.original_start, s=1):
                return (x - b) * s + b

            rescaled = False
            if self.equalize_runtimes:
                runtimes = [
                    child.timespan.end - child.timespan.start
                    for child in self.child_contexts
                ]
                positive_runtimes = [runtime for runtime in runtimes if runtime > 0]
                max_runtime = max(positive_runtimes, default=0)
                shift = 0.0
                for child, runtime in zip(self.child_contexts, runtimes):
                    # Empty / Off child contexts already have the desired zero
                    # runtime and must not cause a division by zero.
                    start = child.timespan.start
                    scale = max_runtime / runtime if runtime > 0 else 1.0
                    rescaled = rescaled or scale != 1 or shift != 0
                    for descendant in child.get_descendants(include_self=True):
                        span = descendant.timespan
                        span.start = (span.start - start) * scale + start + shift
                        span.end = (span.end - start) * scale + start + shift
                        span.current_time = (
                            (span.current_time - start) * scale + start + shift
                        )
                    if runtime > 0:
                        shift += (max_runtime - runtime) * self.lag_ratio
                self.timespan.original_end = max(
                    self.timespan.original_end + shift,
                    max(
                        (child.timespan.end for child in self.child_contexts),
                        default=self.timespan.original_end,
                    ),
                )
                self.timespan.current_time += shift

            if self.runtime is not None:
                my_runtime = max(
                    self.timespan.original_end - self.timespan.original_start,
                    1e-6,
                )
                scale = self.runtime / my_runtime
                # An Off block, and any other that took no time, moves nothing.
                rescaled = rescaled or (
                    scale != 1
                    and self.timespan.original_end > self.timespan.original_start
                )

                for child in self.get_descendants(include_self=False):
                    child.timespan.start = rescale(child.timespan.start, s=scale)
                    child.timespan.end = rescale(child.timespan.end, s=scale)
                self.timespan.start = rescale(self.timespan.original_start, s=scale)
                self.timespan.end = rescale(self.timespan.original_end, s=scale)
                self.timespan.current_time = rescale(
                    self.timespan.current_time, s=scale
                )
            else:
                self.timespan.start = self.timespan.original_start
                self.timespan.end = self.timespan.original_end

            self.finished = True
            # Subsequent parent updates and spawn-at-end work must execute in
            # the parent context, just as normal authoring after the with block.
            am.context = self.prev_context
            if self.record_funcs:
                am.context.timespan.original_end = max(
                    am.context.timespan.original_end, self.timespan.end
                )
                if self.new_animation:
                    am.context.timespan.current_time = (
                        self.timespan.start
                        + (self.timespan.end - self.timespan.start)
                        * am.context.lag_ratio
                    )
                else:
                    am.context.timespan.current_time = self.timespan.current_time

            _settle_updater_removals(am, self, rescaled)

            if self.spawn_at_end and not am.context.spawn_at_end:
                with Sync(animation_manager=am):
                    for mob in sorted(
                        self.new_mobs, key=lambda item: -item.anchor_priority
                    ):
                        mob.spawn()
            if self.exit_callbacks:
                self._run_exit_callbacks(am.context)
            if am.context.prev_context is None:
                # Back at the top level. A project still taken inside this
                # block may have asked to stop the scene early: it waited for
                # the block to close, since its timing is the block's.
                run = getattr(am.scene, "_project_run", None)
                if run is not None:
                    run.stop_if_pending()
            return False
        finally:
            # Context-stack restoration is unconditional.  In particular, an
            # exception raised by user code or by finalization must never leave
            # this context installed globally after the with statement exits.
            if am.context is self:
                am.context = self.prev_context
            if token is not None:
                _ANIMATION_MANAGER_OVERRIDE.reset(token)
                self._manager_override_token = None

    def _run_exit_callbacks(self, parent):
        """Run the callbacks registered with :meth:`add_exit_callback`.

        They run in the parent context (this one has already been popped) with
        its cursor moved to this block's end, so whatever they record follows
        everything recorded inside the block. The cursor is put back afterwards
        so the callbacks do not disturb the parent's own timing.
        """
        callbacks, self.exit_callbacks = self.exit_callbacks, []
        cursor = parent.timespan.current_time
        parent.timespan.current_time = max(cursor, self.timespan.end)
        try:
            for callback in reversed(callbacks):
                callback()
        finally:
            parent.timespan.current_time = cursor

    def increment_times(self):
        """Advance the cursor after recording one animation.

        How much it moves is what distinguishes the contexts: ``lag_ratio`` of one
        animation's runtime, so :class:`~.Sync` (0) leaves the cursor put and
        :class:`~.Seq` (1) moves it past the whole animation. Called by the
        ``animated_function`` machinery; you do not call it yourself.
        """
        self.timespan.original_end = max(
            self.timespan.original_end,
            self.timespan.current_time + self.runtime_per_part,
        )
        self.timespan.current_time = (
            self.timespan.current_time + self.runtime_per_part * self.lag_ratio
        )

    def wait(self, t: float | None = None):
        """Hold still, leaving a pause before the next animation.

        Animation
        ---------
        Recorded on the timeline: it consumes video time and nothing else. As with
        any animation in this context, the cursor advances by ``lag_ratio`` of the
        wait, so a wait inside a :class:`~.Sync` extends the block without pushing
        later animations back.

        Parameters
        ----------
        t
            How long to wait, in seconds. Must be zero or more. Defaults to
            ``None``, meaning one animation's runtime (``runtime_per_part``,
            1 second by default).

        Raises
        ------
        :class:`.AlganConfigurationError`
            If ``t`` is not a finite, non-negative number.
        """
        if t is None:
            t = self.runtime_per_part
        t = _reject_invalid_runtime("t", t)
        self.timespan.original_end = max(
            self.timespan.original_end, self.timespan.current_time + t
        )
        self.timespan.current_time = self.timespan.current_time + t * self.lag_ratio

    def on_create_extra(self, animatable):
        """Hook for behaviour to add whenever a Mob spawns in this context.

        Does nothing by default. :class:`~.SlideShow` overrides it to pause after each
        spawn; override it in your own context subclass for similar effects.

        Parameters
        ----------
        animatable
            The Mob being spawned.

        Returns
        -------
        :class:`~.AnimationContext`
            This context.
        """
        return self

    def on_destroy_extra(self, animatable):
        """Hook for behaviour to add whenever a Mob despawns in this context.

        Does nothing by default.

        Parameters
        ----------
        animatable
            The Mob being despawned.

        Returns
        -------
        :class:`~.AnimationContext`
            This context.
        """
        return self

    def on_init_extra(self, animatable):
        """Hook for behaviour to add whenever a Mob is constructed in this context.

        Does nothing by default; :class:`~.OnInit` overrides it to run a function of
        your choosing.

        Parameters
        ----------
        animatable
            The Mob being constructed.

        Returns
        -------
        :class:`~.AnimationContext`
            This context.
        """
        return self

    def on_init(self, animatable):
        """Run construction hooks for this context and every enclosing one.

        Parameters
        ----------
        animatable
            The Mob being constructed.
        """
        self.on_init_extra(animatable)
        if self.prev_context is not None:
            self.prev_context.on_init(animatable)

    def on_create(self, animatable):
        """Run spawn hooks for this context and every enclosing one.

        Parameters
        ----------
        animatable
            The Mob being spawned.
        """
        self.on_create_extra(animatable)
        if self.prev_context is not None:
            self.prev_context.on_create(animatable)

    def on_destroy(self, animatable):
        """Run despawn hooks for this context and every enclosing one.

        Parameters
        ----------
        animatable
            The Mob being despawned.
        """
        self.on_destroy_extra(animatable)
        if self.prev_context is not None:
            self.prev_context.on_destroy(animatable)


class NoExtra(AnimationContext):
    """Suppress enclosing contexts' spawn/despawn extras inside this block.

    Some contexts add behaviour to every spawn or despawn -- :class:`~.SlideShow`
    inserts a pause around each one, for instance. Wrapping code in ``NoExtra``
    stops those additions from applying to spawns inside the block, while leaving
    the timing behaviour of the enclosing context intact.

    Examples
    --------
    .. code-block:: python

        with SlideShow():
            title.spawn()  # gets the slideshow pauses
            with NoExtra(priority_level=1):
                helper.spawn()  # does not
    """

    def on_create(self, animatable):
        """Do nothing, dropping enclosing contexts' spawn extras.

        Parameters
        ----------
        animatable
            The Mob being spawned.

        Returns
        -------
        :class:`~.NoExtra`
            This context.
        """
        return self

    def on_destroy(self, animatable):
        """Do nothing, dropping enclosing contexts' despawn extras.

        Parameters
        ----------
        animatable
            The Mob being despawned.

        Returns
        -------
        :class:`~.NoExtra`
            This context.
        """
        return self


class Off(AnimationContext):
    """Apply changes instantly, with no animation and no video time.

    Everything inside the block takes effect at once: the scene jumps straight to
    the new state, and the video is no longer for it. This is how you set a scene
    up (position, color, materials, etc) without the viewer watching things slide
    into place, and how you make a cut rather than a transition.

    ``Off`` takes priority over enclosing contexts by default, so a ``runtime``
    further out cannot stretch it back into an animation.

    Parameters
    ----------
    priority_level
        Priority of this context; contexts can only be overridden by ones of equal
        or higher priority. Defaults to ``1``, above the ordinary default of ``0``,
        which is what keeps enclosing timing from re-animating this block.
    **kwargs
        Passed to :class:`~.AnimationContext`. ``record_funcs`` defaults to False
        here, so nothing inside is recorded as a timed event.

    Examples
    --------
    .. code-block:: python

        with Off():
            square.move(RIGHT * 3)  # teleports, takes no video time
            square.color = BLUE

    See Also
    --------
    :class:`~.Sync` : Play the block's animations simultaneously.
    :class:`~.Seq` : Play them one after another.
    """

    def __init__(self, priority_level: float = 1, **kwargs):
        if "record_funcs" not in kwargs:
            kwargs["record_funcs"] = False
        for name in ("runtime", "run_time", "duration"):
            if name in kwargs:
                # Off fixes its own runtime at 0, so the generic "Algan spells
                # it 'runtime'" hint would point at a spelling that fails too.
                raise _TimingParameterError(
                    f"An Off block applies its changes instantly, so it takes "
                    f"no {name!r}. To animate the changes over a time, use "
                    f"Seq(runtime=...) or Sync(runtime=...) instead of Off()."
                )
        super().__init__(
            lag_ratio=1,
            runtime_per_part=0,
            runtime=0,
            priority_level=priority_level,
            new_animation=True,
            **kwargs,
        )


def _reject_fixed_lag_ratio(name, fixed, kwargs):
    """Explain that ``Sync`` and ``Seq`` are ``Lag`` with the ratio decided.

    Both fix their own ratio when they call ``Lag``, so a caller's keyword
    collided with it and Python reported "got multiple values for keyword
    argument" against ``Lag.__init__`` -- an internal class the caller never
    mentioned. ``lag_ratio`` is caught alongside ``ratio`` because it is what a
    reader arriving from Manim writes.
    """
    for spelling in ("ratio", "lag_ratio"):
        if spelling in kwargs:
            given = kwargs[spelling]
            break
    else:
        return
    raise TypeError(
        f"{name} is Lag with ratio={fixed}, so it takes no {spelling} of "
        f"its own. Use Lag({given!r}) for that overlap, or {name}() for "
        f"ratio={fixed}."
    )


class Lag(AnimationContext):
    """Overlap the block's animations, each starting partway into the last.

    Each animation begins after a fraction of the previous one has
    played, giving a cascade or ripple. Animating a list of Mobs inside
    ``Lag(0.1)`` is the usual way to make them arrive in a wave rather than
    together.

    Parameters
    ----------
    ratio
        Fraction of one animation's runtime to wait before starting the next.
        ``0`` is fully simultaneous, ``1`` fully sequential, ``0.1`` starts each
        animation when the previous one is a tenth done. Can be larger than 1,
        in which case it introduces a pause (wait) after each animation finishes.
        Must be finite and zero or more. Defaults to ``0.5``.
    runtime
        Duration of the whole block in seconds; the animations inside are
        rescaled to fit, keeping their relative timing. Must be finite and
        non-negative. Defaults to ``None``, meaning the runtime follows from the
        animations themselves.
    **kwargs
        Passed to :class:`~.AnimationContext` .

    Examples
    --------
    .. code-block:: python

        with Lag(0.2):
            for square in squares:
                square.move(UP)

    See Also
    --------
    :class:`~.Sync` : ``Lag(0)``.
    :class:`~.Seq` : ``Lag(1)``.
    """

    def __init__(self, ratio: float = 0.5, runtime: float | None = None, **kwargs):
        if "lag_ratio" in kwargs:
            raise _TimingParameterError(
                f"'lag_ratio' is not a Lag parameter; Lag spells it 'ratio'. "
                f"Write:\n\n    with Lag({kwargs['lag_ratio']!r}):\n        ...\n"
            )
        super().__init__(runtime, lag_ratio=ratio, new_animation=True, **kwargs)


class Sync(Lag):
    """Play the block's animations all at the same time.

    Everything inside starts together, and each child keeps its own duration,
    so the block ends when the longest child finishes. An explicit ``runtime``
    rescales the whole block to that duration, keeping the children's relative
    durations: a 1-second move beside a 3-second sequence still finishes first.
    Pass ``equalize_runtimes=True`` to stretch every nonzero child, including a
    nested sequence, to the longest one first.

    Steps that must happen in order still need a :class:`~.Seq`, even on one
    Mob: ``spawn()``, a move and ``despawn()`` written side by side here all
    start together, so the Mob fades out while it fades in and is never seen
    (Algan warns with :class:`~algan.errors.NeverVisibleMobWarning`). Nest them
    in a ``Seq`` inside the block, as in the second example.

    Animation
    ---------
    Controls the timing of animations recorded inside the block. Instantaneous
    changes inside ``Off()`` stay instantaneous.

    Parameters
    ----------
    runtime
        Duration of the whole block in seconds. Must be finite and
        non-negative. Defaults to ``None``, meaning the longest child's
        duration.
    **kwargs
        Passed to :class:`~.Lag` with ``ratio=0``. ``equalize_runtimes=True``
        makes every child last the whole block.

    Examples
    --------
    .. code-block:: python

        with Sync():  # both happen over one second
            square.rotate(90, OUT)
            square.color = BLUE

    A bead that appears, travels and disappears while the square turns:

    .. code-block:: python

        with Sync():
            square.rotate(90, OUT)
            with Seq():  # one after another, inside the Sync
                bead.spawn()
                bead.move_to(RIGHT * 3)
                bead.despawn()
    """

    def __init__(self, runtime: float | None = None, **kwargs):
        _reject_fixed_lag_ratio("Sync", 0, kwargs)
        super().__init__(ratio=0, runtime=runtime, **kwargs)


class Seq(Lag):
    """Play the block's animations one after another.

    Each animation starts as the previous one finishes, so the block lasts as long
    as all of them put together. This is what statements at the top level of a
    script already do; reach for ``Seq`` when you need to give a run of animations a
    combined runtime, or to sequence inside a :class:`~.Sync`.

    Parameters
    ----------
    runtime
        Duration of the whole block in seconds; the animations inside are
        rescaled to fit, keeping their relative durations. Must be finite and
        non-negative. Defaults to ``None``, meaning the sum of their durations.
    **kwargs
        Passed to :class:`~.Lag` with ``lag_ratio=1``.

    Examples
    --------
    .. code-block:: python

        with Seq(runtime=2):  # three moves squeezed into two seconds
            square.move(RIGHT)
            square.move(UP)
            square.move(LEFT)
    """

    def __init__(self, runtime: float | None = None, **kwargs):
        _reject_fixed_lag_ratio("Seq", 1, kwargs)
        super().__init__(ratio=1, runtime=runtime, **kwargs)


def _audio_file_path(source) -> str:
    """``source`` as the string moviepy opens, raising if no file is there.

    moviepy checks only after FFmpeg has failed to read the file, so its
    ``FileNotFoundError`` arrived chained to an internal ``TypeError``, and the
    half-built reader then printed an ``AttributeError`` from its ``__del__``.
    A URL, or another of FFmpeg's protocols such as ``concat:``, is left for
    FFmpeg to open.
    """
    path = os.fsdecode(source)
    if not os.path.isfile(path) and not _is_ffmpeg_protocol(path):
        if os.path.isdir(path):
            raise IsADirectoryError(
                f"Audio takes an audio file, and {path!r} is a directory."
            )
        where = os.path.abspath(path)
        seen_from = (
            "" if where == path else f", which is {where!r} from the current directory"
        )
        raise FileNotFoundError(f"Audio found no file at {path!r}{seen_from}.")
    if _FFMPEG_PROTOCOL.match(path) and not _is_ffmpeg_protocol(path):
        # A file named like take:2.wav, which FFmpeg would take for a protocol;
        # an absolute path it reads as a file.
        return os.path.abspath(path)
    return path


class Audio(AnimationContext):
    """Play a sound, and fit the block's animations to its length.

    The context's runtime is taken from the audio, so whatever you animate inside
    is stretched or squeezed to finish with the sound. That inversion is the point:
    you describe what should happen while a clip plays, rather than timing the clip
    against the animation. A block that animates nothing holds still for the
    sound, so the next block starts when it ends.

    Parameters
    ----------
    source
        Path to an audio file, or an already-loaded moviepy audio clip. The
        path is a ``str`` or a :class:`~pathlib.Path`; a relative one is looked
        for in the working directory and then beside the running script, as an
        image's is.
    wait_at_end
        Extra seconds to hold after the audio finishes, before the block ends.
        Defaults to ``0``.
    **kwargs
        Passed to :class:`~.AnimationContext`. Note ``runtime`` is set from the
        audio and should not be passed.

    Raises
    ------
    FileNotFoundError
        If ``source`` is a path with no file at it.
    IsADirectoryError
        If ``source`` is the path of a directory.
    OSError
        If FFmpeg reads no sound from the file: it is damaged, is no audio
        format FFmpeg knows, or is a video without a sound track.
    TypeError
        If ``source`` is neither a path nor an audio clip.

    Examples
    --------
    .. code-block:: python

        with Audio("whoosh.wav"):
            square.move(RIGHT * 5)  # takes exactly as long as the clip

    See Also
    --------
    :class:`~.Speech` : The same, driven by a line of narration transcript.
    """

    def __init__(
        self,
        source: str | os.PathLike | AudioClip,
        *,
        wait_at_end: float = 0.0,
        **kwargs,
    ):
        audio_clip = source
        if isinstance(source, (str, os.PathLike)):
            # Lazy: opens no decoder until the mix, which closes it again.
            audio_clip = _cached_audio_file_clip(
                _audio_file_path(resolve_asset_path(source))
            )
        elif not hasattr(source, "duration"):
            raise TypeError(
                "Audio takes the path of an audio file or a moviepy audio clip, "
                f"got {type(source).__name__}."
            )
        # ``duration`` is moviepy's attribute name -- not Algan's ``runtime``.
        kwargs["runtime"] = audio_clip.duration + wait_at_end
        super().__init__(**kwargs)
        self.audio_clip = audio_clip
        self._audio_effect = None

    def __enter__(self):
        context = super().__enter__()
        if (
            not self.ignored
            and self.prev_context.runtime_per_part > 0
            and (self.prev_context.runtime is None or self.prev_context.runtime > 0)
        ):
            self._audio_effect = AudioEffect(self.audio_clip, self.get_current_time())
            self.animation_manager.scene.add_effect(self._audio_effect)
        return context

    def __exit__(self, exc_type, exc_val, exc_tb):
        # A block that animates nothing takes no time, so its sound played over
        # whatever came next -- the next line of narration included. Hold still
        # instead; the block's runtime stretches the hold to the clip's length.
        if (
            exc_type is None
            and self._audio_effect is not None
            and self.timespan.original_end <= self.timespan.original_start
        ):
            self.wait(1)
        return super().__exit__(exc_type, exc_val, exc_tb)


class Speech(Audio):
    """Narrate a line, and fit the block's animations to how long it takes to say.

    The script text is looked up in the Scene's audio manager, and the block runs
    for exactly as long as that narration. Write the sentence, animate what should
    happen while it is spoken, and the timing follows -- which is how a whole
    explanatory video stays in sync with its voiceover.

    Parameters
    ----------
    transcript
        The line of narration to play. It is appended to the Scene's transcript and
        used to select the matching audio.
    wait_at_end
        Extra seconds to hold after the line finishes. Defaults to ``1``, leaving a
        beat between sentences.
    **kwargs
        Passed to :class:`~.Audio`.

    Examples
    --------
    .. code-block:: python

        with Speech("Now watch what happens when we double it."):
            square.scale(2)
    """

    def __init__(self, transcript, *, wait_at_end: float = 1.0, **kwargs):
        animation_manager = (
            kwargs.get("animation_manager") or _active_animation_manager()
        )
        kwargs["animation_manager"] = animation_manager
        audio_manager = animation_manager.scene.audio_manager
        # Where the transcript stood before this line, so a block that raises
        # takes its own line back out too (see __enter__).
        self._audio_before = (
            len(audio_manager._speech_blocks),
            len(audio_manager.video_transcript),
        )
        audio_manager.append_script(transcript)
        super().__init__(
            audio_manager.get_speech(transcript), wait_at_end=wait_at_end, **kwargs
        )
        self._speech_block = audio_manager._record_speech(transcript, self.audio_clip)

    def __enter__(self):
        context = super().__enter__()
        if self._audio_effect is not None:
            self._speech_block.start_time_func = self._audio_effect.start_time_func
        checkpoint = getattr(self, "_recording_checkpoint", None)
        if checkpoint is not None and not self.ignored:
            # The line was added when the block was built, just before entry.
            timeline, effects, _, subcaptions, _ = checkpoint
            speech_blocks, transcript = self._audio_before
            self._recording_checkpoint = (
                timeline,
                effects,
                speech_blocks,
                subcaptions,
                transcript,
            )
        return context


class SlideShow(Seq):
    """Present Mobs one at a time, pausing on each, and clear up at the end.

    A :class:`~.Seq` with presentation manners: every Mob spawned inside gets a
    one-second pause after it appears, so the viewer has time to read it, and when
    the block ends everything spawned inside is despawned together, followed by one
    more pause on the cleared slide. Good for stepping through a list of points.

    Examples
    --------
    .. code-block:: python

        with SlideShow():
            Tex("First point").spawn()
            Tex("Second point").move_to(DOWN).spawn()
        # both fade out here
    """

    def on_create_extra(self, animatable):
        """Pause for a second after a Mob spawns, so it can be read.

        Parameters
        ----------
        animatable
            The Mob that was just spawned.
        """
        animatable.wait(1)

    def on_destroy_extra(self, animatable):
        """Pause for a second after a Mob despawns.

        Parameters
        ----------
        animatable
            The Mob that was just despawned.
        """
        animatable.wait(1)

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Despawn everything spawned inside the block, then pause.

        The despawns run together inside a :class:`~.Sync`, so the slide clears in one
        beat rather than item by item. A block that raised records no clear-up: the
        error propagates as it was raised.
        """
        super().__exit__(exc_type, exc_val, exc_tb)
        if exc_type is not None or self.ignored:
            return False
        with Sync(animation_manager=self.animation_manager):
            for mob in self.new_mobs:
                mob.despawn()
        # This block has exited, so the pause belongs to the enclosing context:
        # ``self.wait()`` here only moved this block's own, already-read cursor.
        self.animation_manager.wait(self.runtime_per_part)
        return False


class OnInit(AnimationContext):
    """Run a function over every Mob constructed inside the block.

    A hook for applying the same setup to a batch of Mobs without repeating it --
    a shared material, a starting position, a shader.

    Parameters
    ----------
    func
        Callable taking one Mob, called as each Mob inside the block is
        constructed.
    **kwargs
        Passed to :class:`~.AnimationContext`.

    Examples
    --------
    .. code-block:: python

        with OnInit(lambda mob: mob.set_material(MeshStandardMaterial())):
            shapes = [Sphere() for _ in range(3)]
    """

    def __init__(self, func, **kwargs):
        super().__init__(**kwargs)
        self.func = func

    def on_init_extra(self, animatable):
        """Apply this context's function to a newly constructed Mob.

        Parameters
        ----------
        animatable
            The Mob that was just constructed.
        """
        self.func(animatable)


class ComposedEasing(AnimationContext):
    """Bend the timing of the block's animations through an extra rate function.

    The given function is composed with whatever rate function is already in effect,
    rather than replacing it, so an enclosing ease is kept and this one layers on
    top. Use it to make a run of animations rush, dawdle or bounce without
    restating the base easing. Nested ``ComposedEasing`` blocks compose too: the
    innermost function bends the progress first, then each enclosing one, then the
    base easing.

    Parameters
    ----------
    rfunc
        Rate function mapping progress in ``[0, 1]`` to adjusted progress. Composed
        with the enclosing context's rate function. It should map ``1`` to ``1``:
        when an animation ends its Mob holds the animation's target, so a function
        that finishes elsewhere jumps there on the last frame.
    **kwargs
        Passed to :class:`~.AnimationContext`.

    Examples
    --------
    .. code-block:: python

        with ComposedEasing(easings.ease_out_bounce):
            square.move(RIGHT)  # arrives with a bounce
    """

    def __init__(self, rfunc, **kwargs):
        kwargs["composed_easing"] = rfunc
        super().__init__(**kwargs)

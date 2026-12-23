"""The base of every animatable object, and the ``@animated_function`` decorator.

:class:`Animatable` is what makes an object part of a Scene's timeline. It owns
the object's Scene, its id (which keys its rows in the timeline's shared
buffers), its :class:`~algan.animation_timeline.timeline.Lifespan`, and the
attribute machinery that turns ``mob.color = BLUE`` into a recorded edit rather
than an immediate write. ``spawn``, ``despawn``, ``clone`` and ``add_updater``
live here.

``@animated_function`` is how a plain function becomes an animation. The wrapper
enters a child animation context, records a ``FunctionApplicationEvent`` against
it, and lets the timeline re-execute the function per frame with interpolated
arguments -- so the function itself is written once, for a single moment, and
Algan produces the motion. Arguments named in ``animated_args`` are the ones
interpolated; the rest are held fixed.

Note the constraint that follows from the recording model: events must be
recorded against a context that is *entered and exited*, because only ``__exit__``
applies the context's time rescaling. Anything recording events by hand has to
wrap itself in a context of its own.
"""

from __future__ import annotations

import copy
import inspect
import re
import types
import warnings
import weakref
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from functools import wraps
from itertools import islice

import torch

from algan.animation_timeline.animation_contexts import (
    AnimationContext,
    AnimationManager,
    Off,
    Seq,
    Sync,
    _reject_context_kwargs,
    active_scene_for_new_mob,
    animation_manager_bound,
)

# Re-exported for backwards compatibility (it used to be defined here).
from algan.animation_timeline.timeline import (  # noqa: F401
    HIERARCHY_VERSION,
    SPAWN_VERSION,
    STRUCTURE_VERSION,
    TIME_PARAMETER_NAME,
    RowRanges,
    TimelineEvent,
    TimelineManager,
    _arguments_by_name,
    _call_recorded,
    _opt_disabled,
    bump_recording_rewrite_version,
)
from algan.animation_timeline.updater_settlement import _ITSELF, UnsettledRemovals
from algan.constants.color import BLACK, Color
from algan.errors import (
    AlganConfigurationError,
    AlganWarning,
    AnimatedBeforeSpawnWarning,
    DespawnedMobWarning,
    HierarchyError,
    NeverVisibleMobWarning,
    UnsupportedFeatureError,
    _user_location,
    _user_stacklevel,
    _warn_at,
)
from algan.scene import Scene
from algan.utils.python_utils import callable_signature
from algan.utils.tensor_utils import HANDLED_FUNCTIONS, cast_to_tensor

#: Bumped whenever an animatable property is attached to a class, so per-class
#: views of "what can this be told to set" can be cached across Mobs.
ANIMATABLE_PROPERTY_VERSION = [0]

#: What a view (``clone(clone_data=False)``) shares with its source besides
#: every plain tensor attribute, instead of deep-copying it. A view only reads
#: these: the relation table is never written after construction, and the
#: member offsets are keyed on the ``parent_batch_sizes`` tensor shared with
#: them (``Mob._member_offsets``).
_VIEW_SHARED_ATTRS = frozenset(("attr_to_relations", "_member_offsets_cache"))

#: Exactly the types ``copy.deepcopy`` returns unchanged (``copy._deepcopy_atomic``),
#: which make up most of a Mob's ``__dict__``. ``__deepcopy__`` assigns them
#: directly rather than paying a dispatch and a memo lookup apiece.
_DEEPCOPY_RETURNS_ITSELF = frozenset(
    (type(None), bool, int, float, complex, str, bytes, type, types.FunctionType)
)

#: The prefixes of the generated per-attribute accessors (``set_<attr>``).
_ACCESSOR_PREFIXES = frozenset(("set_", "get_"))

#: ``__dict__`` entries ``Animatable.__deepcopy__`` leaves off a clone.
_CLONE_SKIPPED_KEYS = frozenset(
    (
        "id",
        "animation_manager",
        "_animation_manager",
        # Set from the clone policy, not inherited from the source.
        "_added_to_scene",
        # Set from the accessors the source holds.
        "_accessor_attrs",
        # Version-checked caches; clones rebuild their own lazily.
        "_attr_inds_cache",
        "_descendants_cache",
        "_subtree_spawn_cache",
        "_member_box_cache",
        # Keyed on the source's rows (Mob._apply_basis_change), which a clone
        # does not share.
        "_rest_shape",
        "_collapse",
        # What became of this very Mob (_note_replaced_by), not of its copy.
        "_replaced_by",
        "_replacement_returned",
        "_warned_off_screen",
        # Whom a render stand-in draws for (pass_identity.render_identity): a
        # clone is a new object, and deep-copying the reference would clone
        # that other Mob's whole hierarchy besides.
        "_pass_identity",
        # The same for the parents a retired become() root resolves through
        # (mob_morph._keep_pass_parents) and the other identity routes a
        # become() records.
        "_pass_parents",
        "_pass_tag_parents",
        "_pass_owner_identity",
    )
)


def _check_updater_signature(update_function, extra_positional):
    """Reject an updater that cannot take ``(mob, t)`` before it is recorded.

    Manim's updaters take the mobject alone, so ``add_updater(lambda m: ...)``
    is the first thing a reader from there writes. It used to fail with
    ``TypeError: <lambda>() takes 1 positional argument but 2 were given``,
    raised from the immediate zero-time application and naming nothing about
    updaters.
    """
    if not callable(update_function):
        raise TypeError(
            f"add_updater() expects a callable taking (mob, t), got "
            f"{type(update_function).__name__}."
        )
    try:
        parameters = list(callable_signature(update_function).parameters.values())
    except (TypeError, ValueError):
        # A builtin or C callable has no introspectable signature; let the
        # call itself decide.
        return
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
        return
    accepted = sum(
        1
        for p in parameters
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    required = 2 + extra_positional
    if accepted >= required:
        return
    name = getattr(update_function, "__name__", repr(update_function))
    raise TypeError(
        f"add_updater()'s function is called as (mob, t"
        f"{', ...' if extra_positional else ''}), so it needs "
        f"{required} positional parameters; {name} takes {accepted}. "
        f"`t` is the seconds elapsed since the updater was added, as a torch "
        f"tensor, and must appear even when unused:\n\n"
        f"    mob.add_updater(lambda mob, t: mob.set_location(RIGHT * t))\n"
    )


def _warn_removal_cancels(cancelled, mob):
    """Warn that ``remove_updater`` cancelled the still-running animations
    ``cancelled`` (from :meth:`AnimationTimeline.record_updater_removal`).

    An animation written just before the removal and starting with it (the
    two in one ``Sync``) is rebuilt to start from the updater's state. What is
    left is an animation that started earlier and is still running, or one
    followed by other writes of the same rows: the removal's write is then
    recorded after it and holds the updater's state over it
    (``agent_guidance/timeline.md``, override semantics).
    """
    if not cancelled:
        return
    name = getattr(cancelled[0].function, "__name__", "an animation")
    warnings.warn(
        f"remove_updater() on {mob._describe()} cancels its {name}() "
        f"animation, which was written before it and is still running at the "
        f"removal: the Mob holds the state the updater left it in from the "
        f"removal on. Remove the updater before the animation starts, so that "
        f"the animation starts from that state.",
        AlganWarning,
        stacklevel=_user_stacklevel(),
    )


def _note_unrecorded_call(mob, func, args, kwargs):
    """Tell the timeline which call the instant edits made inside come from.

    Only while an updater removed in a block that is still open may yet have to
    be corrected: what an instant write meant (``Off(): mob.move(UP)``) then
    decides where it leaves the Mob
    (``algan/animation_timeline/updater_settlement.py``).
    """
    unsettled = mob.scene.timeline_manager.unsettled_removals
    if unsettled is None:
        return nullcontext()
    return unsettled.noting_call(
        func, mob, {**kwargs, **_arguments_by_name(func, args)}
    )


def prepare_kwargs(self, func, args, kwargs, initial_args, unique_args):
    """Combine args and kwargs and record the call on this mob's timeline."""
    params = inspect.signature(func).parameters
    kwargs.update(_arguments_by_name(func, args))
    default_kwargs = {
        param.name: param.default
        for param in params.values()
        if param.default is not inspect._empty
    }
    default_kwargs.update(kwargs)
    kwargs = {
        k: cast_to_tensor(v) if k in initial_args else v
        for k, v in default_kwargs.items()
    }
    timeline = self.scene.timeline_manager
    timeline.record_function(
        func, self, initial_args, kwargs, self.animation_manager.context
    )
    return kwargs


def _animated_args_caster(func, animated_args):
    """Cast an unrecorded call's animated arguments as a recorded call's are.

    A recorded call hands its function every animated argument through
    ``cast_to_tensor`` (``prepare_kwargs``), and replay hands it a batch of
    frames, so a function body is written against tensors. Inside ``Off()`` or
    before the Mob spawns, nothing is recorded and the function used to be
    called with the raw values instead -- a plain number where the body
    expects a tensor, so ``t.reshape(...)`` that worked in every animation
    raised there. Returns ``None`` when the function has no animated
    arguments, so a call to one of those pays nothing for it. Casting adds
    no rounding: replay reads the same tensors, and the built-in transforms
    (``rotate``, ``move``, ...) cast their arguments themselves.
    """
    if not animated_args:
        return None
    params = list(inspect.signature(func).parameters.values())[1:]
    positional = [
        param.name
        for param in params
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    defaults = {
        param.name: param.default
        for param in params
        if param.name in animated_args
        and param.default is not inspect.Parameter.empty
        and param.kind is not inspect.Parameter.POSITIONAL_ONLY
    }

    def cast(args, kwargs):
        args = list(args)
        passed = set()
        for index, name in enumerate(positional[: len(args)]):
            if name in animated_args:
                args[index] = cast_to_tensor(args[index])
                passed.add(name)
        for name in animated_args:
            if name in passed:
                continue
            if name in kwargs:
                kwargs[name] = cast_to_tensor(kwargs[name])
            elif name in defaults:
                kwargs[name] = cast_to_tensor(defaults[name])
        return args, kwargs

    return cast


_NOT_GIVEN = object()

#: What a generated ``set_<attr>`` answers to keywords Manim's setters and
#: ``move_to`` take. ``move_to`` hands its extra keywords to ``set_location``.
_SETTER_KEYWORD_ANSWERS = {
    "family": "Algan spells it `recursive`. Pass `recursive=` instead.",
    "aligned_edge": (
        "place the Mob, then line the edges up with "
        "`mob.align_with(other, LEFT, anchor='boundary')`."
    ),
}


def _rejecting_timing_kwargs(func):
    """Answer a timing keyword on a method that has no ``**kwargs`` to catch it.

    :func:`animated_function` covers everything it wraps, and methods with a
    ``**kwargs`` passthrough check on their own; this covers the rest --
    ``scale``, ``spawn``, ``become`` -- so ``mob.scale(2, runtime=3)`` names the
    context to wrap the call in rather than raising a bare unexpected-keyword
    ``TypeError``. ``functools.wraps`` keeps ``__wrapped__`` set, so the real
    signature is still what ``help()`` and the docs build show.
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if kwargs:
            _reject_context_kwargs(kwargs)
        return func(self, *args, **kwargs)

    return wrapper


def animated_function(
    function: Callable | None = None,
    *,
    animated_args: Mapping | None = None,
    unique_args: Sequence[str] = (),
) -> Callable:
    """Turn a function taking a Mob into an animation.

    The first argument identifies the Mob to animate. Arguments listed in
    ``animated_args`` interpolate from their specified starting values to the
    values passed when calling the function. Other arguments stay fixed.

    Animation
    ---------
    Calling the decorated function records an animation when the Mob or one
    of its descendants has spawned. It runs over the current context's runtime
    (1 second by default); use ``with Seq(runtime=3):`` to change the duration
    or ``with Off():`` to apply the change instantly. The function's own writes
    determine which descendants change.

    The frames are rendered by calling the function again, with its recorded
    arguments interpolated per frame, so it must reach the same Mobs every time
    it runs. Reading an object the script changes after the call -- a list or
    record passed in and later updated -- makes the re-run animate whatever the
    object holds by then; Algan warns with
    :class:`~algan.errors.DivergentReplayWarning` when that reaches a Mob made
    after the call.

    A call whose body raises records nothing, as for a ``with`` block that
    raises (see :class:`~.AnimationContext`).

    Parameters
    ----------
    function
        Function accepting a :class:`~.Mob` or :class:`~.Animatable` as its first
        positional argument. Defaults to ``None`` when configuring the decorator
        with parentheses.
    animated_args
        Mapping of parameter names to initial numeric values, typically
        ``{"t": 0}`` for a function called with ``t=1``. The function must accept
        tensor values for these parameters, including a batch of frame times,
        and it receives a tensor however it is called -- recorded, inside
        ``Off()``, or before the Mob spawns. Defaults to ``None``, meaning no
        interpolated parameters.
    unique_args
        Names of string-valued parameters that distinguish separate animation
        calls for batching. Defaults to an empty tuple.

    Returns
    -------
    Callable
        The decorated function, or a decorator if ``function`` is omitted.

    Raises
    ------
    TypeError
        When the decorated function is called with a first argument that is
        not a Mob or Animatable.

    Examples
    --------
    .. algan:: ExampleAnimatedFunction

        from algan import *

        @animated_function(animated_args={"t": 0})
        def slide(mob, t=1):
            mob.move(RIGHT * t)

        square = Square().spawn()
        slide(square)
        Scene.save_video()
    """
    if animated_args is None:
        animated_args = {}

    def _decorate(func):
        cast_animated_args = _animated_args_caster(func, animated_args)

        @animation_manager_bound
        @wraps(func)
        def wrapper_func(self, *args, **kwargs):
            if not isinstance(self, Animatable):
                raise TypeError(
                    f"{func.__name__}() is an animated_function: its first argument "
                    f"must be a Mob (or Animatable), got {type(self).__name__}. "
                    "Pass the Mob to animate before the animation parameters."
                )
            # Every animated method funnels through here, including the ones
            # with no **kwargs of their own (rotate, scale, spawn, become,
            # ...). Checking here rather than inside the wrapped function is
            # what makes ``mob.rotate(90, runtime=2)`` answer with the context
            # to wrap the call in, instead of a bare unexpected-keyword
            # TypeError naming a parameter list the user never saw.
            if kwargs:
                _reject_context_kwargs(kwargs)
            if not self.is_animating():
                if cast_animated_args is not None:
                    args, kwargs = cast_animated_args(args, kwargs)
                # Mobs with nothing spawned in their subtree record nothing:
                # no function events (this branch), and attribute writes go
                # through the un-recorded path of
                # _setattr_and_record_modification, which never touches the
                # context. The throwaway context below is then pure overhead
                # -- and mob construction performs thousands of these calls.
                if not _opt_disabled("fastpath") and not (
                    hasattr(self, "id") and self.is_spawned_in_subtree()
                ):
                    _note_animated_call_before_spawn(self, func)
                    return func(self, *args, **kwargs)
                # Spawned but non-recording (e.g. inside Off(record_funcs=
                # False)): attribute edits still record timestamps against
                # the current context, so keep the context wrap.
                with (
                    AnimationContext(
                        record_funcs=False, animation_manager=self.animation_manager
                    ),
                    _note_unrecorded_call(self, func, args, kwargs),
                ):
                    return func(self, *args, **kwargs)
            else:
                # The body below is re-run at replay, where it may not write
                # anything the replay would not; this is the last point a Mob
                # can still bring its own rows up to date first.
                self._before_recorded_call()
                _warn_if_off_screen(self, func)
                with AnimationContext(animation_manager=self.animation_manager):
                    kwargs = prepare_kwargs(
                        self, func, args, kwargs, animated_args, unique_args
                    )
                    # Attribute edits made while func runs are attributed to
                    # the function application recorded by prepare_kwargs, so
                    # overlapping edits' replay windows can be resolved (see
                    # AnimationTimeline._resolve_replay_windows).
                    timeline = self.scene.timeline_manager
                    previous_event = timeline.set_active_edit_event(
                        timeline.last_recorded_event
                    )
                    try:
                        with AnimationContext(
                            record_funcs=False, animation_manager=self.animation_manager
                        ):
                            out = _call_recorded(func, self, kwargs)
                    finally:
                        timeline.set_active_edit_event(previous_event)
                    self.animation_manager.context.increment_times()
            return out

        first_parameter = next(
            iter(inspect.signature(func).parameters), "the Mob to animate"
        )

        @wraps(func)
        def entry(*args, **kwargs):
            # Without this, a call with no positional argument -- the Mob
            # passed by keyword, or forgotten -- failed inside the wrapper as
            # "missing 1 required positional argument: 'self'", a parameter
            # the user's function does not have.
            if not args:
                raise TypeError(
                    f"{func.__name__}() is an animated_function: pass the Mob "
                    f"to animate as its first positional argument "
                    f"({first_parameter}), e.g. {func.__name__}(square, ...)."
                )
            return wrapper_func(*args, **kwargs)

        return entry

    if function:
        return _decorate(function)
    return _decorate


def _warn_if_off_screen(mob, func):
    """Warn when a script animates a Mob that has already left the video.

    Such a call is recorded, takes its time and draws nothing. By far the
    commonest way there is ``mob.become(other)`` with the returned Mob thrown
    away: ``become`` usually puts a new Mob on screen, and every later line
    about ``mob`` then animates the one it retired.

    Reported once per Mob, and only while the script is being recorded: an
    updater goes on running for a Mob that has left, and may not warn once per
    frame about it.
    """
    if not hasattr(mob, "_has_left_the_video") or "_warned_off_screen" in mob.__dict__:
        return
    timeline = mob.scene.timeline_manager
    if timeline.is_replaying() or timeline.is_running_updater():
        return
    if not mob._has_left_the_video():
        return
    object.__setattr__(mob, "_warned_off_screen", True)
    name = func.__name__
    call = "Animating" if name.startswith("_") else f"{name}() on"
    warnings.warn(
        f"{call} {mob._describe()} draws nothing: {mob._describe_departure()}. "
        f"The animation is still recorded, so the video shows a pause where it "
        f"plays.{mob._departure_advice()}",
        DespawnedMobWarning,
        stacklevel=_user_stacklevel(),
    )


def _note_animated_call_before_spawn(mob, func):
    """Remember a script's animated function applied at once to an unspawned Mob.

    Only inside an animating block (not ``Off()``, not the top level, where
    pre-spawn setup is the usual idiom) and only for the script's own
    functions: Algan's built-in methods are routinely called on a Mob being
    built. :meth:`Animatable.spawn` warns if that Mob then spawns while the
    block is still open -- the call looked like part of the block's animation
    but was applied before its first frame.
    """
    if (getattr(func, "__module__", None) or "").partition(".")[0] == "algan":
        return
    if not hasattr(mob, "id"):
        return
    context = mob.animation_manager.context
    if not context.record_funcs or context.prev_context is None:
        return
    # Kept on the outermost block, so a call made in a nested block that has
    # closed by the time the Mob spawns is still found.
    while context.prev_context.prev_context is not None:
        context = context.prev_context
    calls = context.__dict__.setdefault("_animated_calls_before_spawn", {})
    calls.setdefault(mob.id, func.__name__)


def _spawn_time(animation_manager, mob):
    """The timestamp a spawn at the cursor is stamped with, which must be >= 0.

    A negative start is indistinguishable from the "never spawned" sentinel, so
    the Mob would silently be treated as unspawned and never drawn.
    """
    stamp = animation_manager.context.get_current_time()
    if stamp() < 0:
        raise AlganConfigurationError(
            f"{type(mob).__name__} was spawned before time zero: the cursor is at "
            f"{float(stamp()):g} s, which happens after a rewind() past the start "
            "of the video. A Mob spawned at a negative time counts as never "
            "spawned, so it would never appear. Spawn it at or after time zero."
        )
    return stamp


def attr_ranges_for_mob(attr_timeline, mob):
    """One mob's own rows of an attribute buffer, as a :class:`RowRanges`.

    Shared by the descendant-union walk in
    :meth:`Animatable._get_attr_ranges` and by the packed-subtree distribution
    in :meth:`~algan.animatable_base.mob.Mob._distribute_over_packed_subtree`,
    which has to know which buffer rows each descendant owns.
    """
    mob_inds = attr_timeline.mob_id_to_inds[mob.id]
    sub_inds = getattr(mob, "data_sub_inds", None)
    if sub_inds is None:
        return attr_timeline.ranges_for(mob.id)
    # Packed geometry components commonly store only one row for attributes
    # they do not consume (for example control-point colors/bases).  Their
    # location rows are still independently indexed, but a singleton attribute
    # remains a shared broadcast row instead of being duplicated for every
    # geometry point.
    if mob_inds.numel() == 1:
        return attr_timeline.ranges_for(mob.id)
    selected = mob_inds[sub_inds]
    ranges = RowRanges.from_contiguous_blocks([selected])
    return ranges if ranges is not None else RowRanges(None, tensor=selected)


def _unexpected_keywords_message(owner, unexpected) -> str:
    """Word the error for constructor keywords no Algan class takes.

    ``_MANIM_CONSTRUCTOR_HINTS`` lives in ``mob.py``, which imports this
    module, so it is read on demand rather than at import. A class whose
    constructor speaks another API names its own table as
    ``_constructor_keyword_hints``.
    """
    from algan.animatable_base.mob import _MANIM_CONSTRUCTOR_HINTS

    table = getattr(owner, "_constructor_keyword_hints", _MANIM_CONSTRUCTOR_HINTS)
    names = sorted(unexpected)
    listed = ", ".join(f"`{name}`" for name in names)
    plural = "s" if len(names) > 1 else ""
    hints = [f"`{name}`: {table[name]}" for name in names if name in table]
    tail = (" -- " + "; ".join(hints) + ".") if hints else "."
    return f"{owner.__name__}() got unexpected keyword argument{plural}: {listed}{tail}"


def _unexpected_keywords_error(owner, unexpected) -> TypeError:
    """The TypeError for ``unexpected`` keywords, marked with who refused them."""
    error = TypeError(_unexpected_keywords_message(owner, unexpected))
    error._algan_refused = (owner, frozenset(unexpected))
    return error


#: How Python words a keyword a plain function refuses -- what a Manim
#: constructor raises, with its own base class's name on it.
_PYTHON_REFUSED_KEYWORD = re.compile(r"got an unexpected keyword argument '(\w+)'")


def _reports_refused_keywords(init):
    """Name the class being built when a part it builds refuses its keyword.

    A composite hands its keywords on before its own ``Animatable.__init__``
    runs -- Tex to its packed glyph circuit, a Manim-backed Mob to a Manim
    constructor -- so a misspelled one was refused down there, by a class the
    user never wrote: ``Text("x", bogus=1)`` blamed ``BezierCircuitCubic()``
    and ``Axes(bogus=1)`` blamed ``Mobject.__init__()``. Only a keyword the
    caller passed is claimed; any other TypeError is the part's own and
    propagates as it was.
    """

    @wraps(init)
    def __init__(self, *args, **kwargs):
        try:
            init(self, *args, **kwargs)
        except TypeError as error:
            owner, names = getattr(error, "_algan_refused", (None, None))
            if names is None:
                match = _PYTHON_REFUSED_KEYWORD.search(str(error))
                names = frozenset(match.groups()) if match else frozenset()
            if owner is type(self) or not names or not names.issubset(kwargs):
                raise
            raise _unexpected_keywords_error(type(self), names) from None

    return __init__


class Animatable:
    """Anything whose state can change over the course of a video.

    This is the base every :class:`~algan.animatable_base.mob.Mob` is built on,
    and what makes Algan's central trick work: an object's *animatable
    attributes* are ordinary attributes to read and assign, but assigning one
    records an animation rather than overwriting a value, so ``mob.color =
    BLUE`` is a one-second cross-fade and not a change to a variable. It also
    owns the object's lifetime in the video -- :meth:`spawn` and
    :meth:`despawn` -- and the per-frame hooks, :meth:`add_updater` and the
    :meth:`animate_function` family.

    You rarely construct one directly; subclass it when you need something that
    animates but has no position in space, and register its state with
    :meth:`register_attrs_as_animatable`.

    Parameters
    ----------
    scene
        The :class:`~algan.scene.Scene` this object belongs to. Defaults to
        ``None``, meaning the active Scene -- which is what you want unless you
        are building several Scenes in one script.
    add_to_scene
        Whether to register the object with the Scene, and so whether it can
        appear in the render at all. Defaults to True. Pass ``False`` to build a
        Mob that exists only as raw material -- a morph target, a layout
        template, geometry you are about to attach to something else -- which
        keeps it out of the render even if it is spawned. The Scene is still
        bound either way; only the registration is skipped, and a composite Mob
        passes the same choice down to the parts it builds.
    name
        A label for this object, used to identify it in ``repr()`` and in any
        warning or error that mentions it -- so ``Square(name="title box")``
        turns "Square" into "Square 'title box'" wherever Algan reports a
        problem with it. Defaults to ``None``, preserving a name supplied by a
        subclass, or using the class name alone when no name has been supplied.
    animation_manager
        The :class:`~.AnimationManager` controlling animations applied to this
        object. Defaults to ``None``, meaning the Scene's own.
    data_sub_inds
        Internal: which rows of the shared attribute buffers this object reads
        and writes, for sub-mobs that share one parent's tensors. Leave it
        unset. Defaults to ``None``, meaning no sub-selection.
    parent_batch_sizes
        Internal: how a batched parent's attribute modifications are expanded
        over this object's rows. Leave it unset. Defaults to ``None``, meaning
        no expansion.
    is_primitive
        Internal: whether this object carries geometry the renderer must keep
        at render time. Leave it unset. Defaults to False.
    **unexpected
        Never valid. Every Mob constructor forwards the keywords it does not
        take down to here, so a keyword no Algan class accepts raises a
        :class:`TypeError` that names the class you constructed and, for a
        Manim spelling, the Algan one.

    Raises
    ------
    TypeError
        If any keyword is left over for ``**unexpected``.

    Attributes
    ----------

    animatable_attrs : list[str]
        Attribute names which will be treated as animatable. Whenever an animatable attribute is modified,
        the modification is recorded on this mob's Scene timeline for replay at render time.

    Examples
    --------
    A subclass with an animatable attribute of its own:

    .. code-block:: python

        class Countdown(Animatable):
            def __init__(self, **kwargs):
                self.register_attrs_as_animatable(["seconds_left"])
                super().__init__(**kwargs)
                self.seconds_left = 10


        timer = Countdown().spawn()
        timer.seconds_left = 0  # counts down over one second
    """

    def __init__(
        self,
        scene: Scene | None = None,
        add_to_scene: bool = True,
        name: str | None = None,
        animation_manager: AnimationManager | None = None,
        data_sub_inds: torch.Tensor | None = None,
        parent_batch_sizes: torch.Tensor | None = None,
        is_primitive: bool = False,
        **unexpected,
    ):
        # Every Mob constructor forwards its surplus keywords down to here, so
        # this is where a name no Algan class takes finally lands. Collected
        # rather than left to Python so the message can name the class the user
        # typed -- not this base -- and, for a Manim spelling, the Algan one.
        if unexpected:
            raise _unexpected_keywords_error(type(self), unexpected)
        if not hasattr(self, "animatable_attrs"):
            self.animatable_attrs = []

        self._generate_animatable_attr_set_get_methods()

        if scene is None:
            scene = active_scene_for_new_mob()
        self.scene = scene
        self.id = self.scene._get_new_id()
        # Whether this Mob was registered with the Scene, kept because a
        # composite that builds sub-parts has to make the same decision for
        # them: a Mob built with ``add_to_scene=False`` is one nobody intends to
        # show, and its parts must not register themselves into the render.
        self._added_to_scene = bool(add_to_scene)
        if add_to_scene:
            self.scene._register_actor(self)

        if animation_manager is None:
            animation_manager = scene.animation_manager
        self.animation_manager = animation_manager
        # Not while frames are replayed, for the reason Scene.add_actor gives:
        # a Mob an updater builds on every frame would otherwise be appended to
        # every enclosing context, the root included, for the Scene's life.
        if add_to_scene and not self.scene.timeline_manager.is_replaying():
            animation_manager.context.add_mob(self)
        if name is not None or not hasattr(self, "name"):
            self.name = name

        self.anchor_priority = 0

        self._children = []
        self.components = []
        self._parents = []
        self.traversable = False
        self.parent_batch_sizes = parent_batch_sizes

        self.data_sub_inds = data_sub_inds
        self.batch_size = 1
        self.is_primitive = is_primitive

        self.previous_retroactive_time = 0
        self.ignore_wave_animations = False

        self.init()

    def __repr__(self):
        return f"<{self._describe()}>"

    # ``children`` and ``parents`` are two views of one graph, and every link
    # has to be written to both ends. Rebinding either list writes one end and
    # leaves the other dangling -- ``parent.children = []`` used to succeed and
    # leave each ex-child still naming that parent, after which the parent moved
    # without them. The lists themselves stay live and mutable, because the
    # hierarchy methods edit them in place; only rebinding the name is refused.
    @property
    def children(self) -> list[Animatable]:
        """The Mobs attached below this one, in attachment order.

        The live list, not a copy: it changes as the hierarchy does. Edit it
        with :meth:`~algan.animatable_base.mob_hierarchy.MobHierarchyMixin.add_children`,
        :meth:`~algan.animatable_base.mob_hierarchy.MobHierarchyMixin.remove_child`
        or
        :meth:`~algan.animatable_base.mob_hierarchy.MobHierarchyMixin.replace_children`
        rather than by assignment, so the children's ``parents`` are kept in step;
        assigning to ``children`` raises :class:`~algan.errors.HierarchyError`.
        """
        return self._children

    @children.setter
    def children(self, value):
        """Refuse assignment; use ``replace_children``, ``add_children`` or ``remove_child``."""
        raise HierarchyError(
            f"{self._describe()}.children cannot be assigned to: a parent-child "
            f"link is stored at both ends, and replacing this list would leave "
            f"the children still naming this Mob as a parent. Use "
            f"mob.replace_children([...]) to swap the whole set, "
            f"mob.add_children(child) to attach one, or mob.remove_child(child) "
            f"to detach one."
        )

    @property
    def parents(self) -> list[Animatable]:
        """The Mobs this one is attached to, in attachment order.

        The live list, not a copy. Edit it with
        :meth:`~algan.animatable_base.mob_hierarchy.MobHierarchyMixin.add_parent`
        or
        :meth:`~algan.animatable_base.mob_hierarchy.MobHierarchyMixin.remove_parent`
        rather than by assignment, so the parents' ``children`` are kept in step;
        assigning to ``parents`` raises :class:`~algan.errors.HierarchyError`.
        """
        return self._parents

    @parents.setter
    def parents(self, value):
        """Refuse assignment; use ``add_parent`` or ``remove_parent``."""
        raise HierarchyError(
            f"{self._describe()}.parents cannot be assigned to: a parent-child "
            f"link is stored at both ends, and replacing this list would leave "
            f"the parents still naming this Mob as a child. Use "
            f"mob.add_parent(parent) to attach this Mob to one, or "
            f"mob.remove_parent(parent) to detach it."
        )

    def _describe(self) -> str:
        """This Mob as it should appear in a message: its class, plus its
        ``name`` when it was given one.

        Read straight out of ``__dict__`` rather than with ``getattr``: this is
        called from error paths, including ones reached before ``name`` is set,
        and ``Mob.__getattr__`` would otherwise word a second error about the
        first one.
        """
        name = self.__dict__.get("name")
        if not name or name == "_":
            return type(self).__name__
        return f"{type(self).__name__} {name!r}"

    def register_attrs_as_animatable(self, attrs: list[str], my_class=None):
        """Make attributes animatable, so writing them animates.

        Registered attributes get property getters and setters wired into the
        animation system: assigning to one records an interpolated change instead of
        overwriting a value. This is how a custom shader's parameters become things
        you can animate, and how a subclass exposes its own animatable state.

        Animation
        ---------
        Not animated: registration is setup. Call it in a subclass's ``__init__``
        before assigning the attributes -- registering after the first write leaves
        the value outside the animation system.

        Parameters
        ----------
        attrs
            Attribute name, or list of names, to register.
        my_class
            Class to attach the properties to. Defaults to ``None``, meaning this
            object's own class.
        """
        if isinstance(attrs, str):
            attrs = {
                attrs,
            }
        if not hasattr(self, "animatable_attrs"):
            self.animatable_attrs = []
        if my_class is None:
            my_class = self.__class__
        for attr in attrs:
            self._add_property_getter_and_setter(attr, my_class)
        self.animatable_attrs.extend(
            [_ for _ in attrs if _ not in self.animatable_attrs]
        )

    def _add_property_getter_and_setter(
        self, property_name: str, class_to_attach_to=None
    ):
        """Dynamically adds a property with a getter and setter for a given attribute name.

        The getter retrieves the current (potentially animated) value from
        this mob's Scene-owned attribute timeline; the setter writes the
        value to the timeline, recording the modification so it can be
        replayed at render time.

        Parameters
        ----------
        property_name
            The name of the property to create (e.g., 'location', 'color').
        class_to_attach_to : (type, optional)
            The class to which this property
            will be added. Defaults to the instance's own class.

        """
        if class_to_attach_to is None:
            class_to_attach_to = self.__class__
        if hasattr(class_to_attach_to, property_name):
            return

        tensor_subclass = Color if property_name == "color" else torch.Tensor

        @property
        def prop(self):
            return self.get_animated_attribute(property_name).as_subclass(
                tensor_subclass
            )

        @prop.setter
        def prop(self, value):
            return self.set_animated_attribute(property_name, value)

        # A generated setter *is* set_animated_attribute, so it must never be
        # mistaken for a derived property's forwarding setter -- that would
        # send the by-name write straight back into itself. The tag says so
        # without depending on whether the timeline has been created yet, which
        # it has not during the first write of __init__.
        prop.fset._forwards_to_set_animated_attribute = True
        setattr(class_to_attach_to, property_name, prop)
        # Attaching a property to a class changes what that class can be told
        # to set, which is cached per class (Mob._settable_property_names).
        # Only an attachment invalidates it: a set_shader registers the same
        # names on every descendant, and bumping per registration made every
        # one of their ``set`` calls walk its whole MRO again.
        ANIMATABLE_PROPERTY_VERSION[0] += 1

    @property
    def lifespan(self):
        """This mob's [spawn, despawn) interval on its Scene timeline (a
        :class:`~algan.animation_timeline.timeline.Lifespan`). Sub-mobs created by
        indexing share their source's id, and therefore its lifespan.
        """
        return self.scene.timeline_manager.get_lifespan(self.id)

    @animated_function(animated_args={"t": 0}, unique_args=["function"])
    def animate_function(self, function, t=1, *args, **kwargs):
        """Animate an arbitrary function of your own over this Mob.

        The function is called once per frame with a progress value that ramps up
        over the animation, which lets you drive any state you like -- the escape
        hatch for effects Algan has no built-in method for.

        Animation
        ---------
        Recorded as an animation: the function's second argument sweeps from 0 to
        ``t`` over the current context's runtime (1 second by default). The
        function body must be vectorized over the Mob's batch; it runs on tensors,
        not on one part at a time.

        Parameters
        ----------
        function
            Callable taking ``(mob, t, *args, **kwargs)``. Its second argument is
            the interpolated value.
        t
            Value the second argument reaches at the end of the animation.
            Defaults to ``1``.
        *args, **kwargs
            Passed to ``function`` after the interpolated value.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.

        See Also
        --------
        :meth:`~.Animatable.animate_function_of_time` : Drive the function by elapsed seconds instead.
        :meth:`~.Animatable.add_updater` : Keep running every frame indefinitely.
        """
        function(self, t, *args, **kwargs)
        return self

    @animated_function(unique_args=["function"])
    def animate_function_of_time(self, function, time_elapsed=0, *args, **kwargs):
        """Animate a function of your own, driven by elapsed seconds.

        Like :meth:`~.Animatable.animate_function`, but the function receives the
        seconds elapsed rather than a 0-to-1 progress value. Use it when the effect
        is defined in real time -- a rotation of 90 degrees per second, say -- and
        you would rather not know in advance how long the animation runs.

        Animation
        ---------
        Recorded as an animation over the current context's runtime (1 second by
        default). The function's second argument runs from 0 to that runtime, in
        seconds. The body must be vectorized over the Mob's batch.

        Parameters
        ----------
        function
            Callable taking ``(mob, time_elapsed, *args, **kwargs)``, where
            ``time_elapsed`` is in seconds.
        time_elapsed
            Placeholder, overwritten per frame with the elapsed time. Defaults to
            ``0``; whatever you pass is ignored.
        *args, **kwargs
            Passed to ``function`` after the elapsed time.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        function(self, cast_to_tensor(time_elapsed), *args, **kwargs)
        return self

    def add_updater(self, update_function, *args, **kwargs) -> int:
        """Attach a function that runs every frame from now on.

        Updaters are how you get behaviour that persists rather than a one-off
        animation: a Mob that always faces the camera, a label that tracks a moving
        dot, an idle bobbing motion. The function is called on every frame, with the
        seconds elapsed since it was added, and keeps running until it is removed.

        Animation
        ---------
        Runs every frame for as long as it is attached, so it is unaffected by the
        current context's runtime. It is applied once immediately at zero elapsed
        time, so the scene reflects it right away. Updaters are applied after
        recorded animations each frame, so an updater writing an attribute wins over
        an animation of that attribute. Updaters run in the order they were added,
        and an updater sees nothing an updater added after it writes: add an updater
        after the updaters whose results it reads. A label following a dot driven by
        its own updater must be given its updater after the dot's, or it stays
        where the dot was before the dot's updater moved it.

        Parameters
        ----------
        update_function
            Callable taking ``(mob, time_elapsed, *args, **kwargs)``, where
            ``time_elapsed`` is in seconds. It must be vectorized over the Mob's
            batch. One that builds a Mob, or reads an
            ``algan.manim.ValueTracker``, is run once per frame instead.
        *args, **kwargs
            Passed to ``update_function`` after the elapsed time.

        Returns
        -------
        int
            Id of the updater, for passing to
            :meth:`~.Animatable.remove_updater`. An updater that is never removed
            runs for the rest of the video.

        Examples
        --------
        .. algan:: Example1AnimatableAddUpdater

            from algan import *

            square = Square().spawn()
            square.add_updater(lambda mob, t: mob.set(location=RIGHT * t))
            Scene.wait(2)

            Scene.save_video()
        """
        _check_updater_signature(update_function, len(args))
        timeline = self.scene.timeline_manager
        # The span must be recorded on an *entered* context: only contexts
        # that enter and exit get their rescaled timestamps synced, so events
        # on the top-level context's timespan would all evaluate to time 0.
        with Off(
            record_funcs=False, animation_manager=self.animation_manager
        ) as context:
            updater_id = timeline.record_updater(
                update_function, self, args, kwargs, context
            )
            # Apply once at elapsed = 0 so the scene-definition state reflects
            # the updater immediately (e.g. a tracker snaps to its target),
            # while tracing every Mob state it reads or writes.
            event = timeline.function_timeline.updaters[updater_id]
            previous_trace = timeline.begin_updater_dependency_trace(event)
            try:
                update_function(self, cast_to_tensor(0.0), *args, **kwargs)
            finally:
                timeline.end_updater_dependency_trace(previous_trace)
        return updater_id

    def remove_updater(self, updater_id):
        """Stop an updater from running any further.

        The Mob keeps whatever state the updater left it in at this moment, rather
        than snapping back, so removing a "follow the dot" updater leaves the Mob
        where the dot last was.

        Animation
        ---------
        Not animated. Takes effect at the current timestamp: the updater runs on
        frames before this point and not after. Removing an already-removed updater
        does nothing.

        An animation of the Mob that starts at the same time is run from the
        state the updater left, whichever of the two lines comes first: in
        ``with Sync(): mob.move(UP); mob.remove_updater(i)`` the Mob moves up
        from where the updater left it. A destination (``move_to``,
        ``set_location``, assigning an attribute, ``set``) is reached from
        that state too. A move along an arc and ``set_x`` / ``set_y`` /
        ``set_z`` keep the change they worked out when the line ran; write
        the removal first for those. An animation of the Mob that started
        earlier and is still running (or one followed in the block by an
        ``Off()`` write of the same attribute) is cancelled from here on, with
        an :class:`.AlganWarning`: the Mob holds the updater's state.

        A block that sets its length as it exits (``Seq(runtime=...)``,
        ``Audio``, ``Speech``, ``equalize_runtimes``) moves the time of a
        removal made inside it, and with it the state the updater leaves. The
        state, and what the block does to the Mob after the removal, is
        corrected when the block exits: ``move`` goes on from where the Mob now
        is, and ``move_to`` still ends where the line said. Until then the
        Mob's attributes read as if the block kept its own timing, so a value
        the script computes from them inside the block
        (``x = mob.location``) stays as it was read.

        Parameters
        ----------
        updater_id
            Id returned by :meth:`~.Animatable.add_updater`. ``-1`` removes the
            most recently added updater.
        """
        timeline = self.scene.timeline_manager
        updaters = timeline.function_timeline.updaters
        # An updater id is an index into that list, so a wrong one is an
        # IndexError from deep inside the timeline. The id came from
        # add_updater, so say how many there are to have.
        if not isinstance(updater_id, int) or isinstance(updater_id, bool):
            raise AlganConfigurationError(
                "updater_id must be an int returned by add_updater(); "
                f"got {updater_id!r}"
            )
        if not -len(updaters) <= updater_id < len(updaters):
            have = (
                f"the valid ids are 0 to {len(updaters) - 1}, "
                "or -1 for the most recently added"
                if updaters
                else "this Scene has no updaters -- add_updater() returns the id"
            )
            raise AlganConfigurationError(f"No updater with id {updater_id}: {have}.")
        event = updaters[updater_id]
        if event.time.end_event is not None:
            # Already removed.
            return
        # Materializing below resolves every edit's replay window into a plain
        # float. Inside an unfinished block (a ``runtime``, an Audio or Speech
        # clip) those are the times before the block rescales on exit, and
        # nothing revisits them afterwards: the block's earlier animations then
        # replay over the wrong windows. Roll the resolution back, as
        # Scene.save_frame does, whenever a context other than the root is open.
        preserve_replay_resolution = (
            self.animation_manager.context.prev_context is not None
        )
        # See add_updater: the end event must live on an entered context.
        with Off(
            record_funcs=False, animation_manager=self.animation_manager
        ) as context:
            # Materialize the whole updater chain at the removal boundary before
            # ending this event.
            writes = timeline.updater_writes_at(
                event,
                context.timespan.current_time,
                self.animation_manager,
                preserve_replay_resolution=preserve_replay_resolution,
            )
            record = None
            if preserve_replay_resolution and not timeline.is_replaying():
                # An open block may rescale on exit, which moves the time this
                # runs at: keep what it takes to correct the state then.
                if timeline.unsettled_removals is None:
                    timeline.unsettled_removals = UnsettledRemovals(timeline)
                record = timeline.unsettled_removals.begin(event)
            span = timeline.end_updater(updater_id, context)
            # Preserve only the removed updater's boundary writes. Other active
            # updaters were materialized so dependency reads were current, but
            # recording their state here would make later frames apply them on
            # top of an already-advanced base state. An animation of those rows
            # written just before this line, in the same block, is rebuilt to
            # start from them; the off context keeps its re-run unrecorded.
            with Off(
                record_attr_modifications=False,
                record_funcs=False,
                priority_level=float("inf"),
                animation_manager=self.animation_manager,
            ):
                cancelled = timeline.record_updater_removal(
                    writes,
                    event.caller.id,
                    span.end_event,
                    context.timespan.current_time,
                    record,
                )
            if record is not None:
                timeline.unsettled_removals.add(record, span.end_event, writes)
            _warn_removal_cancels(cancelled, event.caller)

    def remove_all_updaters(self):
        """Remove every updater attached to this Mob.

        Each one is removed as by :meth:`~.Animatable.remove_updater`, so the Mob
        keeps whatever state the updaters left it in.

        Animation
        ---------
        Not animated. Takes effect at the current timestamp: frames before it keep
        the updaters, frames after do not.
        """
        timeline = self.scene.timeline_manager
        for i, event in enumerate(timeline.function_timeline.updaters):
            if event.caller is self:
                self.remove_updater(i)

    def _set_to_retroactive(self):
        """Internal: rewind authoring time to this Mob's retroactive timestamp.

        Animation recorded after this call is inserted *earlier* in the video.
        The public spelling is the :meth:`~.Animatable.retroactive` context
        manager, which restores the timestamp even if the block raises.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        timespan = self.animation_manager.context.timespan
        previous_time = timespan.current_time
        timespan.current_time = self.previous_retroactive_time
        self.previous_retroactive_time = previous_time
        return self

    def _set_to_current(self):
        """Internal: return authoring time to where it was before rewinding.

        The counterpart of :meth:`~.Animatable._set_to_retroactive`.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        timespan = self.animation_manager.context.timespan
        timespan.current_time = self.previous_retroactive_time
        return self

    @contextmanager
    def retroactive(self):
        """Record animation back at this Mob's retroactive timestamp.

        Inside the ``with`` block, authoring time is rewound, so anything recorded
        is inserted earlier in the video; the timestamp is restored on exit even if
        the block raises.

        Animation
        ---------
        The block's own animations are recorded normally -- only *when* they happen
        changes.

        Examples
        --------
        .. code-block:: python

            with mob.retroactive():
                mob.color = BLUE  # happens earlier in the video
        """
        self._set_to_retroactive()
        try:
            yield self
        finally:
            self._set_to_current()

    @property
    def animation_manager(self):
        """The animation manager of the Scene this Mob belongs to.

        Every Mob shares its Scene's manager. Assigning any other manager raises
        :class:`~algan.errors.AlganConfigurationError`; assigning the Scene's own
        one does nothing.
        """
        return self.scene.animation_manager

    @animation_manager.setter
    def animation_manager(self, manager):
        """Accept only the Scene's own manager; raise for any other."""
        if manager is not self.scene.animation_manager:
            raise AlganConfigurationError(
                "A Mob must use the AnimationManager owned by its Scene"
            )

    def is_animating(self) -> bool:
        """Whether changes to this Mob would currently be recorded as animation.

        True when the Mob is on screen (itself or through a child) *and* the current
        context records functions -- so it is False inside :class:`~.Off`, and False
        before the Mob has spawned, which is why setup done pre-spawn costs no video
        time.

        Returns
        -------
        bool
            Whether edits are being recorded right now.
        """
        if not hasattr(self, "id"):
            # Not yet fully constructed (e.g. mid-clone).
            return False
        return (
            self.animation_manager.context.record_funcs and self.is_spawned_in_subtree()
        )

    def _generate_animatable_attr_set_get_methods(self, attrs=None):
        """Internal: give this object ``set_<attr>`` / ``get_<attr>`` helpers.

        Gives every animatable attribute a matching pair of accessors, so a
        registered ``roughness`` attribute also answers to ``mob.set_roughness(...)``
        and ``mob.get_roughness()``. Called during construction; you do not call
        this yourself. ``attrs`` limits it to those attributes; ``None``, the
        default, means all of them.

        Each accessor is built the first time it is looked up
        (:meth:`_generated_accessor`), not here: a closure pair per attribute
        was most of the objects every Mob and every view of a packed Mob
        allocated, and most are never called. An accessor whose name the class
        itself defines is built now, so that it shadows the class's attribute
        exactly as an eagerly installed one always has.
        """
        attrs = tuple(self.animatable_attrs if attrs is None else attrs)
        self.__dict__["_accessor_attrs"] = attrs
        cls = type(self)
        for attr in attrs:
            for name in (f"set_{attr}", f"get_{attr}"):
                if hasattr(cls, name):
                    self._generated_accessor(name)

    def _generated_accessor(self, name):
        """Build ``set_<attr>`` / ``get_<attr>`` if this object holds it, else None.

        The accessor is kept in the instance ``__dict__``, so it is built once
        and later lookups find it there like any attribute.
        """
        kind, _, attr = name.partition("_")
        if kind not in ("set", "get") or attr not in self.__dict__.get(
            "_accessor_attrs", ()
        ):
            return None
        if kind == "set":

            def setattr_general(
                value=_NOT_GIVEN, attr=attr, self=self, recursive=True, **kwargs
            ):
                # ``set_color(color=RED)``, as Manim's own setter is written.
                if value is _NOT_GIVEN and attr in kwargs:
                    value = kwargs.pop(attr)
                if kwargs:
                    # ``mob.move(RIGHT, runtime=2)`` lands here via
                    # move -> move_to -> set_location. Catch the Manim timing
                    # idiom with a message that names the fix; re-raise anything
                    # else so genuine typos keep failing.
                    _reject_context_kwargs(kwargs)
                    keyword = next(iter(kwargs))
                    answer = _SETTER_KEYWORD_ANSWERS.get(keyword)
                    if answer is not None:
                        owner = (
                            "move_to" if keyword == "aligned_edge" else f"set_{attr}"
                        )
                        raise AlganConfigurationError(
                            f"{owner}() has no `{keyword}` argument: {answer}"
                        )
                    raise TypeError(
                        f"set_{attr}() got an unexpected keyword argument '{keyword}'"
                    )
                if value is _NOT_GIVEN:
                    raise TypeError(f"set_{attr}() needs the value to set")
                if recursive:
                    self.__setattr__(attr, value)
                else:
                    self.set_non_recursive(**{attr: value})
                return self

            accessor = setattr_general
        else:
            accessor = lambda attr=attr: self.__getattribute__(attr)  # noqa: E731
        self.__dict__[name] = accessor
        return accessor

    def _held_accessor_attrs(self) -> tuple[str, ...]:
        """The animatable attributes this object holds accessors for, built or not."""
        held = self.__dict__.get("_accessor_attrs", ())
        attrs = tuple(
            attr
            for attr in self.animatable_attrs
            if attr in held or f"set_{attr}" in self.__dict__
        )
        return held if attrs == held else attrs

    def __getattr__(self, name):
        # Reached only once normal lookup has failed, which is how an accessor
        # not yet built is found (_generate_animatable_attr_set_get_methods).
        accessor = self._generated_accessor(name)
        if accessor is None:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}",
                name=name,
                obj=self,
            )
        return accessor

    def __dir__(self):
        # Accessors not yet built answer all the same, so list them.
        names = set(super().__dir__())
        for attr in self.__dict__.get("_accessor_attrs", ()):
            names.update((f"set_{attr}", f"get_{attr}"))
        return sorted(names)

    def _try_add_to_timeline(self, key, value):
        timeline = self.scene.timeline_manager
        timeline.add_mob_attr(self, key, value)
        return self

    def _setattr_without_record(self, key, value, include_descendants: bool = False):
        """Internal: write an animatable attribute without recording an animation.

        The value changes for every frame, past and future, because nothing is
        recorded on the timeline. For ordinary authoring use plain assignment, or
        wrap it in :class:`~.Off` for an instant-but-recorded change.

        Parameters
        ----------
        key
            Name of the animatable attribute.
        value
            New value.
        include_descendants
            Whether descendants' rows are written too. Defaults to False.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        self._try_add_to_timeline(key, value)
        inds = self._get_attr_ranges(key, include_descendants=include_descendants)
        timeline = self.scene.timeline_manager
        timeline.modify_attribute(key, inds, value)
        return self

    def _setattr_and_rebatch_without_record(self, key, value, based_on=_ITSELF):
        """Internal: overwrite an attribute, re-allocating rows if the shape changed.

        Unlike :meth:`~.Animatable._setattr_without_record`, this copes with a value
        whose batch size differs from the current one. Recorded history stays with
        the old rows, so it is only valid for structural rewrites (the batch
        expansions in
        :meth:`~algan.animatable_base.mob_morph.MobMorphMixin.become`) on a Mob
        whose history is fresh -- see
        :meth:`~algan.animatable_base.mob.Mob.detach_history`.

        Parameters
        ----------
        key
            Name of the animatable attribute.
        value
            New value; may have a different batch size from the current one.
        based_on
            The Mob whose current state the value was worked out from (or a list of
            Mobs, without their children), or ``None`` if it depends on no Mob's.
            Defaults to this object. An updater removed
            in a block that is still open may leave that state somewhere else once
            the block has its final length, and the value then follows it.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        value = cast_to_tensor(value)
        timeline = self.scene.timeline_manager
        unsettled = timeline.unsettled_removals
        with (
            nullcontext()
            if unsettled is None
            else unsettled.laying_out(self, key, based_on)
        ):
            timeline.add_mob_attr(self, key, value)
            attr_timeline = timeline.attr_to_timeline[key]
            inds = attr_timeline.mob_id_to_inds[self.id]
            if inds.shape[0] == value.shape[-2]:
                attr_timeline.modify(inds, value)
                attr_timeline.carry_to_new_rows(self.id)
            elif self.data_sub_inds is not None:
                raise UnsupportedFeatureError(
                    f"This {type(self).__name__} is a part of a larger Mob, as text[0] is "
                    "of its text, and cannot be given a new shape in place: its points "
                    "are kept together with the other parts'. If this came from "
                    "become(..., detach_history=False), leave detach_history out and go "
                    "on with the Mob that become() returns."
                )
            else:
                attr_timeline.add(self, value, overwrite=True)
        self.batch_size = max(self.batch_size, value.shape[-2])
        return self

    def is_spawned(self) -> bool:
        """Whether this Mob has been spawned into the video.

        Stays True after :meth:`~.Animatable.despawn` -- it reports that the Mob has
        a spawn time, not that it is on screen right now. Pair it with
        :meth:`~.Animatable.is_despawned` for that.

        Returns
        -------
        bool
            Whether the Mob has a recorded spawn time.
        """
        return self.lifespan.start() >= 0

    def is_spawned_in_subtree(self) -> bool:
        """Whether this Mob or anything below it in the hierarchy has spawned.

        Containers are routinely left unspawned while their contents are
        spawned individually (``for mob in group: mob.spawn()``), and Group
        views (``group[1:3]``) never spawn at all. Such a container is on
        screen through its children, so modifications made to it must animate
        exactly as they do for a spawned mob: gating on :meth:`is_spawned`
        alone applies them instantly *and* records no timeline event, so the
        animation also contributes no time to the rendered video.

        The answer only changes when the hierarchy changes or something
        spawns, so it is cached against those two global versions.

        Returns
        -------
        bool
            Whether this Mob or any descendant has a recorded spawn time.
        """
        if self.is_spawned():
            return True
        children = getattr(self, "children", None)
        if not children:
            return False
        version = (HIERARCHY_VERSION[0], SPAWN_VERSION[0])
        cache = getattr(self, "_subtree_spawn_cache", None)
        if cache is not None and cache[0] == version:
            return cache[1]
        # A subtree none of whose Mobs had spawned, and in which none has since,
        # can only have gained a spawned one among the Mobs added to it. Its
        # descendant list grows in place (MobHierarchyMixin.add_children), so
        # those are the ones past the end of what was checked: asking every
        # member again made a loop of ``group.add`` quadratic.
        listed = (
            self._cached_descendants() if hasattr(self, "_cached_descendants") else None
        )
        checked = 0
        if (
            listed is not None
            and cache is not None
            and not cache[1]
            and cache[0][1] == version[1]
            and cache[2] is listed
        ):
            checked = cache[3]
        spawned = (
            any(child.is_spawned_in_subtree() for child in children)
            if listed is None
            else any(mob.is_spawned() for mob in islice(listed, checked, None))
        )
        object.__setattr__(
            self,
            "_subtree_spawn_cache",
            (version, spawned, listed, 0 if listed is None else len(listed)),
        )
        return spawned

    def is_despawned(self) -> bool:
        """Whether this Mob has been despawned.

        Returns
        -------
        bool
            Whether the Mob has a recorded despawn time, or, for a packed
            selection such as ``text[0]``, whether despawns have removed every
            member it selects. A Mob that was never spawned reports False here
            as well as from :meth:`~.Animatable.is_spawned`.
        """
        if self.lifespan.end() >= 0:
            return True
        return self.data_sub_inds is not None and self._packed_rows_despawned()

    def _has_left_the_video(self):
        """Whether this Mob was on screen, and nothing of it is any longer.

        Unlike :meth:`is_despawned` this looks through a container to its
        members: a despawned Group that a live Mob was attached to still draws
        it, and a view such as ``text[0]`` never spawns itself but is on screen
        while its glyphs are. A despawn that ends later than now -- the other
        half of a ``Sync`` -- has not happened yet, and glyphs despawned on
        their own count as present, since their pack keeps no time for them.
        """
        if self.is_spawned() and self.lifespan.end() < 0:
            return False
        now = self.animation_manager.context.timespan.current_time
        seen_any = False
        stack, seen = [self], set()
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if node.is_spawned():
                seen_any = True
                end = node.lifespan.end()
                if end < 0 or end > now + 1e-6:
                    return False
            stack.extend(node.children)
        return seen_any

    def _note_replaced_by(self, replacement, *, returned=True):
        """Remember that ``become`` put ``replacement`` on screen for this Mob.

        ``returned`` is False for a morph asked to keep this Mob
        (``detach_history=False``) that could not: it returned this Mob all the
        same.

        Also noted on everything under it that left with it, so a handle the
        script kept to a member is told the same. Held weakly: this only words
        a warning.
        """
        reference = weakref.ref(replacement)
        for node in self.get_descendants():
            if node is not replacement and node._has_left_the_video():
                object.__setattr__(node, "_replaced_by", reference)
                object.__setattr__(node, "_replacement_returned", returned)

    def _describe_departure(self):
        """Why this Mob is off screen, as a clause for a warning."""
        reference = self.__dict__.get("_replaced_by")
        if reference is None:
            return "it has been despawned"
        replacement = reference()
        what = "" if replacement is None else f", a {replacement._describe()}"
        if not self.__dict__.get("_replacement_returned", True):
            return (
                "become(..., detach_history=False) could not turn it into another "
                f"kind of Mob in place, and dissolved it into a new one{what}"
            )
        return f"become() replaced it with the Mob it returned{what}"

    def _departure_advice(self):
        """What to do instead, as a sentence for a warning. May be empty."""
        if self.__dict__.get("_replaced_by") is None:
            return ""
        drop = (
            ""
            if self.__dict__.get("_replacement_returned", True)
            else " Leave detach_history out."
        )
        return (
            f"{drop} Keep what become() returns and animate that: "
            "`mob = mob.become(other)`."
        )

    def _packed_rows_despawned(self):
        timeline = self.scene.timeline_manager
        gone = timeline._despawned_packed_rows.get(self.id)
        if gone is None:
            return False
        opacity = timeline.attr_to_timeline["opacity"]
        rows = opacity.mob_id_to_inds[self.id]
        selected = torch.isin(rows, attr_ranges_for_mob(opacity, self).tensor())
        return bool(selected.any()) and bool(gone[selected].all())

    def _has_pending_spawn_rows(self):
        timeline = self.scene.timeline_manager
        pending = timeline._pending_packed_spawns.get(self.id)
        if pending is None:
            return False
        opacity = timeline.attr_to_timeline["opacity"]
        rows = opacity.mob_id_to_inds[self.id]
        selected = attr_ranges_for_mob(opacity, self).tensor()
        return bool((pending[1] & torch.isin(rows, selected)).any())

    def _setattr_and_record_modification(
        self, key, value, include_descendants: bool = False, _scope=None
    ):
        """Internal: write an animatable attribute and record it on the timeline.

        The write that ordinary attribute assignment goes through. Whether it
        becomes an animation depends on context: a Mob that is on screen and inside
        a recording context gets a timed edit, otherwise the value is written
        directly with no video time spent.

        Parameters
        ----------
        key
            Name of the animatable attribute.
        value
            New value.
        include_descendants
            Whether descendants' rows are written too. Defaults to False.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        timeline = self.scene.timeline_manager
        # The replay discriminator: an explicit scope stands in for the
        # recursion flag, and is matched by identity in ``recorded_edits`` --
        # the same object flows back through replay as a recorded kwarg, so a
        # scoped write replays over exactly the rows it wrote.
        where = include_descendants if _scope is None else _scope
        replay_inds = timeline.replay_inds(key, self.id, where)
        if replay_inds is None and timeline._active_replay_event is not None:
            timeline.note_unrecorded_replay_write(self)
        inds = (
            replay_inds
            if replay_inds is not None
            else self._get_attr_ranges(
                key, include_descendants=include_descendants, _scope=_scope
            )
        )
        timeline.capture_updater_write(key, inds, value)

        context = self.animation_manager.context
        if (
            replay_inds is not None
            or not self.is_spawned_in_subtree()
            or not context.record_attr_modifications
        ):
            timeline.modify_attribute(key, inds, value)
            if replay_inds is not None:
                timeline.replay_inds(key, self.id, where, consume=True)
            return self
        ts = context.timespan
        # Reached only for mobs that are on screen (themselves or through a
        # descendant), so the edit always spans the context's animation.
        nt = ts.current_time + context.runtime_per_part
        ts.original_end = max(ts.original_end, nt)
        timeline.modify_attribute_and_record(
            key, self.id, where, inds, value, ts.get_time(nt)
        )
        return self

    def _get_attr_ranges(self, key, include_descendants=False, value=None, _scope=None):
        """This mob's rows of ``key``'s attribute buffer as a
        :class:`~algan.animation_timeline.timeline.RowRanges` (compressed [begin, end)
        runs; usually a single run, which the buffer reads/writes as a slice).

        The descendant union is re-read for every recorded function replay of
        every frame batch, so it is cached against the global structure
        version (bumped on any hierarchy / row-allocation change).

        ``_scope`` is the engine-internal third addressing mode: an explicit
        :class:`~algan.animation_timeline.timeline.RowRanges` naming exactly the
        rows to read/write, used to record **one** animated event over a chosen
        subset of a subtree (see :meth:`_collated_subtree_scope`). It is
        returned verbatim, so a read and its paired write address the same rows
        by construction. Not part of the public API -- callers outside the
        engine pass ``include_descendants`` and nothing else.
        """
        timeline = self.scene.timeline_manager
        inds = timeline.get_inds(key, self, value)
        # Trace after row allocation so a lazily introduced animatable
        # attribute can be materialized immediately on first updater access.
        # An explicit scope spans descendants, so trace it as recursive.
        timeline.trace_updater_mob_access(
            self, True if _scope is not None else include_descendants
        )
        if _scope is not None:
            return _scope
        attr_timeline = timeline.attr_to_timeline[key]

        def ranges_for_mob(mob):
            return attr_ranges_for_mob(attr_timeline, mob)

        if not include_descendants:
            return ranges_for_mob(self)
        cache = getattr(self, "_attr_inds_cache", None)
        if cache is None:
            cache = {}
            object.__setattr__(self, "_attr_inds_cache", cache)
        hit = cache.get(key)
        if (
            hit is not None
            and hit[0] == STRUCTURE_VERSION[0]
            and not _opt_disabled("desccache")
        ):
            return hit[1]
        if inds is None:
            return inds
        descendants = self.get_descendants(include_self=True)
        # A structural child can opt out of inheriting selected attributes
        # from its ancestors while remaining in the hierarchy for transforms,
        # lifespan, cloning, and direct animation.  Bezier border texture
        # points use this for ``color``: changing a circuit's fill color must
        # not overwrite its independently-authored border texture.
        descendants = [
            mob
            for mob in descendants
            if mob is self or key not in getattr(mob, "_excluded_from_parent_attrs", ())
        ]
        # Each mob's own rows are a cached single-run RowRanges; merge those
        # integer runs directly (RowRanges.from_runs) instead of re-deriving
        # each run from its index tensor. Fall back to concatenation only if a
        # mob's rows are non-contiguous (defensive; add() never does this).
        runs = []
        contiguous = True
        for m in descendants:
            timeline.get_inds(key, m, value)  # ensure rows are allocated
            r = ranges_for_mob(m)
            if r.pairs is None:
                contiguous = False
                break
            runs.extend(r.pairs)
        if contiguous:
            ranges = RowRanges.from_runs(runs) if runs else RowRanges([])
        else:
            inds_list = [ranges_for_mob(m).tensor() for m in descendants]
            ranges = RowRanges(None, tensor=torch.cat(inds_list))
        # Read the version after computing: get_inds may have allocated rows
        # (bumping it) when ``value`` is provided.
        cache[key] = (STRUCTURE_VERSION[0], ranges)
        return ranges

    def _collated_subtree_scope(self, key, mobs):
        """Rows of ``key`` belonging to ``mobs``, as one
        :class:`~algan.animation_timeline.timeline.RowRanges`.

        The address a *collated* write uses: one animated event covering a
        chosen subset of a subtree, instead of one event per member. Pass the
        result as ``_scope`` to :meth:`get_animated_attribute` and
        :meth:`_setattr_and_record_modification` (or to
        :meth:`~algan.animatable_base.mob.Mob._apply_change`, which threads it
        through both and records it, so replay addresses the same rows).

        Mirrors the descendant union in :meth:`_get_attr_ranges`, including its
        ``_excluded_from_parent_attrs`` opt-out, but over an explicit list
        rather than the whole subtree. Returns ``None`` when no member owns
        rows for ``key``, which the caller should treat as "nothing to write".
        """
        timeline = self.scene.timeline_manager
        attr_timeline = timeline.attr_to_timeline.get(key)
        if attr_timeline is None:
            return None
        runs = []
        tensors = []
        contiguous = True
        for mob in mobs:
            if mob is not self and key in getattr(
                mob, "_excluded_from_parent_attrs", ()
            ):
                continue
            if mob.id not in attr_timeline.mob_id_to_inds:
                continue
            ranges = mob._get_attr_ranges(key)
            if ranges is None:
                continue
            if ranges.pairs is None:
                contiguous = False
            tensors.append(ranges)
            if contiguous:
                runs.extend(ranges.pairs)
        if not tensors:
            return None
        if contiguous:
            return RowRanges.from_runs(runs) if runs else None
        return RowRanges(None, tensor=torch.cat([r.tensor() for r in tensors]))

    def _get_attr_inds(self, key, include_descendants: bool = False, value=None):
        """Internal: get this Mob's row indices in an attribute's shared buffer.

        Parameters
        ----------
        key
            Name of the animatable attribute.
        include_descendants
            Whether to include descendants' rows. Defaults to False.
        value
            Value to size a first-time row allocation from. Defaults to ``None``,
            meaning do not allocate.

        Returns
        -------
        torch.Tensor or None
            The row indices, or ``None`` if the Mob has no rows for this attribute.
        """
        ranges = self._get_attr_ranges(
            key, include_descendants=include_descendants, value=value
        )
        return None if ranges is None else ranges.tensor()

    def get_animated_attribute(
        self,
        key,
        include_descendants: bool = False,
        default=None,
        copy: bool = True,
        _scope=None,
    ):
        """Get an animatable attribute's current authoring value.

        This is the value as the scene is being authored -- the state the Mob has
        reached at the current point in the timeline -- not the value at any
        particular rendered frame. Plain attribute access
        (``mob.location``) goes through this.

        Parameters
        ----------
        key
            Name of the animatable attribute.
        include_descendants
            Whether to return descendants' values as well, stacked into the batch
            dimension. Defaults to False.
        default
            Value used to seed the attribute if the Mob has none yet. Defaults to
            ``None``, meaning do not create one.
        copy
            Whether to return a copy. Defaults to True; pass False only for a
            read you will not retain, since the underlying buffer is reused.

        Returns
        -------
        torch.Tensor
            The attribute's current value.
        """
        timeline = self.scene.timeline_manager
        # A read must land on the rows the replayed function will write, which
        # are not necessarily the ones at the replay cursor -- see
        # AnimationTimeline.peek_replay_inds.
        replay_inds = timeline.peek_replay_inds(
            key, self.id, include_descendants if _scope is None else _scope
        )
        if default is not None and replay_inds is None:
            self._prepare_buffers(key, default, include_descendants=include_descendants)
        inds = (
            replay_inds
            if replay_inds is not None
            else self._get_attr_ranges(
                key,
                include_descendants=include_descendants,
                value=default,
                _scope=_scope,
            )
        )
        return timeline.get_attr(key, inds, copy=copy)

    def wait(self, *args, **kwargs):
        """Hold still for a while before the next animation.

        Advances authoring time without changing anything, which leaves a pause in
        the video. Same as :meth:`~.Scene.wait`, reachable from a Mob so it can be
        chained between animations.

        Animation
        ---------
        Recorded on the timeline: it consumes video time and nothing else.

        Parameters
        ----------
        *args, **kwargs
            Passed to the current context's ``wait`` -- notably the runtime in
            seconds, which defaults to 1.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        self.animation_manager.context.wait(*args, **kwargs)
        return self

    def get_default_color(self):
        """Get the color this Mob uses when none was given.

        Override in a subclass to give a shape its own default; the built-in shapes
        do exactly that.

        Returns
        -------
        :class:`~.Color`
            ``BLACK`` for the base class.
        """
        return BLACK

    def on_init(self):
        """Hook called once when the Mob is constructed.

        Does nothing by default. Override it to run setup that must happen before
        spawning, e.g. building child Mobs.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        return self

    def on_create(self):
        """Hook called by :meth:`~.Animatable.spawn` to play an entrance animation.

        Does nothing at this level; :class:`~.Mob` overrides it with a fade-in.
        Override it to give a subclass its own entrance.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        return self

    def on_destroy(self):
        """Hook called by :meth:`~.Animatable.despawn` to play an exit animation.

        Does nothing at this level; :class:`~.Mob` overrides it with a fade-out.
        Override it to give a subclass its own exit.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        return self

    def identity(self):
        """Return this object unchanged.

        A do-nothing placeholder for APIs that expect a transform function.

        Returns
        -------
        :class:`~.Animatable`
            This object.
        """
        return self

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # Clone policy travels in deepcopy's private memo instead of being
        # written temporarily onto the source Mob (which was non-reentrant and
        # left implementation attributes visible on user objects).
        memo.setdefault("___copy_add_to_scene___", False)
        memo.setdefault("___copy_spawn___", False)
        memo.setdefault("___copy_animate_creation___", False)
        memo.setdefault("___copy_recursive___", True)
        memo.setdefault("___clone_data___", True)
        # THE POLICY IS THE ROOT'S; A DESCENDANT STILL SPEAKS FOR ITSELF. A
        # composite builds parts it never intends the Scene to see -- a
        # Polyhedron's vertex-and-edge graph, which it deliberately does not
        # draw, and each face's TriangleVertices, which it draws itself -- and
        # marks them by construction with ``add_to_scene=False``. Handing the
        # root's policy to the whole subtree registered them all, so a cloned
        # Polyhedron grew eight vertex beads and drew every face twice, while
        # the original beside it did neither. ``detach_history`` is what made
        # that visible in a morph: it clones to carry the recorded history, so
        # the pre-morph frames were the clone's and grew beads that vanished
        # the moment the morph handed the picture back to the original.
        is_clone_root = "___copy_root_id___" not in memo
        if is_clone_root:
            memo["___copy_root_id___"] = id(self)
        add_to_scene = memo["___copy_add_to_scene___"]
        if not is_clone_root:
            add_to_scene = add_to_scene and bool(getattr(self, "_added_to_scene", True))
        spawn = memo["___copy_spawn___"]
        animate_creation = memo["___copy_animate_creation___"]
        copy_recursive = memo["___copy_recursive___"]
        clone_data = memo["___clone_data___"]
        cls = self.__class__
        clone = cls.__new__(cls)
        clone._parents = []
        clone.anchor_priority = 0
        memo[id(self)] = clone
        object.__setattr__(clone, "scene", self.scene)
        object.__setattr__(clone, "animatable_attrs", self.animatable_attrs)

        if clone_data:
            # A new id gives the clone fresh timeline rows (filled from the
            # original's current values by the attribute copy below) and a
            # fresh lifespan.
            clone.id = self.scene._get_new_id()
        else:
            # Share the original's timeline rows and lifespan.
            clone.id = self.id
        # The attribute copy below would otherwise hand the clone the source's
        # registration flag, and a clone is registered by this policy, not by
        # whatever the source was built with. A view is the exception: it is
        # never registered itself, because its source's rows already draw, but
        # it speaks for that source -- so a copy of ``text[0]`` with its own
        # data registers the glyph's parts as the text's did, instead of
        # reading the view's unregistered parts as reference geometry and
        # drawing nothing.
        registered = (
            add_to_scene if clone_data else getattr(self, "_added_to_scene", True)
        )
        object.__setattr__(clone, "_added_to_scene", bool(registered))
        if add_to_scene:
            self.scene._register_actor(clone)
            self.animation_manager.context.add_mob(clone)
        children = (
            list(object.__getattribute__(self, "children"))
            if (hasattr(self, "children") and copy_recursive)
            else []
        )
        children_clones = (
            [copy.deepcopy(c, memo) for c in children] if copy_recursive else []
        )
        component_clones = [
            copy.deepcopy(c, memo) for c in object.__getattribute__(self, "components")
        ]

        child_to_id = {c: i for i, c in enumerate(children)}
        id_to_child = dict(enumerate(children_clones))

        # The per-attribute set_*/get_* accessors are instance-level closures
        # over *this* mob, and the clone regenerates its own below. Copying
        # them was two wasted deepcopy dispatches per animatable attribute on
        # every cloned mob -- and a clone that somehow kept one would drive the
        # original. A name is one exactly when it is ``set_`` or ``get_``
        # followed by an animatable attribute.
        attr_names = set(self.animatable_attrs)

        for k, v in self.__dict__.items():
            if k[:4] in _ACCESSOR_PREFIXES and k[4:] in attr_names:
                continue
            if k in _CLONE_SKIPPED_KEYS:
                continue
            if k == "_parents":
                object.__setattr__(clone, k, [])
                continue
            if not clone_data and (
                k in _VIEW_SHARED_ATTRS or isinstance(v, torch.Tensor)
            ):
                # A view shares its source's tensors: batch sizes and row
                # selections, which Mob._set_data_sub_inds replaces outright,
                # and construction-time geometry such as a circuit's
                # ``first_basis``. Nothing writes into a Mob's tensor
                # attributes in place -- a change assigns a new tensor -- and
                # copying them made each view of a packed Mob cost time in
                # proportion to the pack.
                object.__setattr__(clone, k, v)
                continue
            if k == "_member_offsets_cache":
                # A copy with its own data works out its own.
                continue
            if isinstance(v, Animatable) and v in children:
                object.__setattr__(clone, k, id_to_child[child_to_id[v]])
                continue
            if k in ["_children", "components"]:
                v = []
            if k in ["anchors"]:
                v = defaultdict(list)
            if k == "data_sub_inds" and clone_data:
                # The values copied below are already sliced from the source.
                # Fresh rows start at zero: retaining the owner's row offsets
                # makes property setters index outside a cloned packed view.
                v = None
            if type(v) in _DEEPCOPY_RETURNS_ITSELF or (
                # A frozenset of such values -- the attribute names a Mob had
                # when built (``_ctor_names``), an exclusion set -- cannot
                # change, so it is shared. Deep-copying one rebuilt it name by
                # name, a sixth of what a glyph view cost.
                type(v) is frozenset
                and all(type(item) in _DEEPCOPY_RETURNS_ITSELF for item in v)
            ):
                object.__setattr__(clone, k, v)
                continue
            object.__setattr__(clone, k, copy.deepcopy(v, memo))

        # Exactly the accessors the source holds. An attribute registered after
        # construction has none, so its class's own ``set_<attr>`` stays visible
        # -- DecimalNumber's ``value`` setter calls ``set_value``, and a
        # generated one shadowing it recursed until the stack ran out.
        clone._generate_animatable_attr_set_get_methods(self._held_accessor_attrs())
        if clone_data:
            for attr in self.animatable_attrs:
                value = getattr(self, attr, None)
                if not clone._init_cloned_attr(attr, value):
                    setattr(clone, attr, value)
            unsettled = self.scene.timeline_manager.unsettled_removals
            if unsettled is not None:
                unsettled.note_copy(self, clone)
        if self.is_spawned() and spawn:
            clone.spawn(animate_creation)
        if copy_recursive:
            if clone_data:
                clone.add_children(*children_clones)
            else:
                # A view rebuilds its source's subtree under the source's own
                # id. The source's children have not changed, so a live
                # updater addressing it has nothing to be warned about
                # (MobHierarchyMixin._note_hierarchy_change).
                object.__setattr__(clone, "_assembling_view", True)
                try:
                    clone.add_children(*children_clones)
                finally:
                    object.__delattr__(clone, "_assembling_view")
        clone.components = component_clones
        return clone

    def _init_cloned_attr(self, attr, value) -> bool:
        """Store ``value`` as this new clone's ``attr``, if that is all a write does.

        False when it is not, and the caller has to assign it.
        :class:`~algan.animatable_base.mob.Mob` says when it is.
        """
        return False

    def _before_recorded_call(self):
        """Called before one of this Mob's animated functions is recorded.

        Outside every other recorded call, so an instant write made here is an
        ordinary edit of its own rather than part of the function's replay.
        The default does nothing; :class:`~algan.mobs.group.Group` uses it to
        bring a pivot that follows its members up to date.
        """

    def _after_repack(self):
        """Called once ``batch_mobs`` has finished packing this Mob's rows.

        A pack is cloned from its first member and then has every member's rows
        written into it, so anything a class derived from its own geometry at
        construction was derived from that one member. Override to redo it
        against the pack. The default does nothing, which is right for any class
        whose construction-time state is not geometry-dependent.
        """

    def clone(
        self,
        add_to_scene: bool = True,
        spawn: bool = True,
        animate_creation: bool = False,
        recursive: bool = True,
        clone_data: bool = True,
    ):
        """Make a copy of this Mob, by default spawned into the scene.

        The copy starts out identical -- same position, color, material, children --
        but is independent from then on: animating one does not affect the other. Use
        it to stamp out repeated shapes, or to get a second version of something you
        are about to change.

        The copy has its own animation history rather than inheriting this Mob's, so
        it does not replay the original's past animations.

        Animation
        ---------
        Not animated by default: the copy appears instantly, already in place. Pass
        ``animate_creation=True`` for it to fade in over the current context's
        runtime (1 second by default).

        Parameters
        ----------
        add_to_scene
            Whether the copy is added to the scene. Defaults to True; False makes a
            detached Mob, useful purely as a source of values (this is what
            :meth:`~algan.animatable_base.mob_morph.MobMorphMixin.become` does
            with its target).
        spawn
            Whether the copy is spawned, i.e. visible. Defaults to True; pass False
            to configure it -- including anything that must happen before spawning,
            such as
            :meth:`~algan.animatable_base.mob_materials.MobMaterialsMixin.set_material`
            -- and spawn it yourself later.
        animate_creation
            Whether spawning the copy plays its entrance animation. Defaults to
            False, so the copy simply appears.
        recursive
            Whether children are copied too. Defaults to True; False copies this Mob
            alone, leaving it childless.
        clone_data
            Whether the copy gets its own animation data. Defaults to True. False
            produces a **view** that shares this Mob's data and identity, so
            animating the view animates the original -- what indexing (``mob[0]``)
            uses.

        Returns
        -------
        :class:`~.Animatable`
            The new copy. When ``clone_data`` is False this is a view of this Mob
            rather than an independent object.

        Examples
        --------
        .. algan:: Example1AnimatableClone

            from algan import *

            square = Square(color=BLUE).spawn()
            copy = square.clone()
            copy.move(RIGHT * 2)
            copy.color = RED

            Scene.save_video()
        """
        memo = {
            "___copy_add_to_scene___": bool(add_to_scene),
            "___copy_spawn___": bool(spawn),
            "___copy_animate_creation___": bool(animate_creation),
            "___copy_recursive___": bool(recursive),
            "___clone_data___": bool(clone_data),
        }
        c = copy.deepcopy(self, memo)

        if clone_data:
            c.batch_size = 1
            for d in c.get_descendants():
                for attr in ["location", "opacity", "basis", "color"]:
                    dloc = d.__getattribute__(attr)
                    if dloc is None:
                        continue
                    d.batch_size = max(c.batch_size, dloc.shape[-2])
                d.data_sub_inds = None
            if (
                add_to_scene
                and not self.__dict__.get("_added_to_scene", True)
                and not self.is_spawned_in_subtree()
                and hasattr(c, "_register_hierarchy_for_render")
            ):
                # The copy of a Mob built with ``add_to_scene=False``. Each part
                # above was registered as its source was, and these were left
                # out only because the whole Mob was: a copied Text had a Scene
                # that knew the Text and none of its glyphs, and drew nothing.
                c._register_hierarchy_for_render(c)
        return c

    @_rejecting_timing_kwargs
    def spawn(self, animate: bool = True):
        """Bring the Mob into the video.

        The mob does not appear on screen until it is spawned.
        Changes made before spawning are not animated.
        After spawning, changes to the Mob animate by
        default and are controlled by
        :class:`~algan.animation_timeline.animation_contexts.AnimationContext`.

        Spawning is recursive: children spawn with their parent. Spawning a Mob that
        is already spawned does nothing. Spawning a packed selection, such as
        ``tex.get_segment(0)``, reveals only those members. Spawning another
        selection or the whole pack later reveals its remaining members.

        Animation
        ---------
        Recorded as an animation over the current context's runtime (1 second by
        default): the Mob fades in. ``spawn(animate=False)`` makes it appear
        immediately, no animation.

        Parameters
        ----------
        animate
            Whether to play the entrance animation, by default a fade-in (see
            :meth:`~.Mob.on_create`). Defaults to True.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained -- which is what makes
            ``square = Square().spawn()`` work.

        See Also
        --------
        :meth:`~.Animatable.despawn` : Remove the Mob from the video again.
        """
        if self.is_spawned() or self.animation_manager.context.spawn_at_end:
            if self.is_despawned():
                # Silently doing nothing here leaves a blank video and no clue
                # which call failed: ``despawn`` closes a lifespan and a Mob
                # has exactly one, so nothing can reopen it. The advice is the
                # one ``despawn``'s own docstring gives, said at the call that
                # cannot do what it looks like it does.
                warnings.warn(
                    f"spawn() on {self._describe()} did nothing: this Mob has "
                    f"already been despawned, and a despawned Mob cannot be "
                    f"brought back -- it keeps the lifespan it was given. To "
                    f"show it again, clone it before despawning and spawn the "
                    f"clone:\n\n"
                    f"    with Off():\n"
                    f"        spare = mob.clone(spawn=False)\n"
                    f"    mob.despawn()\n"
                    f"    ...\n"
                    f"    spare.spawn()\n",
                    DespawnedMobWarning,
                    stacklevel=_user_stacklevel(),
                )
            elif not self.animation_manager.context.spawn_at_end:
                self._spawn_packed_rows(animate)
            return self
        self._warn_if_animated_before_spawn()
        self._create_recursive(animate)
        self.animation_manager.context.on_create(self)
        return self

    def _warn_if_animated_before_spawn(self):
        """Warn when a still-open block applied an animated function to this
        subtree at once, because nothing in it had spawned yet.

        See :func:`_note_animated_call_before_spawn`.
        """
        ids = None
        context = self.animation_manager.context
        while context is not None:
            calls = context.__dict__.get("_animated_calls_before_spawn")
            if calls:
                if ids is None:
                    subtree = getattr(self, "get_descendants", lambda: [self])()
                    ids = {self.id} | {d.id for d in subtree if hasattr(d, "id")}
                hit = next((calls.pop(i) for i in list(calls) if i in ids), None)
                if hit is not None:
                    warnings.warn(
                        f"{hit}() was applied at once, not animated: "
                        f"{self._describe()} had not spawned yet when it was "
                        f"called, and it is spawned later in the same block, "
                        f"so it appears already in the final state. Spawn it "
                        f"before calling {hit}() to animate the change.",
                        AnimatedBeforeSpawnWarning,
                        stacklevel=_user_stacklevel(),
                    )
                    return
            context = context.prev_context

    @staticmethod
    def _is_standard_hook(node, hook_name):
        """Whether ``node``'s entrance/exit is the plain opacity write.

        The standard hooks carry ``_algan_collatable_hook`` (set where they are
        defined, in :class:`~algan.animatable_base.mob.Mob`), because they are
        the only ones whose effect is expressible as a single write over many
        Mobs' rows at once.
        """
        hook = getattr(type(node), hook_name, None)
        return bool(getattr(hook, "_algan_collatable_hook", False))

    def _collatable_members(self, hook_name, is_participating):
        """Classify, without changing anything, which Mobs of this subtree can
        share one entrance/exit animation.

        The walk **stops at any Mob with its own hook**, because a subclass hook
        is entitled to claim its whole subtree and several do:
        :meth:`~algan.mobs.text.Text.on_create` calls
        ``_create_recursive(animate=False)`` to mark its glyphs spawned so they
        do not also fade individually underneath its wave. Whatever this pass
        leaves out -- claimed subtrees, subclass hooks, and the descendants of a
        hook that turns out to claim nothing -- is picked up afterwards by the
        unchanged per-Mob walk, which skips whatever already has its timestamp.
        """
        members = []

        def walk(node):
            if is_participating(node) and not self._is_standard_hook(node, hook_name):
                return  # its own hook owns this Mob and, presumably, below it
            if is_participating(node):
                members.append(node)
            for c in node.children:
                walk(c)

        walk(self)
        return members

    def _create_recursive(self, animate=True):
        with Sync(animation_manager=self.animation_manager):
            self._spawn_packed_rows(animate)
            return self._create_recursive_with_hooks(animate)

    def _spawn_packed_rows(self, animate):
        """Reveal selected members without opening the rest of their pack.

        The shared lifespan starts with the first selection. Later selections
        get ordinary opacity edits on their own rows, so sparse and backwards
        replay need no special visibility path in the renderer.
        """
        timeline = self.scene.timeline_manager
        opacity = timeline.attr_to_timeline.get("opacity")
        if opacity is None or not hasattr(self, "_apply_change"):
            return
        # The pending reveals below are kept in place, outside the edit log.
        bump_recording_rewrite_version()
        standard_fades = None
        by_id = defaultdict(list)
        for node in self.get_descendants():
            if node.id in opacity.mob_id_to_inds:
                by_id[node.id].append(node)
        with Sync(animation_manager=self.animation_manager):
            for mob_id, nodes in by_id.items():
                node = nodes[0]
                # The shared lifespan, not this node's members: another node of
                # the same pack may still have rows to reveal.
                if node.lifespan.end() >= 0:
                    continue
                pending = timeline._pending_packed_spawns.get(mob_id)
                if pending is None and (
                    node.is_spawned() or any(n.data_sub_inds is None for n in nodes)
                ):
                    continue
                rows = opacity.mob_id_to_inds[mob_id]
                selected = torch.isin(
                    rows,
                    torch.cat(
                        [attr_ranges_for_mob(opacity, n).tensor() for n in nodes]
                    ),
                )
                if pending is None:
                    targets = opacity.get(rows).clone()
                    remaining = torch.ones_like(selected)
                    timeline._pending_packed_spawns[mob_id] = (targets, remaining)
                    if standard_fades is None:
                        standard_fades = {
                            id(member)
                            for member in self._collatable_members(
                                "on_create", lambda n: n.lifespan.start() < 0
                            )
                        }
                    if not any(id(member) in standard_fades for member in nodes):
                        # A custom entrance owns this subtree's animation.
                        # Hide unselected rows, but leave the selected targets
                        # and lifespan for that hook and the usual spawn walk.
                        # Fading here too doubles DecimalNumber's decimal fade.
                        initial = targets.clone()
                        initial[:, ~selected.to(targets.device)] = 0
                        timeline.modify_attribute("opacity", rows, initial)
                        remaining[selected] = False
                        if not bool(remaining.any()):
                            del timeline._pending_packed_spawns[mob_id]
                        continue
                    # No member has spawned: establish the hidden initial state
                    # before starting the shared lifespan and recording reveals.
                    timeline.modify_attribute(
                        "opacity", rows, torch.zeros_like(targets)
                    )
                    node.lifespan.start = _spawn_time(self.animation_manager, node)
                    timeline.register_spawn(node, node.lifespan)
                else:
                    targets, remaining = pending
                selected = selected & remaining
                if not bool(selected.any()):
                    continue
                remaining[selected] = False
                selected_rows = rows[selected]
                scope = RowRanges.from_contiguous_blocks([selected_rows])
                if scope is None:
                    scope = RowRanges(None, tensor=selected_rows)
                target = targets[:, selected.to(targets.device)]
                if animate:
                    current = node.get_animated_attribute("opacity", _scope=scope)
                    node._apply_change(
                        "opacity", target - current, recursive=False, scope=scope
                    )
                else:
                    with Off(animation_manager=self.animation_manager):
                        node._setattr_and_record_modification(
                            "opacity", target, _scope=scope
                        )
                if not bool(remaining.any()):
                    del timeline._pending_packed_spawns[mob_id]

    def _create_recursive_with_hooks(self, animate=True):
        if animate and not _opt_disabled("collate") and hasattr(self, "_apply_change"):
            with Sync(animation_manager=self.animation_manager):
                fresh = self._collatable_members(
                    "on_create", lambda n: n.lifespan.start() < 0
                )
                if len(fresh) > 1:
                    for node in fresh:
                        node.lifespan.start = _spawn_time(node.animation_manager, node)
                        node.scene.timeline_manager.register_spawn(node, node.lifespan)
                    self._collated_fade_in(fresh)
                # Subclass entrances, and anything the pass above left out, run
                # through the untouched walk -- which skips every Mob that now
                # has a spawn time.
                self._create_recursive_per_mob(animate)
            return self
        return self._create_recursive_per_mob(animate)

    def _create_recursive_per_mob(self, animate=True):
        """One recorded entrance per Mob: the pre-collation path, kept for a
        single Mob, an unanimated spawn, and ``ALGAN_OPT_DISABLE=collate``.
        """
        with Sync(animation_manager=self.animation_manager):
            lifespan = self.lifespan
            if lifespan.start() < 0:
                lifespan.start = _spawn_time(self.animation_manager, self)
                self.scene.timeline_manager.register_spawn(self, lifespan)
                if animate:
                    self.on_create()
            for c in self.children:
                c._create_recursive_per_mob(animate)
        return self

    def _collated_fade_in(self, nodes):
        """Fade ``nodes`` in with one recorded animation instead of one each.

        :meth:`~algan.animatable_base.mob.Mob.on_create` fades a Mob from
        transparent to *its own* opacity, so the collated form cannot animate
        towards a single shared value. It captures the whole set's opacity as
        one column vector, drops the set to zero without animating, and records
        a single change back towards that vector -- so every row still travels
        from 0 to the value it had, exactly as the per-Mob hooks would.
        """
        scope = self._collated_subtree_scope("opacity", nodes)
        if scope is None:
            return
        targets = self.get_animated_attribute("opacity", copy=True, _scope=scope)
        with Seq(animation_manager=self.animation_manager):
            with Off(animation_manager=self.animation_manager):
                self._setattr_and_record_modification(
                    "opacity", torch.zeros_like(targets), _scope=scope
                )
            self._apply_change("opacity", targets, scope=scope)

    @_rejecting_timing_kwargs
    def despawn(self, animate: bool = True):
        """Remove the Mob from the video.

        The Mob stops being drawn from this point on, but the animation already
        recorded for it is untouched -- everything it did before still plays. A
        despawned Mob cannot be brought back; clone it before despawning if you need
        it again later.

        Despawning is recursive: children despawn with their parent. Despawning a Mob
        that is already despawned does nothing. Despawning a packed selection, such
        as ``text[0]`` or ``tex.get_segment(1)``, removes only those members; the
        rest of the pack stays on screen until it is despawned too.

        Animation
        ---------
        Recorded as an animation over the current context's runtime (1 second by
        default): the Mob fades out. ``despawn(animate=False)`` removes it instantly,
        which is what you want for something already off-screen.

        Parameters
        ----------
        animate
            Whether to play the exit animation, by default a fade-out (see
            :meth:`~.Mob.on_destroy`). Defaults to True.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        if self.is_despawned():
            self._warn_if_replacement_stays()
            return self
        live = self._live_subtree()
        self._destroy_recursive(animate)
        self.animation_manager.context.on_destroy(self)
        self._warn_if_never_visible(live)
        return self

    def _warn_if_replacement_stays(self):
        """Warn that despawning a Mob ``become`` retired leaves the result.

        Despawning twice is harmless and silent, but here the script means the
        shape on screen, which is another Mob's.
        """
        reference = self.__dict__.get("_replaced_by")
        replacement = None if reference is None else reference()
        timeline = self.scene.timeline_manager
        if (
            replacement is None
            or "_warned_off_screen" in self.__dict__
            or replacement._has_left_the_video()
            or timeline.is_replaying()
            or timeline.is_running_updater()
        ):
            return
        object.__setattr__(self, "_warned_off_screen", True)
        warnings.warn(
            f"despawn() on {self._describe()} did nothing: "
            f"{self._describe_departure()}, which stays on screen."
            f"{self._departure_advice()}",
            DespawnedMobWarning,
            stacklevel=_user_stacklevel(),
        )

    def _live_subtree(self):
        """This subtree's spawned, not yet despawned Mobs, in pre-order.

        Each comes with the position of its nearest such ancestor in the list
        (-1 for none), so a report can name only the topmost of them. Anything
        already despawned belongs to an earlier despawn and is left out.
        """
        live, stack, seen = [], [(self, -1)], set()
        while stack:
            node, parent = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            lifespan = node.lifespan
            if isinstance(lifespan.start, TimelineEvent) and lifespan.end() < 0:
                live.append((node, parent))
                parent = len(live) - 1
            stack.extend((child, parent) for child in reversed(node.children))
        return live

    def _warn_if_never_visible(self, despawned):
        """Warn when a despawn hides Mobs before their animated spawn showed them.

        ``spawn(); ...; despawn()`` side by side in one ``Sync`` all start
        together, so the exit fades the Mob out exactly as the entrance fades
        it in and nothing is drawn. Each lifespan bound is stamped inside the
        block that records it, so that block's span gives the entrance and the
        exit windows: the warning is for an animated entrance whose exit starts
        no later than the entrance does. An instant spawn
        (``spawn(animate=False)``, ``Off()``) is visible from its first frame
        and is never reported; a ``Lag`` that overlaps the two only dims it.

        Timestamps are final only once every enclosing context has exited and
        rescaled them, so the check runs then: at once at the top level,
        otherwise when the outermost open context exits. Either way it runs
        once, during authoring -- never for a despawn an updater makes while
        frames are rendered -- and is attributed to the ``despawn()`` line.

        Parameters
        ----------
        despawned
            What :meth:`_live_subtree` returned before the despawn.
        """
        if not despawned or self.scene.timeline_manager.is_replaying():
            return
        location = _user_location()

        def check():
            hidden, unseen = [], []
            for node, parent in despawned:
                start, end = node.lifespan.start, node.lifespan.end
                never = (
                    isinstance(start, TimelineEvent)
                    and isinstance(end, TimelineEvent)
                    and start.span.end - start() > 1e-6
                    and end.span.start <= start() + 1e-6
                )
                covered = parent >= 0 and hidden[parent]
                hidden.append(never or covered)
                if never and not covered:
                    unseen.append((node, start(), end.span.start))
            if not unseen:
                return
            node, spawned, gone = unseen[0]
            if len(unseen) == 1:
                what, its, it = node._describe(), "its", "it"
            else:
                names = ", ".join(sorted({mob._describe() for mob, _, _ in unseen}))
                what, its, it = f"{len(unseen)} Mobs ({names})", "their", "them"
            if gone >= spawned - 1e-6:
                when = f"at t={spawned:.2f}s, as {its} spawn() starts fading {it} in"
            else:
                when = (
                    f"at t={gone:.2f}s, before {its} spawn() fades {it} in at "
                    f"t={spawned:.2f}s"
                )
            _warn_at(
                location,
                f"{what} will never be visible: despawn() starts the exit "
                f"{when}, so the exit cancels the entrance. Everything inside "
                f"one Sync starts together; to show a Mob before it goes, "
                f"sequence those steps in a Seq inside the Sync:\n\n"
                f"    with Sync():\n"
                f"        with Seq():\n"
                f"            mob.spawn()\n"
                f"            mob.move_to(target)\n"
                f"            mob.despawn()\n",
                NeverVisibleMobWarning,
            )

        context, outermost = self.animation_manager.context, None
        while context.prev_context is not None:
            outermost, context = context, context.prev_context
        if outermost is None:
            check()
        else:
            outermost.add_exit_callback(check)

    def _destroy_recursive(self, animate=True):
        hidden = self._packed_selections_to_hide()
        if hidden:
            # One Sync, so the hidden members fade alongside the rest of the
            # exit rather than after it.
            with Sync(animation_manager=self.animation_manager):
                self._hide_packed_rows(hidden, animate)
                kept = {id(node) for nodes, _ in hidden.values() for node in nodes}
                return self._destroy_recursive_except(animate, kept)
        return self._destroy_recursive_except(animate, frozenset())

    def _packed_selections_to_hide(self):
        """The members of packs this despawn hides without ending a lifespan.

        Members of a pack share one lifespan, so ending it for a selection --
        ``text[1]``, ``tex.get_segment(2)`` -- took every other member of the
        pack off screen too. A selection whose pack keeps members on screen
        outside it is hidden instead, by an opacity edit on its own rows: the
        mirror of :meth:`_spawn_packed_rows`. The selection that takes the
        last members on screen ends the lifespan as a whole despawn does.

        The topmost selection decides for everything under it, because a
        glyph's texture grids and control points are packs of their own that
        must leave with it, whatever their own rows say.

        Returns
        -------
        dict
            ``{mob_id: (nodes, rows)}``: every node of this subtree whose
            lifespan stays open, by id, and the opacity rows of that id to
            hide. Empty when the despawn ends every lifespan it reaches.
        """
        timeline = self.scene.timeline_manager
        opacity = timeline.attr_to_timeline.get("opacity")
        if opacity is None or not hasattr(self, "_apply_change"):
            return {}
        by_id, tops, seen = defaultdict(list), [], set()
        stack = [(self, None)]
        while stack:
            node, top = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if top is None and getattr(node, "data_sub_inds", None) is not None:
                top = node
                tops.append(node)
            if node.id in opacity.mob_id_to_inds:
                by_id[node.id].append((node, top))
            stack.extend((child, top) for child in node.children)
        if not tops:
            return {}

        def rows_of(mob_id):
            rows = opacity.mob_id_to_inds[mob_id]
            selected = torch.isin(
                rows,
                torch.cat(
                    [attr_ranges_for_mob(opacity, n).tensor() for n, _ in by_id[mob_id]]
                ),
            )
            live = torch.ones_like(selected)
            pending = timeline._pending_packed_spawns.get(mob_id)
            if pending is not None:
                live &= ~pending[1]
            gone = timeline._despawned_packed_rows.get(mob_id)
            if gone is not None:
                live &= ~gone
            return rows, selected, live

        partial = set()
        for top in tops:
            if top.id in partial or not top._lifespan_is_open():
                continue
            _, selected, live = rows_of(top.id)
            if bool((live & ~selected).any()):
                partial.add(top.id)
        hidden = {}
        for mob_id, entries in by_id.items():
            nodes = [n for n, top in entries if top is not None and top.id in partial]
            if not nodes:
                continue
            rows, selected, live = rows_of(mob_id)
            if bool(selected.all()):
                # Rows every member shares (a control-point batch's single
                # color row, say) are not this selection's to hide.
                hidden[mob_id] = (nodes, rows[:0])
            else:
                hidden[mob_id] = (nodes, rows[selected & live])
        return hidden

    def _hide_packed_rows(self, hidden, animate):
        """Hide the rows :meth:`_packed_selections_to_hide` chose, faded over
        the current context's runtime or instantly, and remember them so a
        later despawn knows which members are still on screen.
        """
        timeline = self.scene.timeline_manager
        opacity = timeline.attr_to_timeline["opacity"]
        bump_recording_rewrite_version()
        for mob_id, (nodes, rows) in hidden.items():
            if rows.numel() == 0:
                continue
            all_rows = opacity.mob_id_to_inds[mob_id]
            gone = timeline._despawned_packed_rows.get(mob_id)
            if gone is None:
                gone = torch.zeros_like(all_rows, dtype=torch.bool)
            timeline._despawned_packed_rows[mob_id] = gone | torch.isin(all_rows, rows)
            scope = RowRanges.from_contiguous_blocks([rows])
            if scope is None:
                scope = RowRanges(None, tensor=rows)
            node = nodes[0]
            current = node.get_animated_attribute("opacity", _scope=scope)
            if animate:
                node._fade_rows_out(current, scope, recursive=False)
            else:
                with Off(animation_manager=self.animation_manager):
                    node._setattr_and_record_modification(
                        "opacity", torch.zeros_like(current), _scope=scope
                    )

    def _lifespan_is_open(self):
        lifespan = self.lifespan
        return lifespan.start() >= 0 and lifespan.end() < 0

    def _destroy_recursive_except(self, animate, kept):
        """Despawn this subtree, leaving the lifespans of ``kept`` nodes open."""

        def is_live(node):
            return node._lifespan_is_open() and id(node) not in kept

        if animate and not _opt_disabled("collate") and hasattr(self, "_apply_change"):
            with Sync(animation_manager=self.animation_manager):
                live = self._collatable_members("on_destroy", is_live)
                if len(live) > 1:
                    # Write, *then* stamp the despawn times, in that order:
                    # ``get_end_time()`` reads a timespan the exit animation
                    # itself extends, so a despawn time taken beforehand lands
                    # at the start of the fade and masks the Mob to zero from
                    # its first frame instead of fading it. And stamp them here
                    # rather than after the per-Mob walk below, so a subclass
                    # exit that runs longer than this fade (Text's wave does)
                    # does not stretch these Mobs' lifespans to match it.
                    self._collated_fade_out(live)
                    for node in live:
                        node.lifespan.end = (
                            node.animation_manager.context.get_end_time()
                        )
                        node.scene.timeline_manager.register_despawn(
                            node, node.lifespan
                        )
                self._destroy_recursive_per_mob(animate, kept)
            return self
        return self._destroy_recursive_per_mob(animate, kept)

    def _destroy_recursive_per_mob(self, animate=True, kept=frozenset()):
        """One recorded exit per Mob: the pre-collation path, kept for a single
        Mob, an unanimated despawn, and ``ALGAN_OPT_DISABLE=collate``.
        """
        with Sync(animation_manager=self.animation_manager):
            lifespan = self.lifespan
            # An unspawned container may still own independently spawned
            # children. Do not let its direct opacity write erase their
            # recorded pre-despawn state; recurse and destroy those children.
            if lifespan.start() >= 0 and lifespan.end() < 0 and id(self) not in kept:
                if animate:
                    self.on_destroy()
                lifespan.end = self.animation_manager.context.get_end_time()
                self.scene.timeline_manager.register_despawn(self, lifespan)
            for c in self.children:
                c._destroy_recursive_per_mob(animate, kept)
        return self

    def _fade_rows_out(self, current, scope, **kwargs):
        """Record the opacity rows in ``scope``, now ``current``, going to zero."""
        change = -current
        self._apply_change("opacity", change, scope=scope, **kwargs)
        self._note_aim(
            "change",
            change,
            lambda mob: {
                "change": -mob.get_animated_attribute("opacity", _scope=scope)
            },
        )

    def _collated_fade_out(self, nodes):
        """Fade ``nodes`` out with one recorded animation instead of one each.

        The standard exit takes every row to zero, so unlike the entrance this
        needs no captured target vector -- the change is simply the negation of
        what is there now.
        """
        scope = self._collated_subtree_scope("opacity", nodes)
        if scope is None:
            return
        current = self.get_animated_attribute("opacity", copy=True, _scope=scope)
        self._fade_rows_out(current, scope)

    def init(self):
        """Internal: run this Mob's initialization hooks.

        Calls :meth:`~.Animatable.on_init` and lets the current context do its
        own setup. Construction always calls it; you never need to.

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        self.on_init()
        self.animation_manager.context.on_init(self)
        return self

    def delete(self):
        """Remove the Mob from the video; an alias for :meth:`~.Animatable.despawn`.

        Animation
        ---------
        Recorded as an animation: the Mob fades out over the current context's
        runtime (1 second by default).

        Returns
        -------
        :class:`~.Animatable`
            This object, so calls can be chained.
        """
        return self.despawn()

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func not in HANDLED_FUNCTIONS or not all(
            issubclass(t, (torch.Tensor, Animatable)) for t in types
        ):
            args = [a.location if hasattr(a, "location") else a for a in args]
            return func(*args, **kwargs)
        return HANDLED_FUNCTIONS[func](*args, **kwargs)

    def _get_memory_used_per_timestep(self) -> int:
        """Get this Mob's render memory cost for one frame, in bytes.

        Used by the render loop to size frame batches. The base class holds no
        render data and so reports ``0``; renderable Mobs override this.

        Returns
        -------
        int
            Bytes needed per frame, ``0`` for a Mob with no render primitives.
        """
        return 0

    def _get_render_device_memory_used_per_timestep(self) -> int:
        """Get this Mob's per-frame preparation cost on the *render* device.

        :meth:`_get_memory_used_per_timestep` prices what a frame of batch
        preparation allocates on the animation device. A wide attribute's
        frame window materializes on the render device instead (see
        :attr:`~algan.animation_timeline.timeline.AttributeTimeline.materialize_device`),
        so a Mob carrying one reports those bytes here, against the render
        device's own preparation budget, and leaves them out of the animation
        device's. Everything else reports ``0``.

        Returns
        -------
        int
            Bytes needed per frame on the render device.
        """
        return 0

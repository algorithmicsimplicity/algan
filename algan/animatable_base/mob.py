"""The :class:`~algan.animatable_base.mob.Mob` -- anything that can appear on screen.

A Mob is an :class:`~algan.animatable_base.animatable.Animatable` with a place in
3-D space: a ``location``, a ``basis`` (its orientation and scale as three
vectors), a ``color``, an ``opacity`` and a ``glow``. Assigning to any of them
records an animation.

The class is assembled from mixins, each in its own ``mob_*.py`` module:
movement and rotation, screen-relative layout, the parent/child hierarchy,
morphing between shapes (``become``), and the shader and material API. This
module holds the core -- construction, Scene registration, batching, and the
attribute definitions the mixins operate on.

Two rules are worth stating up front. Changes to a parent propagate to its
children. And the material API (``set_shader``, ``set_fragment_shader``,
``set_material``) must be called **before** the Mob is spawned.

A Mob is not renderable by itself: a concrete subclass defines
``get_render_primitives()``, returning flat triangles, curved PN triangles, or
cubic bezier circuits.
"""

from __future__ import annotations

import contextlib
import difflib
import functools
import inspect
import numbers
import operator
import sys
import warnings
from collections import defaultdict, deque
from collections.abc import Callable

import torch
import torch.nn.functional as F

from algan.animatable_base.animatable import (
    ANIMATABLE_PROPERTY_VERSION,
    Animatable,
    _rejecting_timing_kwargs,
    animated_function,
    attr_ranges_for_mob,
)
from algan.animatable_base.mob_hierarchy import MobHierarchyMixin
from algan.animatable_base.mob_layout import MobLayoutMixin
from algan.animatable_base.mob_materials import (  # noqa: F401 -- exception re-exported
    MobMaterialsMixin,
    ModifiedProtectedAttributeError,
)
from algan.animatable_base.mob_morph import MobMorphMixin
from algan.animatable_base.mob_movement import MobMovementMixin
from algan.animatable_base.mob_orientation import (
    MobOrientationMixin,
    _ReadOnlyProperty,
)
from algan.animation_timeline.animation_contexts import (
    AnimationContext,
    NoExtra,
    Off,
    Seq,
    Sync,
    _reject_context_kwargs,
)
from algan.animation_timeline.timeline import _opt_disabled
from algan.constants.color import Color, _channel_count_error, _is_channel, to_color
from algan.constants.spatial import *
from algan.errors import (
    AlganConfigurationError,
    AlganWarning,
    InvalidColorError,
    UnsupportedFeatureError,
    _in_algan,
)
from algan.geometry.geometry import (
    get_orthonormal_vector,
    get_rotation_between_bases,
    invert_row_basis,
    map_global_to_local_coords,
    map_local_to_global_coords,
)
from algan.utils.animation_utils import animate_lagged_by_location
from algan.utils.api_renames import _answers_manim_keywords
from algan.utils.python_utils import integer_or_none
from algan.utils.tensor_utils import (
    _NO_SOURCE,
    cast_to_direction,
    cast_to_tensor,
    dot_product,
    reject_non_finite,
    reject_outside_unit_interval,
    squish,
    unsquish,
)

#: class -> (ANIMATABLE_PROPERTY_VERSION, settable property names contributed
#: by the class's MRO). See Mob._settable_property_names.
_SETTABLE_PROPERTY_CACHE: dict[type, tuple[int, set[str]]] = {}


#: Color attributes stored in Algan's five-channel layout
#: ``[R, G, B, glow, opacity]``. Every *other* attribute whose name contains
#: "color" is a material shader parameter, packed as plain RGB (see
#: ``materials._to_color3``), so a parsed color is trimmed for those instead
#: of widened -- widening them silently changed the shader parameter layout.
_FIVE_CHANNEL_COLOR_ATTRS = frozenset({"color", "stroke_color"})


class _GuardedMethod:
    """A method that refuses to be silently replaced by assignment.

    ``mob.scale = 2`` is a natural thing for a user to write: ``scale`` reads
    like one of the animatable attributes, and every other one of those is set
    exactly that way. As a plain method it succeeded -- shadowing the method
    with an ``int`` on the instance, changing nothing about the render, and
    breaking every later ``mob.scale(...)`` on that object. A data descriptor
    takes precedence over the instance dict, so the assignment lands here and
    raises with the spellings that do work, while attribute *reads* still hand
    back the bound method.
    """

    def __init__(self, func, message):
        self._func = func
        self._message = message
        functools.update_wrapper(self, func)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self._func
        return self._func.__get__(obj, objtype)

    def __set__(self, obj, value):
        raise AttributeError(self._message)


class _GuardedName:
    """A name that is not an attribute of a Mob, but that users try to assign.

    ``mob.position = ...`` or ``mob.alpha = 0.5`` would otherwise succeed,
    parking a plain value on the instance that nothing reads. As a data
    descriptor this takes precedence over the instance dict, so the assignment
    raises naming the spelling that works. A *read* raises ``AttributeError``
    from ``__get__``, which Python turns into the ordinary ``__getattr__``
    fallback, so a read behaves exactly as if the name were absent.
    """

    def __init__(self, name, message):
        self._name = name
        self._message = message

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        raise AttributeError(self._name)

    def __set__(self, obj, value):
        raise AttributeError(self._message)


def _broadcasts_to(value, current) -> bool:
    """Whether ``value`` expands to ``current``'s shape without growing it."""
    return value.dim() <= current.dim() and all(
        a in (1, b) for a, b in zip(reversed(value.shape), reversed(current.shape))
    )


class _MissingMobAttribute(AttributeError):
    """``Square has no attribute 'scal'. Did you mean 'scale'?``, worded lazily.

    Library code probes Mobs with ``hasattr`` thousands of times per scene and
    never reads the message, so the close-match search over the class's names
    runs only when the error is shown.
    """

    def __init__(self, message, cls, name):
        super().__init__(message)
        self._cls = cls
        self._missing = name
        self._worded = None

    def __str__(self):
        if self._worded is None:
            self._worded = super().__str__()
            try:
                candidates = [
                    n
                    for n in dir(self._cls)
                    if not n.startswith("_")
                    and not isinstance(
                        inspect.getattr_static(self._cls, n, None), _GuardedName
                    )
                ]
                close = difflib.get_close_matches(
                    self._missing, candidates, n=1, cutoff=0.8
                )
            except Exception:  # noqa: BLE001 - wording must never mask the error
                close = []
            if close:
                self._worded += f". Did you mean {close[0]!r}?"
        return self._worded

    def __reduce__(self):
        # Pickled (a daemon, a worker process) as the plain error it reads as.
        return AttributeError, (str(self),)


#: The plain geometry declarations every Mob carries (see the class
#: attributes of the same names on :class:`Mob`).
_GEOMETRY_DECLARATIONS = (
    "two_sided",
    "closed_shell",
    "casts_shadows",
    "receives_shadows",
    "casts_caustics",
)


class _GeometryDeclaration:
    """A plain per-Mob flag that warns when a script changes it after spawn.

    The renderer reads these flags when it builds a Mob's render primitives,
    so the value a flag holds then applies to every frame of the Mob's life,
    including the frames before the assignment: ``sphere.casts_shadows =
    False`` written after ``Scene.wait(3)`` reads as "no shadow from here on"
    and took the shadow away from frame 0, without a word. A data descriptor
    sees the assignment while reads stay what they were -- the instance's own
    value, else the class's.

    It warns rather than raises, because a script that sets one after
    spawning and means the whole video is valid and renders as it always
    did. Only an assignment written outside Algan is checked: the library
    sets these on spawned Mobs on purpose (``become`` adopts its target's at
    the morph's end, and clones copy them), and checking only the caller's
    file keeps that path, and every read, as cheap as a plain attribute's.
    """

    __slots__ = ("_name", "_default")

    def __init__(self, name, default):
        self._name = name
        self._default = default

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self._default
        return obj.__dict__.get(self._name, self._default)

    def __set__(self, obj, value):
        name = self._name
        if (
            bool(value) != bool(obj.__dict__.get(name, self._default))
            and not _in_algan(sys._getframe(1).f_code.co_filename)
            and obj.is_spawned_in_subtree()
        ):
            warnings.warn(
                f"{obj._describe()}.{name} was changed after the Mob was "
                f"spawned. {name} is read when the video renders, so the new "
                "value applies to every frame, including the ones recorded "
                "before this line. Set it before spawn(); to change it partway "
                "through, despawn the Mob and spawn a clone made inside "
                "`with Off(): clone = mob.clone(spawn=False)` that has the new "
                "value.",
                AlganWarning,
                stacklevel=2,
            )
        obj.__dict__[name] = value


def _validate_opacity(value, *, given=None, cast_from=_NO_SOURCE):
    """Validate the documented ``Mob.opacity`` unit interval at authoring time.

    The same check guards :meth:`~algan.constants.color.Color.set_opacity`, so
    both spellings of "make this half transparent" report the same way.
    ``cast_from`` is what ``value`` was cast from, when known (see
    :func:`~algan.utils.tensor_utils.reject_non_finite`).
    """
    return reject_outside_unit_interval(
        "opacity", value, given=given, cast_from=cast_from
    )


#: The largest :attr:`Mob.pass_index` a user may set. The object-index pass
#: reserves everything above it for the identifiers it assigns automatically
#: (``algan.rendering.pass_identity.AUTO_ID_BASE`` is one more than this), so
#: an authored index can never collide with an automatic one.
_PASS_INDEX_MAX = 65535


@contextlib.contextmanager
def _writing_alpha(scene):
    """Make color writes in ``scene`` set the alpha they carry, 1 included.

    Elsewhere a color whose alpha is 1, as every named color's is, leaves the
    alpha of a part whose fill or stroke opacity was chosen as it was
    (:meth:`Mob._keep_explicit_alpha`). A fade through the color has to say that
    it means the alpha, or such a part never comes back from 0.
    """
    previous = getattr(scene, "_writing_component_alpha", False)
    scene._writing_component_alpha = True
    try:
        yield
    finally:
        scene._writing_component_alpha = previous


def _validate_pass_index(value):
    """``None`` or the whole number ``value`` as an ``int`` in [1, 65535].

    ``operator.index`` is the test for "whole number": it takes ``int`` and
    NumPy / torch integer scalars and refuses ``3.0`` and ``"3"``. Booleans
    are refused explicitly -- Python's, NumPy's and a torch bool tensor's --
    since ``True`` would otherwise pass as 1.
    """
    if value is None:
        return None
    dtype = getattr(value, "dtype", None)
    if isinstance(value, bool) or (dtype is not None and "bool" in str(dtype)):
        raise AlganConfigurationError(
            f"pass_index must be a whole number from 1 to {_PASS_INDEX_MAX}, "
            f"or None; got {value!r}."
        )
    try:
        index = operator.index(value)
    except TypeError:
        raise AlganConfigurationError(
            f"pass_index must be a whole number from 1 to {_PASS_INDEX_MAX}, "
            f"or None; got {value!r} of type {type(value).__name__}."
        ) from None
    if not 1 <= index <= _PASS_INDEX_MAX:
        raise AlganConfigurationError(
            f"pass_index must be from 1 to {_PASS_INDEX_MAX}, or None; got {index}. "
            "0 is the background's and larger values are reserved for the "
            "identifiers the pass assigns automatically."
        )
    return int(index)


def _coerce_if_color(attr, value):
    """Parse the color spellings users reach for, on color attributes only.

    Keyed on the attribute name because a non-color attribute must keep
    taking exactly what it takes: a hex int is a color on ``color`` and a
    plain number on ``glow``.

    ``to_color`` hands back what it cannot read as a color, so that a caller
    such as a palette can decide what else it is. An attribute has no such
    choice, so numbers handed back -- the wrong count for a color -- are
    refused here instead of failing later as a timeline shape mismatch.
    """
    if "color" not in attr:
        return value
    value = to_color(value)
    if (
        attr in _FIVE_CHANNEL_COLOR_ATTRS
        and isinstance(value, numbers.Real)
        and not isinstance(value, numbers.Integral)
    ):
        # ``to_color`` hands a lone float back for callers that give it their
        # own meaning. On ``color`` it used to die on ``reshape`` in a
        # constructor or paint every channel, glow included, on assignment.
        # Only the Mob's own color attributes: a shader parameter whose name
        # merely contains "color" (``color_mix``) may be a scalar.
        raise InvalidColorError(
            f"Invalid color value for {attr}: {value!r}. A color is a Color "
            f"such as RED, a hex string ('#ff0000') or CSS name ('red'), a hex "
            f"int (0xff0000) or an RGB tuple of floats in 0-1; a single number "
            f"is not one. To hide a Mob, set its opacity instead."
        )
    if isinstance(value, (tuple, list)) and all(_is_channel(v) for v in value):
        raise _channel_count_error(value)
    if (
        attr not in _FIVE_CHANNEL_COLOR_ATTRS
        and torch.is_tensor(value)
        and value.shape
        and value.shape[-1] == 5
    ):
        return value[..., :3].as_subclass(torch.Tensor)
    return value


#: How coarsely a Mob's float32 world-space location rows may carry its
#: subtree's shape -- the rounding of a local coordinate re-derived from them,
#: relative to the shape's own extent in its frame -- before a basis change
#: stops relying on them alone and remembers the shape (see
#: :meth:`Mob._apply_basis_change`). A Mob within ten units of the origin has
#: to be under about 0.005 units across before it gets here; one riding a
#: camera eighty units out is already there at full size, and one shrunk to a
#: sliver there is far past it.
_REST_SHAPE_LOSS = 1e-3

#: How many float32 roundings of world position a remembered shape may differ
#: from the stored rows by and still be taken as the shape those rows hold.
_REST_SHAPE_ROUNDINGS = 4

#: How far, relative to each row's length, applying a basis change computed in
#: float32 may miss the basis it was computed to reach before the change is
#: computed in float64 instead (see the ``Mob.basis`` setter). A well-shaped
#: basis misses by a few float32 roundings; one squashed thousands of times
#: thinner along one axis than the others misses by about a thousandth.
_BASIS_CHANGE_TOLERANCE = 1e-4

#: Bumped whenever ``exclude_from_boundary`` changes on a Mob a Group has
#: measured (``_boundary_measured``), so a cache of which rows a Group measures
#: (``Group._member_box``) can tell it still holds without reading the flag of
#: every Mob in it. A Mob no Group has measured is in no such cache, which is
#: what keeps the flags set on helper geometry at construction from dropping
#: them all.
_BOUNDARY_FLAG_VERSION = [0]


#: ``(default dtype, default device, target device) -> interpolation``: the
#: unit interpolation :func:`animated_function` casts for an unrecorded
#: ``_apply_change`` call, built once instead of once per write. Only ever an
#: operand of an out-of-place multiply, so sharing it is safe.
_UNIT_INTERPOLATIONS = {}


def _unit_interpolation(device):
    """The ``interpolation=1.0`` an unrecorded ``_apply_change`` multiplies by.

    Built exactly as the decorator builds it -- ``cast_to_tensor(1.0)``, in
    the default dtype on the default device -- then moved to ``device`` as the
    body moves it, so the multiply is the same operation on the same operands.
    """
    key = (torch.get_default_dtype(), torch.get_default_device(), device)
    unit = _UNIT_INTERPOLATIONS.get(key)
    if unit is None:
        unit = cast_to_tensor(1.0)
        if unit.device != device:
            unit = unit.to(device)
        _UNIT_INTERPOLATIONS[key] = unit
    return unit


def _float64_device(device):
    """Where float64 work for a tensor on ``device`` can run: MPS has no float64."""
    return torch.device("cpu") if device.type == "mps" else device


def _local_coordinate_rounding(pivot_loc, pivot_basis, child_loc):
    """How far a local coordinate re-derived from these rows can be off, ``(*, N, 3)``.

    Each stored location is a float32 world position, so it is only known to
    within ``eps`` of its own magnitude; the offset from the pivot inherits the
    rounding of both. Mapping that offset into the frame multiplies it by the
    inverse basis's column norms -- one over the scale along each axis, for an
    orthogonal frame -- which is what makes a Mob scaled down far from the
    origin lose its shape: the offsets fall below the rounding of the
    positions they are offsets from.
    """
    eps = torch.finfo(child_loc.dtype).eps
    magnitude = child_loc.abs().amax(-1, keepdim=True) + pivot_loc.abs().amax(
        -1, keepdim=True
    )
    inverse = invert_row_basis(unsquish(pivot_basis, -1, 3))
    return eps * magnitude * inverse.norm(p=2, dim=-2)


def _degenerate_bases(basis):
    """Which of a batch of flattened bases ``(*, 9)`` were scaled to nothing, ``(*,)``.

    A basis with no inverse (the test
    :func:`~algan.geometry.geometry.invert_row_basis` makes: rows coplanar, a
    zero row among them), or with a row so much shorter than the longest that
    only rounding is left of it: ``scale`` by a factor with a zero in it can
    leave a row at 1e-17 rather than 0 (the basis setter's float64 change),
    which inverts. A drained Mob -- a ten-millionth of its width -- is far
    from either.
    """
    rows = unsquish(basis, -1, 3)
    lengths = rows.norm(p=2, dim=-1)
    r0, r1, r2 = rows.unbind(-2)
    determinant = (r0 * torch.linalg.cross(r1, r2, dim=-1)).sum(-1)
    volume = lengths.prod(-1)
    vanished = (lengths <= 1e-12 * lengths.amax(-1, keepdim=True)).any(-1)
    return vanished | ~(determinant.abs() > 1e-9 * volume)


def _frame_from(first, second):
    """An orthonormal row frame whose first row is along ``first``, second in their plane."""
    e0 = F.normalize(first, p=2, dim=-1)
    e1 = F.normalize(second - (second * e0).sum(-1, keepdim=True) * e0, p=2, dim=-1)
    return torch.stack((e0, e1, torch.linalg.cross(e0, e1, dim=-1)), -2)


def _regrown_directions(rows, directions, rest_basis):
    """Directions to scale ``rows`` along, with the zero rows given one back.

    A row scaled to zero has no direction left, so ``scale`` and
    ``set_scale`` multiplied zero by their factor. Each zero row takes the
    direction it had before the collapse, from ``rest_basis``, turned by
    however far the rows that survived have turned since: the rotation that
    carries their old directions onto their new ones, which two surviving rows
    fix exactly and one fixes only up to a turn about itself (the smallest turn
    is used). A Mob turned while it had no extent along any axis keeps no trace
    of the turn, and regrows as it was before. ``rows`` is a single basis,
    shape ``(1, ..., 3, 3)``.
    """
    rest = unsquish(rest_basis, -1, 3).to(directions.device, directions.dtype)
    # Zero, or as near it as a regrowing write's float round trip leaves it.
    lost = rows.norm(p=2, dim=-1) <= 1e-6 * rest.norm(p=2, dim=-1)
    lost = lost.reshape(-1, 3)[0].tolist()
    if not any(lost):
        return directions
    rest = F.normalize(rest, p=2, dim=-1)
    kept = [axis for axis in range(3) if not lost[axis]]
    turned = any(
        not torch.allclose(directions[..., axis, :], rest[..., axis, :], atol=1e-6)
        for axis in kept
    )
    turn = None
    if turned and len(kept) >= 2:
        turn = _frame_from(*(rest[..., axis, :] for axis in kept[:2])).transpose(
            -1, -2
        ) @ _frame_from(*(directions[..., axis, :] for axis in kept[:2]))
    elif turned:
        before, after = rest[..., kept[0], :], directions[..., kept[0], :]
        axis = torch.linalg.cross(before, after, dim=-1)
        if bool((axis.norm(p=2, dim=-1) < 1e-6).all()):
            axis = get_orthonormal_vector(before)
        turn = _frame_from(before, axis).transpose(-1, -2) @ _frame_from(after, axis)
    out = directions.clone()
    for axis in range(3):
        if lost[axis]:
            direction = rest[..., axis, :]
            if turn is not None:
                direction = F.normalize(
                    (direction.unsqueeze(-2) @ turn).squeeze(-2), p=2, dim=-1
                )
            out[..., axis, :] = direction
    return out


def _restore_rest_shape(local_coords, rest_local, pivot_loc, pivot_basis, child_loc):
    """Take a remembered shape's local coordinates where the rows have lost them.

    A row is restored only where the rows can no longer carry its coordinates
    (:data:`_REST_SHAPE_LOSS`) and where the remembered value agrees with the
    re-derived one to within that rounding on every axis -- i.e. where nothing
    but rounding separates the two. A row something else has moved since keeps
    what the rows say.
    """
    rest_local = rest_local.to(local_coords.device, local_coords.dtype)
    rounding = _local_coordinate_rounding(pivot_loc, pivot_basis, child_loc)
    eps = torch.finfo(local_coords.dtype).eps
    tolerance = _REST_SHAPE_ROUNDINGS * (rounding + eps * rest_local.abs())
    agrees = ((local_coords - rest_local).abs() <= tolerance).all(-1, keepdim=True)
    lost = rounding > _REST_SHAPE_LOSS * rest_local.abs().amax()
    return torch.where(agrees & lost, rest_local, local_coords)


#: Manim ``Mobject`` methods and the Algan call that does the same job. These
#: names are not Mob methods, but a reader arriving from Manim writes them, and
#: a bare ``AttributeError: 'Square' object has no attribute 'shift'`` does not
#: say that ``move`` is right there. Used only to word the error.
_MANIM_METHOD_HINTS = {
    "shift": "move(...)",
    "next_to": "move_next_to(...)",
    "to_edge": "move_to_screen_edge(...)",
    "to_corner": "move_to_screen_corner(...)",
    "move_to": "move_to(...)",
    "set_fill": "set the `color` attribute, or set_material(...)",
    "set_stroke": "set the `stroke_color` and `stroke_width` attributes",
    "set_opacity": "set the `opacity` attribute",
    "fade": "set the `opacity` attribute",
    "set_width": "scale_to_width(...)",
    "set_height": "scale_to_height(...)",
    "stretch_to_fit_width": "scale_to_width(...)",
    "stretch_to_fit_height": "scale_to_height(...)",
    "copy": "clone()",
    "set_z_index": "set the `z_index` attribute",
    "add": "add_children(...), or Group(...)",
    "remove": "remove_child(...)",
    "get_top": "get_edge_point(UP)",
    "get_bottom": "get_edge_point(DOWN)",
    "get_left": "get_edge_point(LEFT)",
    "get_right": "get_edge_point(RIGHT)",
    "set_x": "set the `x` attribute",
    "set_y": "set the `y` attribute",
    "set_z": "set the `z` attribute",
    "center": "move_to(ORIGIN)",
    "align_to": "align_with(mob, direction)",
    "scale_to_fit_width": "scale_to_width(...)",
    "scale_to_fit_height": "scale_to_height(...)",
    "arrange": (
        "group.arrange_in_line(...) or group.arrange_in_grid(...), or "
        "move_next_to(...) on each Mob"
    ),
    "animate": (
        "nothing -- Algan records animations from ordinary calls, so write "
        "`mob.move(RIGHT)` where Manim writes `self.play(mob.animate.shift(RIGHT))`"
    ),
    "become": "become(...)",
    "save_state": "clone(spawn=False) inside `with Off():`",
    "restore": "become(the clone you saved)",
    "rotate_about_origin": "rotate(..., about=ORIGIN)",
    "flip": "rotate(180, axis)",
    "stretch": "scale([2, 1, 1]), with a factor for each axis",
    "width": "get_width()",
    "height": "get_height()",
    "get_x": "the `x` attribute",
    "get_y": "the `y` attribute",
    "get_z": "the `z` attribute",
    "get_corner": "get_edge_point(UP + LEFT)",
    "get_critical_point": "get_edge_point(direction), or get_center()",
    "get_edge_center": "get_boundary_point(direction)",
    "match_width": "scale_to_width(other.get_width())",
    "match_height": "scale_to_height(other.get_height())",
    "match_color": "set the `color` attribute to the other Mob's",
    "replace": "move_to(other.get_center()) and scale_to_width(other.get_width())",
    "generate_target": (
        "clone(spawn=False) inside `with Off():`, change the clone, and pass it to "
        "become(...)"
    ),
    "apply_function": "ApplyPointwiseFunction(mob, function)",
    "apply_matrix": "ApplyMatrix(mob, matrix)",
    "apply_complex_function": "ApplyComplexFunction(mob, function)",
    "set_style": "set the `color`, `stroke_color` and `stroke_width` attributes",
    "submobjects": "the `children` attribute",
    "get_family": "get_descendants()",
    "clear_updaters": "remove_all_updaters()",
    "bring_to_front": "set the `z_index` attribute",
    "bring_to_back": "set the `z_index` attribute",
}


#: Constructor keywords a reader arriving from Manim writes, and what Algan
#: takes instead. The counterpart of ``_MANIM_METHOD_HINTS`` for the other half
#: of the same migration: these names do not exist on any Algan Mob, so the
#: bare ``TypeError: Animatable.__init__() got an unexpected keyword argument
#: 'side_length'`` names an internal base class and says nothing about the
#: spelling that works. Only names that are wrong on *every* Algan Mob belong
#: here -- ``start_angle`` is a real ``RegularPolygon`` argument, so pointing a
#: user away from it would be worse than the TypeError.
_MANIM_CONSTRUCTOR_HINTS = {
    "side_length": "Square takes `size`; Rectangle takes `width` and `height`",
    "arc_center": "pass `location=`",
    "center": "pass `location=`",
    "point": "pass `location=`",
    "about_point": "`about=` on rotate and orbit; scale resizes about the center",
    "buff": "Algan spells the spacing `buffer=`",
    "mobject": "Algan spells it `mob=`",
    "mobjects": "Algan spells it `mobs=`, or pass them positionally",
    "run_time": "timing is a context in Algan: `with Seq(runtime=2): ...`",
    "duration": "timing is a context in Algan: `with Seq(runtime=2): ...`",
    "rate_func": "easing is a context in Algan: `with Seq(easing=...): ...`",
    "lag_ratio": "staggering is a context in Algan: `with Lag(ratio=0.5): ...`",
    "scale_factor": "build it, then call `.scale(2)`",
    "num_decimal_places": "DecimalNumber spells it `decimal_places`",
    # Manim's Text names its span maps by abbreviation; Algan's spells them out.
    "t2c": "Text spells it `color_map=`",
    "t2f": "Text spells it `font_map=`",
    "t2g": "Text spells it `gradient_map=`",
    "t2s": "Text spells it `slant_map=`",
    "t2w": "Text spells it `weight_map=`",
}


# ---------------------------------------------------------------------------
# Render-time lint: public instance attributes that look like a mistaken
# attempt to set an Algan attribute (``sq.opactiy = 0.5``).
#
# A Mob has no ``__setattr__`` (hot path), so such an assignment lands in the
# instance ``__dict__`` and does nothing. To tell it from a name the library
# itself set, the outermost ``__init__`` of every Mob records the names present
# when construction finished (``_ctor_names``); only names added after that are
# candidates. The record is a single ``frozenset`` of the instance dict.
# ---------------------------------------------------------------------------

#: ids of Mobs whose outermost ``__init__`` is running (nested ``super()`` calls
#: and subclass chains must snapshot once, at the very end).
_CONSTRUCTING: set[int] = set()


def _record_construction_names(init):
    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        key = id(self)
        if key in _CONSTRUCTING:
            return init(self, *args, **kwargs)
        _CONSTRUCTING.add(key)
        try:
            init(self, *args, **kwargs)
        finally:
            _CONSTRUCTING.discard(key)
        d = self.__dict__
        d["_ctor_names"] = frozenset(d)

    __init__._records_ctor_names = True
    return __init__


class Mob(
    MobHierarchyMixin,
    MobOrientationMixin,
    MobMovementMixin,
    MobLayoutMixin,
    MobMorphMixin,
    MobMaterialsMixin,
    Animatable,
):
    """A Movable Object: an Animatable that exists at a point in 3-D space.

    Mobs carry the animatable attributes :attr:`location`, :attr:`basis`
    (orientation and scale), :attr:`scale_coefficient`, :attr:`color`,
    :attr:`opacity` and :attr:`glow` -- assigning to any of them records an
    animation. Mobs can have child Mobs, forming a hierarchy, and a change to a
    parent propagates to its descendants.

    Parameters
    ----------
    location
        Initial location in 3-D world space, in world units. Defaults to
        ``ORIGIN`` (the centre of the scene).
        Shape: `(*, 3)` where `*` denotes zero or more batch dimensions.
    basis
        The Mob's orientation and scale, as a 3x3 matrix. The rows are the
        right, upwards and forwards directions, and each row's norm is the
        scale along that direction. Accepts either the ``(*, 3, 3)`` matrix or
        the ``(*, 9)`` flattened form it is stored in. Defaults to an identity
        matrix (no rotation, unit scale).
    color
        The color of the Mob: an Algan :class:`~algan.constants.color.Color`, a
        named constant such as ``BLUE``, or anything ``Color()`` accepts.
        Defaults to ``None``, meaning the class's own default from
        :meth:`~algan.animatable_base.animatable.Animatable.get_default_color`
        -- ``BLACK`` for a plain Mob, ``PURPLE`` for a 2-D shape, ``GREEN`` for
        a :class:`~algan.mobs.surfaces.surface.Surface`.
    opacity
        How opaque the Mob is, from ``0`` (invisible) to ``1`` (fully opaque).
        Defaults to ``1``.
    glow
        How much light the Mob emits of its own, on top of what it reflects.
        ``0`` is an ordinary unlit surface and ``1`` a strongly glowing one;
        larger values keep brightening. Defaults to ``0``.
    unlit
        Render the Mob and its attached descendants in their own colors,
        ignoring scene lights, using the shader of :class:`~.UnlitMaterial`.
        Preserves color, texture, glow and opacity. Defaults to False, keeping
        the geometry's normal material. This configures shading immediately,
        before spawning; use
        :meth:`~algan.animatable_base.mob_materials.MobMaterialsMixin.set_material`
        before spawning to replace it.
    **kwargs
        Passed to :class:`~.Animatable` -- notably ``scene`` and
        ``add_to_scene``.

    Attributes
    ----------
    two_sided, closed_shell, casts_shadows, receives_shadows, casts_caustics
        Plain (non-animatable) geometry declarations, documented individually
        below. All five are read when the video renders, so the value each
        holds then applies to every frame: set them before
        :meth:`~.Animatable.spawn`. Changing one on a spawned Mob warns.

    Examples
    --------
    Create a square and move it to the left:

    .. algan:: Example1Mob

        from algan import *

        square = Square().spawn()
        square.move(LEFT)

        Scene.save_video()

    Create a mob with a specific color and scale:

    .. algan:: Example2Mob

        from algan import *

        circle = Circle(color=BLUE).scale(2).spawn()

        Scene.save_video()
    """

    # Primitive-family classifier used by ``become``.  Plain Mobs are
    # structural containers; renderable subclasses opt into a concrete family.
    _morph_family = None

    #: Whether this Mob's geometry should be lit from whichever side the ray
    #: arrives on. ``True`` (the default) is for geometry with no meaningful
    #: outside -- a 2-D shape, ``Text``, a parametric
    #: :class:`~algan.mobs.surfaces.surface.Surface`, an imported mesh whose
    #: winding nobody has checked -- where a back-facing hit is shaded with its
    #: normal flipped toward the viewer, so the surface is lit from behind
    #: instead of coming out black.
    #:
    #: The built-in solids set it ``False``: their normals face out (see
    #: ``tests/unit_tests/test_normal_orientation.py``), so a back-facing hit is
    #: genuinely the inside of the solid and is shaded as such. That is what
    #: stops a half-transparent solid's far shell from being lit like a second
    #: front shell -- the bright and dark "planes" through a fading Octahedron.
    #: Set it ``True`` on an instance to get the old two-sided lighting back
    #: (an open ``Cone`` you want lit inside, say); it must be set before the
    #: Mob is spawned, since the render primitive reads it once.
    two_sided = _GeometryDeclaration("two_sided", True)

    #: Whether ``get_render_primitives`` returns geometry belonging to this
    #: Mob's DESCENDANTS as well as its own. Almost nothing does: a
    #: ``BezierCircuitCubic`` or a ``Surface`` draws its own rows and leaves its
    #: children to draw themselves. ``Polyhedron`` is the exception -- it
    #: gathers every face under one ``_mesh_key`` -- and the difference decides
    #: two things for :meth:`~.Mob.become`: whether the Mob is one morph unit or
    #: several, and whether a descendant may be published to the Scene in its
    #: own right (doing so under an aggregator draws it twice, and draws
    #: geometry the aggregator deliberately omits, such as a Polyhedron's
    #: vertex-and-edge graph).
    draws_descendants = False

    def _morph_soup_parts(self) -> list:
        """The Mobs an aggregate's PN conversion should convert and concatenate.

        Only meaningful for a Mob whose ``_morph_family`` is ``"aggregate"``.
        The default -- every descendant that answers ``get_render_primitives``
        -- is what ``Arrow3D`` and the point-cloud family draw, so neither has
        to override it.
        """
        return [
            descendant
            for descendant in self.get_descendants(include_self=False)
            if hasattr(descendant, "get_render_primitives")
        ]

    def owned_subtrees(self) -> list:
        """The child subtrees this Mob built for itself, when it aggregates.

        Only consulted when :attr:`draws_descendants` is set, and it narrows
        that claim: a Polyhedron speaks for the faces it draws and the
        vertex-and-edge graph it deliberately does not, but not for a child a
        user hung on it afterwards. Without the distinction, a morph into a
        Polyhedron carrying user geometry withheld that geometry from the Scene
        and it vanished. Returning an empty list means "everything below me".
        """
        return []

    #: Whether this Mob's triangles form a CLOSED shell -- every camera ray
    #: that enters the geometry crosses a second time on its way out. ``False``
    #: (the default) leaves ``opacity`` compositing once per crossing, which is
    #: right for anything open or unprovable: a 2-D shape, an uncapped
    #: :class:`~algan.mobs.shapes_3d.Cone`, a partial sphere, user polyhedron
    #: geometry whose closedness cannot be proven.
    #:
    #: On a closed shell, one attenuation of what is behind it IS the documented
    #: meaning of ``Mob.opacity`` -- rendering at opacity ``a`` must give
    #: ``a * (the Mob rendered opaque) + (1 - a) * backdrop`` -- so the
    #: renderer caps the shell's total coverage per pixel instead of letting
    #: both shells composite (the far sheet would otherwise deliver the extra
    #: ``a * (1 - a)`` of coverage painted with the interior's own shading).
    #: The built-in solids declare it; see
    #: ``tests/unit_tests/test_closed_shell_declaration.py`` for the proof that
    #: each declaration matches the geometry. Like ``two_sided``, set it before
    #: the Mob is spawned: the render primitive reads it once.
    #:
    #: Known limit: the rule reaches PRIMARY visibility only. A REFLECTION of a
    #: half-transparent solid -- its image in a mirror -- still composites both
    #: shells and so reads more opaque than the authored value, because the
    #: bounce loop that shades reflections carries no surface identity. The same
    #: is true of any render at ``samples_per_pixel > 1``, which routes to the
    #: Monte Carlo tracer instead.
    closed_shell = _GeometryDeclaration("closed_shell", False)

    #: Whether this Mob's geometry blocks light on its way from a light source
    #: to another surface -- whether it casts a shadow. ``True`` (the default)
    #: is what every Mob did before the flag existed. ``False`` makes the
    #: geometry invisible to shadow rays ONLY: it still renders to the camera,
    #: to reflections and to refraction exactly as it would have, and it still
    #: RECEIVES shadows unless :attr:`receives_shadows` says otherwise.
    #:
    #: This is the per-Mob half of ``SETTINGS.raytracing.shadows``, which
    #: remains the switch for the feature as a whole -- with shadows off
    #: globally, neither flag does anything. Use it where a shadow is
    #: physically implied but pedagogically in the way: a label plate lying on
    #: the scene's floor, a wireframe cage around the object being explained, an
    #: annotation arrow whose shadow reads as a second arrow.
    #:
    #: Like ``two_sided``, set it before the Mob is spawned -- the render
    #: primitive reads it once -- and note that it is a plain attribute, not an
    #: animatable one: it cannot change over the course of a render.
    casts_shadows = _GeometryDeclaration("casts_shadows", True)

    #: Whether this Mob's surfaces are darkened by shadows cast onto them.
    #: ``True`` (the default) is what every Mob did before the flag existed.
    #: ``False`` shades the Mob as though every light reached it unobstructed,
    #: which is strictly cheaper than the default: no shadow ray is traced for
    #: its fragments at all.
    #:
    #: It does not change what the Mob does to OTHER surfaces -- a Mob that
    #: receives no shadow still casts one unless :attr:`casts_shadows` says
    #: otherwise. Use it to keep a surface legible where a correct shadow would
    #: not be: a caption laid on a shadowed floor, a color key or legend that
    #: has to stay readable wherever it is placed.
    #:
    #: Set it before the Mob is spawned, and like ``casts_shadows`` it is a
    #: plain attribute rather than an animatable one.
    #:
    #: Two kinds of Mob ignore it, both because they were never shadowed to
    #: begin with: 2-D geometry (a shape, ``Text``) renders unlit, and so does
    #: anything with
    #: :meth:`~algan.animatable_base.mob_materials.MobMaterialsMixin.set_shader`
    #: ``None``. A Mob carrying a custom fragment pipeline
    #: (:meth:`~algan.animatable_base.mob_materials.MobMaterialsMixin.set_fragment_shader`)
    #: also ignores it, because the slot this rides in the material block
    #: belongs to that pipeline's own parameters -- the same reason a custom
    #: pipeline is never asked about ``two_sided``. ``casts_shadows`` has none
    #: of these exceptions: all three still cast.
    receives_shadows = _GeometryDeclaration("receives_shadows", True)

    #: Whether this Mob's refracting surfaces focus light into caustics when
    #: the path tracer renders them with shadow caustics on
    #: (``SETTINGS.raytracing.experimental.pt_caustics``). ``True`` (the
    #: default) makes every smooth refracting triangle of the Mob a caustic
    #: caster -- a glass solid, a water surface, a lens. ``False`` keeps its
    #: glass as it was before caustics existed: shadow rays pass through it
    #: tinted but unbent, which is cheaper and is what to choose for glass
    #: whose caustic is not the point of the scene (a window, a display case).
    #:
    #: Only refraction matters here, so a Mob whose material neither
    #: transmits nor has an index of refraction other than 1 is unaffected
    #: either way, as is everything when ``pt_caustics`` is off. A Mob that
    #: casts no shadow (:attr:`casts_shadows` ``False``) casts no caustic
    #: either: the light it would bend never sees it.
    #:
    #: Resolved against the Mob's ancestors like :attr:`casts_shadows` -- an
    #: opt-out anywhere above applies -- so ``group.casts_caustics = False``
    #: covers a whole group. Set it before the Mob is spawned; it is a plain
    #: attribute, not an animatable one.
    casts_caustics = _GeometryDeclaration("casts_caustics", True)

    def __init_subclass__(cls, **kwargs):
        # A subclass declares its own default in its body (``two_sided =
        # False`` on the built-in solids), which as a plain class attribute
        # would hide the descriptor above it and with it the after-spawn
        # check. It becomes a descriptor with that default instead.
        super().__init_subclass__(**kwargs)
        for name in _GEOMETRY_DECLARATIONS:
            value = cls.__dict__.get(name)
            if isinstance(value, bool):
                setattr(cls, name, _GeometryDeclaration(name, value))
        # The __init__ a construction of this class enters first records what
        # construction set, so the render-time lint can tell a script's later
        # assignment from it. That is the class's own __init__, or one
        # inherited from a mixin that is not a Mob: wrapping only Mob's would
        # take the record before that mixin's __init__ finished.
        init = cls.__dict__.get("__init__") or cls.__init__
        if not getattr(init, "_records_ctor_names", False):
            cls.__init__ = _record_construction_names(init)

    # Backing store for :attr:`pass_index`; ``None`` until a value is set.
    _pass_index = None

    @property
    def pass_index(self) -> int | None:
        """The number this Mob is written as in an object-index render pass.

        An object-index pass is an extra per-pixel output that says which
        object each pixel shows, for masking and compositing a render
        afterwards (the Cycles "object index"). Setting ``pass_index`` picks
        the number used for this Mob there, so that several Mobs can share one
        mask or one Mob can keep a stable number across scenes. ``None`` (the
        default) means not set: the Mob takes the value of its nearest ancestor
        that sets one -- so ``group.pass_index = 3`` covers the whole group --
        and a Mob with no such ancestor gets the automatic identifier of the
        object it is part of. An ordinary render ignores it.

        It takes effect on Mobs that are drawn as objects of their own and on
        their ancestors. A part of a single drawn object -- one glyph of a
        ``Text``, one face of a ``Cube``, a ``Cylinder``'s cap -- is drawn by
        that object, so a ``pass_index`` set on the part alone has no effect.

        Animation
        ---------
        Takes effect immediately and is not animated: it is a plain attribute,
        not an animatable one, and the render reads its final value for every
        frame, including the frames a ``become()`` renders through internal
        stand-ins. Applies to this Mob and to every descendant that does not
        set its own value. Through a ``become()`` the value stays with the
        object: whatever takes this Mob's place is written with it unless a
        part nearer the geometry sets its own, so the Mob ``become()`` returns
        can read back a ``pass_index`` it received this way.

        Raises
        ------
        :class:`~algan.errors.AlganConfigurationError`
            If set to anything other than ``None`` or a whole number from 1 to
            65535 inclusive (``True``/``False``, 0 and negatives are rejected).

        Examples
        --------
        Give a solid and a group of labels their own index each:

        .. code-block:: python

            from algan import *

            cube = Cube().spawn()
            cube.pass_index = 1
            labels = Group(Text("a"), Text("b")).spawn()
            labels.pass_index = 2  # both Texts are written as 2
        """
        return self._pass_index

    @pass_index.setter
    def pass_index(self, value: int | None) -> None:
        """Set the object-index number; see the getter for accepted values."""
        self._pass_index = _validate_pass_index(value)

    def _resolved_pass_index(self):
        """``(pass_index, the Mob that set it)`` for this Mob, or ``(None, None)``.

        The nearest setter wins: this Mob's own value, else the first ancestor
        that sets one in breadth-first order over ``parents`` (a DAG, so
        several parents are visited in their list order before any
        grandparent). Mirrors :meth:`_resolved_shadow_flags`: the Mob a user
        tags is very often not the one that builds the geometry.
        """
        own = getattr(self, "pass_index", None)
        if own is not None:
            return own, self
        seen = {id(self)}
        queue = deque(getattr(self, "parents", None) or ())
        while queue:
            node = queue.popleft()
            if id(node) in seen:
                continue
            seen.add(id(node))
            value = getattr(node, "pass_index", None)
            if value is not None:
                return value, node
            queue.extend(getattr(node, "parents", None) or ())
        return None, None

    #: Opaque hashable identifying the SURFACE this Mob's geometry belongs to,
    #: stamped onto the primitives it builds. Parts of one solid that carry the
    #: same key -- a ``Cylinder``'s tube and its two end discs -- merge into a
    #: single surface for the renderer, so the joint between them is an interior
    #: edge rather than a boundary two independently antialiased surfaces meet
    #: at. ``None`` (the default) leaves each part its own surface. Only
    #: consecutive parts merge; see ``primitives._mesh_ids_from_collection``.
    _mesh_key = None

    def __init__(
        self,
        location: torch.Tensor = ORIGIN,
        basis: torch.Tensor = squish(DEFAULT_BASIS),
        color: Color | None = None,
        opacity: float = 1,
        glow: float = 0,
        unlit: bool = False,
        **kwargs,
    ):
        self.register_attrs_as_animatable(
            [
                "location",
                "basis",
                "scale_coefficient",
                "color",
                "opacity",
                "glow",
            ],
            Mob,
        )
        self.singleton_batch_indexing = False
        self.exclude_from_boundary = False
        self._prevent_recursive_sets = False
        super().__init__(**kwargs)
        # Defines how attributes changes are inherited by children Mobs (e.g., additive for location, multiplicative for scale)
        self.attr_to_relations = defaultdict(lambda: (lambda x, y: y, lambda x, y: y))
        additive_relation = (lambda x, y: x + y, lambda x, y: y - x)
        self.attr_to_relations.update(
            {
                "location": additive_relation,
                "basis": (
                    lambda x, y: squish(
                        unsquish(x, -1, 3) @ unsquish(y, -1, 3), -2, -1
                    ),
                    lambda x, y: squish(
                        get_rotation_between_bases(
                            unsquish(x, -1, 3), unsquish(y, -1, 3)
                        ),
                        -2,
                        -1,
                    ),
                ),
                "scale_coefficient": (
                    lambda x, y: x * y,
                    lambda x, y: squish(
                        (
                            unsquish(y, -1, 3).norm(p=2, dim=-1, keepdim=True)
                            / unsquish(x, -1, 3).norm(p=2, dim=-1, keepdim=True)
                        ).expand(*([-1] * (x.dim())), 3),
                        -2,
                        -1,
                    ),
                ),
            }
        )

        if color is None:
            color = self.get_default_color()

        # Same funnel as the `location` property setter, so `Square(location=(1,
        # 2))` says what it wanted instead of surfacing a tensor-shape
        # RuntimeError from the first broadcast that meets it.
        self._init_default_attr("location", cast_to_direction("location", location))
        # The timeline stores a basis flattened to (*, 9), but a user writing one
        # out has a 3x3 matrix in hand and should not have to know that. Accept
        # both spellings; only the trailing two axes are inspected, so a batched
        # (*, 3, 3) is folded exactly like a lone one.
        basis = cast_to_tensor(basis)
        if basis.shape[-2:] == (3, 3):
            basis = squish(basis, -2, -1)
        self._init_default_attr("basis", basis)
        self._init_default_attr("color", color)
        self._init_default_attr(
            "opacity",
            _validate_opacity(
                cast_to_tensor(opacity), given=opacity, cast_from=opacity
            ),
        )
        self._init_default_attr(
            "glow", reject_non_finite("glow", cast_to_tensor(glow), cast_from=glow)
        )
        self.num_points_per_object = 1
        self.shader = None
        self._constructor_unlit = unlit
        if unlit:
            from algan.rendering.shaders.material_shaders import basic_material_shader

            self.set_shader(basic_material_shader)

    @property
    def _morph_kind(self):
        """Structural primitive kind used to dispatch :meth:`become`.

        The family separates genuinely different renderer primitives which may
        otherwise happen to use the same point packing.  The remaining fields
        retain the legacy same-kind contract for component and point layout.
        """
        return (
            self._morph_family,
            self.num_points_per_object,
            len(self.components),
        )

    def _rebatch_structural_attrs(self, repeat_indices, *, child=None):
        """Expand non-animatable geometry metadata alongside timeline rows.

        Subclasses whose render topology contains plain tensors override this
        hook. ``child`` identifies the component whose rows were expanded when
        the structural metadata lives on its parent (as for ``TriangleMesh``).
        """
        return self

    def _reorder_structural_attrs(self, permutation, *, child=None):
        """Reorder plain geometry metadata with an object-batch permutation."""
        return self

    #: Plain (non-animatable) attributes a morph endpoint must take from its
    #: target. Each one changes what the renderer draws and none of them lives
    #: on the timeline, so the same-kind path -- which copies the intersection
    #: of the two Mobs' ``animatable_attrs`` -- carried none of them: a morph
    #: ended with the target's geometry wearing the source's shading and
    #: sidedness. Subclasses extend the tuple rather than overriding the method.
    #:
    #: ``pass_index`` is deliberately absent: it names the Mob in an
    #: object-index pass rather than describing what it draws, and the Mob that
    #: ``become``\s something is still the Mob the author tagged -- adopting the
    #: target's value (usually ``None``) would silently drop the tag.
    _MORPH_ADOPTED_ATTRS = (
        "shader",
        "two_sided",
        "closed_shell",
        "casts_shadows",
        "receives_shadows",
        "casts_caustics",
    )

    def _adopt_structural_attrs(self, target):
        """Take target-side plain geometry metadata at a morph endpoint.

        Assigned through the normal setter, which is how construction sets each
        of these: bypassing it with ``object.__setattr__`` would shadow rather
        than set anything that turns out to be a property, and the morph would
        pass an attribute check while rendering unchanged.
        """
        for attr in self._MORPH_ADOPTED_ATTRS:
            if hasattr(target, attr):
                setattr(self, attr, getattr(target, attr))
        return self

    def _stand_for_morph_target(self, target, counterparts):
        """Take over what else ``target`` knew about itself, once this Mob has
        become it. ``counterparts`` maps the ``id()`` of each non-component child
        of ``target`` to the child of this Mob that became it.
        """

    #: The adopted attributes a morph cannot *travel* through, as opposed to
    #: merely land on. Adopting one at the end of a recorded morph is not a
    #: change at the end of the morph: the whole timeline is recorded before
    #: anything renders, so the renderer reads the final value on every frame
    #: of the mob's life. Where that flips a region of the shape on or off,
    #: the morph's first frame shows the endpoint's version of it -- which is
    #: how a filled Circle became an outline the instant its morph began. A
    #: pair that crosses one of these cross-fades instead (see
    #: ``MobMorphMixin._dispatch_become``), and the assignment prefers not to
    #: make such a pair in the first place
    #: (``MobMorphMixin._primitive_compatibility_rank``). Subclasses extend the
    #: tuple; every entry must also be in ``_MORPH_ADOPTED_ATTRS``.
    _MORPH_UNTRAVELLABLE_ATTRS = ()

    def _morph_structural_break(self, target) -> bool:
        """Whether morphing into ``target`` crosses an untravellable attribute.

        Compared only where both sides have the attribute, so a cross-family
        pair -- which converts through the PN medium and never reads these --
        answers False.
        """
        for attr in self._MORPH_UNTRAVELLABLE_ATTRS:
            if not hasattr(target, attr) or not hasattr(self, attr):
                continue
            if bool(getattr(self, attr)) != bool(getattr(target, attr)):
                return True
        return False

    def _resolved_shadow_flags(self):
        """``(casts_shadows, receives_shadows)`` for this Mob, resolved against
        its ancestors: an opt-out anywhere above it applies to it.

        The Mob a user sets the flag on is very often not the Mob that builds
        the geometry. A :class:`~algan.mobs.shapes_3d.Cube` is a
        :class:`~algan.mobs.shapes_3d.Polyhedron` whose FACES carry the
        triangles, a ``Group`` holds whatever was put in it, and a ``Text``
        holds its glyphs -- so reading ``self.casts_shadows`` at the point the
        primitive is built would silently ignore ``cube.casts_shadows = False``,
        which is the obvious thing for a user to write. (It did: the flag
        reached the primitive as its default and the render was unchanged.)
        Walking up instead makes ``group.casts_shadows = False`` mean what it
        looks like, for a whole subtree, and lets a Mob that aggregates say it
        once rather than each aggregate propagating by hand the way
        ``two_sided`` does.

        The hierarchy is a DAG (``parents`` is a list), so this walks every
        ancestor and stops as soon as both flags are already False. Read at
        primitive-build time, which is why the flags must be set before the Mob
        is spawned.
        """
        casts = bool(getattr(self, "casts_shadows", True))
        receives = bool(getattr(self, "receives_shadows", True))
        seen = {id(self)}
        stack = list(getattr(self, "parents", None) or ())
        while stack and (casts or receives):
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            casts = casts and bool(getattr(node, "casts_shadows", True))
            receives = receives and bool(getattr(node, "receives_shadows", True))
            stack.extend(getattr(node, "parents", None) or ())
        return casts, receives

    def _resolved_caustic_flag(self):
        """:attr:`casts_caustics` for this Mob, resolved against its ancestors
        the way :meth:`_resolved_shadow_flags` resolves the shadow flags: an
        opt-out anywhere above it applies to it.
        """
        casts = bool(getattr(self, "casts_caustics", True))
        seen = {id(self)}
        stack = list(getattr(self, "parents", None) or ())
        while stack and casts:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            casts = bool(getattr(node, "casts_caustics", True))
            stack.extend(getattr(node, "parents", None) or ())
        return casts

    def __getattr__(self, name):
        # Reached only after normal lookup has already failed, so this costs
        # nothing on the working path and only words the error on the failing
        # one. Manim's own compatibility Mobs override this to delegate to
        # their backing object, which is why the hint lives on the base class.
        # A ``set_<attr>``/``get_<attr>`` not yet built lands here first
        # (Animatable._generated_accessor).
        accessor = self._generated_accessor(name)
        if accessor is not None:
            return accessor
        hint = _MANIM_METHOD_HINTS.get(name)
        if hint is None:
            message = f"{self._describe()} has no attribute {name!r}"
            if name.startswith("_"):
                raise AttributeError(message)
            raise _MissingMobAttribute(message, type(self), name)
        raise AttributeError(
            f"{self._describe()} has no attribute {name!r}. "
            f"That is Manim's name for it; in Algan use {hint}. "
            f"See the Manim migration guide for the full table."
        )

    def _init_default_attr(self, attr, value):
        """Allocate ``attr``'s attribute-timeline buffer directly to ``value``
        during construction, bypassing the get/change/apply machinery of the
        normal property setter. Valid for a fresh mob (no children yet, not
        spawned, buffer not yet allocated) whose setter would only establish
        the initial value -- the state inside :meth:`__init__`. Falls back to
        the full setter if any precondition does not hold.
        """
        value = _coerce_if_color(attr, value)
        tm = self.scene.timeline_manager
        tl = tm.attr_to_timeline.get(attr)
        if self.children or (tl is not None and self.id in tl.mob_id_to_inds):
            setattr(self, attr, value)
            return self
        tm.add_mob_attr(self, attr, cast_to_tensor(value))
        return self

    def _init_cloned_attr(self, attr, value) -> bool:
        """Store a copied attribute without the setter, where they come to the same.

        A clone has no rows, children or lifespan yet when its attributes are
        copied, so a setter seeds the rows with ``value``, works out the change
        from ``value`` to ``value``, and applies it. For a ``basis`` that is an
        inverse and two products, whose rounding also left the copy a few parts
        in ten million off its source. It was three quarters of what a clone
        cost. A setter that does anything more -- derived attributes, and
        classes that override how an attribute is written -- still runs.
        """
        if (
            _opt_disabled("clonedattrs")
            or not isinstance(value, torch.Tensor)
            or value.dim() != 3
            or value.shape[0] != 1
            or self._children
            or type(self).set_animated_attribute is not Mob.set_animated_attribute
        ):
            return False
        setter = getattr(inspect.getattr_static(type(self), attr, None), "fset", None)
        if setter is None or not (
            setter in (Mob.location.fset, Mob.basis.fset)
            or getattr(setter, "_forwards_to_set_animated_attribute", False)
        ):
            return False
        timeline = self.scene.timeline_manager
        rows = timeline.attr_to_timeline.get(attr)
        if rows is not None and self.id in rows.mob_id_to_inds:
            return False
        timeline.add_mob_attr(self, attr, value.as_subclass(torch.Tensor))
        return True

    def _expand_batch_if_necessary(self, value: torch.Tensor) -> torch.Tensor:
        """Internal helper to expand a tensor's batch dimension if it's a singleton
        and the parent has a larger batch size.
        """
        if value.shape[-2] == 1 and self.parent_batch_sizes is not None:
            return value.expand(
                *([-1 for _ in range(value.dim() - 2)]),
                len(self.parent_batch_sizes),
                -1,
            ).contiguous()
        return value

    def _distribute_over_packed_subtree(self, key, value, current_value, unowned=None):
        """Spread a per-member value across the rows of a packed subtree.

        A packed Mob carries one row per logical member, but its components
        carry a whole block of rows for each of them -- a surface's vertex
        grid, a circuit's control points. A recursive write covers the entire
        subtree in one tensor, so a value expressed per member has to be spread
        over those blocks first. ``parent_batch_sizes`` is the map, recording
        how many of a descendant's rows belong to each of its parent's, which
        is what it has always been documented to be for.

        Without this, ``pack.move(UP)`` raises: the change carries one row per
        member and the subtree read carries every row of every component.

        The subtree is addressed in **buffer** order, not descendant order --
        :meth:`RowRanges.from_runs` sorts and coalesces the runs -- so the
        per-member values are gathered into that order rather than simply
        concatenated. Getting this wrong is silent: the rows still line up in
        count, and every member reads a neighbour's value.

        Returns ``value`` unchanged whenever it is already broadcastable or the
        subtree cannot be covered exactly, so an unbatched Mob -- and any shape
        this cannot describe -- behaves exactly as it did before.

        ``unowned``, when given, rescues a value the subtree cannot be covered
        with exactly: rows no single member owns take their row of ``unowned``
        instead. A packed circuit's control points keep **one** color row for
        all of its members, so without it reading a Text's per-glyph colors
        and writing them back raised. Pass the current value for a value, so
        those rows keep what they have; a change has no such rescue here (see
        :meth:`_spread_change_over_packed_rows`).
        """
        members = value.shape[-2]
        total = current_value.shape[-2]
        if members == 1 or members == total:
            return value
        owners = self._member_owner_index(key, members, total)
        if owners is not None:
            return value.index_select(-2, owners.to(value.device))
        if unowned is None:
            return value
        owners = self._member_owner_index(key, members, total, partial=True)
        # No owned row at all means ``value`` is not one row per member of this
        # Mob, so it is left to fail as the shape error it is.
        if owners is None or not bool((owners >= 0).any()):
            return value
        owners = owners.to(value.device)
        gathered = value.index_select(-2, owners.clamp(min=0))
        known = (owners >= 0).reshape((1,) * (gathered.dim() - 2) + (total, 1))
        return torch.where(known, gathered, unowned)

    def _member_owner_index(self, key, members, total, partial=False):
        """Map each buffered row of ``key`` over this Mob's packed subtree to
        the member that owns it, in buffer order.

        Returns a 1-D index tensor of length ``total``, or ``None`` when the
        subtree cannot be described exactly -- an attribute with no timeline, a
        descendant missing rows, a ragged ``parent_batch_sizes`` block. With
        ``partial=True`` an individual inconsistency no longer aborts the whole
        map: that descendant's rows come back owned by nobody (``-1``), which
        lets callers leave just those rows alone instead of giving up on the
        write. See :meth:`_distribute_over_packed_subtree`.

        A Mob attached to the pack as a whole -- the label of a dot that three
        glyphs became -- is no member's part, and follows the leading one: the
        first, or after a morph the first that is not padding.
        """
        timeline = self.scene.timeline_manager.attr_to_timeline.get(key)
        if timeline is None or self.id not in timeline.mob_id_to_inds:
            return None
        subtree = self.get_descendants(include_self=True)
        # Each block map names rows of the immediate parent. Compose it down
        # the hierarchy: a cylinder pack has two caps per member, then a grid
        # per cap, so its grandchildren have 2 * members blocks.
        root_rows = attr_ranges_for_mob(timeline, self).tensor()
        member_owners = {id(self): torch.arange(members, device=root_rows.device)}
        attached = set()
        for parent in subtree:
            parent_owners = member_owners.get(id(parent))
            for child in parent.children:
                sizes = child.parent_batch_sizes
                if id(parent) in attached or (
                    parent_owners is not None
                    and (sizes is None or sizes.numel() != parent_owners.numel())
                    and not any(child is part for part in parent.components)
                ):
                    attached.add(id(child))
                    continue
                member_owners[id(child)] = (
                    parent_owners.repeat_interleave(sizes.to(parent_owners.device))
                    if parent_owners is not None
                    and sizes is not None
                    and sizes.numel() == parent_owners.numel()
                    else None
                )
        descendants = [
            mob
            for mob in subtree
            if mob is self or key not in getattr(mob, "_excluded_from_parent_attrs", ())
        ]
        rows, owners = [], []
        for mob in descendants:
            if mob.id not in timeline.mob_id_to_inds:
                if partial:
                    continue
                return None
            mob_rows = attr_ranges_for_mob(timeline, mob).tensor()
            if id(mob) in attached:
                lead = (self.__dict__.get("_morph_members") or (0,))[0]
                owner = torch.full(
                    (mob_rows.numel(),),
                    lead if lead < members else 0,
                    dtype=torch.long,
                    device=mob_rows.device,
                )
            else:
                owner = member_owners.get(id(mob))
            if owner is None or mob_rows.numel() != owner.numel():
                if not partial:
                    return None
                owner = torch.full(
                    (mob_rows.numel(),),
                    -1,
                    dtype=torch.long,
                    device=mob_rows.device,
                )
            rows.append(mob_rows)
            owners.append(owner)
        rows = torch.cat(rows)
        if rows.numel() != total:
            return None
        return torch.cat(owners)[torch.argsort(rows)]

    def _spread_change_over_packed_rows(self, key, change, current_value, neutral):
        """Spread a per-member change across a packed subtree's own rows,
        leaving rows that belong to no single member untouched.

        The exact-cover variant (:meth:`_distribute_over_packed_subtree`) is
        right for values that exist once per point -- a location row for every
        vertex. Rows of attributes a pack does not replicate per point cannot
        be covered that way: a packed circuit's control points share **one**
        basis row across all of its members, and no single member's change may
        claim it. Those rows receive ``neutral`` (the identity element of the
        change's composition) instead, so the write stays well-defined rather
        than aborting the whole transform.
        """
        members = change.shape[-2]
        total = current_value.shape[-2]
        if members == 1 or members == total:
            return change
        owners = self._member_owner_index(key, members, total, partial=True)
        if owners is None:
            return change
        gathered_change = change.index_select(-2, owners.clamp(min=0).to(change.device))
        # Every owner's neutral block is the same identity element, so rows
        # with no owner can take their gathered neighbour's neutral freely.
        gathered_neutral = neutral.index_select(
            -2, owners.clamp(min=0).to(neutral.device)
        )
        known = (owners >= 0).to(change.device)
        # A (..., total, 1) mask keeps this correct for any batch rank.
        known = known.reshape((1,) * (change.dim() - 2) + (total, 1)).expand(
            *change.shape[:-2], total, 1
        )
        return torch.where(known, gathered_change, gathered_neutral)

    @animated_function(
        animated_args={"interpolation": 0.0},
        unique_args=["key", "recursive", "relative"],
    )
    def _apply_absolute_change_two(
        self,
        key: str,
        change1: any,
        change2: any = None,
        interpolation: float = 1.0,
        recursive: bool = True,
        relative: bool = False,
    ):
        """Animate an attribute out to one value and then on to another.

        A two-stage keyframe animation: the attribute moves from its current
        value to ``change1`` over the first half of the animation, then from
        ``change1`` to ``change2`` over the second half. This is the machinery
        behind :meth:`~.Mob.pulse_color`, and is the way to build any
        there-and-back effect on an arbitrary attribute.

        Animation
        ---------
        Recorded as an animation spanning the current context's runtime
        (1 second by default), with the turning point at the halfway mark.
        Applies to descendants unless ``recursive`` is False.

        Parameters
        ----------
        key
            Name of the animatable attribute to drive, e.g. ``"location"``,
            ``"color"``, ``"opacity"``.
        change1
            Value to animate out to, reached at the halfway point.
        change2
            Value to animate on to by the end. Defaults to ``None``, meaning each
            affected part returns to its own pre-animation value -- the right
            choice for a pulse on a composite Mob, where one shared target value
            would flatten per-descendant attributes.
        interpolation
            Animation progress, filled in per frame by the animation system.
            Defaults to ``1.0``; you do not normally pass this yourself.
        recursive
            Whether to drive the attribute on descendants too. Defaults to True.
        relative
            Whether ``change1`` and ``change2`` are multipliers of each part's
            current value rather than absolute targets, e.g. a scale pulse to
            ``1.2`` times current size. Defaults to False.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.
        """
        # The allocation default seeds attribute rows for mobs that never had
        # this attribute set; it only sizes row allocation, the interpolation
        # below uses the un-expanded changes so they broadcast against however
        # many rows the (recursive) union covers. In the non-recursive case the
        # caller may be a record-time batched mob (animate_lagged_by_location's
        # per-element waves) whose row count is its location row count — a
        # singleton default would allocate one shared row and the batched
        # per-element write would no longer fit.
        default = (
            change1
            if (not relative and change1 is not None)
            else cast_to_tensor(getattr(self, key))
        )
        default = cast_to_tensor(default)
        if not recursive and default.shape[-2] == 1:
            default = default.expand(
                *([-1] * (default.dim() - 2)), self.location.shape[-2], -1
            )
        current_value = self.get_animated_attribute(
            key,
            include_descendants=recursive,
            default=default,
            # Read uncopied: every use below is out of place, and the write at
            # the end lands only after the last of them. A replay re-reads
            # these rows on every frame batch, so the copy was paid each time.
            copy=_opt_disabled_replay_bodies(),
        )

        # A pack's changes arrive one row per member; the union above covers
        # every row of every component. See _distribute_over_packed_subtree.
        def spread(change):
            if not torch.is_tensor(change) or change.shape[-2] == 1:
                return change
            return self._distribute_over_packed_subtree(key, change, current_value)

        if recursive:
            change1 = spread(change1)
            change2 = spread(change2)
        if key == "color" and not relative:
            change1 = self._keep_explicit_alpha(change1, current_value, recursive)
            if change2 is not None:
                change2 = self._keep_explicit_alpha(change2, current_value, recursive)
        if relative:
            change1 = current_value * cast_to_tensor(change1)
            change2 = (
                current_value
                if change2 is None
                else current_value * cast_to_tensor(change2)
            )
        elif change2 is None:
            change2 = current_value
        interpolation = (
            cast_to_tensor(interpolation) * 2
        )  # Double interpolation for 2-stage animation

        # Calculate the interpolated value based on the two changes
        # m is a mask for when interpolation goes beyond 1.0
        mask_interp_gt_1 = (interpolation > 1).float()
        interpolated_value = (
            current_value * (1 - interpolation) + interpolation * change1
        ) * (1 - mask_interp_gt_1) + mask_interp_gt_1 * (
            change1 * (2 - interpolation) + (interpolation - 1) * change2
        )

        self._setattr_and_record_modification(
            key, interpolated_value, include_descendants=recursive
        )
        return self

    def set_opacity_via_color(self, opacity: float | torch.Tensor) -> Mob:
        """Fade the Mob by writing opacity into its color rather than its opacity.

        Each descendant's own color gets the given alpha, which fades parts that
        carry their own colors without a parent-level opacity write flattening
        them. Prefer setting
        :attr:`~algan.animatable_base.mob.Mob.opacity` for ordinary fades; this
        exists for composites where per-part color must be preserved.

        Animation
        ---------
        Recorded as an animation. All descendants fade together inside a
        :class:`~.Sync`, over the current context's runtime (1 second by
        default).

        Parameters
        ----------
        opacity
            Target alpha, ``0`` for fully transparent to ``1`` for fully opaque.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.
        """
        with (
            _writing_alpha(self.scene),
            Sync(animation_manager=self.animation_manager),
        ):
            for d in self.get_descendants():
                d.set_non_recursive(color=d.color.set_opacity(opacity))
        return self

    def pulse_color(
        self,
        color: torch.Tensor = None,
        opacity: bool = None,
        recursive=True,
        new_color=None,
    ) -> Mob:
        """Flash the Mob a different color and let it settle back.

        A two-stage animation: the color travels out to ``color`` by the halfway
        point and back to ``new_color`` by the end. Good for drawing the eye to
        one part of a diagram without leaving it recolored.

        Alpha set through ``fill_opacity`` or ``stroke_opacity`` is preserved,
        as it is by an ordinary ``color`` assignment. A color carrying an alpha
        below 1 still changes it.

        Animation
        ---------
        Recorded as an animation over the current context's runtime (1 second by
        default), with the peak of the pulse at the halfway mark. Color and
        opacity pulses run together inside a :class:`~.Sync`.

        Parameters
        ----------
        color
            Color to pulse to. Defaults to ``None``, which pulses only the
            opacity (so pass at least one of ``color`` and ``opacity``).
        opacity
            Alpha to hold for both stages of the pulse, ``0`` to ``1``. Defaults
            to ``None``, leaving opacity alone.
        recursive
            Whether descendants pulse too. Defaults to True.
        new_color
            Color to end on. Defaults to ``None``, meaning every affected part
            returns to its own current color.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.

        See Also
        --------
        :meth:`~.Mob.wave_color` : Run the same pulse across the Mob as a travelling wave.
        """
        # Parsed as an assigned color is, and before anything is recorded: the
        # pulse writes these straight into the color rows, so only a 5-channel
        # Color used to survive -- a hex int was taken for every channel.
        color = to_color(color)
        new_color = to_color(new_color)
        with Sync(animation_manager=self.animation_manager):
            if color is not None:
                # new_color=None restores each part to its own current color
                # (resolved inside _apply_absolute_change_two). Passing
                # ``self.color`` here instead would broadcast the parent's own
                # color over all descendants — for a composite whose parent Mob
                # never had its color set (Groups, NeuralNetMLP, ...) that is
                # the default BLACK, leaving the whole mob blackened after the
                # pulse. [1,1,D] tensors broadcast against however many
                # attribute rows the (recursive) write covers.
                new_color = None if new_color is None else cast_to_tensor(new_color)
                self._apply_absolute_change_two(
                    "color", cast_to_tensor(color), new_color, recursive=recursive
                )
            if opacity is not None:
                o = cast_to_tensor(opacity)
                self._apply_absolute_change_two("opacity", o, o, recursive=recursive)
        return self

    def wave_color(
        self,
        color: torch.Tensor = None,
        wave_length: float = 2,
        reverse: bool = False,
        direction: torch.Tensor | None = None,
        lag_duration=1,
        samples_per_wave: int | None = 12,
        refine_resolution: bool = True,
        restore_resolution: bool = True,
        **kwargs,
    ) -> Mob:
        """Send a color pulse travelling across the Mob.

        Every renderable part of the Mob pulses, but each one starts a little
        later than the part behind it, so the color sweeps across the shape
        instead of flashing all at once. Parts are ordered by their position
        along ``direction``.

        The color is carried by the Mob's vertices, so a Mob sampled more
        coarsely than the wave is wide would show the pulse as a few flat facets
        -- a :class:`~algan.mobs.surfaces.surface.Surface` shaped like a flat
        sheet has vertices only at its corners, and a filled
        :class:`~algan.mobs.bezier_circuit.BezierCircuitCubic` has a single
        color sample by default. Such Mobs are re-sampled finely enough to draw
        the wave and, by default, dropped back to their original resolution once
        the block containing the wave is over; see ``samples_per_wave`` and
        ``restore_resolution``.

        Animation
        ---------
        Recorded as an animation. The total runtime is ``lag_duration`` plus one
        part's pulse, so it is set by these parameters rather than by the current
        context's runtime. Re-sampling a part is a topology change, so it splits
        that Mob's history the way
        :meth:`~algan.animatable_base.mob.Mob.detach_history` does, at the start
        of the wave and, when ``restore_resolution`` is True, again when the
        enclosing block ends. The split is invisible, but it is why the
        resolution only drops back at the end of the block rather than at the
        end of the wave.

        Parameters
        ----------
        color
            Color for the wave to pulse to. Defaults to ``None``, which pulses
            only opacity (pass one through ``**kwargs``).
        wave_length
            How spread out the wave is: each part's own pulse lasts
            ``wave_length / lag_duration`` seconds, so smaller values give a
            tighter, more sharply defined band. Defaults to ``2``.
        reverse
            Whether the wave travels the opposite way along ``direction``.
            Defaults to False.
        direction
            Direction the wave travels, shape ``(*, 3)``. Defaults to ``None``,
            meaning the Mob's own upward direction (bottom to top), or its first
            member's if it is a pack of several.
        lag_duration
            Seconds between the first part starting its pulse and the last one
            starting theirs. Defaults to ``1``.
        samples_per_wave
            How many color samples to fit across the width of the travelling
            band. Parts already sampled at least this finely along ``direction``
            are left alone; coarser ones are temporarily refined. Defaults to
            ``12`` -- a pulse is two straight ramps, which color interpolation
            reproduces exactly, so this only has to round off the peak between
            them and raising it buys geometry rather than smoothness. Pass
            ``None`` to leave every part's resolution exactly as it is.
        refine_resolution
            Whether parts sampled too coarsely to show the wave may be refined
            at all. Defaults to True. False leaves every part exactly as
            authored, however coarse -- the explicit form of
            ``samples_per_wave=None``. Worth setting for small on-screen mobs:
            the refinement is judged in world units relative to the mob's own
            extent, never in pixels, so a mob a few dozen pixels wide is refined
            as heavily as a full-screen one.
        restore_resolution
            Whether refined color grids return to their original resolution
            when the enclosing animation block ends. Defaults to True. Set to
            False when a newly spawned object must retain one stable topology
            throughout and after its materialization wave.
        **kwargs
            Passed to :meth:`~.Mob.pulse_color` for each part -- notably
            ``opacity`` and ``new_color``. Either may also be a callable
            receiving the primitive part being pulsed; this lets a composite
            settle to each part's own target color or opacity after one shared
            wave.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.
        """
        direction = (
            # A pack has an up direction per member, and one wave crosses them
            # all: it travels along the first one's.
            self.get_up_direction()[..., :1, :]
            if direction is None
            else cast_to_direction("direction", direction)
        )
        direction = direction * (-1 if reverse else 1)
        # What each part's pulse actually writes, which decides whether a finer
        # sampling can show the wave at all (see pulse_color).
        pulsed_attrs = frozenset(
            name
            for name, value in (("color", color), ("opacity", kwargs.get("opacity")))
            if value is not None
        )
        restores = (
            self._refine_parts_for_color_wave(
                direction, wave_length, lag_duration, samples_per_wave, pulsed_attrs
            )
            if refine_resolution
            else []
        )
        with AnimationContext(
            runtime_per_part=wave_length / lag_duration,
            animation_manager=self.animation_manager,
        ) as wave_context:
            primitive_mobs = self._wave_pulsed_parts()
            kwargs["recursive"] = False

            def pulse_part(part):
                part_kwargs = kwargs
                for name in ("new_color", "opacity"):
                    value = kwargs.get(name)
                    if callable(value):
                        part_kwargs = {**part_kwargs, name: value(part)}
                part.pulse_color(color, **part_kwargs)

            animate_lagged_by_location(
                primitive_mobs,
                pulse_part,
                direction,
                lag_duration=lag_duration,
            )
        if restores and restore_resolution:
            self._schedule_wave_resolution_restore(restores, wave_context)
        return self

    def _wave_pulsed_parts(self):
        """Internal: the parts :meth:`~.Mob.wave_color` pulses one color each.

        Only primitive parts, so the wave animates on individual rendering
        elements rather than on the containers holding them.
        """
        return [
            _
            for _ in self.get_descendants()
            if (_.is_primitive and not _.ignore_wave_animations)
        ]

    def _refine_parts_for_color_wave(
        self, direction, wave_length, lag_duration, samples_per_wave, pulsed_attrs
    ):
        """Internal: raise the sampling of any part too coarse to draw the wave.

        The pulse a part plays starts ``t * lag_duration`` seconds in, where
        ``t`` is its position along ``direction`` normalized over every pulsed
        part, and lasts ``wave_length / lag_duration`` seconds. So at any instant
        the band of parts mid-pulse spans ``wave_length / lag_duration ** 2`` of
        that normalized range: divide by ``samples_per_wave`` and we have the
        largest gap between neighbouring samples that still renders the band
        smoothly.

        Returns
        -------
        list
            Callables restoring each refined Mob's original resolution, in the
            order they were refined.
        """
        if (
            samples_per_wave is None
            or samples_per_wave <= 0
            or lag_duration <= 0
            or not pulsed_attrs
        ):
            return []
        if not self.animation_manager.context.record_funcs:
            # Nothing is being animated (an Off block, say), so there is no wave
            # to draw and no reason to pay for the geometry.
            return []
        pulsed = self._wave_pulsed_parts()
        if not pulsed:
            return []
        projections = torch.cat(
            [dot_product(direction, _.location, dim=-1).reshape(-1) for _ in pulsed], -1
        )
        band = (projections.amax() - projections.amin()).item() * (
            wave_length / lag_duration**2
        )
        if not band > 0:
            return []
        max_spacing = band / samples_per_wave

        def guarded(mob, restore):
            # Restoring re-spawns the Mob at the split it records (see
            # detach_history), so a Mob that despawns during the wave keeps the
            # refined rows it is no longer showing rather than being resurrected
            # by its own clean-up.
            def guarded_restore():
                if not mob.is_despawned():
                    restore()

            return guarded_restore

        restores = []
        for mob in list(self.get_descendants()):
            if mob.is_despawned():
                continue
            restore = mob._refine_sampling_for_color_wave(
                direction, max_spacing, pulsed_attrs
            )
            if restore is not None:
                restores.append(guarded(mob, restore))
        return restores

    def _refine_sampling_for_color_wave(self, direction, max_spacing, pulsed_attrs):
        """Internal: temporarily re-sample this Mob to render a color wave.

        Does nothing by default. Mobs that can rebuild themselves at a different
        resolution -- :class:`~algan.mobs.surfaces.surface.Surface` from its
        ``coord_function``, :class:`~algan.mobs.bezier_circuit.BezierCircuitCubic`
        from its texture grid -- override this.

        Parameters
        ----------
        direction
            Direction the wave travels, shape ``(*, 3)``. Not normalized:
            distances are measured by projecting onto it, exactly as the wave's
            own lag is.
        max_spacing
            Largest projected gap between neighbouring color samples that still
            draws the wave smoothly, in the units ``direction`` projects to.
        pulsed_attrs
            Names of the attributes the wave writes on each part -- ``"color"``,
            ``"opacity"``, or both. A Mob that stores one of them per sample and
            the other per object refines only for the former.

        Returns
        -------
        callable or None
            A zero-argument callable restoring the original resolution, or None
            if this Mob was left as it is.
        """
        return None

    def _schedule_wave_resolution_restore(self, restores, wave_context):
        """Internal: put a refined Mob back to its own resolution after the wave.

        Restoring is a topology change, so it goes through
        :meth:`~.Mob.detach_history`: everything recorded on the refined rows
        stays with a frozen clone that despawns at that instant. Anything
        recorded *afterwards* therefore lands on rows that only become visible
        then -- which is fine at the top level, where the cursor has already
        advanced past the wave, but not inside a ``with`` block, where a sibling
        animation recorded after this call still starts back at the block's own
        cursor. So inside a block the restore waits for the outermost open block
        to finish, by which point everything timed alongside the wave has been
        recorded against the refined Mob.
        """
        context = self.animation_manager.context
        outermost = None
        while context.prev_context is not None:
            outermost, context = context, context.prev_context
        if outermost is not None:
            outermost.add_exit_callback(lambda: [restore() for restore in restores])
            return
        cursor = context.timespan.current_time
        context.timespan.current_time = max(cursor, wave_context.timespan.end)
        try:
            for restore in restores:
                restore()
        finally:
            context.timespan.current_time = cursor

    def _prepare_buffers(self, key, value, include_descendants=False):
        tm = self.scene.timeline_manager
        tm.add_mob_attr(self, key, value, add_mob=False)
        tl = tm.attr_to_timeline[key]
        if self.id not in tl.mob_id_to_inds:
            self._try_add_to_timeline(key, value)
            return self
        current_inds = tl.mob_id_to_inds[self.id]
        value = cast_to_tensor(value)
        if include_descendants and value.shape[-2] > 1:
            # A subtree read is already in buffer-row order. Feeding those
            # values back must not expand the parent's own rows to the size
            # of the whole subtree (which also detaches its recorded history).
            # Only take this path when every relevant row already exists;
            # lazy allocation and genuine per-member expansion keep the
            # original preparation path below.
            descendants = [
                mob
                for mob in self.get_descendants(include_self=True)
                if mob is self
                or key not in getattr(mob, "_excluded_from_parent_attrs", ())
            ]
            if all(mob.id in tl.mob_id_to_inds for mob in descendants):
                ranges = self._get_attr_ranges(key, include_descendants=True)
                if ranges.numel == value.shape[-2]:
                    return self
        shared_view_has_full_buffer = (
            self.data_sub_inds is not None and current_inds.shape[0] == self.batch_size
        )
        if (
            shared_view_has_full_buffer
            or current_inds.shape[0] == value.shape[-2]
            or value.shape[-2] == 1
        ):
            return self
        current_value = self.get_animated_attribute(
            key, default=None, include_descendants=False
        )
        if current_value.shape[-2] != 1:
            raise AlganConfigurationError(
                f"Attempting to set {key} which currently has value of shape {current_value.shape}"
                f"to new value with shape {value.shape}, which is not broadcastable."
            )
        # Indexed mobs share their source's timeline rows.  ``data_sub_inds``
        # is expressed in that full source index space, so expanding only to
        # the selected view's local row count would leave later indexing out
        # of bounds (for example a packed text glyph's control-point color).
        target_size = (
            self.batch_size if self.data_sub_inds is not None else value.shape[-2]
        )
        expanded = current_value.expand(
            *([-1] * (current_value.dim() - 2)), target_size, -1
        )
        tl.add(self, expanded, overwrite=True)
        return self

    @animated_function(animated_args={"interpolation": 0.0})
    def _apply_change(
        self, attr, change, recursive=True, interpolation=1.0, scope=None
    ):
        # ``scope`` (a RowRanges) addresses an explicit set of rows instead of
        # this Mob's own / its whole subtree, which is what lets one recorded
        # event carry a per-row change over many Mobs. It is an ordinary
        # recorded kwarg, so replay hands the same object back and the read and
        # the write both land on the rows the recording wrote.
        current_value = self.get_animated_attribute(
            attr, include_descendants=recursive, copy=False, _scope=scope
        )
        # A wide attribute's frame window materializes on the render device
        # (AttributeTimeline.materialize_device) while the recorded ``change``
        # and the interpolated ``interpolation`` arrive from the animation
        # device: the lerp below is the T x width pass this exists to move, so
        # bring the operands to the window rather than the window to them.
        # Same ops in the same order on the ordinary (one-device) path.
        device = current_value.device
        if torch.is_tensor(change) and change.device != device:
            change = change.to(device)
        if torch.is_tensor(interpolation) and interpolation.device != device:
            interpolation = interpolation.to(device)
        if type(change) is not torch.Tensor and _replays_plain_tensors(self, change):
            # A recorded color change is a Color, which sends both ops below
            # through Tensor.__torch_function__ on every replay. The rows only
            # take its values, and the plain view computes the same ones.
            change = change.as_subclass(torch.Tensor)
        change = change * interpolation
        if recursive and scope is None:
            change = self._distribute_over_packed_subtree(attr, change, current_value)
        new_value = current_value + change
        return self._setattr_and_record_modification(
            attr, new_value, include_descendants=recursive, _scope=scope
        )

    # Replay-contract marker, read by the timeline's segment-window gate
    # (AnimationTimeline._describe_segment_windows): replaying this event
    # writes, for its recorded edit, exactly ``pre + change * a`` -- an
    # affine path from the edit's pre-values (a = 0) to its post-values
    # (a = 1) -- and writes nothing else, PROVIDED the gate's own kwarg
    # checks hold (scope None, recursive False, default interpolation).
    # Stamped on the undecorated body because that is the object
    # record_function stores on the event; every wrapper carries __wrapped__.
    inspect.unwrap(_apply_change)._algan_replay_is_plain_lerp = True

    @animated_function(animated_args={"interpolation": 0.0})
    def _apply_set(self, attr, value, recursive=True, interpolation=1.0):
        new_value = value * interpolation
        return self._setattr_and_record_modification(
            attr, new_value, include_descendants=recursive
        )

    @contextlib.contextmanager
    def _writing_a_displacement(self):
        """Mark the writes inside as relative to the Mob's current state.

        ``move``, a rotation about a point and ``set_x`` go through the same
        setter as an assignment, but the value they hand it was worked out
        from where the Mob is now. :meth:`_note_absolute_target` leaves their
        event alone, so an updater's removal that re-bases it keeps the
        recorded change.
        """
        previous = self.__dict__.get("_writing_displacement", False)
        self.__dict__["_writing_displacement"] = True
        try:
            yield
        finally:
            self.__dict__["_writing_displacement"] = previous

    @contextlib.contextmanager
    def _aiming(self, work_out, *reads):
        """Say how the value the writes inside are given was worked out.

        ``set_x``, ``move_next_to``, ``scale`` and others read where the Mob is
        and hand a setter the state to reach, and only the change to it is
        recorded. If an updater removed earlier in a block turns out to have
        left the Mob elsewhere
        (:meth:`~algan.animation_timeline.updater_settlement.UnsettledRemovals.settle`),
        that change no longer leads where the line said. ``work_out(mob)``
        returns the state to reach again, from the state ``mob`` is in then;
        ``reads`` are the other Mobs it looks at. The outermost ``_aiming``
        counts. Does nothing when there is no such removal.
        """
        if (
            self.scene.timeline_manager.unsettled_removals is None
            or self.__dict__.get("_aim") is not None
        ):
            yield
            return
        self.__dict__["_aim"] = (work_out, reads)
        try:
            yield
        finally:
            self.__dict__["_aim"] = None

    def _note_aim(self, name, value, work_out, reads=()):
        """Tell the call just made with ``value`` as its argument ``name`` how to
        work its arguments out again (``work_out(mob)`` returns them by name).
        See :meth:`_aiming`; does nothing when no removal may need it.
        """
        timeline = self.scene.timeline_manager
        unsettled = timeline.unsettled_removals
        if unsettled is None:
            return
        for call in (timeline.last_recorded_event, unsettled.last_call):
            # The call of this very write: one made inside another recorded
            # call has none of its own and leaves the last one standing.
            if (
                call is not None
                and call.caller is self
                and call.kwargs.get(name) is value
            ):
                unsettled.note_aim(call, work_out, reads)
                return

    def _note_absolute_target(self, attr, value, change, include_descendants):
        """Tell the event ``_apply_change`` just recorded that its change was
        worked out to reach ``value``.

        An assignment is recorded as a change from the state the Mob was in
        when the line ran. Under a live updater that state is not the one the
        animation starts from, and
        :meth:`~algan.animation_timeline.timeline.AnimationTimeline.record_updater_removal`
        re-bases an animation written just before the removal onto the state
        the updater left. Knowing the target, it can work the change out again
        so the animation still ends where the line said. A removal corrected
        once its block has rescaled uses it the same way, on writes made after
        the removal, and there also knows what :meth:`_aiming` says. Nothing
        else reads this, and nothing is noted for a write that records no event.
        """
        aim = self.__dict__.get("_aim")
        if aim is not None:
            work_out, reads = aim

            def change_to_reach(mob):
                current = mob.get_animated_attribute(
                    attr, include_descendants=include_descendants, copy=False
                )
                return {"change": work_out(mob) - current}

            self._note_aim("change", change, change_to_reach, reads)
        if self.__dict__.get("_writing_displacement", False):
            # The line gave a displacement (_writing_a_displacement), and the
            # recorded change is already it.
            return
        scene = getattr(self, "scene", None)
        timeline = getattr(scene, "timeline_manager", None)
        event = getattr(timeline, "last_recorded_event", None)
        if (
            event is not None
            and event.caller is self
            and event.kwargs.get("attr") == attr
            # The event of this very write: a write that records nothing (one
            # made inside an updater, say) leaves the last event standing.
            and event.kwargs.get("change") is change
        ):
            event.absolute_target = (value, include_descendants)
            return
        # An instant write has no event; what stands in for one is kept only
        # while an updater's removal may still have to be corrected.
        unsettled = getattr(timeline, "unsettled_removals", None)
        call = None if unsettled is None else unsettled.last_call
        if (
            call is not None
            and call.caller is self
            and call.kwargs.get("attr") == attr
            and call.kwargs.get("change") is change
        ):
            call.absolute_target = (value, include_descendants)

    def set_animated_attribute(self, attr: str, value, recursive: bool = True) -> Mob:
        """Animate one animatable attribute to a new value, by name.

        The by-name equivalent of assigning to the attribute; useful when the
        attribute is chosen at runtime. To set several at once, use
        :meth:`~.Mob.set`. Attributes whose write is more than a row write --
        derived ones (``scale_coefficient``, ``Circle.radius``,
        ``stroke_color``) and ``basis``, which carries the subtree's locations
        with it -- are handed to their property setter, so every name behaves
        exactly as the assignment would.

        Animation
        ---------
        Recorded as an animation: the attribute interpolates from its current
        value to ``value`` over the current context's runtime (1 second by
        default).

        Parameters
        ----------
        attr
            Name of the animatable attribute, e.g. ``"location"``, ``"color"``,
            ``"opacity"``.
        value
            Target value. Must be broadcastable against the attribute's current
            shape.
        recursive
            Whether the change propagates to descendants. Defaults to True.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.
        """
        if self._prevent_recursive_sets:
            recursive = False
        if value is None and "color" in attr:
            # The constructor reads ``color=None`` as "the default color"; an
            # assignment has no default to fall back on, and casting None wrote
            # five zero channels -- opacity included -- so the Mob vanished.
            raise InvalidColorError(
                f"{attr} cannot be set to None: None means 'use the default "
                f"color' only in a constructor. Assign a color, or set "
                f"`opacity = 0` to hide the Mob."
            )
        value = _coerce_if_color(attr, value)
        given = value
        value = cast_to_tensor(value)
        if attr == "glow" and bool((value < 0).any()):
            raise AlganConfigurationError(
                f"glow must be zero or more; got {given!r}. It is an emission "
                f"strength, so a negative value has no rendered meaning."
            )
        # The funnel every animatable write reaches -- assignment, `set`,
        # `scale` -- and the one place a NaN can still be traced back to the
        # line that wrote it. Checked here rather than in `_apply_change`,
        # which replay re-enters once per frame batch. Opacity has the stronger
        # documented [0, 1] contract, so validate that range here too.
        if attr == "opacity":
            _validate_opacity(value, given=given, cast_from=given)
        else:
            reject_non_finite(attr, value, cast_from=given)

        if self._writes_through_property_setter(attr):
            # The generic path below writes timeline rows, which for these
            # attributes is either nothing or half the operation: a derived
            # attribute has no rows, so it would allocate a buffer nothing
            # reads, and a hierarchical one would move each frame while leaving
            # the subtree's locations -- the actual geometry -- behind. The
            # property setter is what does the whole thing.
            prs = self._prevent_recursive_sets
            self._prevent_recursive_sets = not recursive
            try:
                setattr(self, attr, value)
            finally:
                self._prevent_recursive_sets = prs
            return self

        current_value = self.get_animated_attribute(
            attr, include_descendants=recursive, default=value, copy=False
        )
        immediate = self._writes_immediately(attr)
        if immediate and type(value) is Color:
            # A Color sends every op below through Tensor.__torch_function__,
            # several times the cost of the op itself at this size. Nothing
            # keeps the change of an immediate write, so only its values
            # matter, and the plain view computes the same ones.
            value = value.as_subclass(torch.Tensor)
        if value.device != current_value.device:
            # See _apply_change: a wide attribute's window lives on the render
            # device. Only a replayed write can land here with a mismatch.
            value = value.to(current_value.device)
        if recursive:
            value = self._distribute_over_packed_subtree(
                attr, value, current_value, unowned=current_value
            )
        if attr == "color":
            value = self._keep_explicit_alpha(value, current_value, recursive)
        change = value - current_value
        if immediate:
            self._apply_change_immediately(attr, change, current_value, recursive)
        else:
            self._apply_change(attr, change, recursive=recursive)
            self._note_absolute_target(attr, value, change, recursive)
        return self

    def _unrecorded_and_unchanged(self, attr, value, current):
        """Whether writing ``value`` over ``current`` would record and do nothing.

        For the orientation of a Mob still being built. Turning it to where it
        already is multiplied its basis by one worked out as an inverse times
        itself, and turned its children by that: a few parts in ten million of
        rounding, at half the cost of editing a Manim-backed Mob. A write to a
        Mob on screen is recorded whatever it changes, since it takes its place
        in the timeline.
        """
        return (
            not _opt_disabled("unchangedbasis")
            and value.device == current.device
            and _broadcasts_to(value, current)
            and torch.equal(value.expand_as(current), current)
            and self._writes_are_unrecorded(attr)
        )

    def _writes_immediately(self, attr):
        """Whether ``_apply_change`` would apply a write to ``attr`` at once.

        :func:`~algan.animatable_base.animatable.animated_function` hands a call
        straight to the function body when nothing in the Mob's subtree has
        spawned: nothing is recorded, and the body adds the change to the rows
        it reads. That is most writes made while a Mob is being built and
        configured -- ``set_material`` alone makes fourteen per part of the
        Mob. :meth:`_apply_change_immediately` is that body without the
        decorator's per-call work, and is taken only where it provably writes
        the same rows with the same values:

        * the decorator itself would go straight to the body (its kill switch
          ``ALGAN_OPT_DISABLE=fastpath`` is honoured, and this path has its own,
          ``unrecordedset``);
        * frames are not being materialized and no updater is being traced,
          so neither replay bookkeeping nor dependency tracing is involved;
        * ``_apply_change`` and ``get_animated_attribute`` are the base
          implementations for this attribute, so re-reading the rows in the
          body would return the values ``set_animated_attribute`` just read.
        """
        if _opt_disabled("fastpath") or _opt_disabled("unrecordedset"):
            return False
        return self._writes_are_unrecorded(attr)

    def _writes_are_unrecorded(self, attr):
        """The conditions of :meth:`_writes_immediately` but for its switches."""
        cls = type(self)
        if cls._apply_change is not Mob._apply_change:
            return False
        reader = cls.get_animated_attribute
        if reader is not Animatable.get_animated_attribute:
            intercepted = getattr(reader, "_intercepted_attributes", None)
            if intercepted is None or attr in intercepted:
                return False
        if not hasattr(self, "id") or self.is_spawned_in_subtree():
            return False
        timeline = self.scene.timeline_manager
        return (
            not timeline.is_replaying()
            and timeline._active_updater_trace is None
            and timeline._active_updater_write_capture is None
        )

    def _apply_change_immediately(self, attr, change, current_value, recursive):
        """:meth:`_apply_change`'s body for a write nothing records.

        Reuses the rows ``set_animated_attribute`` has just read rather than
        reading them again, and multiplies by the same unit interpolation the
        decorator would have built for the call, so the stored value is the
        one the decorated path stores, bit for bit. Only reached when
        :meth:`_writes_immediately` says so.
        """
        device = current_value.device
        change = change * _unit_interpolation(device)
        if recursive:
            change = self._distribute_over_packed_subtree(attr, change, current_value)
        new_value = current_value + change
        self._setattr_and_record_modification(
            attr, new_value, include_descendants=recursive
        )

    def _keep_explicit_alpha(self, value, current_value, recursive):
        """Keep an alpha chosen through a component opacity when a color replaces it.

        ``fill_opacity`` and ``stroke_opacity`` store their value in the alpha
        channel of the color rows they reach, and mark those Mobs. A later
        color write whose alpha is the default 1 -- every named color -- then
        changes only RGB and glow on the marked rows, the way Manim's
        ``set_color`` keeps a Mobject's opacity. A color that carries its own
        alpha below 1 still sets it. Rows are matched by buffer index, so a
        Group write reaches exactly the marked parts of its subtree.
        """
        scene = self.scene
        if not getattr(scene, "_has_explicit_color_alpha", False) or getattr(
            scene, "_writing_component_alpha", False
        ):
            return value
        mobs = self.get_descendants(include_self=True) if recursive else [self]
        keepers = [
            mob
            for mob in mobs
            if getattr(mob, "_explicit_color_alpha", False)
            and (
                mob is self
                or "color" not in getattr(mob, "_excluded_from_parent_attrs", ())
            )
        ]
        if not keepers:
            return value
        timeline = scene.timeline_manager
        attr_timeline = timeline.attr_to_timeline.get("color")
        if attr_timeline is None:
            return value
        # The rows ``current_value`` was read from, in its order: the recorded
        # rows while replaying a function, the live hierarchy's otherwise.
        inds = timeline.peek_replay_inds("color", self.id, recursive)
        if inds is None:
            inds = self._get_attr_ranges("color", include_descendants=recursive)
        rows = inds.tensor() if hasattr(inds, "tensor") else torch.as_tensor(inds)
        if rows.numel() != current_value.shape[-2]:
            return value
        keep_rows = [
            attr_ranges_for_mob(attr_timeline, mob).tensor()
            for mob in keepers
            if mob.id in attr_timeline.mob_id_to_inds
        ]
        if not keep_rows:
            return value
        keep = torch.isin(rows, torch.cat(keep_rows).to(rows.device))
        keep = keep.to(current_value.device).unsqueeze(-1)
        value = value.as_subclass(torch.Tensor)
        value = value.expand(torch.broadcast_shapes(value.shape, current_value.shape))
        value = value.clone()
        alpha = value[..., -1:]
        value[..., -1:] = torch.where(
            keep & (alpha == 1), current_value[..., -1:].expand_as(alpha), alpha
        )
        return value

    def map_animated_attribute(self, attr: str, func: Callable) -> Mob:
        """Animate an attribute to a function of its own current value, across
        this Mob and every descendant at once.

        :meth:`~.Mob.set_animated_attribute` animates towards a value you supply.
        This animates towards a value *derived from what each part already has*,
        which is what you want for "half as bright as it is now" or "everything
        a quarter of its current size" -- operations where each part has a
        different starting point and a different target.

        ``func`` receives every affected value stacked into one tensor of shape
        ``(1, N, D)``, where ``N`` counts the rows this Mob and its descendants
        own for ``attr`` and ``D`` is the attribute's width (1 for ``opacity``,
        3 for ``location``, 4 for ``color``). It must return a tensor of that
        same shape -- the target values, in the same order.

        Reach for it instead of a Python loop over
        :meth:`~algan.animatable_base.mob_hierarchy.MobHierarchyMixin.get_descendants`.
        A loop records one animation per descendant, which on a large group is
        thousands of separate recorded animations; this records **one**, and
        renders measurably faster for it.

        Animation
        ---------
        Recorded as an animation: every affected value moves from what it is now
        to its target over the current context's runtime (1 second by default),
        all together inside a :class:`~.Sync`. ``func`` is evaluated **once, at
        the moment of the call** -- it computes the destination, it is not
        re-run per frame. For a value that must be recomputed every frame, use
        :meth:`~algan.animatable_base.animatable.Animatable.add_updater` instead.
        Only spawned Mobs record; a Mob whose subtree is not on screen is changed
        immediately and silently.

        Parameters
        ----------
        attr
            Name of the animatable attribute, e.g. ``"opacity"``, ``"color"``,
            ``"location"``, ``"glow"``. It has to be one whose whole meaning is
            its per-row value, and two kinds are not, so both are rejected
            rather than silently half-applied. A *derived* property
            (``scale_coefficient``, the row norms of ``basis``;
            ``Circle.radius``; ``stroke_color``) has no rows at all. A
            *hierarchical* one (``basis``) has rows, but they are only half the
            operation: a rotation or a scale has to carry the subtree's
            locations along, which is why :meth:`~.Mob.rotate`,
            :meth:`~.Mob.scale` and plain assignment are what change those.
        func
            Callable mapping the stacked current values to the stacked target
            values, both of shape ``(1, N, D)``. It is passed a copy, so it may
            modify its argument in place and return it.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.

        Raises
        ------
        ValueError
            If ``func`` returns a tensor whose shape is not the shape it was
            given.
        AttributeError
            If ``attr`` is not an animatable attribute of this Mob, or is a
            derived or hierarchical one that cannot be mapped row-wise.
        :class:`~algan.errors.AlganConfigurationError`
            If ``func`` returns a NaN or an infinity for any row, or a value
            outside ``[0, 1]`` when ``attr`` is ``"opacity"``. Both are
            checked on the target ``func`` computed, at this line: the target
            is what every later frame interpolates towards, and a bad one
            renders as a blank or missing shape rather than raising.

        See Also
        --------
        :meth:`~.Mob.set_animated_attribute` : Animate an attribute to a value
            you supply, rather than to a function of the current one.
        :meth:`~algan.animatable_base.animatable.Animatable.add_updater` : Recompute
            a value every frame instead of once.

        Examples
        --------
        .. algan:: Example1MobMapAnimatedAttribute

            from algan import *

            row = Group([Square().move(LEFT * 2), Circle(), Triangle().move(RIGHT * 2)])
            row.spawn()

            # Dim everything to a tenth of however visible it already is,
            # then pull every point halfway in towards the world origin.
            row.map_animated_attribute('opacity', lambda o: o * 0.1)
            row.map_animated_attribute('location', lambda p: p * 0.5)

            Scene.save_video()
        """
        self._check_properties_are_valid((attr,))
        if self._writes_through_property_setter(attr):
            self._raise_not_row_wise_error("map_animated_attribute", attr)
        current = self.get_animated_attribute(attr, include_descendants=True, copy=True)
        target = cast_to_tensor(func(current))
        if target.shape != current.shape:
            raise AlganConfigurationError(
                f"map_animated_attribute({attr!r}, ...): func must return the "
                f"shape it was given, {tuple(current.shape)}, but returned "
                f"{tuple(target.shape)}."
            )
        # This path does not go through set_animated_attribute, so it has to
        # run that funnel's checks itself: `_apply_change` below records the
        # target as a delta, and a NaN in it is silent from here on -- replay
        # re-reads the row every frame batch and nothing downstream raises.
        # `func` is user arithmetic on live values, which is exactly where a
        # divide-by-zero or a `log(0)` gets in.
        if attr == "opacity":
            _validate_opacity(target)
        else:
            reject_non_finite(attr, target)
        # One recorded event carrying a per-row change, rather than one per
        # descendant: _apply_change re-reads the same rows at replay and adds
        # this change scaled by the interpolant, so each row travels from its
        # own start to its own target.
        with Sync(animation_manager=self.animation_manager):
            self._apply_change(attr, target - current, recursive=True)
        return self

    @property
    def exclude_from_boundary(self) -> bool:
        """Whether boundary and layout queries leave this Mob out. Defaults to False.

        Set on helper geometry that sits away from what the viewer sees -- a
        Bezier circuit's texture grids, a retired point-cloud sphere -- so that
        edge points, bounding boxes and a Group's centre measure the shape and
        not its helpers. A plain attribute: setting it records nothing.
        """
        return self.__dict__.get("_exclude_from_boundary", False)

    @exclude_from_boundary.setter
    def exclude_from_boundary(self, value):
        if self.__dict__.get("_boundary_measured") and value != self.__dict__.get(
            "_exclude_from_boundary", False
        ):
            _BOUNDARY_FLAG_VERSION[0] += 1
        self.__dict__["_exclude_from_boundary"] = value

    @property
    def location(self) -> torch.Tensor:
        """The Mob's position in world space, shape ``(*, 3)``.

        Assigning to this animates the Mob to the new position over the current
        context's runtime (1 second by default), carrying its children along so
        their offsets from it are preserved. ``mob.location = ORIGIN`` and
        ``mob.move_to(ORIGIN)`` are the same operation.

        This is also the point the Mob turns and scales about, so a shape is
        anchored at its own centroid -- the point it balances on, which for a
        ``Triangle`` is a quarter of a unit below the middle of the box around
        it. :meth:`~algan.animatable_base.mob_layout.MobLayoutMixin.get_center`
        reports that box's midpoint instead, when what you want is the middle of
        what the viewer sees rather than the point it pivots on.
        """
        return self.get_animated_attribute("location")

    @location.setter
    def location(self, location: torch.Tensor):
        """Move the Mob and its children to a new world-space position."""
        recursive = not self._prevent_recursive_sets
        # The funnel for move, move_to, set_location and set(location=...): a
        # scalar would broadcast to the (1, 1, 1) diagonal instead of raising.
        value = cast_to_direction("location", location)
        attr = "location"

        current_value = self.get_animated_attribute(
            attr, include_descendants=False, default=value, copy=False
        )
        change = value - current_value
        self._apply_change(attr, change, recursive=recursive)
        self._note_absolute_target(attr, value, change, False)
        return self

    @property
    def basis(self) -> torch.Tensor:
        """The Mob's orientation and scale, as a flattened 3x3 matrix of shape ``(*, 9)``.

        Unflattened, the three rows are the Mob's own right, upward and forward
        directions in world space, and each row's norm is the Mob's scale along
        that axis. The identity matrix therefore means unrotated at unit scale.

        Assigning to this animates the Mob to the new basis over the current
        context's runtime (1 second by default), rotating and scaling its
        children with it. Concurrent writes compose rather than overwrite, so a
        rotate and a scale inside one :class:`~.Sync` both take effect.
        """
        return self.get_animated_attribute("basis")

    def normalized_basis(self) -> torch.Tensor:
        """The Mob's orientation with scale divided out, shape ``(*, 9)``.

        The same matrix as :attr:`~.Mob.basis` with every row normalized to unit
        length, so it carries the Mob's rotation and nothing else. Read-only.
        """
        return squish(
            unsquish(self.basis, -1, 3) / self.scale_coefficient.unsqueeze(-1), -2, -1
        )

    normalized_basis = _ReadOnlyProperty(
        normalized_basis,
        "its orientation with the scale divided out",
        "To turn the Mob, use rotate(...) or assign `basis`.",
    )

    @basis.setter
    def basis(self, basis: torch.Tensor):
        """Set the Mob's orientation and scale, turning and scaling its children with it."""
        recursive = not self._prevent_recursive_sets
        arguments = self._basis_change_to(basis, recursive)
        if arguments is None:
            return
        self._apply_basis_change(**arguments)
        if self.scene.timeline_manager.unsettled_removals is None:
            return
        # The change is relative to the basis the Mob had here, so a Mob that
        # turns out to have another one needs another change (_aiming).
        value = arguments["default_basis"]
        work_out, reads = self.__dict__.get("_aim") or (lambda _mob: value, ())
        self._note_aim(
            "change",
            arguments["change"],
            lambda mob: mob._basis_change_to(work_out(mob), recursive),
            reads,
        )

    def _basis_change_to(self, basis, recursive):
        """The arguments of :meth:`_apply_basis_change` that take the Mob from its
        current basis to ``basis``.
        """
        value = cast_to_tensor(basis)
        # The other authoring funnel beside set_animated_attribute: rotate,
        # scale and scale_coefficient all land here rather than there.
        reject_non_finite("basis", value)
        inverse_relation = self.attr_to_relations["basis"][1]
        # Convert the absolute target into a relative change against the
        # current basis, so that concurrent basis writers (e.g. a rotate and a
        # scale in the same Sync) compose instead of overriding each other.
        my_basis = self.get_animated_attribute(
            "basis", include_descendants=False, default=value, copy=False
        )
        if getattr(
            self.scene.timeline_manager, "unsettled_removals", None
        ) is None and self._unrecorded_and_unchanged("basis", value, my_basis):
            return None
        timeline = self.scene.timeline_manager
        # A Mob scaled to nothing along an axis has a basis with no inverse,
        # so a change relative to it is no change at all and the Mob stayed at
        # zero size for good. Its shape from before the collapse is remembered
        # (_remember_collapse), and _apply_basis_change regrows it from that
        # towards ``value`` rather than applying the change.
        collapsed = self._collapse_for_write(my_basis, recursive)
        change = inverse_relation(my_basis, value)
        # The change is ``inverse(my_basis) @ value``, and a basis much smaller
        # along one axis than the others -- a bar drained to a sliver -- makes
        # that product mix entries thousands of times apart. In float32 the
        # small rows of ``my_basis @ change`` then come back off by that ratio
        # times eps (a thousandth, for a ten-thousandth drain), skewing the
        # basis the refill lands on. Where applying the float32 change would
        # miss ``value`` by more than _BASIS_CHANGE_TOLERANCE, it is computed
        # in float64 instead, and _apply_basis_change applies a float64 change
        # in float64. Everywhere else the float32 change is kept, bit for bit.
        relation = self.attr_to_relations["basis"][0]
        reached = unsquish(relation(my_basis, change), -1, 3)
        target = unsquish(value, -1, 3).expand_as(reached)
        if bool(
            (
                (reached - target).norm(p=2, dim=-1)
                > _BASIS_CHANGE_TOLERANCE * target.norm(p=2, dim=-1)
            ).any()
        ):
            device = _float64_device(my_basis.device)
            change = inverse_relation(
                my_basis.to(device, torch.float64), value.to(device, torch.float64)
            )
        # recursive must be passed as an explicit kwarg (not read from
        # self._prevent_recursive_sets inside _apply_basis_change) so that it
        # is recorded with the function application and replays correctly at
        # render time, when _prevent_recursive_sets has been restored. So must
        # the remembered shape (see _apply_basis_change), for the same reason:
        # replay has to see the one this write was authored against, not
        # whatever is remembered by the time frames are materialized. A write
        # inside another recorded function's body is not recorded on its own
        # -- replay runs this setter again -- so there the shape is kept on
        # that function's application instead, for its replay to find.
        replay_key = ("rest_shape", self.id, recursive)
        if timeline.is_replaying():
            rest_local = timeline.kept_for_replay(replay_key)
        else:
            rest_local = self._remembered_rest_shape(recursive)
            if rest_local is not None:
                timeline.keep_for_replay(replay_key, rest_local)
        return {
            "change": change,
            "default_basis": value,
            "recursive": recursive,
            "rest_local": rest_local,
            "collapsed": collapsed,
        }

    def _collapse_key(self, recursive):
        """The rows a remembered collapse belongs to, as a comparable key."""
        ranges = self._get_attr_ranges("basis", include_descendants=recursive)
        rows = (
            tuple(tuple(pair) for pair in ranges.pairs)
            if ranges.pairs is not None
            else tuple(ranges.tensor().tolist())
        )
        return self._rest_shape_key(recursive), rows

    def _collapse_for_write(self, my_basis, recursive):
        """The remembered collapse a basis write regrows from, or None.

        ``(basis, local_coords, child_basis)``: this Mob's basis before it was
        scaled to nothing, its subtree's locations in that frame, and the
        subtree's bases relative to it (:meth:`_remember_collapse`). Used only
        while the basis is still degenerate and the subtree still has the rows
        it had then. Like the remembered shape, it is handed to the replay of
        an enclosing recorded function rather than looked up again there.
        """
        timeline = self.scene.timeline_manager
        replay_key = ("collapse", self.id, recursive)
        if timeline.is_replaying():
            return timeline.kept_for_replay(replay_key)
        remembered = self.__dict__.get("_collapse")
        if (
            remembered is None
            or remembered[0] != self._collapse_key(recursive)
            or not bool(_degenerate_bases(my_basis).any())
        ):
            return None
        timeline.keep_for_replay(replay_key, remembered[1])
        return remembered[1]

    def _remember_collapse(
        self, recursive, my_basis, new_basis, local_coords, child_basis, collapsed
    ):
        """Remember what a write that scales this Mob to nothing leaves behind.

        Authoring only, and only for a Mob with one basis row (not a pack).
        Kept while the basis stays degenerate, so a second shrink, a rotate or
        a move in between does not overwrite it with nothing; dropped once a
        write gives the Mob back an inverse.
        """
        if self.scene.timeline_manager.is_replaying() or my_basis.shape[-2] != 1:
            return
        if not bool(_degenerate_bases(new_basis).any()):
            self.__dict__.pop("_collapse", None)
            return
        if collapsed is not None or bool(_degenerate_bases(my_basis).any()):
            return
        inverse = invert_row_basis(unsquish(my_basis, -1, 3))
        relative = squish(unsquish(child_basis, -1, 3) @ inverse, -2, -1)
        # Exactly the identity where a row is this basis -- this Mob's own,
        # and any child's that matches it -- so regrowing writes exactly the
        # basis it was asked for there, zero rows included, rather than one
        # rounding away from it (which would invert, and look regrown).
        identity = squish(
            torch.eye(3, dtype=relative.dtype, device=relative.device), -2, -1
        )
        relative = torch.where(
            (child_basis == my_basis).all(-1, keepdim=True), identity, relative
        )
        self.__dict__["_collapse"] = (
            self._collapse_key(recursive),
            (
                my_basis.detach().clone(),
                local_coords.detach().clone(),
                relative.detach().clone(),
            ),
        )

    def _rest_shape_key(self, recursive):
        """The location rows a remembered shape belongs to, as a comparable key."""
        ranges = self._get_attr_ranges("location", include_descendants=recursive)
        if ranges.pairs is not None:
            return recursive, tuple(tuple(pair) for pair in ranges.pairs)
        return recursive, tuple(ranges.tensor().tolist())

    def _remembered_rest_shape(self, recursive):
        """The subtree's remembered local coordinates, if they still apply, else None.

        See :meth:`_apply_basis_change`. Authoring only: the memory describes
        the end of the script as authored so far, not any rendered frame.
        """
        remembered = self.__dict__.get("_rest_shape")
        if remembered is None:
            return None
        key, rest_local = remembered
        if key != self._rest_shape_key(recursive):
            return None
        return rest_local

    def _update_rest_shape(
        self, recursive, local_coords, pivot_loc, new_basis, new_location
    ):
        """Remember the subtree's local coordinates when its new rows cannot carry them.

        Runs on every authored basis write, so it judges the whole subtree by
        three scalars rather than row by row: its largest coordinate, the
        frame's shortest row, and the shape's extent in the frame. That is
        :func:`_local_coordinate_rounding` for an orthogonal frame, and errs
        towards remembering when the subtree mixes sizes.
        """
        if self.scene.timeline_manager.is_replaying() or not local_coords.numel():
            return
        magnitude, shortest_row, extent = torch.stack(
            (
                new_location.abs().amax() + pivot_loc.abs().amax(),
                unsquish(new_basis, -1, 3).norm(p=2, dim=-1).amin(),
                local_coords.abs().amax(),
            )
        ).tolist()
        eps = torch.finfo(local_coords.dtype).eps
        if extent > 0 and eps * magnitude > _REST_SHAPE_LOSS * extent * shortest_row:
            self.__dict__["_rest_shape"] = (
                self._rest_shape_key(recursive),
                local_coords.detach().clone(),
            )
        else:
            self.__dict__.pop("_rest_shape", None)

    @animated_function(animated_args={"interpolation": 0.0})
    def _apply_basis_change(
        self,
        change,
        default_basis=None,
        recursive=True,
        interpolation=1.0,
        rest_local=None,
        collapsed=None,
    ):
        # Every descendant's location is re-derived here from the float32
        # world-space rows it is stored in: its coordinates in this Mob's frame
        # (``local_coords``), mapped back out through the new basis. A Mob far
        # from the origin and scaled down far enough has offsets below the
        # rounding of the positions they are offsets from -- a bar riding a
        # camera eighty units out, drained to a ten-thousandth of its width,
        # collapses onto its own centre line -- so scaling it back up from those
        # rows has nothing to scale. When a write leaves the rows that coarse,
        # the local coordinates it used are remembered (``_update_rest_shape``),
        # and the next write takes them back wherever only rounding separates
        # them from what the rows say (``_restore_rest_shape``). They are passed
        # in as ``rest_local`` and recorded with the call, so replay restores
        # the same shape for every frame. A Mob whose rows carry its shape --
        # every one of ordinary size -- never remembers one, and computes
        # exactly what it always did.
        attr = "basis"
        relation, inverse_relation = self.attr_to_relations[attr]

        my_basis = self.get_animated_attribute(
            "basis", include_descendants=False, default=default_basis, copy=False
        )
        my_loc = self.get_animated_attribute(
            "location", include_descendants=False, copy=False
        )
        if recursive and _selects_several_members(self, my_loc):
            # A view of several members of a pack (``pack[2:5]``) turns and
            # scales as one block, about the middle of its members, the way a
            # Group of them would. About each member's own pivot, a scaled
            # column grew every label in place and kept their spacing.
            middle = (my_loc.amin(-2, keepdim=True) + my_loc.amax(-2, keepdim=True)) / 2
            my_loc = middle.expand_as(my_loc)

        # A float64 change is one float32 could not carry (see the basis
        # setter), so the composition runs in float64 -- wherever the setter
        # could compute it -- and only its results are rounded back to the
        # buffer's precision and device.
        precise = change.dtype != my_basis.dtype

        def working(value):
            return value.to(change.device, change.dtype) if precise else value

        def stored(value, like):
            return value.to(like.device, like.dtype) if precise else value

        working_basis = working(my_basis)
        if precise and torch.is_tensor(interpolation):
            interpolation = working(interpolation)
        identity = inverse_relation(working_basis, working_basis)
        interpolated_change = torch.lerp(identity, change, interpolation)
        new_basis = stored(relation(working_basis, interpolated_change), my_basis)

        child_loc = self.get_animated_attribute(
            "location", include_descendants=recursive, copy=False
        )

        # A packed Mob turns about one pivot per member, so the pivots are
        # spread over each component's rows the same way an ordinary recursive
        # write is. Unbatched Mobs get these back unchanged.
        #
        # The expansion follows the subtree's **location** rows, because that
        # is what a pivot meets: ``map_global_to_local_coords`` evaluates it
        # against ``child_loc``, and those rows enumerate locations. Spreading
        # the pivot basis over *basis* rows instead used to work only where the
        # two layouts happen to mirror each other; a packed circuit's control
        # points carry one location row per point but share a single basis row,
        # so the basis-keyed spread could not cover the subtree, came back
        # unchanged, and left a 5-row pivot against 371 child rows -- which is
        # why ``rotate``/``scale`` died on such a pack while ``move`` (whose
        # change spreads over location rows) worked.
        def spread(value):
            if not recursive:
                return value
            return self._distribute_over_packed_subtree("location", value, child_loc)

        pivot_loc = spread(my_loc)
        pivot_basis = spread(my_basis)
        pivot_new_basis = spread(new_basis)
        local_coords = map_global_to_local_coords(pivot_loc, pivot_basis, child_loc)
        if rest_local is not None:
            local_coords = _restore_rest_shape(
                local_coords, rest_local, pivot_loc, pivot_basis, child_loc
            )
        new_child_location = map_local_to_global_coords(
            pivot_loc, pivot_new_basis, local_coords
        )
        child_basis = self.get_animated_attribute(
            "basis", include_descendants=recursive, copy=False
        )
        # Unlike the pivots, this composition targets the subtree's own basis
        # rows, so it spreads over those -- tolerantly: a row shared by several
        # members takes no change at all rather than an arbitrary member's.
        new_child_basis = stored(
            relation(
                working(child_basis),
                self._spread_change_over_packed_rows(
                    "basis", interpolated_change, child_basis, identity
                ),
            ),
            child_basis,
        )
        if collapsed is not None:
            # Regrowing from nothing (see the basis setter): the subtree is
            # rebuilt from the shape remembered from before the collapse. A
            # row something else has written since is not one the memory
            # describes, and takes the ordinary result.
            new_basis, regrown_location, regrown_basis = self._regrow_collapsed(
                collapsed, my_basis, default_basis, interpolation, pivot_loc
            )
            local_coords = collapsed[1].to(local_coords.device, local_coords.dtype)
            new_child_location = self._where_collapse_holds(
                regrown_location,
                new_child_location,
                map_local_to_global_coords(pivot_loc, my_basis, local_coords),
                child_loc,
            )
            new_child_basis = self._where_collapse_holds(
                regrown_basis,
                new_child_basis,
                relation(
                    collapsed[2].to(child_basis.device, child_basis.dtype), my_basis
                ),
                child_basis,
            )
            pivot_new_basis = new_basis
        self._update_rest_shape(
            recursive, local_coords, pivot_loc, pivot_new_basis, new_child_location
        )
        self._remember_collapse(
            recursive, my_basis, new_basis, local_coords, child_basis, collapsed
        )

        self._apply_set("location", new_child_location, recursive=recursive)
        self._apply_set("basis", new_child_basis, recursive=recursive)

    def _regrow_collapsed(self, collapsed, my_basis, target, interpolation, pivot_loc):
        """The basis, subtree locations and bases a regrowing write reaches.

        ``collapsed`` is :meth:`_collapse_for_write`'s memory. The basis runs
        straight from where it is to ``target``; the subtree's locations and
        bases are the remembered ones, in the frame of the basis at each step.
        All three are linear in that basis, so at the start of the write they
        are where the collapse left them, and at its end exactly ``target``
        (including any row it leaves at zero).
        """
        relation = self.attr_to_relations["basis"][0]
        _, rest_local, rest_child_basis = (
            value.to(my_basis.device, my_basis.dtype) for value in collapsed
        )
        target = cast_to_tensor(target).to(my_basis.device, my_basis.dtype)
        if torch.is_tensor(interpolation):
            interpolation = interpolation.to(my_basis.device, my_basis.dtype)
        new_basis = torch.lerp(my_basis, target.expand_as(my_basis), interpolation)
        location = map_local_to_global_coords(pivot_loc, new_basis, rest_local)
        return new_basis, location, relation(rest_child_basis, new_basis)

    @staticmethod
    def _where_collapse_holds(regrown, ordinary, predicted, current):
        """``regrown`` on the rows the remembered collapse still describes, else ``ordinary``."""
        regrown = regrown.to(ordinary.device, ordinary.dtype)
        predicted = predicted.to(current.device, current.dtype)
        tolerance = 1e-5 * (1 + current.abs().amax(-1, keepdim=True))
        holds = ((predicted - current).abs() <= tolerance).all(-1, keepdim=True)
        return torch.where(holds, regrown, ordinary)

    @property
    def scale_coefficient(self) -> torch.Tensor:
        """The Mob's scale along its own right, up and forward axes, shape ``(*, 3)``.

        Derived from :attr:`~.Mob.basis` as the norm of each of its rows. The
        three components are in the Mob's **own** axes, not the world's:
        component 0 runs along the Mob's right axis, which is the world's x axis
        only while the Mob is unrotated, and
        :meth:`~algan.animatable_base.mob_orientation.MobOrientationMixin.get_right_direction`
        and its siblings say where each axis points. A straight
        :class:`~algan.mobs.shapes_2d.Line`'s right axis runs along the line
        whichever way it points, so component 0 is the one that lengthens it --
        on a vertical line, component 1 is world x and changes nothing visible.
        To move a line's ends instead, use
        :meth:`~algan.mobs.shapes_2d.Line.put_start_and_end_on`.

        ``(1, 1, 1)`` is unit scale, which is not necessarily the size the Mob
        was built at: a freshly built shape carries its size here
        (``Rectangle(width=2.7, height=1)`` starts at about
        ``(1.44, 1.44, 1.0)``), so assigning an absolute ``(1, 1, 1)`` shrinks
        it. To resize, multiply what is there --
        ``mob.scale_coefficient = mob.scale_coefficient * torch.tensor([2.0,
        1.0, 1.0])`` doubles it along its own right axis -- or call
        :meth:`~.Mob.scale`, which does exactly that.

        Assigning to this resizes the Mob and its descendants without rotating
        them, recorded as an animation over the current context's runtime (1
        second by default); wrap the assignment in ``Off()`` to apply it
        instantly. Note that ``scale`` is a *method* (:meth:`~.Mob.scale`), not
        an attribute -- assigning to it raises.
        """
        return unsquish(self.basis, -1, 3).norm(p=2, dim=-1, keepdim=False)

    @scale_coefficient.setter
    def scale_coefficient(self, scale_coefficient: torch.Tensor):
        """Sets the scaling factor of the Mob, re-normalizing the basis vectors.

        This ensures that setting a new scale coefficient only changes the size
        of the Mob, preserving its orientation.

        """
        scale_coefficient = cast_to_tensor(scale_coefficient)
        recursive = not self._prevent_recursive_sets
        with self._aiming(
            lambda mob: mob._basis_scaled_to(scale_coefficient, recursive)
        ):
            self.basis = self._basis_scaled_to(scale_coefficient, recursive)
        return self

    def _basis_scaled_to(self, scale_coefficient, recursive=True):
        """The Mob's current basis with its rows' lengths set to ``scale_coefficient``."""
        basis = self.basis
        rows = unsquish(basis, -1, 3)
        directions = F.normalize(rows, p=2, dim=-1)
        # A row scaled to zero has no direction to scale along; take back the
        # one it had (see the basis setter).
        collapsed = self._collapse_for_write(basis, recursive)
        if collapsed is not None:
            directions = _regrown_directions(rows, directions, collapsed[0])
        return squish(directions * scale_coefficient.unsqueeze(-1), -2, -1)

    def get_normal(self) -> torch.Tensor:
        """Get the Mob's surface normal, i.e. the way it faces.

        An alias for
        :meth:`~algan.animatable_base.mob_orientation.MobOrientationMixin.get_forward_direction`,
        named for the 2-D case:
        a flat shape's normal is the direction it faces out of its own plane.

        Returns
        -------
        torch.Tensor
            Unit normal, shape ``(*, 3)``.
        """
        return self.get_forward_direction()

    def set_location(self, location: torch.Tensor, recursive: bool = True) -> Mob:
        """Set the Mob's location, with control over whether children follow.

        Same as
        :meth:`~algan.animatable_base.mob_movement.MobMovementMixin.move_to`
        without the arc option; the reason to reach
        for this one is ``recursive=False``.

        Animation
        ---------
        Recorded as an animation over the current context's runtime (1 second by
        default).

        Parameters
        ----------
        location
            The target location, shape ``(*, 3)``.
        recursive
            Whether children move along, keeping their offsets from this Mob.
            Defaults to True; False moves only this Mob, leaving its children
            behind.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.
        """
        if recursive:
            self.location = location
        else:
            self.set_non_recursive(location=location)
        return self

    def get_parts_as_mobs(self) -> list[Mob]:
        """Flatten this Mob's hierarchy into a list.

        Returns
        -------
        list[:class:`~.Mob`]
            This Mob followed by every descendant, depth-first. The Mobs are the
            live objects, not copies, so changing one changes the scene.
        """
        parts = [self]
        for child in self.children:
            parts.extend(child.get_parts_as_mobs())
        return parts

    @_answers_manim_keywords(
        about_point=(
            "it resizes a Mob about its own location. To resize it about a point "
            "`p`, move it at the same time: `with Sync(): mob.scale(k); "
            "mob.move_to(p + (mob.location - p) * k)`."
        ),
        about_edge=(
            "it resizes a Mob about its own location. To keep an edge in place, "
            "move the Mob at the same time: `p = mob.get_edge_point(LEFT)`, then "
            "`with Sync(): mob.scale(k); mob.move_to(p + (mob.location - p) * k)`."
        ),
    )
    @_rejecting_timing_kwargs
    def scale(self, scale_factor: float | torch.Tensor, recursive: bool = True) -> Mob:
        """Resize the Mob relative to its current size.

        The factor multiplies the size the Mob has now, so two calls to
        ``scale(2)`` leave it four times its original size. For an absolute
        target, use :meth:`~.Mob.set_scale`.

        Animation
        ---------
        Recorded as an animation: the Mob grows or shrinks over the current
        context's runtime (1 second by default).

        Parameters
        ----------
        scale_factor
            Multiplier on the current size: ``2`` for twice as big, ``0.5`` for
            half. A tensor of shape ``(*, 3)`` scales the Mob's right, up and
            forward axes separately, which is how you stretch a shape. ``0``
            shrinks the Mob to nothing; a factor cannot grow it back from there
            (any multiple of nothing is nothing), but
            :meth:`~.Mob.set_scale`, an assigned
            :attr:`~.Mob.scale_coefficient` or :attr:`~.Mob.basis` does,
            restoring its shape and orientation.
        recursive
            Whether descendants scale too, keeping the Mob's proportions.
            Defaults to True; False scales this Mob alone, so a Group's children
            keep their own sizes.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.
        """
        # Calculate the new absolute scale coefficient
        scale_factor = reject_non_finite(
            "scale_factor", cast_to_tensor(scale_factor), cast_from=scale_factor
        )
        new_scale = scale_factor * self.scale_coefficient
        # Use the 'set' method to apply the new scale coefficient, which handles animation and recursion
        with self._aiming(
            lambda mob: mob._basis_scaled_to(
                scale_factor * mob.scale_coefficient, recursive
            )
        ):
            return (
                self.set(scale_coefficient=new_scale)
                if recursive
                else self.set_non_recursive(scale_coefficient=new_scale)
            )

    scale = _GuardedMethod(
        scale,
        "'scale' is a method, not an attribute -- 'mob.scale = 2' would set an "
        "int on the Mob and change nothing. Use mob.scale(2) to resize relative "
        "to the current size, mob.set_scale(2) for an absolute size, or assign "
        "the animatable attribute mob.scale_coefficient directly.",
    )

    @_rejecting_timing_kwargs
    def set_scale(self, scale: float | torch.Tensor, recursive: bool = True) -> Mob:
        """Set the Mob's absolute scale, ignoring its current size.

        The value is written to :attr:`~.Mob.scale_coefficient`, so it is in the
        Mob's own axes and ``1`` means unit scale. That is the size the Mob was
        built at only if it was built at unit scale, as a ``Text`` or a
        ``Group`` is; most shapes carry their size in their scale from the start
        -- ``Rectangle(width=2.7, height=1)`` is built at about
        ``(1.44, 1.44, 1.0)``, and ``set_scale(1)`` shrinks it. To undo a resize,
        keep ``mob.scale_coefficient.clone()`` from before it and pass that
        back. For a relative change, use :meth:`~.Mob.scale`.

        Animation
        ---------
        Recorded as an animation over the current context's runtime (1 second by
        default).

        Parameters
        ----------
        scale
            Target scale along the Mob's own axes, where ``1`` is unit scale. A
            tensor of shape ``(*, 3)`` sets the Mob's right, up and forward axes
            separately.
        recursive
            Whether descendants are scaled too. Defaults to True.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.
        """
        return (
            self.set(scale_coefficient=scale)
            if recursive
            else self.set_non_recursive(scale_coefficient=scale)
        )

    def refresh_history(self):
        """Clear this Mob's recorded spawn so it counts as never spawned.

        Resets the lifespan of this Mob and every descendant, which makes them
        behave as if freshly constructed. Mostly useful as part of
        :meth:`~.Mob.detach_history`; calling it on a live Mob leaves the Mob
        visible in already-recorded animation while claiming it was never
        spawned, so reach for it only if you know you want that.

        Animation
        ---------
        Not animated and not recorded. Takes effect immediately on the timeline.
        """
        for mob in self.get_descendants():
            mob.lifespan.start = lambda: -1

    def detach_history(self) -> Mob:
        """Hand this Mob's recorded animation to a hidden clone and start fresh.

        The animation recorded so far keeps playing -- it now belongs to a clone
        that despawns at this moment -- while this Mob continues with a clean
        history from here. An animation that is still running at this moment
        (``Sync`` and ``Lag`` start others alongside it) is carried over: this Mob
        follows it to its end. Use it before a change that cannot be interpolated
        from the old value, because the two states have different shapes: for
        example raising a :class:`~algan.mobs.surfaces.surface.Surface`'s resolution, or a ``become`` between
        Mobs with different numbers of parts. Without detaching, the render-time
        replay tries to interpolate mismatched shapes and raises.

        Animation
        ---------
        Not animated: the swap happens instantly, inside ``Off()``, and the
        viewer sees no discontinuity. Everything recorded afterwards animates
        from the Mob's state at this moment. A Mob is re-spawned at this
        moment only if it, or something below it, was spawned; one that was
        never spawned stays unspawned.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.

        Raises
        ------
        :class:`~algan.errors.UnsupportedFeatureError`
            If this Mob is part of a larger one that keeps the history of all its
            parts together, as a character of a :class:`~.Text` is, or has such
            parts, as a :class:`~.DecimalNumber` does. Detach the larger Mob
            instead; ``become`` works on either.
        """
        if any(mob.data_sub_inds is not None for mob in self.get_descendants()):
            raise UnsupportedFeatureError(
                f"detach_history() cannot separate this {type(self).__name__} from "
                "its history, because that is kept together with other parts of the "
                "Mob it (or something below it) was taken from, as for one character "
                "of a Text. Call it on the whole Mob instead. To turn just this part "
                "into something else, use become(), which works on parts too."
            )
        detach_time = self.animation_manager.context.timespan.current_time
        detach_event = self.animation_manager.context.timespan.get_current_time()
        # Re-spawned below only if something here was on screen: a Mob that
        # was never spawned has no history to hand over, and spawning it here
        # put it on screen -- which is what ``become`` on an unspawned Mob did.
        was_spawned = self.is_spawned_in_subtree()
        with (
            Off(animation_manager=self.animation_manager),
            NoExtra(priority_level=1, animation_manager=self.animation_manager),
        ):
            clone_mob = self.clone(clone_data=True, spawn=False)
            descendant_map = dict(
                zip(self.get_descendants(), clone_mob.get_descendants())
            )

            # Hand this mob's recorded history over to the clone. All recorded
            # attribute edits reference this mob's current rows in the global
            # attribute timelines, so the clone takes ownership of those rows,
            # while this mob keeps the fresh rows allocated during cloning
            # (which hold the current values and no history). Past function
            # applications are re-targeted at the clone so that at render time
            # they replay onto the old rows.
            timeline = self.scene.timeline_manager
            replaced = []
            for orig, clone in descendant_map.items():
                for attr, attr_timeline in timeline.attr_to_timeline.items():
                    orig_inds = attr_timeline.mob_id_to_inds.get(orig.id)
                    if orig_inds is None:
                        continue
                    attr_timeline.carried.pop(orig.id, None)
                    replaced.append((orig, attr, orig_inds))
                    clone_inds = attr_timeline.mob_id_to_inds.get(clone.id)
                    if clone_inds is None:
                        # The clone allocated no rows for this attr; give it
                        # the old rows and allocate fresh rows (holding the
                        # current values) for the original.
                        attr_timeline.drop_mob(orig.id)
                        attr_timeline.reassign_inds(clone.id, orig_inds)
                        attr_timeline.add(
                            orig, attr_timeline.get(orig_inds), overwrite=True
                        )
                    else:
                        # Swap the row ownership. These reassignments must go
                        # through reassign_inds so the cached RowRanges
                        # (AttributeTimeline.ranges_for / mob_id_to_ranges) is
                        # invalidated -- otherwise later function replays resolve
                        # these ids to their pre-swap rows and write to the wrong
                        # place (e.g. a second become() morphing onto the wrong
                        # rows).
                        attr_timeline.reassign_inds(orig.id, clone_inds)
                        attr_timeline.reassign_inds(clone.id, orig_inds)
            # Only events recorded against this subtree can move, so they are
            # looked up by caller rather than by scanning every event authored
            # so far (see FunctionTimeline._by_caller).
            function_timeline = timeline.function_timeline
            for orig, clone in descendant_map.items():
                for f in list(function_timeline.events_for_caller(orig)):
                    # Functions without captured row edits replay against the
                    # caller's current topology.  If such a function begins at
                    # the detach boundary, it belongs to the replacement mob,
                    # not the historical clone whose lifespan ends there.
                    if not f.recorded_edits and f.time.start >= detach_time:
                        continue
                    function_timeline.retarget_caller(f, clone)

            for orig, clone in descendant_map.items():
                # The clone inherits the original's spawn time (this mob is
                # re-spawned at the current time below).
                clone.lifespan.start = orig.lifespan.start
                timeline.register_spawn(clone, clone.lifespan)
                # The clone draws the original's earlier frames: an object-ID
                # pass must name the original (algan.rendering.pass_identity).
                clone._pass_identity = orig
            clone_mob.despawn(animate=False)
            self.refresh_history()
            if was_spawned:
                self.spawn(animate=False)
            timeline.register_updater_history_split(descendant_map)
        if was_spawned:
            timeline.carry_unfinished(self, replaced, detach_event)
        return self

    # Public properties that ``set`` would technically accept but that are
    # plumbing rather than animatable state.
    _NON_SETTABLE_PUBLIC_PROPERTIES = frozenset({"animation_manager"})

    # Timeline-backed attributes that are nonetheless a hierarchical transform:
    # a rotation or a scale has to carry the subtree's locations with it, which
    # is what the property setter does and what a flat per-row write cannot.
    # Measured: rotating every basis row of a Square by 45 degrees leaves its
    # corners exactly where they were and moves only its texture frame, because
    # a bezier circuit's geometry is its control points' locations, not its
    # frame.
    _HIERARCHICAL_ATTRIBUTES = frozenset({"basis"})

    # What to reach for instead when one of these is addressed row-wise.
    _NOT_ROW_WISE_HINTS = {
        "basis": (
            "Mob.rotate, Mob.scale and 'mob.basis = ...' all carry the subtree "
            "with them"
        ),
        "scale_coefficient": (
            "Mob.scale / Mob.set_scale resize a whole subtree, which is what "
            "changing a scale means"
        ),
    }

    def _writes_through_property_setter(self, attr: str) -> bool:
        """Whether a by-name write to ``attr`` has to go through its property
        setter instead of straight to its timeline rows.

        Two kinds qualify, and the by-name API gets both wrong if it writes
        rows directly: a *derived* property has no rows at all, and a
        *hierarchical* one has rows that are only half the operation.
        """
        return attr in self._HIERARCHICAL_ATTRIBUTES or self._is_derived_attribute(attr)

    def _is_derived_attribute(self, attr: str) -> bool:
        """Whether ``attr`` is computed from other animatable attributes rather
        than owning timeline rows of its own.

        ``scale_coefficient`` (the row norms of ``basis``), ``Circle.radius``
        and ``stroke_color`` are all of this kind: assigning to one works,
        because the property setter forwards the write to whatever really
        stores it, but there is no buffer for the by-name attribute API to
        address. A name that is not a settable property at all is not derived,
        just wrong, and is left to fail where it always did.
        """
        if attr in self.scene.timeline_manager.attr_to_timeline:
            return False
        member = getattr(type(self), attr, None)
        if not isinstance(member, property) or member.fset is None:
            return False
        # The property generated for a registered animatable attribute forwards
        # to set_animated_attribute itself, and its timeline is created by the
        # first write -- so it looks derived right up until it is not.
        return not getattr(member.fset, "_forwards_to_set_animated_attribute", False)

    def _raise_not_row_wise_error(self, caller: str, attr: str):
        if attr in self._HIERARCHICAL_ATTRIBUTES:
            what = (
                f"'{attr}' is a hierarchical transform -- writing its rows "
                f"directly changes each frame without carrying the subtree's "
                f"locations with it, so the geometry would not actually move"
            )
        else:
            what = (
                f"'{attr}' is a derived property -- it is computed from other "
                f"animatable attributes rather than stored per row, so there "
                f"are no values to map"
            )
        hint = self._NOT_ROW_WISE_HINTS.get(
            attr,
            f"assigning to it (mob.{attr} = ...) does work, since the property "
            f"setter forwards the write",
        )
        raise AttributeError(f"{caller}({attr!r}, ...): {what}. {hint}.")

    def _settable_property_names(self) -> set[str]:
        """Names that :meth:`~.Mob.set` can meaningfully write on this Mob.

        The registered animatable attributes, plus every public property with a
        setter anywhere in this Mob's MRO. That second half is what surfaces
        derived properties such as ``stroke_color``, which forwards to the
        border texture instead of owning a timeline of its own -- ``set`` has
        always accepted those, but never used to name them.

        The MRO half is a property of the *class*, so it is cached per class
        against the registration counter that
        :meth:`~algan.animatable_base.animatable.Animatable.register_attrs_as_animatable`
        bumps whenever it attaches another one -- walking every class dict in
        the MRO on every ``set`` call was one of the more expensive things a
        scene did while it was being authored.
        """
        return self._class_settable_property_names() | set(self.animatable_attrs)

    def _class_settable_property_names(self) -> set[str]:
        """The MRO half of :meth:`_settable_property_names`, cached per class.

        Returned as the cached set itself: read it, never modify it.
        """
        version = ANIMATABLE_PROPERTY_VERSION[0]
        klass = type(self)
        cached = _SETTABLE_PROPERTY_CACHE.get(klass)
        if cached is None or cached[0] != version:
            names = set()
            for base in klass.__mro__:
                for name, member in list(vars(base).items()):
                    if (
                        name.startswith("_")
                        or name in self._NON_SETTABLE_PUBLIC_PROPERTIES
                    ):
                        continue
                    if isinstance(member, property) and member.fset is not None:
                        names.add(name)
            cached = (version, names)
            _SETTABLE_PROPERTY_CACHE[klass] = cached
        return cached[1]

    def _check_properties_are_valid(self, property_names):
        """Raise if any of the given names is not an animatable attribute.

        Called by :meth:`~.Mob.set` so that a typo such as
        ``mob.set(color=BLUE)`` fails immediately with the list of available
        attributes, instead of silently animating nothing.

        Parameters
        ----------
        property_names
            Iterable of attribute names to check.

        Raises
        ------
        AttributeError
            If any name is neither an attribute of this Mob nor a registered
            animatable attribute; the message lists what is available.
        """
        # The two halves of _settable_property_names, tested separately: the
        # union is only needed for the message, and building it cost every
        # ``set`` a set copy of the class's whole settable namespace.
        class_settable = self._class_settable_property_names()
        own = self.animatable_attrs
        for p in property_names:
            # The membership tests first: ``hasattr`` on an animatable
            # attribute runs its getter, a timeline read per name, which every
            # ``set`` paid only to learn what the registry already said.
            if p in own:
                continue
            member = getattr(type(self), p, None) if p in class_settable else None
            fset = getattr(member, "fset", None)
            if member is not None and not getattr(
                fset, "_forwards_to_set_animated_attribute", False
            ):
                # A property the class itself defines.
                continue
            # What is left is a name some other Mob registered: a generated
            # property attached to this class by another instance (a material
            # on one Sphere puts ``roughness`` on every Sphere), or any name
            # in the Scene-wide timeline registry. Accepting those let
            # ``square.set(roughness=0.9)`` record a second of nothing once
            # any Mob in the Scene had a material. A write reaches the Mobs
            # that animate the name, which is this Mob's subtree unless the
            # write is non-recursive (then it is this Mob, ``own``, above).
            if not self._prevent_recursive_sets and any(
                p in d.animatable_attrs for d in self.get_descendants()
            ):
                continue
            if member is None and hasattr(self, p):
                continue
            if member is not None or p in self.scene.timeline_manager.attr_to_timeline:
                raise AttributeError(
                    f'"{p}" is not an animatable attribute of {self._describe()}'
                    + ("" if self._prevent_recursive_sets else " or its members")
                    + ": another Mob in the Scene has it, registered there by "
                    "a material, a shader or register_attrs_as_animatable(). "
                    "Give this Mob the same material or shader before spawning "
                    "it, or set the attribute on the Mob that has it."
                )
            settable = self._settable_property_names()
            suggestion = difflib.get_close_matches(p, sorted(settable), n=1)
            hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
            raise AttributeError(
                f'"{p}" is not recognized as an animatable Mob property.'
                f"{hint} Available properties are: "
                f"{', '.join(sorted(settable))}."
            )

    def set_non_recursive(self, **kwargs) -> Mob:
        """Set attributes on this Mob only, leaving its children untouched.

        The non-propagating counterpart of :meth:`~.Mob.set`. Use it when a
        parent's own value should change while its children keep theirs -- for
        instance recoloring a Group's frame without recoloring its contents.

        Animation
        ---------
        Recorded as an animation: every attribute given moves to its new value
        together inside a :class:`~.Sync`, over the current context's runtime
        (1 second by default).

        Parameters
        ----------
        **kwargs
            Animatable attribute names and their target values, e.g.
            ``mob.set_non_recursive(color=BLUE, opacity=0.5)``.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.
        """
        prs = self._prevent_recursive_sets
        self._prevent_recursive_sets = True
        # Restored however ``set`` exits: left on after a caught error (a
        # misspelt name, an out-of-range value), every later transform of
        # this Mob would silently stop carrying its children.
        try:
            self.set(**kwargs)
        finally:
            self._prevent_recursive_sets = prs
        return self

    def set(self, **kwargs) -> Mob:
        """Set several animatable attributes at once, as one animation.

        The attributes change together rather than one after another, which is
        what you want for a single visual beat: ``mob.set(location=RIGHT,
        color=BLUE)`` slides and recolors in the same second, where two separate
        statements would take two seconds inside a :class:`~.Seq`.

        Animation
        ---------
        Recorded as an animation: all the writes go into one :class:`~.Sync`
        spanning the current context's runtime (1 second by default). Changes
        propagate to descendants; use :meth:`~.Mob.set_non_recursive` if they
        should not.

        Parameters
        ----------
        **kwargs
            Animatable attribute names and their target values, e.g. ``location``,
            ``color``, ``opacity``, ``glow``, ``scale_coefficient``.

        Returns
        -------
        :class:`~.Mob`
            This Mob, so calls can be chained.

        Raises
        ------
        AttributeError
            If a name is not an animatable attribute of this Mob. The message
            lists the ones that are.

        Examples
        --------
        Move a square to the right and change its color to blue:

        .. algan:: Example1MobSet

            from algan import *

            mob = Square().spawn()
            mob.set(location=ORIGIN+RIGHT, color=BLUE)

            Scene.save_video()

        """
        _reject_context_kwargs(kwargs)
        self._check_properties_are_valid(kwargs.keys())
        with Sync(animation_manager=self.animation_manager):
            for key, value in kwargs.items():
                self.__setattr__(
                    key, value
                )  # Calls the property setters, which handle animation and recursion
        return self

    def on_create(self):
        """Play this Mob's spawn-in animation: a fade from transparent.

        Called by :meth:`~.Animatable.spawn` when ``animate=True``. Override it in
        a subclass to give a Mob its own entrance; the override should record its
        animation the same way, and is free to ignore opacity entirely.

        Animation
        ---------
        Recorded as an animation over the current context's runtime (1 second by
        default). The opacity write is non-recursive, so descendants run their own
        ``on_create``.
        """
        opacity = self.opacity
        with Seq(animation_manager=self.animation_manager):
            prs = self._prevent_recursive_sets
            self._prevent_recursive_sets = True
            try:
                with Off(animation_manager=self.animation_manager):
                    self.opacity = 0
                self.opacity = opacity
            finally:
                self._prevent_recursive_sets = prs

    # Spawning a subtree records this entrance once for the whole set rather
    # than once per Mob (Animatable._collated_fade_in). The marker is what
    # says "this hook is a plain opacity write, so it can be collated"; an
    # override does not inherit it and keeps its own per-Mob call.
    on_create._algan_collatable_hook = True

    def on_destroy(self):
        """Play this Mob's despawn animation: a fade to transparent.

        Called by :meth:`~.Animatable.despawn` when ``animate=True``. Override it
        in a subclass to give a Mob its own exit.

        Animation
        ---------
        Recorded as an animation over the current context's runtime (1 second by
        default).
        """
        self.opacity = torch.tensor((0.0,)).view(1)

    # See on_create: despawning a subtree collates these into one recorded
    # animation. Note this write is *recursive*, so before collation a Mob at
    # depth d had its rows written d+1 times over -- once by every ancestor's
    # exit as well as its own.
    on_destroy._algan_collatable_hook = True

    def _member_offsets(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Each batch member's row count and first row, and the rows in all.

        Computed once per ``parent_batch_sizes`` tensor and kept beside it.
        The tensor is never written in place -- every change assigns a new
        one -- so its identity is the cache key, and a view, which shares its
        source's tensor (``Animatable.__deepcopy__``), shares these too.
        """
        pbs = self.parent_batch_sizes
        cached = self.__dict__.get("_member_offsets_cache")
        if cached is not None and cached[0] is pbs:
            return cached[1]
        if self.singleton_batch_indexing and len(pbs) == 1:
            # The compressed encoding: one entry holding the member count,
            # every member one row.
            sizes = torch.ones((int(pbs.item()),), dtype=torch.long)
        else:
            sizes = pbs
        long_sizes = sizes.to(torch.long)
        offsets = (
            sizes,
            long_sizes.cumsum(0) - long_sizes,
            int(long_sizes.sum()),
        )
        self.__dict__["_member_offsets_cache"] = (pbs, offsets)
        return offsets

    def _set_data_sub_inds(self, data_sub_inds: list[int] | slice):
        """Internal: restrict this Mob to a subset of a batched Mob's rows.

        This is the machinery behind indexing (``mob[2]``, ``mob[1:4]``); prefer
        :meth:`~algan.animatable_base.mob.Mob.__getitem__`, which sets this up for
        you. The sub-indices
        select which elements of the shared attribute data this Mob reads and
        writes, and are applied to its children too.

        Parameters
        ----------
        data_sub_inds
            The indices or slice to apply to the batch dimension of the
            shared data tensors.

        """
        # Only the row count is read, so the rows are not copied out.
        rows = self.get_animated_attribute("location", copy=False).shape[1]
        self.batch_size = max(self.batch_size, rows)
        if self.parent_batch_sizes is not None:
            sizes, starts, total = self._member_offsets()
            if total != self.batch_size:
                raise RuntimeError(
                    f"split_with_sizes expects split_sizes to sum exactly to "
                    f"{self.batch_size}, but got split_sizes={sizes.tolist()}"
                )
            # The rows of each selected member, in selection order: exactly
            # ``torch.arange(batch_size).split(sizes)`` indexed by the
            # selection, but built from the selected members' offsets alone,
            # so a view costs time proportional to the view, not to the pack.
            sub_pbs = sizes[data_sub_inds]
            sub_sizes = sub_pbs.to(torch.long)
            sub_starts = starts[data_sub_inds]
            if len(sub_sizes) == 1:
                start, size = sub_starts.item(), sub_sizes.item()
                data_sub_inds = torch.arange(start, start + size)
            else:
                count = int(sub_sizes.sum())
                # Each row is its member's start plus its place among the
                # selected rows, less the rows selected before that member.
                data_sub_inds = torch.arange(count) + torch.repeat_interleave(
                    sub_starts - (sub_sizes.cumsum(0) - sub_sizes),
                    sub_sizes,
                    output_size=count,
                )
        else:
            sub_pbs = self.parent_batch_sizes
        self.data_sub_inds = data_sub_inds
        self.parent_batch_sizes = sub_pbs
        for c in self.children:
            c._set_data_sub_inds(data_sub_inds)
        # A pack's members need not all have parts: a leaf packed beside
        # members that have some selects no rows of the packed parts. That
        # level of the view would hold nothing, and reading it fails, so the
        # view leaves it out.
        if any(_selects_no_rows(c) for c in self.children):
            self.children[:] = [c for c in self.children if not _selects_no_rows(c)]
            self._note_hierarchy_change()

    def __bool__(self) -> bool:
        """A Mob is always truthy, however many batch members it has.

        Without this, ``bool(mob)`` falls back to ``__len__``, and an unbatched
        Mob reports zero members -- so ``if mob:`` skipped a perfectly good
        Square while a batched ``Text`` passed, which is not a distinction any
        script means to draw. A Mob exists; whether it has parts is
        :func:`len`'s question.
        """
        return True

    def __len__(self):
        """Number of logical objects in this Mob's batch, or 0 if it is not batched."""
        parent_batch_sizes = getattr(self, "parent_batch_sizes", None)
        if parent_batch_sizes is None:
            return 0
        # A packer that gives every member exactly one row records the count
        # compressed into a single entry, which _set_data_sub_inds expands on
        # the first index. Reading shape[-1] off that reports 1 member however
        # many there are -- the reason Tex carries its own __len__.
        if getattr(self, "singleton_batch_indexing", False) and (
            parent_batch_sizes.shape[-1] == 1
        ):
            return int(parent_batch_sizes.item())
        return parent_batch_sizes.shape[-1]

    def __getitem__(self, item: int | slice) -> Mob:
        """Get part of a batched Mob by index or slice, as a Mob.

        ``text[0]`` is the first glyph, ``text[1:4]`` the next three -- animate
        them and only those parts move. The result is a **view**: it shares the
        original's animation data and identity, so animating the slice animates
        the original's parts, and it shares the original's lifespan rather than
        needing its own spawn.

        Animation
        ---------
        Not animated: indexing only creates the view. Animate the returned Mob to
        move the parts it covers.

        Parameters
        ----------
        item
            Index of a single part, or a slice selecting several.

        Returns
        -------
        :class:`~.Mob`
            A Mob covering the selected parts, sharing data with this one.
        """
        if len(self) == 0:
            raise TypeError("Mob object is not iterable")
        return self._view_of_members(item)

    def _view_of_members(self, item):
        """The view ``self[item]`` gives a batched Mob, whatever ``[]`` means to
        its class: a Manim-compat Mob that a morph packed still answers ``[]``
        by Manim's rules.
        """
        # Every packed level works out its member offsets once, here on the
        # source, for each of its views to share. A plain walk of the levels
        # the view restricts (_set_data_sub_inds): each view bumps the
        # hierarchy version, so get_descendants() would rebuild every time.
        levels = [self]
        while levels:
            part = levels.pop()
            if part.parent_batch_sizes is not None:
                part._member_offsets()
            levels.extend(part.children)
        # Clone the mob without cloning its data, but recursively for children structure
        cloned_mob = self.clone(
            add_to_scene=False, clone_data=False, recursive=True, spawn=False
        )
        # Set the data sub-indices for the cloned mob to point to the desired batch elements
        index = integer_or_none(item)
        cloned_mob._set_data_sub_inds(item if index is None else [index])
        return cloned_mob


def _selects_several_members(mob: Mob, rows: torch.Tensor) -> bool:
    return getattr(mob, "data_sub_inds", None) is not None and rows.shape[-2] > 1


def _selects_no_rows(mob: Mob) -> bool:
    inds = getattr(mob, "data_sub_inds", None)
    return isinstance(inds, torch.Tensor) and inds.numel() == 0


def _opt_disabled_replay_bodies() -> bool:
    """``ALGAN_OPT_DISABLE=replaybodies``: the replayed bodies' read shortcuts off."""
    from algan.animation_timeline.timeline import _opt_disabled

    return _opt_disabled("replaybodies")


def _replays_plain_tensors(mob: Mob, value) -> bool:
    """Whether a replayed function body may compute on ``value`` as a plain tensor.

    True for a tensor subclass (a recorded :class:`~algan.constants.color.Color`)
    while frames are being replayed from the timeline, where the body's result
    only ever lands in timeline rows: the subclass changes no value, only how
    slowly each op dispatches. Authoring keeps the subclass, as does
    ``ALGAN_OPT_DISABLE=replaybodies``.
    """
    return (
        isinstance(value, torch.Tensor)
        and mob.scene.timeline_manager._active_replay_event is not None
        and not _opt_disabled_replay_bodies()
    )


# Verb methods that read like animatable attributes. ``mob.rotate = 90`` is the
# same mistake ``mob.scale = 2`` is (see _GuardedMethod): a plain method would
# be shadowed by the assignment, changing nothing about the render and breaking
# every later call. ``scale`` is guarded at its own definition because it is
# defined on this class; these are inherited from the mixins, so they are
# wrapped here, where the whole set is visible in one place.
_GUARDED_VERB_METHODS = {
    "move": (
        "'move' is a method, not an attribute -- 'mob.move = RIGHT' would set a "
        "tensor on the Mob and move nothing. Use mob.move(RIGHT) to displace "
        "the Mob, or assign the animatable attribute mob.location directly."
    ),
    "move_to": (
        "'move_to' is a method, not an attribute -- 'mob.move_to = ORIGIN' "
        "would set a tensor on the Mob and move nothing. Use "
        "mob.move_to(ORIGIN), or assign the animatable attribute mob.location "
        "directly."
    ),
    "rotate": (
        "'rotate' is a method, not an attribute -- 'mob.rotate = 90' would set "
        "an int on the Mob and rotate nothing. Use mob.rotate(90) to turn the "
        "Mob about its own center, or assign the animatable attribute "
        "mob.basis directly."
    ),
    "become": (
        "'become' is a method, not an attribute -- 'mob.become = other' would "
        "set a Mob on the Mob and transform nothing. Use mob.become(other)."
    ),
    "spawn": (
        "'spawn' is a method, not an attribute -- 'mob.spawn = True' would set "
        "a bool on the Mob and show nothing. Use mob.spawn(), and "
        "mob.is_spawned() to ask whether it is already in the video."
    ),
    "despawn": (
        "'despawn' is a method, not an attribute -- 'mob.despawn = True' would "
        "set a bool on the Mob and remove nothing. Use mob.despawn(), and "
        "mob.is_despawned() to ask whether it has already left the video."
    ),
}

for _name, _message in _GUARDED_VERB_METHODS.items():
    setattr(Mob, _name, _GuardedMethod(getattr(Mob, _name), _message))
del _name, _message

# Names a reader arriving from another engine assigns as if they were Mob
# attributes. ``width``, ``height`` and ``size`` are deliberately NOT guarded:
# Cuboid, Cone, Cylinder, Cube, RectAreaLight and others legitimately carry
# them, and a data descriptor on this class would shadow those subclasses'
# instance attributes.
_GUARDED_ATTRIBUTE_NAMES = {
    "position": (
        "'position' is not a Mob attribute -- assigning it would set a value "
        "nothing reads. Use the animatable attribute `location` "
        "(mob.location = ...), or mob.move_to(...)."
    ),
    "pos": (
        "'pos' is not a Mob attribute -- assigning it would set a value "
        "nothing reads. Use the animatable attribute `location` "
        "(mob.location = ...), or mob.move_to(...)."
    ),
    "rotation": (
        "'rotation' is not a Mob attribute -- assigning it would set a value "
        "nothing reads. Use mob.rotate(angle, axis), or assign the "
        "animatable attribute `basis`."
    ),
    "alpha": (
        "'alpha' is not a Mob attribute -- assigning it would set a value "
        "nothing reads. Use the animatable attribute `opacity` "
        "(mob.opacity = 0.5)."
    ),
    "visible": (
        "'visible' is not a Mob attribute -- assigning it would set a value "
        "nothing reads. Use mob.spawn() / mob.despawn() to add or remove the "
        "Mob from the video, or the `opacity` attribute to fade it."
    ),
    "colour": (
        "'colour' is not a Mob attribute -- assigning it would set a value "
        "nothing reads. Algan spells it `color` (mob.color = BLUE)."
    ),
}
for _name, _message in _GUARDED_ATTRIBUTE_NAMES.items():
    setattr(Mob, _name, _GuardedName(_name, _message))
del _name, _message


Mob.__init__ = _record_construction_names(Mob.__init__)


# Public names the library itself attaches to a Mob after construction. They are
# not user typos, whatever they resemble. Derived by linting a broad record-only
# scene with the near-miss gate off (see the lint tests); keep this short.
_LIBRARY_SET_ATTRS: frozenset[str] = frozenset(
    {
        # MobMaterialsMixin.set_material / set_shader / set_fragment_shader
        # store these on the instance after construction.
        "material",
        "shader_specific_param_names",
    }
)

# Wrong spellings with a working alternative. Applied only where the Mob's own
# class does not define the name, so ``Prism.width`` is never flagged. ``shader``
# is set by construction on most Mobs, so an assignment overwrites an existing
# key and is invisible to a names-added-after-construction scan; it is reported
# only where construction did not set it. ``material`` is library-set (see
# ``_LIBRARY_SET_ATTRS``) and cannot be told from a user assignment.
_WRONG_SPELLINGS = {
    "width": "scale_to_width(...)",
    "height": "scale_to_height(...)",
    "size": "scale(...) or set_scale(...)",
    "fill_color": "`color`",
    "fill_colour": "`color`",
    "colour": "`color`",
    "loc": "`location`",
    "shader": "set_shader(...) before spawning",
}

_CLASS_NAMES_CACHE: dict = {}


def _class_declared_names(cls):
    """Every name any class in ``cls``'s MRO declares: class attributes,
    properties, descriptors, methods and annotations.
    """
    names = _CLASS_NAMES_CACHE.get(cls)
    if names is None:
        found = set()
        for klass in cls.__mro__:
            found.update(vars(klass))
            found.update(getattr(klass, "__annotations__", None) or ())
        names = _CLASS_NAMES_CACHE[cls] = frozenset(found)
    return names


def _class_known_targets(cls):
    """Public names worth suggesting for ``cls``: its attributes and methods,
    leaving out the guarded names (assigning those raises).
    """
    key = (cls, "targets")
    names = _CLASS_NAMES_CACHE.get(key)
    if names is None:
        found = set()
        for klass in cls.__mro__:
            for n, v in vars(klass).items():
                if not n.startswith("_") and not isinstance(v, _GuardedName):
                    found.add(n)
        names = _CLASS_NAMES_CACHE[key] = frozenset(found)
    return names


def find_unknown_mob_attributes(mobs, *, gate=True):
    """Instance attributes on ``mobs`` that look like a mistaken attempt to set
    an Algan attribute, as ``(class_name, attribute, advice)`` tuples (one per
    class name and attribute, in discovery order).

    ``gate=False`` drops the near-miss requirement and reports every name set
    after construction; it exists to audit what the library itself attaches.
    Never raises.
    """
    found = {}
    for mob in mobs:
        try:
            d = mob.__dict__
            snap = d.get("_ctor_names")
            if snap is None or len(d) <= len(snap):
                continue
            cls = type(mob)
            accessor_attrs = d.get("_accessor_attrs", ())
            for name in d:
                if name in snap or name[:1] == "_" or name in _LIBRARY_SET_ATTRS:
                    continue
                kind, _, attr = name.partition("_")
                if kind in ("set", "get") and attr in accessor_attrs:
                    # A ``set_<attr>``/``get_<attr>`` built on first use and
                    # kept on the instance (Animatable._generated_accessor).
                    continue
                if (cls.__name__, name) in found:
                    continue
                if name in _class_declared_names(cls):
                    continue
                advice = _unknown_attribute_advice(mob, cls, name)
                if advice is None and gate:
                    continue
                found[(cls.__name__, name)] = advice or ""
        except Exception:  # noqa: BLE001 - a diagnostic must never abort a render
            continue
    return [(c, n, a) for (c, n), a in found.items()]


def _unknown_attribute_advice(mob, cls, name):
    hint = _WRONG_SPELLINGS.get(name)
    if hint is not None:
        return f"Use {hint} instead."
    if name[-1:].isdigit():
        return None
    known = set(_class_known_targets(cls))
    known.update(a for a in getattr(mob, "animatable_attrs", ()) if a[:1] != "_")
    known.discard(name)
    close = difflib.get_close_matches(name, sorted(known), n=1, cutoff=0.8)
    if close:
        return f"Did you mean `{close[0]}`?"
    return None


def warn_unknown_mob_attributes(scene, stacklevel=None):
    """Warn once per (class name, attribute) about attributes set on a Scene's
    Mobs that look like typos of Algan attributes. O(number of Mobs); safe to
    call on every render job -- pairs already reported for ``scene`` are not
    repeated. Never raises.
    """
    from algan.errors import _UnknownMobAttributeWarning, _user_stacklevel

    try:
        warned = scene.__dict__.setdefault("_unknown_attr_warned", set())
        mobs = [
            getattr(scene, "camera", None),
            *(getattr(scene, "light_sources", None) or ()),
            *(getattr(scene, "actors", None) or ()),
        ]
        fresh = [
            item
            for item in find_unknown_mob_attributes(m for m in mobs if m is not None)
            if item[:2] not in warned
        ]
        level = stacklevel or _user_stacklevel()
    except Exception:  # noqa: BLE001 - a diagnostic must never abort a render
        return
    # Outside the try: a user who escalates warnings to errors asked for that.
    for cls_name, name, advice in fresh:
        warned.add((cls_name, name))
        warnings.warn(
            f"`{name}` was set on a {cls_name} but is not an Algan "
            f"attribute, so it changed nothing in the video. {advice}",
            _UnknownMobAttributeWarning,
            stacklevel=level,
        )

"""The :class:`~algan.scene.Scene` -- the unit of authoring and rendering.

A Scene owns everything an animation needs: its actors, its camera and lights,
**its own** timeline, animation and audio managers, its video settings, and the
render loop it inherits from :class:`~algan.render_loop.RenderLoopMixin`. Two
Scenes in one process share nothing, so they can be authored and rendered
independently.

Authoring is lazy. Running a script records events on the Scene's timeline;
nothing is computed until :meth:`Scene.save_video` or :meth:`Scene.save_frame`
materializes that recording in batches of frames, builds render primitives and
renders them. Both return a
:class:`~algan.utils.algan_utils.RenderResult`.

``save_video`` leaves the Scene exactly as authored by default (``reset=False``):
Mobs stay spawned, the timeline keeps its recording, and you can render again --
including a preview taken from inside a ``with`` block that has not finished yet.
Pass ``reset=True`` for the destructive behaviour a per-run harness wants.

:class:`active_scene_method` is why ``Scene.save_video(...)`` and
``scene.save_video(...)`` are the same call: accessed on an instance it binds to
it, accessed on the class it resolves the active Scene. Class-level access still
reports the real signature, so ``help()`` and autodoc work.

The active-Scene stack itself lives in
:class:`~algan.scene_manager.SceneManager`, the one singleton in Algan.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import os
import sys
from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING

from algan.animation_timeline.animation_contexts import (
    AnimationManager,
    Seq,
    Sync,
    _reject_context_kwargs,
    _reject_invalid_runtime,
    animation_manager_context,
)
from algan.animation_timeline.timeline import TimelineManager
from algan.constants.color import Color, InvalidColorError, to_color
from algan.constants.spatial import *
from algan.errors import AlganConfigurationError
from algan.logging.logger import get_logger

# EmptySceneWarning and write_frames_from_queue moved to render_loop.py;
# re-exported here for backwards compatibility.
from algan.render_loop import (  # noqa: F401
    EmptySceneWarning,
    RenderLoopMixin,
    write_frames_from_queue,
)
from algan.scene_manager import SceneManager
from algan.settings import SETTINGS
from algan.settings.video_settings import VideoSettings
from algan.sound.audio_effect import AudioManager
from algan.taichi_compat import is_compiler_func
from algan.utils.file_utils import _decode_pil_image, get_image, resolve_asset_path
from algan.utils.manim_names import missing_scene_attribute
from algan.utils.python_utils import callable_signature

logger = get_logger()

if TYPE_CHECKING:  # algan_utils imports Scene, so only for annotations.
    from algan.utils.algan_utils import RenderResult
    from algan.viewer.viewer import ViewerHandle


class active_scene_method:
    """Bind to an instance, or resolve the active Scene when called on Scene.

    ``scene.save_video(...)`` renders ``scene``; ``Scene.save_video(...)``
    renders whichever Scene is currently active.  Class-level access reports
    the signature with ``self`` removed so ``help()``, IDE tooltips and Sphinx
    autodoc show the real parameters instead of ``(*args, **kwargs)``.
    """

    def __init__(self, function):
        self.function = function
        wraps(function)(self)
        signature = inspect.signature(function)
        self._unbound_signature = signature.replace(
            parameters=list(signature.parameters.values())[1:]
        )
        self._class_accessor = None

    def __get__(self, instance, owner):
        if instance is not None:
            return self.function.__get__(instance, owner)

        if self._class_accessor is None:
            function = self.function

            @wraps(function)
            def call_on_active_scene(*args, **kwargs):
                scene = SceneManager.instance().current_scene
                return function(scene, *args, **kwargs)

            # ``wraps`` sets __wrapped__, which would otherwise make
            # inspect.signature report the bound-method ``self`` parameter.
            call_on_active_scene.__signature__ = self._unbound_signature
            self._class_accessor = call_on_active_scene
        return self._class_accessor


#: How many times this process has been asked to produce something a user can
#: look at -- a video, a still, or a viewer session. Counted so a runner can
#: tell a script that rendered from one that only built a Scene and stopped:
#: `algan render` on a script with no ``save_video()`` in it otherwise exits 0
#: having written nothing and said nothing. Never reset, so a runner takes the
#: count before the script and compares after.
_RENDERS_REQUESTED = 0


def renders_requested() -> int:
    """The number of renders this process has been asked for so far."""
    return _RENDERS_REQUESTED


def _note_render_requested() -> None:
    global _RENDERS_REQUESTED
    _RENDERS_REQUESTED += 1


#: How many Scenes this process has constructed, the lazily created default one
#: included -- which any Mob construction or ``Scene.foo()`` call brings into
#: being. Never reset, like ``_RENDERS_REQUESTED``.
_SCENES_CREATED = 0


def scenes_created() -> int:
    """The number of Scenes this process has constructed so far."""
    return _SCENES_CREATED


def script_exit_status(exiting: SystemExit) -> int:
    """The status a script's ``SystemExit`` gives its process, as Python does.

    ``None`` is success and an int is the status. Anything else is a message,
    as in ``sys.exit("could not find data.csv")``, which the interpreter prints
    on stderr before exiting with 1. So does this: a runner that catches the
    exit to keep running would otherwise end the run failed, without the
    reason the script gave.
    """
    code = exiting.code
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    # As the interpreter does, a message that cannot be printed -- its __str__
    # raises, or stderr is closed -- still exits with 1.
    with contextlib.suppress(Exception):
        print(code, file=sys.stderr)
    return 1


def _neither_color_nor_image(path, not_a_color):
    """The refusal of a background string that is no color and no image file."""
    error = AlganConfigurationError(
        f"background {path!r} is neither a color Algan recognises nor the path "
        f"of an image file that exists. Pass a Color such as BLUE, a hex string "
        f"('#101820'), or the path of an image to use as the background."
    )
    error.__cause__ = not_a_color
    return error


def _coerce_background(background):
    """``background`` as the Scene stores it, refusing one it cannot draw.

    Stored as given, an ``(r, g, b)`` tuple, a list or a hex int -- colors
    everywhere else in Algan -- failed once the render began, with
    ``'tuple' indices must be integers or slices, not tuple``; and a callable
    taking other than ``(x, y, time)`` failed as the first frame's background
    was filled. A path object failed there too, and is the string of its path.
    A string is left to :meth:`Scene.set_background`, which reads it as a color
    or else as an image path, once it is known to be one or the other.
    """
    if isinstance(background, os.PathLike):
        background = os.fspath(background)
    if isinstance(background, str):
        try:
            to_color(background)
        except InvalidColorError as not_a_color:
            if not Path(background).exists():
                raise _neither_color_nor_image(background, not_a_color) from not_a_color
        return background
    if hasattr(background, "getbands") and hasattr(background, "convert"):
        # A PIL image, told by its methods so as not to import PIL.
        raise AlganConfigurationError(
            "background is a PIL image, which Algan does not read as one. Save "
            "it to a file and pass the file's path, which is scaled to the "
            "frame."
        )
    if callable(background):
        try:
            # Not following __wrapped__: the call binds to the outermost signature.
            signature = callable_signature(background, follow_wrapped=False)
        except (TypeError, ValueError):
            # A builtin or a Taichi func may not say what it takes; the call
            # itself will.
            return background
        try:
            signature.bind(None, None, None)
        except TypeError as error:
            raise AlganConfigurationError(
                f"The background callable cannot be called as "
                f"background(x, y, time): {error}. Algan calls it with the "
                f"pixel grids x and y and the frames' times; see "
                f"Scene.set_background."
            ) from None
        return background
    if isinstance(background, (int, float, tuple, list)):
        color = to_color(background)
        if not torch.is_tensor(color):
            raise AlganConfigurationError(
                f"background {background!r} is not a color. Give a Color such "
                f"as BLUE, a hex string or int such as '#112233' or 0x112233, "
                f"or 3 to 5 channels in [0, 1] such as (0.1, 0.2, 0.3)."
            )
        return color
    return background


def warn_if_nothing_rendered(
    script_path, renders_before: int, scenes_before: int | None = None
) -> bool:
    """Say so, on stderr, if a script ran to completion and rendered nothing.

    Algan is lazy: a script builds a Scene and only ``save_video`` turns it
    into a file. A script that forgets the last line therefore runs perfectly,
    writes nothing, and exits 0 -- and the user is left looking for an output
    file that was never going to exist. Called by the runners that exist to
    produce one.

    ``scenes_before``, when given, is :func:`scenes_created` at the start of
    the run, and a run that constructed no Scene since is not told anything: it
    authored nothing, so it imported Algan for something else (a constant, a
    colour, a helper) and was never going to render. A plain ``python
    script.py`` passes it; the runners whose whole job is to render do not.

    Returns whether the message was printed.
    """
    if renders_requested() > renders_before:
        return False
    if scenes_before is not None and scenes_created() <= scenes_before:
        return False
    script = Path(str(script_path))
    print(
        f"[algan] {script.name} finished without rendering anything: it never "
        f"called Scene.save_video(), Scene.save_frame() or Scene.view(). "
        f"Algan records animations as the script runs and renders only when "
        f'asked -- add `Scene.save_video("{script.stem}")` at the end of the '
        f"script.",
        file=sys.stderr,
    )
    return True


def _names_several_timestamps(at) -> bool:
    """Whether ``save_frame``'s ``at`` asks for several stills, not one.

    A 0-d tensor or array has ``__len__`` but holds one number, and a string
    is a sequence of characters rather than of timestamps.
    """
    if at is None or isinstance(at, (str, bytes)) or getattr(at, "ndim", 1) == 0:
        return False
    return hasattr(at, "__len__")


class _SceneType(type):
    """Lets ``Scene.play`` say what Algan writes instead, as ``scene.play`` does."""

    def __getattr__(cls, name):
        raise AttributeError(missing_scene_attribute(cls.__name__, name))


class Scene(RenderLoopMixin, metaclass=_SceneType):
    """The container that turns recorded animations into rendered video.

    A Scene owns its actor registry, camera, lights, timeline, animation
    contexts, audio state, and render loop. Creating one pushes it onto the
    process-global :class:`~algan.scene_manager.SceneManager` stack, making it
    the destination for mobs constructed without an explicit ``scene``.

    Rendering (:meth:`~algan.render_loop.RenderLoopMixin.get_frames`, from
    :class:`~algan.render_loop.RenderLoopMixin`) proceeds in batches of frames
    sized to the memory budget: for each batch this scene's timeline
    materializes every actor's animated state at the batch's frame times,
    actors produce render primitives, and the ray tracer renders and
    post-processes the frames, which are streamed to the video writer. Batch
    preparation for the next batch runs concurrently on a worker thread
    (``ALGAN_PREFETCH_BATCHES=0`` disables).

    Parameters
    ----------
    video_settings
        Resolution / fps / quality settings (see
        :mod:`algan.settings.video_settings`). Defaults to ``None``, meaning
        ``SETTINGS.video`` as it is when each render starts, so a later
        ``SETTINGS.video.set(...)`` still applies; settings given here are kept
        instead.
    background
        What the Scene is drawn on: a color, an image tensor, or a procedural
        callable. A Taichi ``@ti.func`` uses the scalar ``(x, y, time) ->
        color`` contract and is evaluated at render time. Python callables
        passed through the render APIs receive broadcastable Torch tensors;
        the direct constructor calls a Python callable once, with a
        coordinate grid. Defaults to ``None``, meaning
        ``SETTINGS.style.background``. It is the same background
        :meth:`~.Scene.set_background` sets and ``save_video(background=...)``
        overrides for one render.
    scene_initializer
        Callable run with the Scene on (re)creation. Defaults to ``None``,
        meaning the one :meth:`~algan.scene_manager.SceneManager.set_scene_class`
        set: by default, spawning the camera and a point light.
    premultiplied_over
        Export transparent frames for linear-light over compositing, keeping
        glow additive. Defaults to False. See :meth:`~.Scene.set_premultiplied_over`
        for the required color settings and consumer interpretation.
    """

    def __getattr__(self, name):
        raise AttributeError(missing_scene_attribute(type(self).__name__, name))

    def __init__(
        self,
        video_settings: VideoSettings | None = None,
        background: Color | str | os.PathLike | torch.Tensor | Callable | None = None,
        scene_initializer=None,
        *,
        premultiplied_over: bool = False,
    ):
        global _SCENES_CREATED
        _SCENES_CREATED += 1
        self.set_premultiplied_over(premultiplied_over)
        chose_video_settings = video_settings is not None
        chose_background = background is not None
        if video_settings is None:
            video_settings = SETTINGS.video
        if background is None:
            # The documented default. ``style.frame`` stood here, so a still
            # (which renders the stored background) drew ``style.frame`` while
            # save_video drew ``style.background``.
            background = SETTINGS.style.background
        self.set_video_settings(video_settings)
        # Whether this Scene was *given* its settings, or merely started from
        # the process-wide ones. Only the first kind outranks a later
        # ``SETTINGS.video`` change at render time; see _resolve_video_settings.
        self._video_settings_explicit = chose_video_settings
        self.current_time = 0
        self.min_time = 0
        self.max_time = 0
        self.background_is_set = False
        # Preserve the legacy direct-Scene constructor callback while leaving
        # a Taichi func deferred: a @ti.func can only be called from a kernel.
        if callable(background) and not is_compiler_func(background):
            background = background(
                torch.stack(
                    (
                        torch.arange(self.num_pixels_screen_height)
                        .view(-1, 1)
                        .expand([-1, self.num_pixels_screen_width]),
                        torch.arange(self.num_pixels_screen_width)
                        .view(1, -1)
                        .expand([self.num_pixels_screen_height, -1]),
                    ),
                    -1,
                )
            )
        # Construction and set_background accept the same color/image strings.
        # Remember an explicit choice so render defaults cannot overwrite it,
        # including after reset; an implicit frame still defers to defaults.
        self.set_background(background)
        background = self.background_frame
        self._initial_background_frame = background
        self._initial_background_is_set = chose_background
        self.background_is_set = chose_background
        self.actors = []
        self.effects = []
        self.camera = None
        self.light_sources = []
        # Set by use_manim_defaults(): mirrors imported Manim geometry in z, so
        # Manim's +z-toward-viewer convention lands the right way round in
        # Algan's, where -z faces the viewer. Read by ManimMob at construction.
        self.scene_times = [[self.current_time, self.current_time]]
        depth_source = SETTINGS.style.frame if callable(background) else background
        self.background_depths = torch.full_like(
            depth_source[..., :1],
            dtype=torch.get_default_dtype(),
            fill_value=1e12,
        )
        self.animation_off = False
        self.context_max_time = 0
        self.environment_map = None
        self.environment_map_is_srgb = False
        self.environment_intensity = 1.0
        self.environment_ambient = True
        self.priority = 0
        self.id_count = 0
        self.allow_new_actors = True
        self.animate_scene_clear = False
        # Each render builds its own arena, sized by
        # SETTINGS.computing.rendering_memory_fraction, and clears this again
        # when it finishes.
        self.memory = None
        self._project_run = None
        self._suppress_automatic_transcript = False

        # Every Scene is a self-contained authoring universe.  Mobs always use
        # these references after construction rather than consulting globals.
        self.timeline_manager = TimelineManager()
        self.animation_manager = AnimationManager(scene=self)
        self.audio_manager = AudioManager(scene=self)

        manager = SceneManager.instance()
        if scene_initializer is None:
            scene_initializer = type(manager)._scene_initializer or (
                lambda scene: scene
            )
        self.scene_initializer = scene_initializer
        self._terminated = False
        self._context_depth = 0
        manager.push(self)
        try:
            self._rebuild_contents()
        except Exception:
            manager.terminate(self)
            raise

    def __enter__(self):
        SceneManager.instance().push(self)
        self._context_depth += 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._context_depth = max(0, self._context_depth - 1)
        if self._context_depth == 0:
            if exc_type is None:
                SceneManager.instance().end_block(self)
            else:
                # Raising here would replace the error the block is already
                # propagating, leaving the user's own exception visible only
                # as ``__context__``.
                try:
                    SceneManager.instance().end_block(self)
                except RuntimeError as stack_error:
                    logger.warning(
                        "Could not pop the Scene at the end of its `with` "
                        "block while an exception propagated: %s",
                        stack_error,
                    )
        return False

    def _terminate(self):
        """Pop this scene from the active-scene stack and return it."""
        SceneManager.instance().terminate(self)
        return self

    @active_scene_method
    def wait(self, time: float = 1, **kwargs) -> Scene:
        """Hold the scene still for a while.

        Advances time without changing anything, leaving a pause in the video --
        room for narration, or a beat before the next animation.

        Animation
        ---------
        Recorded on the timeline: it consumes video time and nothing else.

        Parameters
        ----------
        time
            How long to wait, in seconds. Must be finite and zero or more.
            Defaults to ``1``.
        **kwargs
            Accepted only so that the timing spellings Algan does not use
            (``duration``, ``run_time``, ``rate_func``) can be answered with
            the name it does; anything else is rejected.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.

        Raises
        ------
        :class:`.AlganConfigurationError`
            If ``time`` is not a finite, non-negative number, or a keyword is
            an animation-context timing parameter (``runtime``, ``run_time``,
            ``rate_func``, ...), with the spelling to use instead.
        TypeError
            If any other keyword argument is passed.
        """
        if kwargs:
            _reject_context_kwargs(kwargs)
            raise TypeError(
                f"wait() got an unexpected keyword argument "
                f"{next(iter(kwargs))!r}. wait() takes one argument, the "
                f"number of seconds to wait."
            )
        time = _reject_invalid_runtime("time", time)
        self.animation_manager.wait(time)
        return self

    @staticmethod
    def _instance() -> Scene:
        """Internal: the Scene currently being authored.

        :meth:`~.Scene.current` is the spelling to write; this is what it calls.
        """
        return SceneManager.instance().current_scene

    @staticmethod
    def current() -> Scene:
        """Get the Scene currently being authored.

        Creates the default Scene on first use, so this never returns ``None``.

        Returns
        -------
        :class:`~.Scene`
            The active Scene.
        """
        return Scene._instance()

    @active_scene_method
    def get_camera(self):
        """Get this Scene's camera.

        Returns
        -------
        :class:`~.Camera`
            The camera, or ``None`` if the Scene has not been initialized with one.
        """
        return self.camera

    @active_scene_method
    def use_manim_defaults(
        self,
        *,
        camera: bool = True,
        shading: bool = True,
        background: bool = True,
        video_settings: bool = False,
        shape_defaults: bool = False,
        stroke_geometry: bool = True,
    ):
        """Set this Scene up the way Manim sets its scenes up.

        Call it once, before building the Scene, and geometry authored against
        Manim's conventions -- most obviously anything arriving through
        :class:`~algan.mobs.manim_mob.ManimMob` -- lands on the pixels Manim
        would have put it on: same 8-unit frame height, same perspective, same
        light position, same black background.

        Manim's frame is 8 world units tall and its ``ThreeDCamera`` sits 20
        units from the frame plane, which is a vertical field of view of
        22.62 degrees. Manim's plain 2-D camera is a flat orthographic
        projection, but the two agree exactly at ``z = 0``, so this one
        perspective camera reproduces 2-D scenes exactly and 3-D scenes with
        Manim's own perspective.

        Manim's ``OUT`` and Algan's ``OUTWARD`` are both ``+z``, so imported
        geometry needs no coordinate conversion and none is applied.

        Animation
        ---------
        Not animated: the Scene is reconfigured immediately, at the point in the
        timeline where the call happens. Call it before spawning anything.

        Parameters
        ----------
        camera
            Whether to move the camera to Manim's viewpoint and set its field of
            view. Defaults to ``True``.
        shading
            Whether to reproduce Manim's color pipeline: its single light in
            its own position, ``ManimMaterial`` as the default material for
            3-D Mobs with none of their own -- reproducing the shading Manim's
            ``get_shaded_rgb`` applies to anything flagged ``shade_in_3d``,
            which :class:`~algan.mobs.manim_mob.ManimMob` carries across so
            even a flat ``Cube`` face is lit -- no tonemapping, so a flat fill
            comes out byte-identical to Manim's, and Manim's *display-referred*
            working color space, since Manim composites alpha and antialiases
            in sRGB rather than in linear light. Defaults to ``True``.

            The color space is process-wide and changes every render, not only
            Manim-derived content, and it compiles a separate set of GPU
            kernels, so the first render after switching pays a cold compile.
            It is also effectively a **process-start** decision: the renderer
            folds it into its kernels at compile time, so switching it after
            something has already rendered in this process leaves those kernels
            in the old space while the rest of the pipeline moves to the new
            one -- a measured ~24/255 disagreement. Calling this method once at
            the top of a script, as intended, is before any render and is safe.
            To be certain in a process that renders more than once, set
            ``ALGAN_LINEAR_COLOR=0`` in the environment instead, or pass
            ``shading=False`` here and leave the space alone.
        background
            Whether to set the background to black, Manim's default. Defaults to
            ``True``.
        video_settings
            Whether to also switch the output to Manim's default 1920x1080 at 60
            fps. Defaults to ``False``, so an explicitly chosen quality preset
            survives the call. Only the *aspect ratio* affects framing.
        shape_defaults
            Whether Algan's own shapes (``Square``, ``Circle``, ...) also adopt
            Manim's default colors and stroke styling. Defaults to ``False``,
            since it changes shapes that have nothing to do with Manim.
        stroke_geometry
            Whether strokes are laid out Manim's way rather than Algan's, in
            the two respects the engines disagree on. *Placement*
            (``SETTINGS.style.border_placement``): a filled shape's stroke
            straddles its outline as Manim's does instead of running inward as
            Algan's does, which otherwise puts a Manim shape's silhouette half
            a stroke width inside where Manim draws it. *Width*
            (``SETTINGS.style.manim_stroke_width_ratio``): the compatibility
            layer converts stroke widths by the exact ``2.0202`` rather than
            Algan's round ``2``, which is otherwise 1.01% too wide. Defaults to
            ``True``. Neither changes a stroke's authored color or width, so
            both are safe for shapes that never came from Manim -- but they are
            process-wide, so pass ``False`` to leave other Scenes alone.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.

        See Also
        --------
        :class:`~algan.mobs.manim_mob.ManimMob` : Convert a Manim Mobject into a Mob.

        Examples
        --------
        .. algan:: Example1SceneUseManimDefaults

            from algan import *
            import manim

            Scene.use_manim_defaults()
            ManimMob(manim.Circle()).spawn()
            Scene.save_video()
        """
        from algan.manim_defaults import apply_manim_defaults

        return apply_manim_defaults(
            self,
            camera=camera,
            shading=shading,
            background=background,
            video_settings=video_settings,
            shape_defaults=shape_defaults,
            stroke_geometry=stroke_geometry,
        )

    @active_scene_method
    def get_light_sources(self):
        """Get this Scene's lights.

        Returns
        -------
        list[:class:`~.Light`]
            The live list of registered lights; mutating it changes the Scene.
        """
        return self.light_sources

    @active_scene_method
    def add_light(self, light):
        """Add a light to this Scene.

        Lights only affect Mobs whose material responds to light -- a
        :class:`~algan.rendering.shaders.materials.MeshBasicMaterial` looks the
        same however the scene is lit.
        Adding the same light twice does nothing.

        Animation
        ---------
        Not animated: the light exists from this point in the timeline onwards.

        Parameters
        ----------
        light
            The light to add.

        Returns
        -------
        :class:`~.Light`
            The light that was added, so it can be kept and animated.
        """
        if not hasattr(self, "light_sources"):
            self.light_sources = []
        if not any(existing is light for existing in self.light_sources):
            self.light_sources.append(light)
        return light

    @active_scene_method
    def remove_light(self, light):
        """Remove a light from this Scene.

        Removing a light that is not registered does nothing.

        Animation
        ---------
        Not animated: the light stops contributing from this point in the timeline
        onwards.

        Parameters
        ----------
        light
            The light to remove.

        Returns
        -------
        :class:`~.Light`
            The light that was passed in.
        """
        self.light_sources[:] = [
            existing for existing in self.light_sources if existing is not light
        ]
        return light

    @active_scene_method
    def clear_lights(self):
        """Remove every light from this Scene.

        Lit materials go black afterwards unless a new light or an environment map
        is added.

        Animation
        ---------
        Not animated: the lights stop contributing from this point in the timeline
        onwards.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        self.light_sources.clear()
        return self

    @active_scene_method
    def set_environment_map(self, source, intensity: float = 1.0, ambient: bool = True):
        """Light the Scene with an environment map, and show it as a backdrop.

        An equirectangular image surrounds the scene, so reflective and metallic
        materials pick up their surroundings instead of reflecting a void -- the
        cheapest way to make metal look like metal.

        The map is also the backdrop: rays that hit no geometry sample it, so it
        **replaces** ``background`` rather than sitting behind it. Only the
        camera's share of the map is visible (the frustum's solid angle; an
        orthographic camera, whose rays all look the same way, sees the one
        colour straight ahead), and the map is downsampled above 2048 texels
        wide, so bake the backdrop into it at a resolution that accounts for that
        if the backdrop carries detail.

        Animation
        ---------
        Not animated: the map applies from this point in the timeline onwards.

        Parameters
        ----------
        source
            Path to an image file, as a ``str`` or :class:`~pathlib.Path`, or an
            image tensor of shape ``[height, width, >=3]``. ``None`` removes the
            current map. A relative path is looked for in the working directory
            and then beside the running script, as every asset path is.

            An image file -- scaled to ``[0, 1]`` from its bit depth (0-255, or
            0-65535 for 16-bit greyscale) -- and an integer-dtype tensor, divided
            by 255, hold sRGB-encoded color like every other authored color, and
            are decoded to linear light when rendered, so the backdrop shows the
            image's own colors. A **float tensor is taken as authored**
            radiance and is not decoded, so values above 1 are kept: that is
            what makes a light source in the map brighter than white, which is
            the whole point of an HDR environment. Author in whatever units you
            like and use ``intensity`` to set the overall level.
        intensity
            Brightness multiplier for the map's contribution. Defaults to ``1.0``.
        ambient
            Whether the map also provides ambient light to non-reflective surfaces,
            rather than only appearing in reflections. Defaults to True.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.

        Raises
        ------
        FileNotFoundError
            If ``source`` is a path that cannot be read.
        ValueError
            If the image is not shaped ``[height, width, >=3]``.
        """
        if source is None:
            self.environment_map = None
            self.environment_map_is_srgb = False
            return self
        env = source
        from_file = False
        if isinstance(env, (str, os.PathLike)):
            import numpy as np
            from PIL import Image, UnidentifiedImageError

            # Decoded to [0, 1] the way every other image file is: RGB order,
            # alpha dropped, a greyscale source replicated across the channels,
            # and a 16-bit one kept at full precision instead of clipped.
            try:
                with Image.open(resolve_asset_path(env)) as image:
                    img = np.ascontiguousarray(_decode_pil_image(image)[..., :3])
            except (OSError, UnidentifiedImageError) as exc:
                raise FileNotFoundError(
                    f"Could not read environment map image: {os.fspath(env)}"
                ) from exc
            env = torch.from_numpy(img)
            # Already in [0, 1], and sRGB-encoded as an 8-bit source is.
            from_file = True
        if not torch.is_tensor(env):
            env = torch.tensor(env)
        # Only an integer-dtype source is 0-255. A float tensor is an authored
        # map and is kept as-is: the previous "max > 1.5 means bytes" heuristic
        # silently divided every HDR environment by 255, turning the map (and
        # therefore the whole backdrop) black with no warning.
        byte_ranged = not torch.is_floating_point(env)
        env = env.float()
        if env.dim() != 3 or env.shape[-1] < 3:
            raise AlganConfigurationError(
                "Environment map must have shape [height, width, >=3], got "
                f"{tuple(env.shape)}"
            )
        if byte_ranged:
            env = env / 255.0
        self.environment_map = env[..., :3].contiguous()
        # Bytes are sRGB-encoded, like every other authored color, and are
        # decoded at the render boundary (``tracer._environment_radiance``)
        # rather than here, so the working space in force at render time
        # decides, as it does for a Mob's colors.
        self.environment_map_is_srgb = byte_ranged or from_file
        self.environment_intensity = float(intensity)
        self.environment_ambient = bool(ambient)
        return self

    @active_scene_method
    def length_to_pixels(self, length: float, at: torch.Tensor = ORIGIN) -> float:
        """Convert a world-space length to a length in rendered pixels.

        Measured on the plane facing the camera through ``at``. Under a
        perspective camera a length further away covers fewer pixels, so the
        answer holds at that depth; the default camera sees 8 world units of
        height at the origin, as Manim's frame does.

        Parameters
        ----------
        length
            Length in world units.
        at
            Point whose depth sets the scale, shape ``(3,)``. Defaults to
            ``ORIGIN``.

        Returns
        -------
        float
            The equivalent number of pixels at the Scene's current resolution.
        """
        return length * self.num_pixels_screen_height / self._visible_height_at(at)

    def _visible_height_at(self, at):
        """World height the camera sees on the plane through ``at``."""
        return float(self.camera.visible_size_at(at).reshape(-1)[1])

    @active_scene_method
    def pixels_to_length(self, length: float, at: torch.Tensor = ORIGIN) -> float:
        """Convert a length in rendered pixels to a world-space length.

        The inverse of :meth:`~.Scene.length_to_pixels`, measured on the same
        plane.

        Parameters
        ----------
        length
            Length in pixels.
        at
            Point whose depth sets the scale, shape ``(3,)``. Defaults to
            ``ORIGIN``.

        Returns
        -------
        float
            The equivalent length in world units at the Scene's current resolution.
        """
        return length * self._visible_height_at(at) / self.num_pixels_screen_height

    def _set_current_time(self, t: float):
        """Internal: move the authoring cursor to an absolute time.

        Parameters
        ----------
        t
            New authoring time, in seconds.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        self.current_time = t
        self._update_max_time(self.current_time)
        return self

    def _increment_current_time(self, t: float):
        """Internal: advance the authoring cursor by an interval.

        Parameters
        ----------
        t
            How far to advance, in seconds.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        self._set_current_time(self.current_time + t)
        return self

    def _update_max_time(self, t: float):
        """Internal: extend the recorded end of the animation to include a time.

        The video's length is the largest time any recording reached, which is what
        this tracks.

        Parameters
        ----------
        t
            Time in seconds that must fall within the animation.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        self.context_max_time = max(self.context_max_time, t)
        self.max_time = max(self.max_time, t)
        return self

    def _set_time_to_latest(self):
        """Move the authoring cursor to the end of everything recorded so far.

        Use it after animations that ran in parallel, to carry on from the end of the
        longest one.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        self.current_time = self.max_time
        return self

    @active_scene_method
    def add_actor(self, actor):
        """Register a Mob with this Scene so it takes part in rendering.

        Mob constructors call this for you; you only need it for a Mob built with
        ``add_to_scene=False`` that you later decide to render. The parts it is
        made of, and anything attached to it, are registered with it.

        Parameters
        ----------
        actor
            The Mob to register. Ignored if the Scene is no longer accepting actors
            (during a render), or if it is registered already.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        if any(registered is actor for registered in self.actors):
            return self
        self._register_actor(actor)
        # The render loop draws actors and never walks a hierarchy, so a Text
        # registered without its glyphs draws nothing.
        register_parts = getattr(actor, "_register_hierarchy_for_render", None)
        if register_parts is not None and actor.children:
            register_parts(actor)
        return self

    def _register_actor(self, actor):
        """Register one Mob, and nothing below it.

        A Mob built while frames materialize came from an updater being
        re-executed, not from authoring. Registering it would grow the actor
        list on every frame of the render and leave the Scene different
        afterwards from how the script wrote it.
        """
        if self.allow_new_actors and not self.timeline_manager.is_replaying():
            self.actors.append(actor)
            # A clone registers each part as its source was registered
            # (Animatable.__deepcopy__), so the record has to follow a Mob that
            # is registered after it was built. The parts a morph grows are:
            # left marked unregistered, they were missing from the copy
            # ``detach_history`` hands the recorded frames to, and vanished
            # from every frame before the next ``become``.
            actor._added_to_scene = True
            if self.timeline_manager.is_running_updater():
                # ``mob.become(Line(...))`` in an updater: built to be read, not
                # shown, so never spawning it is no mistake.
                actor.__dict__["_built_by_updater"] = True

    @active_scene_method
    def add_effect(self, effect):
        """Register an audio effect with this Scene.

        The :class:`~.Audio` and :class:`~.Speech` contexts use this; the effect's own
        start time decides where it lands in the finished video.

        Parameters
        ----------
        effect
            The :class:`~.AudioEffect` to add.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        self.effects.append(effect)
        return self

    def _initialize_frames(self):
        """Internal: work out how many frames the recorded animation needs.

        Derives the frame count from the recorded runtime and the Scene's frame
        rate. Called by the render loop before rendering.
        """
        self.num_frames = int((self.max_time - self.min_time) * self.frames_per_second)
        return

    @active_scene_method
    def despawn_mobs(
        self,
        retain_history: bool = False,
        runtime: float | None = None,
        **kwargs,
    ):
        """Despawn every spawned Mob in the Scene.

        Parents are despawned before their children, so composite Mobs disappear as a
        unit rather than in pieces.

        Animation
        ---------
        Recorded as an animation: all the despawns run together inside a
        :class:`~.Sync`, over the current context's runtime (1 second by default)
        unless ``runtime`` overrides it.

        Parameters
        ----------
        retain_history
            Whether to keep the fully despawned actors whose earlier lifespan still
            has to render, and discard the rest. Defaults to False, which leaves
            ``Scene.actors`` alone. True is what a scene-ending fade wants: actors
            that never acquired a complete lifespan are dropped.
        runtime
            Seconds the despawn takes, overriding the current context. Defaults to
            ``None``, meaning use the context's runtime.
        **kwargs
            Passed to each :meth:`~.Animatable.despawn` -- notably
            ``animate=False`` to remove everything without fading.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        if runtime is None:
            self._despawn_spawned_mobs(**kwargs)
        else:
            with Seq(runtime=runtime, animation_manager=self.animation_manager):
                self._despawn_spawned_mobs(**kwargs)
        if retain_history:
            self.actors = [
                _ for _ in self.actors if (_.is_spawned() and _.is_despawned())
            ]
        return self

    def _despawn_spawned_mobs(self, **kwargs):
        """Despawn every spawned actor together, parents before children."""
        with Sync(animation_manager=self.animation_manager):
            for actor in sorted(
                self.actors, key=lambda x: x.anchor_priority, reverse=True
            ):
                if actor.is_spawned():
                    actor.despawn(**kwargs)

    @active_scene_method
    def save_audio(
        self,
        file_path: str | Path,
        sample_rate: int = 44100,
        codec: str = "pcm_s32le",
        nbytes: int = 4,
    ):
        """Mix this Scene's audio effects down to an audio file.

        Every registered effect is placed at its recorded start time and the result is
        written out. :meth:`~.Scene.save_video` does this for you; call it directly
        only when you want the audio on its own.

        Parameters
        ----------
        file_path
            Destination using the same path rules as :meth:`save_video`: a bare
            filename goes in the output directory, a missing extension becomes
            ``.wav``, and missing directories are made.
        sample_rate
            Sample rate in Hz. Defaults to ``44100``.
        codec
            FFmpeg audio codec. Defaults to ``'pcm_s32le'`` (uncompressed).
        nbytes
            Bytes per sample. Defaults to ``4``.

        Returns
        -------
        pathlib.Path or None
            The absolute path written, or ``None`` if the Scene has no audio
            effects.

        Raises
        ------
        :class:`~.AlganConfigurationError`
            If FFmpeg wrote no file, as it does for an extension that names no
            audio format it can write with ``codec``.
        """
        # Asking for the audio on its own is asking for output, as
        # save_subtitles is: without this a script ending in save_audio was
        # told at exit that it "finished without rendering anything".
        _note_render_requested()
        if len(self.effects) == 0:
            return None
        from algan.utils.algan_utils import _resolve_output_destination

        # The rules every other output follows. Written as given, a bare name
        # landed in the working directory rather than beside the video, and a
        # missing directory or extension wrote nothing at all -- FFmpeg failed
        # where nobody looked, and the path came back as if it had worked.
        destination = _resolve_output_destination(file_path, ".wav")

        clips_to_compose = []
        start_time = self.scene_times[-1][0] / self.video_settings.frames_per_second
        for audio_effect in self.effects:
            timed_clip = audio_effect.audio_clip.with_start(
                audio_effect.start_time_func() - start_time
            )
            clips_to_compose.append(timed_clip)

        from moviepy import CompositeAudioClip  # deferred: ~0.3 s of import algan

        from algan.animation_timeline.timeline import _opt_disabled
        from algan.utils.audio_utils import write_composite_audio

        audio_clip = CompositeAudioClip(clips_to_compose)
        # ``duration`` is moviepy's attribute name -- not Algan's ``runtime``.
        # As long as the video: whole frames up to the end of everything
        # recorded (the render loop's frame count), not the innermost open
        # context's unrounded end.
        fps = self.video_settings.frames_per_second
        audio_clip.duration = round(self._recorded_end_time_for_render() * fps) / fps
        # The same samples either way (write_composite_audio says why it is
        # faster); ALGAN_OPT_DISABLE=audiomix writes through moviepy for A/B.
        if _opt_disabled("audiomix") or not write_composite_audio(
            audio_clip, str(destination), fps=sample_rate, nbytes=nbytes, codec=codec
        ):
            audio_clip.write_audiofile(
                str(destination), fps=sample_rate, codec=codec, nbytes=nbytes
            )
        audio_clip.close()
        # FFmpeg's exit status goes unread by the writer, so a failure shows
        # only as a missing file.
        if not destination.exists():
            raise AlganConfigurationError(
                f"FFmpeg wrote no audio to {destination}. Check that "
                f"{destination.suffix!r} is an audio format it can write with "
                f"codec {codec!r}, such as '.wav' for the default codec."
            )
        return destination

    @active_scene_method
    def add_subcaption(
        self, content: str, duration: float = 1.0, offset: float = 0.0
    ) -> Scene:
        """Record a subtitle at the current authoring time.

        Use this for manually timed dialogue, translations or sound descriptions.
        Speech narration is included automatically by :meth:`save_subtitles`.
        Captions are exported as text files; they are not drawn into the video.

        Animation
        ---------
        Records a caption without advancing time or extending the Scene. Its
        origin follows enclosing animation contexts; duration and offset remain
        in seconds after those contexts finish. Mobs need not be spawned. Use
        ``Scene.wait(2)`` to leave two seconds for a caption on a still scene.

        Parameters
        ----------
        content
            Nonempty, literal Unicode text. Single line breaks are preserved;
            empty lines are removed because they separate subtitle cues.
        duration
            Positive, finite display duration in seconds. Defaults to ``1``.
        offset
            Finite seconds after the current authoring time; negative values
            place the caption earlier. Defaults to ``0``. Export clips captions
            to the Scene's duration, discarding those wholly outside it.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.

        Raises
        ------
        :class:`~.AlganConfigurationError`
            If text is empty or contains NUL, or timing is invalid.

        Examples
        --------
        .. code-block:: python

            from algan import Scene

            Scene.add_subcaption("The two terms cancel.", duration=2)
            Scene.wait(2)
            Scene.save_subtitles("cancellation.srt")
        """
        from algan.animation_timeline.animation_contexts import Off
        from algan.sound.subtitles import _caption_text, _seconds, _Subcaption

        text = _caption_text(content)
        duration = _seconds(duration, "Caption duration", positive=True)
        offset = _seconds(offset, "Caption offset")
        if self.timeline_manager.is_replaying():
            return self
        # A zero-length child pins this call's cursor and receives later parent
        # rescaling. The root context never exits, so cannot anchor this event.
        with Off(
            animation_manager=self.animation_manager,
            priority_level=self.animation_manager.context.priority_level,
        ) as context:
            origin = context.get_current_time()
        self.audio_manager._subcaptions.append(
            _Subcaption(text, duration, offset, origin)
        )
        return self

    @active_scene_method
    def save_subtitles(
        self,
        file_path: str | Path | None = None,
        *,
        subtitle_format: str | None = None,
        include_speech: bool = True,
        max_chars_per_line: int = 42,
        max_lines: int = 2,
        max_duration: float = 6.0,
        overwrite: bool = True,
    ) -> Path:
        r"""Write this Scene's narration and manual captions as SRT or WebVTT.

        Speech uses existing word alignment when available; otherwise timings
        within a speech clip are estimated from word lengths. Holds after speech
        remain silent. Manual captions keep their text, line breaks and duration.
        Overlapping captions remain separate cues, sorted by start time.

        Animation
        ---------
        Exports immediately without rendering, generating audio, advancing time,
        or changing the recording. Close timed contexts before the final export
        so their timing is resolved. No spawned mobs are required. Save before
        ``reset()`` if the captions are still needed.

        Parameters
        ----------
        file_path
            Destination using the same path rules as :meth:`save_video`. Defaults
            to ``None``, meaning ``SETTINGS.paths.output_filename`` with the
            subtitle extension, under the configured output directory.
        subtitle_format
            ``"srt"`` or ``"vtt"``, case insensitive. Defaults to ``None``:
            infer from the filename, or use SRT when it has no extension.
        include_speech
            Include recorded Speech narration alongside manual captions. Defaults
            to True. Set False to export only hand-authored captions.
        max_chars_per_line
            Positive character limit for wrapping speech lines. Defaults to 42.
            Single long words are kept intact. Manual captions are not rewrapped.
        max_lines
            Positive maximum lines per speech cue. Defaults to 2. Single authored
            line breaks are retained; blank lines start a new speech cue.
        max_duration
            Positive maximum seconds per speech cue, unless a single word lasts
            longer. Defaults to 6. Cue boundaries follow the spoken words.
        overwrite
            Defaults to True: replace an existing file. False returns its path
            without changing it.

        Returns
        -------
        pathlib.Path
            Absolute subtitle path. During Project-managed authoring, this call
            is suppressed; use :meth:`Project.save_subtitles <algan.project.Project.save_subtitles>`
            to export the completed project instead.

        Raises
        ------
        :class:`~.AlganConfigurationError`
            If the format, extension or grouping limits are invalid.

        Examples
        --------
        .. code-block:: python

            from algan import Scene

            Scene.add_subcaption("First line\nSecond line", duration=2)
            Scene.wait(2)
            Scene.save_subtitles("example.vtt")
        """
        from algan.project import _get_active_project_run
        from algan.sound.subtitles import (
            _scene_cues,
            _subtitle_destination,
            _SubtitleOptions,
            _write_subtitles,
        )

        options = _SubtitleOptions(
            include_speech, max_chars_per_line, max_lines, max_duration
        )
        destination, subtitle_format = _subtitle_destination(file_path, subtitle_format)
        _note_render_requested()
        if self._project_run is not None or _get_active_project_run() is not None:
            return destination
        if not overwrite and destination.exists():
            return destination
        return _write_subtitles(
            destination, _scene_cues(self, options), subtitle_format, overwrite
        )

    @active_scene_method
    def reset(self, rebuild_timeline: bool = True):
        """Empty the Scene completely and start over.

        Drops all actors, audio effects, the camera and the lights, then re-runs the
        Scene initializer, which puts the default camera and lighting back. With the
        default ``rebuild_timeline=True`` time also returns to zero and the timeline,
        animation and audio managers are rebuilt, so nothing recorded so far
        survives, and **Mob references from before the reset are invalid** and must
        not be reused. Other Scenes on the SceneManager stack are untouched.

        Animation
        ---------
        Not animated, and destructive: this discards the recording rather than
        animating anything out.

        Parameters
        ----------
        rebuild_timeline
            Whether to reset time and rebuild the timeline, animation and audio
            managers as well as the contents. Defaults to True; False rebuilds the
            contents only and leaves the recording in place.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.
        """
        from algan.utils.memory_utils import note_scene_discarded

        # What was recorded is now cyclic garbage the next render must collect.
        note_scene_discarded()
        if not rebuild_timeline:
            return self._rebuild_contents()
        self.current_time = 0
        self.min_time = 0
        self.max_time = 0
        self.context_max_time = 0
        self.id_count = 0
        self.scene_times = [[0, 0]]
        self.background_frame = self._initial_background_frame
        self.background = self._initial_background_frame
        self.background_is_set = self._initial_background_is_set
        depth_source = (
            SETTINGS.style.frame
            if callable(self.background_frame)
            else self.background_frame
        )
        self.background_depths = torch.full_like(
            depth_source[..., :1],
            dtype=torch.get_default_dtype(),
            fill_value=1e12,
        )
        self.environment_map = None
        self.environment_map_is_srgb = False
        self.environment_intensity = 1.0
        self.environment_ambient = True
        self.animation_off = False
        self.priority = 0
        self.allow_new_actors = True
        self.animate_scene_clear = False
        self.timeline_manager = TimelineManager()
        self.animation_manager = AnimationManager(scene=self)
        self.audio_manager = AudioManager(scene=self)
        return self._rebuild_contents()

    def _rebuild_contents(self):
        """Drop the Scene's contents and re-run its initializer.

        The half of :meth:`reset` that does not touch the timeline: actors, audio
        effects, the camera and the lights go, and the initializer puts the default
        camera and lighting back.
        """
        self.actors = []
        self.effects = []
        self.camera = None
        self.light_sources = []
        # The initializer below restores Algan's own camera and lighting, so the
        # Manim viewpoint is gone; drop the coordinate convention that went with it.
        with (
            SceneManager.instance().activating(self),
            animation_manager_context(self.animation_manager),
        ):
            self.scene_initializer(self)
        return self

    def _background_image_frame(self, path, not_a_color=None):
        """Load ``path`` as a full-frame background image.

        Reached when a background string did not parse as a color, so a
        missing file has to say that the string was neither -- otherwise the
        two mistakes are indistinguishable. (``not_a_color`` is None for a
        :class:`~pathlib.Path`, which can only have been meant as a file.)

        The image keeps its own resolution: a render fits it to the frame it
        makes (``RenderLoopMixin._background_fitted_to_frame``), since a
        one-off preset, the viewer or a camera view's capture can each render
        at a size other than this Scene's settings. Baked to the frame here, it
        failed every such render with "background resolution does not match
        render output".
        """
        resolved = resolve_asset_path(path)
        if not Path(resolved).exists():
            if not_a_color is None:
                raise AlganConfigurationError(
                    f"background image {os.fspath(path)!r} does not exist."
                )
            raise _neither_color_nor_image(path, not_a_color)
        # Frame buffers are bottom-up (post_process_frames flips them on the
        # way out, matching the tracer's py = height-1-row), so the background
        # rows have to be stored bottom-up too -- as the procedural background
        # path already produces them.
        return get_image(resolved).flip(0).unsqueeze(0)

    @active_scene_method
    def set_video_settings(self, video_settings, _explicit: bool = True):
        """Set this Scene's resolution, frame rate and anti-aliasing.

        ``video_settings`` is a :class:`~algan.settings.video_settings.VideoSettings`
        instance, usually one of the built-in presets (``PREVIEW``, ``LD``,
        ``MD``, ``HD``, ``PRODUCTION``, ``UHD``).

        They apply to every render of this Scene that does not name settings of
        its own -- :meth:`save_video` and :meth:`save_frame` alike -- and are
        outranked only by a ``video_settings`` argument to one of those calls.

        Most scripts do not need this: pass ``video_settings`` to
        :meth:`save_video` / :meth:`save_frame` for a one-off render, or set
        ``SETTINGS.video`` for a process-wide default.
        """
        if not hasattr(video_settings, "resolution"):
            raise AlganConfigurationError(
                "video_settings must be a VideoSettings instance or preset "
                f"(for example HD or PREVIEW), got {type(video_settings).__name__}"
            )
        self.video_settings = (
            video_settings.as_preset()
            if hasattr(video_settings, "as_preset")
            else video_settings
        )
        video_settings = self.video_settings
        self.num_pixels_screen_width, self.num_pixels_screen_height = (
            video_settings.resolution
        )
        self.frame_size = torch.tensor(
            (self.num_pixels_screen_height, self.num_pixels_screen_width)
        )
        self.frames_per_second = video_settings.frames_per_second
        self.num_pixels = self.frame_size.prod()
        self.size = self.num_pixels_screen_width, self.num_pixels_screen_height
        self._video_settings_explicit = _explicit
        return self

    def _resolve_video_settings(self, override):
        """The settings a render should use, most specific first.

        A ``video_settings`` argument to :meth:`save_video` / :meth:`save_frame`
        wins; then this Scene's own, if it was given them; then
        ``SETTINGS.video``.

        The last step matters because a Scene that was never given settings
        holds a *snapshot* of ``SETTINGS.video`` taken when it was constructed
        -- which is before the first line of most scripts, since the default
        Scene is built by the first Mob. Preferring the snapshot there would
        make ``SETTINGS.video.set(HD)`` stop working. Preferring
        ``SETTINGS.video`` unconditionally is what made ``Scene(video_settings=
        SMOKE_TEST)`` and ``set_video_settings`` have no effect on
        ``save_video``, while ``save_frame`` in the same Scene honoured them.
        """
        if override is not None:
            return override
        if getattr(self, "_video_settings_explicit", False):
            return self.video_settings
        return SETTINGS.video

    @active_scene_method
    def set_premultiplied_over(self, enabled: bool = True) -> Scene:
        """Export coverage and additive glow together for linear compositing.

        Transparent output keeps bloom out of coverage alpha and stores the
        sRGB encoding of linear premultiplied light, including color at zero
        alpha. Decode RGB directly to linear light before applying
        ``src + dst * (1 - alpha)``; do not divide by alpha during that decode.
        MOV defaults to ProRes 4444, with 8-bit source precision. Ordinary
        viewers generally do not interpret these samples correctly.

        Requires linear color, post-process tonemapping, and no nonlinear tone
        curve. Incompatible settings raise an error when rendering transparent
        output. The setting is ignored for opaque backgrounds. Bloom comes
        from the exported layer only; it does not reproduce backdrop-dependent
        bloom from every opaque render.

        Animation
        ---------
        Takes effect immediately for the whole Scene and is not animated.
        Can be changed before or after spawning mobs, and survives reset().

        Parameters
        ----------
        enabled
            Whether to enable this export interpretation. Defaults to True;
            new Scenes default to False.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.

        Raises
        ------
        :class:`.AlganConfigurationError`
            If enabled is not a boolean.

        Examples
        --------
        Export one clip for a linear-light compositor:

        .. code-block:: python

            from algan import *

            Scene.set_background(TRANSPARENT)
            Scene.set_premultiplied_over()
            Circle(color=YELLOW, glow=1.0).spawn()
            Scene.save_video("glow.mov")
        """
        if not isinstance(enabled, bool):
            raise AlganConfigurationError("premultiplied_over must be a boolean.")
        self.premultiplied_over = enabled
        return self

    @active_scene_method
    def background_is_transparent(self) -> bool:
        """Whether the Scene's background has any transparency.

        This decides the output format: a transparent background makes
        :meth:`~.Scene.save_video` write ``.mov`` with an alpha channel instead of
        ``.mp4``. A procedural background is always treated as opaque, and so is
        a color or image with fewer than four channels, which has no opacity.

        Returns
        -------
        bool
            Whether any background pixel is less than fully opaque.
        """
        frame = self.background_frame
        if callable(frame):
            return False
        if frame.shape[-1] < 4:
            # Red, green and blue alone, or a gray level. Read as opacity, the
            # blue made an opaque background transparent, and save_video
            # refused an .mp4.
            return False
        return (frame[..., -1].min() < (1 - (0.5 / 255))).item()

    def _get_pixel_format(self) -> str:
        """Get the pixel format the Scene's frames should be encoded in.

        Returns
        -------
        str
            ``"rgba"`` if the background is transparent, otherwise ``"rgb"``.
        """
        return "rgba" if self.background_is_transparent() else "rgb"

    @active_scene_method
    def show_frame(self, at: float | None = None):
        """Render one frame and display it, for interactive work.

        Meant for a notebook or REPL: it plots the frame rather than writing a file.
        Use :meth:`~.Scene.save_frame` to save one instead.

        Animation
        ---------
        Not animated and non-destructive: rendering a frame leaves the Scene as
        authored.

        Parameters
        ----------
        at
            Time to render, in seconds. A negative timestamp is an offset
            backwards from the current authoring time, as in
            :meth:`~.Scene.save_frame`. Defaults to ``None``, meaning just after
            the current authoring time -- i.e. the scene as it stands.

        Returns
        -------
        list[torch.Tensor]
            The frame(s) that were plotted, as ``(channels, height, width)`` tensors
            with values in ``[0, 1]``.

        Raises
        ------
        :class:`.AlganConfigurationError`
            If the resolved timestamp is negative or not finite, or if
            matplotlib, which displays the frame, is not installed.
        """
        from algan.utils import plotting_utils

        # Before anything renders: matplotlib is not a runtime dependency.
        plotting_utils._pyplot()
        _note_render_requested()
        # The same settings save_frame and save_video render at. A Scene that
        # was never given its own holds the snapshot of SETTINGS.video taken
        # when it was built -- usually by the script's first Mob, before the
        # script sets SETTINGS.video -- so rendering with that snapshot drew
        # the wrong size and turned ``at`` into the wrong frame.
        previous_settings = self.video_settings
        previous_explicit = getattr(self, "_video_settings_explicit", False)
        frames = []
        try:
            self.set_video_settings(
                self._resolve_video_settings(None), _explicit=previous_explicit
            )
            time_ind = self._frame_index_for_timestamp(
                self._resolve_still_timestamp(at), at
            )
            # See Scene.save_frame: a render that leaves the Scene
            # re-renderable must not leave its replay-window resolution
            # behind for the next one.
            with self.timeline_manager.preserving_authoring_state(
                preserve_replay_resolution=self.animation_manager.context.prev_context
                is not None
            ):
                for frame in self.get_frames(time_ind, time_ind + 1):
                    frame = frame.float() / 255
                    frames.append(frame.squeeze(0).permute(-1, 0, 1))
        finally:
            self.set_video_settings(previous_settings, _explicit=previous_explicit)
        for frame in frames:
            # The frame is already in [0, 1]. plot_tensor's default stretches
            # each image to its own min and max, which shifted every color and
            # turned a frame of one flat color into 0 / 0.
            plotting_utils.plot_tensor(frame, norm=False)

        return frames

    def _frame_index_for_timestamp(self, time_stamp, given=None):
        """The frame index for a timestamp already resolved to the timeline.

        ``given``, when the caller has one, is the value the user actually
        wrote. A negative ``at`` is an offset back from the authoring cursor,
        so it is resolved before it gets here, and reporting only the resolved
        number tells someone who wrote ``at=-1`` that they passed ``-0.8``.
        """
        time_stamp = float(time_stamp)
        if not math.isfinite(time_stamp) or time_stamp < 0:
            wrote = ""
            if given is not None and float(given) < 0:
                wrote = (
                    f" ({given} counts backwards from the current authoring time, "
                    f"{self.animation_manager.context.timespan.current_time:g}s, "
                    f"which lands before the start of the Scene)"
                )
            raise AlganConfigurationError(
                f"Frame timestamp must be finite and non-negative, "
                f"got {time_stamp}{wrote}"
            )
        return round(time_stamp * self.video_settings.frames_per_second)

    def _resolve_still_timestamp(self, time_stamp):
        """Resolve a still timestamp against the current authoring cursor."""
        if time_stamp is None:
            return (
                self.animation_manager.context.timespan.current_time
                + 1.5 / self.video_settings.frames_per_second
            )
        time_stamp = float(time_stamp)
        if time_stamp < 0:
            time_stamp += self.animation_manager.context.timespan.current_time
        return time_stamp

    def _render_still(self, destination, time_stamp, post_processes=None):
        """Render one frame at ``time_stamp`` and write it to ``destination``."""
        given = time_stamp
        time_stamp = self._resolve_still_timestamp(time_stamp)
        time_ind = self._frame_index_for_timestamp(time_stamp, given)
        # get_frames owns the post-processing default, so only forward an
        # explicit choice rather than restating it here.
        extra = {} if post_processes is None else {"post_processes": post_processes}
        frame = None
        with torch.no_grad():
            for batch in self.get_frames(time_ind, time_ind + 1, **extra):
                if batch.shape[0]:
                    frame = batch[-1]
        if frame is None:
            raise RuntimeError("No frame was produced for the requested timestamp")
        # The render loop already returns a CPU uint8 HWC image.  Passing it
        # through torchvision converted it to float CHW and, on first use,
        # imported torchvision's datasets/models/ops packages solely to reach
        # ``save_image``.  Pillow can write the finished pixels directly.
        from PIL import Image

        Image.fromarray(frame.contiguous().numpy()).save(str(destination))
        return destination

    @active_scene_method
    def save_frame(
        self,
        file_path: str | Path | None = None,
        video_settings: VideoSettings | None = None,
        at: float | Sequence[float] | None = None,
        *,
        overwrite: bool = True,
        background: Color | str | os.PathLike | torch.Tensor | Callable | None = None,
        post_processes=None,
        passes: str | Sequence[str] | None = None,
    ) -> RenderResult | list[RenderResult]:
        """Render one or more still frames from this Scene.

        Unlike :meth:`save_video` this never modifies the Scene: nothing is
        despawned, the timeline is left as authored, and any temporary video
        settings or background are restored before returning. Call it as often
        as you like while building a scene. Multiple timestamps share one
        render job, and consecutive stills with exactly the same live Mobs
        share render batches, but each still renders as it would on its own,
        from only the Mobs alive in it; frames between them are not rendered.

        During :meth:`Project.render_screenshots <algan.project.Project.render_screenshots>`,
        calls are collected instead. The project authors the scene first, then
        renders its collected checkpoints in compatible batches. Paths, render
        options and each call's authoring cursor are captured when called.

        Animation
        ---------
        Does not record an animation or advance the authoring cursor. Outside
        a project screenshot pass, rendering and file writing finish before
        returning. Mobs must be spawned to appear in the requested frames.

        Parameters
        ----------
        file_path
            Where to write the image. A bare filename is placed in Algan's
            output directory; a path with a parent directory is used as given;
            a path naming a directory (one that exists, or that ends with a
            separator) has ``SETTINGS.paths.output_filename`` placed inside it.
            A missing extension defaults to ``.png``. Defaults to ``None``,
            meaning ``SETTINGS.paths.output_filename``. The path actually
            written is reported, absolute, as ``result.output_path``. When
            ``at`` is a sequence, each still is written to
            ``<name>_<timestamp><extension>``, such as ``sheet_1.5.png``.
        video_settings
            Resolution and anti-aliasing for this still only, normally a
            preset such as ``HD``. Its frame rate is not used: the still shows
            the frame the Scene's own video shows at ``at``. Defaults to
            ``None``, meaning the Scene's current settings.
        at
            Timestamp in seconds to capture, or a sequence of timestamps to
            capture several stills in one call. A negative timestamp is an
            offset backwards from the current authoring time, so ``-0.5``
            captures half a second before the current context's cursor.
            Resolved timestamps must be finite and non-negative. Defaults to
            ``None``, capturing just after the current authoring time -- i.e.
            the scene as it stands.
        overwrite
            Whether an existing file at the destination is replaced. Defaults to
            True; False leaves it alone and reports ``"skipped"``.
        background
            A color, image, or procedural callable, applied to this still only.
            Defaults to ``None``, meaning keep the Scene's background. See
            :meth:`~.Scene.set_background` for the callable's contract --
            it runs on the render device and is handed broadcastable grids, not
            scalars.
        post_processes
            Post-processing passes to apply to the frame, as in
            :meth:`~.Scene.save_video`. Defaults to ``None``, meaning bloom.
            Pass ``()`` for no post-processing, or a tuned pass such as
            ``partial(bloom_filter, glow_spread=0.015)`` to narrow the glow.
        passes
            Auxiliary render passes to write beside each still for compositing:
            any of ``"depth"``, ``"normal"`` and ``"object_id"``, as one name or
            a sequence. ``shot.png`` gains ``shot.png.depth.exr``,
            ``shot.png.normal.png``, ``shot.png.object_id.png`` and a
            ``shot.png.passes.json`` describing them; see
            :ref:`saving-render-passes`. Defaults to ``None``, writing no
            passes.

        Returns
        -------
        RenderResult or list of RenderResult
            One result per still, with ``status`` (``"rendered"``, ``"skipped"``
            or ``"deferred"``), ``output_path``, ``walltime_seconds`` and the
            ``passes`` it wrote. A list is returned only when ``at`` is a
            sequence, in the input's order. Batched wall time is shared evenly
            among the rendered files. Inside a project screenshot pass, the
            result is ``"deferred"``; the project's return value contains the
            completed results. When a project run has filtered this still out
            or is rendering video only, nothing is rendered and each still is
            reported as ``"skipped"``. An empty sequence ``at`` returns an
            empty list.

        Raises
        ------
        AlganConfigurationError
            If a timestamp is invalid, output format is unsupported, render
            settings or post-processing passes are invalid, a render pass name
            is unknown, or FFmpeg cannot encode the requested passes.

        Examples
        --------
        .. code-block:: python

            Scene.save_frame("thumbnail", HD)
            Scene.save_frame("shot.png", at=2.5)
            Scene.save_frame("previous.png", at=-0.5)
            Scene.save_frame("contact_sheet", at=[0, 1, 2])
            Scene.save_frame("shot.png", passes=("depth", "object_id"))
        """
        _note_render_requested()
        project_run = self._project_run
        if project_run is None:
            from algan.project import _get_active_project_run

            project_run = _get_active_project_run()
        if project_run is not None:
            file_path = project_run.prepare_frame_path(file_path)
        # Import lazily to avoid the Scene/algan_utils import cycle during
        # package initialization while sharing video output's exact resolver.
        from algan.utils.algan_utils import (
            RenderResult,
            _check_container_is_supported,
            _resolve_output_destination,
        )

        # The directory is created only once something will be written to it.
        destination = _resolve_output_destination(
            file_path, ".png", create_parent=False
        )
        if not _names_several_timestamps(at):
            targets = [(destination, at)]
            returns_list = False
        else:
            suffix = destination.suffix
            stem = destination.with_suffix("")
            targets = [
                (stem.with_name(f"{stem.name}_{time_stamp}{suffix}"), time_stamp)
                for time_stamp in at
            ]
            returns_list = True
        # A project run in video mode, or one whose selection has filtered this
        # still out, reports each still as skipped, as save_video does.
        if (
            project_run is not None and not project_run.should_render_frame()
        ) or SETTINGS._skip_save_frame:
            skipped = [RenderResult("skipped", path) for path, _ in targets]
            return skipped if returns_list else skipped[0]
        _check_container_is_supported(destination, still=True)
        destination.parent.mkdir(parents=True, exist_ok=True)

        from algan._still_frames import _StillBatch

        if not targets:
            return []
        if project_run is not None:
            options = project_run.frame_options
            overwrite = overwrite and options.get("overwrite", True)
            if background is None:
                background = options.get("background")
            if post_processes is None:
                post_processes = options.get("post_processes")
            if passes is None:
                passes = options.get("passes")
        batch = _StillBatch.capture(
            self,
            targets,
            video_settings,
            background,
            post_processes,
            overwrite,
            deferred=project_run is not None,
            passes=passes,
        )
        if project_run is None:
            results = batch.render()
        else:
            results = batch.deferred_results()
            project_run.queue_frames(batch)
        result = results if returns_list else results[0]
        if project_run is not None:
            project_run.record_frame_results(result, self.animation_manager.context)
        return result

    @active_scene_method
    def view(
        self,
        video_settings: VideoSettings | None = None,
        *,
        port: int = 0,
        open_browser: bool = True,
        block: bool = True,
    ) -> ViewerHandle | None:
        """Open this Scene in the interactive viewer.

        Starts a small web server on this machine and points a browser at it.
        The page plays the Scene as it stands, and lets you stop on a frame and
        ask what is in it: the Scene's mobs as a tree with their animatable
        attributes, any pixel's colour, and the list of surfaces behind that
        pixel, nearest first, each with its depth and the mob it came from.

        Frames are rendered as you reach them rather than up front, so the
        window opens immediately and seeking costs one chunk of frames. Nothing
        is written to disk, and the Scene is left exactly as authored -- you can
        keep adding to it, or call :meth:`save_video`, afterwards.

        The video is the Scene as it stands when you call this. Frames already
        rendered are kept, so if you go on authoring the same Scene from a REPL
        (``block=False``), open a new viewer to see the additions rather than
        expecting this one to grow.

        There is no module-level ``view``: use a Scene or
        :meth:`~algan.project.Project.view` for a tabbed project viewer. The bare name is too general to spend on a
        namespace that ``from algan import *`` empties into a user's own.

        Parameters
        ----------
        video_settings
            Resolution and anti-aliasing to render at, normally a preset such as
            ``HD``. Defaults to ``None``, meaning the ``PREVIEW`` preset's
            resolution at the Scene's own frame rate -- so seeking stays quick
            while the frame numbers still match the video the Scene would
            produce.
        port
            Port to serve on. Defaults to 0, meaning any free port.
        open_browser
            Whether to open the page in your default browser. Defaults to True.
        block
            Whether to serve until interrupted. Defaults to True, which is what
            a script wants: the viewer stays up until you close it with Ctrl-C.
            False returns immediately with the viewer running in the background,
            which is what a REPL or a test wants. Note that a blocking viewer
            running on the warm render daemon occupies it until you stop it,
            since the daemon runs one script at a time.

        Returns
        -------
        ViewerHandle or None
            None during a managed Project run, which suppresses nested viewers.
            Otherwise, the running viewer. It carries the ``url`` being served and a
            ``stop()`` that shuts it down, and works as a context manager.

        Animation
        ---------
        Records nothing and renders nothing until the page asks for a frame. The
        Scene's timeline, its mobs and its video settings are all left as they
        were.

        Examples
        --------
        .. code-block:: python

            square = Square().spawn()
            square.move(RIGHT)

            Scene.view()  # opens a browser, serves until Ctrl-C

            handle = Scene.view(block=False)  # keep scripting while it runs
            print(handle.url)
            handle.stop()
        """
        _note_render_requested()
        from algan.project import _get_active_project_run

        if self._project_run is not None or _get_active_project_run() is not None:
            return None
        from algan.viewer import _view

        return _view(
            self,
            video_settings,
            port=port,
            open_browser=open_browser,
            block=block,
        )

    @active_scene_method
    def set_background(
        self,
        background: Color | str | os.PathLike | torch.Tensor | Callable | None,
        overwrite: bool = True,
    ) -> Scene:
        """Set what the Scene is drawn against.

        Animation
        ---------
        Not animated: the background changes for the whole video, not from this point
        onwards, since it is Scene state rather than timeline state. For a one-off
        render, pass ``background`` to :meth:`~.Scene.save_video` instead.

        Parameters
        ----------
        background
            A color, a path to an image, or a procedural callable
            ``(x, y, time) -> color``. The color takes any spelling a Mob's color
            does: a :class:`~.Color`, a hex string or int, a CSS name, or an RGB
            or RGBA sequence of floats in ``[0, 1]``. A color with alpha below 1
            makes the output transparent. ``None`` leaves the background
            unchanged.

            The path is a ``str`` or a :class:`~pathlib.Path`; a relative one is
            looked for in the working directory and then beside the running script.
            The image is scaled to fill the frame of each render, whatever its
            resolution: the Scene's own, a preset passed to
            :meth:`~.Scene.save_video` or :meth:`~.Scene.save_frame`, or the
            viewer's.

            The callable is evaluated on the **render device** and receives
            broadcastable grids, not scalars: ``x`` is ``[1, width, 1]`` and ``y``
            is ``[height, 1, 1]``, both in ``[0, 1)`` with ``y = 0`` at the
            *bottom* of the frame, and ``time`` is ``[frames, 1, 1, 1]`` in
            seconds. Its channels are Algan's colour layout,
            ``[R, G, B, glow, opacity]``, and a narrower color is widened the way
            :class:`~.Color` widens one: three channels mean no glow and an opaque
            background. It must return either a resolution-free color or a tensor
            broadcasting to ``[frames, height, width, channels]`` -- so build
            constants with ``x.new_tensor(...)`` (not ``torch.tensor``, which
            lands on the CPU) and keep the leading frame axis, e.g. by
            multiplying a per-pixel term by ``torch.ones_like(time)``. Both are
            easy to miss; the failure modes are a device-mismatch ``RuntimeError``
            and "callable background must produce one value per supersampled
            pixel".

        overwrite
            Whether to replace a background that has already been set. Defaults to
            True; False makes the call a no-op once a background exists, which is how
            defaults are applied without stomping a user's choice.

        Returns
        -------
        :class:`~.Scene`
            This Scene, so calls can be chained.

        Raises
        ------
        AlganConfigurationError
            If ``background`` is none of these: a string that is neither a color
            nor an image file that exists, a value that is no color, or a
            callable that cannot be called as ``(x, y, time)``.

        Examples
        --------
        .. code-block:: python

            def vignette(x, y, t):
                r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
                fade = torch.exp(-r2 * 4) * torch.ones_like(t)
                return x.new_tensor((0.02, 0.03, 0.08)) * fade


            Scene.save_frame("shot", background=vignette)
        """
        if (background is None) or (self.background_is_set and not overwrite):
            return self
        if isinstance(background, os.PathLike):
            # Only a str was read as a file: a Path was stored as the
            # background itself and failed the render with "'PosixPath'
            # object is not subscriptable".
            background = self._background_image_frame(background)
        elif isinstance(background, str):
            # A string is a color first and an image path second. Read as a
            # path unconditionally, ``set_background("blue")`` answered
            # ``No such file or directory: 'blue'`` -- blaming the filesystem
            # for a color name -- and a mistyped path said the same thing
            # whether the file was missing or the word was never a color.
            try:
                background = to_color(background)
            except InvalidColorError as not_a_color:
                background = self._background_image_frame(background, not_a_color)
        else:
            background = _coerce_background(background)
            if torch.is_tensor(background):
                # A tensor without glow and opacity is a color as a Mob's is:
                # as given, an RGB tensor's blue was read as its alpha, so the
                # output came out transparent -- a .mov, not an .mp4.
                background = to_color(background)
                if background.dim() == 3:
                    # [height, width, channels], rows bottom-up: an image, as
                    # the constructor's coordinate-grid callback returns one.
                    # Stored as one frame of it, like every image background;
                    # as it was, a video read it as frames and failed on any
                    # batch of more.
                    background = background.unsqueeze(0)
        self.background_frame = self.background = background
        self.background_is_set = True
        return self

    @active_scene_method
    def get_background(self):
        """Get the Scene's current background.

        Returns
        -------
        :class:`~.Color` or torch.Tensor or Callable
            Whatever the background was set to: a color, an image tensor, or a
            procedural callable.
        """
        return self.background

    def _get_new_id(self) -> int:
        """Internal: allocate the next Mob id for this Scene.

        Ids key a Mob's rows on the Scene timeline. Called during Mob construction.

        Returns
        -------
        int
            A fresh id, unique within this Scene.
        """
        self.id_count += 1
        return self.id_count - 1

    @active_scene_method
    def save_video(
        self,
        file_path: str | Path | None = None,
        video_settings: VideoSettings | None = None,
        *,
        overwrite: bool = True,
        reset: bool = False,
        background: Color | str | os.PathLike | torch.Tensor | Callable | None = None,
        animate_fade_out: bool | None = None,
        post_processes=None,
        codec: str | None = None,
        audio_codec: str | None = None,
        ffmpeg_params: list[str] | None = None,
        passes: str | Sequence[str] | None = None,
    ) -> RenderResult:
        """Render everything recorded on this Scene to a video file.

        Parameters
        ----------
        file_path
            Where to write the video. A bare filename such as ``"my_video"``
            is placed in Algan's output directory; a path with a parent
            directory, relative or absolute, is used exactly as given; a path
            naming a directory (one that exists, or that ends with a
            separator) has ``SETTINGS.paths.output_filename`` placed inside it.
            If the name has no extension Algan appends ``.mp4``, or ``.mov``
            when the background is transparent. Defaults to ``None``, meaning
            ``SETTINGS.paths.output_filename``. The path actually written is
            reported, absolute, as ``result.output_path``.
        video_settings
            Resolution, frame rate and anti-aliasing for this render, normally
            one of the presets (``PREVIEW``, ``LD``, ``MD``, ``HD``,
            ``PRODUCTION``, ``UHD``). Applies to this render only; the Scene's
            own settings are restored afterwards. Defaults to ``None``, meaning
            the settings the Scene was given (``Scene(video_settings=...)`` or
            :meth:`~.Scene.set_video_settings`), or ``SETTINGS.video`` if it
            was given none.
        overwrite
            Whether an existing file at the destination is replaced. Defaults to
            True; False skips rendering and returns a ``"skipped"`` result.
        reset
            Whether to tear the Scene down after rendering: discard its recorded
            animation, despawn its mobs and rebuild its timeline, animation and
            audio managers. Mobs created before the render become unusable.
            Defaults to False, which leaves the Scene exactly as authored, so you
            can keep animating and render again -- including from inside a
            ``with`` block that has not finished yet. A mid-block render covers
            everything recorded so far and changes nothing, so the final render
            is the same as if the preview had never happened.
        background
            A color, image, or procedural callable ``(x, y, time) -> color``.
            Python callables run on the render device and receive broadcastable
            Torch tensors, not scalars -- see
            :meth:`~.Scene.set_background` for the exact shapes and the two
            traps (build constants with ``x.new_tensor``; keep the leading frame
            axis). A Taichi ``@ti.func`` receives scalar normalized coordinates
            and time and must return a color vector; it is evaluated for the
            whole render batch by one Taichi kernel writing directly into the
            output buffer. Defaults to ``None``, meaning keep the Scene's
            background.
        animate_fade_out
            Whether to fade every spawned mob out at the end of the video.
            Recorded on the timeline, so it persists even when ``reset`` is
            False. Defaults to ``None``, meaning
            ``SETTINGS.style.fade_out_on_scene_end`` (``False``).
        post_processes
            Post-processing passes to apply to each frame. Defaults to ``None``,
            meaning bloom. Algan calls each pass as
            ``process(frames, memory=arena)``, so a custom one takes a
            ``memory`` keyword even if it ignores it, such as
            ``def desaturate(frames, memory=None)``.
        codec, audio_codec, ffmpeg_params
            Encoder overrides passed through to FFmpeg; ``ffmpeg_params`` is a
            list of command-line arguments, such as ``["-crf", "18"]``. Each
            defaults to ``None``, letting Algan pick from the background's
            transparency.
            With no explicit ``codec``, Algan encodes with ``libx264`` or --
            when the machine's NVIDIA driver exposes NVENC -- the hardware
            ``h264_nvenc`` encoder; set the ``ALGAN_VIDEO_ENCODER``
            environment variable to ``software`` or ``nvenc`` to pin that
            choice (see :doc:`/advanced_user_tutorials/saving_videos_and_images`).
            Naming an HEVC, AV1 or VP9 codec encodes 4:2:0, which is what players
            decode; pass ``"-pix_fmt"`` in ``ffmpeg_params`` for another format.
            A transparent background picks from the container instead:
            lossless ``png`` for ``.mov`` (also ``.mkv``, ``.avi``), and
            ``libvpx-vp9`` for ``.webm``, whose alpha rides in a 4:2:0 chroma
            plane and so is lossy at object edges. ``.mp4`` cannot carry alpha
            at all and is refused before the render. Two containers cannot
            hold H.264 either way: ``.webm`` is encoded with ``libvpx-vp9``
            and ``.gif`` with ``gif``, one palette per frame. Audio is ``mp3``,
            except ``libopus`` in ``.webm``; a ``.gif`` has no audio track, so
            a Scene's sound is left out of it with an
            :class:`~algan.errors.UnsupportedFeatureWarning`.
        passes
            Auxiliary render passes to write beside the video for compositing
            in an editor: any of ``"depth"``, ``"normal"`` and
            ``"object_id"``, as one name or a sequence. Each is a lossless
            image sequence in its own directory -- ``intro.mp4`` gains
            ``intro.mp4.depth/intro.mp4.depth.00000.exr``,
            ``intro.mp4.normal/intro.mp4.normal.00000.png`` and so on, one image per
            video frame -- plus an ``intro.mp4.passes.json`` describing the
            encodings and naming each object id's Mob. Every pass takes one
            pinhole sample at each pixel centre, so it is identical under both
            renderers and unaffected by depth of field; see
            :ref:`saving-render-passes`. Defaults to ``None``, writing no
            passes.

        Returns
        -------
        RenderResult
            Metadata with ``status`` (``"rendered"`` or ``"skipped"``),
            ``output_path``, ``walltime_seconds``, the resolved
            ``render_plan``, and ``passes``: the directory of each pass
            written. Inside a project run that does not allow video renders,
            nothing is rendered and a ``"skipped"`` result naming the
            destination is returned.

        Raises
        ------
        AlganConfigurationError
            If ``ffmpeg_params`` is not a list of command-line arguments, or a
            pass in ``post_processes`` cannot be called as
            ``process(frames, memory=arena)``.
            If the output container, codec or settings are invalid, a render
            pass name is unknown, or FFmpeg cannot encode the requested passes.
            All are checked before rendering starts.
        RuntimeError
            If FFmpeg fails while writing the video, for example on an
            explicit ``codec`` the container cannot hold. Nothing is written
            to ``file_path`` then.

        Examples
        --------
        .. code-block:: python

            Scene.save_video("my_video")  # LD into algan_outputs/
            Scene.save_video("my_video", HD)  # one-off quality override
            Scene.save_video("renders/final.mov")  # explicit directory
            Scene.save_video("shot", passes=("depth", "normal", "object_id"))
        """
        _note_render_requested()
        project_run = self._project_run
        if project_run is None:
            from algan.project import _get_active_project_run

            project_run = _get_active_project_run()
        if project_run is not None and not project_run.allow_video_render:
            from algan.utils.algan_utils import (
                RenderResult,
                _resolve_output_destination,
            )

            default_extension = ".mov" if self.background_is_transparent() else ".mp4"
            destination = _resolve_output_destination(file_path, default_extension)
            return RenderResult("skipped", destination)

        from algan.utils.algan_utils import _render_scene_to_file

        # _render_to_video owns the post-processing default, so only forward an
        # explicit choice rather than restating it here.
        extra = {} if post_processes is None else {"post_processes": post_processes}
        if passes is not None:
            extra["passes"] = passes
        with (
            SceneManager.instance().activating(self),
            animation_manager_context(self.animation_manager),
        ):
            return _render_scene_to_file(
                self,
                file_path=file_path,
                video_settings=video_settings,
                overwrite=overwrite,
                reset=reset,
                codec=codec,
                audio_codec=audio_codec,
                background=background,
                ffmpeg_params=ffmpeg_params,
                animate_fade_out=animate_fade_out,
                **extra,
            )

    @staticmethod
    def render_all_funcs(*args, **kwargs):
        """Render every scene function in a module, each to its own video.

        Finds the module's functions decorated with ``@algan_scene`` (or, if
        there are none, its zero-argument functions, with a
        ``LegacySceneDiscoveryWarning``), and runs each one in source order
        inside a fresh :class:`~.Scene`, then saves that Scene's video as
        ``<index>_<name>.<file_extension>`` in a directory named after the
        module.

        Parameters
        ----------
        module_name
            The module to search: its name (``__name__`` of a script) or the
            module object.
        video_settings
            Settings for every render. Defaults to ``None``, meaning
            ``SETTINGS.video``.
        profile
            Whether to profile the run with ``cProfile``, writing
            ``profiler_dump.txt``. Defaults to False.
        overwrite
            Whether existing videos are replaced. Defaults to True.
        start_index, max_rendered
            Render only the functions from ``start_index`` (negative counts
            from the end) onwards, and at most ``max_rendered`` of them
            (``-1``, the default, for no limit). ``start_index`` defaults
            to ``0``.
        output_directory, output_root
            Where the videos go. Default to ``None``, meaning
            ``SETTINGS.paths.output_directory`` and
            ``SETTINGS.paths.output_root``.
        file_extension
            Container of each video, without the dot. Defaults to ``"mp4"``.
        smoke_test
            Run every function but render nothing. Defaults to False.
        prefix
            Only functions whose ``__module__`` starts with this are
            considered. Defaults to ``None``, meaning the module's own name.
        funcs
            An explicit list of ``(name, function)`` pairs to render instead
            of searching the module. Defaults to ``None``.
        speech_source
            Speech source each Scene's narration uses. Defaults to ``None``.
        **kwargs
            Passed on to every :meth:`~.Scene.save_video` call, such as
            ``background`` or ``codec``.

        Returns
        -------
        list of RenderResult
            One result per video rendered; empty when ``smoke_test`` is True.
        """
        from algan.utils.algan_utils import render_all_funcs

        return render_all_funcs(*args, **kwargs)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

"""Top-level authoring helpers and render results.

:class:`RenderResult` is the value returned by
:meth:`~algan.scene.Scene.save_video` and
:meth:`~algan.scene.Scene.save_frame`: its ``status``, ``output_path``,
``walltime_seconds``, ``render_plan`` and ``passes`` describe what was written
and how it was rendered.

The rest is scene-level tooling: ``algan_scene`` for declaring a renderable
scene, ``combine_scenes`` and ``concatenate_videos`` for assembling a long video
out of separately authored parts (see
:doc:`/advanced_user_tutorials/multi_scene_projects`), and ``profile_func`` for
timing a render.
"""

from __future__ import annotations

import base64
import cProfile
import html
import inspect
import multiprocessing
import os.path
import pstats
import re
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from algan.animation_timeline.animation_contexts import Off
from algan.errors import (
    AlganConfigurationError,
    AlganWarning,
    LegacySceneDiscoveryWarning,
    NeverSpawnedMobWarning,
    UnsupportedFeatureWarning,
    _user_stacklevel,
)
from algan.logging.logger import get_logger
from algan.rendering.camera import Camera
from algan.settings import SETTINGS
from algan.utils.video_encoding import (
    _software_ffmpeg_binary,
    bt709_output,
    check_codec_is_available,
    override_moviepy_ffmpeg_binary,
    resolve_encode_binary,
    select_video_encoder,
)

logger = get_logger()


def algan_scene(function=None, *, name=None):
    """Mark a zero-argument function as an Algan scene entry point.

    ``render_all_funcs`` prefers explicitly decorated functions and falls back
    to its historical zero-argument scan only when a module has no decorated
    scenes.

    Named ``algan_scene`` rather than ``scene`` so that the decorator does
    not collide with the conventional variable name for a Scene instance.
    """

    def decorate(func):
        if not callable(func):
            raise TypeError("@algan_scene can only decorate callables")
        func.name = name or func.__name__
        func.__algan_scene__ = True
        func.__algan_scene_name__ = func.name
        return func

    if function is None:
        return decorate
    return decorate(function)


from algan.utils.memory_utils import release_torch_memory
from algan.utils.python_utils import callable_signature

#: Odd frame sizes :func:`_warn_if_h264_cannot_be_420` has reported.
_WARNED_ODD_H264 = set()


def _warn_if_h264_cannot_be_420(size, codec, ffmpeg_params):
    """Warn once per size when H.264 output will be 4:4:4 because a side is odd.

    moviepy asks libx264 for 4:2:0 only when both sides are even, and 4:2:0
    cannot hold an odd side at all, so FFmpeg falls back to ``yuv444p`` and
    the High 4:4:4 profile: a file VLC and ffplay play but browsers, QuickTime
    and most phones do not. The frames are left exactly as rendered (padding
    would change the picture, refusing would break renders that work); the
    user is told why and what to change. An explicit ``-pix_fmt`` is a choice
    already made and is left alone.
    """
    width, height = int(size[0]), int(size[1])
    if codec != "libx264" or not (width % 2 or height % 2):
        return
    if "-pix_fmt" in [str(p) for p in (ffmpeg_params or ())]:
        return
    if (width, height) in _WARNED_ODD_H264:
        return
    _WARNED_ODD_H264.add((width, height))
    warnings.warn(
        f"The video is {width}x{height}: H.264 cannot store an odd width or "
        "height in the 4:2:0 format browsers, QuickTime and most phones play, "
        "so it is encoded as 4:4:4 (High 4:4:4 Predictive), which plays in "
        "VLC or ffplay but not in a browser. Render at an even size, such as "
        f"{width + width % 2}x{height + height % 2}, for a file that plays "
        "everywhere; to keep this size and format, pass ffmpeg_params with an "
        'explicit "-pix_fmt", "yuv444p".',
        UnsupportedFeatureWarning,
        stacklevel=_user_stacklevel(),
    )


def _remove_stale_video_temporaries(destination):
    """Delete the temporaries a dead render of ``destination`` left behind.

    A render's temporaries are named for its process
    (``.{stem}.{pid}.tmp{suffix}`` and ``.{stem}.{pid}.tmp.wav``), so one
    killed outright (SIGKILL, a crash) leaves a hidden, possibly
    multi-hundred-megabyte file that no later render overwrites. Before
    writing its own, a render removes those of this destination whose process
    no longer exists. A live process's are left alone: it may be rendering
    the same destination right now. The match is exact, so no other file can
    be taken for one, and a file that cannot be deleted (locked on Windows)
    is left for the next render.
    """
    import psutil

    pattern = re.compile(
        rf"\.{re.escape(destination.stem)}\.([0-9]+)\.tmp"
        rf"(?:{re.escape(destination.suffix)}|\.wav)"
    )
    try:
        siblings = list(destination.parent.iterdir())
    except OSError:
        return
    for sibling in siblings:
        match = pattern.fullmatch(sibling.name)
        if match is None:
            continue
        pid = int(match.group(1))
        if pid == os.getpid() or psutil.pid_exists(pid):
            continue
        try:
            sibling.unlink()
        except OSError:
            logger.debug("Could not remove stale temporary %s", sibling, exc_info=True)


def get_file_writer(
    temp_file_path,
    video_settings_resolution,
    codec,
    fps,
    with_mask,
    ffmpeg_params,
    audiofile,
    audio_codec,
):
    from moviepy.video.io.ffmpeg_writer import (
        FFMPEG_VideoWriter,  # deferred: ~0.3 s of import algan
    )

    _warn_if_h264_cannot_be_420(video_settings_resolution, codec, ffmpeg_params)
    codec, ffmpeg_params = bt709_output(codec, ffmpeg_params, video_settings_resolution)
    return FFMPEG_VideoWriter(
        filename=temp_file_path,
        size=video_settings_resolution,
        codec=codec,
        fps=fps,
        with_mask=with_mask,
        ffmpeg_params=ffmpeg_params,
        audiofile=audiofile,
        audio_codec=audio_codec,
    )


# ‘mpeg4’ > ‘libx264’
# @compiled
@dataclass(frozen=True)
class RenderResult:
    """Outcome metadata returned by Scene still/video exports.

    Attributes
    ----------
    status
        ``"rendered"`` when a file was written, ``"skipped"`` when one already
        existed and ``overwrite=False``. ``"deferred"`` means a project
        screenshot pass has queued the request but has not rendered it yet;
        the project returns completed results after authoring.
    output_path
        Where the file is, or would have been. Always **absolute**, whatever
        was passed as ``file_path``.
    walltime_seconds
        Seconds the render took, ``0.0`` for a skipped or deferred one. A
        batched still render shares its total time evenly among rendered files.
    render_plan
        The last batch's :class:`~algan.rendering.raytracing.tracer.RenderPlan`: which
        renderer ran, what it could not honor, and how often each ceiling bound.
    passes
        The auxiliary passes written beside the output, as ``{pass name:
        absolute path}``: a still's pass files, or the directories holding a
        video's pass image sequences. Empty unless ``passes`` was requested and
        the render ran. See :ref:`saving-render-passes`.
    """

    status: Literal["rendered", "skipped", "deferred"]
    output_path: Path
    walltime_seconds: float = 0.0
    render_plan: object | None = None
    passes: dict[str, Path] = field(default_factory=dict, hash=False)

    @property
    def rendered(self) -> bool:
        """Whether this call wrote the file: ``status == "rendered"``."""
        return self.status == "rendered"

    def _repr_html_(self) -> str | None:
        """HTML representation for rich rendering in Jupyter / Colab notebooks."""
        # A file name may hold ``&``, and off Windows ``<`` and quotes too.
        name = html.escape(self.output_path.name) if self.output_path else ""
        if (
            self.status == "deferred"
            or not self.output_path
            or not self.output_path.exists()
        ):
            return f"<p>RenderResult: <code>{self.status}</code> (file: {html.escape(str(self.output_path))})</p>"

        ext = self.output_path.suffix.lower()
        if ext in (".mp4", ".webm", ".mov"):
            mime = (
                "video/mp4"
                if ext == ".mp4"
                else ("video/webm" if ext == ".webm" else "video/quicktime")
            )
            try:
                data = self.output_path.read_bytes()
                if len(data) <= 50 * 1024 * 1024:
                    b64 = base64.b64encode(data).decode("ascii")
                    return (
                        f'<div style="max-width: 720px; margin: 8px 0;">'
                        f'<video controls autoplay loop playsinline style="max-width: 100%; border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.15);">'
                        f'<source src="data:{mime};base64,{b64}" type="{mime}">'
                        f"Your browser does not support the video tag."
                        f"</video>"
                        f'<div style="font-size: 0.85em; color: #666; margin-top: 4px;">Rendered to <code>{name}</code> ({self.walltime_seconds:.2f}s)</div>'
                        f"</div>"
                    )
            except Exception:
                pass
            return f"<p>RenderResult: <code>{self.status}</code> &mdash; <code>{name}</code> ({self.walltime_seconds:.2f}s)</p>"

        if ext in (".png", ".jpg", ".jpeg", ".webp"):
            mime = (
                "image/png"
                if ext == ".png"
                else ("image/jpeg" if ext in (".jpg", ".jpeg") else "image/webp")
            )
            try:
                data = self.output_path.read_bytes()
                if len(data) <= 20 * 1024 * 1024:
                    b64 = base64.b64encode(data).decode("ascii")
                    return (
                        f'<div style="max-width: 720px; margin: 8px 0;">'
                        f'<img src="data:{mime};base64,{b64}" style="max-width: 100%; border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.15);" alt="{name}" />'
                        f'<div style="font-size: 0.85em; color: #666; margin-top: 4px;">Frame saved to <code>{name}</code></div>'
                        f"</div>"
                    )
            except Exception:
                pass
            return f"<p>RenderResult: <code>{self.status}</code> &mdash; <code>{name}</code></p>"

        return None

    def _repr_png_(self) -> bytes | None:
        """PNG representation for IPython displays."""
        if (
            self.output_path
            and self.output_path.suffix.lower() == ".png"
            and self.output_path.exists()
        ):
            try:
                return self.output_path.read_bytes()
            except Exception:
                return None
        return None


#: Container formats Algan will write a video into. FFmpeg infers the muxer
#: from the extension, so an unknown one is not a slow encode -- it is a failed
#: one, and until this check existed it failed *after* the render, as a
#: ``FileNotFoundError`` on the temporary file's rename.
_SUPPORTED_VIDEO_CONTAINERS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".gif")

#: Still-image formats :meth:`~algan.scene.Scene.save_frame` will write.
_SUPPORTED_IMAGE_FORMATS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")

#: The still formats that keep an alpha channel. JPEG has none, and Pillow's
#: BMP is read back without one, so a transparent background is lost in both.
_TRANSPARENT_IMAGE_FORMATS = (".png", ".webp", ".tif", ".tiff")

#: How Algan encodes transparent output, by container. The codec cannot be
#: chosen blind to the container: ``png`` carries RGBA losslessly in the
#: QuickTime/Matroska/AVI muxers, but WebM has no PNG track, and asking for one
#: leaves FFmpeg to fail *after* the whole render (as an empty temporary file,
#: or -- what this map was written for -- a write that never returns). WebM
#: carries alpha in VP9's own layer instead, which FFmpeg emits only when the
#: *output* pixel format names it; the input stays RGBA either way.
#: A container absent from this map cannot hold alpha at all and is refused up
#: front by :func:`_check_transparent_container_is_supported`.
_TRANSPARENT_CODECS = {
    ".mov": ("png", []),
    ".mkv": ("png", []),
    ".avi": ("png", []),
    # ``-crf`` needs ``-b:v 0`` to mean constant quality at all; without the
    # pair libvpx falls back to its own 256 kbit/s default, which is a fixed
    # budget rather than a quality target and starves anything above a
    # thumbnail. 20 is the VP9 counterpart of the ``-crf 17`` the opaque path
    # asks x264 for. ``-row-mt`` because VP9 is otherwise slow enough to
    # dominate the render it is encoding.
    ".webm": (
        "libvpx-vp9",
        ["-pix_fmt", "yuva420p", "-crf", "20", "-b:v", "0", "-row-mt", "1"],
    ),
}


def _transparent_encoder(suffix, premultiplied_over=False):
    """Select an alpha codec; higher codec depth does not restore 8-bit input."""
    if premultiplied_over and suffix == ".mov":
        return "prores_ks", ["-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
    return _TRANSPARENT_CODECS[suffix]


#: How Algan encodes opaque output into the containers H.264 cannot go in.
#: :func:`~algan.utils.video_encoding.select_video_encoder` only ever picks
#: H.264 (x264 or NVENC), which the WebM and GIF muxers refuse -- and a short
#: render fits in the pipe before FFmpeg says so, so the refusal used to leave
#: a 262-byte WebM or an empty GIF that was reported as rendered. WebM takes
#: the transparent path's VP9 settings in 4:2:0, which every player decodes.
#: GIF gets a palette per frame: FFmpeg's fixed default palette left a mean
#: error of 2.4 levels against 0.25, and a palette over the whole video would
#: hold every frame in memory until the last one arrived.
_OPAQUE_CONTAINER_CODECS = {
    ".webm": (
        "libvpx-vp9",
        ["-pix_fmt", "yuv420p", "-crf", "20", "-b:v", "0", "-row-mt", "1"],
    ),
    ".gif": (
        "gif",
        [
            "-vf",
            "split[a][b];[a]palettegen=stats_mode=single[p];[b][p]paletteuse=new=1",
        ],
    ),
}

#: Audio codecs for the containers MP3 cannot go in (WebM takes only Vorbis
#: and Opus). GIF has no audio track at all; see ``_render_scene_to_file``.
_CONTAINER_AUDIO_CODECS = {".webm": "libopus"}


def _check_transparent_container_is_supported(destination) -> None:
    """Fail before the render on a container that cannot carry alpha.

    Raised up front, and by name: the alternative is paying for a whole render
    and then having FFmpeg reject the codec, which surfaces as a hang or a
    missing temporary file rather than as anything naming the format.
    """
    suffix = Path(destination).suffix.lower()
    if suffix in _TRANSPARENT_CODECS:
        return
    raise AlganConfigurationError(
        f"{suffix.lstrip('.').upper() or 'That container'} does not support "
        f"Algan's transparent output. Use "
        f"{', '.join(sorted(_TRANSPARENT_CODECS))}, or choose an opaque "
        f"background."
    )


def _check_transparent_still_is_supported(destination) -> None:
    """Fail before rendering a transparent still into a format with no alpha.

    The video counterpart is :func:`_check_transparent_container_is_supported`.
    Without this, a JPEG was refused only once its frame had been rendered,
    by Pillow, as ``OSError: cannot write mode RGBA as JPEG``, and a BMP was
    written and read back opaque.
    """
    suffix = Path(destination).suffix.lower()
    if suffix in _TRANSPARENT_IMAGE_FORMATS:
        return
    raise AlganConfigurationError(
        f"{suffix.lstrip('.').upper()} does not support Algan's transparent "
        f"output. Use {', '.join(_TRANSPARENT_IMAGE_FORMATS)}, or choose an "
        f"opaque background."
    )


def _check_container_is_supported(destination, *, still: bool = False) -> None:
    """Fail before the render on an output extension Algan cannot write.

    Same shape as the transparent-MP4 error: say what is wrong, then list what
    to write instead. Raised up front because the alternative is paying for a
    whole render and then discovering the muxer never existed.
    """
    supported = _SUPPORTED_IMAGE_FORMATS if still else _SUPPORTED_VIDEO_CONTAINERS
    suffix = Path(destination).suffix
    if suffix.lower() in supported:
        return
    kind = "still-image format" if still else "video container"
    raise AlganConfigurationError(
        f"{suffix or 'that name'!r} is not a {kind} Algan can write. Use one "
        f"of {', '.join(supported)}, or leave the extension off and Algan "
        f"picks the right one."
    )


def _resolve_output_destination(
    file_path, default_extension: str, *, create_parent: bool = True
) -> Path:
    """Turn a user's ``file_path`` into the absolute file to write.

    The rules, in order: an empty string is refused; a target that names a
    directory gets ``SETTINGS.paths.output_filename`` placed inside it; a
    missing extension becomes ``default_extension``; a bare filename lands in
    ``output_root / output_directory``; everything else is used as supplied.
    The result is always absolute, because it is also what
    :class:`RenderResult` reports back and what the finish log prints -- a
    relative path there is only as good as the reader's guess at the working
    directory. ``create_parent=False`` leaves the parent directory uncreated,
    for a caller that may end up writing nothing.
    """
    if file_path is None:
        file_path = SETTINGS.paths.output_filename

    raw_path = os.fspath(file_path)
    if not str(raw_path).strip():
        raise AlganConfigurationError(
            "file_path must be a file name or path, such as 'my_video' or "
            "'renders/final.mp4'; got an empty string. Pass None to use the "
            "default output name."
        )
    requested = Path(raw_path).expanduser()

    # The same rule ``algan render -o`` applies (see cli._output_settings): a
    # trailing separator or an existing directory names somewhere to write
    # into, not the file itself. Without it ``save_video("renders/")`` dropped
    # the directory and wrote ``renders.mp4`` beside it.
    names_directory = str(raw_path).endswith(("/", os.sep)) or requested.is_dir()
    if names_directory:
        requested = requested / SETTINGS.paths.output_filename

    if requested.suffix == "":
        requested = requested.with_suffix(default_extension)

    # A bare filename uses Algan's standard output directory. Paths with an
    # explicit parent (including ``./``), and directories named as such, are
    # honoured exactly as supplied.
    if (
        not names_directory
        and not requested.is_absolute()
        and os.path.dirname(raw_path) == ""
    ):
        requested = (
            Path(SETTINGS.paths.output_root)
            / SETTINGS.paths.output_directory
            / requested
        )

    requested = Path(os.path.abspath(requested))
    if create_parent:
        requested.parent.mkdir(parents=True, exist_ok=True)
    return requested


def _checked_ffmpeg_params(ffmpeg_params) -> list | None:
    """``ffmpeg_params`` as a list, failing before the render if FFmpeg cannot
    be given it.

    They are spliced into FFmpeg's command line. A string went in one
    character at a time, so FFmpeg refused the command once the render was
    done, and a number kept FFmpeg from starting, with a ``TypeError`` from
    ``subprocess``. A list, so checking a generator does not use it up; an
    empty string, which spliced in nothing, is no arguments still.
    """
    if ffmpeg_params is None:
        return None
    if isinstance(ffmpeg_params, str):
        if not ffmpeg_params.strip():
            return []
        raise AlganConfigurationError(
            f"ffmpeg_params takes a list of arguments, not one string: write "
            f"{ffmpeg_params.split()!r} for {ffmpeg_params!r}."
        )
    ffmpeg_params = list(ffmpeg_params)
    for index, argument in enumerate(ffmpeg_params):
        # What subprocess takes as an argument.
        if not isinstance(argument, (str, bytes, os.PathLike)):
            raise AlganConfigurationError(
                f"ffmpeg_params[{index}] is {argument!r} "
                f"({type(argument).__name__}); FFmpeg takes every argument as "
                f"a string, such as {str(argument)!r}."
            )
    return ffmpeg_params


def _render_scene_to_file(
    scene,
    file_path=None,
    video_settings=None,
    overwrite=True,
    reset=False,
    codec=None,
    audio_codec=None,
    background=None,
    ffmpeg_params=None,
    animate_fade_out=None,
    passes=None,
    **kwargs,
):
    """Render ``scene`` to a video file.

    This is the implementation behind :meth:`algan.scene.Scene.save_video`,
    which carries the user-facing signature and documentation.
    """
    from algan._render_passes import VideoPassJob, normalize_passes
    from algan.render_loop import _check_post_processes

    # Validated before anything else, including an overwrite=False skip: a
    # misspelt pass name should not wait for the file to be deleted to surface.
    passes = normalize_passes(passes)
    ffmpeg_params = _checked_ffmpeg_params(ffmpeg_params)
    post_processes = kwargs.get("post_processes")
    if post_processes is not None and not callable(post_processes):
        # A tuple, so checking a generator here does not use it up.
        kwargs["post_processes"] = post_processes = tuple(post_processes)
    # The render checks these too, but only after the audio is rendered and
    # FFmpeg started.
    _check_post_processes(post_processes)
    # The Scene's own settings outrank SETTINGS.video when it was given them:
    # ``Scene(video_settings=...)`` and ``set_video_settings`` used to have no
    # effect here at all, while ``save_frame`` on the same Scene honoured them.
    video_settings = scene._resolve_video_settings(video_settings)

    previous_settings = scene.video_settings
    previous_explicit = getattr(scene, "_video_settings_explicit", False)
    previous_background = (
        scene.background_frame,
        getattr(scene, "background", None),
        scene.background_is_set,
    )
    destination = None
    temp_file_path = None
    audio_file_path = None
    file_writer = None
    pass_job = None
    render_started = False
    scene_finalized = False
    # The finished video, when publishing it failed and the error says it is
    # kept (``RenderLoopMixin._render_to_video_impl``).
    kept_video = None

    try:
        scene.set_video_settings(video_settings)
        explicit_background = background is not None
        if background is None:
            background = SETTINGS.style.background
        scene.set_background(
            background,
            overwrite=explicit_background,
        )
        # The scene now owns the normalized color/image tensor. Passing the
        # original argument into get_frames would override authored backgrounds
        # and would reintroduce string image paths after they were decoded.
        frame_background_override = None

        default_extension = ".mov" if scene.background_is_transparent() else ".mp4"
        destination = _resolve_output_destination(file_path, default_extension)
        # Up front, beside the codec check below and for the same reason: a
        # container FFmpeg has no muxer for must not cost a whole render first.
        _check_container_is_supported(destination)

        if destination.exists() and not overwrite:
            return RenderResult("skipped", destination)
        # Checks the pass encoders now, like the codec check below, rather
        # than after the frames are rendered.
        pass_job = VideoPassJob.create(passes, destination)

        suffix = destination.suffix.lower()
        transparent = scene.background_is_transparent()
        if transparent:
            _check_transparent_container_is_supported(destination)
            if scene.premultiplied_over:
                from algan.rendering.post_processing.post_process import (
                    _validate_premultiplied_over,
                )

                _validate_premultiplied_over()

        # The encoder is chosen and checked here, while nothing has been
        # recorded yet: below this point the render waits out a zero-length
        # scene, records the fade-out and, with reset=True, resets the Scene
        # in ``finally``. Chosen after them, a misspelt codec left the fade-out
        # baked into the authored timeline -- or, with reset=True, an empty
        # Scene -- although no frame had been rendered.
        #
        # Selection sees the raw arguments, before defaults are filled in:
        # an explicit codec must win verbatim, caller-supplied parameters
        # must not be confused with Algan's own, and its software fallback
        # reproduces exactly the pair the fills below used to produce. It
        # picks H.264, so a container that cannot hold H.264 is decided here.
        if codec is None and not transparent and suffix in _OPAQUE_CONTAINER_CODECS:
            codec, container_params = _OPAQUE_CONTAINER_CODECS[suffix]
            if ffmpeg_params is None:
                ffmpeg_params = list(container_params)
        codec, ffmpeg_params = select_video_encoder(
            codec, ffmpeg_params, transparent, tuple(video_settings.resolution)
        )
        # Transparent output picks its codec from the container (selection
        # leaves it None), and does so *before* the availability check below --
        # a build without the WebM encoder should say so by name now, not fail
        # once the frames are already rendered.
        if codec is None and transparent:
            over = scene.premultiplied_over
            codec, container_params = _transparent_encoder(suffix, over)
            if ffmpeg_params is None:
                ffmpeg_params = list(container_params)
            elif over and suffix == ".mov":
                # Keep the required alpha profile with caller rate-control or
                # metadata flags. FFmpeg lets later explicit options win.
                ffmpeg_params = [*container_params, *ffmpeg_params]
        # A hardware pick can land on a binary other than moviepy's own
        # (moviepy is often configured with a static build that has no NVENC
        # encoders); None keeps moviepy's configuration untouched.
        # Before the render, not after it: an unusable codec used to cost a
        # whole render and then surface as a missing temporary file.
        check_codec_is_available(codec)
        encode_binary = resolve_encode_binary(codec)
        if codec is None:
            codec = "libx264"
        if audio_codec is None:
            audio_codec = _CONTAINER_AUDIO_CODECS.get(suffix, "mp3")
        if ffmpeg_params is None:
            ffmpeg_params = [] if transparent else ["-crf", "17", "-preset", "slower"]

        if scene.camera is None:
            scene.camera = Camera(False, scene=scene)
        release_torch_memory(force_gc=False)

        if animate_fade_out is None:
            animate_fade_out = SETTINGS.style.fade_out_on_scene_end
        render_started = True
        # A scene authored entirely inside Off() otherwise has zero runtime,
        # which produces an empty video, and so does one shorter than half a
        # frame: the frame count is the duration rounded to whole frames. Keep
        # one frame alive. This is needed in every mode, because it decides
        # how many frames get rendered.
        timeline_context = scene.animation_manager.context
        if (
            timeline_context is not None
            and round(
                timeline_context.timespan.original_end
                * video_settings.frames_per_second
            )
            < 1
            and any(actor.is_spawned() for actor in scene.actors)
        ):
            timeline_context.wait(1.0 / video_settings.frames_per_second)

        # Must run before despawn_mobs below, which drops never-spawned actors
        # from scene.actors and would leave nothing to report. Skipped when
        # nothing spawned at all, because EmptySceneWarning already covers that.
        if any(actor.is_spawned() for actor in scene.actors):
            never_spawned = scene._never_spawned_root_mobs()
            if never_spawned:
                # Named Mobs are listed individually -- a name is given
                # precisely so its owner can be picked out of a crowd -- while
                # unnamed ones collapse to their class as before.
                kinds = ", ".join(sorted({m._describe() for m in never_spawned}))
                copies = (
                    " A `mn.VGroup` of Mobs that are already on screen holds copies "
                    "of them, so moving it moves nothing you can see: to move those "
                    "Mobs together, use Algan's `Group(a, b)`."
                    if any("_copies_shown_mobs" in m.__dict__ for m in never_spawned)
                    else ""
                )
                warnings.warn(
                    f"{len(never_spawned)} Mob(s) were never spawn()ed and will "
                    f"not appear in the video ({kinds}). Call .spawn() on them, "
                    "or build them with add_to_scene=False if they exist only "
                    f"as data.{copies}",
                    NeverSpawnedMobWarning,
                    stacklevel=_user_stacklevel(),
                )

        # A fade-out is part of the requested output, so it is recorded on the
        # timeline whether or not the scene is being reset afterwards.
        if animate_fade_out:
            scene_finalized = True
            scene.despawn_mobs(retain_history=True, runtime=0.5)
        elif reset:
            # The scene is about to be discarded: keep the historical
            # instantaneous despawn so reset=True behaves exactly as before.
            scene_finalized = True
            with Off(animation_manager=scene.animation_manager):
                scene.despawn_mobs(retain_history=True, runtime=0.5, animate=False)
        else:
            # Leave the authored scene re-renderable: no despawns, no actor
            # filtering. Mobs stay spawned and the timeline stays as written,
            # so authoring can continue after save_video returns.
            scene_finalized = False

        logger.info(f"Encoding video with {codec}")

        # Hidden, and named for this process, as a still's temporary is
        # (``_still_frames._save_image``): ``intro_temp.mp4`` could be a file
        # of the user's, which FFmpeg's ``-y`` overwrote and the cleanup below
        # then deleted, and two processes rendering one destination at once (a
        # daemon run beside a direct one) wrote the same file. The suffix is
        # kept: FFmpeg picks the container from it.
        _remove_stale_video_temporaries(destination)
        hidden = f".{destination.stem}.{os.getpid()}.tmp"
        temp_file_path = destination.with_name(f"{hidden}{destination.suffix}")
        audio_file_path = destination.with_name(f"{hidden}.wav")
        script_file_path = destination.with_name(f"{destination.stem}_script.txt")

        logger.info(f"Began rendering {destination}")
        start_time = time.perf_counter()
        audiofile = None
        if suffix == ".gif" and scene.effects:
            # Asked for, FFmpeg refuses the whole file ("gif muxer supports
            # only codec gif"), after the render.
            warnings.warn(
                f"GIF has no audio track, so {destination.name} is written "
                "without this Scene's sound. Write .mp4, .mov, .webm or .mkv "
                "to keep it.",
                UnsupportedFeatureWarning,
                stacklevel=_user_stacklevel(),
            )
        elif suffix != ".gif":
            audiofile = scene.save_audio(
                str(audio_file_path),
                video_settings.audio_sample_rate,
                nbytes=4,
                codec="pcm_s32le",
            )
        if audiofile is not None:
            if not getattr(scene, "_suppress_automatic_transcript", False):
                script_file_path.write_text(
                    scene.audio_manager.video_transcript,
                    encoding="utf-8",
                )
            logger.info("Audio rendered, now rendering video")

        # The writer spawns its ffmpeg process at construction, so the
        # override only needs to span this call; it is restored right after.
        with override_moviepy_ffmpeg_binary(encode_binary):
            file_writer = get_file_writer(
                str(temp_file_path),
                video_settings.resolution,
                codec,
                video_settings.frames_per_second,
                scene.background_is_transparent(),
                ffmpeg_params,
                audiofile,
                audio_codec,
            )
        scene._render_to_video(
            file_writer,
            str(temp_file_path),
            str(destination),
            background=frame_background_override,
            despawn_camera_and_lights=scene_finalized,
            # reset=False leaves the Scene re-renderable, so the render must
            # not consume the derived state a later render depends on. With
            # reset=True the timeline is rebuilt anyway.
            preserve_authoring_state=not reset,
            **({"passes": pass_job} if pass_job is not None else {}),
            **kwargs,
        )
        walltime = time.perf_counter() - start_time
        plan = getattr(scene, "last_render_plan", None)
        # The absolute path, not the bare name: "Finished rendering out.mp4"
        # left the reader to guess which directory it landed in.
        logger.info("Finished rendering %s in %.1f s", destination, walltime)
        return RenderResult(
            "rendered",
            destination,
            walltime,
            plan,
            passes=dict(pass_job.directories) if pass_job is not None else {},
        )
    except OSError as error:
        kept_video = getattr(error, "algan_kept_video", None)
        raise
    finally:
        if pass_job is not None:
            # A no-op after a successful publish; after a failure it removes
            # the partial sequences, leaving any earlier render's passes.
            pass_job.discard()
        if file_writer is not None:
            try:
                file_writer.close()
            except Exception:
                logger.debug("Video writer cleanup failed", exc_info=True)
        for temporary in (temp_file_path, audio_file_path):
            if temporary is None or (
                kept_video is not None and str(temporary) == str(kept_video)
            ):
                continue
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.debug(
                    "Could not remove temporary file %s",
                    temporary,
                    exc_info=True,
                )

        scene.set_video_settings(previous_settings, _explicit=previous_explicit)
        if render_started and reset:
            # Cleanup is unconditional, including failures during audio setup,
            # writer construction, rendering, or final file replacement.
            scene.reset()
        else:
            # Preflight failures, skipped renders and ordinary reset=False
            # renders all leave the authored scene and audio timeline intact.
            (
                scene.background_frame,
                scene.background,
                scene.background_is_set,
            ) = previous_background


# @compiled
def render_all_funcs(
    module_name,
    video_settings=None,
    profile=False,
    overwrite=True,
    start_index=0,
    max_rendered=-1,
    output_directory=None,
    output_root=None,
    file_extension="mp4",
    smoke_test=False,
    prefix=None,
    funcs=None,
    speech_source=None,
    **kwargs,
):
    def run(output_directory=None, video_settings=None, output_root=None, prefix=None):
        if funcs is None:
            module = (
                sys.modules[module_name]
                if isinstance(module_name, str)
                else module_name
            )
            if prefix is None:
                prefix = module.__name__
            defined_functions = [
                (function_name, function)
                for function_name, function in inspect.getmembers(
                    module, inspect.isfunction
                )
                if function.__module__[: len(prefix)] == prefix
            ]
            registered = [
                (getattr(function, "__algan_scene_name__", function_name), function)
                for function_name, function in defined_functions
                if getattr(function, "__algan_scene__", False)
            ]
            if registered:
                scene_funcs = registered
            else:
                scene_funcs = [
                    (function_name, function)
                    for function_name, function in defined_functions
                    if len(callable_signature(function).parameters) == 0
                ]
                if scene_funcs:
                    warnings.warn(
                        "render_all_funcs is using legacy implicit zero-argument "
                        "function discovery. Decorate scene entry points with @algan_scene "
                        "to prevent helper functions from rendering accidentally.",
                        LegacySceneDiscoveryWarning,
                        stacklevel=2,
                    )
            scene_funcs.sort(key=lambda item: item[1].__code__.co_firstlineno)
        else:
            scene_funcs = funcs

        if video_settings is None:
            video_settings = SETTINGS.video

        if output_root is None:
            output_root = SETTINGS.paths.output_root
        if output_directory is None:
            output_directory = SETTINGS.paths.output_directory
        output_directory = os.path.join(
            output_directory,
            module_name if isinstance(module_name, str) else module_name.__name__,
        )
        start = start_index + len(scene_funcs) if start_index < 0 else start_index
        end = len(scene_funcs) if max_rendered < 0 else start + max_rendered

        results = []
        from algan.scene import Scene

        for index, (scene_name, function) in list(enumerate(scene_funcs))[start:end]:
            with Scene(video_settings=video_settings) as active_scene:
                if "background" in kwargs:
                    active_scene.set_background(kwargs["background"], overwrite=False)
                active_scene.audio_manager.set_speech_source(speech_source)
                function()
                if not smoke_test:
                    results.append(
                        active_scene.save_video(
                            Path(output_root)
                            / output_directory
                            / f"{index}_{scene_name}.{file_extension}",
                            video_settings=video_settings,
                            overwrite=overwrite,
                            **kwargs,
                        )
                    )
        return results

    if profile:
        pr = cProfile.Profile()
        start = time.time()
        pr.enable()
        out = run(output_directory, video_settings, output_root, prefix)
        pr.disable()
        end = time.time()

        with open("profiler_dump.txt", "w") as f:
            ps = pstats.Stats(pr, stream=f).sort_stats(pstats.SortKey.CUMULATIVE)
            ps.print_stats()
        ps = pstats.Stats(pr).sort_stats(pstats.SortKey.CUMULATIVE)
        ps.print_stats()
        logger.info(f"took {end - start} seconds.")
        return out
    else:
        return run(output_directory, video_settings, output_root, prefix)


def profile_func(func):
    pr = cProfile.Profile()
    start = time.time()
    pr.enable()
    out = func()
    pr.disable()
    end = time.time()

    with open("profiler_dump.txt", "w") as f:
        ps = pstats.Stats(pr, stream=f).sort_stats(pstats.SortKey.CUMULATIVE)
        ps.print_stats()
    ps = pstats.Stats(pr).sort_stats(pstats.SortKey.CUMULATIVE)
    ps.print_stats()
    logger.info(f"took {end - start} seconds.")
    return out


@dataclass(frozen=True)
class _ClipStreams:
    """What one concatenation input carries, as FFmpeg reports it."""

    path: Path
    duration: float | None
    video_codec: str | None
    pixel_format: str | None
    size: tuple[int, int] | None
    fps: str | None
    audio_codec: str | None = None
    sample_rate: int | None = None
    channel_layout: str | None = None


# FFmpeg's ``-i`` report names the codec a stream holds; padding a silent clip
# needs the encoder that writes it. A codec missing here is encoded under its
# own name, which is right for FLAC, ALAC and the PCM family.
_AUDIO_ENCODERS = {
    "aac": "aac",
    "mp3": "libmp3lame",
    "opus": "libopus",
    "vorbis": "libvorbis",
}


def _probe_clip(binary: str, path: Path) -> _ClipStreams:
    """Read the stream layout of ``path`` from FFmpeg's ``-i`` report.

    FFmpeg exits non-zero here (no output was named), so only its report is
    read. The first video and first audio stream are the ones the concat
    demuxer joins.
    """
    report = subprocess.run(
        [binary, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stderr
    duration = None
    if match := re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", report):
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    video = re.search(r"Stream #\d+:\d+\S*: Video: (.*)", report)
    audio = re.search(r"Stream #\d+:\d+\S*: Audio: (.*)", report)
    video_codec = pixel_format = size = fps = None
    if video:
        description = video.group(1)
        video_codec = description.split()[0].rstrip(",")
        fields = [field.strip() for field in description.split(",")]
        if len(fields) > 1:
            pixel_format = fields[1].split("(")[0].strip()
        # After a comma: the codec tag before it, "(avc1 / 0x31637661)",
        # also reads as WxH.
        if match := re.search(r",\s*(\d+)x(\d+)\b", description):
            size = (int(match.group(1)), int(match.group(2)))
        if match := re.search(r"([\d.]+(?:k)?) (?:fps|tbr)", description):
            fps = match.group(1)
    audio_codec = sample_rate = channel_layout = None
    if audio:
        description = audio.group(1)
        audio_codec = description.split()[0].rstrip(",")
        if match := re.search(r"(\d+) Hz, ([^,]+)", description):
            sample_rate = int(match.group(1))
            channel_layout = match.group(2).strip()
    return _ClipStreams(
        path,
        duration,
        video_codec,
        pixel_format,
        size,
        fps,
        audio_codec,
        sample_rate,
        channel_layout,
    )


def _check_clips_can_be_joined(clips: list[_ClipStreams], reencode: bool) -> None:
    """Refuse inputs the concat demuxer would stream-copy into a broken file.

    The demuxer takes its stream layout from the first input and FFmpeg exits
    0 regardless, so a mismatch has to be caught here or it is silent. A
    stream copy of clips that differ in resolution, frame rate, codec or
    pixel format is malformed, so it is refused. Re-encoding does give a
    playable file, but in the first clip's resolution and frame rate: later
    clips are scaled to that size without regard to their aspect ratio, so
    that is warned about rather than refused.
    """
    first = clips[0]
    no_video = [clip.path.name for clip in clips if clip.video_codec is None]
    if no_video:
        raise AlganConfigurationError(
            "Cannot concatenate videos; FFmpeg finds no video stream in "
            + ", ".join(no_video)
            + ". Render those scenes again."
        )
    checked = [
        ("resolution", "size"),
        ("frame rate", "fps"),
        ("video codec", "video_codec"),
        ("pixel format", "pixel_format"),
    ]
    for label, attribute in checked:
        differing = [
            clip
            for clip in clips
            if getattr(clip, attribute) != getattr(first, attribute)
        ]
        if not differing:
            continue
        other = differing[0]
        difference = (
            f"{first.path.name} has {getattr(first, attribute)} but "
            f"{other.path.name} has {getattr(other, attribute)}"
        )
        if not reencode:
            hint = (
                "Render every scene with the same video settings, or pass "
                f"reencode=True to convert them all to the first clip's {label}."
                if attribute in ("size", "fps")
                else "Pass reencode=True to re-encode them to one codec."
            )
            raise AlganConfigurationError(
                f"Cannot concatenate videos with different {label}s: "
                f"{difference}. {hint}"
            )
        if attribute in ("size", "fps"):
            warnings.warn(
                f"Concatenating videos with different {label}s: {difference}. "
                f"The joined video uses the first clip's {label}"
                + (
                    "; the others are stretched to it, which distorts them "
                    "if their aspect ratio differs."
                    if attribute == "size"
                    else "; frames of the others are dropped or repeated to match."
                )
                + " Render every scene with the same video settings to avoid this.",
                AlganWarning,
                stacklevel=_user_stacklevel(),
            )
    if not reencode:
        with_audio = [clip for clip in clips if clip.audio_codec is not None]
        for clip in with_audio[1:]:
            layout = (clip.audio_codec, clip.sample_rate, clip.channel_layout)
            expected = (
                with_audio[0].audio_codec,
                with_audio[0].sample_rate,
                with_audio[0].channel_layout,
            )
            if layout != expected:
                raise AlganConfigurationError(
                    "Cannot stream-copy audio tracks that differ: "
                    f"{with_audio[0].path.name} has {expected} but "
                    f"{clip.path.name} has {layout}. Pass reencode=True to "
                    "re-encode them to one format."
                )


def _with_silent_track(
    binary: str, clip: _ClipStreams, like: _ClipStreams, padded: Path
) -> Path:
    """Copy ``clip`` with a silent audio track shaped like ``like``'s audio.

    Algan writes no audio stream at all for a scene with no sound, and the
    concat demuxer takes its stream layout from the first input, so a silent
    first scene used to drop every later scene's narration. The video is
    stream-copied; only the silence is encoded, in the codec, sample rate and
    channel layout of the clips it is joined to, so stream copying still
    applies to the joined audio.
    """
    encoder = _AUDIO_ENCODERS.get(like.audio_codec, like.audio_codec)
    # The silence is cut to the clip's length, so the clip keeps its duration
    # and the scenes after it stay in sync with their sound.
    command = [binary, "-v", "error", "-i", str(clip.path), "-f", "lavfi"]
    if clip.duration is not None:
        command += ["-t", f"{clip.duration:.6f}"]
    command += [
        "-i",
        f"anullsrc=r={like.sample_rate}:cl={like.channel_layout}",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        encoder,
        "-shortest",
        "-y",
        str(padded),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise AlganConfigurationError(
            f"Could not give the silent clip {clip.path.name} an audio track to "
            f"match {like.path.name} ({like.audio_codec}, {like.sample_rate} Hz, "
            f"{like.channel_layout}): {result.stderr.strip()}"
        )
    return padded


def concatenate_videos(
    directory: str | Path,
    threads: int | None = None,
    reencode: bool = False,
    output_file: str | Path = "output.mp4",
    input_files: Iterable[str | Path] | None = None,
) -> Path | None:
    """Join MP4 clips into one video using FFmpeg.

    An explicit manifest is validated before encoding or replacing the output,
    and its order is preserved. Without a manifest, clips are sorted by their
    numeric filename prefix, such as ``1_intro.mp4`` then ``2_scene.mp4``.
    FFmpeg is the binary ``save_video`` encodes with:
    ``SETTINGS.paths.ffmpeg_binary`` when set, else the one bundled with
    Algan's dependencies, so no FFmpeg needs to be on the PATH.

    Parameters
    ----------
    directory
        Directory containing the clips; relative paths resolve from here.
    threads
        FFmpeg encoder thread count. Defaults to ``None``, using the CPU count.
    reencode
        Re-encode to H.264/AAC instead of copying streams. Defaults to ``False``;
        stream copying requires the clips to share their resolution, frame
        rate, video codec, pixel format and audio format. Re-encoding joins
        clips that differ, in the first clip's resolution and frame rate, and
        warns when it has to convert one. When some clips have sound and others
        have none, the silent ones are given a silent track first, so a silent
        opening scene does not drop the narration of the scenes after it.
    output_file
        Output path, absolute or relative to ``directory``. Defaults to
        ``"output.mp4"``. An existing output is overwritten when FFmpeg runs.
    input_files
        Ordered iterable of clip paths. Defaults to ``None``, selecting all MP4
        files directly in ``directory`` except the output itself.

    Returns
    -------
    pathlib.Path or None
        Absolute output path on success, or ``None`` when no clips were found
        or FFmpeg failed.

    Raises
    ------
    FileNotFoundError
        If an explicitly listed clip is missing, or FFmpeg is unavailable.
    ValueError
        If an explicit input is not an MP4, names the output itself, or a path
        contains a newline that FFmpeg's concat format cannot represent.
    AlganConfigurationError
        If a clip has no video stream, or, without ``reencode``, the clips
        differ in resolution, frame rate, codec, pixel format or audio format.
        It is a ``ValueError``.

    Warns
    -----
    AlganWarning
        If ``reencode`` is set and the clips differ in resolution or frame
        rate, which the joined video takes from the first clip.

    Examples
    --------
    Join two previously rendered clips in the requested order:

    .. code-block:: python

        from algan import concatenate_videos

        concatenate_videos("algan_outputs", input_files=["intro.mp4", "end.mp4"])
    """
    # Default to CPU count
    if threads is None:
        threads = multiprocessing.cpu_count()

    dir_path = Path(directory).resolve()

    output_path = Path(output_file)
    if not output_path.is_absolute():
        output_path = dir_path / output_path
    output_path = output_path.resolve()

    # Find all .mp4 files, excluding the combined output when it lives in the
    # same directory as its inputs. Project passes its exact scene manifest so
    # unrelated MP4 files in the output directory cannot join the final video.
    if input_files is None:
        candidates = dir_path.glob("*.mp4")
    else:
        candidates = [
            path if (path := Path(file)).is_absolute() else dir_path / path
            for file in input_files
        ]
        missing = [path for path in candidates if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Cannot concatenate videos; missing input files: "
                + ", ".join(str(path) for path in missing)
            )
        invalid = [
            path
            for path in candidates
            if path.suffix.lower() != ".mp4" or path.resolve() == output_path
        ]
        if invalid:
            raise ValueError(
                "Invalid concat inputs (expected MP4 clips distinct from the output): "
                + ", ".join(str(path) for path in invalid)
            )
    mp4_files = [
        path
        for path in candidates
        if path.suffix.lower() == ".mp4"
        and path.exists()
        and path.resolve() != output_path
    ]

    if not mp4_files:
        logger.warning(f"No .mp4 files found in {directory}")
        return None

    # Sort by numeric prefix
    def get_prefix_number(file_path):
        match = re.match(r"(\d+)_", file_path.name)
        if match:
            return int(match.group(1))
        # Files without numeric prefix go to end, maintain alphabetical order
        return float("inf")  # , file_path.name)

    sorted_files = (
        sorted(mp4_files, key=get_prefix_number) if input_files is None else mp4_files
    )

    # The binary save_video encodes with, so concatenation works wherever
    # rendering does -- including with no FFmpeg on the PATH.
    binary = _software_ffmpeg_binary()
    clips = [_probe_clip(binary, path) for path in sorted_files]
    _check_clips_can_be_joined(clips, reencode)

    # FFmpeg reads the clips to join from a list file. It gets a folder of its
    # own: beside the clips, under a fixed name, two runs shared one list and a
    # user's file of that name was overwritten and then deleted.
    scratch = tempfile.TemporaryDirectory(prefix="algan_concat_")
    concat_file = Path(scratch.name) / "clips.txt"
    padding = None
    try:
        with_audio = [clip for clip in clips if clip.audio_codec is not None]
        if with_audio and len(with_audio) < len(clips):
            # Beside the output, so the padded copies are on its filesystem
            # and are removed with the concat list whatever happens.
            padding = tempfile.TemporaryDirectory(
                prefix=".algan_concat_", dir=output_path.parent
            )
            sorted_files = [
                clip.path
                if clip.audio_codec is not None
                else _with_silent_track(
                    binary,
                    clip,
                    with_audio[0],
                    Path(padding.name) / f"{index}_{clip.path.stem}.mp4",
                )
                for index, clip in enumerate(clips)
            ]
            logger.info(
                f"Gave {len(clips) - len(with_audio)} silent clip(s) a silent "
                "audio track so the joined video keeps every scene's sound."
            )
        with open(concat_file, "w", encoding="utf-8") as f:
            for video_file in sorted_files:
                # Absolute paths, single-quoted. Inside the quotes FFmpeg reads a
                # backslash literally, so only Windows, where it is the path
                # separator, rewrites it; elsewhere it is part of a name.
                abs_path = str(video_file.resolve())
                if os.sep == "\\":
                    abs_path = abs_path.replace("\\", "/")
                if "\n" in abs_path or "\r" in abs_path:
                    raise ValueError("FFmpeg concat paths cannot contain newlines")
                abs_path = abs_path.replace("'", "'\\''")
                f.write(f"file '{abs_path}'\n")

        cmd = [binary, "-f", "concat", "-safe", "0"]
        cmd.extend(["-i", str(concat_file)])

        if reencode:
            # Re-encode with multithreading
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "23",
                    "-threads",
                    str(threads),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                ]
            )
            logger.info(f"Re-encoding with {threads} threads...")
        else:
            # Stream copy (fast, no re-encoding, but limited multithreading benefit)
            cmd.extend(["-c", "copy"])
            logger.info("Using stream copy (no re-encoding)...")

        cmd.extend(["-y", str(output_path)])  # -y to overwrite without asking

        logger.info(f"\nConcatenating {len(sorted_files)} videos:")
        for i, clip in enumerate(clips, 1):
            logger.info(f"  {i}. {clip.path.name}")
        logger.info(f"\nOutput: {output_path}\n")

        # Run ffmpeg
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )

        if result.returncode == 0:
            logger.info(f"✓ Successfully created {output_path.name}")
            logger.info(f"  Size: {output_path.stat().st_size / (1024 * 1024):.2f} MB")
            return output_path
        else:
            logger.error("✗ Error running ffmpeg:")
            logger.error(result.stderr)
            return None

    finally:
        scratch.cleanup()
        if padding is not None:
            padding.cleanup()


def combine_scenes(directory):
    ext = None
    output_text_file = os.path.join(directory, "transcript.txt")
    transcript = ""
    video_files = []

    def starts_with_int(s):
        try:
            int(s.split("_")[0])
            return True
        except ValueError:
            return False

    for f in sorted(
        [_ for _ in os.listdir(directory) if starts_with_int(_)],
        key=lambda x: int(x.split("_")[0]),
    ):
        if f.endswith(".mp4"):
            video_files.append(os.path.join(directory, f))
            if ext is None:
                ext = f.split(".")[-1]
        elif f.endswith(".txt"):
            with open(os.path.join(directory, f)) as f:
                transcript += f.read()

    with open(output_text_file, "w") as f:
        f.write(transcript)

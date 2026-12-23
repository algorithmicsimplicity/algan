========================
Saving Videos and Images
========================

Algan provides two main methods for rendering your scenes: :meth:`~algan.scene.Scene.save_video`
for videos and :meth:`~algan.scene.Scene.save_frame` for one or multiple frames (images).
Both of them use the same protocol for deciding where the output is produced,
and both can be passed :class:`~.VideoSettings` as a parameter.
``Scene.save_frame`` additionally takes an ``at`` parameter which is used
to specify the set of time stamps to render frames at. ``at`` defaults to None
which means the current point in time when ``Scene.save_frame`` is called.

.. note::

    Neither method alters your scene, so you can call them anywhere in your
    script and as many times as you like -- including from inside a ``with``
    block that has not finished yet, which renders everything recorded so far.
    ``save_video`` takes ``reset=True`` if you *do* want the old destructive
    behaviour: despawn everything and rebuild the timeline.

Changing the video settings
===========================

By default, videos are rendered at low quality: 864x486 at 15 frames per
second. That keeps your edit-and-preview loop fast. When you want a
better-looking render, pass a quality preset as the second parameter:

.. algan:: SavingHelloWorldHD

    from algan import *

    text = Text('Hello World!', font_size=100)
    text.spawn()

    Scene.save_video("my_video", HD)

Algan provides the following built-in presets:

.. list-table::
   :header-rows: 1
   :widths: 20 25 15

   * - Preset
     - Resolution
     - Frame rate
   * - ``SMOKE_TEST``
     - 32 x 32
     - 2
   * - ``PREVIEW``
     - 704 x 396
     - 10
   * - ``LD`` (the default)
     - 864 x 486
     - 15
   * - ``MD``
     - 1280 x 720
     - 30
   * - ``HD``
     - 1920 x 1080
     - 30
   * - ``PRODUCTION``
     - 2560 x 1440
     - 60
   * - ``UHD``
     - 3840 x 2160
     - 60
   * - ``THUMBNAIL``
     - 1280 x 720
     - 1

The preset applies to that render only. If you want to change the default for
every render in your script, set it once on the global
:doc:`SETTINGS <../reference_index/settings>` object instead:

.. code-block:: python

    from algan import *

    SETTINGS.video.set(HD)

Presets are immutable, so you can safely build variations from them without
disturbing the original:

.. code-block:: python

    HD_60 = HD.set(frames_per_second=60)

See :meth:`~algan.scene.Scene.save_video` for the full list of parameters,
:class:`~.VideoSettings` for building custom settings from scratch, and
:doc:`settings` for everything else you can configure.
:doc:`performance_and_quality` says which of these knobs is worth reaching for
when a render is too slow.

Where the output file goes
==========================

By default, the file is saved into an ``algan_outputs`` directory next to your
script file, as an ``.mp4`` for videos (or ``.mov`` if your background is
transparent) and a ``.png`` for frames. This can be changed by adding paths or
extensions to the name parameter.

.. code-block:: python

    Scene.save_video("my_video")                    # algan_outputs/my_video.mp4
    Scene.save_video("my_video.mov")                # algan_outputs/my_video.mov
    Scene.save_video("renders/final.mp4")           # renders/final.mp4
    Scene.save_video("/tmp/absolute.mp4")           # exactly where you said
    Scene.save_frame("shot")                        # shot.png at t=current_time
    Scene.save_frame("shot.jpg", at=-0.5)           # shot.jpg at t=current_time - 0.5s
    Scene.save_frame("shot.png", at=[0.5, 1, 1.5])  # shot_0.5.png, shot_1.png, shot_1.5.png

A bare name goes to the output directory; anything with a directory in it is
used exactly as written. Passing a sequence to ``at`` appends each time stamp to
the stem and returns a list of results, one per frame; a single ``at`` (or none)
writes the one file you named and returns one result.

:meth:`~algan.scene.Scene.save_video` and :meth:`~algan.scene.Scene.save_frame` return a
small result object describing what it did, which is handy in scripts:

.. code-block:: python

    result = Scene.save_video("my_video")
    print(result.output_path, result.walltime_seconds)

Choosing the video encoder
==========================

By default videos are encoded with FFmpeg's ``libx264`` at high quality
(``-crf 17 -preset slower``), which is CPU work. On machines with an NVIDIA
GPU whose driver exposes the NVENC encoder engine, Algan instead encodes with
``h264_nvenc``, leaving the CPU to the renderer; on everything else it keeps
the software encoder. The choice is automatic and silent: once per process,
Algan looks for an FFmpeg binary that can actually drive NVENC -- first the
binary named by the ``FFMPEG_BINARY`` environment variable (if set), then the
one moviepy is configured with, then ``ffmpeg`` on the ``PATH`` -- checks each
for the encoder and a working test encode, and encodes with the first that
passes, running that binary for the encode. This matters because moviepy is
often configured with a stripped-down static FFmpeg build that has no NVENC
encoders even on machines where the system's ffmpeg can use them. When no
candidate qualifies, videos fall back to software encoding on moviepy's own
binary.

You can pin the choice yourself by setting the ``ALGAN_VIDEO_ENCODER``
environment variable to ``software`` (always ``libx264``, today's exact
behaviour), ``nvenc`` (always ``h264_nvenc``), or ``auto`` (the default).
The automatic choice only applies when you have not passed an explicit
``codec``; if your ``ffmpeg_params`` carry x264 rate-control flags
(``-preset`` / ``-crf``) they are honoured by staying on ``libx264``.

.. code-block:: bash

    # Keep encoding on the CPU even when an NVENC encoder is available.
    ALGAN_VIDEO_ENCODER=software python my_scene.py

All of this is H.264, which ``.mp4``, ``.mov``, ``.mkv`` and ``.avi`` hold.
``.webm`` is encoded with VP9 (``libvpx-vp9``) and its sound with Opus, and
``.gif`` with FFmpeg's ``gif`` encoder, one palette per frame. A GIF has no
audio track, so a Scene's sound is left out of it, with a warning.

Colours are stored as BT.709, limited range, and the file says so, so a colour
plays back as you wrote it. If your ``ffmpeg_params`` set the colour options
themselves (``-colorspace``, ``-color_range`` and the like) or add a filter with
``-vf``, Algan leaves the conversion to FFmpeg and to you.

Exporting additive glow and coverage together
==============================================

Enable :meth:`~.Scene.set_premultiplied_over` to put opaque geometry,
translucent geometry and additive glow in one transparent clip:

.. code-block:: python

    from algan import *

    Scene.set_background(TRANSPARENT)
    Scene.set_premultiplied_over()
    Circle(color=YELLOW, glow=1.0).spawn()
    Scene.save_video("glow.mov")

The equivalent constructor keyword is ``Scene(premultiplied_over=True)``.
The setting defaults to False, belongs to one Scene, survives ``reset()``, and
is ignored for opaque backgrounds. It also applies to ``save_frame`` and
``get_frames``. Ordinary image/video viewers generally do not display this
export correctly; use it as a compositing intermediate.

Bloom adds to RGB and leaves coverage alpha untouched. A halo can therefore
contain RGB even where alpha is zero. After decoding RGB from sRGB to linear
light, combine the clip with a linear-light backdrop using:

.. math::

    C_{out} = C_{clip} + (1 - \alpha_{clip}) C_{backdrop}.

For transparent backdrops, the output alpha is
``alpha_clip + (1 - alpha_clip) * alpha_backdrop``. Opaque geometry replaces
the backdrop; a zero-alpha halo adds light without obscuring it.

This mode requires ``SETTINGS.raytracing.linear_color_space=True``,
``tonemapping=False``, and
``SETTINGS.raytracing.experimental.post_process_tonemap=True`` (all defaults).
Incompatible settings raise an error before rendering. Exposure scales the
clip's light only; apply a shared exposure or a nonlinear tone curve after
compositing if it should affect the backdrop too.

The standard bloom pass honors the mode whether it is the default, explicitly
passed as ``post_processes=(bloom_filter,)``, or tuned with
``functools.partial``. Custom passes must preserve coverage alpha and linear
premultiplied RGB themselves. Render with ``TRANSPARENT`` for foreground-only
bloom; any authored partially transparent background is part of the exported
layer and can contribute to its bloom.

Precision and parity
--------------------

``.mov`` defaults to ProRes 4444 in this mode, and to lossless PNG otherwise.
``.mkv`` and ``.avi`` retain PNG; ``.webm`` retains VP9 with alpha. An explicit
``codec=`` wins. The built-in ProRes profile and pixel format remain in place
when adding custom ``ffmpeg_params``; later caller options can override them.

RGB and alpha are still quantized to **8 bits before encoding**. ProRes is an
editor-compatible container codec here, not an increase in source precision.
RGB above linear 1 is clipped, and lossy codecs can introduce additional error.
PNG output preserves the samples, including RGB at zero alpha, but these
samples require the same custom interpretation as the video.

The export contains bloom from its own layer. It does not reproduce every
opaque Algan render over arbitrary footage: the normal opaque bloom pass also
blurs backdrop light visible through translucent geometry and antialiased
edges. Nonlinear tonemapping and content-dependent antialiasing likewise do
not commute with compositing. The guarantee is the linear over equation for
the exported layer, not universal parity with backdrop-dependent rendering.
Colored transmission/refraction of an external plate also cannot be represented
by a single coverage alpha.

Resolve / Fusion processing contract
------------------------------------

The stored RGB is ``sRGB(linear premultiplied RGB)``. It is **not**
``alpha * sRGB(straight RGB)``. Merely choosing an alpha-mode label is not
sufficient to guarantee the correct color processing. The required order is:

1. Load the RGB and alpha without discarding RGB at zero alpha or multiplying
   RGB by alpha.
2. Decode the clip's RGB directly from sRGB to linear Rec.709, leaving alpha
   untouched. Do not surround this decoding step with alpha divide/multiply
   operations (including a color node's Pre-Divide/Post-Multiply option).
3. Convert the backdrop to the same linear working space using its own input
   color interpretation.
4. Apply premultiplied over. In Fusion this is a Normal/Over Merge with its
   Additive/Subtractive control at Additive. Do not use an Add blend mode:
   that would lose the geometry's occlusion of the backdrop.
5. Apply the desired display transform to the combined result.

Resolve's import and color-management behavior varies with the project setup.
This processing contract is tested numerically and through FFmpeg, but the
Resolve UI chain has not been validated interactively. Before production use,
test a clip containing an opaque patch, a partial-alpha edge and a nonzero-RGB,
zero-alpha patch over a mid-grey and a bright colored plate. The opaque patch
must replace the plate, and the zero-alpha patch must add its decoded light.
Check the partial-alpha edge numerically too: preserving the halo alone does
not prove the input color transform is correct.

.. _saving-render-passes:

Render passes for compositing
=============================

Pass ``passes`` to write **auxiliary passes** beside the video: per-pixel
depth, surface normals and object IDs that a compositor or video editor can use
for fog, depth-driven blur, relighting and per-object mattes.

.. code-block:: python

    from algan import *

    title = Text("Depth").move_to(UP * 2).spawn()
    Sphere(color=BLUE).spawn()
    Cube(size=0.8, color=RED).move_to(RIGHT * 2.5 + IN * 2).spawn()

    Scene.save_video("shot", passes=("depth", "normal", "object_id"))

Any subset, in any order, works; ``passes="depth"`` asks for one.
:meth:`~algan.scene.Scene.save_frame` takes the same argument. Next to
``shot.mp4`` this writes:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Contents
   * - ``shot.mp4.depth/shot.mp4.depth.00000.exr`` ...
     - **Depth.** 32-bit float OpenEXR, one channel. The distance from the
       camera to the surface along the camera's forward axis (planar depth, not
       ray length), in world units. Pixels that hit nothing hold ``1e10``,
       Blender's convention for "infinitely far".
   * - ``shot.mp4.normal/shot.mp4.normal.00000.png`` ...
     - **Normal.** 16-bit RGB PNG. The surface's unit shading normal in
       **camera space** -- x toward screen right, y toward screen up, z toward
       the camera -- encoded ``rgb = n * 0.5 + 0.5`` (so a surface facing the
       camera is ``(0.5, 0.5, 1.0)``, the familiar lavender). Decode with
       ``n = rgb * 2 - 1``. Pixels that hit nothing are black.
   * - ``shot.mp4.object_id/shot.mp4.object_id.00000.png`` ...
     - **Object ID.** 8-bit RGB PNG. Every object is one flat colour, so a
       keyer matching that exact value isolates it; black is nothing. The
       colours are hashed from the IDs, so they are distinct but arbitrary --
       some pale, grey or dark -- and ``shot.mp4.passes.json`` lists each one.
   * - ``shot.mp4.passes.json``
     - What the files contain: the encodings above, the resolution, frame rate
       and frame count, and every object ID with its colour and the Mob it
       stands for.

Each video pass is a numbered **image sequence** in its own directory, one image
per video frame, numbered from ``00000``: select the first file to import it
into DaVinci Resolve, Premiere, After Effects, Final Cut, Nuke or Blender, and
set it to the video's frame rate if the editor asks. Image sequences are
lossless, carry 16-bit and float data that video codecs cannot, and every editor
reads them. A still writes one file per pass instead: ``shot.png`` gains
``shot.png.depth.exr``, ``shot.png.normal.png``, ``shot.png.object_id.png`` and
``shot.png.passes.json``. Every name includes the output's own extension, so a
still and a video sharing a stem never share passes. The paths also come back
on the result, as
``result.passes`` (``{"depth": Path(...), ...}``).

**Which object gets which ID.** An object is the highest Mob above a piece of
geometry that is not just a grouping container: a ``Text`` is one object, not
one per glyph; a ``Cube`` is one object, not six faces; and a ``Group(a, b)``
is two objects, ``a`` and ``b``. To choose yourself, set ``pass_index`` on a
Mob before rendering:

.. code-block:: python

    equation = MathTex(r"e^{i\pi} + 1 = 0").spawn()
    equation.pass_index = 1                 # the whole equation is object 1
    labels = Group(Text("a"), Text("b")).spawn()
    labels.pass_index = 2                   # both labels share object 2

A ``pass_index`` is an integer from 1 to 65535. It applies to the Mob and every
descendant that does not set its own, so it merges several objects into one
matte, or gives one member of a group a matte of its own. It works on Mobs drawn
as objects of their own: one glyph of a ``Text`` or one face of a ``Cube`` is
drawn by its object, so tagging the part alone has no effect. IDs without an
explicit ``pass_index`` are derived from the object's Mob and stay the same from
one render of the same script to the next. An object keeps its ID through a
``become()``, including a morph into a different kind of shape.
The sidecar lists each ID's colour, so you can key an object by
colour or look one up by name.

What every pass samples, and what that implies:

* **One ray through each pixel's centre, with no lens.** Passes are
  not anti-aliased -- object edges are stair-stepped, which is what an ID matte
  needs (each pixel belongs to exactly one object) -- and they ignore
  ``camera.aperture``, so the depth pass stays sharp for depth-of-field done in
  the editor. The default renderer and the path tracer produce identical
  passes, whatever ``samples_per_pixel`` is.
* **The first surface at least half opaque.** A surface below 50% opacity is
  looked through, like Blender's pass alpha threshold. Opacity is coverage, not
  transparency: a glass sphere is fully opaque here and is what the passes
  record, not what shows through it.
* **The background is not a surface.** A background colour, image or
  environment map leaves depth at ``1e10``, the normal black and the ID ``0``.

Passes cost one extra ray per output pixel per frame, one FFmpeg encoder per
pass, and some extra render memory. The 16-bit normal pass is the slowest to
encode -- a fast render at 1080p can end up waiting on it.

Working with projects
=====================

A single ``.py`` file with one ``Scene.save_video()`` at the end is great for
quickly making a short video. But when working on longer videos with
multiple scenes, you want to be able to chunk up the rendering correspondingly --
re-render scene 7 without touching the other eleven, keep the output names
stable, and stitch the result together at the end.

:class:`~algan.project.Project` is the layer that does that. It owns a list of
zero-parameter scene functions, their identifiers, their output directories and
the concatenation into the complete video, and it can render any subset of them
from the command line. See :doc:`multi_scene_projects`.

See Also
========

* :meth:`~algan.scene.Scene.save_video` and
  :meth:`~algan.scene.Scene.save_frame` -- the full parameter lists.
* :doc:`settings` -- how ``video_settings`` and the output paths resolve, and
  how to override settings temporarily.
* :doc:`performance_and_quality` -- what each quality setting costs.
* :doc:`multi_scene_projects` -- rendering a video made of many scenes.
* :doc:`transparent_backgrounds` -- rendering with an alpha channel, and why
  that changes the container.
* :doc:`cameras` -- depth of field, which the render passes deliberately leave
  out.
* :doc:`backgrounds_and_post_processing` -- ``background`` and
  ``post_processes``.

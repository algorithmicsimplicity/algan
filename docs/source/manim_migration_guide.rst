=====================
Manim Migration Guide
=====================

If you already know Manim, you do not need the tutorial series to get started.
This page maps what you know onto Algan: the ``self.play`` model becomes lazy,
Scene-owned recording; angles become degrees; mobjects become Mobs. It ends with
a step-by-step sequence for porting a larger project.

Two things are worth knowing before you read the rest:

* **Algan records animations rather than playing them.** Nothing renders until
  :meth:`~algan.scene.Scene.save_video` or
  :meth:`~algan.scene.Scene.save_frame` materializes the timeline.
* **Manim's geometry is still available.** Algan bundles Manim and exposes
  :class:`~algan.mobs.manim_mob.ManimMob` plus compatibility classes for
  ``Axes``, ``NumberPlane``, ``Brace`` and the rest, so a diagram you already
  have keeps working. :doc:`advanced_user_tutorials/importing_from_manim` covers
  that route in full.

.. seealso::

   :doc:`new_user_tutorials/index` -- the tutorial series, if you would rather
   learn Algan on its own terms than by translation.

A minimal translation
=====================

Manim:

.. algan-doc-check: skip -- the Manim side of a migration comparison

.. code-block:: python

    from manim import *

    class Example(Scene):
        def construct(self):
            square = Square(color=BLUE)
            self.play(Create(square))
            self.play(square.animate.shift(RIGHT))
            self.wait(1)

Algan:

.. algan:: MigratingHelloSquare

    from algan import *

    square = Square(color=BLUE).spawn()
    square.move(RIGHT)
    Scene.wait(1)

    Scene.save_video("example.mp4")

The Algan calls record events on ``scene.timeline_manager``. Rendering happens
only when ``save_video`` or ``save_frame`` materializes that timeline.

Adding and removing objects
===========================

Common translations are:

==============================  =============================================
Manim                           Algan
==============================  =============================================
``self.add(mob)``               ``mob.spawn(animate=False)``
``self.play(Create(mob))``      ``mob.spawn()``
``self.play(FadeOut(mob))``     ``mob.despawn()``
``self.remove(mob)``            ``mob.despawn(animate=False)``
``self.wait(t)``                ``Scene.wait(t)`` or ``mob.wait(t)``
==============================  =============================================

Before a Mob is spawned, modifications configure its initial state without
creating timeline animation. After spawning, animatable modifications record
animations by default.

.. seealso::

   :doc:`new_user_tutorials/getting_started` -- spawning and despawning from
   first principles.

Replacing ``self.play``
=======================

Algan methods such as :meth:`~algan.animatable_base.mob_movement.MobMovementMixin.move`,
:meth:`~algan.animatable_base.mob_movement.MobMovementMixin.move_to`,
:meth:`~algan.animatable_base.mob_orientation.MobOrientationMixin.rotate`,
:meth:`~algan.animatable_base.mob.Mob.scale`,
:meth:`~algan.animatable_base.mob_morph.MobMorphMixin.become`, and animatable
attribute assignments record their own animations:

.. algan:: MigratingRecordedMethods

    from algan import *

    square = Square().spawn()
    square.move(RIGHT)
    square.rotate(90, OUT)
    square.color = RED

    Scene.save_video()

These operations are sequential unless placed in another animation context.
Use :class:`~algan.animation_timeline.animation_contexts.Sync` for one Manim
``self.play`` call containing several simultaneous animations:

.. algan:: MigratingSync

    from algan import *

    square = Square().spawn()
    with Sync():
        square.move(RIGHT)
        square.rotate(90, OUT)

    Scene.save_video()

There are four contexts, and between them they cover what ``self.play`` did:

=========================  ====================================================
Context                    What it does to the changes inside it
=========================  ====================================================
``Seq()``                  One after another. This is the default outside any
                           context.
``Sync()``                 All at once -- one Manim ``self.play`` with several
                           animations in it.
``Lag(ratio)``             Overlapping: each change starts when the previous one
                           is ``ratio`` of the way through. ``Lag(0)`` is
                           ``Sync``, ``Lag(1)`` is ``Seq``.
``Off()``                  Instantly, in a single frame, recording no animation.
=========================  ====================================================

``runtime`` sets a context's total runtime; ``runtime_per_part`` sets the default
runtime of each child animation inside it. Contexts nest, and a nested context
counts as one animation to its parent, which is what makes a complex multi-Mob
sequence readable:

.. algan:: MigratingNesting

    from algan import *

    square = Square(color=BLUE).move(RIGHT * 2).spawn()
    circle = Circle(color=YELLOW).move(LEFT * 2).spawn()

    with Sync():                 # the square and the circle move together
        with Seq():              # ... but the square's two moves are ordered
            square.move(LEFT)
            square.move(DOWN)
        circle.move(RIGHT)

    Scene.save_video()

.. seealso::

   :doc:`new_user_tutorials/combining_animations` -- all of this properly,
   including rate functions and the timing recipes.

The animation classes themselves have no counterparts, because the method call
*is* the animation:

=============================================  ====================================
Manim                                          Algan
=============================================  ====================================
``Create(mob)``, ``Write(text)``,              ``mob.spawn()``
``FadeIn(mob)``, ``GrowFromCenter(mob)``
``FadeOut(mob)``, ``Uncreate(mob)``            ``mob.despawn()``
``Transform(a, b)``,                           ``a = a.become(b)``
``ReplacementTransform(a, b)``
``Rotate(mob, PI / 2)``                        ``mob.rotate(90, OUT)``
``FadeToColor(mob, RED)``                      ``mob.color = RED``
``AnimationGroup(...)``                        ``with Sync():``
``LaggedStart(..., lag_ratio=0.1)``            ``with Lag(0.1):``
``Succession(...)``                            ``with Seq():``
``run_time=2, rate_func=linear``               ``with Seq(runtime=2,
                                               easing=easings.linear):``
=============================================  ====================================

``Indicate``, ``Circumscribe``, ``MoveAlongPath``, ``TransformMatchingTex`` and a
few more do exist in Algan, as functions you call:
:doc:`galleries/built_in_animations` shows them all.

Updaters and value trackers
===========================

An updater takes the Mob and the time ``t`` in seconds since it was added. ``t`` is
*not* Manim's ``dt``: say where the Mob should be at time ``t``, rather than how
much further it should go.

==============================================  ===================================
Manim                                           Algan
==============================================  ===================================
``mob.add_updater(lambda m: m.next_to(dot))``   ``mob.add_updater(lambda m, t:
                                                m.move_next_to(dot, RIGHT))``
``mob.add_updater(lambda m, dt:                 ``mob.add_updater(lambda m, t:
m.rotate(dt))``                                 m.rotate(t * RADIANS))``
``always_redraw(lambda: Line(a, b))``           ``line.add_updater(lambda m, t:
                                                m.become(Line(...)))``
``x = ValueTracker(0)``                         ``x = mn.ValueTracker(0)``
                                                ``x.spawn(animate=False)``
``self.play(x.animate.set_value(5))``           ``x.set_value(5)``
==============================================  ===================================

A :class:`~algan.mobs.manim_compat.ValueTracker` lives in ``algan.manim`` and has
to be spawned like everything else, although it draws nothing: set before it is
spawned, it changes at once, and whatever follows it never moves. Spawn it with
``animate=False``, or inside ``Off()``, since there is no entrance to wait for.

.. algan:: MigratingUpdaters

    from algan import *
    import algan.manim as mn

    with Off():
        x = mn.ValueTracker(-2).spawn()
        dot = Dot(LEFT * 2 + UP, color=YELLOW).spawn()
        number = DecimalNumber(-2, integer_places=1).spawn()
        arrow = Arrow(DOWN, dot.location).spawn()

    dot.add_updater(lambda dot, t: dot.move_to(RIGHT * x.get_value() + UP))
    number.add_updater(
        lambda number, t: number.set_value(x.get_value()).move_next_to(dot, UP)
    )
    # What Manim's always_redraw does.
    arrow.add_updater(lambda arrow, t: arrow.become(Arrow(DOWN, dot.location)))

    with Seq(runtime=3):
        x.set_value(2)

    Scene.save_video()

What an updater redraws has to be the same kind of Mob each time, with no more
parts than it was spawned with: a video's Mobs are counted before its frames are
drawn. That is why the number above is a :class:`~algan.mobs.numeric_display.DecimalNumber`,
whose digits change in place, and not a ``Text`` redrawn every frame.

.. seealso::

   :doc:`new_user_tutorials/updaters` -- updaters from the beginning, including
   how to stop one and how they behave across a morph.

Angles are in degrees
=====================

Manim measures angles in radians. Algan measures them in **degrees**, and this is
the easiest difference to miss, because a radian value is a perfectly legal
argument -- it simply produces a very small rotation instead of raising:

==============================  =============================================
Manim                           Algan
==============================  =============================================
``mob.rotate(PI / 2)``          ``mob.rotate(90)``
``mob.rotate(TAU)``             ``mob.rotate(360)``
``mob.rotate(-3 * TAU / 8)``    ``mob.rotate(-135)``
==============================  =============================================

If you would rather not convert in your head, multiply by ``DEGREES`` or
``RADIANS``. Both are exported by ``from algan import *``, and both yield the
degrees that Algan's API expects:

.. algan:: MigratingDegrees

    from algan import *

    square = Square().spawn()
    square.rotate(180 * DEGREES)  # 180 degrees
    square.rotate(PI * RADIANS)   # pi radians -- the same half turn

    Scene.save_video()

.. important::

    Algan's ``DEGREES`` is the reciprocal of Manim's. Manim's native unit is
    radians, so its ``DEGREES`` converts degrees *to* radians; Algan's native unit
    is already degrees, so ``DEGREES`` is 1. Copying ``rotate(90 * DEGREES)`` from
    a Manim script gives 90 degrees in Algan and 1.57 in Manim -- both correct, for
    different reasons.

Every root angle argument takes degrees, including the ones whose names come
from Manim: ``RegularPolygon(start_angle=90)``, ``Line(path_arc=60)``,
``Arc(angle=90)`` and ``Wiggle(rotation_angle=3.6)``. A non-integer value
smaller than a full turn, such as ``PI / 2``, looks like radians and warns with
the degree spelling (for ``Wiggle``, whose angles are a few degrees, only values
below 1 warn). For Manim's radians, use the ``algan.manim`` classes, for
example ``algan.manim.RegularPolygon(start_angle=PI / 2)`` or
``algan.manim.Line(path_arc=PI / 3)``.

.. note::

    ``RegularPolygon(start_angle=...)``, ``Line(path_arc=...)`` and
    ``Wiggle(rotation_angle=...)`` took radians in earlier releases. A script
    written for those releases warns rather than silently drawing a different
    angle when it passes a radian value such as ``PI / 4``, but a whole number
    such as ``path_arc=1`` is now read as one degree.

The ``u_range`` / ``v_range`` parametric domains of
:class:`~algan.mobs.shapes_3d.Sphere`, ``Cone``, ``Cylinder`` and ``Torus`` keep
Manim's *names* but take Algan's **degrees**, so Manim's ``(0, PI)`` is
``(0, 180)`` here. All of them restrict the geometry, so a partial range builds a
partial shape: an open shell with uncapped cut edges, re-tessellated from
scratch rather than carved out of the whole shape's grid. Which parameter is
which follows Manim: ``Sphere``'s ``u_range`` is the azimuth and its
``v_range`` runs pole to pole, while ``Cylinder``'s and ``Cone``'s ``v_range``
is the azimuth about the axis (the extent along the axis comes from
``height``, as it does in Manim). The zero of each sweep is Algan's own seam
rather than Manim's, so a half shape comes out rotated relative to Manim's --
the docstrings say where each one starts.

Every one of those is a *constructor argument* handed straight to Manim. No
Algan **method** is among them, so there is no Mob anywhere whose ``rotate``
wants radians -- the Manim-compatibility mobs (``Axes``, ``NumberPlane``,
``Arc``, ``Brace``, ``VGroup`` and everything else deriving from
:class:`~algan.mobs.manim_compat.ManimCompatMob`) included.

Everything else -- including ``rotate``, ``orbit``, ``move(arc_angle=...)``,
camera field of view and Euler angles, and light cone angles -- is in degrees.

.. _migrating-manim-defaults:

Matching Manim's defaults
=========================

Manim's frame is 14.22 by 8 world units, and a new Algan Scene frames the same:
its default camera is Manim's ``ThreeDCamera`` viewpoint, 20 units out along
``OUT``, so a ported script's geometry lands at the size and place Manim gave it.
What differs is the look around it: Algan's own light in its own position, its
own material on 3-D Mobs, and colour composited in linear light rather than in
Manim's sRGB.

:meth:`Scene.use_manim_defaults() <algan.scene.Scene.use_manim_defaults>` matches
those for the whole Scene, rather than making you restyle each object. Call it
once, before you build anything:

.. algan:: MigratingManimDefaults

    from algan import *
    import manim as mn

    Scene.use_manim_defaults()

    square = ManimMob(mn.Square(color=mn.BLUE)).spawn()
    square.move(RIGHT)

    Scene.save_video()

It sets four things, and each can be declined with a keyword:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Keyword
     - What it takes from Manim
   * - ``camera``
     - Manim's 8-unit frame height and its ``ThreeDCamera``'s viewpoint -- a
       pinhole eye 20 units from the frame plane, so a vertical field of view of
       22.62 degrees. Manim's plain 2-D camera is orthographic instead, but the
       two agree exactly at ``z = 0``, so this one camera reproduces 2-D scenes
       exactly and 3-D scenes with Manim's own perspective.
   * - ``shading``
     - Manim's single light in Manim's position, ``ManimMaterial`` as the
       default material for 3-D Mobs, and tonemapping off -- so a flat fill
       comes out byte-identical to Manim's.
   * - ``background``
     - Black, Manim's default.
   * - ``stroke_geometry``
     - Manim's stroke layout: a filled shape's stroke straddles its outline
       rather than running inside it, and the compatibility layer converts
       stroke widths by Manim's exact ratio of 2.0202 rather than 2. Both are
       process-wide settings (``SETTINGS.style``), so pass ``False`` to leave
       other Scenes alone.

All four default to ``True``. Two extras default to ``False``:
``video_settings=True`` also switches the output to Manim's 1920x1080 at 60 fps,
and ``shape_defaults=True`` makes Algan's *own* shapes (``Square``, ``Circle``,
...) adopt Manim's colors and stroke styling rather than Algan's.

.. code-block:: python

    Scene.use_manim_defaults(shading=False)              # Manim framing, Algan lighting
    Scene.use_manim_defaults(shape_defaults=True)        # Manim-looking Algan shapes

The result is close enough that the two engines are hard to tell apart, but not
byte-identical.
:ref:`How close it gets <manim-defaults>` in
:doc:`advanced_user_tutorials/importing_from_manim` measures the residue --
flat fills are exact, unfilled strokes land within about a third of a pixel, a
filled shape's outline is offset by half its stroke width, and 3-D solids are
shaded by a ray tracer rather than by Manim's two-point gradient.

Without ``use_manim_defaults``, imported geometry still lands at the size and
place Manim gave it, because a new Scene already frames Manim's 8 units; only
the lighting, materials and colour differ.

Transforms
==========

Use :meth:`~algan.animatable_base.mob_morph.MobMorphMixin.become` for geometry
morphing:

.. algan:: MigratingBecome

    from algan import *

    shape = Circle().spawn()
    shape = shape.become(Square(add_to_scene=False))

    Scene.save_video()

Passing ``add_to_scene=False`` avoids registering the temporary target as a
separate actor, saving some compute and memory -- and stopping Algan from
warning that you built a Mob and never spawned it.

Text, TeX, and imported Manim mobjects
======================================

Algan provides native :class:`~algan.mobs.text.Text` and
:class:`~algan.mobs.text.Tex` mobs. ``MathTex`` and ``Title`` are *not* native:
they are compatibility wrappers around Manim's classes, so they take Manim's
arguments (``tex_to_color_map``, ``include_underline``) and index the way Manim's
do: ``formula[0]`` is the first substring, and it is the part on screen, so
coloring or moving it changes the formula. ``write()`` and ``get_segment()``
live on :class:`~algan.mobs.text.Tex`. Where a script does not need Manim's own
arguments, ``Tex`` is the better landing place, and it produces the same
outlines: ``MathTex("x^2")`` matches ``Tex("x^2", font_size=48)``.

.. note::

    ``Title`` places itself the way Manim does: ``to_edge(UP)`` leaves a 0.5
    gap below the top of Manim's 8-unit frame, putting the title's top at
    ``y = 3.5``. A new Algan Scene frames the same 8 units (see
    `Matching Manim's defaults`_ above), so the title sits where Manim puts it.
    To place it by Algan's own margin instead, call
    :meth:`~algan.animatable_base.mob_movement.MobMovementMixin.move_to_screen_edge`.

For a compatible Manim vector mobject, wrap it in
:class:`~algan.mobs.manim_mob.ManimMob`:

.. algan:: MigratingManimMob

    from algan import *
    import manim as mn

    diagram = ManimMob(mn.ComplexPlane().add_coordinates()).scale(0.5).spawn()
    diagram.rotate(30, OUT)

    Scene.save_video("diagram.mp4")

``ManimMob`` converts cubic-Bezier vector geometry and supported image
submobjects. It does not provide an arbitrary bridge to Manim's renderer, so
unsupported mobject geometry can still raise ``NotImplementedError``.

.. important::

    Do not use both ``from algan import *`` and ``from manim import *`` -- the
    two libraries share many names and the definitions would clash. Import one
    of them under a short alias, as with ``import manim as mn`` above.

.. seealso::

   * :doc:`advanced_user_tutorials/text_and_math` -- Algan's own text and LaTeX,
     per-glyph animation and the hand-writing effect.
   * :doc:`advanced_user_tutorials/importing_from_manim` -- the compatibility
     layer in detail, including axes, plots, SVG import and 3-D Manim geometry.

Groups and hierarchies
======================

Algan's :class:`~algan.mobs.group.Group` can be used to group any type of Algan
Mob:

.. algan:: MigratingGroup

    from algan import *

    dots = Group([Circle(radius=0.1) for _ in range(8)])
    dots.arrange_in_line(RIGHT).spawn()
    dots.rotate(180, OUT)

    Scene.save_video()

Parent transformations propagate to descendants. Slices return Group views
without adding new actors to the Scene. Do not combine children from multiple
Scenes.

.. seealso::

   :doc:`new_user_tutorials/child_mobs` -- parent/child propagation, Groups and
   the layout helpers.

Camera and lights
=================

A new Algan Scene is initialized with a camera and a point light. Access them
through the Scene:

.. algan:: MigratingCameraLights

    from algan import *

    ball = Sphere(radius=1, color=BLUE).spawn()

    camera = Scene.get_camera()
    Scene.clear_lights()
    PointLight(location=UP * 4 + LEFT * 4 + OUT * 4, intensity=PI).spawn()

    with Seq(runtime=3, easing=easings.identity):
        camera.rotate(180, UP, about=ORIGIN)

    Scene.save_video()

Unlike Manim's renderer configuration, camera, lights, environment maps, and
audio state belong to each Scene.

.. seealso::

   * :doc:`advanced_user_tutorials/cameras` -- field of view, clipping and
     camera animation.
   * :doc:`advanced_user_tutorials/lighting_and_shadows` -- every light type,
     shadows and environment maps.

Rendering output
================

Use the unified Scene APIs:

.. code-block:: python

    scene.save_video("preview.mp4", PREVIEW)
    scene.save_frame("thumbnail.png", THUMBNAIL)

A bare filename is placed in Algan's configured output directory. A relative or
absolute path containing a parent directory is honored directly.

.. seealso::

   :doc:`advanced_user_tutorials/saving_videos_and_images` -- quality presets,
   output paths and rendering stills.

Settings and quality
====================

Runtime defaults live under :ref:`algan.SETTINGS <reference-settings>`:

.. code-block:: python

    SETTINGS.video.set(HD)
    SETTINGS.raytracing.set(samples_per_pixel=4)

Built-in presets are immutable, so this creates a modified copy:

.. code-block:: python

    fast_hd = HD.set(frames_per_second=24, supersampling=1)

The render device is a setting: ``SETTINGS.computing.set(render_device="cuda")``,
at the top of the script. The animation device is not, and stays on the CPU:
``ALGAN_ANIMATION_DEVICE`` supports only ``cpu``, and any other value warns.

.. seealso::

   :doc:`advanced_user_tutorials/settings` -- the settings system in full, and
   :doc:`advanced_user_tutorials/performance_and_quality` for which knob to
   reach for.

Migrating larger projects
=========================

A reliable migration sequence is:

#. Put one logical animation in ``with Scene() as scene:`` and render through
   ``scene.save_video``.
#. Translate object creation and initial positioning before adding ``spawn``.
#. Replace each ``self.play`` group with direct animated calls inside ``Sync``.
#. Replace chained ``animate`` operations with Mob methods or animatable
   attribute assignments.
#. Construct transform targets with ``add_to_scene=False``.
#. Wrap unsupported Manim vector objects with ``ManimMob`` selectively.
#. Move quality, path, and ray-tracing defaults to ``SETTINGS`` or per-render
   ``video_settings`` arguments.

Validate migrated scenes visually. Algan uses a different renderer and material
model, so even equivalent geometry and timing are not expected to be pixel
identical to Manim output -- ``use_manim_defaults()`` is how you get as close as
Algan gets.

Once a project has more than a few scenes, Algan's
:class:`~algan.project.Project` replaces Manim's one-class-per-scene convention:
see :doc:`advanced_user_tutorials/multi_scene_projects`.

Manim names that still work
===========================

``algan.manim`` keeps a handful of Manim spellings so a ported script keeps
reading the way its author wrote it. ``mn.Mobject`` is
:class:`~algan.animatable_base.mob.Mob`, ``mn.GenericGraph`` is ``mn.Graph``,
and most of Manim's OpenGL-renderer class names are the class ``mn.`` gives the
plain name: ``mn.OpenGLVMobject`` is ``mn.VMobject`` and ``mn.OpenGLGroup`` is
``mn.Group``. They are the same objects, not wrappers -- ``mn.Mobject is Mob``
is ``True`` -- so there is no conversion step and no behavioural difference.

These spellings exist only under ``mn.``. At the root, after
``from algan import *``, ``Mobject``, ``GenericGraph`` and the ``OpenGL`` names
are not defined, so a ported script either writes them as ``mn.Mobject`` or
uses the Algan name. Prefer the Algan name in new code.

Manim names that do not
=======================

Those spellings are the exception, not the rule. Where Manim's word for
something is not Algan's, the root namespace carries Algan's only, and the
Manim spelling raises an error naming the one to use. Everything in this table
still works exactly as written under ``import algan.manim as mn``, which is
that namespace's whole purpose.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Manim's spelling, at the root
     - Algan's
   * - ``mobject=`` on ``Brace``, ``Indicate``, ``Circumscribe``, ``ApplyMatrix``,
       ``Wiggle`` and the rest
     - ``mob=``
   * - ``element_to_mobject=`` on ``Table``, ``Matrix`` and their variants
     - ``element_to_mob=``
   * - ``SVGMobject``, ``MobjectMatrix``, ``MobjectTable``, ``DashedVMobject``,
       ``CurvesAsSubmobjects``
     - ``SVGMob``, ``MobMatrix``, ``MobTable``, ``DashedMob``,
       ``CurvesAsChildren``
   * - ``Cone(base_radius=..., show_base=..., u_min=...)``,
       ``Cylinder(show_ends=...)``, ``checkerboard_colors=``
     - ``radius``, ``closed``, ``u_range`` -- one vocabulary across
       ``Sphere``, ``Cone``, ``Cylinder``, ``Torus`` and ``Surface``, with
       ``direction`` defaulting to ``UP`` on both ``Cone`` and ``Cylinder``.
       The checkerboard is a texture map rather than a second vertex colour:
       ``color_texture=get_checkerboard((BLUE, BLUE_E))``
   * - ``RegularPolygon(num_vertices=...)``
     - ``RegularPolygon(n=...)``
   * - ``Dot(point=...)``
     - ``Dot(location=...)``, the name of the attribute it sets

An angle is the one mistake that cannot be caught this way, because a radian
measure is a legal degree measure. ``Arc(angle=PI / 2)`` builds a 1.57 degree
sliver rather than a quarter arc, so a non-integer angle smaller than a full
turn warns and says what the degree spelling would be::

    `angle=1.5708` looks like radians; Algan takes degrees (did you mean `angle=90`?)

Whole numbers never warn -- ``Arc(angle=5)`` is a real five degree arc.

Manim animations, on the other hand, do not come across: ``Transform``,
``Create``, ``FadeIn`` and friends have no meaning on Algan's timeline, and
neither do ``self.play`` and ``self.add``. Asking for one, as ``mn.Create`` or
``Scene.play``, raises an error that says what to write instead.

Where To Next
=============

* :doc:`galleries/mob_gallery` -- every built-in Mob, with pictures.
* :doc:`galleries/built_in_animations` -- the equivalents of Manim's
  ``Indicate``, ``Circumscribe``, ``ApplyMatrix`` and the rest.
* :doc:`advanced_user_tutorials/importing_from_manim` -- the compatibility layer
  in detail, and the route for anything it does not expose.
* :doc:`new_user_tutorials/index` -- the tutorial series, if you would rather
  learn Algan on its own terms than by translation.
* :doc:`reference` -- the full API reference.

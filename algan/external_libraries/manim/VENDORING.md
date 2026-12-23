# Vendoring Manim

This directory is Manim Community **0.21.0**, cut down to the geometry Algan
converts and rewritten so it imports itself rather than whatever happens to own
`sys.modules["manim"]`.

Rebuild it with:

```bash
uv run python scripts/vendor_manim.py --download 0.21.0
```

That script is the specification -- everything below is a description of what
it does. It asserts on each targeted patch, so an upstream bump that moves one
of these lines fails the build instead of quietly producing a tree that imports
the wrong thing.

## License

Manim is double-licensed under the MIT license and ships both notices, so this
directory carries both verbatim:

* `LICENSE` -- copyright 3blue1brown LLC.
* `LICENSE.community` -- copyright the Manim Community Developers. This is the
  half that covers the 0.21.0 code here.

Algan is MIT too, so nothing about vendoring is restricted; the notices simply
have to travel with the copy. `pyproject.toml`'s `license-files` glob ends in
`LICENSE*` so both reach `dist-info/licenses/` in the built wheel and sdist --
if you narrow that pattern, the community notice stops shipping.

## Why vendor at all

Depending on the `manim` distribution drags in `pycairo` and `manimpango`.
Neither publishes a Linux wheel, so `pip install algan` would compile Cairo and
Pango bindings from source on every Linux box without `libcairo2-dev
libpango1.0-dev pkg-config`. Algan needs neither: it uses Manim to *build
Bezier geometry* and renders that with its own ray tracer.

## What is kept

`_config`, `constants`, `typing`, `data_structures`, the whole `mobject/` tree
except the OpenGL hierarchy, and the `utils/` modules
those need.

## What is dropped

`animation/`, `camera/`, `renderer/`, `scene/`, `cli/`, `plugins/`, `opengl/`,
`mobject/opengl/`, `utils/docbuild/`, `utils/testing/`,
`utils/{caching,commands,debug,hashing,ipython_magic,module_ops,opengl,sounds}.py`,
and `_config/{logger_utils,cli_colors}.py`.

Two of those are referenced from geometry modules, and are replaced by shims:

* `mobject/opengl/` -- `ConvertToOpenGL` (the real metaclass minus its renderer
  branch) plus inert `OpenGL*` classes for the `isinstance` checks. What it
  replaces is ~7000 lines that only `manim --renderer=opengl` can reach.
* `animation/` -- inert `Animation` subclasses and the real
  `override_animation` decorator, for the five geometry classes that name an
  animation (`Brace.creation_anim`, `Table.create`, `ManimBanner.create`,
  `StreamLines.create`, and `Graph`'s `@override_animation(Create)`).

## Edits to upstream source

Mechanical, applied to every file:

1. Every `from manim... import` becomes relative. Nothing in the tree can
   resolve to an installed `manim`; `scripts/vendor_manim.py` fails the build
   if one survives.
2. `typing.Self` and `typing.TypeAlias` come from `manim/_compat.py`. `Self`
   is 3.11 and falls back to `typing_extensions` there; `TypeAlias` is 3.10,
   which is Algan's floor, so it is re-exported unchanged -- the rewrite still
   routes both through one module so it does not have to know which is which.
3. Module-level `X: TypeAlias = A | B` becomes `Union[A, B]`. `|` between
   typing objects is 3.10, so the floor now covers it and this is belt and
   braces; it stays because an assignment is not deferred by
   `from __future__ import annotations`, so the spelling has to be valid at
   *runtime* on the oldest interpreter the wheel claims, and undoing it would
   rewrite the vendored tree for no gain.
4. `np.trapezoid` goes through `manim/_compat.py`, which falls back to
   `np.trapz` -- upstream requires NumPy 2.1, Algan supports 1.20.
5. `zip(..., strict=...)` goes through `manim/_compat.py` too; the keyword is
   3.10.

Rewritten wholesale:

6. `_config/__init__.py`. Upstream builds a `rich` logger and installs it on
   the **root** logger at import time. This copy hands out a plain
   `logging.getLogger("algan.manim")`, which is also how `rich` stays out of
   Algan's dependency set. Being a child of Algan's own logger, it prints on
   Algan's console at Algan's level, where a `manim` logger would print only
   if the application had configured the root logger.
   `algan/logging/logger.py` holds its `INFO` back to `DEBUG`.
7. `__init__.py`, to export the kept subset, with the Pango classes withheld
   unless `manimpango` imports (see `PANGO_AVAILABLE`).

Targeted, asserted, one dropped reference each:

8. `constants.py` -- the `cloup` import and `CONTEXT_SETTINGS`, which only the
   CLI used. Drops the `cloup` dependency.
9. `utils/typst_file_writing.py` -- the optional-dependency error names
   `algan[typst]`; generated files use Algan's runtime cache directory. Cache
   keys include the compiler version and resolved additional font paths. The
   `.typ` and `.svg` are written atomically, because every Algan process
   shares that directory.
10. `mobject/types/image_mobject.py` -- the unused runtime `MovingCamera`
    import (it is re-imported under `TYPE_CHECKING` a few lines below).
11. `_config/utils.py` -- `ManimConfig.renderer`'s setter rejects `"opengl"`
    outright rather than rebasing the geometry classes onto the stand-ins.
    It logs on `algan.manim`, as in 6.
12. `mobject/text/text_mobject.py` -- `manimpango` is reached through the lazy
    proxies in `manim/_pango.py`, so the module imports without the optional
    extra. It has to: `Text` is `Brace`'s default label class and `Paragraph`
    is `Table`'s default entry class, and both are imported at module level by
    modules that have nothing to do with Pango.
    The text cache hash also includes substring gradients (`t2g`), so changing
    a gradient cannot reuse an SVG containing the previous colors.
    `Text` and `MarkupText` render their SVG to a private file, strip its last
    `M` there, and publish it atomically (`algan.utils.typeset_cache`),
    instead of rendering in place and rewriting the cached file on every
    construction -- `text_dir` is shared by every Algan process.
    A `font` that is not installed goes to `algan.mobs.text._installed_font`
    instead of logging every installed family: it returns the installed
    spelling of a name that differs only in case or spacing, and otherwise,
    if Pango would draw the text in its fallback font, warns at the script's
    line, naming the closest installed fonts.
13. `mobject/svg/svg_mobject.py` -- carry element, group and root opacity into
    imported fill/stroke coverage. Embedded rasters use the authored image
    width and height before the SVG's overall size normalization. Group
    opacity is applied per shape; overlapping shapes do not form an isolated
    SVG compositing layer. Embedded rasters stay out of the `VGroup`s that
    index the SVG's groups, which take only vector shapes: adding one raised,
    and logged an error for every emoji in a `Text`. The restyled SVG is
    parsed from memory rather than from a fixed-name scratch file beside the
    source, which concurrent processes parsing one cached SVG deleted from
    under each other; embedded rasters go through a private temporary file.
    An SVG `<text>` element, which is not imported, is reported by its text
    and with how to keep it, where upstream named only its class.
14. `utils/tex_file_writing.py` -- `tex_to_svg_file` hands the build to
    `algan.utils.typeset_cache.build_tex_svg`. Upstream compiles in `tex_dir`
    and then deletes every non-`.svg`/`.tex` file there; Algan shares that
    directory between processes, so that deleted other processes' builds in
    flight. Each formula is now compiled in a private directory and its
    `.svg` published with an atomic rename, under the same content-addressed
    name.
15. `utils/deprecation.py` -- logs on `algan.manim`, as in 6.
16. `mobject/graph.py` -- networkx is imported by the first graph rather than
    by `import algan`, through `manim/_compat.py`'s `LazyModule`.
17. `utils/space_ops.py` -- `rotation_matrix` works the matrix out itself, the
    way SciPy does. Upstream imported `scipy.spatial` for that one call.

# Rendering pipeline

The render loop, the sheet route, shading contracts and colour. Read this before touching
`algan/rendering/` or any `*_taichi.py` kernel.

## The render loop

### Stroke caps and joins

Planar `BezierCircuitCubic` paths carry static `cap_style`, `joint_type` and
`miter_limit` configuration. The normalized style is part of the primitive merge
key; custom styles bypass the vectorized Mob collector. Default round/round paths
keep the distance-band renderer. Other styles expand with the existing
`skia-pathops` dependency in `rendering/stroke_outline.py`, during projection,
using the active camera and materialized stroke width. Filled paths become
disjoint interior and border circuits, preserving opacity, textures and holes.
Expanded segment counts may differ by frame and are padded with degenerate curves.
The normal circuit projection and scene merge then account for their geometry,
including bounds, AA and ray intersections. Projection peak observations and
OOM window shrinking still apply; outline complexity is content-dependent.

Styles are adopted by `become`; morphs between different styles crossfade.
Explicit Mob packing requires matching styles. Nonplanar paths and shaded
boundaries reject custom styles. Background strokes warn rather than disappear
silently. `test_stroke_styles.py` covers geometry, import, packing and real renders.

### Live camera views

`CameraView` and native-camera `ImageMobjectFromCamera` displays use
`rendering/camera_views.py`: secondary passes render the same recorded timestamps
into bounded host texture windows, then the main pass draws their textured
surfaces. Private render contexts share the authored timeline and actors but own
their camera, resolution and projection caches. The job's `_JobPassResources`
holds what every window shares: one arena (reset per pass), one prep worker, and
each pass's chunk-peak and peak-ratio models, so only the first window probes.
Complete each pass and drain its prep work before another pass materializes the
timeline. Do not nest arenas or render secondary views on the main pass's
prefetch worker.

Captures exclude every live display and its descendants. Their HDR output skips
exposure, tone mapping and post-processing; unpremultiply transparent captures
before storing straight-color textures, and let the final main pass apply the
output transform once. Camera-facing nonplanar strokes and pixel stroke widths
use the temporary `scene._geometry_view`; authored updaters still see the main
`scene.camera` and video settings.
`test_camera_views.py` checks synchronization, seeking, batching, alpha, color,
clipping, exclusions and cleanup. Ordinary single-camera scenes keep their
existing render path.

### Preparation and rendering

The render loop is implemented in `../algan/render_loop.py` as `RenderLoopMixin`, mixed into `Scene`. It is responsible for:

- choosing frame windows according to animation and render memory budgets;
- materializing the Scene timeline at frame times;
- building and batching actor render primitives;
- snapshotting camera and light state;
- optionally prefetching the next batch on a worker thread;
- projecting, merging, and uploading scene data;
- invoking the configured render kernel;
- applying post-processing and streaming frames to the writer;
- reducing the frame window and retrying on render-memory exhaustion.

`ALGAN_PREFETCH_BATCHES=0` disables next-batch prefetch. Keep Scene render-state snapshots immutable so preparation can run safely while the previous batch renders.

### Scene merge and acceleration structures

`../algan/rendering/raytracing/scene_builder.py` packs projected primitives into contiguous tensor arrays grouped by geometry type and builds the corresponding spatio-temporal acceleration structures. The merged dictionary is the contract consumed by the tracer orchestration and Taichi kernels.

Do not casually change merged-field widths, ordering, dtype, or lifetime. Those changes affect memory estimators, arena preflight, kernel signatures, projection/merge paths, and potentially cached Taichi variants.

### Renderer dispatch

`render_batch_raytraced` is the production render entry point registered in `KERNEL_REGISTRY`.

- `samples_per_pixel == 1` selects the deterministic wavefront renderer. It uses bounded primary-ray tiles, traversal, shading, compaction, compositing, and a shared continuation pool for reflective/refractive splits. Tile overflow is retried with fewer primaries rather than approximated.
- `samples_per_pixel > 1` selects the Monte Carlo path tracer (`path_tracer.py` drives `path_tracer_taichi.py`'s `pt_generate` / `pt_shade` / `pt_reduce` in the same wavefront shape, sharing `wavefront_traverse_events`), which has its own cold compile. It provides indirect transport and bounded, non-splitting per-path state. This is an **explicit selection**, not an automatic retry after a deterministic memory failure. Geometry, acceleration structures, event buffers and output storage still consume memory. `../algan/rendering/raytracing/DESIGN_path_tracer_roadmap.md` describes its implementation and remaining scope. Homogeneous scattering and density grids are rejected on the deterministic route by default; `_build_render_plan` and the unsupported-feature policy are the source of truth for capability checks.
- **Density grids** (`MeshPhysicalMaterial(density=DensityGrid(...))`, `algan/rendering/shaders/density_grid.py`) are keyed, not packed into the material: `set_material` binds a key to the owner Mob's subtree, the geometry writes it to material slot 39 (`_MAT_DENSITY_VOLUME`), and the owner's per-frame world→box transform travels in the render-state snapshot (`density_volumes`, sliced with the camera rows) to `pt_volume.prepare_volumes`. Anything that rebuilds `render_state` or calls `primitive_batch[0].render(...)` must carry that key through, or the path tracer refuses the batch (a triangle naming a grid with no transform is an error, never a homogeneous fallback). Transport is `pt_volume_taichi._pt_vol_track` (spectral tracking for flights, ratio tracking for shadows), roadmap §4 "Density grids".
- In `pt_shade`'s walk a medium scatter vertex is `htype == 3` (`flags = 3`) and its `prim` is the shell triangle the path entered through, not a circuit. A branch meant for circuits must test `htype == 0`, never fall into an `else` after `htype == 1`: that is how every scatter point got projected onto an unrelated circuit plane for nine days (roadmap §4, "Found on the way").

The deterministic renderer resolves primary visibility through the sheet route (`../algan/rendering/raytracing/DESIGN_sheet_resolve.md`) when the batch qualifies: analytic-coverage fragments are emitted for flat triangles and flattened Bezier circuits, compacted by PyTorch/Taichi passes into per-pixel depth-banded sheets (`sheets.py`), and resolved/shaded — shadow events included — by the one kernel body in `sheet_resolve_taichi.py`, while reflection/refraction continuations remain in the ray-based wavefront system. It is the only analytic-coverage resolve; batches the route rejects render through the classic supersampled wavefront when SPP is 1, at the requested `supersampling`, which is 1 (no anti-aliasing at all) under PREVIEW and SMOKE_TEST. Higher SPP selects the path tracer described above. `analytic_raster_route_veto` in `tracer.py` is the single host-side route decision shared by allocation planning and rendering: it returns the first reason that applies, a key of `tracer.ROUTE_VETOES`, or `None`. That table lists every reason, in check order, with what each means. Among them are analytic AA off, a route toggle off (`raster_ss` included), custom scatter, and an engaged `wf_mem_trim`. Camera clip planes are not: the emission cuts triangles and circuits at the near plane (`raster_pipeline.prepare_sparse_raster_coverage`, flag 2 in `tri_screen` column 9) and culls pairs wholly past the far clip, which the resolve also stops each pixel's walk at. Nor is a transparent background under an env map, which gets an opaque env prefill, as on every route. `analytic_raster_route_active` is the same decision as a bool. Each batch's `RenderPlan.route` and `route_veto` record the outcome, and each reason logs once per render job at INFO. A new precondition of the route is a new `ROUTE_VETOES` entry. Also keep `use_raster`'s drift check in `raytrace_render_wavefront` and `scene_builder._bvh_deferral_eligible`, which plans for the settings-only vetoes, in step with it. Do not describe the current renderer as either a pure rasterizer or a pure one-primary-ray-per-pixel tracer.

The classes under `../algan/rendering/primitives` are still used for primitive construction and batching. They are not a separate supported legacy raster backend. New renderer work belongs in the active raytracing/hybrid pipeline unless a deliberate new backend is being introduced through the registries.

## Kernels, shaders and materials

Kernels live in `*_taichi.py` files. Material pipelines and custom scatter (ray-continuation) functions are injected as `ti.template()` parameters. Each pipeline is composed into one `@ti.func` (`make_pipeline_func`) and the kernel receives a flat tuple of those — not because nested tuples fail as template arguments (they work, on both compilers; `agent_guidance/taichi.md`), but because one composed func per pipeline is one specialization key and one inlined body per pipeline, where a tuple-of-tuples of stages would specialize on every stage/offset combination. The "64-argument ceiling" is likewise a Python-side counter, not a codegen limit — see the same file for why it is still not a number to lean on.

Shaders (`shaders/`): Three.js-style `Material` objects configure shaders and register animatable shader parameters. Per-vertex shaders run in Python/torch; per-fragment shading and custom fragment pipelines (`fragment_shaders.py`, `FragmentStage`) execute inside the Taichi shade kernel.

A scene with custom fragment shading/scatter may force deterministic fragment-shading paths and alter continuation-pool requirements. Keep capability detection, memory estimation, render planning, and actual kernel dispatch consistent.

The settings facade resolves fields across the owning rendering modules, including `raytracing/settings.py`, with env-var defaults and setters where needed. Public output controls live on `SETTINGS.raytracing`; low-level tuning lives on its `.experimental` section. **Read them live** (`rt_settings.samples_per_pixel`, for example, at call time) — importing them by value at module import freezes them before user code runs (this bug has shipped before).

Post-processing (`post_processing/`): bloom/glow, optional FXAA and tonemapping. `Camera` (`camera.py`): perspective or true orthographic (see the projection section below), fov/near/far, and an animatable thin lens (`aperture`, `focus_distance`); render code consumes an immutable camera/light snapshot per batch so batch prep for frame batch N+1 can run on a worker thread while N renders (`ALGAN_PREFETCH_BATCHES=0` disables).

## Depth of field is a path-tracer primary-ray change and nothing else

`Camera.aperture` (diameter) and `Camera.focus_distance` (planar depth along forward) are animatable attributes registered like `Light.intensity`, kept off the screen child with `_excluded_from_parent_attrs`. `_materialize_render_state` snapshots them per frame as `render_state["camera_lens"]` (`[T, 1, 2]`, optional -- camera doubles omit it, so every consumer uses `.get`; `_slice_render_state` must carry it or prefix retries silently render a pinhole), and `_render_primitive_batch` passes it to the kernel as an explicit `camera_lens=` kwarg rather than hanging it on the live camera, which the render thread overwrites. Do not read lens values live off `scene.camera` the way near/far are read: they animate.

`render_batch_raytraced` reports an open aperture through `_build_render_plan` (`"depth of field"`, unsupported at `spp <= 1`, so the default policy raises), and for `spp > 1` uploads a `[T, 2]` (radius, focus) table that `path_trace_render` hands to `pt_generate`. A pinhole batch uploads nothing and gets a one-row zero table: one compiled variant, and the `lens_r > 0` branch is skipped, so aperture-0 renders are bit-identical to the pre-lens kernel. The lens branch builds its basis from the arrays `pt_generate` already had (`pixel_basis_x` is `screen_half_height * right`), samples sampler pair 1 (`PAIR_LENS`, reserved for it since the sampler was written) through a concentric disk map, aims at the pinhole ray's point on the focus plane, runs *before* the near clip (the aperture lies in the plane the near clip is measured from, so the clip stays exact), and sets `_PT_ACC_STOCH` -- without that flag adaptive sampling freezes bokeh pixels whose first samples all missed a small out-of-focus shape. Nothing downstream re-derives the pinhole in a way the lens breaks: traverse's circuit stroke scale rebuilds the pixel-centre pinhole ray on purpose, and the mip footprint's cone matches a thin lens's to first order. `tests/unit_tests/test_depth_of_field.py` drives `pt_generate` directly for the geometry and renders for the rest.

## The projection is one `(persp, spread)` family, and the pinhole keeps its arithmetic

`Camera.set_orthographic` / `set_perspective` write two animatable attributes, `_perspective_weight` and `_parallel_half_height` (`camera._PROJECTION_ATTRS`), and `Camera._projection_terms()` turns them into the per-frame `(persp, spread)` every render path reads: `(1, 0)` is the pinhole, `(0, H / screen_half_height)` an orthographic frame `2H` tall, and a linear tween between them is a pinhole whose eye sits behind the camera plane -- so an animated switch is a dolly zoom, not a cut. `algan/rendering/projection.py` is the arithmetic of record: the ray through a pixel starts at `eye + spread * L` and runs along `(screen - eye) + persp * L`; `effective_depth` (`z_eff = spread * d + persp * z`) replaces `z` in every perspective divide; `footprint_terms` gives a pixel's world size as `pws * persp` per unit depth plus a constant `pws * spread * d`; `view_directions` and `ray_origins_for_points` give the direction and the camera point a surface is seen from. What not to break:

- **A pinhole render does not change by a bit, and costs no sync to recognise.** The render snapshot carries `camera_projection` only for a non-pinhole camera, so host code branches on `projection is None`. Kernels take the `cam_proj` rows (`[T, 6]`: persp, spread, the footprint's constant term, `screen - eye`; built in `tracer.py`) with a `projected: ti.template()` beside them, bound together as a `CameraProjection` (`raytrace_kernels_taichi`). A pinhole batch passes no rows (`projection.kernel_projection`), and every function that reads them tests `ti.static(_projected(cam_proj))` first, so its kernels compile to the pinhole arithmetic alone. A runtime `spread != 0` branch is not enough: the kernels compile with `fast_math`, and the branch changed how the pinhole arithmetic beside it was fused, moving a few pixels of every perspective render by a level or more. A projected kernel still branches on `cam_proj[f, 1] != 0` per frame and keeps the old expressions on the pinhole side (`pixel_world_scale * 1.0` is exact). `--fast`'s pixel baseline and the full renders are what hold this.
- **There is no single eye.** Anything that took the camera location as where a ray starts or where a surface is seen from -- shading's view vector and a material stage's `cam_pos` (`_camera_point` in the kernels), camera-facing 3-D strokes (`nonplanar_circuit._camera_points`), vertex shading's `camera_location`, the z-index bias -- uses the per-point camera point instead. The forward axis is `screen - eye`, never `screen - ro`: an orthographic ray starts off the axis (the thin lens's basis and the near plane depend on that).
- **A pixel footprint has a constant term.** Every `t * pixel_size_per_t` is `pixel_size_base + t * pixel_size_per_t` (`cam_proj[f, 2]`): texture filtering, stroke and border bands, the sheet's sub-pixel footprint, shadow-ray tolerances; on the host, PN dicing, Bézier sample counts and stroke expansion use `footprint_terms` / `effective_depth` alike.
- **Visibility stays planar `z > 0`.** Nothing is visible behind the camera plane, for a pinhole (whose rays all start at the eye) as for the rest, so the front tests did not change.
- `tests/unit_tests/test_camera_projection.py` holds the camera's side without rendering; `test_orthographic_render.py` renders every route, the passes and a `CameraView`.

## Auxiliary passes are a trace of their own, not a by-product of shading

`save_video(passes=...)` / `save_frame(passes=...)` (depth, normal, object ID) are three layers, each testable alone:

- **Delivery** (`raytracing/aux_passes.py`, `aux_passes_taichi.py`; `tests/unit_tests/test_aux_passes.py`). `get_frames(aux_passes=True, aux_sink=...)` calls the sink once per yielded batch, *before* the yield, with CPU tensors `depth [F,H,W]` (planar, `+inf` miss), `normal [F,H,W,3]` (camera space, viewer-facing) and `mob_id [F,H,W]` (`-2` miss, `-1` unknown source). `render_batch_raytraced(aux_passes=True)` runs the arena-packed `aux_trace` kernel per chunk *after* the chunk's rewind (peak = max(main, aux), measured by the chunk model) and hands the batch back on `scene._pending_aux_passes`, which `_render_primitive_batch` pops before yielding; background-only batches synthesize misses; camera-view capture passes never trace. One pinhole ray per output-pixel centre, first hit with alpha >= 0.5 by the renderers' own drain order, seam merge and colour fetch, so the analytic route and the path tracer agree exactly (tested); path-tracer area-light quads are skipped. The kernel scales `circuit_meta`'s border column by 1024 and the pixel size by 1/1024 so `_collect_hits`' hard-coded 0.6-pixel outline dilation vanishes while stroke widths keep their world size. When passes are on the tracer forces the deferred BVH build (render thread, outside the preflight's scene bytes -- the OOM halving is the backstop).
- **Identity** (`raytracing/primitives.py`, `bezier_circuit_primitive.py`, `stroke_outline.py`, `scene_builder._attach_source_id_tables`, `rendering/pass_identity.py`; `test_pass_identity.py`). Armed only while `scene._aux_id_registry` is a dict, by a render with an object-id pass and by the viewer's pixel inspection (`viewer/session._inspect_pixel`, which names every fragment through these tables): the render loop stamps each primitive with its actor's `Mob.id` (`_source_mob_id`, deliberately not `_rt_`-prefixed so `slice_time_window` keeps it), collections carry per-surface / per-circuit source lists (the LogicalPN dice records which numbering it used), and the merge adds two HOST numpy tables, `tri_obj_source_ids` (indexed by `tri_obj`) and `circuit_source_ids` (by circuit column), which the arena copy passes through untouched. Unarmed, the merged dict is unchanged. `resolve_pass_owner` maps an actor to its object: the nearest `Mob.pass_index` (ancestors, breadth-first) or `AUTO_ID_BASE + owner.id` for the highest non-container on the `parents[0]` chain (containers are exact types: `Mob`, `Group`, the Manim-compat groups). Packed members share the pack's id. Internal Mobs that render frames on an author's Mob's behalf carry `_pass_identity` pointing at whom they stand for (`mob_morph._link_stand_in`, set where each is created): `detach_history`'s clone -> its original; a source `_splice_replacement` swaps out -> its replacement (the source's explicit `pass_index` moves with it); a PN-soup stand-in -> its pair's source; a dissolve's replacement -> whom it replaces (`_link_dissolve_identity`: two pure containers pair part by part with the dissolve's own `i * R // S` pairing made one-to-one -- a surplus part on either side keeps its own ID -- and recursing; any other pair is one object each side, looking through a container that holds a single object (`_lone_object`), so a composite is never split into its parts; spliced, the source object links to its counterpart and hands it its tag, the containers' tags above it first; unspliced (`detach_history=False`) the replacement resolves through its own hierarchy -- a counterpart object links to its source object, otherwise a replacement node reaches its source node's tags through `_pass_tag_parents`, a tags-only route, so a replacement Group's members keep separate IDs). A hierarchy morph also retires *structure*: `_hand_on_structure_identity` sends each structural node between the root and its primitives (an inner Group, a Text inside a Group), deepest first, to its counterpart -- the final node at its own depth when all its results share it and no other source's results lie below it, else the lowest such node below the final root, never the final root itself unless it is the object a single-object wrapper holds (containers wrapped around one object are looked through on both sides, and depths are counted from those objects). Its `pass_index` goes along unless the counterpart is *claimed* by a nearer source tag (a paired primitive's own, a deeper node's); then a composite gets an ownership-only link, `_pass_owner_identity`, which only `auto_owner` follows (`pass_identity.owner_identity`). A node with no counterpart writes its tag onto the highest nodes holding only its results and nothing grown for a surplus target (which can set a retained source primitive's `pass_index` from `None`, as the Group-becomes-its-member case always has); a node still parented outside the source is not retired, so only its tag moves. The root's tag goes to an unclaimed final root; the root is linked there too unless it is still inside the result (a leaf kept in the Group it became). `_link_stand_in` never links a pure container to anything whose chain, up to `within` (the final root, not beyond it), holds a drawn object -- a Group that became one of its members would otherwise fold the surplus members still hanging from it into that member -- but still carries its tag. A root left unlinked that way, or because a nearer tag claims the result, keeps the parents it was taken out of in `_pass_parents` (`_keep_pass_parents`), which `pass_identity.pass_parents` walks when `parents` is empty, so its leftover members still reach an outer group's tag or an outer composite's ID. When `auto_owner` finds only containers on the chain, the owner is the last drawn Mob on the actor's own link chain (a drawn stand-in for a container keeps its identity). The links are *positional*: `render_identity` follows them at the actor and `auto_owner` / the `pass_index` search follow them at every parent they visit, so children keep their own IDs (linking stand-ins to the root collapsed a Group's children into one ID; linking only the root orphaned spliced-out children and lost an ancestor's tag; linking a Group root to the member it became merged the surplus member into it; declining that link without `_pass_parents` cut the surplus off from an outer group's tag; linking an unspliced replacement Group to its drawn source merged its members -- all five shipped briefly and are tested in `test_render_passes.py`, and `become()` itself adds no link). `Animatable.__deepcopy__` deliberately does not copy the link. A new morph path that renders through a stand-in of its own must link it the same way.
- **Files** (`algan/_render_passes.py`; `test_render_passes.py`). FFmpeg encodes: depth as float EXR, normal as 16-bit PNG (`n * 0.5 + 0.5`), ID as 8-bit PNG through a 24-bit colour bijection; video passes are image sequences in `<output>.<pass>/` (`intro.mp4.depth/`), written to `_temp` directories and published only after the video, stills one file each (`shot.png.depth.exr`), plus `<output>.passes.json` -- every name includes the output's extension, so outputs sharing a stem never share or contradict passes. Every pass frame follows the video's `copies`, so static-frame reuse cannot desynchronise them.

## Arena-packed kernel arguments

The original Metal port exceeded the backend's buffer-argument budget in wide shade/traverse kernels. Those kernels now pass cold arrays as offsets into the `ManualMemory` arena; `algan/rendering/raytracing/arena_args_taichi.py` defines the packed views. Argument counts evolve with the signatures and compiler; use the binding tests and actual signatures rather than the migration's old maxima.

What this means when you edit one of those kernels:

- **A new array is three edits, not one.** Add it to the `_<KERNEL>_ARENA` spec, add its binding line to the prologue (the prologue reads `aoff[i]`/`ashp[j]` by *literal* index, so inserting in the middle renumbers everything after it), and add its name to `_<KERNEL>_PARAMS` at the position callers pass it. `tests/unit_tests/test_arena_args.py` parses the prologue back out and fails if they disagree — a mismatch is wrong pixels, not a crash.
- **Launch sites did not change and should not.** `arena_packed` wraps the kernel under its original public name and splits the original positional argument list. `sheet_resolve_shade` is the wrapper; `sheet_resolve_shade_arena` is the kernel.
- **What stays an ordinary parameter**: arrays indexed by the per-thread ray slot (measured — binding everything costs 18% of device time, keeping the seven ray-state arrays costs 1.7–3.0%, keeping more than that buys nothing), the `NODE_ARG` BVH arrays (packed-word ndarrays whose element type picks the decode; see "Software traversal" below), and anything not allocated from the arena on some path (`raster_shadow_trace`'s `event_*` tables, `sheet_resolve_shade`'s `dump_out`). `benchmarks/_arena_param_membership.py` reports which is which from a real render.
- The cost is Taichi re-loading base pointers and shapes from a global-memory argument buffer at every use site. The PTX and the measurements are in `DESIGN_taichi_argument_loads.md`, which is deleted — `git show aa7d198^:DESIGN_taichi_argument_loads.md`. The corresponding compiler work is `quadrants_patches/0004-llvm-invariant-load-kernel-args.patch` (`!invariant.load` on argument loads). See `quadrants_patches/README.md` for patch provenance and measured results; remeasure on the target backend rather than treating historical CPU evidence as a current CUDA result.

## The default for a Mob that sets no material is a *material*

`SETTINGS.style.default_material` is a `Material` instance — `DiffuseMaterial()` at import; `Scene.use_manim_defaults()` swaps in `ManimMaterial()`, which reproduces Manim's `get_shaded_rgb` (offset added in display-referred sRGB, so the stage encodes, adds, clamps and decodes). `TrianglePrimitive` takes both the shader *and* the material's parameter values off it, so a configured default is honoured rather than silently rendering at `_MAT_DEFAULTS`.

**Reaching the triangle primitive is not the same as being a 3-D Mob**: `ImageMob` (a `Surface`, but a picture) and a `TriangulatedBezierCircuit`'s fills (glyph fills, plot curves — circuits that happen to be triangulated) declare themselves unlit with `set_shader(null_shader)`, which is also what `set_shader(None)`'s docstring has always promised. And a bare Mob now carries the same `lambert_shader` object an explicit `MeshLambertMaterial` Mob does, so `get_batch_identifier` separates default-seeded from mob-authored primitives — the collection merge transposes parameter rows column-wise and would otherwise truncate the authored ones.

`tests/unit_tests/test_default_material.py` is the guard.

## Coplanar 2-D geometry draws in author order

Circuits at the same depth tie on distance, and the tie is broken by their position in the merged arrays — which follows the draw order only *within one merge block*, since filled circuits, stroked ones and each distinct texture-grid shape are packed separately and a block lands wherever its first member did.

`RenderLoopMixin._authored_draw_order` resolves the order the author asked for (each tree walked parent-first, roots in creation order — Manim's flattened family, stable-sorted by `z_index`) and spends it as a per-circuit bias toward the camera of one `DEPTH_TIE_EPSILON` per merge-block *alternation* along that walk — tens of bins for a whole scene, not one per Mob, which is what keeps the displacement sub-pixel. `BezierCircuitCubic.z_index` is the author's override and propagates to the sub-hierarchy.

`ALGAN_COPLANAR_DRAW_ORDER=0` restores the previous rule (a global sort by hierarchy depth, which interleaved unrelated trees) for A/B. `tests/unit_tests/test_coplanar_z_index.py` is the guard.

**What counts as a tie depends on the route.** The sheet route (the default) sorts each pixel's fragments by exact depth and cuts the list wherever neighbours are half a `DEPTH_TIE_EPSILON` or more apart; a run narrower than that end to end is a tie and goes to descending layer, i.e. merged-array position (`raster_pipeline._tie_grouped_fragment_order`, `coplanar_tie_gap`). It used to tie by bin, `floor(t / DEPTH_TIE_EPSILON)`, and bins have edges: two exactly coplanar shapes whose depths round a few ulps apart -- a panel posed from the camera's axes, riding it -- were split wherever an edge fell between them, the farther one won there, and the split pixels moved with the camera (802 swapped pixels over 11 frame pairs; 0 under the gap rule). The same edges punched holes in a Manim curve crossing a dot in `manim_compat_and_plots`, and let a one-bin `z_index` lift that rounded a hair short share a bin with the layer below on a few pixels, where draw order undid it.

A run as wide as the gap or wider is a dense stack, not a coplanar tie -- dozens of sub-pixel triangles of one tilted surface, like a per-pixel `ImageMob` off the optical axis, spread ~50 bins across one pixel in steps finer than the gap -- and keeps the binned order rather than being reordered by triangle index over that whole span. Fragments half a bin or more apart go by depth, where under bins a pair 0.5-1 bins apart went to draw order only when it happened to share one; that, beside the holes, is where the full-render baselines moved (single pixels where two solids, or two texels of a per-pixel `ImageMob`, meet). The classic wavefront and the path tracer peel hits per ray through `_comes_after`, which must stay transitive, so they still tie by bin and keep the edges. The draw-order bias is a whole bin, so it stays a gap under both rules. `ALGAN_COPLANAR_TIE_GAP=0` restores the bins in the sheet route; `tests/unit_tests/test_coplanar_tie_order.py` is the guard.

## Circuit coverage is measured on screen; circuit widths in the plane

`raster_taichi._bez_pixel_hit` makes its nearest-edge query ON SCREEN: `_circuit_screen_map` gives the circuit plane's local projection at the pixel, and `_bezier_point_metrics_in` in screen mode carries each candidate segment through it, ranking, accepting and reporting edges by their screen distance. The box filter, the exact half-plane area and the oriented wedge then read the screen directly, so a shape on a plane tilted away from the camera is filtered by a whole pixel rather than by its foreshortened image. Widths -- the stroke, the hairline dilation, the border band -- stay `pixel_size` multiples in the plane, so a stroke painted on a tilted plane foreshortens with it; each is carried onto the screen by its segment's own scale (`_segment_width_scale`). Keep the two apart: measuring distances in the plane made thin strokes on tilted planes bead as they crossed pixel rows (`DESIGN_analytic_aa.md` §22), choosing edges by plane distance lets the wedge model edges the filter cannot see, and measuring widths on screen would change the weight of every tilted stroke. The nearest segment comes round again from every grid cell that lists it, so the query's second slot bars it by id (`e != i1`) and returns both slots' ids: a repeat in that slot handed the wedge one wall twice, and the wedge drew that wall's half-plane past a corner or across a stem's far wall. The wedge checks what the bar lets in (`DESIGN_analytic_aa.md` §22.5). Two walls are a corner only when they share a vertex bit for bit (`_walls_meet`), and the corner's convex/reflex call is the contour's turn, not a side test. Two walls that do not meet are combined only where the second crosses the pixel with the centre's foot inside it (`_wall_in_pixel`). Stale stored sides, and a wedge verdict the crossing parity contradicts, keep the nearest wall's half-plane. Do not cut these back to the bar alone: handing the wedge whatever segment is second nearest drew a pixel by a corner at 0.34 for 0.90, and earlier cracked a circle's border (§22.3). The paths without analytic coverage call `_bezier_point_metrics`, the plane-mode wrapper, which drops the ids. `ALGAN_ANALYTIC_AA_BEZ_ANISOTROPIC=0` (`SETTINGS.raytracing.experimental.analytic_aa_bez_anisotropic`, compiled in) moves only the query back into the plane. The wedge's rules apply under both arms, so camera-facing circuits draw the same either way, and the switch no longer restores the filter from before §22. `tests/unit_tests/test_tilted_circuit_coverage.py` is the guard.

## Shading sidedness is declared by the geometry, not the material

A mob with a meaningful outside — every built-in solid — sets `Mob.two_sided = False`, and a back-facing hit on it is shaded as its *inside* (ambient) rather than being lit as though it faced the camera. Everything else (a parametric `Surface`, 2-D shapes, `Text`, imported meshes, a `Polyhedron` whose faces are not a closed orientable shell) stays two-sided and keeps the viewer-facing flip.

The declaration rides the primitive as `one_sided` and lands in slot `_MAT_ONE_SIDED` of the material block, where `_run_frag_pipeline` reads it once per hit — so every ray type (camera, reflection, the coverage pass-through behind a transparent surface) agrees. Set it before spawning; the primitive reads it once.

It is what stops a half-transparent solid's far shell from rendering as a second lit front shell, and it makes outward normals load-bearing — `tests/unit_tests/test_normal_orientation.py` is the guard.

## Shadows are per mob, not just per scene

`SETTINGS.raytracing.shadows` remains the switch for the feature; on top of it a mob declares `Mob.casts_shadows` and `Mob.receives_shadows` (both default `True`), set before spawning like `two_sided`, and neither is animatable.

Each rides a word the renderer **already loads**, so opting out costs no extra memory traffic and leaving them alone costs nothing at all. Casting is a bit in the BVH leaf word — bit 15 of `stbvh.leaf_tspan`, which was free because the frame-interval halves are clipped to 15 bits, and bit 29 of the refit tree's link word, for which `LINK_PRIM_MASK` narrowed from 30 bits to 29 — tested only where a **shadow** ray accepts a leaf (a `nocast` template that is 1 at the shadow call sites and 0 everywhere else, so a non-caster stays visible to camera, reflection and refraction rays). Receiving is slot `_MAT_NO_SHADOW_RECEIVE` of the material block, read where a shadow ray would be *spawned* — the sheet route's mode-1 event build and `wavefront_shade`'s inline block — so declining is strictly cheaper than the default rather than a query whose answer is discarded. Both are spelled negatively (`no_shadow_cast` / `no_shadow_receive`) because the material block's padding rule and the `_surface_params` fill both require a 0.0 to mean the old behaviour.

**A flag set on an aggregate reaches its geometry**: `Mob._resolved_shadow_flags()` walks ancestors, so `cube.casts_shadows = False` covers the faces that actually hold the triangles and `group.casts_shadows = False` covers a subtree — reading the flag off the mob that builds the primitive silently ignored both.

**`receives_shadows` is inert wherever a mob was never shadowed anyway** — 2-D geometry and anything unlit, and a mob carrying a custom fragment pipeline, whose own parameters own the block slot this would ride (the same reason a custom pipeline is never asked about `one_sided`). `casts_shadows` has none of those exceptions.

A **diced** collection additionally splits its merge group by the caster flag: the leaf word carries one bit per merged column for the whole batch, and an adaptively-diced column can otherwise change hands between frames, which ate a bite out of a *casting* sphere's shadow on every frame until `get_batch_identifier` separated them.

`benchmarks/_shadow_flags_check.py` is the acceptance harness (each flag against an independently rendered oracle — the same scene with the mob deleted, and with shadows globally off), `tests/unit_tests/test_shadow_flags.py` is the guard, and `ALGAN_PER_MOB_SHADOW_FLAGS=0` restores the old behaviour byte-identically, host-side, with no kernel variant changed.

## A closed solid at `opacity < 1` composites once, not once per shell

`Mob.opacity` is a property of the Mob, so rendering at `a` must give `a * (the Mob rendered opaque) + (1 - a) * backdrop` — which a flat `Circle` satisfied and no solid did: a camera ray crosses the shell twice, both crossings composited, and an authored 0.55 rendered as an effective 0.679 on a `Sphere` and 0.744 on a `Cube`.

The sheet compaction now caps a shell's cumulative exact coverage per (pixel, surface) at `max(front, back)`, spent in true depth order. It is keyed on a declared **closed shell** (`Mob.closed_shell`), not on `two_sided`, and that distinction is load-bearing: an open `Cone`'s mouth pixels legitimately hold both facings of one surface, and the conflict-rank machinery deliberately double-attenuates a translucent surface a ray crosses twice.

Closedness is computed rather than asserted — a partial-sweep `Sphere` is open, `Cone`/`Cylinder` need caps *and* a full sweep, and `Polyhedron` takes it from the closed-orientable-manifold proof `orient_faces_outward` already performs.

The deterministic wavefront now pairs crossings on every straight segment, including reflections and classic primary rays. `shell_alpha.py` turns the merged `tri_obj`/`tri_closed` metadata into dense IDs; a batch-sized bitset in `rs_sca` retains those IDs across hit-buffer drains. Every actual scatter clears it; ordinary coverage pass-through does not. Each f32 word stores 24 exact integer bits (not float bit patterns), so the representation does not rely on NaNs or subnormal preservation. `sca_width(nested_ior, shell_count)` prices all words into every ray slot and the tile planner; there is no fixed shell nesting cap. The memory-trim permutation is disabled for these batches until its shell-ID mapping is implemented. Physical transmission is excluded by `tri_closed` at packing, so glass still evaluates both interfaces.

The path tracer has the same segment-local pairing rule but retains its own bounded ring and overflow counter. `ALGAN_SOLID_SHELL_ALPHA=0` disables pairing and the sheet primary's exact-area ceiling. `tests/unit_tests/test_hybrid_transport.py` covers mirror opacity on both deterministic front ends, re-entry, more than four overlapping shells, and state memory accounting; `benchmarks/_opacity_alpha_check.py` checks primary opacity.

## Shared interface and ray-spawn arithmetic

`transport_taichi.py` owns the scale-aware origin and shadow-endpoint offsets used by both renderers. Reflection keeps the outgoing geometric-side convention; transmission adds its existing forward guard. These offsets do not replace traversal minimum-hit tolerances or constitute an intersection error-bound proof.

The offset is 256 ULPs (about 3e-5 at unit coordinates, 1/65536 near the origin), so it only works from a point **on the triangle being left**. Anything that re-derives a spawn point from a sub-pixel position must keep it on the triangle, not on the triangle's plane:

- `_tri_surface_point` (in `raytrace_kernels_taichi`) rebuilds a triangle sheet fragment's point from its projected barycentrics.
- `_jittered_surface_sample` does the same for each secondary AA tap.
- `_footprint_on_triangle` shrinks a shadow event's footprint until every sub-pixel origin it owns lies on the triangle.

A fragment owns a tap or shadow position through any covered sample in the pixel, so along a mesh edge the position can lie past the edge. On a convex mesh the raw plane point there is above the neighbouring facet, where a transmitted ray re-enters. On a concave mesh it is behind the neighbour, which reflections and shadow rays then hit. The old fixed `10 * min_hit_distance` offset hid the shallow cases. The scale-aware offset exposed them as speckle networks along the edges of transmissive spheres and as shadow acne on concave meshes. `test_jittered_taps_spawn_from_the_triangle_they_shade` and `test_shadow_footprint_keeps_owned_positions_on_the_triangle` guard both.

**Never seed a shadow ray from `ro + t * rd` of a primary ray.** That point is rounded at the eye's magnitude, in every direction including off the surface, and a camera backed off for a flat look has its eye thousands of units out (what `set_near_orthographic` did before the orthographic camera; `tests/unit_tests/distant_camera.pull_back` builds one), where float32 positions are 5e-4 to 1e-3 apart: ten to twenty times the lift at unit-scale coordinates. Origins then start under the surface they shade, and an evenly lit surface speckles, re-rolled every frame as the camera moves. So `_plane_pt` puts the sub-pixel footprint's points back on their plane, and the classic wavefront's shadow positions (`wavefront_shadow_events` and the inline fan) and the path tracer's `hit_p` are rebuilt from the hit's barycentrics. An axis-aligned test plane will not show it: its exact normal rounds nothing, so `test_distant_camera_shadows.py` tilts its plane. **Continuations are the same hazard**: a reflection or refraction spawned from the rounded point starts under the mirror and meets it again, and a grey mirror reflecting a plain background speckled with its own darker double reflection (45% of the mirror, up to 57 levels, in the classic route). Every route now spawns from a point on the surface -- `_tri_surface_point` (barycentrics; now in `raytrace_kernels_taichi`, beside its circuit twin) or `_bezier_plane_point` (a circuit's hit put back on its plane): the classic route's `surf_p` at all its continuation sites, the sheet resolve's circuit `surf_pos`, the path tracer's circuit `hit_p`, and `_jittered_surface_sample`'s circuit sub-samples, from which the sheet route and the path tracer spawn their reflections. Shading positions that only aim lights (`_shade_tri_hit`'s, the direct specular lobe's) keep `ro + t * rd`: a thousandth of a unit moves no light visibly. `test_distant_camera_reflections.py` holds a mesh mirror and a circuit mirror in every route.

Not covered: Bezier circuits keep their centre-ray and plane points. That matters only for reflections between concave arrangements of circuits. Shadow rays from a point that is on its triangle can still hit a concave neighbour at grazing light, which is facet-level self-occlusion that the fixed lift used to mask.

For deterministic built-in glass, compute `_relative_ior` before the Fresnel/continuation weights, not only at the Snell call. `_material_reflectance` takes an optional inside/outside ratio (including values below one). Both weight and direction use the same outward normal, falling back to the geometric normal when a shading normal disagrees about the interface side. Equal-index nested interfaces still cross the medium stack. Custom scatter's existing fixed signature and nested-medium limitations are unchanged.

`shadow_anyhit` defaults to `"auto"`: `shadow_dispatch.py` selects opaque-only any-hit only when all four merged opacity facts prove it safe. Missing facts, physical transmission, translucent triangles/circuits, and uncertain texture alpha retain the ordered march. `"opaquefirst"` is auto plus opaque-first (mode 5, below) for a mixed batch with an opaque caster. `False` selects the reference march, explicit `True` retains the experimental mixed prepass, and `"gather"` retains gather-march. The path tracer shares the opacity proof but keeps its own enable switch.

## Hardware ray tracing (OptiX) is a side path, off by default

`SETTINGS.raytracing.experimental.optix` (`ALGAN_OPTIX`) moves two traversals
onto RT cores, through `algan/rendering/raytracing/optix/`: the deterministic
renderer's shadow queue and its reflection/refraction gather. Nothing in a
Quadrants kernel changes; the OptiX launches sit between them on the same
stream, reading and writing the same arena buffers.

- **How it is reached.** ctypes over the display driver's own `nvoptix`
  library (function table ABI 118, OptiX 9.1), programs compiled at first use
  by PyTorch's NVRTC (PTX cached under `<cache>/optix`). No OptiX SDK and no
  CUDA toolkit, at build or run time, and no NVIDIA header in the repository:
  `_abi.py` and `algan_optix_device.h` re-declare the ABI subset they use
  (licensing: the headers are proprietary, Algan is MIT; the Dr.Jit/Mitsuba
  precedent). A struct layout written wrong is not refused by the driver, it is
  misread -- `_abi.py` asserts the x64 sizes, and `test_optix.py` exercises
  every call.
- **What it traces.** Triangles only, one compacted GAS per batch frame built
  from `tri_pos` in place; invisible and (for shadow rays) non-casting
  primitives are degenerate triangles, so OptiX's primitive index is Algan's;
  a per-primitive SBT class splits opaque (any-hit disabled: the hardware's
  answer is final) from translucent (an any-hit program lists it). Bezier
  circuits stay in software and are merged in (below). A device without RT
  cores, a driver without ABI 118, mem-trimmed geometry, `kbuf > 4` and a GAS
  past its 1 GiB budget keep the software walk, per launch, logged once.
- **Shadows** (`optix/shadows.py`) are an arm of the light-major queue
  (`shadow_queue.make_shadow_tracer(..., merged=)`): the queue's own prepare
  and reference-order reduce, one OptiX launch over every tap (the reduce
  applies the adaptive-tap rule; `optix.shadows.TWO_PHASE` is the reference
  two-phase schedule, same image), then `optix_shadow_resolve`
  (`optix_shadow_taichi.py`) multiplies a ray's listed translucent casters
  with the march's own functions (`_flat_triangle_color`,
  `_shadow_pass_through`, `_shadow_hit_sigma`, seam merge, Beer-Lambert
  pairing, exits, cap). A ray that crossed more than `SHADOW_HITS` (4) and was
  not settled by them re-marches in software. A batch's circuits are marched
  there too, in software, and their transmittance multiplied on (the march's
  product does not depend on factor order; seams, pairing and absorption are
  triangle-only; `min_alpha` is applied once). The identity floor
  (`_shadow_identity_t_min`) runs in the any-hit programs. With the switch on
  the bounce drain keeps the host shadow glue (`_device_shadow_glue`). Its
  chunks may take 512 MiB of arena (the software queue's 64 MiB made the arm
  launch-bound and slower than the serial fan).
- **The gather** (`optix/gather.py`, `tracer._optix_gather`) fills `hit_f`,
  `hit_i` and `rs_int[:, 3]` for continuation rays exactly as
  `_collect_hits` defines them: the first `kbuf` hits after the cursor in
  `_comes_after` order, cut after the first opaque one. The hardware commits
  the nearest opaque hit; a second, one-bin trace recovers the hits in that
  hit's depth bin that come before it on a higher layer. With circuits in the
  batch the software traversal gathers them alone (triangle tree compiled
  out) and `optix_gather_merge` (`optix_gather_taichi.py`) keeps the first
  `kbuf` of the union -- exactly `_collect_hits`' answer, since each buffer
  holds its type's first `kbuf` hits. Under `opaque_closest` it keeps the
  first hit alone (`_nearest_surface_g`). The path tracer's camera and
  continuation gathers take the same route (its NEE shadow rays, inline in
  `pt_shade`, stay in software).
- **What is not bit-exact.** The RT cores' watertight triangle test is not
  `_tri_hit`'s float32 arithmetic: `t`, barycentrics and the owner of a ray
  through an edge differ in the last bits. On by default would need its own
  render baselines; that is why it is off.
- **Switches.** `ALGAN_OPT_DISABLE=optixshadow` / `optixgather` keep one
  half in software (meaningful only with the switch on).
- **Checking it.** `optix.shadows.VERIFY` traces every phase-0 queue chunk a
  second time with `shadow_queue_trace` and compares per ray
  (`VERIFY_STATS`); `optix.gather.VERIFY` does the same for the gather and
  keeps the hardware's buffers. `tests/unit_tests/test_optix.py` holds the
  queries against a float64 brute force and a render against the software
  walk.

## Software traversal: what it counts, and how it fetches a node

Every non-RTX device keeps the software BVH walk, so three things live there.

**Counters.** `ALGAN_TRACE_COUNTERS` (import-time; `1`, or `verify`) compiles counting sites into the walks (`trace_counters_taichi.py`): shadow rays and how each was answered, march steps that hit `max_surfaces_per_ray`, and per walk class (shadow nearest / any-hit / gather, other rays nearest / gather) the walks, sibling-group tests (node fetches) and triangle and circuit tests. Off, every site is behind `ti.static` and nothing changes. On, counts live in one `i64` field that `taichi_runtime.start_program` replaces with every program -- the one exception to "Algan holds no field" -- and the counting kernels pay the full frontend (their source keys are poisoned by the field). `benchmarks/_trace_counters_report.py` renders a workload once per `shadow_anyhit` value and prints the table; `tests/unit_tests/test_trace_counters.py` holds that the counts add up and that counting moves no pixel.

**Opaque-first shadows (mode 5, opt-in: `shadow_anyhit="opaquefirst"`).** For a mixed batch, `_shadow_opaque_first` runs one near-first any-hit walk with the march's own acceptance and first-step node window and stops at its first accepted hit: an opaque caster the march is *certain* to consume answers 1, nothing at all answers 0, anything else (a translucent hit, an uncertain opaque one, a non-finite ray) runs the mode-1 march. "Certain" is three rules, each pinned by a test that fails without it: the leaf's interval-opaque flag; not an edge hit (the march's seam merge only skips edge hits, so it could fold the blocker into an earlier coincident edge); and a depth bin before the light's (the march stops at the first hit at or past `max_t` *in its order*, and a farther hit on a higher layer in the light's bin comes first). The host also requires `min_alpha >= 1e-5` (an opaque flag allows alpha `1 - 1e-6` and pass-through `1e-6`) and `max_surfaces_per_ray >= 256`. Not reproduced: a march capped before its blocker (counted), a hit lost to node-window rounding at bin edges, NaN colour data in front of a blocker. `ALGAN_TRACE_COUNTERS=verify` reruns the march behind every answer and counts mismatches. **Why it is off:** on the CPU it was exact (0 mismatches over 800k graphics rays) but predicted no win -- 92% of shadow rays are clear and 5% blocked, the march averages 1.07 walks per ray, and mode 5 visits 3.6-6.9% more nodes. On an RTX 5080 it was both slower and inexact: graphics UHD 0.5 s took 12.9 s with it against 11.6 s without (the base was 13.7 s; the rest is node words), and `verify` counted 56,927 mismatching rays -- most likely FMA contraction differing between the walk's and the march's inlined `_tri_hit`, so a threshold falls the other way (see `_shadow_opaque_first`). `tests/unit_tests/test_opaque_first_shadows.py` is the CPU parity guard.

**Node words.** `stbvh.bvh_node_words` (`ALGAN_BVH_NODE_WORDS`, import-time, default on) picks how the traversal takes its sibling blocks. On, `NODE_ARG` leaves its element type open and the kernels decode by it (`_test_children_words`, `_node_row`, `_row_bits`, `_node_bits`): `stbvh.kernel_blocks` passes the block bytes as `int64` words (`int32` on MPS or a 4-aligned storage, one scalar per value for a 2-aligned one), each decoding to exactly the bits the lane held, NaN payloads included, and the arena aligns BVH block storages to 16 bytes (`scene_builder._NODE_BLOCK_ALIGNMENT`). `ALGAN_BVH_NODE_WORDS=0` is the original renderer to the byte: the `vector(bvh_arity, f16/f32)` annotation, the original `_test_children` / `_test_children_refit` / `_refit_link` bodies (kept verbatim), and no alignment floor, so the original arena layout too. RTX 5080, graphics UHD 0.5 s: 11.6 s with words against 13.7 s with lanes. The PTX check found only 32/64-bit loads in *both* arms (the lane vectors were never 32 scalar 16-bit loads on this build), so where the time goes is an open question for `benchmarks/_bvh_node_load_ptx.py`, run once per arm. **Words are not byte-identical to lanes, and cannot be made so from the fetch.** The decode is exact (tested in every format), and the layout is not it either: with the Metal zero-copy patch installed -- the published Quadrants build -- `scene_builder._upload_alignment_floor()` is already 16 for every scene storage, so the words' alignment floor moves nothing. What moves is code generation: the shadow kernels compile with `fast_math`, and how the fan's reduction and the march's transmittance arithmetic are fused depends on the code around them, the node fetch included. On the CPU, a 160x112 mixed scene with a glass sphere: base and the lanes arm give bit-identical `shadow_vis`; words gives 7 of 13,220 (event, light) cells one ulp away at 0.9216 (0.96 squared, the sphere's two interfaces), which flips the adaptive fan's exact-agreement early exit for two cells; the frame was identical, and a standalone march over 60,010 adversarial rays agrees bit for bit in both arms. On the GPU that is graphics `max_bounces=0` at <= 2 levels on some frames. The same mechanism moved the pinhole arithmetic ("The projection" above). Pinning it would take a compiler-level fused or unfused multiply-add, which Quadrants does not expose. `tests/unit_tests/test_bvh_node_words.py` holds the decode across formats, arities and f32 blocks, and the words against the lanes arm (probe digests and a frame) in a subprocess.

## The working colour space is linear

Authored colour is display-referred (`Mob.color` reads back what you set, and colour tweens interpolate there), decoded to linear light where it is packed for the renderer, and encoded with the sRGB OETF once at the byte write — after exposure and after any tonemap curve, which is three.js's order.

This is what makes lights additive: sRGB encoding is concave, so summing encoded values overshoots badly. Unlit flat 2-D is unaffected, because decode-then-encode with no arithmetic between is the identity; what moves is anything the renderer computes — lit surfaces, antialiased edges, alpha compositing, the supersample downsample.

`SETTINGS.raytracing.linear_color_space` / `ALGAN_LINEAR_COLOR=0` restores the display-referred pipeline (and with it the illumination-budget normalisation and the peak-scale bound, which only exist to tame gamma-space light sums). The default ambient coefficients are `ambient_strength_linear=0.01` in linear space and `ambient_strength=0.1` in the display-referred arm — the same fill, different units.

`raytracing/settings.py` and `_ambient_strength()` in `shading_taichi.py` define the coefficients; `benchmarks/_linear_color_check.py` is the acceptance harness, one process per arm.

The switch and the two coefficients are folded into the shading kernels behind `ti.static` — they are three of `rt_settings.KERNEL_COMPILED_IN_FIELDS` — so **the first render after a change rebuilds the Taichi program** (`ensure_taichi_for_render`, logged at `PERF`) and pays a kernel-preparation pass. Both arms are correct in one process, which they were not: a specialization is keyed on its `ti.template()` arguments and none of these is one, so a second render used to reuse the first render's shading and come out up to 18 counts of 255 away from the frame it asked for. Set the working space once at the top of a script; a benchmark still gets a cleaner comparison from a process per arm, because the rebuild is a cost the measurement does not want in it.

## Both renderers light in the same physical units

A light row's `lc` is irradiance at normal incidence, and every lit stage gives its diffuse term the Lambert `1/pi` through `_diffuse_norm(spec_w)` in `shading_taichi.py`: `1/pi` for the directed rows, 1 for the direction-less rows. Ambient and hemisphere colours are irradiances too (three.js r155+ units), so `_light_eval` folds their `1/pi` into `lc` itself, and the env-SH row is packed host-side as `E / pi`. That is the path tracer's `_pt_lit_f_pdf` and its fill, so a Lambert surface under a light reads the same at `spp == 1` and above (`test_path_tracer.py`, `test_a_lit_lambert_surface_reads_the_same_in_both_renderers`). The torch twins in `material_shaders.py` take the same `_INV_PI`. GGX lobes already carried their `1/pi`; Phong's `D_BlinnPhong` carries three.js's. A new lit stage must do the same, or it renders `pi` times too bright next to the others. The Manim stage is display-referred offsets, not a BSDF, and stays out of it. The default scene light and `PointLight`'s default intensity are `pi`, so that a white Lambert surface facing one renders white; an `AmbientLight` needs `intensity=pi` for the same.

## An area light's shadow is an integral over its emitter, not a stack of hard tests

A `RectAreaLight` expands into `K = k*k` point emitter rows carrying `1/K` of the power each, and every one of them used to cast its own *hard* shadow — so the union was a staircase with `K + 1` levels (measured `[0.01, 0.25, 0.52, 0.74]`, a `k/4` grid, at the shipped `samples = 4`) where the reference path tracer ramps continuously.

A row stands for one **cell** of the grid, so its visibility is now the average over that cell: `_build_aux` packs the cell's half-extents and the rectangle's `right` axis into columns the area type never used (packed 9/10, 12-14; column 11, the shadow-radius column both fans already read, is the gate and the isotropic fallback), and both deterministic fans place their `SOFT_SHADOW_SAMPLES` rays inside the cell **in the light's own plane** — an R2 low-discrepancy set whose `s = 0` sample is exactly the cell centre, so a one-sample fan degenerates to the old ray.

Radiance, power fractions and `intensity` are untouched, which is why this fixes the shadow half of `REPORT.md` §6.7 and not the falloff half. Cost: `K * SOFT_SHADOW_SAMPLES` shadow rays instead of `K`, the same rule a `PointLight` with a non-zero `shadow_radius` already obeys.

Two things worth knowing: the umbra legitimately *lifts* (a `k x k` centre grid spans only `(1 - 1/k)` of the rectangle, so `samples = 4` shadowed from an emitter half the authored size), and `max_shadow_lights` defaults to 16, with one slot per packed emitter row across all lights. Rows beyond the cap are still lit but lose deterministic shadow visibility; truncation counters and a once-per-render warning report this. Raising an area light's sample count alone does not raise the shadow cap.

## The sheet compaction reads back two probes a chunk, not a dozen scalars

Every `.item()`, `.tolist()`, `bool()` or `int()` on a device tensor drains
the queue, and inside `compact_sheets` each one waited out whatever the
fragment sort and the rank kernel had left queued -- measured with
`benchmarks/performance/torch_profile_scene.py --scopes` at 2-30 ms a drain
on a T4 (`reports/gpu_workloads_2026_09/REPORT.md` §5.2.1). The chain now asks
its host-side questions in two batched readbacks: the **stream probe**
(triangles present, frame span, largest surface id) before the sort, and
the **rank probe** (deepest conflict rank, band count, any declared closed
shell, any group mixing shading classes) after it. Everything else that used
to sync is derived from those: `_rank_pool_groups` takes the band count
instead of re-deriving it with a `unique_consecutive`, the shell ceiling
keys its segments with the surface bound instead of an `amax`, the
sample-depth block sizes its band table from counts the host holds, and
`_sibling_weights`' torch arm no longer early-returns on `multi.any()` (its
final `where`s already hand back the inputs bit for bit where nothing split).
`prepare_sparse_raster_coverage` likewise reads the spec boundaries and the
total in one transfer and gates the opaque truncation on the specs' own
opacity flags. The shading-class table the compaction gathers from is built
once per batch and cached on `merged` (`_shade_class_table`); the prim band
rule's slope table deliberately is not -- cached, it measured slower on the
T4 (the comment at `_SHADE_CLASS_TABLE_KEY` has the numbers). Where the class
split does have to group, `_class_groups_by_run_sort` sorts the (sub-band,
class) key inside each group run with `key_run_order` instead of a global
`torch.unique` sort (`ALGAN_SHEET_CLASS_RUN_SORT=0` restores it).

`tests/unit_tests/test_sheet_compaction.py::test_compaction_reads_back_a_bounded_number_of_scalars`
pins the count on a stream that takes every branch; `benchmarks/_compaction_sync_check.py`
renders that kind of scene on two checkouts and compares the frames exactly.
Adding a scalar readback to the chain is a measurable regression on every
GPU, so fold a new question into one of the probes.

## The soft-shadow fan is budgeted, and the budget is a light-row column

The fixed fan above priced the graphics workload of
`benchmarks/performance/reports/gpu_workloads_2026_09` at 77% shadow rays: an
area light with `samples = 4` is 16 rows x 8 rays = 128 shadow rays per shading
event, at every bounce of a reflection chain. `SETTINGS.raytracing.experimental.shadow_ray_budget`
(`ALGAN_SHADOW_RAY_BUDGET`, default 16) is the number of soft-shadow rays ONE
light may spend per primary shading event: an area light's K cell rows split it
(`ceil(budget / K)` each, stratified by cell -- one ray per cell at the
defaults), a single-row soft light fires `min(SOFT_SHADOW_SAMPLES, budget)`.
`shadow_bounce_rays` (`ALGAN_SHADOW_BOUNCE_RAYS`, default 1) caps every soft
row's fan at a secondary hit, one seen through a reflection or refraction.

Three things to know if you touch it.

**A small fixed fan bands, so the budgeted fan is rotated per event.** The
R2 sequence (rect) and golden-angle spiral (disk) are Cranley-Patterson
rotated by two offsets hashed from the event's world position
(`_shadow_fan_jitter`, `wavefront_kernels_taichi.py`): the penumbra dithers
instead of stepping, and the legacy fan's arithmetic is untouched because its
offsets are literal zeros. **Hash the cell, never the point's bits.** The key
is the cell of a power-of-two world grid about a pixel across
(`_shadow_jitter_cell`, from the event's footprint `event_dp`), so the grain
is fixed to the surface. Keyed on the bits, every penumbra pixel re-rolled
whenever the camera moved at all -- a hit point slides along the surface by a
fraction of a pixel -- and a 0.002-degree turn changed penumbra pixels by up to
28 levels where the unrotated fan changed 1 (`test_shadow_fan_grain.py`). Any
one-ulp change to how the hit point is formed re-rolled them too. Events
without a footprint (the classic wavefront route, bounce events) still key on
the bits. Under analytic AA a budgeted fan also
keeps its count rather than being raised back to four sub-pixel taps, and it
rotates through the event's *covered* sub-pixel positions
(`_first_covered_position`) so a one-ray fan on a silhouette pixel still
traces its ray.

**The kernels never read the setting.** `scene_builder._soft_fan_sizes` packs
each light row's two fan sizes into aux columns 13/14 (packed 16/17, the row
is now 18 wide -- `LIGHT_AUX_COLS`), `raster_shadow_trace` takes a `secondary`
launch argument that selects the column (0 from the sheet resolve's primary
events, 1 from the drain loop), and `wavefront_shade`'s inline fan selects it
from `bounces_left < max_bounces`. So flipping either setting needs no
recompile and one process can render both arms.

**Zero is byte-identical to the pre-budget renderer**: a zero column keeps the
compile-time fan, unjittered, with the old sub-pixel rule.
`benchmarks/_shadow_budget_check.py` is the A/B harness (kill switch against a
pre-budget checkout; default budget against it for the visual delta) and
`tests/unit_tests/test_shadow_ray_budget.py` pins the packing. The change is
**visible**: `tests/full_renders/materials_and_lighting` (a `RectAreaLight` and
a `shadow_angle` directional under shadows) needs a rebaseline at the default.

The flag is read **host-side only** (`ALGAN_AREA_LIGHT_SOFT_SHADOWS` / `SETTINGS.raytracing.experimental.area_light_soft_shadows`): off, `_build_aux` packs zeros and the kernels take their existing path with no recompile and no per-arm process. `benchmarks/_area_light_shadow_check.py` is the acceptance harness; `tests/unit_tests/test_area_light_soft_shadow.py` is the guard, and its render arms exist to **compile both fans** — a host-side test cannot see a Taichi scoping error, which is how one shipped mid-review.

## Under the path tracer an area light is geometry

For `samples_per_pixel > 1`, `area_light_quads.py` appends two triangles per
`RectAreaLight` inside `_merge_scene`, before the single BVH build and arena
preflight/upload. CPU prewarming and GPU preparation both consume immutable
batch snapshots. Never reintroduce per-window widening, a second tree build,
or an unaccounted persistent copy.

The panels are opaque shadow casters: the front emits, the back is black, and
camera and secondary rays see them. There is no camera-visibility flag.
The existing experimental `pt_area_light_quads=False` keeps the row arm.
Their cell rows are withdrawn from physical NEE, but remain in authored
lighting. `prev_pdf=-2` on an authored diffuse continuation suppresses only
its immediate synthetic-emitter contribution; the panel still absorbs the
ray. Camera (`-1`), delta (`0`) and positive-density MIS states are distinct.
Pass-throughs preserve that marker; a new scatter replaces it.

Emission is physical at both MIS ends: radiance is `linear_colour * intensity /
area`, independent of receiver and camera distance. `RectAreaLight` defaults to
and only accepts `decay=2, distance=0`; the per-quad falloff table and its
light-tree exponent override are gone. See roadmap §6a-ter and §10.

## The path tracer uses one rough dielectric interface

Physical transmitting triangles sample one GGX visible facet and then its
Fresnel reflection/refraction outcome. `_pt_glass_terms`, `_pt_sample_glass`
and `_pt_glass_f_pdf` must agree on branch probabilities and direction density,
including the transmission Jacobian. `_pt_lit_f_pdf` supplies the full mixture
to both NEE and continuation. Smooth interfaces (`roughness < 0.01`) are delta;
equal indices transmit straight. Only valid crossings update the medium stack.

Here `eta = n_incident / n_transmitted`: radiance multiplies by `eta^2` on
transmission, while unused path scalar slot 6 accumulates its inverse for
roulette and minimum-weight decisions. Keep the 12-float state width unchanged.
Do not apply opaque GGX's Turquin compensation to transmitting interfaces:
this is a single-scatter dielectric model. Shadow connections through further
interfaces are straight unless `pt_caustics` bends them through smooth casters
(next section); rough glass always shadows straight. `test_rough_dielectric.py`
checks PDF mass, sampled power, reciprocity and Snell/TIR; `test_path_tracer.py`
adds rendered blur, lighting and roulette checks. See roadmap section 10.

## Shadow caustics are a light sample's chain, shared with the BSDF path

`experimental.pt_caustics` (`ALGAN_PT_CAUSTICS`, default off) compiles
`pt_shade` with the static `caustics` flag; a kernel compiled without it is
unchanged, so keep caustic state out of the shared rows (`pt_acc`, `rs_*`)
and inside `pt_cau`, which is a one-cell stand-in without caustics. Casters
are the smooth refracting lit triangles of every Mob that casts shadows and
keeps `casts_caustics` (resolved through ancestors like the shadow flags), a
section of `tri_shell` at `nee_meta[_NM_CAUSTIC]` (`_pt_caster_id`). A
triangle that casts no shadow must not be a caster: the walks skip it, so the
BSDF paths through it would be held for chains that never form. The geometry
lives in `pt_caustics_taichi.py`; `pt_shade` owns the radiometry.
With `pt_caustics` off, `pt_subsurface_delta_lights` (default on) still builds
a section of the smooth boundaries of scattering interiors for a batch with a
medium, and stores its offset negated: the kernel then admits only medium
vertices as receivers, which is how delta lights reach a subsurface interior.
Anything new that keys off a receiver must go through `mnee_vertex` so that
gate covers it too.

In the light loop, a receiver (`mnee_vertex`: a lit, shadow-receiving vertex
that does not refract itself, including a medium vertex, which is how delta
lights reach a subsurface interior) probes each sample's straight segment for
casters (`_pt_mnee_probe`, at most `MNEE_MAX_VERTICES`). The straight
connection then keeps only their uncovered fraction, and the probe seeds a
Newton walk (`_pt_mnee_solve`) whose chain arrives with the generalized
geometry term in place of the inverse square, capped at
`MNEE_MAX_CONCENTRATION`. While the path has not scattered, that light is
direct and skips the firefly clamp (`caustic`); after a scatter it goes
through `direct` and the clamp.

An area light or the environment is also found by the BSDF path that scatters
at the receiver and then only crosses casters (`_PT_CAU_COUNT` counts them).
The two share it by the power heuristic (`_pt_caustic_mis`): `pt_shade` holds
such a path's emitter back in `pt_cau`, and `pt_caustic_cover`, launched after
every `pt_shade` of a batch, re-runs the walk from the recorded receiver
(`_pt_mnee_covered`). A covered path keeps `1 - w`; one the walk cannot
deliver keeps everything. Do not "simplify" this to Cycles' cull of every such
path: it lost all the light outside the seed's basin and darkened the floor
under a resting glass ball by 36%. The coverage test must make exactly the
caustic block's decisions (horizon test, probe, seed, solver, tolerance): a
rejection a chain makes after its walk belongs in `_pt_mnee_admissible`,
which both call, or the BSDF path loses `w` of light no chain delivered. `p_B`
is 0 when `bounces_left < count + 1`, because that path cannot exist.

A walk converges below `MNEE_THRESHOLD` or the chain's own f32 noise floor
(`MNEE_ROUNDING`, `c_floor`), whichever is larger: from a scatter point a
hundredth of a unit under its face no f32 walk reaches the fixed threshold.
A medium vertex's `hit_p` is the free-flight point: `_tri_surface_point` and
`_bezier_plane_point` are for htype 1 and 0 only. Fail-closed ceilings are
`caustic_chain` (straight, tinted) and `caustic_solver` (dropped) in
`truncation.py`. Scope: refraction only, one interface or one pair, one
solution per light sample, no nested dielectrics along a chain.
`test_pt_caustics.py` checks the walk against closed forms and finite
differences; `test_pt_caustics_render.py` checks furnaces, a plate's optics
and subsurface single scattering. See roadmap section 1.

## Under the path tracer an authored-appearance material samples its light rows

The manim / toon / normal / matcap / depth stages and every
`set_fragment_shader` pipeline are *defined* as a sum over the packed light
rows, and `pt_shade` reproduced that sum literally: `for li in range(num_lights)`
with a shadow ray per row up to `max_shadow_lights`. That is the deterministic
renderer's cost model **and its 16-light cap**, running inside the renderer whose
stated purpose is that light count is free.

It now fills the direction-less rows deterministically (as the lit branch does)
and **draws `pt_light_samples` of the rest** from a small power-weighted table of
the light rows, scaling each drawn row's radiance by `1 / (S * p)`. Every
built-in stage carries a light's colour linearly in both its reflection and its
energy budget, so the estimate is unbiased for the sum.

Three things to know if you touch it.

**The weight rides the radiance, not `vis`.** `_light_vis` is
`ti.static(shadows != 0)`-gated and compiles out entirely when shadows are off, so
a weight parked in the visibility vector would be dead-code-eliminated and every
shadowless path-traced render would be silently wrong. It rides `light_col`'s
channels 0-2 through `_SampledLightView`, a read-only view in `ArenaView`'s idiom
that rewrites `view[tl, slot, c]` into `inner[tl, rows[slot], c]` (times the
weight for `c < 3`). `shading_taichi.py` is not touched and the stage signature
does not move. The residual: a **user** stage that uses a light's direction
without multiplying by its colour sees an unweighted sum over the sampled rows.

**The mode is a `ti.template()` argument (`auth_sampled`), not a `nee_meta`
word,** and that is forced rather than chosen: the summing arm hands the pipeline
a row ordinal that may run *past* `vis_lights` (40 lights at the 16-slot cap), so
it cannot go through a per-thread slot map at all. Taichi specialises on template
arguments, so both arms still compile and run in one process — a `ti.static` gate
read off a setting would not.

**The authored table is its own, not the next-event entries.** Since §6a-ter a
`RectAreaLight` is two emissive triangles in the next-event table and its `K` cell
rows are withdrawn from it — but those rows are still what an authored material
lights from, so selecting from the next-event entries would lose the light
entirely (and would waste draws rejecting emissive meshes and the environment,
which do not light an authored surface at all). The host appends the authored
rows after the ambient tail of `nee_ref`, with a self-normalised CDF in the
matching span of `nee_cdf` — **two different bases**, because the ambient rows
have no CDF entries.

`SETTINGS.raytracing.experimental.pt_authored_light_sampling` /
`ALGAN_PT_AUTHORED_LIGHT_SAMPLING` is the switch, and it has three states:
`"off"` is the summing arm byte for byte, `"auto"` (the default) sums inside
`max_shadow_lights` and samples past it, `"always"` samples at any light count.
Three states rather than two because `_stage_manim`'s clamp into the display
range is a genuine non-linearity: at one sample of a large rig it clips where the
sum did not. `tests/unit_tests/test_path_tracer.py`'s `test_authored_sampling_*`
are the guards and roadmap §6a-bis is the record.

## The path tracer can distribute its error as blue noise — and ships not doing it

`_pt_key` hashes `(frame, pixel)`, so neighbouring pixels draw independent
sequences and the per-pixel error is **white** noise across the image — the
spectrum the eye and a denoiser's convolutional prior both handle worst.
`SETTINGS.raytracing.experimental.pt_blue_noise` / `ALGAN_PT_BLUE_NOISE`
replaces the per-pixel half of the seed with a shipped, annealed 64x64 tile of
sampler keys (`raytracing/data/blue_noise_tile_64.npy`, 8 KB, loaded by
`raytracing/blue_noise.py`, generated by `scripts/generate_blue_noise_tile.py`;
Heitz et al. 2019).

It is **off by default, on measurement**: +2 to +4% in denoised MSE and in
low-frequency error energy at 2/4/8 spp — positive in every arm, inside one
standard error over 24 seeds (`benchmarks/_pt_blue_noise_check.py`). The tile
is not the problem (1.3–1.6x less low-frequency energy at 1–2 samples in the
pairs it covers); the sharing is. Heitz's tiles are **per dimension**, and
this sampler derives every dimension pair from ONE per-pixel key, so one tile
serves them all and each gets a fraction. Roadmap §7 has the numbers and what
a per-dimension version would cost.

Three things to know if you touch it. The tile rides **`nee_meta`'s tail**
(`_NM_BN_BASE`; `_NM_BLUE_NOISE` is the switch word) rather than a new arena
entry or kernel argument, and `pt_generate` — which is not arena-packed — takes
`nee_meta` as an ordinary ndarray so both ends of the sampler read one table.
`pt_seed` and the frame enter as a **toroidal shift** of the lookup, never as a
rehash: the tile is optimised against the map from tile value to sample
sequence, so nothing per-render may enter that map (hence the fixed
`_PT_BN_SALT`), and a shift is the one transform that decorrelates without
destroying the optimisation. And the tile is a **permutation**, which is what
keeps the estimator unbiased — a fixed key is a quadrature rule, not an
estimator; only the randomness of the assignment makes it one.

Off is byte-identical: `tests/path_traced` renders md5-identical to the
pre-change tree, and `test_blue_noise_off_is_the_hashed_key` holds the
derivation to `pt_sampler_probe` per pixel with no tolerance.

## The render path's fixed ceilings are counted, not silent

`raytracing/truncation.py` counts surfaces per ray, shadowed lights, and dropped continuation rays (`sheet_layers`, the former 16-layer conflict-rank clamp, is retired and reads zero: the sheet compaction keeps every rank). Each warns **once per render job** at `WARNING` — these degrade the image, unlike the batch splits and pool retries that log at `PERF` because they are the memory model working — and the running totals ride on `RenderPlan.truncations`.

The counters are unconditional, so a zero is a reading rather than a missing instrument; keep them that way when adding a ceiling. The one documented exception is the deterministic shadow march's `max_surfaces_per_ray` cap (`raytrace_kernels_taichi._shadow_march_occluded`): counting it would thread a counter argument through both megakernels' shadow calls, so it is counted only under `ALGAN_TRACE_COUNTERS` (`shadow_march_capped`). The `truncation.py` docstring says so.

One non-ceiling statistic rides the same recorder because it wants the same three properties (render-job scope, rollback on the OOM chunk retry, a graft onto the frozen plan): `RenderPlan.path_samples_mean`, the samples per pixel the path tracer actually took. It is grafted by `attach_render_stats` rather than `attach_truncations`, it logs at `PERF` rather than `WARNING` — stopping a converged pixel is the sampler working, not a degraded image — and **zero means the path tracer did not run**.

## Float32 rounding that reaches the screen is estimated, and warned about once

Everything is float32 in world space (timeline rows, the projection's cast, the `fast_math` kernels; MPS has no float64), so there is no wider mode to suggest. `raytracing/float32_rounding.py` estimates, per visible control point or vertex, `eps * sqrt(K^2 across(p^2 + o^2) / z^2 + k0^2 across(s^2) + K^2 across(n^2))` output pixels (`K` the focal length in pixels, `z` the depth, `s` the screen point, `across` the part across the view); the last two terms are `_generate_ray`'s world-space screen point and eye subtraction, checked against a float32/float64 emulation of it in `test_float32_precision.py`. Rounding along the view moves nothing on screen, which is why an axis-aligned camera far out is exact and a turned one is not.

How it is wired, and what not to break:

- **Each projection records, the loop reads once per batch.** `record_projection` (triangles before shading, logical PN on the source patches before the dice, circuits before stroke expansion) leaves `_rt_float32_record` on the primitive — device tensors, no sync, never raises. `_get_frames_impl` reads a batch's records in one transfer **after the batch has rendered** (`_note_float32_rounding`, success path only). A CPU projection first bounds the error from the points' bounding box and skips the per-point pass when it cannot reach 0.5 px (`_may_reach`, ~2-3% of projection time on `text_and_media` instead of ~9%); a GPU one always runs it, since the bound would cost a sync.
- **Mobs are named through owner tables, not the object-id stamp.** `_note_primitive_owner` sets `_owner_mob` on every raw primitive taken from an actor (unconditionally — the object-id pass's `_source_mob_id` stays armed-only), `_attach_member_owners` gives each merged collection `_member_owners` / `_member_ends` (circuits per member for a circuit collection, `_obj_counts` units otherwise) and the batched circuit build gets one owner per circuit. They are unprefixed, so `slice_time_window` keeps them. A new place that builds or merges primitives must carry them, or the warning names "a Mob".
- **The scope is the render job, kept on the Scene.** `get_frames` opens a `Float32RoundingJob` as `_float32_rounding_job` unless one is open, and warns at the very end of its `finally` (a warnings filter may raise) for a render that completed. A camera-view pass copies the Scene's `__dict__`, so its nested `get_frames` finds the job and adds to it: one warning per render.
- `tests/fast` and `tests/full_renders` turn `Float32PrecisionWarning` into an error: ordinary scenes round at ~1e-4 px, and a warning there is a false alarm.

**Depth order is the job's second finding** (`depth_order_record`). A primary hit's depth is rounded at the eye's distance from the origin, so overlapping flat shapes trade places when their depths differ by less than `DEPTH_ORDER_SPACINGS` (4) float32 spacings of `max(eye, depth)`. Calibration: two squares riding a camera whose eye is 16,000 units out (`pull_back(camera, 10000)`) swapped across their whole overlap at gaps of 0 and 0.001 and held from 0.003; four spacings is 0.0076 there. At gap 0 they swapped with the eye 1000 units out too. The same squares fixed in the world held even when coplanar: every overlapping pixel's two depths came out bit-identical, a tie that goes to draw order alike every frame, while riding the camera a third came out a spacing apart, either way round. So exact ties are skipped; a gap that rounds to a spacing or two still counts, which errs on the safe side for geometry that does not ride the camera. How it is wired:

- **Below ~105 units it never runs.** There four spacings fit inside the sheet route's coplanar tie gap (half of `depth_tie_epsilon`; `raster_pipeline.coplanar_tie_step`), so such a pair ties and draw order decides it the same way every frame, and `depth_order_eye` returns `None`. With `coplanar_tie_gap` off the step is a whole bin and the threshold ~210 units, but under bins exactly coplanar shapes can straddle a bin edge frame by frame even at the default camera (see "Coplanar 2-D geometry draws in author order").
- **What counts as a pair.** Adjacent fragments of one pixel in the sorted stream, both circuits covering the whole pixel (touching glyphs share only antialiased edge pixels, where either order composites alike), both drawing something there (`circuit_shows`, per fragment: its fill part -- the border share in the ref's low 8 bits short of full -- on a filled circuit with a fill texel showing alpha or glow, or its border part on a circuit with a border width and a border texel showing; the inside of an outline with a transparent fill, or a Mob held at opacity 0 to fade in, hides nothing either side, and judged per circuit the outline in the backpropagation video's scene 19 error node raised pairs across its empty inside), drawn by different Mobs (a pack's strokes cross everywhere, coplanar, and show nothing for it), at depths that differ (an exact tie is draw order's). Owners come from `CIRCUIT_OWNER_PARTS`, which `_merge_scene` records per bezier primitive and `circuit_owner_ids` resolves only when the check runs. Triangles are not checked.
- **Records ride the batch, like the projection records.** `prepare_sparse_raster_coverage` scans before the opaque truncation (a layer behind an opaque one is what flickers through it) and returns a device record; `raytrace_render_wavefront` leaves it on `merged`; `render_batch_raytraced` keeps the chunks that rendered -- rolled back with the truncation counters on a split -- and `attach_depth_order` hangs them on the batch's first primitive, so a failed batch drops them with its primitives and a retry cannot count frames twice. `note_batch` reads them in the same per-batch transfer.
- Only the sheet route runs it: the classic wavefront (`hybrid_raster=False`) and the path tracer have no sorted stream. `test_depth_order_warning.py` holds the scan to a brute-force one under any chunking and covers the renders.

Under a camera with a parallel part (orthographic, or a switch in progress) the estimate divides by `z_eff` rather than the depth and separates the rays' own rounding by direction (`CameraRounding.direction_sq`): an orthographic camera near the origin rounds at ordinary scales and never warns, which is why it replaced the distant perspective camera `set_near_orthographic` used to build (5000 units out by default, 0.09-0.28 px at 720p-2160p when turned, against 1.8-5.6 px at its old 1e5).

## `samples_per_pixel` is the path tracer's ceiling, not its count

With `SETTINGS.raytracing.experimental.pt_error_target > 0` (0.02, the default) a path-traced pixel gets `pt_min_samples` (4) and then keeps drawing until it is finished. **Eligibility to stop is a property of the paths, not of the statistics**: `pt_shade` sets a sticky flag (`_PT_ACC_STOCH`) the first time a path takes a random decision — a lit crossing's next-event estimation, an authored crossing or a custom scatter, a lobe pick with more than the pass-through branch — `pt_reduce` counts the flagged samples per pixel into column 3 of `accum_odd`, and the host stops a pixel only when that count is zero *and* its even/odd half-sums agree. That gate is load-bearing, not a refinement: a half-buffer difference cannot tell a converged black pixel from one whose first samples all missed the light, and a purely statistical rule left 249 lit pixels of 9216 stuck at pure black on `tests/path_traced/scenes/lit_and_shadowed.py`. Four consequences for anyone editing `path_tracer.py`:

- **A new stochastic decision in `pt_shade` needs a `stoch = 1` beside it.** Adding one without the flag is not a performance bug, it is a wrong-pixel bug: adaptive sampling would freeze that pixel on however few samples it had.


- **Every wave runs over a pixel LIST**, not a contiguous tile span. `pt_generate` takes `pix_list`, `rs_pix` holds the GLOBAL flat cell, and traverse and shade take `ray_offset = 0`. The uniform arm passes the identity list, so there is one code path.
- **`tile_pixels` is the wave's active count**, which is what keeps `s_index = sample_base + r // tile_pixels` a contiguous Sobol prefix per pixel: every pixel alive in a wave has received the same number of samples.
- **`pt_error_target = 0` must stay byte-identical** — no half-sum buffer is allocated (so the memory model and the frame batching are unchanged) and no rescale runs. `ALGAN_PT_ERROR_TARGET=0 pytest -q tests/path_traced` is the guard, and it is the arm that must be green; at the shipped default those baselines differ on purpose (roadmap §2.1).

# Mobs and geometry

The Mob model, packing, and how geometry reaches the renderer. Read this before touching
`algan/mobs/`, `algan/animatable_base/`, or surface tessellation.

## Where the implementations live

- `../algan/animatable_base/animatable.py` — `Animatable`: Scene ownership, ids, timeline-backed attribute get/set,
  spawn/despawn, clone, animated functions, updaters.
- `../algan/animatable_base/mob.py` plus the `mob_*.py` mixins — `Mob`: 3D location/basis/color, spatial transforms,
  screen-relative layout, `become` morphing, and the shader/material API.
- `../algan/mobs/shapes_2d.py` and `../algan/mobs/text.py` (`Text`/`Tex`) — cubic bezier circuits, built on
  `../algan/mobs/bezier_circuit.py`.
- `../algan/mobs/shapes_3d.py` — triangle meshes via `Surface` (`../algan/mobs/surfaces/surface.py`).
- `../algan/mobs/three_d_models/` — `Model3D`, which imports .glb/.fbx.
- `ManimMob` wraps Manim mobjects.

## Animatable and Mob model

`Animatable` handles Scene ownership, ids, timeline-backed attributes, lifespans, spawn/despawn, cloning, animated functions, and updaters.

`Mob` adds geometry-independent 3D state and behavior, including location, basis, scale, color, opacity, glow, hierarchy propagation, movement/layout, morphing, and shader/material configuration.

Parent changes normally propagate to descendants through batched timeline row operations. The canonical hierarchy is `children`/`components`; `Group.mobs` is an alias of `children`. Keep hierarchy operations Scene-homogeneous and cycle-safe.

The hierarchy is a **graph read at record time**, not a tree read at playback time. There are no local transforms: `location`/`basis` are world-space rows, and a parent transform is a delta written into the descendant union's rows *when the animation is recorded* — `modify_attribute_and_record` stores the resolved `RowRanges` on the event, so re-parenting after the fact never rewrites an animation already recorded. A Mob may have several parents and accumulates all of their deltas; that is deliberate (overlapping `Group`s arranging the same member), not a bug to guard against. `tests/unit_tests/test_mob_reparenting.py` pins all of it.

Three consequences worth knowing before touching this area:

- **Any mutation of a `children` list owes a `bump_hierarchy_version()`.** `_descendants_cache`, `_attr_inds_cache` and `_subtree_spawn_cache` are all keyed on those counters, so a mutation without the bump does not error — it silently serves the pre-mutation descendant set, and the transform quietly skips the new member while `len()` says it is there. `Group`'s non-owning slice path had exactly that bug. Go through `_note_hierarchy_change()`, which passes the changed Mob to the bump: it is stamped (`_hierarchy_changed_at`), and a descendant list containing no stamped Mob is kept rather than rebuilt (`MobHierarchyMixin._cached_descendants`). A bare `bump_hierarchy_version()` still works but drops every list in the process. That, a `Group` mask of its members' location rows (`Group._member_box`, keyed on `AttributeTimeline.rows_version` and `_BOUNDARY_FLAG_VERSION`), and validating only the new children are what keep a loop of `group.add` linear; `tests/unit_tests/test_group_add.py` counts the work per add.
- **World-space rows are float32, so a basis change can only re-derive as much shape as they still carry.** `_apply_basis_change` maps every descendant into the pivot's frame and back out through the new basis. A Mob far from the origin and scaled to a sliver has offsets below the rounding of its own positions (the backprop video's bars, riding a camera 80 units out and drained to 1e-4 of their width, collapsed onto a line and refilled invisible). When a write leaves the rows that coarse (`_REST_SHAPE_LOSS`, judged by `_update_rest_shape`), the Mob remembers the local coordinates it used (`_rest_shape`, keyed on its location rows), and the next basis write passes them as the recorded `rest_local` kwarg; `_restore_rest_shape` takes them back only where the rows have lost them and nothing but rounding separates the two. Inside another recorded function's body the setter is re-run at replay, so the value rides on that application instead (`AnimationTimeline.keep_for_replay`). Separately, the setter's relative `change = inverse(my_basis) @ value` is computed in float64 when the float32 one would miss `value` by more than `_BASIS_CHANGE_TOLERANCE` (a very anisotropic basis), and a float64 change is applied in float64. Ordinary Mobs take neither path and compute bit-for-bit what they did; `test_parent_child_basis.py` pins both. A write that scales a Mob to *nothing* along an axis (a basis that no longer inverts, or a row at rounding size, `_degenerate_bases`) is the limit of that: there is no frame left to re-derive anything in. So the Mob remembers its basis, its subtree's local coordinates and the subtree's bases relative to it from just before (`_collapse`, keyed on its location and basis rows, single-row Mobs only), and while the basis stays degenerate a later absolute write -- `set_scale`, an assigned `scale_coefficient` or `basis` -- regrows from that memory (`_regrow_collapsed`: the basis lerps straight to the target, and the subtree rides it), with zero rows getting their old direction back in `scale_coefficient`'s setter (`_regrown_directions`). Rows something else wrote meanwhile take the ordinary result. A relative `scale(k)` of nothing stays nothing. `test_scale_to_zero.py` pins it.
- **Updaters do not get the record-time freeze.** The recorded-function replay path sets `_active_replay_event` so `replay_inds` hands back the stored rows; the updater loop in `set_state_to_times` does not, so every write inside an updater re-resolves its rows against the hierarchy as it stands at materialization. A hierarchy edit made while an updater is live therefore reaches backwards over frames that updater already covers. Documented and pinned, not endorsed — `AnimationTimeline.note_hierarchy_change` raises `HierarchyChangedDuringUpdaterWarning` at the authoring line that does it. The check is deliberately narrow: it fires only when the edited parent is in the updater's `recursive_dependency_mob_ids` (a Mob the updater addressed *as a subtree*, not merely one it depends on), never while an updater or a replayed function is running, and once per (updater, parent) pair. Widening any of those turns it into noise on every composite Mob.

### Packed mobs

One Mob can stand for many logical objects. Its animatable attributes carry one row per member, its components carry a block of rows per member, and `parent_batch_sizes` maps between the two. `Mob.__getitem__` slices that map to produce a **view** sharing the pack's id, rows and lifespan; `BatchedMobViewSequence` presents those views as a sequence.

Two ways in, differing only in when the packing happens. `from_batches` on a class that can build its geometry for many objects at once (`BezierCircuitCubic`, `Surface`) never constructs the per-member Mobs; `batch_mobs` packs Mobs that already exist. Both are built on `pack_animatable_rows` (the pack itself, one row per member) and `pack_member_rows` (a component, a block of rows per member) in `../algan/utils/mob_utils.py`, and both write through `_setattr_and_rebatch_without_record`, so they are valid only on fresh history.

Two invariants are easy to break and hard to see:

- A recursive write covers the whole subtree, so a value expressed per member must be distributed over each descendant's rows first (`Mob._distribute_over_packed_subtree`). Without it a packed Mob cannot be moved at all.
- The subtree is addressed in **buffer** order, not descendant order — `RowRanges.from_runs` sorts and coalesces the runs. A distribution built in descendant order still matches on row count and silently gives every member a neighbour's value.

Members share one lifespan, because they share one id. Staggered entrances go through opacity, which is what `Tex.write()` does.

A view costs the same however large its pack, and two rules keep it so. Each packed level caches its member offsets (`Mob._member_offsets`), keyed on the identity of its `parent_batch_sizes` tensor. A view also shares its source's tensor attributes instead of copying them (`Animatable.__deepcopy__`). Both rely on **nothing writing into a Mob's tensor attributes in place**: assign a new tensor instead. `test_a_view_costs_the_same_whatever_the_pack_size` counts a view's work at two pack sizes.

An Animatable's `set_<attr>` / `get_<attr>` accessors are built on first use, through `__getattr__` (`Animatable._generated_accessor`). They used to be a closure pair per attribute on every Mob and every view, which was most of a view's allocations. So **any `__getattr__` override on an Animatable must call `_generated_accessor` first**; otherwise it answers `set_color` itself, as the Manim-compatible Mobs would by handing it to their Manim object. `test_animatable_accessors.py` audits every override.

Renderable mobs implement `get_render_primitives()`. The primary geometry families consumed by the renderer are:

- flat triangle primitives;
- cubic Bezier circuit primitives.

Important mob implementations include:

- 2D shapes and text, represented primarily as cubic Bezier circuits;
- `Surface` and 3D shapes, represented as flat triangle meshes (curved surfaces are diced from logical PN patches per frame);
- `TriangleMesh` and `Model3D` for imported 3D assets;
- `PointCloudDot` and the Manim point-cloud mobs;
- Manim compatibility wrappers and conversion helpers.

A Bezier circuit is resolved against its own plane, so its control points are projected onto that plane when the geometry is built — the identity for a shape that is genuinely planar, a different shape for one that is not. `../algan/mobs/nonplanar_circuit.py` classifies every circuit once, in `BezierCircuitCubic.__init__`, per sub-path (so a packed circuit is judged on its members, not on their non-planar union): planar circuits are untouched and keep the analytic path; a non-planar **filled** one renders each closed sub-path as logical PN patches, the same primitive `Surface` produces; a non-planar **unfilled** one is split into near-straight runs, each its own circuit whose plane is turned to face the camera about the run's axis (which is what stops a 3-D path's stroke vanishing wherever its osculating plane goes edge-on). The plan is topology only — geometry is rebuilt from the live control points every batch, so animation and transforms follow — but the *decision* is fixed at construction, exactly as the circuit's plane is. `batch_mobs` clones its first member before packing the rest, so anything derived from geometry at construction must be redone in `_after_repack()`; `from_batches` needs no hook because the constructor already sees every member. `ALGAN_NONPLANAR_CIRCUITS=0` restores the flattening.

The point animations (`ApplyMatrix`, `ApplyPointwiseFunction`, `Homotopy`, `PhaseFlow` and what is built on them, all through `algan/animations/movement.py: _record_point_steps`) write control points directly, so they have to keep the circuit's plane with them: `algan/animations/carried_frames.py: CircuitFrame` fits the affine map from the starting points to each frame's and carries `location` and `basis` through it, in the same recorded event and with the circuit as its caller (`detach_history` remaps callers, not Mobs held in arguments). Forgetting this draws a tilted shape flattened onto the plane it left. The one exception to "the decision is fixed at construction" is here too: `let_bend` gives an UNFILLED circuit a `bent_stroke_plan` when an animation is about to bend it, with `only_where_bent` set. That plan is consulted per frame (`bent_frames`), so frames where the circuit is flat are drawn by the analytic path, bit for bit, and a mixed batch holds both primitives with opacity 0 in each other's frames; `_own_plane` turns the runs from the circuit's plane to face the camera as the bend grows, so a tilted stroke does not change width at once. It also cuts the cubics (`pieces`), because a whole `Line` is one. A filled circuit cannot switch, since patches are lit and lose the texture, and warns instead. Runs overlap at their joins, so a see-through bent stroke shows beads; so does any path built non-planar.

Shader/material setup that changes primitive layout or registers shader parameters must occur before spawning unless the implementation explicitly supports timeline-safe mutation. Use the Three.js-style material classes (`MeshBasicMaterial`, `MeshStandardMaterial`, `MeshPhysicalMaterial`, and related classes) rather than restoring removed ad-hoc reflectivity/roughness APIs.


`tests/unit_tests/test_nonplanar_circuits.py` is the guard for the circuit-planarity rules above.

**A circuit's topology must not depend on its size.** A HUD riding a distant camera is text shrunk ~1/100 and parked a unit from the eye, so its cubics are 1e-4 world units long and still several pixels on screen. The two topology tolerances -- a cubic is a point (dropped by `RayTracedBezierCircuitPrimitive._sample_circuit_edges`) when its control legs' squares sum below 1e-9, and a gap between cubics is a sub-path jump (the mob's `next_segment_inds`, the renderer's border visibility, `nonplanar_circuit.subpath_bounds`, all through `rendering/raytracing/utils._cubics_disconnected`) above 1e-5 -- are world units for a circuit at least `CIRCUIT_REFERENCE_SIZE` (0.1) across and scale down with a smaller one. As fixed sizes they dropped a HUD's real cubics, and each gap flipped the even-odd parity into a one-pixel dashed streak. They are relative to the CIRCUIT, not to each cubic, on purpose: a partial draw (`Create`, `Write`, `ShowPassingFlash`, `AnimatedBoundary`) collapses the cubics outside its window onto their end points and leaves the one at the window's edge rounding-small, and those must stay points -- kept, a sliver of a stroke draws a stroke-wide dot (judged per cubic or per edge, they were kept, and `tests/full_renders` showed the dots). A point cubic's edges are dropped except the closure chord it carries when it ends an open sub-path, without which a partial draw's fill parity was open (a spike above a half-written glyph; `AnimatedBoundary`'s stroke drawn outside its square). Polylines are evaluated in world space as before; evaluating them about each circuit's centre helps a HUD far from the origin but re-rounds antialiased pixels everywhere (single pixels up to ~40 levels in `complex_hierarchy_become`). `test_bezier_curve_sampling.py` (any-size flattening, partial draws, the closure chord) and `test_hud_near_camera.py` are the guards. Not yet scale-free: a tenth of a unit from the eye a HUD's antialiased edges still differ from its far twin's by up to ~40 levels (sub-pixel), partly through the coplanar tie bins (`depth_tie_epsilon`, an absolute 1e-4 world units, which slide a circuit `bins * 1e-4` along its eye ray). And a HUD a thousand units from the origin is limited first by the float32 world positions the timeline stores (~1e-4 apart there, a pixel at a unit from the eye), then by the kernels' world-space ray arithmetic. Rewriting `ro + t * rd - center` as `(ro - center) + t * rd` in `_bez_pixel_hit` changed no pixel (Taichi compiles with `fast_math`, which may reassociate it), so camera-relative rendering would have to rebase the uploaded geometry on the host. The render now estimates that rounding per visible point and warns with `Float32PrecisionWarning` from half a pixel (`rendering.md`, "Float32 rounding that reaches the screen").

`TracedPath` is a native Mob whose geometry comes from historical timeline
samples rather than fixed control-point rows. It emits ordinary unfilled Bezier
segments with per-segment camera-facing planes, retaining 3-D positions. Its
primitive topology can vary between materialization windows, and it must stay
out of the fixed-control-point circuit packing path. Its per-frame memory estimate
prices the maximum authored trail length (or the dissipation window), including
sampling and primitive-preparation scratch.

## Logical PN patches and dicing

Curved surfaces reach the renderer as *logical PN* patches diced to flat triangles per frame (`algan/rendering/logical_pn.py`); no curved-patch primitive exists in the renderer.

A patch's dice is **per direction** — `2 ** level` rows fanning from one corner, each cut into at most `2 ** across` columns — so a direction the surface is flat along (a cylinder's length) costs one cell however finely the curved direction is cut. Equal levels are the uniform grid exactly.

Both the construction grid (`geometry_tolerance`, per axis) and the render dice (per patch per frame) are chosen by measurement, and the render criteria stop at the logical surface's own accuracy rather than resolving the PN patch's error. The dice budget is `render_tolerance_pixels` (default 0.5 on a Surface), an absolute pixel count at `logical_pn.TOLERANCE_REFERENCE_HEIGHT` (1000 px) and scaled down in proportion on shorter frames. It replaced a pair -- a fraction of frame height plus a pixel cap -- whose `min` this reproduces exactly for both configurations the pair was used with.

## A flat cap's rim is sized at construction, because nothing downstream can refine it

A `Cylinder`'s end discs and a `Cone`'s base are `_CapDisc`s whose vertex normals are one constant, so the PN patch and its PN edge curves *are* the flat triangle and its straight chords. Every render-time criterion measures a diced triangle against the patch's **own** cubic, so all of them return zero at level 0 and whatever polygon the rim was built as is the polygon that ships.

A body's ring count is only adequate because the body's PN patches curve back onto the true surface; a cap inherited that count without inheriting the credit that justified it, which is how a `Cylinder(radius=0.45)` cap rendered as a 14-gon 22.6x outside `geometry_tolerance` while the tube beside it stayed round. The disc now grows its rim in whole multiples of the body's ring until the chord polygon meets that tolerance — whole multiples so every one of the body's ring vertices stays a rim vertex.

`tests/unit_tests/test_cap_disc_rim.py` is the guard, `benchmarks/_cap_rim_probe.py` renders it.

Index a pack (`pack[3]`) for a view sharing the pack's rows and lifespan; members therefore cannot spawn or despawn
independently. `Text` packs its glyphs this way and a point cloud packs its dots.

A view of **several** members (`pack[2:5]`) scales and turns as one block, about the middle of its members' pivots, the
way a Group of them would (`_apply_basis_change`, `_selects_several_members`). The whole pack and a one-member view keep
the per-member pivot. `text[i:j]` and `get_segment` are Groups over such a view; a Group's pivot is a row only its own
transforms move, so these follow their glyphs instead (`Group._follow_members_from_here`): the pivot is remembered in the
members' frame and put back there, in `Off()`, on every authoring read. `tests/unit_tests/test_text_selections.py` pins
both.

## The z convention, and the one rule that follows from it

`OUTWARD` is **+z** — out of the screen, towards the viewer — matching Manim, Three.js and
glTF. `(RIGHT, UP, OUTWARD)` is therefore right-handed, and `rotate(90, OUTWARD)` turns
anti-clockwise on screen. `DEFAULT_BASIS` is `(RIGHT, UP, OUTWARD)` — the identity, and
right-handed: a Mob's *forward* axis is the way it **faces**, so a new Mob faces the viewer,
the way a glTF or Three.js model's front faces +z. A **camera**'s forward axis is the way it
*looks*, so it is the one thing built the other way round, at `(RIGHT, UP, INWARD)`
(`camera.py: _CAMERA_BASIS`) — which is what puts its screen between it and the origin.

The pair matters to more than `get_forward_direction()`: geometry built from a Mob's own
basis rows is built in a right-handed frame, and every such expression sweeps its
cross-section from **minus** the forward row (`Cylinder.coord_function` and both
`_cap_ring_offsets`), because the near side is where the forward axis points now. Get that
sign wrong and the (u, v) handedness of every surface of revolution reverses, taking its
vertex normals and its winding with it.

Everything else follows from one fact: **a cross product is a pseudovector.** Mirror a scene
in z and every ordinary vector mirrors with it, but `cross(a, b)` comes out *negated* as well
as mirrored. So each site that derives a direction from a cross product carries an explicit
sign, and each one is commented where it sits:

| Site | What it derives |
| :--- | :--- |
| `surface.py: compute_grid_vertex_normals` | grid vertex normals — returns `+cross`, not `-cross` |
| `bezier_circuit.py: _circuit_location_and_basis` | a 2-D shape's plane normal — `-cross(row 0, row 1)`, so the face it presents is OUTWARD |
| `shapes_3d.py: Cylinder._move_between_points` | `forward = right x up`, the right-handed frame every Mob is built with |
| `neural_net.py` (batched idle) | the same frame again, batched — the two must agree, and `test_neural_net_idle.py` is what says so |
| `shapes_3d.py: _CapDisc._sweep_faces` | which way a cap's fan winds to face `direction` |
| `geometry.py: get_rotation_around_axis` | returns the **transpose** of Rodrigues, because every call site applies it to row vectors |
| `geometry.py: get_rotation_between_3d_vectors` | pairs with that: `+cross(v1, v2)`, unnegated |
| `geometry.py: get_orthonormal_vector` | seeds from `RIGHT, UP, INWARD`, not the raw identity rows |

Anything that writes **world-space z as a literal** carries the convention too, and the
built-in shapes are where that lives: `Sphere`/`Cone`/`Torus`'s `coord_function` (a surface's
grid is world space — it is never mapped through the Mob's basis), and the vertex tables of
`Prism`, `Tetrahedron`, `Octahedron`, `Icosahedron` and `Dodecahedron`. `Cylinder` writes no z
literal because it builds from `basis_rows` — it carries the convention in the sign of its
forward row instead, as above.

A polygon is triangulated as a fan from `face[0]`, so re-winding a face must hold its first
vertex in place — that is `_rewound`, and it is why the tables can be written outward-wound
without moving a single triangle. `ConvexHull3D` sorts Qhull's simplices into a canonical
order for the same reason: the order the hull comes back in is a function of the input
coordinates, and it reaches the renderer as triangle order.

`TriangleMesh`'s grid needs no basis of its own: its corner positions are already baked into
world space by the loader, so its basis is the transform applied from there on, and that
starts as none — which `DEFAULT_BASIS`, being the identity, already is. Authored normals are
rotated by it while the positions are not, so a basis that was a rotation (or a mirror) would
light baked geometry by normals turned away from it. That is the shape of the bug the
`(RIGHT, UP, INWARD)` default caused here, and it is why an imported glTF model needs no
adjusting: its front faces +z, and so does a Mob's.

### A shape is anchored at its centroid, not at the middle of its box

`location` is what a Mob turns and scales about, so a shape has to be anchored at the point it
balances on. `_circuit_frames` gets that from `_circuit_centroids`: the centroid of the region
the circuit encloses, by shoelace sums over a polyline sampled from the curves (32 samples a
segment, float64 so a symmetric shape comes back at its exact centre). Sub-loops carry their
own signed area, so a hole subtracts itself and an `Annulus` lands dead centre. A path that
encloses no area — a straight `Line`, any open stroke — has no area centroid and falls back to
the centroid of the path itself, weighted by arc length, which is why the closing chord an open
path would need for a *fill* is marked in `wraps` and left out of that sum.

"Encloses no area" is judged against **float32 rounding**, not zero: a `Line`'s interior control
points are off the line by an ulp of their coordinates, so the shoelace sum over them is a
sliver of noise proportional to the circuit's diagonal times the size of its coordinates.
`_DEGENERATE_AREA_FRACTION` (1e-5) scales that product. It used to be 1e-9 of the diagonal
squared, below the noise, and most lines "enclosed area": the centroid divided noise by it, so
72 of the 90 synapses of the backprop video's network were anchored off their own middle (one
by 91% of its length), a `Line`'s row 0 could point at its end rather than its start, and
because a circuit's anchor is one of the points `get_bounding_box` spans, `fit_to_screen`
shrank a whole network ~1.6% below its rectangle. The same anchors had also mis-mapped every
synapse's texel ramp, which is laid out about the anchor along row 0.

The box's midpoint is what `get_center` reports, and the two differ for anything that is not
point-symmetric: a `Triangle`'s box centre sits a quarter of a unit above its centroid. Anchor
a shape there and a spin makes it orbit a point above itself, which reads as the shape drifting
upward — the bug this replaced, most visible with an updater spinning a `Triangle` while it
moves left and right.

Two things follow from the anchor and move with it, so a change here is never invisible:
row 0's length is the distance from the anchor to the furthest control point (hence
`scale_coefficient`, hence `Circle.radius`), and the texture grid is laid out about the anchor
along those rows, which is what orders a `wave_color` across a `Text`.

The flat-sided solids get the same treatment one level up: `Polyhedron` takes its vertices in
world coordinates, so nothing about them says where the solid *is*, and left to the `Mob`
default its anchor stayed at the **world origin** — a user-built solid turned about the origin
from wherever it sat. It now defaults to the middle of its own vertices. The curved solids are
not in this: a `Surface` builds its grid *relative to* `location`, so that anchor is the
construction origin the author placed, and every built-in one is already centred on it.

### A 2-D circuit's frame, and what its sign drags with it

A circuit derives its own frame from its control points, so the flip could not reach it: its
points do not move when the world mirrors in z (they are in the xy plane), and
`cross(row 0, row 1)` follows the order they were authored in. Measured across the flip the
NUMBER never moved — `Square`, `Circle` and `Triangle` carried `(0, 0, -1)` before it and
after — but what that vector is *called* did, from `OUTWARD` to `INWARD`, which left a flat
shape stating that it faced away from the camera it was drawn in front of. The cross is
therefore **negated** (and the synthesized branch, for a collinear path, turns the other way
round to agree), so every 2-D shape now presents `OUTWARD` like every other Mob.

That negation fixed the three shapes it was measured on, but the sign still came from *which*
two control points won the frame's tie-breaks (furthest from the centre, then furthest from
that axis), and for everything else that is arbitrary: about half of all glyphs faced `INWARD`,
and a translation of a few ulps flipped some of them. The sign is now the plane's own
(`_face_outward`): the normal points along +z unless the plane is edge-on to it, then +y, then
+x, each decided only past `_FACING_TOLERANCE`. The plane itself is the loops' Newell normal
when the circuit encloses area, and the extremal pair's otherwise; every choice among equally
distant control points is made within `_TIE_TOLERANCE` (1e-5, a hundred times float32 rounding)
with the lowest index winning. Rounding can no longer turn a frame round
(`tests/unit_tests/test_circuit_frames.py`). Re-signing the glyphs that had faced `INWARD`
re-rounds a few antialiased edge pixels (the analytic-AA frame note below); the fast baseline
was regenerated for it (at most four pixels a frame, all on glyph edges).

`_circuit_frames` frames many circuits in one NumPy pass (every glyph of a `Text` at once, six
times faster than one by one) and still gives each exactly the bits it gets alone, which the
pack contract below requires: every operation is an elementwise IEEE `+ - * / sqrt` or an exact
min/max, and every sum is a pairwise halving over the circuit's own zero-padded row
(`_halving_sum`), never a library reduction whose order moves with the array's shape.

Row 1 comes with it — it is `cross(row 2, row 0)`, and the frame stays right-handed — so an
upright shape's own up is now `UP` rather than `DOWN`. Three things read that row, and all
three had to be looked at:

* **`wave_color`** defaults its direction to the Mob's own up, so a default wave on a 2-D
  shape now runs bottom to top, which is what its docstring always claimed.
* **`set_color_by_image`** flips the picture's rows, exactly as `mesh.image_to_texture_map`
  does for a surface and for the same reason: `v` runs UP the frame while an image's rows run
  down it. The contract is the picture's top-left corner at the frame's top left — asserted in
  world coordinates now (`test_circuit_texture_grid.py`), because the old index-only assertion
  could not see the picture turn over.
* **The texture grid's texel positions.** A single-sample axis used to put its one texel at
  the **-1 end** of the span, so flipping the row moved it from the frame's top-left corner to
  its bottom-left. Nothing samples it for colour (one texel is one flat colour), but
  `wave_color` reads each part's position from it, so every glyph's lag in a text fade moved a
  fraction of a wave — the whole pixel cost of the re-signing, and why those baselines were
  regenerated. A lone sample now sits at the **centre** of its span, which is where
  `get_base_grid` already reported it in `(u, v)` (`0.5`): the position no longer depends on
  the sign of the rows it is laid out along, and a shape with one texel is ordered by where it
  actually is rather than by a corner of its frame. Three places lay those texels out —
  construction, `from_batches` (a pack must land on exactly the points its members would have)
  and the refinement a wave runs — and they share `_texture_grid_offsets`, which is where the
  rule lives. Changing one of them alone desyncs a packed `Text` from an unpacked one.

The **analytic-AA plane frame** (`primitives.py`) is *not* one of the three: it is an
arbitrary orthonormal pair spanning the plane, and it is now derived helper-first so that its
handedness does not track the normal's sign. Deriving it from the normal meant re-signing that
normal re-rounded scattered antialiased pixels on every circuit and every glyph (measured at
up to 58 channel values) for no visible gain.

### One rule for winding, and what settling it cost

`cross(v1-v0, v2-v0)` points **out** of the solid on every triangle Algan builds, a
polyhedron's and a surface's alike. A polyhedron gets there through
`orient_faces_outward`'s signed-volume test; a grid gets there from the vertex order in
`get_grid_to_triangle_indices`. So `+cross` is the outward normal anywhere, which is what
`_flat_corner_normals` (mesh.py, morph_conversions.py) and the degenerate-vertex-normal
fallback in `_triangle_normal` both already assumed — neither carries a sign of its own.

It was not always one rule. Finishing the z flip (748c8e7) left the grid on its old index
order, read then as a *screen-space* contract — the renderer's backface bit is the projected
winding — which put a grid triangle's outward normal at `-cross` while a polyhedron's stayed
`+cross`. `test_normal_orientation.py::test_revolved_solid_normals_face_outward` is the test
that asserts otherwise, and it failed on 24 revolved cases for as long as that held.

The deferral was on cost, not doubt: reversing the grid triangulation was measured to move
three pixel baselines. Re-measured at `3d6d812` against CPU baselines regenerated on the same
machine in the same session — so staleness could not be mistaken for movement — it moves
five: `materials_and_lighting` 190, `solids_and_camera` 163, `complex_hierarchy_become` 93,
`text_and_media` 84, `shapes_and_timeline` 66, with `manim_compat_and_plots` byte-identical
and `tests/fast` unaffected.

**Those numbers are not a regression, and the word was wrong.** Rendered side by side at each
scene's worst frame, the two are indistinguishable: all twelve material spheres shade
identically, every solid keeps its silhouette, nothing is lit from the wrong side and no face
is culled that should not be. What moves is scattered single pixels — antialiasing and
texture sampling re-rounding when vertex order changes, the same effect the analytic-AA plane
frame section above describes. A large max-channel number over a handful of pixels is what
this suite reports for a sampling shift; it is not a measure of how wrong a frame looks.

Two other things that measurement settled. The reversal alone turns all 38 tests in that file
green, so the winding is the whole of what its revolved arm asserts. And the revolved solids'
**vertex** normals were already outward throughout — `dot = +1.000` on `Cylinder`, `Sphere`,
`Cone` and `Torus`, every corner lit — so nothing was ever mis-shaded, and the exposure was
only ever the fallback.

The cost that remains is bookkeeping: the pixels move on **every** device, so the CUDA and CPU
baseline sets both have to be regenerated, and a CPU-only machine can do half of it.

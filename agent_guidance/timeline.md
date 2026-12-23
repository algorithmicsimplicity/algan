# Timeline and animation

How recorded animation is stored, replayed and materialized. Read this before touching
`algan/animation_timeline/` or anything that records or materializes state.

## Animation and timeline architecture

The animation implementation lives under `../algan/animation_timeline` and the animatable/mob base implementation lives under `../algan/animatable_base`.

Each Scene's `TimelineManager` owns all recorded animation data for mobs in that Scene:

- one `AttributeTimeline` per animatable attribute;
- shared attribute buffers keyed by mob id and row ranges;
- timestamped attribute edit records;
- recorded animated-function applications;
- updater events and their dependency traces;
- mob lifespans represented as `[spawn, despawn)` intervals;
- materialization and replay state for a requested frame-time batch.

Mobs do not carry independent per-attribute animation histories. Their getters and setters read and write rows in their Scene's timeline.

### The function timeline

Alongside the attribute timelines, the `TimelineManager` holds `FunctionApplicationEvent`s recorded by the
`@animated_function` decorator, and `UpdaterEvent`s from `Mob.add_updater`.

### Animation contexts

`AnimationManager` owns the active context tree for one Scene. The main contexts are:

- `Seq`: sequential child animations;
- `Sync`: simultaneous child animations;
- `Lag(ratio)`: partially overlapping child animations;
- `Off`: instantaneous/non-animated changes;
- `Audio` and `Speech`: timing contexts that also register Scene-owned audio effects.

Mob methods decorated with `@animated_function` bind their Scene's `AnimationManager` automatically.

The context classes live in `../algan/animation_timeline/animation_contexts.py`. `AnimationContext`s nest and inherit
unset parameters, and `runtime` rescales all child timestamps retroactively on `__exit__`.

**CRITICAL:** only `__exit__` syncs a context's rescaled timestamps, so events recorded against the top-level context
all evaluate to time 0. The `animated_function` wrapper enters a child context automatically; anything recording events
manually must wrap itself, e.g.:

```python
with Off(record_funcs=False) as context:
    ...
```

Timestamps are lazy because parent contexts can rescale child timing on exit. Treat an event's final start/end as unresolved until the relevant context tree has closed.

### Motion trails

`TracedPath` registers weakly with its owning timeline. Before a requested state
window, `_prepare_traced_paths` materializes the history needed by each active
trail, evaluates its point callable, and stores only the sampled point window.
It then materializes the originally requested times normally. Samples use a
spawn-anchored fixed grid plus exact window endpoints; never append points as
frames happen to render. This is what keeps seeks and different batches equal.
Historical evaluation must not recursively prepare trails. Updater-removal
write capture must bypass it, or historical writes contaminate the updater's
single removal-boundary state. `clear_buffers` releases the sampled geometry.
Sampling callables and source updaters cannot read another trail's boundary.
History sampling splits batches at `detach_history` clone boundaries. After
replaying a batch, it temporarily presents those clones' dictionaries through
the original Mob references only while evaluating the pure point callable,
then restores every dictionary in `finally`. This supports bound methods,
closures and child navigation without copying or rewriting user functions.
Never run updater replay while those temporary views are installed.

An updater holds Mobs the same ways, so `_replay_updater` installs the views
(`_presenting_history`) around each call, for the clones its frames' signature
names; its caller and arguments come from `invocation_for_signature` as before.
`become` adds one more kind of history: the Mob it returns is registered as the
successor of the one it replaced (`register_updater_successor`), so in the frames
before the morph a rebound variable (`dot = dot.become(...)`) or a Group slot
reads the predecessor. The two can differ in class and parts, so the class is
swapped with the attributes and the descendant lists that contain the Mob are
dropped on the way in and out. An updater *on* the replaced Mob does not move to
the replacement: `MobMorphMixin._leave_updaters_behind` removes it, which records
the state it left for the morph to start from, and warns.
`test_updaters_across_morphs.py` guards all of this.

Overlapping edits to the same timeline rows are replayed in execution order using resolved replay windows. Do not simplify this to ordinary independent interpolation without preserving same-row overlap behavior.

### Attribute storage and materialization

One `AttributeTimeline` exists per animatable attribute (location, basis, color, opacity, ...): a shared `[1, N, W]` buffer of every mob's current values (each mob owns rows, keyed by its `id` in `mob_id_to_inds`) plus the log of timestamped edits to those rows (`EditRecord`: rows, pre-modification values, end time).

`set_state_to_times(times)` materializes all buffers at the requested frame times in one batched pass per attribute (the default `_query_row_states`/Torch query path uses `torch.searchsorted` on
per-row composite keys on the animation device; disabling `torchquery` selects
the comparison materializer, so this is not a claim that no Taichi arm exists), then re-executes recorded function applications with per-frame interpolated arguments, then applies updaters.

Edits of the same rows may overlap in time. `_resolve_replay_windows` extends each edit's effective end over the replay windows of earlier-executed edits that overlap it (transitively, unified per function application); the base state at time t is the pre-value of a row's earliest-executed edit still unfinished at t; and functions replay through their extended window (held at final parameters past their own end), so overlapping and same-end edits rematerialize in execution order.

An edit recorded outside any function (an `Off()` assignment: `event` is None) has no function to re-execute. When its window is extended -- it landed inside an earlier-executed animation still running on its rows -- the resolver stores the values it wrote (`EditRecord.replay_value`: the next edit's pre-values per row, or the authoring state) and replay writes them back from the edit's own end, interleaved with the functions by execution order (`FunctionApplicationEvent.seq` counts the edits made before the call). This is override semantics: an instant write holds what it wrote. Before it, the earlier animation's replay overwrote the write until it ended -- glyphs hidden mid-entrance faded in and vanished afterwards. `test_timeline_overlap.py` pins it, including the cost: an instant *shift* during a still-running move holds the move's end plus the shift, because that is what it wrote.

`remove_updater` records the state the updater left as such an instant write, so recorded after an animation of the same rows that starts with it (`mob.move(UP)` then `mob.remove_updater(i)` in one `Sync`) it would cancel that animation. `AnimationTimeline.record_updater_removal` instead inserts the write into execution order just before those animations (a fractional `seq`, and at the matching position in the attribute's `edits`), makes it their pre-values, and re-runs them at their final parameters to rebuild the authoring state. It only does that when every edit recorded on the rows since then belongs to a function starting at the removal that writes each row once; otherwise the write goes after everything and `remove_updater` warns. The re-run keeps the recorded arguments, except that an assignment (`move_to`, `set_location`, `mob.location = X`, `set`) carries its target on the event (`FunctionApplicationEvent.absolute_target`, set by `Mob._note_absolute_target`) and has its change worked out again from the state the updater left, so it ends where the line said. Writes whose value was derived from the stale state (`move`, a rotation about a point, `set_x`) opt out with `Mob._writing_a_displacement` and keep the recorded change; an arc `move_to` is not re-aimed. `test_updater_removal.py` pins both.

That state is evaluated when the line runs, but inside a block still open the removal's time is not final: `Seq(runtime=)`, `Audio`, `Speech` and `equalize_runtimes` rescale it on exit. Captured too early, the hold disagreed with the last updater frame and the Mob jumped. So `remove_updater` inside a block also starts a log (`AnimationTimeline.unsettled_removals`, `animation_timeline/updater_settlement.py`), and `AnimationContext.__exit__` settles it whenever a block rescaled what is in it (`_settle_updater_removals`): the recording is rewound to the first removal of that block, each updater is captured again at the time it now ends, and what was recorded since is played forward again. Edits on rows that did not change are reinstated bit for bit; calls on rows that did are re-run from the corrected state. The log is dropped at the outermost exit, and none of this runs, or costs anything, without such a removal. What to know when adding to the authoring surface:

- A method that reads where a Mob is and hands a setter the state to reach (`set_x`, `move_next_to`, `scale`, `look_at`) records only a change, so it has to say how it worked that state out: wrap the write in `Mob._aiming(work_out, *mobs_it_reads)`, or call `Mob._note_aim` for another argument of a recorded call. Without it the Mob still does not jump, but ends where the stale state sent it.
- Rows written with no edit are invisible to the replay of the log. `_setattr_and_rebatch_without_record` logs them itself and takes `based_on` when the value came from another Mob's state, or from none; a new Mob built from another's current state needs `UnsettledRemovals.note_laid_out` (`Group`'s pivot, `become`'s PN soup).
- A Mob detached from its history after the removal (`become`, `wave_color`) has other rows and maybe other parts. The capture runs the updater on the first history clone made since (`AnimationTimeline.replaying_mobs_as_of`), which kept the rows of that moment.
- A value the script itself reads inside the block stays as read. That cannot be corrected, and the `remove_updater` docstring says so. The same goes for choices made in Python: the sizes a layout read, which part `become` pairs with which.

`test_updater_removal.py` compares each kind of follow-up in a rescaled block with the same timing written out by hand.

A replayed function must address the same Mobs every time it runs. One that reads a mutable object the script changes later (a record holding "the current label") writes, at render time, to whatever it holds then; its recorded rows get nothing. Rows are matched by Mob id, so this cannot be repaired row-wise. `note_unrecorded_replay_write` warns once per function (`DivergentReplayWarning`) when a replay writes a Mob made after the call was recorded (`FunctionApplicationEvent.mob_id_bound`), excluding history clones and morph stand-ins (`_pass_identity`) and replay-born Mobs, which take over recorded rows by design.

### Segment windows (TEXTURE_TIME_LERP)

Attributes opted in via `enable_segment_windows` (only `Surface.color_texture`'s setter does) can skip dense materialization: `_describe_segment_windows` runs before the per-attribute rematerialization and, where its conservative gate proves the window's only writers are plain recorded assignments (`Mob._apply_change`, marked `_algan_replay_is_plain_lerp`; non-overlapping replay windows; no active updater depending on the mob; `active_mob_ids` known), describes one mob's rows as a `SegmentWindow` — K endpoint states off the edit log plus per-frame `(i0, i1, w)` whose weights are **bit-identical** to the dense replay's rate-function evaluation (same tensors, same shapes). The described rows are **excluded** from `rematerialize_state_at_times` (readers see zeros, writes drop — nothing reads them: the primitive build consults `segment_window_for` instead of `_color_texture_uncopied`), and the claimed events' replay is skipped. Three invariants to preserve when touching this:

- The gate is the whole safety argument. Every condition it checks maps to a way the dense path could diverge (overlap → replay chains, updaters → mid-window overwrites, custom functions → unknowable working sets). Loosen nothing without a failing case in `tests/unit_tests/test_texture_time_lerp.py`.
- An updater discovering the mob mid-window (a time-dependent branch, the one reader the gate cannot see coming) goes through `trace_updater_mob_access`, which rematerializes the described rows densely from `SegmentWindow.evaluate()` and drops the description. Do not remove that escape hatch.
- `EditRecord.authored_target` (stamped by the texture setter) is the interpolation TARGET only — the stored state `pre + change` is an ulp off the authored map, and constant frames must keep reading the stored state bit-for-bit; the authored value exists so u8 provenance survives on the endpoint stack.

### Lifespans

Every mob has a `Lifespan` — a `[spawn, despawn)` interval exposed as `Animatable.lifespan` and queried via `is_spawned()` / `is_despawned()`. Sub-mobs created by indexing (`mob[i]`) share their source's id and therefore its rows and lifespan; clones get a new id. Opacity is zeroed outside a mob's lifespan during materialization.

Both bounds are `TimelineEvent`s stamped *inside* the `Sync` that records the entrance or exit, so `lifespan.start.span` is the entrance's window and `lifespan.end.span.start` is where the exit begins. `Animatable.despawn` relies on that to raise `NeverVisibleMobWarning` (an animated entrance whose exit starts no later than it does — `spawn()` and `despawn()` side by side in one `Sync`); it evaluates once the outermost open context exits, via `add_exit_callback`, because only then are the spans rescaled. Moving where spawn/despawn stamp a lifespan silences or misfires it; `test_lifecycle.py` guards it.

Spawning a selection of a previously unspawned pack starts that shared lifespan,
but reveals only the selected opacity rows. `_pending_packed_spawns` retains the
remaining members' opacity targets; spawning another selection or the whole pack
records their reveals on the same rows. Merely indexing must never spawn a view.
This is opacity-based visibility, not independent lifespans for packed members.
When a custom `on_create` owns the subtree, preparation only hides unselected
rows; the hook keeps control of the entrance and the ordinary spawn walk starts
the lifespan. Adding an automatic fade there would animate the same rows twice
(for example, the decimal point selected from a `DecimalNumber`'s placeholder).

### Replaying one frame at a time

`TimelineManager.replay_frame_by_frame` (off by default; the render loop sets it
around a still batch's `set_state_to_times`) makes `_replay_state_to_times_inner`
call every recorded function and updater once per active frame instead of once
over all of them (`_replay_frame_groups`), and a segment window's easing per
frame to match. A frame's replayed state is then bit for bit what materializing
that frame alone gives. Batched replay computes the same values, but not the
same bits: a basis change spreads over a subtree through an einsum whose GEMM
rounds differently for a different number of frames (at 16k rows on a test
CPU, not at 8k), and an easing's transcendentals round differently in a vectorized loop.
Video batches tolerate that; stills sharing a render batch must not
(`agent_guidance/api_settings.md`, "Batched screenshots").
`test_batched_stills.py::test_a_still_batch_replays_each_frame_as_it_would_alone`
is the guard.

One updater can also be replayed a frame at a time on its own:
`UpdaterEvent.one_frame_at_a_time`, set by
`replay_running_updater_one_frame_at_a_time()` from inside the updater. The
compat `ValueTracker`/`ComplexValueTracker` set it from `get_value()`, because
Manim code uses that value as a Python number (`math.sin`, f-strings, `if`),
which a batched call can only give the batch's first frame. The flag is set
during the updater's authoring-time application, so every replay of it is per
frame; only an updater that first reads a tracker during a render is batched
(and handed a per-frame tensor) for that one batch. Other updaters and the
recorded functions stay batched. `test_manim_compat_updaters.py` guards it.

An updater that builds a Mob while a batch is replayed is switched too
(`add_mob_attr` -> `replay_running_call_one_frame_at_a_time`): a
replay-born Mob has no frame axis, so built from per-frame values it held the
batch's last frame everywhere, and `become` into it failed. The flag is not set
at authoring, where compat edits and `put_start_and_end_on` build temporaries
their replay paths do not. If the batched call has written nothing yet
(`AttributeTimeline.write_count` unchanged since `_replay_updater` began it),
`_ReplayUpdaterOneFrameAtATime` abandons it and the loop reruns that group per
frame; after a write it finishes batched, since rerunning would apply a
relative write (`move`, `rotate`) twice. Handing Manim a position or a number
switches it as well (`_one_frame_for_manim` in `manim_compat.py`), since Manim's
geometry has no frame axis: `Arrow(a.location, b.location)` built from a batch
failed in NumPy. There the flag *is* set at authoring (`_note_values_for_manim`),
for the calls that also reach Manim during a replay. A Mob that existed before
the render cannot gain parts or change kind in one (`refuse_new_parts` raises,
`_record_dissolve` warns): the batch's list of what to draw is made before its
updaters run. It can lose them. `test_updater_mob_creation.py` guards
both, and `become` defaults to `detach_history=False` inside an updater
(`is_running_updater()`), where a spliced-in replacement would be undriven.

### Why `reset=False` is safe

Render-state preservation and `timeline_manager.clear_buffers()` restore authored
state after frame materialization. `save_video(reset=False)` therefore leaves the
recording available for another render. Explicit finalization, such as
`animate_fade_out`, and the one-frame guard for an empty-duration scene can still
add authored work; see [api_settings.md](api_settings.md) for the complete reset
contract.

### A block that raises

`AnimationContext.__enter__` takes `AnimationTimeline.recording_checkpoint()` (counts, not copies) plus the Scene's audio list lengths, and `__exit__` with an exception calls `roll_back_recording`: the edits past the checkpoint are undone latest first (each writes its pre-values back), and the function applications, updaters and updater removals (`_updater_end_log`) past it are dropped. That only works for a recording that was appended to. Anything that changes it in place calls `bump_recording_rewrite_version()` (lifespan stamps, packed-member reveals and hides, topology migration, `record_updater_removal`'s re-run); a failed block during which the version moved keeps its recording and warns. A new in-place change to recorded state must bump it too, or a failed block will half undo it. `test_failed_block_rollback.py` pins this.

### Structural batch rewrites

Structural batch rewrites (e.g. `become`'s batch expansion) go through `_setattr_and_rebatch_without_record`, which re-allocates a mob's rows. Recorded history stays with the old rows, so this is only valid on mobs with fresh history (`detach_history` provides that). A morph that keeps its Mob (`become(..., detach_history=False)`) therefore detaches a drawn primitive first whenever its rows do not already match the target's (`_keep_what_was_drawn`, `_rows_correspond`); without that the finished animation before the morph vanished. A view into a pack (`text[0]`, a `DecimalNumber`'s glyphs) shares its rows with the rest of the pack: it can neither be detached nor rebatched, and both raise.

### Splitting a Mob's rows while an animation runs

`detach_history` leaves the old rows, and an animation still running on them, to a clone that ends at the split. `carry_unfinished` (`animation_timeline/carried_rows.py`) then records one `follow_replaced_rows` event: from the split to the end of that animation it writes to the new rows what the old ones have done since. `become`'s stand-ins, grown parts, dissolves and triangle soups get the same for `location` (`_carry_motion_to`). Nothing is recorded unless an edit made in the open block on those very rows ends after the split (`BlockEdits`), so a script without overlap replays exactly as before. Things to keep true:

- The event declares what it reads (`FunctionApplicationEvent.reads`). Window resolution extends it to where those rows stop changing, and replay materializes them and lifts their lifespan mask for its frames (`show_past_lifespan`); the clone's own mask is re-applied before updaters run.
- Re-allocating the new rows moves the event onto them (`AttributeTimeline.carry_to_new_rows`), and anything that reads *those* rows with it (`CarriedRows.readers`). With another row count each new row follows the old row nearest to it at the split, through the old rows' linear change for `location`.
- Inside an open block a span says nothing yet: compare `TimelineEvent._time`, never `.time`, and remember that a nested block with its own `runtime` rescales as it closes.

`test_running_animation_splits.py` compares each case with the same script without the split.

### After replay, the lifespan mask

Materialization zeroes opacity outside a Mob's lifespan, and a fade still running when its Mob was despawned then adds its change to those zeros, so `_replay_state_to_times_inner` applies the mask again after the recorded functions. Without it such a Mob stayed on screen until the fade's end, in a video but not in a still.

## Audio

Audio is Scene-owned. `AudioManager` stores the Scene's speech source and transcript. `Audio`/`Speech` contexts add `AudioEffect` objects to the owning Scene and derive timing from that Scene's animation manager.

Do not add process-global transcript or speech-generator state. When constructing `Speech` or `Audio` contexts in low-level code, bind the relevant Scene animation manager explicitly.

`AudioManager._speech_blocks` holds script text and clip-relative word timings;
its lazy origin is the same event as the audio effect's. Parent rescaling moves
that origin but does not stretch the clip or its words. `sound/transcript.py`
snapshots this metadata for the viewer and subtitle exporter.

`Scene.add_subcaption` stores manual `_Subcaption` records on that Scene's audio
manager. Its zero-length child context captures the authoring cursor and follows
parent rescaling; duration and offset remain absolute seconds. It must not add
records during timeline replay. `Scene.save_subtitles` resolves these events and
existing speech metadata without authoring, materialization or audio generation.
Both kinds of metadata disappear when the Scene resets. Project subtitle export
authors isolated scenes and offsets their cues by frame-rounded scene durations;
manual Scene exports inside Project-managed authoring are suppressed.

"""The viewer's per-pixel inspector: what is behind a pixel, and in what order.

These pin the three things the inspector cannot get subtly wrong without lying to
whoever is reading it:

* **which pixel** a query lands on. The renderer numbers rows from the bottom and
  an image numbers them from the top, so a viewer that guessed would report the
  fragments of the pixel mirrored about the middle -- plausible-looking, and
  wrong. ``test_pixel_rows_are_not_flipped`` is that assertion.
* **what order** fragments come in, and that a nearer surface really is nearer.
* **whose** surface it is: a mesh id is only useful if it names the Mob back.

All of these render, so none is marked ``fast``. Every one takes ``fresh_scene``:
scene isolation is opt-in in this suite, and two of these count the surfaces in a
frame, which a mob left behind by the previous test would quietly change.
"""

from __future__ import annotations

import time

import pytest
import torch

from algan import (
    BLUE,
    OUT,
    PREVIEW,
    RED,
    UP,
    Cube,
    Cylinder,
    Off,
    Scene,
    Sphere,
    Square,
    Text,
)
from algan.rendering import fragment_capture
from algan.viewer.pixels import PixelRecord

TINY = PREVIEW.set(resolution=(64, 36))

#: The raw stream's per-fragment fields, as the coverage record names them.
FRAGMENT_FIELDS = (
    "frag_key",
    "frag_ref",
    "frag_ab",
    "frag_cov",
    "frag_msk",
    "frag_cap",
)


def pixel_when_ready(session, frame, x, y, timeout=300.0):
    """``session.pixel`` with the poll the page itself does.

    An inspection is computed on a thread and reported over however many
    requests it takes: ``Session.pixel`` answers ``{"pending": True}`` once its
    ``wait`` elapses rather than holding the request open, because the first
    inspection of a session compiles a Taichi kernel variant for the
    capture-armed render path (measured at 12 s idle, 67 s while a render is
    still running -- and longer on a slow CPU-only machine). A test that read
    ``answer["available"]`` off the first reply therefore passed or raised
    ``KeyError`` depending on how fast the machine was.
    """
    deadline = time.monotonic() + float(timeout)
    while True:
        answer = session.pixel(frame, x, y, wait=10.0)
        if not answer.get("pending"):
            return answer
        assert time.monotonic() < deadline, (
            f"the inspector never answered for pixel ({x}, {y}) of frame {frame}"
        )


def last_frame(scene, settings=TINY):
    """The final frame of the scene as authored.

    Always used instead of an arbitrary index, because a ``spawn()`` is itself a
    one-second animation: a second mob spawned after a first does not exist until
    a second in, and a test that looked at frame 5 of a 10 fps scene would be
    asking about a frame the mob is not in yet.
    """
    duration = scene._recorded_end_time_for_render()
    return max(0, round(duration * settings.frames_per_second) - 1)


def render_frame(scene, frame, settings=TINY):
    """The pixels of one frame, rendered as the inspector renders it."""
    previous = scene.video_settings
    scene.set_video_settings(settings)
    image = None
    try:
        with (
            torch.inference_mode(),
            scene.timeline_manager.preserving_authoring_state(
                preserve_replay_resolution=False
            ),
        ):
            for batch in scene.get_frames(frame, frame + 1):
                if batch.shape[0]:
                    image = batch[-1]
    finally:
        scene.set_video_settings(previous)
    return image


def capture_frame(scene, frame=None, settings=TINY):
    """Render one frame with the inspector armed; return its record and pixels."""
    if frame is None:
        frame = last_frame(scene, settings)
    fragment_capture.arm()
    try:
        image = render_frame(scene, frame, settings)
    finally:
        captures = fragment_capture.disarm()
    return captures, image


def test_capture_is_off_unless_armed(fresh_scene):
    """The hook must cost nothing on a render nobody is inspecting."""
    assert fragment_capture.is_armed() is False
    Cube().spawn().rotate(45, UP)
    captures, image = capture_frame(Scene.current(), 5)
    assert captures, "an armed render should produce a record"
    assert fragment_capture.is_armed() is False, "disarm must leave it off"


def test_the_raw_stream_outlives_discovery_only_for_a_capture(fresh_scene, monkeypatch):
    """The raw fragment stream is the sheets' input, and past the compaction
    only an armed capture reads it.

    Unarmed, the pipeline releases it with its scratch rather than holding it
    at the arena's reverse end through the whole resolve, and hands back no
    view of the memory it gave up; armed, it keeps all of it for the copy.
    Neither changes a pixel.
    """
    from algan.rendering.raytracing import raster_pipeline as rp

    chunks = []
    original = rp.prepare_sparse_raster_coverage

    def spy(*args, **kwargs):
        memory = args[4]
        before = memory.get_pointers()[1]
        coverage = original(*args, **kwargs)
        chunks.append((coverage, before - memory.get_pointers()[1]))
        return coverage

    monkeypatch.setattr(rp, "prepare_sparse_raster_coverage", spy)
    Cube().spawn().rotate(45, UP)
    scene = Scene.current()
    frame = last_frame(scene)
    image = render_frame(scene, frame)
    [(released, released_bytes)] = chunks
    chunks.clear()
    captures, captured_image = capture_frame(scene, frame)
    [(kept, kept_bytes)] = chunks

    assert torch.equal(captured_image, image)
    num_fragments, num_covered = kept["num_fragments"], kept["num_covered"]
    assert num_fragments == released["num_fragments"] > 0
    for name in (*FRAGMENT_FIELDS, "run_offsets"):
        assert released[name] is None, name
        assert kept[name] is not None, name
    # Kept, it is 32 B/fragment and the CSR more of persistent arena (give or
    # take dtype alignment); released, the sheets the resolve reads are still
    # there.
    stream = 32 * num_fragments + 4 * (num_covered + 1)
    assert stream <= kept_bytes - released_bytes <= stream + 64
    assert released["covered_idx"] is not None
    assert int(captures[0]["run_offsets"][-1]) == num_fragments


def test_fragments_are_sorted_nearest_first_and_name_their_mob(fresh_scene):
    cube = Cube().set_color(BLUE).spawn()
    cube.rotate(60, UP)
    scene = Scene.current()
    captures, image = capture_frame(scene)
    record = PixelRecord(captures[0], {cube.id: cube})

    deepest = None
    for y in range(record.height):
        for x in range(record.width):
            found = record.fragments(x, y)
            if len(found) >= 2:
                deepest = found
                break
        if deepest:
            break
    assert deepest, "a rotated cube should show front and back faces somewhere"

    depths = [f["depth"] for f in deepest]
    assert depths == sorted(depths), "fragments must come out nearest first"
    assert all(f["kind"] == "triangle" for f in deepest)
    # A Cube declares one mesh key for all twelve triangles, so every face of it
    # is one surface -- and that surface names the Mob that authored it.
    assert {f["mesh_id"] for f in deepest} == {0}
    assert {f["mob"] for f in deepest} == {f"Cube #{cube.id}"}
    assert {f["mob_id"] for f in deepest} == {cube.id}


def test_two_mobs_are_told_apart(fresh_scene):
    """Overlapping mobs must not be merged into one surface."""
    back = Cube().set_color(BLUE).spawn()
    front = Cube().set_color(RED)
    front.location = front.location + OUT * 1.2
    front.scale_coefficient = front.scale_coefficient * 0.4
    front.spawn()
    scene = Scene.current()
    captures, image = capture_frame(scene)
    record = PixelRecord(captures[0], {back.id: back, front.id: front})

    overlapped = None
    for y in range(record.height):
        for x in range(record.width):
            found = record.fragments(x, y)
            if len({f["mob_id"] for f in found if f["mob_id"] is not None}) >= 2:
                overlapped = found
                break
        if overlapped:
            break
    assert overlapped, "the small cube should sit in front of the large one"
    assert len({f["mesh_id"] for f in overlapped}) >= 2
    # Nearest first means the front cube's fragment comes before the back one's.
    first = next(f for f in overlapped if f["mob_id"] is not None)
    assert first["mob_id"] == front.id


def test_pixel_rows_are_not_flipped(fresh_scene):
    """A pixel's fragments must belong to the pixel the image shows there.

    The kernel numbers rows from the bottom of the frame and an image numbers
    them from the top. Getting that backwards mirrors every lookup about the
    horizontal midline, which is invisible on a symmetric scene -- so this one
    is deliberately not symmetric: the cube sits high in frame, and the rows the
    image finds it in are the rows that must have fragments.
    """
    cube = Cube().set_color(BLUE)
    cube.location = cube.location + UP * 1.6
    cube.spawn()
    cube.rotate(45, UP)
    scene = Scene.current()
    captures, image = capture_frame(scene)
    record = PixelRecord(captures[0], {cube.id: cube})

    lit = (image.sum(-1) > 0).nonzero()
    assert lit.numel(), "the cube should be visible"
    rows = lit[:, 0]
    assert int(rows.max()) < record.height // 2, (
        "the cube was placed high, so it must occupy the image's top half"
    )

    covered = [
        (int(y), int(x)) for y, x in lit.tolist() if record.fragments(int(x), int(y))
    ]
    assert covered, "every lit pixel should have fragments behind it"
    # And the mirrored rows -- the empty bottom half -- must have none.
    for y, x in lit.tolist()[:40]:
        mirrored = record.height - 1 - int(y)
        assert not record.fragments(int(x), mirrored), (
            f"row {mirrored} is empty in the image but reported fragments; "
            "the row convention is inverted"
        )


def test_circuit_fragments_decode_their_circuit_and_border(fresh_scene):
    """A 2-D mob is a Bezier circuit, and reports what it can rather than a
    triangle's fields.

    A circuit carries no ``tri_obj`` entry, so it has no mesh id. What it does
    have is its circuit index and the border weight folded into the same ref, and
    both must come back out with the packing's own arithmetic.
    """
    Square().set_color(RED).spawn()
    scene = Scene.current()
    captures, image = capture_frame(scene)
    record = PixelRecord(captures[0], {})

    found = None
    for y in range(record.height):
        for x in range(record.width):
            hits = [f for f in record.fragments(x, y) if f["kind"] == "circuit"]
            if hits:
                found = hits[0]
                break
        if found:
            break
    assert found, "a spawned Square should put a circuit fragment somewhere"
    assert found["mesh_id"] is None, "a circuit has no triangle surface id"
    assert found["circuit"] >= 0
    assert 0.0 <= found["border"] <= 1.0
    # The packing is ``-((circuit << 8) + round(border*255) + 1)``; decoding it
    # any other way lands on a plausible-looking wrong circuit.
    assert found["primitive"] == -(
        (found["circuit"] << 8) + round(found["border"] * 255) + 1
    )


def test_uncovered_pixel_reports_no_fragments(fresh_scene):
    """Background is a real answer, not a missing one."""
    cube = Cube().spawn()
    cube.rotate(45, UP)
    scene = Scene.current()
    captures, image = capture_frame(scene)
    record = PixelRecord(captures[0], {cube.id: cube})
    dark = (image.sum(-1) == 0).nonzero()
    assert dark.numel(), "the scene should not fill the whole frame"
    y, x = (int(v) for v in dark[0])
    assert record.fragments(x, y) == []


def test_albedo_matches_the_authored_colour(fresh_scene):
    """A flat-coloured mob's albedo is the colour the script asked for.

    The renderer works in linear light, so the number to compare against the
    authored colour is the sRGB-encoded one.
    """
    cube = Cube().set_color(BLUE).spawn()
    cube.rotate(45, UP)
    scene = Scene.current()
    captures, _ = capture_frame(scene)
    record = PixelRecord(captures[0], {cube.id: cube})

    fragment = None
    for y in range(record.height):
        for x in range(record.width):
            found = record.fragments(x, y)
            if found and found[0]["rgb_srgb"]:
                fragment = found[0]
                break
        if fragment:
            break
    assert fragment, "a visible cube should have a fragment with a colour"
    expected = [float(v) for v in BLUE.reshape(-1)[:3]]
    assert fragment["rgb_srgb"] == pytest.approx(expected, abs=2e-3)
    assert fragment["albedo_source"] in {"vertex", "texture"}


def test_view_reports_fragments_for_a_clicked_pixel(fresh_scene):
    """The session route the page actually calls, end to end."""
    cube = Cube().set_color(BLUE).spawn()
    cube.rotate(45, UP)
    handle = Scene.view(TINY, block=False, open_browser=False)
    try:
        session = handle.session
        image_frame = session.total_frames - 1
        # The cube is centered. Each new pixel request performs a complete
        # capture render, so scanning empty rows first needlessly rendered
        # hundreds of frames before exercising the same inspector assertions.
        found = pixel_when_ready(
            session, image_frame, session.width // 2, session.height // 2
        )
        assert found["available"], found
        assert found["fragments"], (
            "the centered cube should be inspectable at the image center"
        )
        assert found["raw_fragments"] >= len(found["fragments"])
        first = found["fragments"][0]
        assert first["mob"] == f"Cube #{cube.id}"
        # Opacity comes from the Mob's timeline, not from the colour fetch.
        assert first["opacity"] == pytest.approx(1.0, abs=1e-6)
    finally:
        handle.stop()


def inspect_center(scene):
    """The fragments the page is given for the middle of the last frame."""
    handle = scene.view(TINY, block=False, open_browser=False)
    try:
        session = handle.session
        found = pixel_when_ready(
            session,
            session.total_frames - 1,
            session.width // 2,
            session.height // 2,
        )
    finally:
        handle.stop()
    assert found["available"], found
    assert not hasattr(scene, "_aux_id_registry"), "the inspection stays armed"
    return found["fragments"]


@pytest.mark.parametrize(
    ("build", "opacity"),
    [
        (lambda: Square(color=RED, opacity=0.4), 0.4),
        (lambda: Square(color=RED).set_color(RED.set_opacity(0.5)), 0.5),
        (lambda: Text("I", font_size=300, color=RED, opacity=0.4), 0.4),
        (lambda: Sphere(color=RED, opacity=0.4), 0.4),
        (lambda: Cube(color=RED, opacity=0.4), 0.4),
        (lambda: Cylinder(color=RED, closed=True, direction=OUT), 1.0),
    ],
    ids=["shape", "alpha", "text", "sphere", "cube", "cap"],
)
def test_a_clicked_pixel_names_the_mob_and_its_opacity(fresh_scene, build, opacity):
    """Only meshes that stamp a key were named, and ``opacity`` was not read."""
    with Off():
        mob = build().spawn()
    mob.wait(0.5)
    first = inspect_center(Scene.current())[0]
    name = type(mob).__name__
    assert first["mob"] == f"{name} #{mob.id}"
    assert first["mob_id"] == mob.id
    assert first["opacity"] == pytest.approx(opacity, abs=1e-5)
    expected = [float(v) for v in RED.reshape(-1)[:3]]
    assert first["rgb_srgb"] == pytest.approx(expected, abs=2e-3)
    # A text's glyphs are a Mob of their own; a cylinder's caps are of its surface.
    assert (first["part"] is None) == (name != "Text")
    assert first["words"] == ("'I'" if name == "Text" else "")


def test_a_clicked_pixel_names_what_a_morph_turned_into(fresh_scene):
    with Off():
        square = Square(color=RED).spawn()
    text = square.become(Text("I", font_size=300, color=RED, add_to_scene=False))
    text.wait(0.5)
    assert inspect_center(Scene.current())[0]["mob"] == f"Text #{text.id}"


def test_a_circuits_albedo_is_the_colour_drawn(fresh_scene):
    """Across a colour grid and a stroke, against the rendered pixels."""
    with Off():
        square = Square(
            color=RED, stroke_color=BLUE, stroke_width=30, grid_width=8, grid_height=5
        )
        square.spawn()
        ramp = torch.linspace(0, 1, square.grid.color.shape[-2]).view(1, -1, 1)
        square.grid.color = torch.lerp(
            RED.as_subclass(torch.Tensor), BLUE.as_subclass(torch.Tensor), ramp
        )
    square.wait(0.5)
    captures, image = capture_frame(Scene.current())
    record = PixelRecord(captures[0])
    kinds = set()
    for y in range(record.height):
        for x in range(record.width):
            found = record.fragments(x, y)
            if len(found) != 1 or found[0]["weight"] < 1 - 1e-6:
                continue
            border = found[0]["border"]
            kinds.add("edge" if 0 < border < 1 else "stroke" if border else "fill")
            assert found[0]["albedo_source"] == "circuit"
            drawn = [float(v) / 255 for v in image[y, x, :3]]
            assert found[0]["rgb_srgb"] == pytest.approx(drawn, abs=1.01 / 255)
    assert kinds >= {"fill", "stroke"}


def test_pixel_outside_the_frame_is_refused_not_guessed(fresh_scene):
    Square().spawn()
    handle = Scene.view(TINY, block=False, open_browser=False)
    try:
        answer = handle.session.pixel(0, 9999, 9999)
        assert answer["available"] is False
        assert "outside" in answer["reason"]
    finally:
        handle.stop()

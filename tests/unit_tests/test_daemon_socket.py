r"""The daemon's trigger socket: who may poke it, and where it can be found.

Three things are pinned here, all of them ways a daemon used to be reachable
by the wrong process or unreachable by the right one:

* every verb needs the token from the state file (a bare ``quit\\n`` from any
  local process used to stop somebody else's daemon);
* a held port is not fatal -- the daemon binds an ephemeral one and publishes
  it, instead of exiting and leaving every later run to spawn another daemon
  that fails the same way;
* the state file says which Algan the daemon *is*, since ``$ALGAN_HOME``
  registers one daemon for every virtualenv on the machine.
"""

from __future__ import annotations

import json
import os
import queue
import socket
import struct
import threading

import pytest

from algan import daemon as d
from algan import daemon_client as dc


def _free_port():
    """A port nothing is listening on (bound and released)."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("ALGAN_HOME", str(tmp_path))
    return d._StateFile(_free_port())


@pytest.fixture
def served(state):
    """A live trigger socket, with the queue its verbs land in."""
    events = queue.Queue()
    server = d._start_socket(
        events, state._payload["port"], state, threading.Event(), d._SourceDigest({})
    )
    assert server is not None
    try:
        yield events, state
    finally:
        server.shutdown()
        server.server_close()


def _send(port, line):
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        sock.sendall(line.encode() + b"\n")
        return sock.recv(256).decode("utf-8", "replace").strip()


# --------------------------------------------------------------------------
# The token
# --------------------------------------------------------------------------


def _proved(state, verb, argument="", token=None):
    """Send ``verb`` the way a client does: prove the token, never send it."""
    payload = dict(state._payload)
    if token is not None:
        payload["token"] = token
    return dc.send_verb(payload, verb, argument, timeout=5)


@pytest.mark.parametrize("verb", ["render", "ping", "cancel", "quit"])
def test_every_verb_needs_the_token(served, verb):
    events, state = served
    assert "bad token" in _send(state._payload["port"], verb)
    assert events.empty(), "an untokened verb must not reach the daemon"


@pytest.mark.parametrize("verb", ["render", "ping", "cancel", "quit"])
def test_a_verb_that_carries_the_token_itself_is_refused(served, verb):
    """What protocol 5 sent. Holding the token is proved now, not shown."""
    events, state = served
    reply = _send(state._payload["port"], f"{verb} {state.token}")
    assert reply not in ("ok", "pong")
    assert events.empty()


@pytest.mark.parametrize(("verb", "expected"), [("render", "render"), ("quit", "quit")])
def test_a_proved_verb_is_queued(served, verb, expected):
    events, state = served
    assert _proved(state, verb) == "ok"
    assert events.get_nowait()[0] == expected


def test_ping_answers_a_caller_that_proved_the_token(served):
    events, state = served
    assert _proved(state, "ping") == "pong"
    assert events.empty()


def test_a_proved_cancel_reaches_the_cancel_handler(served):
    events, state = served
    assert _proved(state, "cancel") == "idle"
    assert events.empty()


def test_a_caller_with_the_wrong_token_is_refused(served):
    """It learns the daemon is not the one it has a token for, and stops."""
    events, state = served
    with pytest.raises(dc.DaemonUnreachable):
        _proved(state, "quit", token="not-the-token")
    assert events.empty()


def test_a_proof_for_one_verb_does_not_authorise_another(served):
    """The proof covers the verb, so a relayed ``ping`` cannot become ``quit``."""
    events, state = served
    port, token = state._payload["port"], state.token
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        stream = sock.makefile("rwb")
        nonce = "0" * 32
        stream.write(f"quit {nonce}\n".encode())
        stream.flush()
        server_nonce = stream.readline().decode().split()[0]
        stream.write(
            (
                dc.verb_proof(token, "ping", "client", server_nonce, nonce) + "\n"
            ).encode()
        )
        stream.flush()
        assert "bad token" in stream.readline().decode()
    assert events.empty()


def test_the_daemon_never_sends_or_receives_the_token(served):
    events, state = served
    port, token = state._payload["port"], state.token
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        stream = sock.makefile("rwb")
        stream.write(b"ping " + b"a" * 32 + b"\n")
        stream.flush()
        challenge = stream.readline().decode()
    assert token not in challenge


def test_an_unknown_verb_still_says_what_is_accepted(served):
    _, state = served
    assert "expected run" in _send(state._payload["port"], f"frobnicate {state.token}")


def _handshake(port, token):
    """Open a ``run`` connection and check the daemon proves the token."""
    sock = socket.create_connection(("127.0.0.1", port), 5)
    stream = sock.makefile("rwb")
    client_nonce = "ab" * 16
    stream.write(f"run {client_nonce}\n".encode())
    stream.flush()
    server_nonce, proof = stream.readline().decode().split()
    assert proof == dc.run_proof(token, "daemon", client_nonce, server_nonce)
    return sock, stream, client_nonce, server_nonce


def _refusal(stream):
    kind, data = dc.read_frame(stream)
    assert kind == dc.FRAME_REFUSE
    return data.decode()


def test_a_run_is_refused_without_the_clients_proof(served):
    events, state = served
    sock, stream, _, _ = _handshake(state._payload["port"], state.token)
    with sock:
        # The token itself, as a protocol-4 client sent it, is not a proof.
        payload = json.dumps({"token": state.token, "proof": state.token}).encode()
        stream.write(struct.pack("!I", len(payload)) + payload)
        stream.flush()
        assert "bad daemon token" in _refusal(stream)
    assert events.empty()


def test_a_run_request_too_large_is_refused_before_it_is_read(served):
    events, state = served
    sock, stream, _, _ = _handshake(state._payload["port"], state.token)
    with sock:
        stream.write(struct.pack("!I", 0xFFFFFFFF))
        stream.flush()
        assert "too large" in _refusal(stream)
    assert events.empty()


def test_a_protocol_4_client_is_told_to_restart_the_daemon(served):
    _, state = served
    with socket.create_connection(("127.0.0.1", state._payload["port"]), 5) as sock:
        stream = sock.makefile("rwb")
        payload = json.dumps({"token": state.token}).encode()
        stream.write(b"run\n" + struct.pack("!I", len(payload)) + payload)
        stream.flush()
        assert "restart the daemon" in _refusal(stream)


def test_a_first_line_too_long_is_dropped(served):
    """It is read before any proof, so its length cannot be the caller's choice."""
    events, state = served
    with socket.create_connection(("127.0.0.1", state._payload["port"]), 5) as sock:
        # No newline: an uncapped read goes on buffering for as long as it comes.
        sock.sendall(b"a" * (d._MAX_VERB_LINE_BYTES + 1))
        assert sock.recv(256) == b""
    assert events.empty()
    assert _proved(state, "ping") == "pong"


def test_the_longest_request_id_still_fits_the_first_line(served):
    _, state = served
    assert _proved(state, "cancel", "x" * 128) == "idle"


@pytest.mark.parametrize("line", [b"", b"ping " + b"ab" * 16 + b"\n"])
def test_a_caller_that_stops_mid_handshake_is_let_go(served, monkeypatch, line):
    _, state = served
    assert d._TriggerHandler.timeout is not None, "a silent caller is kept for ever"
    monkeypatch.setattr(d._TriggerHandler, "timeout", 0.2)
    with socket.create_connection(("127.0.0.1", state._payload["port"]), 5) as sock:
        sock.sendall(line)
        while sock.recv(256):  # the daemon's own half of the handshake
            pass


def test_an_accepted_run_outlasts_the_handshake_timeout(served, monkeypatch, tmp_path):
    """A client reads its output as slowly as it likes, for as long as it renders."""
    events, state = served
    monkeypatch.setattr(d._TriggerHandler, "timeout", 0.2)
    # What ``served`` says the daemon was built from.
    monkeypatch.setattr(d._SourceDigest, "capture", lambda: d._SourceDigest({}))
    script = tmp_path / "scene.py"
    script.write_text("")
    sock, stream, client_nonce, server_nonce = _handshake(
        state._payload["port"], state.token
    )
    with sock:
        request = {
            "protocol": dc.PROTOCOL_VERSION,
            "proof": dc.run_proof(state.token, "client", server_nonce, client_nonce),
            "request_id": "run",
            "script": str(script),
            "env": state._payload["env"],
            "env_full": dict(d._IMPORT_ENVIRON),
        }
        payload = json.dumps(request).encode()
        stream.write(struct.pack("!I", len(payload)) + payload)
        stream.flush()
        assert dc.read_frame(stream)[0] == dc.FRAME_ACCEPT
        _, job = events.get(timeout=5)
        # More than the socket buffers hold, so the send waits for the reader.
        output = b"x" * (32 << 20)

        def run():
            job.send(dc.FRAME_STDOUT, output)
            job.finish(0)

        runner = threading.Thread(target=run)
        runner.start()
        runner.join(1.0)
        assert runner.is_alive(), "nothing waited, so this proves nothing"
        assert dc.read_frame(stream) == (dc.FRAME_STDOUT, output)
        assert dc.read_frame(stream)[0] == dc.FRAME_EXIT
        runner.join(5)


# --------------------------------------------------------------------------
# The port
# --------------------------------------------------------------------------


def test_a_held_port_falls_back_to_an_ephemeral_one(state):
    """The bug: the daemon exited, so every later run spawned another one."""
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    held = holder.getsockname()[1]
    events = queue.Queue()
    try:
        server = d._start_socket(
            events, held, state, threading.Event(), d._SourceDigest({})
        )
        assert server is not None, "a taken port must not stop the daemon"
        try:
            bound = server.server_address[1]
            assert bound != held
            # The state file is how clients find it, so it must carry the port
            # actually bound rather than the one that was wanted.
            assert state._payload["port"] == bound
            assert _proved(state, "ping") == "pong"
        finally:
            server.shutdown()
            server.server_close()
    finally:
        holder.close()


def test_an_explicit_port_is_allowed_to_fail(state):
    """``--port`` is an instruction, not a preference: it fails loudly."""
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    held = holder.getsockname()[1]
    try:
        server = d._start_socket(
            queue.Queue(),
            held,
            state,
            threading.Event(),
            d._SourceDigest({}),
            allow_fallback=False,
        )
        assert server is None
    finally:
        holder.close()


# --------------------------------------------------------------------------
# The state file
# --------------------------------------------------------------------------


def test_the_state_file_says_which_algan_this_is(state):
    payload = state._payload
    identity = dc.interpreter_identity()
    for field in ("python", "prefix", "algan_path", "algan_version"):
        assert payload[field] == identity[field]
    assert dc.describe_interpreter_mismatch(payload) is None


def test_the_state_file_is_written_owner_only(state):
    assert state.claim()
    assert os.path.isfile(state.path)
    if os.name != "nt":
        assert os.stat(state.path).st_mode & 0o777 == 0o600


def test_a_second_daemon_does_not_take_a_live_daemons_registration(served, tmp_path):
    """The bug: the loser of a spawn race overwrote the state file.

    Both bound a socket (the loser on an ephemeral port), the file named only
    the second, and the first stayed up -- warm, holding its memory for the
    idle timeout -- with nothing pointing at it, so nothing could stop it.
    """
    _, first = served
    assert first.claim()
    second = d._StateFile(_free_port())
    assert not second.claim(), "a live daemon's registration must stand"
    assert dc.read_state()["token"] == first.token
    assert sorted(os.listdir(tmp_path)) == ["daemon.json"], "no temporary left"


def test_a_registration_nobody_answers_is_claimed(state, tmp_path):
    stale = d._StateFile(_free_port())  # registered, but its socket is gone
    assert stale.claim()
    assert state.claim()
    assert dc.read_state()["token"] == state.token


def test_an_unreadable_state_file_is_claimed(state, tmp_path):
    (tmp_path / "daemon.json").write_text("{half a", encoding="utf-8")
    assert state.claim()
    assert dc.read_state()["token"] == state.token


# --------------------------------------------------------------------------
# Tracebacks
# --------------------------------------------------------------------------


def test_the_daemons_own_frames_are_stripped_from_a_script_traceback(tmp_path):
    """A script's error must read as it would in its own process."""
    import runpy

    script = tmp_path / "boom.py"
    script.write_text("raise ValueError('boom')\n", encoding="utf-8")
    with pytest.raises(ValueError) as raised:
        runpy.run_path(str(script), run_name="__main__")
    # In the daemon the top frame is ``execute`` in daemon.py, which is
    # plumbing; here it is pytest's own call, which is not. Start one frame in,
    # where the daemon's own frames end and runpy's begin.
    stripped = d.strip_plumbing_frames(raised.tb.tb_next)
    frames = []
    while stripped is not None:
        frames.append(stripped.tb_frame.f_code.co_filename)
        stripped = stripped.tb_next
    assert frames, "the script's own frame must survive"
    assert frames[0] == str(script)
    assert not any("runpy" in name for name in frames)
    assert d._is_plumbing_frame(d.__file__), "the daemon's own frames go too"


def test_an_all_plumbing_traceback_is_left_alone():
    """An empty traceback would be worse than an honest one."""
    with pytest.raises(ValueError) as raised:
        raise ValueError("from the daemon itself")
    tb = raised.value.__traceback__
    assert d.strip_plumbing_frames(tb) is tb

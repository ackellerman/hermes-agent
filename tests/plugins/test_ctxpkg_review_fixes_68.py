"""Fixes from the review of steps 6 to 8 (embeddings and search, the three tools, the scope gate).

1  ``embed_missing`` has a total time budget per compaction.
2  A locked ``index.db`` is remembered on the engine for 60 seconds, not per store object.
3  Review and ``/btw`` forks and ``/bg`` agents are machine-paced although they carry an interactive platform.
4  Another model's vectors are never compared; the numpy path; no redirects; tool errors echo little input.
5  ``ctxpkg.embed.max_chars`` is a constant, not a setting.

Every HTTP call goes to a fake server this file starts on a loopback port.
"""

from __future__ import annotations

import json
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import embed as embed_module
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import scope as scope_module
from plugins.context_engine.ctxpkg import search as search_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg import vectors as vectors_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
MODEL = "fake-embed"
DAY = 86_400.0


class _Fake:
    """A local ``POST /v1/embeddings`` server with a per-request delay and an optional redirect."""

    def __init__(self, delay=0.0, redirect_to=None):
        self.requests: list[tuple[str, str]] = []
        self.delay = delay
        self.redirect_to = redirect_to
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _answer(self, method):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}") if length else {}
                fake.requests.append((method, self.path))
                if fake.redirect_to:
                    self.send_response(302)
                    self.send_header("Location", fake.redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if fake.delay:
                    time.sleep(fake.delay)
                texts = body.get("input") or [""]
                raw = json.dumps({"data": [{"index": 0, "embedding": fake.vector(texts[0])}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    return  # the client gave up on its deadline

            def do_POST(self):
                self._answer("POST")

            def do_GET(self):
                self._answer("GET")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def vector(text):
        lowered = text.lower()
        if "kitten" in lowered or "feline" in lowered:
            return [1.0, 0.0, 0.0, 0.0]
        if "tractor" in lowered:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fakes():
    made: list[_Fake] = []

    def make(**kwargs):
        made.append(_Fake(**kwargs))
        return made[-1]

    yield make
    for fake in made:
        fake.close()


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    monkeypatch.setattr(auxiliary_client, "call_llm", _fake_llm)
    monkeypatch.setattr(compressor_module, "call_llm", _fake_llm)


def _fake_llm(**kwargs):
    prompt = kwargs["messages"][0]["content"]
    if "one-line summaries" in prompt:
        refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
        text = "\n".join(f"{ref}: did the step and passed" for ref in refs)
    else:
        text = "goal: ship the fixes. next: run the tests."
    return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


def _engine(session=SESSION):
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._session_id = session
    engine._threshold_tokens = 100_000
    return engine


def _msg(role, text=None, tool_calls=None, tool_call_id=None):
    message = {"role": role}
    if text is not None:
        message["content"] = text
    if tool_calls:
        message["tool_calls"] = tool_calls
    if tool_call_id is not None:
        message["tool_call_id"] = tool_call_id
    return message


def _transcript(turns, tag="t"):
    rows = [_msg("system", "You are a test driver.")]
    for index in range(1, turns + 1):
        rows.append(_msg("user", f"{tag} turn {index}: please run the step {index} check"))
        for round_index in range(2):
            call_id = f"{tag}{index}-{round_index}"
            rows.append(_msg("assistant", None, [{"id": call_id, "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": f"cmd {index} {round_index}"})}}]))
            rows.append(_msg("tool", f"result {index}-{round_index} " + "y" * 300, tool_call_id=call_id))
        rows.append(_msg("assistant", f"answer {index}: done"))
    return rows


def _base(tmp_path):
    return tmp_path / "ctxpkg"


def _vector_count(tmp_path):
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        return connection.execute("SELECT count(*), count(vector) FROM entries").fetchone()


# ── 1: the embedding budget ──────────────────────────────────────────────────

def _twenty_five_rows():
    store = EpisodeStore.for_session(SESSION, None)
    for number in range(25):
        store.write_episode(f"body number {number}", turn_first=number, turn_last=number)
    return store


@pytest.mark.parametrize("delay", [0.5, 3.0])
def test_a_compactions_embedding_time_stays_under_six_seconds(tmp_path, monkeypatch, fakes, delay):
    fake = fakes(delay=delay)
    monkeypatch.setattr(config_module, "load_config_readonly",
                        lambda: {"ctxpkg": {"embed": {"url": fake.url, "model": MODEL}}})
    from plugins.context_engine.ctxpkg.compaction import load_settings

    store = _twenty_five_rows()
    engine = _engine()
    assert embed_module.MISSING_BUDGET_SECONDS == 5.0

    started = time.monotonic()
    engine._embed_missing(store, load_settings())
    took = time.monotonic() - started

    total, with_vector = _vector_count(tmp_path)
    assert took < 6.0, f"embed_missing held the compaction for {took:.1f}s at {delay}s a request"
    assert took > 4.0, "the fixture never reached the budget"
    assert total == 25 and 1 <= with_vector < 20, f"{with_vector} rows embedded"
    assert with_vector <= int(5.0 / delay) + 1
    # the rows left without a vector are filled by a later pass
    fake.delay = 0.0
    engine._embed_missing(store, load_settings())
    engine._embed_missing(store, load_settings())
    assert _vector_count(tmp_path) == (25, 25)


def test_the_budget_is_reported_and_a_fast_server_is_not_cut(tmp_path, fakes):
    fake = fakes()
    _twenty_five_rows()
    settings = embed_module.EmbedSettings(url=fake.url, model=MODEL)

    first = embed_module.embed_missing(_base(tmp_path), settings)
    assert first == {"status": "ok", "embedded": 20, "failed": False}
    fake.delay = 0.2
    cut = embed_module.embed_missing(_base(tmp_path), settings, budget=0.5)

    assert cut["status"] == "ok" and cut["failed"] is False and cut["budget_spent"] is True
    assert 1 <= cut["embedded"] < 5


def test_a_whole_compaction_with_a_slow_embedding_server_is_bounded(tmp_path, monkeypatch, fakes):
    fake = fakes(delay=3.0)
    monkeypatch.setattr(config_module, "load_config_readonly",
                        lambda: {"ctxpkg": {"embed": {"url": fake.url, "model": MODEL}}})
    engine = _engine()

    started = time.monotonic()
    result = engine.compress(_transcript(14), current_tokens=150_000, force=True)
    took = time.monotonic() - started

    assert result and engine.store.refs()
    assert took < 6.5, f"a compaction took {took:.1f}s with a 3 s embedding server"


# ── 2: a locked index is remembered on the engine ────────────────────────────

_HOLDER = """
import sqlite3, sys, time
connection = sqlite3.connect(sys.argv[1], isolation_level=None)
connection.execute("BEGIN IMMEDIATE")
print("held", flush=True)
time.sleep(float(sys.argv[2]))
connection.execute("ROLLBACK")
"""


def test_with_the_lock_held_by_another_process_the_first_compaction_pays_and_the_next_two_do_not(tmp_path):
    """The real 5-second write timeout, and a second real process holding the write lock."""
    assert index_module.BUSY_TIMEOUT_MS == 5000
    old = EpisodeStore.for_session("20251201_000000_cccccccc", None)
    old.write_episode("an expired body", turn_first=1, turn_last=1, created_at=time.time() - 31 * DAY)
    engine = _engine()
    holder_script = tmp_path / "holder.py"
    holder_script.write_text(_HOLDER)
    holder = subprocess.Popen([sys.executable, "-B", str(holder_script), str(_base(tmp_path) / "index.db"), "30"],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        times = []
        for number in range(3):
            started = time.monotonic()
            result = engine.compress(_transcript(14, tag=f"c{number}"), current_tokens=150_000, force=True)
            times.append(time.monotonic() - started)
            assert result
        started = time.monotonic()
        engine.on_session_start(SESSION, platform="discord")
        start_took = time.monotonic() - started
    finally:
        holder.kill()
        holder.wait(timeout=10)

    assert 4.5 < times[0] < 6.0, f"the first compaction under the lock took {times[0]:.2f}s"
    assert times[1] < 1.0 and times[2] < 1.0, f"the next two took {times[1]:.2f}s and {times[2]:.2f}s"
    assert start_took < 1.0
    assert len(engine.store.refs()) >= 3, "an episode file was lost while the index was locked"


def test_the_memory_of_a_lock_ends_after_sixty_seconds(tmp_path, monkeypatch):
    from plugins.context_engine.ctxpkg import INDEX_LOCK_MEMORY_SECONDS

    assert INDEX_LOCK_MEMORY_SECONDS == 60.0
    engine = _engine()
    clock = [1000.0]
    monkeypatch.setattr(store_module, "_monotonic", lambda: clock[0])
    first = engine.store
    assert first._index_locked is False
    first._note_index_locked()

    assert engine.store._index_locked is True, "a new store object of the same engine forgot the lock"
    clock[0] += 59.0
    assert engine.store._index_locked is True
    clock[0] += 2.0
    assert engine.store._index_locked is False
    # and the write that follows is indexed again
    ref = engine.store.write_episode("indexed after the lock", turn_first=1, turn_last=1)
    assert index_module.match(_base(tmp_path), "indexed") and ref == "ep-0001"
    # a store nobody shares keeps its own memory
    alone = EpisodeStore.for_session("20251202_000000_dddddddd", None)
    alone._note_index_locked()
    assert alone._index_locked is True and engine.store._index_locked is False


# ── 3: forks and /bg agents are machine-paced ────────────────────────────────

def test_a_bg_agent_is_machine_paced_by_its_session_id():
    """``/bg`` (gateway, CLI and TUI) runs under ``bg_<HHMMSS>_<6 hex>`` with its chat's platform."""
    engine = _engine()

    for session_id in ("bg_101500_a1b2c3", "bg_235959_0f0f0f"):
        engine.on_session_start(session_id, platform="discord")
        assert engine.scope_interactive is False, session_id
    for session_id in (SESSION, "bg", "bg_notes", "20260101_101500_a1b2c3", "mybg_101500_a1b2c3"):
        engine.on_session_start(session_id, platform="discord")
        assert engine.scope_interactive is True, session_id
    assert scope_module.background_session("bg_101500_a1b2c3") is True


@pytest.mark.parametrize("kind", ["background_review", "side_question"])
def test_a_review_or_btw_fork_is_machine_paced_once_the_host_detaches_it(tmp_path, kind):
    """``build_cache_parity_fork`` (reviews, ``/refine``, ``/btw``, plugin side forks) builds the fork on the
    parent's platform and session id, then ``_detach_fork_compression`` binds its engine to no session:
    ``bind_session_state(session_db=None, session_id="")``. The host's own function is called here, so a
    change of that call fails this test."""
    from agent.background_review import _detach_fork_compression

    parent = EpisodeStore.for_session(SESSION, None)
    parent.write_episode("the parent's episode", turn_first=1, turn_last=1)
    fork = _engine()
    fork._micro_compact_enabled = True                               # the host's setting, before the start
    fork.on_session_start(SESSION, platform="discord")               # AIAgent.__init__ of the fork
    assert fork.scope_interactive is True and fork._micro_compact_enabled is False
    agent = SimpleNamespace(context_compressor=fork, _turn_origin=kind)

    _detach_fork_compression(agent)                                  # what the host does to every fork

    assert agent.compression_enabled is True, "the host could not detach the engine"
    assert fork.scope_interactive is False
    assert fork._micro_compact_enabled is True, "the fork did not get the host's micro-compaction back"
    assert fork.threshold_tokens == 100_000 == fork._threshold_tokens

    def files():
        # the store only: the built-in prune keeps its own cache elsewhere under the test home
        return sorted(str(path.relative_to(tmp_path)) for path in _base(tmp_path).rglob("*")
                      if path.is_file() and not path.name.startswith("index.db"))

    before = files()
    transcript = _transcript(14)
    result = fork.compress(list(transcript), current_tokens=150_000, force=True)
    assert len(result) < len(transcript)
    assert files() == before, "a detached fork wrote to the store"
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        assert connection.execute("SELECT count(*) FROM entries").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM events").fetchone()[0] == 0
    assert json.loads(fork.handle_tool_call("context_mark", {"ref": "ep-0001", "level": "flag"})).get("error")
    # a session start that binds no session does not undo it, with or without a platform
    fork.on_session_start("", boundary_reason="compression")
    fork.on_session_start("", platform="discord")
    assert fork.scope_interactive is False
    # a bind to a real session ends the detachment
    fork.on_session_start(SESSION, platform="discord")
    assert fork.scope_interactive is True


def test_an_engine_bound_to_its_session_is_not_taken_for_a_fork():
    engine = _engine()
    engine.on_session_start(SESSION, platform="discord")
    engine.bind_session_state(session_db=None, session_id=SESSION)
    assert engine.scope_interactive is True
    engine.on_session_start("20260102_000000_bbbbbbbb", boundary_reason="compression")
    assert engine.scope_interactive is True


# ── 4: notes ─────────────────────────────────────────────────────────────────

def test_another_models_vector_is_never_compared_even_when_it_is_the_nearest(tmp_path, fakes):
    fake = fakes()
    store = EpisodeStore.for_session(SESSION, None)
    other = store.write_episode("a body with no shared word one", turn_first=1, turn_last=1)
    store.write_episode("the tractor broke down", turn_first=2, turn_last=2)
    settings = embed_module.EmbedSettings(url=fake.url, model=MODEL)
    assert embed_module.embed_missing(_base(tmp_path), settings)["embedded"] == 2
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        # the other model's vector has the same length and points exactly where the query will
        connection.execute("UPDATE entries SET embed_model='older-model', vector=? WHERE ref=?",
                           (struct.pack("<4f", 1, 0, 0, 0), other))
        connection.commit()

    answer = search_module.search(_base(tmp_path), "feline", settings=settings)

    assert answer["mode"] == "hybrid"
    assert [row["ref"] for row in answer["results"]] == [], (
        f"the query was compared with another model's vector: {answer['results']}")
    # the same row is found once it holds this model's vector
    assert embed_module.embed_missing(_base(tmp_path), settings)["embedded"] == 1
    assert [row["ref"] for row in search_module.search(_base(tmp_path), "feline", settings=settings)["results"]] == []
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        connection.execute("UPDATE entries SET vector=? WHERE ref=?", (struct.pack("<4f", 1, 0, 0, 0), other))
        connection.commit()
    assert [row["ref"] for row in search_module.search(_base(tmp_path), "feline", settings=settings)["results"]] == [other]


def test_the_numpy_path_gives_the_standard_library_numbers():
    numpy = pytest.importorskip("numpy")
    generator = numpy.random.default_rng(7)
    blobs = [row.tobytes() for row in generator.standard_normal((50, 64)).astype("<f4")]
    query = generator.standard_normal(64).astype("<f4").tobytes()

    fast, pure = vectors_module.cosines(blobs, query), vectors_module.cosines_pure(blobs, query)

    assert fast == pytest.approx(pure, rel=1e-4, abs=1e-4)
    assert sorted(range(50), key=lambda i: -fast[i])[:10] == sorted(range(50), key=lambda i: -pure[i])[:10]


def test_a_redirect_is_an_error_and_is_not_followed(tmp_path, fakes):
    target = fakes()
    front = fakes(redirect_to=target.url + "/v1/embeddings")
    store = EpisodeStore.for_session(SESSION, None)
    ref = store.write_episode("the kitten slept", turn_first=1, turn_last=1)
    settings = embed_module.EmbedSettings(url=front.url, model=MODEL)

    with pytest.raises(embed_module.EmbedError):
        embed_module.embed_text(settings, "kitten", 3.0)
    filled = embed_module.embed_missing(_base(tmp_path), settings)
    answer = search_module.search(_base(tmp_path), "kitten", settings=settings)

    assert filled["failed"] is True and filled["embedded"] == 0
    assert answer["mode"] == "keyword" and [row["ref"] for row in answer["results"]] == [ref]
    assert front.requests and all(method == "POST" for method, _ in front.requests)
    assert target.requests == [], f"the client followed the redirect: {target.requests}"


def test_every_tool_error_echoes_at_most_200_characters_of_input():
    engine = _engine()
    engine.store.write_episode("a body", turn_first=1, turn_last=1)
    huge = "A" * 1_000_000
    calls = [
        ("recall", {"ref": huge}), ("recall", {"ref": "../" + huge}), ("recall", {"ref": f"{huge}/ep-0001"}),
        ("recall", {"ref": "ep-0001", "part": huge}), ("recall", {"ref": ["x" * 100_000]}),
        ("context_mark", {"ref": huge, "level": "flag"}), ("context_mark", {"ref": f"{huge}/ep-0001", "level": "flag"}),
        ("context_mark", {"ref": "ep-0001", "level": huge}),
        ("context_mark", {"ref": "ep-0001", "level": "flag", "skill": huge}),
        ("context_mark", {"ref": "ep-0001", "level": "normal", "reason": huge}),
        ("context_search", {"query": "   ", "limit": huge}), (huge, {"ref": "ep-0001"}),
    ]
    for name, args in calls:
        reply = engine.handle_tool_call(name, args)
        assert "error" in json.loads(reply), (name[:20], list(args))
        assert len(reply) <= 600, f"{name[:20]} {list(args)} answered {len(reply)} bytes"
        assert "A" * 201 not in reply and "x" * 201 not in reply
    # an ordinary bad ref is still shown whole
    assert "'ep-12'" in json.loads(engine.handle_tool_call("recall", {"ref": "ep-12"}))["error"]


# ── 5: max_chars is a constant ───────────────────────────────────────────────

def test_max_chars_is_a_constant_and_query_prefix_stays_a_setting(monkeypatch):
    from plugins.context_engine.ctxpkg.compaction import load_settings

    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"embed": {
        "url": "http://127.0.0.1:9", "model": "some-model", "max_chars": 50, "query_prefix": "Query: "}}})
    settings = load_settings().embed

    assert embed_module.MAX_CHARS == 8_000
    assert not hasattr(settings, "max_chars")
    assert settings.query_prefix == "Query: "
    assert len(embed_module.entry_text("s", [], "x" * 20_000)) == len("s\n") + 3_000 + 1 + 1_000
    assert len(embed_module.entry_text("s" * 20_000, [], "x")) == 8_000

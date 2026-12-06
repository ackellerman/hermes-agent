"""Fixes from the review of steps 9 to 11 (offload levels, the net, whole episodes) and of the 6-8 fixes.

F1  Every summary passes the host's redaction before it is written: blocks.jsonl, index.jsonl, index.db and the
    embedding input; the reindex redacts what it indexes and embeds, and leaves the files alone.
F2  An embedding request has a wall-clock deadline: a server that trickles bytes cannot hold a compaction.
F3  A ``/bg`` agent of the TUI or Desktop (``bg_<hex6>``) is machine-paced like the gateway's and the CLI's.
Notes: the warm figure under a host trigger below 200,000; the no-op flag is reset; the role and call-id half
of the row alignment; a detached fork that is started again; ``budget_spent``; the net does not wait for a
locked index.

Every HTTP call goes to a server this file starts on a loopback port.
"""

from __future__ import annotations

import json
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from agent.context_compressor import ContextCompressor
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import embed as embed_module
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import reindex as reindex_module
from plugins.context_engine.ctxpkg import scope as scope_module
from plugins.context_engine.ctxpkg import search as search_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
MODEL = "fake-embed"
# Built here so that no literal credential sits in this file.
TOKEN = "ghp_" + "a1B2c3D4e5" * 4
PASSWORD = "hunter2" + "secretpass"
URL = "https://deploy:" + PASSWORD + "@example.com/repo.git"
NEEDLES = (TOKEN, PASSWORD, TOKEN.lower(), ("a1B2c3D4e5" * 4).lower())


class _Llm:
    def __init__(self):
        self.fail = False
        self.echo = ""

    def __call__(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        if self.fail:
            raise RuntimeError("the summariser is down")
        if "one-line summaries" in prompt:
            refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
            text = "\n".join(f"{ref}: ran the step{self.echo}" for ref in refs)
        else:
            text = "## Summary\nThe earlier turns ran the checks. Next: carry on."
        return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


@pytest.fixture
def llm(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    fake = _Llm()
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    monkeypatch.setattr(auxiliary_client, "call_llm", fake)
    monkeypatch.setattr(compressor_module, "call_llm", fake)
    return fake


def _engine(host=500_000, session=SESSION, platform="discord"):
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 1_000_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._threshold_tokens = host
    engine.on_session_start(session, platform=platform)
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


def _transcript(turns, first_line=None):
    rows = [_msg("system", "You are a test driver.")]
    for index in range(1, turns + 1):
        opening = first_line if first_line and index >= 3 else f"please run the step {index} check"
        rows.append(_msg("user", f"turn {index}: {opening}"))
        for round_index in range(2):
            call_id = f"c{index}-{round_index}"
            rows.append(_msg("assistant", None, [{"id": call_id, "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": f"cmd {index} {round_index}"})}}]))
            rows.append(_msg("tool", f"result {index}-{round_index} " + "y" * 300, tool_call_id=call_id))
        rows.append(_msg("assistant", f"answer {index}: done"))
    return rows


def _base(tmp_path):
    return tmp_path / "ctxpkg"


def _leaks(tmp_path, names=("blocks.jsonl", "index.jsonl", "index.db")):
    """``[file, needle]`` for every store file of *names* (and the index's WAL) that holds a credential."""
    found = []
    for path in sorted(_base(tmp_path).rglob("*")):
        if path.is_file() and (path.name in names or path.name.startswith("index.db")):
            raw = path.read_bytes()
            found += [[str(path.relative_to(tmp_path)), needle] for needle in NEEDLES
                      if needle.encode() in raw or needle.encode() in raw.lower()]
    return found


def _index_rows(tmp_path):
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        rows = connection.execute("SELECT summary, ids FROM entries").fetchall()
        hits = connection.execute("SELECT count(*) FROM entries_fts WHERE entries_fts MATCH ?",
                                  ('"' + ("a1B2c3D4e5" * 4) + '"',)).fetchone()[0]
        hits += connection.execute("SELECT count(*) FROM entries_fts WHERE entries_fts MATCH ?",
                                   ('"' + PASSWORD + '"',)).fetchone()[0]
    return rows, hits


def _capture_embedding(monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(embed_module, "_request", lambda settings, text, timeout: sent.append(text) or [1.0, 0.0])
    monkeypatch.setattr(config_module, "load_config_readonly",
                        lambda: {"ctxpkg": {"embed": {"url": "http://127.0.0.1:9", "model": MODEL}}})
    return sent


# ── F1: summaries are redacted ───────────────────────────────────────────────

def test_a_summary_that_quotes_a_token_leaves_none_in_the_store_or_the_embedding_input(llm, tmp_path, monkeypatch):
    sent = _capture_embedding(monkeypatch)
    llm.echo = f" with token {TOKEN} and remote {URL}"
    engine = _engine()

    result = engine.compress(_transcript(14), current_tokens=250_000, force=True)

    assert engine.store.refs(), "the fixture wrote no episode"
    assert (_base(tmp_path) / SESSION / "blocks.jsonl").exists() and (_base(tmp_path) / SESSION / "index.jsonl").exists()
    assert _leaks(tmp_path) == []
    rows, hits = _index_rows(tmp_path)
    assert hits == 0 and not [row for row in rows if any(needle in json.dumps(row) for needle in NEEDLES)]
    assert sent and not [text for text in sent if any(needle in text for needle in NEEDLES)]
    assert not [message for message in result if any(needle in str(message.get("content")) for needle in NEEDLES)], (
        "the block the prompt carries holds the credential")
    # the summary is still a summary
    assert all("ran the step" in row["summary"] for row in engine.store.index())


def test_with_the_summariser_down_a_token_in_the_first_user_line_leaves_none(llm, tmp_path, monkeypatch):
    sent = _capture_embedding(monkeypatch)
    llm.fail = True
    engine = _engine()

    engine.compress(_transcript(14, first_line=f"deploy with {TOKEN} to {URL} now"), current_tokens=250_000,
                    force=True)

    rows = engine.store.index()
    assert rows and any("deploy with" in row["summary"] for row in rows), "the mechanical line was not used"
    assert _leaks(tmp_path) == []
    assert _index_rows(tmp_path)[1] == 0
    assert sent and not [text for text in sent if any(needle in text for needle in NEEDLES)]
    # the episode files were already clean (step 11)
    assert not [path for path in _base(tmp_path).rglob("ep-*.md") if TOKEN in path.read_text(encoding="utf-8")]


def test_the_stores_own_write_redacts_a_summary_whoever_calls_it(llm, tmp_path):
    store = EpisodeStore.for_session(SESSION, None)

    store.write_episode("a clean body", turn_first=1, turn_last=1, summary=f"pushed with {TOKEN}")

    assert _leaks(tmp_path) == [] and TOKEN not in json.dumps(store.index())
    assert store.index()[0]["summary"].startswith("pushed with ")


def test_a_reindex_of_an_old_file_that_holds_a_token_indexes_and_embeds_none(llm, tmp_path, monkeypatch):
    sent = _capture_embedding(monkeypatch)
    lineage = _base(tmp_path) / "20261101_000000_cccccccc"
    lineage.mkdir(parents=True)
    body = f"user: push the release with {TOKEN}\nassistant: pushed to {URL}\n" + "padding line\n" * 50
    (lineage / "ep-0001.md").write_text(body, encoding="utf-8")
    (lineage / "ep-0002.md").write_text(f"user: second with {TOKEN}\nassistant: ok\n", encoding="utf-8")
    (lineage / "index.jsonl").write_text(json.dumps({
        "chars": len(body), "created_at": 1_790_000_000.0, "ids": [TOKEN, "/srv/release.py"], "ref": "ep-0001",
        "summary": f"pushed the release with {TOKEN}", "turn_first": 1, "turn_last": 1}) + "\n")
    settings = embed_module.EmbedSettings(url="http://127.0.0.1:9", model=MODEL)

    answer = reindex_module.reindex(_base(tmp_path), apply=True, embed_settings=settings)

    assert (answer["added"], answer["failed"]) == (2, [])
    assert _leaks(tmp_path, names=("index.db",)) == []
    rows, hits = _index_rows(tmp_path)
    assert hits == 0 and not [row for row in rows if any(needle in json.dumps(row) for needle in NEEDLES)]
    assert any("/srv/release.py" in row[1] for row in rows) and all(row[0].strip() for row in rows)
    assert len(sent) == 2 and not [text for text in sent if any(needle in text for needle in NEEDLES)]
    assert index_module.match(_base(tmp_path), "release pushed"), "the redacted entry is no longer found"
    # the files on disk are left as they were
    assert (lineage / "ep-0001.md").read_text(encoding="utf-8") == body


# ── F2: a wall-clock deadline for every embedding request ────────────────────

class _Trickle:
    """A server that reads the request and then sends one byte every 0.8 s: in the headers or in the body."""

    def __init__(self, where):
        self.where = where
        self.stop = threading.Event()
        self.listener = socket.socket()
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.listener.settimeout(0.2)
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"
        self.connections = 0
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while not self.stop.is_set():
            try:
                connection, _ = self.listener.accept()
            except OSError:
                continue
            self.connections += 1
            threading.Thread(target=self._answer, args=(connection,), daemon=True).start()

    def _answer(self, connection):
        try:
            connection.settimeout(2.0)
            data = b""
            while b"\r\n\r\n" not in data:
                data += connection.recv(65536)
            body = json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}).encode() + b" " * 400
            head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)
            slow, fast = (head, b"") if self.where == "headers" else (body, head)
            connection.sendall(fast)
            for index in range(len(slow)):
                if self.stop.is_set():
                    break
                connection.sendall(slow[index:index + 1])
                time.sleep(0.8)
        except OSError:
            pass
        finally:
            connection.close()

    def close(self):
        self.stop.set()
        self.listener.close()


@pytest.fixture
def trickle():
    made = []

    def make(where):
        made.append(_Trickle(where))
        return made[-1]

    yield make
    for server in made:
        server.close()


def _timed(call, give_up=14.0):
    """``(answer, seconds)`` of *call*, run in a thread so that a hold of minutes fails here in *give_up* s."""
    box: dict = {}

    def run():
        try:
            box["answer"] = call()
        except Exception as exc:
            box["answer"] = exc

    started = time.monotonic()
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(give_up)
    took = time.monotonic() - started
    assert not worker.is_alive(), f"still held after {took:.0f}s"
    return box["answer"], took


def _rows(count=6):
    store = EpisodeStore.for_session(SESSION, None)
    for number in range(count):
        store.write_episode(f"body number {number}", turn_first=number, turn_last=number)
    return store


@pytest.mark.parametrize("where", ["body", "headers"])
def test_a_trickling_server_cannot_hold_a_compactions_embedding_past_six_seconds(llm, tmp_path, trickle, where):
    server = trickle(where)
    _rows()
    settings = embed_module.EmbedSettings(url=server.url, model=MODEL)
    assert (embed_module.MISSING_TIMEOUT_SECONDS, embed_module.MISSING_BUDGET_SECONDS) == (5.0, 5.0)

    answer, took = _timed(lambda: embed_module.embed_missing(_base(tmp_path), settings))

    assert took < 6.0, f"embed_missing was held {took:.1f}s by a server trickling its {where}"
    assert took > 4.0 and server.connections >= 1, "the fixture never reached the deadline"
    assert answer["embedded"] == 0 and answer["budget_spent"] is True and answer["failed"] is False


@pytest.mark.parametrize("where", ["body", "headers"])
def test_the_deadline_is_the_callers_whatever_its_limits_are(llm, tmp_path, trickle, where):
    """The reindex passes 30 s a request and 900 s in all through the same function: the limits named are kept."""
    server = trickle(where)
    _rows()
    settings = embed_module.EmbedSettings(url=server.url, model=MODEL)

    # the budget is the shorter one: the request is cut at the budget
    answer, took = _timed(lambda: embed_module.embed_missing(_base(tmp_path), settings, limit=1_000_000,
                                                             timeout=30.0, budget=2.0))
    assert 1.8 < took < 3.0, f"timeout 30 s and budget 2 s took {took:.1f}s"
    assert answer["embedded"] == 0 and answer.get("budget_spent") is True
    # the request timeout is the shorter one: the pass stops at that failure
    answer, took = _timed(lambda: embed_module.embed_missing(_base(tmp_path), settings, timeout=1.0, budget=30.0))
    assert 0.8 < took < 2.0, f"timeout 1 s took {took:.1f}s"
    assert answer["embedded"] == 0 and answer["failed"] is True and "within 1.0 s" in answer["error"]
    answer, took = _timed(lambda: embed_module.embed_text(settings, "one request", 1.0))
    assert isinstance(answer, embed_module.EmbedError) and took < 2.0


def test_the_reindex_embeds_under_its_own_two_limits(llm, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(embed_module, "embed_missing",
                        lambda base, settings, **kwargs: calls.append(kwargs) or {"status": "ok", "embedded": 0,
                                                                                    "failed": False})
    _rows(1)

    reindex_module.reindex(_base(tmp_path), apply=True,
                           embed_settings=embed_module.EmbedSettings(url="http://127.0.0.1:9", model=MODEL))

    assert (reindex_module.EMBED_TIMEOUT_SECONDS, reindex_module.EMBED_BUDGET_SECONDS) == (30.0, 900.0)
    assert [(call["timeout"], call["budget"]) for call in calls] == [(30.0, 900.0)]


def test_a_trickling_server_cannot_hold_a_search(llm, tmp_path, trickle):
    server = trickle("body")
    store = _rows(2)
    store.write_episode("the kitten slept", turn_first=9, turn_last=9)
    settings = embed_module.EmbedSettings(url=server.url, model=MODEL)

    answer, took = _timed(lambda: search_module.search(_base(tmp_path), "kitten", settings=settings))

    assert took < embed_module.QUERY_TIMEOUT_SECONDS + 1.0, f"a search took {took:.1f}s"
    assert answer["mode"] == "keyword" and [row["ref"] for row in answer["results"]] == ["ep-0003"]


def test_a_spent_budget_is_reported_on_the_exit_before_a_request(llm, tmp_path):
    _rows(3)
    settings = embed_module.EmbedSettings(url="http://127.0.0.1:9", model=MODEL)

    answer = embed_module.embed_missing(_base(tmp_path), settings, budget=0.0)

    assert answer == {"status": "ok", "embedded": 0, "failed": False, "budget_spent": True}


# ── F3: both shapes of a /bg session id ──────────────────────────────────────

@pytest.mark.parametrize("session_id", ["bg_101500_a1b2c3", "bg_41a3d0"])
@pytest.mark.parametrize("platform", ["discord", "tui", "cli"])
def test_a_bg_agent_of_any_surface_is_machine_paced(llm, session_id, platform):
    engine = _engine(session=session_id, platform=platform)

    assert scope_module.background_session(session_id) is True
    assert engine.scope_interactive is False
    assert engine.threshold_tokens == 500_000, "a /bg agent got the interactive offload level"


@pytest.mark.parametrize("session_id", ["bg", "bg_", "bg_41a3d", "bg_41a3d0f", "bg_notes1", "bg_41A3D0", "xbg_41a3d0",
                                        "bg_1015_a1b2c3", SESSION])
def test_other_ids_are_not_taken_for_a_bg_agent(llm, session_id):
    assert scope_module.background_session(session_id) is False
    assert _engine(session=session_id, platform="tui").scope_interactive is True


# ── notes ────────────────────────────────────────────────────────────────────

def _spy_builtin(monkeypatch):
    calls = []

    def builtin(self, messages, *args, **kwargs):
        calls.append(len(messages))
        return messages[:1] + [_msg("user", "[summary]")] + messages[-2:]

    monkeypatch.setattr(ContextCompressor, "compress", builtin)
    return calls


def _events(tmp_path):
    path = _base(tmp_path) / "index.db"
    if not path.exists():
        return []
    with closing(sqlite3.connect(str(path))) as connection:
        return connection.execute("SELECT reason FROM events WHERE action='native_fallback'").fetchall()


def test_the_warm_figure_follows_a_host_trigger_under_200000(llm, tmp_path, monkeypatch):
    engine = _engine(host=150_000)
    builtin = _spy_builtin(monkeypatch)
    short = [_msg("system", "You are a test driver."), _msg("user", "hello, are you there?"),
             _msg("assistant", "yes: tell me the first step")]    # nothing to cut: a structural no-op
    assert engine._warm_threshold() == 150_000

    engine.compress(list(short), current_tokens=149_999)
    assert builtin == [] and _events(tmp_path) == [], "a no-op under the warm figure went to the net"
    engine.compress(list(short), current_tokens=160_000)

    assert builtin == [len(short)] and len(_events(tmp_path)) == 1, (
        "a no-op at 160,000 with a host trigger of 150,000 did not go to the net")


def test_a_no_op_does_not_send_the_next_good_compaction_to_the_net(llm, tmp_path, monkeypatch):
    engine = _engine()
    builtin = _spy_builtin(monkeypatch)

    engine.compress([_msg("system", "You are a test driver."), _msg("user", "hello, are you there?"),
                     _msg("assistant", "yes: tell me the first step")],
                    current_tokens=150_000)                  # a no-op under the warm figure: it stands
    assert builtin == [] and engine._episode_no_op
    long = _transcript(14)
    result = engine.compress(list(long), current_tokens=250_000, force=True)

    assert builtin == [] and _events(tmp_path) == [], "a stale no-op flag sent a good compaction to the net"
    assert len(result) < len(long) and engine.store.refs()


def test_rows_of_equal_count_that_differ_in_role_or_call_id_are_not_lined_up(llm, caplog):
    engine = _engine()
    pruned = [_msg("user", "u"), _msg("assistant", None, [{"id": "a", "type": "function", "function": {
        "name": "terminal", "arguments": "{}"}}]), _msg("tool", "stub", tool_call_id="a"), _msg("assistant", "done")]
    whole = [dict(row) for row in pruned]
    whole[2] = _msg("tool", "the whole output", tool_call_id="a")

    assert engine._whole_span(whole, pruned, 0, 4) == whole

    other_id = [dict(row) for row in whole]
    other_id[2] = _msg("tool", "the whole output", tool_call_id="b")
    other_role = [dict(row) for row in whole]
    other_role[3] = _msg("user", "done")
    with caplog.at_level("WARNING"):
        for wrong in (other_id, other_role):
            span = engine._whole_span(wrong, pruned, 0, 4)
            assert span == pruned and all(a is b for a, b in zip(span, pruned)), "misaligned rows were stored"
    assert len([record for record in caplog.records if "un-pruned" in record.getMessage()]) == 2


def test_a_detached_fork_that_is_started_again_does_no_interactive_work(llm, tmp_path, monkeypatch):
    engine = _engine()
    engine.bind_session_state(session_db=None, session_id="")           # the host detaches a fork
    assert engine.scope_interactive is False
    seen = []
    real = type(engine)._sweep_store

    def sweep(self, *args, **kwargs):
        seen.append(self.scope_interactive)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(type(engine), "_sweep_store", sweep)

    engine.on_session_start("", platform="discord")

    assert engine.scope_interactive is False
    assert True not in seen, "the fork read as interactive while its session start ran"
    assert engine._detached is True


_HOLDER = """
import sqlite3, sys, time
connection = sqlite3.connect(sys.argv[1], isolation_level=None)
connection.execute("BEGIN IMMEDIATE")
print("held", flush=True)
time.sleep(float(sys.argv[2]))
connection.execute("ROLLBACK")
"""


def test_the_net_does_not_wait_for_a_locked_index(llm, tmp_path, monkeypatch):
    seed = EpisodeStore.for_session("20251201_000000_cccccccc", None)
    seed.write_episode("a body", turn_first=1, turn_last=1)
    engine = _engine()
    builtin = _spy_builtin(monkeypatch)

    def refuse(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(EpisodeStore, "write_episode", refuse)
    script = tmp_path / "holder.py"
    script.write_text(_HOLDER)
    holder = subprocess.Popen([sys.executable, "-B", str(script), str(_base(tmp_path) / "index.db"), "30"],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        times = []
        for _ in range(2):
            started = time.monotonic()
            result = engine.compress(_transcript(14), current_tokens=250_000, force=True)
            times.append(time.monotonic() - started)
            assert result
    finally:
        holder.kill()
        holder.wait(timeout=10)

    assert len(builtin) == 2, "the net did not run"
    assert times[0] < 2.0, f"the net waited {times[0]:.2f}s for a locked index"
    assert times[1] < 1.0 and engine.store._index_locked is True, "the lock was not remembered on the engine"

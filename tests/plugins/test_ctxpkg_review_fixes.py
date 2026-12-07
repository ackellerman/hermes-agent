"""Fixes from the review of the entry life and the sweep (context store, steps 4 and 5).

F1  the sweep removes expired episode files and their index rows and nothing else: a lineage directory and
    its ``index.jsonl``, ``blocks.jsonl`` and ``warm.json`` stay, so a ref is never handed out twice.
F2  a locked ``index.db`` costs a compaction one busy timeout in total, and a sweep half a second at most.
(a) a degrade never lengthens a life.   (b) a degrade reason needs three distinct words.
(d) the boundaries and guards the reviewer's mutation run found unguarded.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import life
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg import sweep as sweep_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

IDLE = "20260101_000000_aaaaaaaa"
BUSY = "20260102_000000_bbbbbbbb"
DAY = 86_400.0
T0 = 1_800_000_000.0
REASON = "superseded by the corrected run in ep-0009"


def day(number: float) -> float:
    return T0 + number * DAY


def _store(tmp_path, monkeypatch, lineage=IDLE):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    return EpisodeStore.for_session(lineage, None)


def _base(tmp_path):
    return tmp_path / "ctxpkg"


def _write(store, word, created_day=0.0):
    return store.write_episode(f"body with the word {word}", turn_first=1, turn_last=1,
                               summary=f"summary {word}", created_at=day(created_day))


def _query(tmp_path, sql, params=()):
    with closing(sqlite3.connect(f"file:{_base(tmp_path) / 'index.db'}?mode=ro", uri=True)) as connection:
        return connection.execute(sql, params).fetchall()


def _expiry(tmp_path, ref="ep-0001", lineage=IDLE):
    (value,), = _query(tmp_path, "SELECT expires_at FROM entries WHERE lineage=? AND ref=?", (lineage, ref))
    return value


# ── F1: the sweep never removes a lineage directory ──────────────────────────

def test_after_every_episode_of_an_idle_lineage_is_swept_its_next_ref_is_above_every_ref_issued(
        tmp_path, monkeypatch):
    idle = _store(tmp_path, monkeypatch, IDLE)
    issued = [_write(idle, f"word{number}") for number in range(3)]
    idle.append_block("[ctxpkg references ep-0001..ep-0003]\nthe block an old prompt still carries")
    idle.bump_turn()
    busy = _store(tmp_path, monkeypatch, BUSY)
    _write(busy, "liveword", created_day=25)

    # another session's sweep, 31 days later: every episode of the idle lineage has expired
    result = sweep_module.sweep(_base(tmp_path), now=day(31), session_id=BUSY)

    assert result == {"status": "ok", "removed": 3, "refused": 0, "failed": 0}
    assert sorted(path.name for path in idle.root.iterdir()) == ["blocks.jsonl", "index.jsonl", "warm.json"]
    assert idle.blocks() == ["[ctxpkg references ep-0001..ep-0003]\nthe block an old prompt still carries"]
    assert [row["ref"] for row in idle.index()] == issued
    assert idle.current_turn() == 1
    # a fresh store object for the same lineage, as the idle session's next compaction resolves one
    again = EpisodeStore.for_session(IDLE, None)
    assert again.take_refs(1) == ["ep-0004"]
    new = again.write_episode("NEW unrelated content", turn_first=9, turn_last=9, created_at=day(31))
    assert new == "ep-0005" and new not in issued
    assert all(again.read(ref) is None for ref in issued), "an old ref reads new content"
    assert life.entry(_base(tmp_path), IDLE, "ep-0001", now=day(31)) is None
    assert sweep_module.expired(_base(tmp_path), IDLE, "ep-0001")["expires_at"] == day(30)


_RACE = """
import json, sys, time
from pathlib import Path
role, home, lineage, seconds = sys.argv[1], Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg import sweep
from plugins.context_engine.ctxpkg.store import EpisodeStore
store_module.get_hermes_home = lambda: home
# Both processes start the race together (a barrier after the imports) and each runs until the OTHER is done,
# so a starved machine slows the race down but cannot make it not happen. The cap is a safety net only.
Path(home).mkdir(parents=True, exist_ok=True)
(Path(home) / f"ready-{role}").write_text("1")
peer = "sweeper" if role == "writer" else "writer"
cap = time.monotonic() + 100
while not (Path(home) / f"ready-{peer}").exists() and time.monotonic() < cap:
    time.sleep(0.01)
end = time.monotonic() + seconds
done, errors, number = 0, [], 0
if role == "writer":
    store = EpisodeStore.for_session(lineage, None)
    while (time.monotonic() < end or done < 12) and time.monotonic() < cap:
        try:
            # created 40 days ago: expired the moment it is written, so the sweeper takes it at once
            store.write_episode("racing body", turn_first=1, turn_last=1, created_at=time.time() - 40 * 86400)
            done += 1
        except Exception as exc:
            errors.append(type(exc).__name__ + ": " + str(exc)[:120])
    (Path(home) / "writer-done").write_text("1")
else:
    while (time.monotonic() < end or not (Path(home) / "writer-done").exists()) and time.monotonic() < cap:
        number += 1
        result = sweep.sweep(home / "ctxpkg", now=time.time() + number * 90000.0)
        done += int(result.get("removed") or 0)
print(json.dumps([done, errors]))
"""


def test_a_writer_racing_the_sweep_in_the_same_lineage_gets_no_error(tmp_path):
    """Two real processes: one writes already-expired episodes into a lineage, the other sweeps it."""
    worker = tmp_path / "race_worker.py"
    worker.write_text(_RACE)
    home = tmp_path / "home"
    repo = Path(store_module.__file__).resolve().parents[3]
    first = EpisodeStore(home / "ctxpkg" / IDLE)
    first.write_episode("seed", turn_first=1, turn_last=1, created_at=time.time() - 40 * DAY)
    # The worker script lives in tmp_path, so its sys.path[0] is not the checkout: name the checkout
    # explicitly rather than relying on a PYTHONPATH the runner happened to forward.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(repo), os.environ.get("PYTHONPATH", "")) if p)}
    processes = [subprocess.Popen([sys.executable, "-B", str(worker), role, str(home), IDLE, "4"], cwd=str(repo),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
                 for role in ("writer", "sweeper")]
    outputs = [process.communicate(timeout=120) for process in processes]

    assert [process.returncode for process in processes] == [0, 0], outputs
    (written, errors), (swept, _) = (json.loads(out.strip().splitlines()[-1]) for out, _ in outputs)
    assert errors == [], f"{len(errors)} of {written + len(errors)} writes failed: {errors[:3]}"
    assert written > 5 and swept > 0, f"the race did not happen: written={written} swept={swept}"
    refs = [row["ref"] for row in first.index()]
    assert len(refs) == len(set(refs)) == written + 1, "a ref was handed out twice"


def test_the_sweep_has_no_code_that_removes_a_directory():
    source = Path(sweep_module.__file__).read_text(encoding="utf-8")

    assert "rmdir" not in source and "rmtree" not in source and "_remove_directory" not in source
    assert not hasattr(sweep_module, "_remove_directory")


# ── F2: a locked database costs one timeout, and a sweep half a second ───────

def _msg(role, text=None, tool_calls=None, tool_call_id=None):
    message = {"role": role}
    if text is not None:
        message["content"] = text
    if tool_calls:
        message["tool_calls"] = tool_calls
    if tool_call_id is not None:
        message["tool_call_id"] = tool_call_id
    return message


def _transcript(turns):
    rows = [_msg("system", "You are a test driver.")]
    for index in range(1, turns + 1):
        rows.append(_msg("user", f"turn {index}: please run the step {index} check"))
        for round_index in range(2):
            call_id = f"c{index}-{round_index}"
            rows.append(_msg("assistant", None, [{"id": call_id, "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": f"cmd {index} {round_index}"})}}]))
            rows.append(_msg("tool", f"result {index}-{round_index} " + "y" * 300, tool_call_id=call_id))
        rows.append(_msg("assistant", f"answer {index}: done"))
    return rows


def _fake_llm(**kwargs):
    prompt = kwargs["messages"][0]["content"]
    if "one-line summaries" in prompt:
        refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
        text = "\n".join(f"{ref}: did the step and passed" for ref in refs)
    else:
        text = "goal: ship the fixes. next: run the tests."
    return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


def _engine(tmp_path, monkeypatch, lineage=BUSY):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    monkeypatch.setattr(auxiliary_client, "call_llm", _fake_llm)
    monkeypatch.setattr(compressor_module, "call_llm", _fake_llm)
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._session_id = lineage
    engine._threshold_tokens = 100_000
    return engine


def test_with_a_locked_index_one_compaction_pays_one_timeout_and_a_later_sweep_under_a_second(tmp_path, monkeypatch):
    """The real 5-second write timeout: nothing here is patched shorter."""
    assert index_module.BUSY_TIMEOUT_MS == 5000
    old = _store(tmp_path, monkeypatch, IDLE)
    old.write_episode("an expired body", turn_first=1, turn_last=1, created_at=time.time() - 31 * DAY)
    engine = _engine(tmp_path, monkeypatch)
    holder = sqlite3.connect(str(_base(tmp_path) / "index.db"), isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        compressed = engine.compress(_transcript(10), current_tokens=150_000, force=True)
        compaction_took = time.monotonic() - started
        written = engine.store.refs()

        started = time.monotonic()
        engine._sweep_store()
        sweep_took = time.monotonic() - started
        started = time.monotonic()
        engine.on_session_start(BUSY)
        start_took = time.monotonic() - started
        started = time.monotonic()
        direct = sweep_module.sweep(_base(tmp_path))
        direct_took = time.monotonic() - started
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    assert compressed and len(written) > 1, "the compaction did not write its episodes"
    assert 4.5 < compaction_took < 6.0, f"a compaction under a locked index took {compaction_took:.2f}s"
    assert sweep_took < 1.0, f"the next sweep under the lock took {sweep_took:.2f}s"
    assert start_took < 1.0, f"a session start under the lock took {start_took:.2f}s"
    assert direct == {"status": "error"} and direct_took < 1.0
    assert sweep_module.BUSY_TIMEOUT_MS <= 500
    # nothing was lost for good: the lock gone, the sweep runs and removes the expired entry
    assert sweep_module.sweep(_base(tmp_path))["removed"] == 1


def test_a_store_that_saw_the_index_locked_gets_no_sweep_and_no_embedding_in_that_call(tmp_path, monkeypatch):
    from plugins.context_engine.ctxpkg import embed as embed_module
    from plugins.context_engine.ctxpkg.compaction import load_settings

    monkeypatch.setattr(config_module, "load_config_readonly",
                        lambda: {"ctxpkg": {"embed": {"url": "http://127.0.0.1:9", "model": "some-model"}}})
    engine = _engine(tmp_path, monkeypatch)
    monkeypatch.setattr(config_module, "load_config_readonly",
                        lambda: {"ctxpkg": {"embed": {"url": "http://127.0.0.1:9", "model": "some-model"}}})
    calls = []
    monkeypatch.setattr(sweep_module, "sweep", lambda *args, **kwargs: calls.append("sweep") or {"status": "ok"})
    monkeypatch.setattr(embed_module, "embed_missing",
                        lambda *args, **kwargs: calls.append("embed") or {"status": "ok", "embedded": 0})
    settings = load_settings()
    assert settings.embed.enabled

    locked = engine.store
    locked._index_locked = True
    engine._embed_missing(locked, settings)
    engine._sweep_store(locked)
    assert calls == []

    # The engine remembers the lock for 60 seconds (review of steps 6 to 8): the next store object it
    # resolves is still held off, and one whose memory has ended is not.
    again = engine.store
    assert again is not locked and again._index_locked is True
    engine._embed_missing(again, settings)
    engine._sweep_store(again)
    assert calls == []

    again._index_locked = False
    free = engine.store
    engine._embed_missing(free, settings)
    engine._sweep_store(free)
    assert calls == ["embed", "sweep"]


# ── (a) a degrade never lengthens a life ─────────────────────────────────────

def test_a_degrade_never_lengthens_a_life(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    base = _base(tmp_path)
    nearly, flagged, recalled, permanent = (_write(store, word) for word in ("one", "two", "three", "four"))
    life.mark(base, IDLE, flagged, "flag", now=day(5))                      # expires day 95
    life.recall(base, IDLE, recalled, now=day(10))
    life.recall(base, IDLE, recalled, now=day(11))                          # expires day 101
    life.mark(base, IDLE, permanent, "permanent", now=day(5))

    # a normal entry one day from its end keeps that end: day 30, not day 59
    answer = life.mark(base, IDLE, nearly, "normal", reason=REASON, now=day(29))
    assert answer["new"]["expires_at"] == day(30) and _expiry(tmp_path, nearly) == day(30)
    # a longer life is cut to 30 days from now
    assert life.mark(base, IDLE, flagged, "normal", reason=REASON, now=day(29))["new"]["expires_at"] == day(59)
    assert life.mark(base, IDLE, recalled, "normal", reason=REASON, now=day(80))["new"]["expires_at"] == day(101)
    # a permanent entry has no current expiry: 30 days from now
    assert life.mark(base, IDLE, permanent, "normal", reason=REASON, now=day(200))["new"]["expires_at"] == day(230)
    details = [json.loads(detail) for (detail,) in _query(
        tmp_path, "SELECT detail FROM events WHERE action='degrade' ORDER BY id")]
    assert [(d["old_expires_at"], d["new_expires_at"]) for d in details] == [
        (day(30), day(30)), (day(95), day(59)), (day(101), day(101)), (None, day(230))]
    assert all(new <= old for old, new in ((d["old_expires_at"], d["new_expires_at"]) for d in details)
               if old is not None)


# ── (b) a degrade reason needs three distinct words ──────────────────────────

@pytest.mark.parametrize("reason", [
    "a" * 20, "." * 40, "a" + " " * 18 + "b", "wrong wrong wrong wrong wrong", "superseded\tsuperseded\nSUPERSEDED",
    "x" * 30 + " y", "no-spaces-in-this-reason-at-all",
])
def test_a_reason_with_fewer_than_three_distinct_words_is_refused(tmp_path, monkeypatch, reason):
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "one")
    life.mark(_base(tmp_path), IDLE, ref, "flag", now=day(5))
    events = _query(tmp_path, "SELECT count(*) FROM events")

    answer = life.mark(_base(tmp_path), IDLE, ref, "normal", reason=reason, now=day(6))

    assert answer["status"] == "refused" and "reason" in answer["error"] and "words" in answer["error"]
    assert _expiry(tmp_path, ref) == day(95)
    assert _query(tmp_path, "SELECT count(*) FROM events") == events


def test_a_reason_of_three_distinct_words_and_twenty_characters_is_accepted(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "one")
    life.mark(_base(tmp_path), IDLE, ref, "flag", now=day(5))

    assert life.mark(_base(tmp_path), IDLE, ref, "normal", reason="wrong path, superseded", now=day(6))[
        "status"] == "ok"
    assert life.MIN_REASON_WORDS == 3 and life.MIN_REASON_CHARS == 20
    assert _query(tmp_path, "SELECT reason FROM events WHERE action='degrade'") == [("wrong path, superseded",)]


# ── (d) the boundaries the mutation run found unguarded ──────────────────────

def test_at_exactly_its_expiry_an_entry_is_gone_from_reads_and_taken_by_the_sweep(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "edgeword")
    base = _base(tmp_path)
    before, at = day(30) - 1, day(30)

    assert life.entry(base, IDLE, ref, now=before) is not None
    assert [row["ref"] for row in index_module.match(base, "edgeword", now=before)] == [ref]
    assert life.state(base, IDLE, ref, now=before)["status"] == "live"
    assert sweep_module.sweep(base, now=before) == {"status": "ok", "removed": 0, "refused": 0, "failed": 0}

    assert life.entry(base, IDLE, ref, now=at) is None
    assert index_module.match(base, "edgeword", now=at) == []
    assert life.state(base, IDLE, ref, now=at)["status"] == "expired"
    assert life.recall(base, IDLE, ref, now=at)["status"] == "expired"
    assert life.mark(base, IDLE, ref, "permanent", now=at)["status"] == "expired"
    # the first sweep was one second ago: force the second past the daily throttle by its own clock
    assert sweep_module.sweep(base, now=at + DAY)["removed"] == 1


def test_the_sweep_takes_an_entry_at_exactly_its_expiry(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "edgeword")
    later = _write(store, "laterword", created_day=0.001)

    assert sweep_module.sweep(_base(tmp_path), now=day(30))["removed"] == 1

    assert not (store.root / f"{ref}.md").exists() and (store.root / f"{later}.md").exists()


def test_a_flag_never_shortens_a_longer_life(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "one")
    base = _base(tmp_path)
    life.recall(base, IDLE, ref, now=day(20))
    life.recall(base, IDLE, ref, now=day(21))
    assert _expiry(tmp_path, ref) == day(111)

    answer = life.mark(base, IDLE, ref, "flag", now=day(10))     # now + 90 would be day 100

    assert answer["new"] == {"expires_at": day(111), "flagged": True, "skill": None}
    assert _expiry(tmp_path, ref) == day(111)


def test_the_row_is_kept_when_the_file_cannot_be_unlinked(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    stuck = _write(store, "stuckword")
    loose = _write(store, "looseword")
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name == f"{stuck}.md":
            raise PermissionError(13, "Permission denied", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)

    result = sweep_module.sweep(_base(tmp_path), now=day(31))

    assert result == {"status": "ok", "removed": 1, "refused": 0, "failed": 1}
    assert (store.root / f"{stuck}.md").is_file() and not (store.root / f"{loose}.md").exists()
    assert _query(tmp_path, "SELECT ref FROM entries") == [(stuck,)]
    assert _query(tmp_path, "SELECT count(*) FROM entries_fts WHERE entries_fts MATCH '\"stuckword\"'") == [(1,)]
    assert [json.loads(detail)["ref"] for (detail,) in _query(
        tmp_path, "SELECT detail FROM events WHERE action='expire'")] == [loose]
    # the next day's sweep, the file free again, takes it
    monkeypatch.setattr(Path, "unlink", real_unlink)
    assert sweep_module.sweep(_base(tmp_path), now=day(33))["removed"] == 1


def test_each_name_guard_of_the_sweep_refuses_on_its_own(tmp_path, monkeypatch):
    """Paths that resolve to themselves inside the store, so only the name rules can refuse them."""
    store = _store(tmp_path, monkeypatch)
    _write(store, "liveword", created_day=25)
    base = _base(tmp_path)
    planted = []
    for lineage, ref in (("a b", "ep-0001"), ("semi;colon", "ep-0001"), (IDLE, "ep-00001"), (IDLE, "ep-1"),
                         (IDLE, "notes")):
        (base / lineage).mkdir(exist_ok=True)
        path = base / lineage / f"{ref}.md"
        path.write_text("a file a bad row names")
        assert path.resolve() == path
        index_module.add_entry(base, lineage=lineage, ref=ref, text="planted row", created_at=day(0))
        planted.append(path)

    result = sweep_module.sweep(base, now=day(31))

    assert result == {"status": "ok", "removed": 0, "refused": 5, "failed": 0}
    assert all(path.read_text() == "a file a bad row names" for path in planted)
    assert _query(tmp_path, "SELECT count(*) FROM entries") == [(6,)]


def test_a_clock_that_went_backwards_does_not_stop_the_sweep(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    _write(store, "oneword", created_day=0)
    _write(store, "twoword", created_day=2)
    assert sweep_module.sweep(_base(tmp_path), now=day(31))["removed"] == 1
    assert sweep_module.sweep(_base(tmp_path), now=day(31) + 3600)["status"] == "skipped"

    # last_sweep_at is day 31; the clock now reads a year later, then is set back to day 31.5 (before nothing
    # new expires) and to day 30.9, one hour "before" the last sweep
    assert sweep_module.sweep(_base(tmp_path), now=day(400))["removed"] == 1
    assert sweep_module.sweep(_base(tmp_path), now=day(30.9)) == {"status": "ok", "removed": 0, "refused": 0,
                                                                  "failed": 0}

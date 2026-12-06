"""The ``ctxpkg`` sweep: the only code that deletes store files (context store, step 5).

At most once in 24 hours, after a compaction or a cold pass: an expired entry's episode file, its entry
row and its full-text row are removed and one ``expire`` event is written. A lineage directory stays when its
last episode has expired (its ref numbers are never handed out again). A row whose path resolves outside ``<home>/ctxpkg/`` is refused and nothing is
deleted. A permanent entry is never swept. The clock is injected: every call takes ``now``.

The assertions read the database with plain ``sqlite3``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import life
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

LINEAGE_A = "20260101_000000_aaaaaaaa"
LINEAGE_B = "20260102_000000_bbbbbbbb"
DAY = 86_400.0
T0 = 1_800_000_000.0


def _sweep():
    from plugins.context_engine.ctxpkg import sweep

    return sweep


def day(number: float) -> float:
    return T0 + number * DAY


def _store(tmp_path, monkeypatch, lineage=LINEAGE_A):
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


def _rows(tmp_path):
    return _query(tmp_path, "SELECT lineage, ref FROM entries ORDER BY lineage, ref")


def _fts_count(tmp_path, word):
    return _query(tmp_path, "SELECT count(*) FROM entries_fts WHERE entries_fts MATCH ?", (f'"{word}"',))[0][0]


def _expire_events(tmp_path):
    return [(entry_id, json.loads(detail)) for entry_id, detail in _query(
        tmp_path, "SELECT entry_id, detail FROM events WHERE action='expire' ORDER BY id")]


def _tree(root):
    """Every path under *root* with its bytes (or its link target), to prove nothing changed."""
    snapshot = {}
    for path in sorted(root.rglob("*")):
        key = str(path.relative_to(root))
        if path.is_symlink():
            snapshot[key] = ("link", os.readlink(path))
        elif path.is_file() and not path.name.startswith("index.db"):
            snapshot[key] = ("file", path.read_bytes())
        elif path.is_dir():
            snapshot[key] = ("dir", None)
    return snapshot


# ── an expired entry goes ────────────────────────────────────────────────────

def test_on_day_31_the_sweep_removes_the_file_and_row_and_writes_an_expire_event(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    old = _write(store, "oldword", created_day=0)
    young = _write(store, "youngword", created_day=20)
    (old_id,), = _query(tmp_path, "SELECT id FROM entries WHERE ref=?", (old,))

    result = sweep.sweep(_base(tmp_path), now=day(31), session_id="sess-1")

    assert result["status"] == "ok"
    assert result == {"status": "ok", "removed": 1, "refused": 0, "failed": 0}
    assert not (store.root / f"{old}.md").exists()
    assert (store.root / f"{young}.md").is_file()
    assert _rows(tmp_path) == [(LINEAGE_A, young)]
    assert (_fts_count(tmp_path, "oldword"), _fts_count(tmp_path, "youngword")) == (0, 1)
    assert _expire_events(tmp_path) == [(old_id, {
        "lineage": LINEAGE_A, "ref": old, "kind": "turn", "created_at": day(0), "expires_at": day(30),
        "file": "removed"})]
    assert _query(tmp_path, "SELECT session_id, reason FROM events") == [("sess-1", None)]
    assert _query(tmp_path, "SELECT value FROM meta WHERE key='last_sweep_at'") == [(repr(day(31)),)]
    assert sweep.expired(_base(tmp_path), LINEAGE_A, old) == {"lineage": LINEAGE_A, "ref": old,
                                                              "expires_at": day(30), "swept_at": day(31)}
    assert sweep.expired(_base(tmp_path), LINEAGE_A, young) is None


def test_a_permanent_entry_survives_a_sweep_on_day_400(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    kept = _write(store, "keptword")
    gone = _write(store, "goneword")
    assert life.mark(_base(tmp_path), LINEAGE_A, kept, "permanent", now=day(1))["status"] == "ok"

    result = sweep.sweep(_base(tmp_path), now=day(400))

    assert result["removed"] == 1
    assert store.read(kept) == "body with the word keptword"
    assert _rows(tmp_path) == [(LINEAGE_A, kept)]
    assert _fts_count(tmp_path, "keptword") == 1
    assert not (store.root / f"{gone}.md").exists()


def test_a_missing_file_still_loses_its_row(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "ghostword")
    _write(store, "liveword", created_day=20)
    (store.root / f"{ref}.md").unlink()

    result = sweep.sweep(_base(tmp_path), now=day(31))

    assert (result["removed"], result["failed"]) == (1, 0)
    assert _expire_events(tmp_path)[0][1]["file"] == "missing"
    assert _fts_count(tmp_path, "ghostword") == 0


# ── a path outside <home>/ctxpkg/ is refused ─────────────────────────────────

def test_a_row_whose_path_resolves_outside_the_store_is_refused_and_nothing_is_deleted(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    _write(store, "liveword", created_day=20)
    base = _base(tmp_path)
    # 1. a lineage of ".." : <home>/ctxpkg/../ep-0001.md is <home>/ep-0001.md
    (tmp_path / "ep-0001.md").write_text("outside one")
    # 2. a lineage that is a symlink to a directory outside the store
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "ep-0001.md").write_text("outside two")
    (base / "linked").symlink_to(outside, target_is_directory=True)
    # 3. an episode file that is a symlink to a file outside the store
    (tmp_path / "secret.txt").write_text("outside three")
    (store.root / "ep-0009.md").symlink_to(tmp_path / "secret.txt")
    # 4. a lineage with a separator in it, and a ref that is not ep-NNNN
    for lineage, ref in (("..", "ep-0001"), ("linked", "ep-0001"), (LINEAGE_A, "ep-0009"),
                         ("a/../..", "ep-0001"), (LINEAGE_A, "../../ep-0001")):
        assert index_module.add_entry(base, lineage=lineage, ref=ref, text="planted row",
                                      created_at=day(0)) is not None
    before_tree, before_rows = _tree(tmp_path), _rows(tmp_path)

    result = sweep.sweep(base, now=day(31))

    assert result["status"] == "ok"
    assert (result["removed"], result["refused"]) == (0, 5)
    assert _tree(tmp_path) == before_tree
    assert _rows(tmp_path) == before_rows
    assert _expire_events(tmp_path) == []
    assert (tmp_path / "ep-0001.md").read_text() == "outside one"
    assert (outside / "ep-0001.md").read_text() == "outside two"
    assert (tmp_path / "secret.txt").read_text() == "outside three"


def test_a_symlinked_store_root_is_not_swept_through(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "oldword")
    alias = tmp_path / "alias"
    alias.symlink_to(_base(tmp_path), target_is_directory=True)

    # the base itself may be reached through a link: the rule is about where a ROW's path ends up
    result = sweep.sweep(alias, now=day(31))

    assert result["removed"] == 1
    assert not (store.root / f"{ref}.md").exists()


# ── lineage directories ──────────────────────────────────────────────────────

def test_a_lineage_directory_with_one_live_episode_keeps_all_its_files(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    expired = _write(store, "oldword", created_day=0)
    live = _write(store, "liveword", created_day=20)
    store.append_block("[ctxpkg references ep-0001..ep-0002]\nblock text")
    store.bump_turn()
    only_live = _store(tmp_path, monkeypatch, LINEAGE_B)
    _write(only_live, "otherword", created_day=20)
    before_b = _tree(only_live.root)

    result = sweep.sweep(_base(tmp_path), now=day(31))

    assert result["removed"] == 1
    # the lineage keeps its live episode and every bookkeeping file; only the expired episode file went
    assert sorted(path.name for path in store.root.iterdir()) == [
        "blocks.jsonl", f"{live}.md", "index.jsonl", "warm.json"]
    assert not (store.root / f"{expired}.md").exists()
    assert [row["ref"] for row in store.index()] == [expired, live]
    # a lineage whose only episode is live is untouched, byte for byte
    assert _tree(only_live.root) == before_b


def test_a_lineage_directory_stays_when_its_last_episode_has_expired(tmp_path, monkeypatch):
    """The review of step 5 (F1): the directory holds the lineage's ref numbers and blocks, so it is kept."""
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    _write(store, "oneword", created_day=0)
    _write(store, "twoword", created_day=0.5)
    store.append_block("[ctxpkg references ep-0001..ep-0002]\nblock text")
    store.bump_turn()
    other = _store(tmp_path, monkeypatch, LINEAGE_B)
    _write(other, "liveword", created_day=20)

    result = sweep.sweep(_base(tmp_path), now=day(31))

    assert result["removed"] == 2
    assert sorted(path.name for path in store.root.iterdir()) == ["blocks.jsonl", "index.jsonl", "warm.json"]
    assert other.root.is_dir()
    assert (_base(tmp_path) / "index.db").is_file()
    assert sorted(path.name for path in _base(tmp_path).iterdir() if not path.name.startswith("index.db")) == [
        LINEAGE_A, LINEAGE_B]


def test_a_directory_with_an_episode_the_index_does_not_know_is_kept(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    _write(store, "oneword")
    (store.root / "ep-0002.md").write_text("an episode from before the index existed")
    nested = _store(tmp_path, monkeypatch, LINEAGE_B)
    _write(nested, "twoword")
    (nested.root / "subdir").mkdir()
    (nested.root / "subdir" / "keep.txt").write_text("not ours")

    result = sweep.sweep(_base(tmp_path), now=day(31))

    assert result["removed"] == 2
    assert (store.root / "ep-0002.md").read_text() == "an episode from before the index existed"
    assert (store.root / "index.jsonl").is_file()
    # a directory holding anything but regular files is left alone, bookkeeping files and all
    assert (nested.root / "subdir" / "keep.txt").read_text() == "not ours"
    assert (nested.root / "index.jsonl").is_file()


def test_the_running_sessions_lineage_directory_is_kept(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "oneword")

    result = sweep.sweep(_base(tmp_path), now=day(31))

    assert result["removed"] == 1
    assert not (store.root / f"{ref}.md").exists()
    assert (store.root / "index.jsonl").is_file()


def test_a_swept_ref_is_not_handed_out_again(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    assert [_write(store, "oneword", 20), _write(store, "twoword", 0)] == ["ep-0001", "ep-0002"]

    assert sweep.sweep(_base(tmp_path), now=day(31))["removed"] == 1

    assert store.refs() == ["ep-0001"]
    assert store.take_refs(1) == ["ep-0003"]
    assert store.write_episode("a new body", turn_first=3, turn_last=3, created_at=day(31)) == "ep-0004"


# ── at most once a day, bounded ──────────────────────────────────────────────

def test_a_second_sweep_within_24_hours_does_nothing(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    _write(store, "oneword", created_day=0)
    late = _write(store, "lateword", created_day=1.5)
    _write(store, "liveword", created_day=25)
    assert sweep.sweep(_base(tmp_path), now=day(31))["removed"] == 1
    before_tree, before_events = _tree(_base(tmp_path)), _expire_events(tmp_path)

    # "lateword" expired on day 31.5; a sweep 23 hours after the first leaves it
    result = sweep.sweep(_base(tmp_path), now=day(31) + 23 * 3600)

    assert result == {"status": "skipped", "last_sweep_at": day(31)}
    assert _tree(_base(tmp_path)) == before_tree
    assert _expire_events(tmp_path) == before_events
    assert (LINEAGE_A, late) in _rows(tmp_path)
    assert _query(tmp_path, "SELECT value FROM meta WHERE key='last_sweep_at'") == [(repr(day(31)),)]
    # reads hide it all the same, and the next day's sweep removes it
    assert index_module.match(_base(tmp_path), "lateword", now=day(31) + 23 * 3600) == []
    assert sweep.sweep(_base(tmp_path), now=day(32) + 60)["removed"] == 1
    assert not (store.root / f"{late}.md").exists()


def test_one_run_is_bounded_oldest_first(tmp_path, monkeypatch):
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    refs = [_write(store, f"word{number}", created_day=number) for number in (3, 1, 2)]
    _write(store, "liveword", created_day=25)

    result = sweep.sweep(_base(tmp_path), now=day(40), limit=2)

    assert result["removed"] == 2
    assert sweep.MAX_ROWS == 500
    # the entries created on days 1 and 2 went; the one from day 3 waits for the next run
    assert _rows(tmp_path) == [(LINEAGE_A, refs[0]), (LINEAGE_A, "ep-0004")]


# ── fail-open ────────────────────────────────────────────────────────────────

def test_a_missing_or_broken_index_answers_and_never_raises(tmp_path, monkeypatch):
    sweep = _sweep()
    base = _base(tmp_path)

    assert sweep.sweep(base, now=day(31)) == {"status": "absent"}
    assert not base.exists()
    store = _store(tmp_path, monkeypatch)
    store.ensure()
    (store.root / "ep-0001.md").write_text("an episode")
    (base / "index.db").write_bytes(b"this is not a sqlite database\n" * 200)
    before = _tree(base)

    assert sweep.sweep(base, now=day(31))["status"] == "error"
    assert sweep.expired(base, LINEAGE_A, "ep-0001") is None
    assert _tree(base) == before


# ── the engine runs it ───────────────────────────────────────────────────────

def _engine(tmp_path, monkeypatch, lineage=LINEAGE_B):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._session_id = lineage
    engine._threshold_tokens = 100_000
    return engine


def test_a_session_start_does_not_sweep_and_the_cold_pass_after_it_does(tmp_path, monkeypatch):
    """A fork is started like its parent and only detached afterwards, so nothing is swept at a start (the
    final review's F2); the cold pass and the compaction of the session run the sweep."""
    store = _store(tmp_path, monkeypatch)
    ref = _write(store, "oneword")
    engine = _engine(tmp_path, monkeypatch)
    engine.store_clock = lambda: day(31)

    engine.on_session_start(LINEAGE_B, platform="discord")
    assert (store.root / f"{ref}.md").exists() and _expire_events(tmp_path) == []

    engine.prune_tool_results_only(_transcript(3), cold_cache=True)

    assert not (store.root / f"{ref}.md").exists()
    assert _rows(tmp_path) == []
    assert [detail["ref"] for _, detail in _expire_events(tmp_path)] == [ref]
    assert _query(tmp_path, "SELECT session_id FROM events") == [(LINEAGE_B,)]


def test_a_sweep_that_raises_never_fails_session_start(tmp_path, monkeypatch):
    """Nor the cold pass, which is where the sweep now runs."""
    sweep = _sweep()
    store = _store(tmp_path, monkeypatch)
    _write(store, "oneword")
    engine = _engine(tmp_path, monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("sweep exploded")

    monkeypatch.setattr(sweep, "sweep", boom)

    engine.on_session_start(LINEAGE_B)
    rows = _transcript(3)
    assert engine.prune_tool_results_only(rows, cold_cache=True)[1] == 0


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
        text = "goal: ship step 5. next: run the tests."
    return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


def test_an_offload_sweeps_and_keeps_what_it_just_wrote(tmp_path, monkeypatch):
    # the wall clock here: the compaction stamps its episodes with it, so the old entry is 31 real days old
    old_store = _store(tmp_path, monkeypatch)
    old_ref = old_store.write_episode("body with the word oneword", turn_first=1, turn_last=1,
                                      created_at=time.time() - 31 * DAY)
    engine = _engine(tmp_path, monkeypatch)
    monkeypatch.setattr(auxiliary_client, "call_llm", _fake_llm)
    monkeypatch.setattr(compressor_module, "call_llm", _fake_llm)

    engine.compress(_transcript(10), current_tokens=150_000, force=True)

    written = engine.store.refs()
    assert written, "the compaction wrote no episode"
    assert not (old_store.root / f"{old_ref}.md").exists()
    assert (old_store.root / "index.jsonl").is_file()
    assert _rows(tmp_path) == [(LINEAGE_B, ref) for ref in written]
    assert [detail["ref"] for _, detail in _expire_events(tmp_path)] == [old_ref]

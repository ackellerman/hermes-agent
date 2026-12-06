"""Gate round 2 (verdicts/gate-r2.md): F-1 embed failures, F-2 a structured seat's prompt as the base's, N-1 the
structured pass's store redacted, F-4 the dropped-rows guard, and the ``no_episode_in_span`` no-op's reason.

Fakes only: a fake embedding server (``llama``), a stub judge, an in-process engine; no model, no real service.
"""
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from agent.redact import redact_derived_text
from plugins.context_engine.ctxpkg import compaction, embed, reindex
from plugins.context_engine.ctxpkg.episodes import STATE_FILLER, STATE_NOTE_PREFIX
from tests.plugins import test_ctxpkg_structured_view as sv
from tests.plugins.test_ctxpkg_embed_window import MODEL, _rows, _store, _write, llama
from tests.plugins.test_ctxpkg_final_review import SEATS, _engine, _seat_rows, home
from tests.plugins.test_ctxpkg_net import _engine as _net_engine
from tests.plugins.test_ctxpkg_net import _events, _msg, _spy_builtin, llm

KEY = "ghp_" + "Qx7" * 12


# ── F-1: a 500 is the service's; only a row embedded in this pass shows the service works ─────────────────

def test_three_passes_answered_500_mark_nothing_and_the_rows_embed_when_the_service_is_back(llama, tmp_path):
    """An index with one stored vector; the service answers 500 for four passes: each pass stops at its first
    request and no row is marked. Back to ok, every row is embedded."""
    fake, settings = llama()
    store = _store()
    base = tmp_path / "ctxpkg"
    _write(store, "known good", 1)
    assert embed.embed_missing(base, settings)["embedded"] == 1
    refs = [_write(store, f"orchard {i}", i + 2) for i in range(4)]
    fake.status = 500
    for _ in range(4):
        fake.sent.clear()
        answer = embed.embed_missing(base, settings)
        assert answer["failed"] and answer["embedded"] == 0 and "skipped" not in answer, answer
        assert len(fake.sent) == 1
        assert all(_rows(base)[ref] == (None, False) for ref in refs)
    fake.status = None
    assert embed.embed_missing(base, settings)["embedded"] == len(refs)


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_400_413_or_422_is_a_refusal_of_the_row(tmp_path, llama, status):
    """The three statuses that speak of the input: the row is marked, the pass does not fail."""
    fake, settings = llama()
    store = _store()
    base = tmp_path / "ctxpkg"
    good = _write(store, "user: orchard note\nassistant: noted\n", 1)
    assert embed.embed_missing(base, settings)["embedded"] == 1
    bad = _write(store, "user: quincewharf\nassistant: noted\n", 2)
    fake.status = status

    answer = embed.embed_missing(base, settings)

    assert (answer["embedded"], answer["failed"], answer["skipped"]) == (0, False, 1), answer
    assert _rows(base)[bad] == (f"{MODEL}#failed-0", False) and _rows(base)[good] == (MODEL, True)


def test_a_vector_stored_earlier_does_not_count_a_refusal(llama, tmp_path):
    """A row the service refuses, in passes that embed nothing: its count stays 0 (only a row embedded in the
    same pass shows that the service works, so the refusal is the row's)."""
    fake, settings = llama()
    store = _store()
    base = tmp_path / "ctxpkg"
    _write(store, "known good", 1)
    assert embed.embed_missing(base, settings)["embedded"] == 1
    ref = _write(store, "x" * 9000, 2)
    fake.window = 1
    for _ in range(4):
        assert embed.embed_missing(base, settings)["embedded"] == 0
        assert _rows(base)[ref] == (MODEL + "#failed-0", False)


def test_reindex_apply_retries_a_marked_row_and_leaves_stored_vectors(llama, tmp_path, monkeypatch):
    fake, settings = llama()
    store = _store()
    base = tmp_path / "ctxpkg"
    good = _write(store, "valid vector", 1)
    assert embed.embed_missing(base, settings)["embedded"] == 1
    ref = _write(store, "retry this row", 2)
    monkeypatch.setattr(compaction, "load_settings", lambda: SimpleNamespace(embed=settings, expire_days=30))
    with closing(sqlite3.connect(base / "index.db")) as db:
        def vector():
            return db.execute("SELECT vector FROM entries WHERE ref=?", (good,)).fetchone()[0]
        original = vector()
        db.execute("UPDATE entries SET embed_model=? WHERE ref=?", (MODEL + "#failed-3", ref))
        db.commit()
        fake.sent.clear()
        assert "dry run" in reindex.handle("reindex") and not fake.sent
        assert _rows(base)[ref] == (MODEL + "#failed-3", False)
        assert "vectors made: 1" in reindex.handle("reindex --apply")
        assert len(fake.sent) == 1 and vector() == original
        assert _rows(base)[ref] == (MODEL, True)


# ── F-2 and N-1: the prompt as the base printed it, the store redacted ─────────────────────────────────────

@pytest.mark.parametrize("action", ["structure", "marker_only"])
def test_a_structured_pass_prints_the_summary_as_the_base_and_stores_redacted_text(tmp_path, monkeypatch, llama,
                                                                                     action):
    text = f"ordinaryorchard /srv/{KEY}/log.txt " + "y" * 300
    clock = sv._clock(monkeypatch)
    monkeypatch.setattr(sv.config_module, "load_config_readonly", lambda: {"ctxpkg": {
        "view": "structured", "structure": {"keep_turns": 3, "min_stub_chars": 200}}})
    engine = sv._engine(tmp_path, monkeypatch)
    engine._judge = lambda: sv._judge_structure_all(summary=f"looked up {KEY}", action=action)
    rows = sv._superseded_history()
    next(row for row in rows if row.get("message_uid") == "t2")["content"] = text
    sv._ask(engine, rows)
    engine.on_turn_complete([dict(row) for row in rows])
    clock.advance(sv.TTL)
    _, served = sv._ask(engine, rows)
    stub = next(row["content"] for row in served if row.get("tool_call_id") == "c2")
    # F-2: the base printed the judge's summary unredacted (identity with the base comes first).
    assert stub.startswith("[ep-0001")
    if action == "structure":
        assert f"looked up {KEY}" in stub
    # N-1: what the store keeps passes the host's redaction: the file, recall, index.jsonl, index.db.
    root = sv._store_path(tmp_path)
    assert (root / "ep-0001.md").read_text() == redact_derived_text(text) != text
    assert json.loads(engine.handle_tool_call("recall", {"ref": "ep-0001"}))["text"] == redact_derived_text(text)
    assert KEY not in (root / "index.jsonl").read_text()
    with closing(sqlite3.connect(root.parent / "index.db")) as db:
        assert all(KEY not in col for row in db.execute("SELECT summary, ids FROM entries") for col in row)

        def hits(term):
            return db.execute("SELECT count(*) FROM entries_fts WHERE entries_fts MATCH ?", (term,)).fetchone()[0]
        assert hits("ordinaryorchard") and not hits(KEY[4:])
    fake, settings = llama()
    assert embed.embed_missing(root.parent, settings, now=clock())["embedded"] > 0
    assert fake.texts and all(KEY not in sent for sent in fake.texts)


# ── F-4: a failure collecting the dropped rows does not leave compress ─────────────────────────────────────

def test_a_failing_dropped_rows_step_keeps_the_compaction_and_logs(home, monkeypatch, caplog):
    home.config.update(SEATS["falcor"])
    engine = _engine()

    def broken(*args):
        raise OSError("synthetic dropped-row fault")

    monkeypatch.setattr(engine, "_rows_the_base_dropped", broken)
    rows = _seat_rows()
    with caplog.at_level("WARNING"):
        out = engine.compress(rows, current_tokens=350_000)
    assert len(out) < len(rows)
    assert any("synthetic dropped-row fault" in str(r.exc_info[1]) for r in caplog.records if r.exc_info)
    recalled = json.loads(engine.handle_tool_call("recall", {"ref": "ep-0001"}))
    assert "user:" in recalled["text"] and "assistant:" in recalled["text"]


# ── the no_episode_in_span no-op (view: off): its reason, and the built-in net at the warm cap ─────────────

def _only_engine_rows_in_the_window():
    head = [_msg("system", "You are a test driver."), _msg("user", "hello, are you there?"),
            _msg("assistant", "yes: tell me the first step")]
    own = [_msg("user", f"{STATE_NOTE_PREFIX}\ngoal: finish the step"), _msg("assistant", STATE_FILLER)] * 3
    tail = []
    for n in range(4):
        tail += [_msg("user", f"question {n}"), _msg("assistant", f"answer {n}")]
    return head + own + tail


def test_a_window_of_only_the_engines_own_rows_is_a_no_op_with_its_reason(llm, tmp_path, monkeypatch):
    engine = _net_engine()
    builtin = _spy_builtin(monkeypatch)
    transcript = _only_engine_rows_in_the_window()

    result = engine.compress(list(transcript), current_tokens=60_000)

    assert result == transcript and engine._episode_no_op == "no_episode_in_span"
    assert builtin == [] and llm.calls == [] and engine.compression_count == 0
    assert engine.store.index() == []


def test_that_no_op_at_the_warm_cap_goes_to_the_built_in_and_says_why(llm, tmp_path, monkeypatch):
    engine = _net_engine()
    builtin = _spy_builtin(monkeypatch)
    transcript = _only_engine_rows_in_the_window()

    engine.compress(list(transcript), current_tokens=200_000)

    assert builtin == [len(transcript)]
    (_action, _session, reason, _entry, _detail), = _events(tmp_path)
    assert reason == "no_op:no_episode_in_span"

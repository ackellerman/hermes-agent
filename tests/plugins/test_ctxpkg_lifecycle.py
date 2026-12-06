"""The life of a ``ctxpkg`` store entry (context store, step 4).

An entry expires ``expire_days`` (30) after it was created. A first recall moves the expiry to at least 30 days
from that recall, a second or later recall and a flag to at least 90 days from then, and ``permanent`` removes
it. Lowering an entry (``normal``, or ``flag`` on a permanent one) needs a reason of at least 20 characters,
restarts the 30-day clock and is recorded in ``events``. Reads filter on the expiry, so an entry past its time
is invisible to search and recall before any sweep. The clock is injected: every call takes ``now``.

The assertions read the database with plain ``sqlite3``.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

import hermes_cli.config as config_module
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
DAY = 86_400.0
T0 = 1_800_000_000.0
REASON = "superseded by the corrected run in ep-0009"


def _life():
    from plugins.context_engine.ctxpkg import life

    return life


def day(number: float) -> float:
    return T0 + number * DAY


def _store(tmp_path, monkeypatch, session=SESSION):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    return EpisodeStore.for_session(session, None)


def _base(tmp_path):
    return tmp_path / "ctxpkg"


def _entry(tmp_path, monkeypatch, body="the zeppelinquartz valve was replaced", created_day=0):
    """One episode written on *created_day*; returns ``(base, ref)``."""
    store = _store(tmp_path, monkeypatch)
    ref = store.write_episode(body, turn_first=1, turn_last=1, summary="valve repair",
                              created_at=day(created_day))
    return _base(tmp_path), ref


def _query(tmp_path, sql, params=()):
    with closing(sqlite3.connect(f"file:{_base(tmp_path) / 'index.db'}?mode=ro", uri=True)) as connection:
        return connection.execute(sql, params).fetchall()


def _row(tmp_path, ref="ep-0001"):
    rows = _query(tmp_path, "SELECT expires_at, flagged, recalls, last_recall_at, skill FROM entries"
                            " WHERE lineage=? AND ref=?", (SESSION, ref))
    assert len(rows) == 1
    return dict(zip(("expires_at", "flagged", "recalls", "last_recall_at", "skill"), rows[0]))


def _events(tmp_path):
    return _query(tmp_path, "SELECT action, session_id, reason, detail FROM events ORDER BY id")


def _found(base, now):
    return [(row["lineage"], row["ref"]) for row in index_module.match(base, "zeppelinquartz", now=now)]


# ── expiry at creation ───────────────────────────────────────────────────────

def test_expiry_is_set_at_creation_thirty_days_out(tmp_path, monkeypatch):
    _entry(tmp_path, monkeypatch)

    assert _row(tmp_path)["expires_at"] == day(30)
    assert _events(tmp_path) == []


def test_no_entry_is_created_without_an_expiry(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    store.write_episode("written with the wall clock", turn_first=1, turn_last=1)
    index_module.add_entry(_base(tmp_path), lineage="other", ref="ep-0001", text="direct insert")
    index_module.add_entry(_base(tmp_path), lineage="other", ref="ep-0002", text="direct insert",
                           created_at=day(0), expire_days=7)

    rows = _query(tmp_path, "SELECT ref, created_at, expires_at FROM entries ORDER BY id")
    assert len(rows) == 3
    assert all(expires is not None for _, _, expires in rows)
    assert [expires - created for _, created, expires in rows] == [30 * DAY, 30 * DAY, 7 * DAY]


def test_expire_days_setting_reaches_the_entry(tmp_path, monkeypatch):
    from plugins.context_engine.ctxpkg.compaction import load_settings

    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    assert load_settings().expire_days == 30
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"expire_days": "soon"}})
    assert load_settings().expire_days == 30
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"expire_days": 7}})
    assert load_settings().expire_days == 7

    engine = CtxpkgEngine(model="")
    engine._session_id = SESSION
    engine.store.write_episode("seven day body", turn_first=1, turn_last=1, created_at=day(0))

    assert _row(tmp_path)["expires_at"] == day(7)


# ── the read filter ──────────────────────────────────────────────────────────

def test_on_day_31_an_untouched_entry_is_invisible_to_search_and_recall(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)
    before = _row(tmp_path)

    assert _found(base, day(29)) == [(SESSION, ref)]
    assert life.entry(base, SESSION, ref, now=day(29))["ref"] == ref
    assert _found(base, day(31)) == []
    assert life.entry(base, SESSION, ref, now=day(31)) is None
    answer = life.recall(base, SESSION, ref, now=day(31))
    assert answer["status"] == "expired" and answer["expires_at"] == day(30)
    # an expired entry is not revived and nothing is recorded
    assert _row(tmp_path) == before
    assert _events(tmp_path) == []
    assert life.mark(base, SESSION, ref, "permanent", now=day(31))["status"] == "expired"
    assert _row(tmp_path) == before


def test_an_unknown_ref_is_absent(tmp_path, monkeypatch):
    life = _life()
    base, _ = _entry(tmp_path, monkeypatch)

    assert life.entry(base, SESSION, "ep-0042", now=day(1)) is None
    assert life.recall(base, SESSION, "ep-0042", now=day(1))["status"] == "absent"
    assert life.mark(base, "no-such-lineage", "ep-0001", "flag", now=day(1))["status"] == "absent"
    assert _events(tmp_path) == []


# ── recall ───────────────────────────────────────────────────────────────────

def test_first_recall_extends_thirty_days_and_a_second_ninety(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)

    first = life.recall(base, SESSION, ref, now=day(20), session_id="sess-1")
    assert first["status"] == "ok"
    assert (first["old_expires_at"], first["expires_at"], first["recalls"]) == (day(30), day(50), 1)
    assert _row(tmp_path) == {"expires_at": day(50), "flagged": 0, "recalls": 1,
                              "last_recall_at": day(20), "skill": None}

    second = life.recall(base, SESSION, ref, now=day(21), session_id="sess-2")
    assert (second["old_expires_at"], second["expires_at"], second["recalls"]) == (day(50), day(111), 2)
    assert _row(tmp_path) == {"expires_at": day(111), "flagged": 0, "recalls": 2,
                              "last_recall_at": day(21), "skill": None}

    events = _events(tmp_path)
    assert [(action, session, reason) for action, session, reason, _ in events] == [
        ("recall", "sess-1", None), ("recall", "sess-2", None)]
    assert json.loads(events[0][3]) == {"old_expires_at": day(30), "new_expires_at": day(50), "recalls": 1}
    assert json.loads(events[1][3]) == {"old_expires_at": day(50), "new_expires_at": day(111), "recalls": 2}
    # the entry is visible on a day its first expiry would have hidden it
    assert _found(base, day(100)) == [(SESSION, ref)]
    assert _found(base, day(112)) == []


def test_a_recall_never_shortens_a_longer_life(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)
    life.mark(base, SESSION, ref, "flag", now=day(5))

    assert life.recall(base, SESSION, ref, now=day(6))["expires_at"] == day(95)
    assert life.recall(base, SESSION, ref, now=day(7))["expires_at"] == day(97)
    assert _row(tmp_path)["flagged"] == 1


# ── flag and permanent ───────────────────────────────────────────────────────

def test_a_flag_on_day_5_moves_expiry_to_day_95(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)

    answer = life.mark(base, SESSION, ref, "flag", now=day(5), session_id="sess-1")

    assert answer["status"] == "ok"
    assert answer["old"] == {"expires_at": day(30), "flagged": False, "skill": None}
    assert answer["new"] == {"expires_at": day(95), "flagged": True, "skill": None}
    assert _row(tmp_path) == {"expires_at": day(95), "flagged": 1, "recalls": 0,
                              "last_recall_at": None, "skill": None}
    (action, session, reason, detail), = _events(tmp_path)
    assert (action, session, reason) == ("flag", "sess-1", None)
    assert json.loads(detail) == {"level": "flag", "old_expires_at": day(30), "new_expires_at": day(95)}


def test_permanent_removes_the_expiry(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)

    answer = life.mark(base, SESSION, ref, "permanent", now=day(3))

    assert answer["new"] == {"expires_at": None, "flagged": False, "skill": None}
    assert _row(tmp_path)["expires_at"] is None
    assert [event[0] for event in _events(tmp_path)] == ["permanent"]
    assert _found(base, day(4000)) == [(SESSION, ref)]
    # a recall of a permanent entry keeps it permanent
    assert life.recall(base, SESSION, ref, now=day(400))["expires_at"] is None
    assert _row(tmp_path)["expires_at"] is None


def test_a_skill_pointer_is_a_column(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)

    answer = life.mark(base, SESSION, ref, "permanent", skill="context-store", now=day(3))

    assert answer["new"] == {"expires_at": None, "flagged": False, "skill": "context-store"}
    assert _row(tmp_path)["skill"] == "context-store"
    assert [event[0] for event in _events(tmp_path)] == ["permanent"]
    assert index_module.match(base, "zeppelinquartz", now=day(3))[0]["skill"] == "context-store"
    refused = life.mark(base, SESSION, ref, "permanent", skill="../../etc passwd", now=day(4))
    assert refused["status"] == "refused"
    assert _row(tmp_path)["skill"] == "context-store"


# ── lowering ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reason", [None, "", "wrong", "x" * 19, "   " + "y" * 19 + "    ", 12345])
def test_lowering_without_a_reason_is_refused_and_changes_nothing(tmp_path, monkeypatch, reason):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)
    life.mark(base, SESSION, ref, "flag", now=day(5))
    before, events_before = _row(tmp_path), _events(tmp_path)

    answer = life.mark(base, SESSION, ref, "normal", reason=reason, now=day(40))

    assert answer["status"] == "refused"
    assert "reason" in answer["error"]
    assert _row(tmp_path) == before
    assert _events(tmp_path) == events_before


def test_lowering_a_permanent_entry_to_flag_needs_a_reason_too(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)
    life.mark(base, SESSION, ref, "permanent", now=day(5))
    before, events_before = _row(tmp_path), _events(tmp_path)

    assert life.mark(base, SESSION, ref, "flag", now=day(40))["status"] == "refused"
    assert life.mark(base, SESSION, ref, "normal", now=day(40))["status"] == "refused"
    assert _row(tmp_path) == before and _events(tmp_path) == events_before

    answer = life.mark(base, SESSION, ref, "flag", reason=REASON, now=day(40), session_id="sess-9")
    assert answer["new"] == {"expires_at": day(130), "flagged": True, "skill": None}
    action, session, reason, detail = _events(tmp_path)[-1]
    assert (action, session, reason) == ("degrade", "sess-9", REASON)
    assert json.loads(detail) == {"level": "flag", "old_expires_at": None, "new_expires_at": day(130)}


def test_lowering_with_a_reason_restarts_the_thirty_day_clock_and_records_it(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)
    life.mark(base, SESSION, ref, "flag", now=day(5))

    answer = life.mark(base, SESSION, ref, "normal", reason="  " + REASON + "\n", now=day(40),
                       session_id="sess-3")

    assert answer["status"] == "ok"
    assert answer["old"] == {"expires_at": day(95), "flagged": True, "skill": None}
    assert answer["new"] == {"expires_at": day(70), "flagged": False, "skill": None}
    assert _row(tmp_path) == {"expires_at": day(70), "flagged": 0, "recalls": 0,
                              "last_recall_at": None, "skill": None}
    action, session, reason, detail = _events(tmp_path)[-1]
    assert (action, session, reason) == ("degrade", "sess-3", REASON)
    assert json.loads(detail) == {"level": "normal", "old_expires_at": day(95), "new_expires_at": day(70)}
    # the degraded entry is gone from reads once its new clock runs out
    assert _found(base, day(69)) == [(SESSION, ref)]
    assert _found(base, day(71)) == []


def test_lowering_a_permanent_entry_with_a_reason_sets_day_plus_30(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)
    life.mark(base, SESSION, ref, "permanent", now=day(5))

    answer = life.mark(base, SESSION, ref, "normal", reason=REASON, now=day(100))

    assert answer["new"]["expires_at"] == day(130)
    assert _events(tmp_path)[-1][0] == "degrade" and _events(tmp_path)[-1][2] == REASON


def test_an_unknown_level_is_refused(tmp_path, monkeypatch):
    life = _life()
    base, ref = _entry(tmp_path, monkeypatch)
    before = _row(tmp_path)

    assert life.mark(base, SESSION, ref, "delete", reason=REASON, now=day(1))["status"] == "refused"
    assert _row(tmp_path) == before and _events(tmp_path) == []


# ── fail-open ────────────────────────────────────────────────────────────────

def test_a_broken_index_answers_error_and_never_raises(tmp_path, monkeypatch):
    life = _life()
    base = _base(tmp_path)
    base.mkdir(parents=True)
    (base / "index.db").write_bytes(b"this is not a sqlite database\n" * 200)

    assert life.recall(base, SESSION, "ep-0001", now=day(1))["status"] == "error"
    assert life.mark(base, SESSION, "ep-0001", "flag", now=day(1))["status"] == "error"
    assert life.entry(base, SESSION, "ep-0001", now=day(1)) is None


def test_reads_create_no_database(tmp_path):
    life = _life()
    base = _base(tmp_path)

    assert life.entry(base, SESSION, "ep-0001", now=day(1)) is None
    assert life.recall(base, SESSION, "ep-0001", now=day(1))["status"] == "absent"
    assert life.mark(base, SESSION, "ep-0001", "flag", now=day(1))["status"] == "absent"
    assert not base.exists()

"""A continue past a kept child's prompt-cache window states the cold cost and waits for the parent.

``delegate_task(action='continue')`` may resume a finished kept child while that child's prompt cache is warm. Past
its window the call runs nothing and returns ONE line: the idle age, the window, the tokens the resume would
re-write and what that costs, with ``cold_ok=true`` as the only way to proceed. Every value comes from the child
session's saved clock event (``sessions.prompt_cache_clock``): ``sent_at`` (the cache's life starts at the request),
``read_tokens + write_tokens`` (the prefix a resume re-writes) and ``tier`` (which picks the window and the cache-write
rate). A child with no clock event — its route reported no cache tokens — has no window and continues as an exempt
outcome does. ``action='list'`` shows the same assessment per kept child.

Only the model is scripted and the clock is injected in the module under test; the registry, the child build, the
SessionDB, dispatch, the kept store and the durable store are the real ones in a temp home. The injected clock sits
FAR from every timestamp the fixtures write, so a guard that reads the wall clock, the kept row's ``idle_since`` or
the record's ``stopped_at`` answers on the other side of the bound.
"""

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.tools.test_delegate_continue import _completion
from tests.tools.test_delegate_continue_kept_children import (
    _KeptModel, _durable, _idle, _kept_parent, _spawn_kept,
)
from tests.waiting import wait_until
from tools import delegate_children as dc
from tools import delegate_tool_continue as dtc

FAR = 2_000_000_000.0  # 2033: far from every real timestamp these tests write


# ── fixtures: an isolated home, a real store, a saved clock event ───────────

class _Clock:
    """A clock the module under test reads instead of the wall clock."""

    def __init__(self, now=FAR):
        self.now = now


def _use_clock(monkeypatch, clock):
    """``delegate_tool_continue`` sees ``time.time()`` as *clock*; everything else in it keeps the real ``time``."""
    monkeypatch.setattr(dtc, "time", SimpleNamespace(
        time=lambda: clock.now, monotonic=time.monotonic, strftime=time.strftime))


def _configure(delegation):
    """The launch profile's whole ``delegation`` section (the loader merges its own defaults under it)."""
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"delegation": delegation}), encoding="utf-8")


def _db_path(parent):
    """The parent's ``state.db``: the scope the parent's store handle resolves to."""
    from tools.delegate_tool_resumable import store_scope_of
    return Path(store_scope_of(parent._session_db).hermes_home_key) / "state.db"


def _sql(parent, statement, params=()):
    conn = sqlite3.connect(_db_path(parent))  # health: allow HX015 -- test writes a temp-home store
    try:
        with conn:
            return conn.execute(statement, params).rowcount
    finally:
        conn.close()


def _set_session(parent, session_id, **cols):
    """Rewrite columns of the child's session row; returns the rows changed (1: the row exists)."""
    return _sql(parent, f"UPDATE sessions SET {', '.join(f'{k}=?' for k in cols)} WHERE id=?",
                (*cols.values(), session_id))


def _set_clock(parent, session_id, raw):
    """Save *raw* as the session's prompt-cache clock; the row must exist (a silent 0 would hide a bad fixture)."""
    changed = _set_session(parent, session_id, prompt_cache_clock=raw)
    assert changed == 1, f"no sessions row for {session_id}"
    return raw


def _set_record(parent, sid, **fields):
    """Rewrite fields of the child's durable record."""
    conn = sqlite3.connect(_db_path(parent))  # health: allow HX015 -- test writes a temp-home store
    try:
        with conn:
            raw = conn.execute("SELECT record_json FROM resumable_subagents WHERE subagent_id=?", (sid,)).fetchone()[0]
            conn.execute("UPDATE resumable_subagents SET record_json=? WHERE subagent_id=?",
                         (json.dumps({**json.loads(raw), **fields}), sid))
    finally:
        conn.close()


def _event(*, sent_at, read=150_000, write=50_000, tier="5m", model="claude-sonnet-5", provider="anthropic"):
    """A saved clock event as the clock writes it: tier, send time and the token counts a resume re-writes."""
    from agent.prompt_cache_clock import CacheEvent, event_to_json
    route = (provider, "", model)
    ttl = {"5m": 300, "1h": 3600}.get(tier, 300)
    return event_to_json(CacheEvent(
        route=route, destination=route, route_class="anthropic_spec", requested_ttl=tier, sent_at=sent_at,
        read_tokens=read, write_tokens=write, tier=tier, confidence="proven", reason="fixture",
        coverage={tier: sent_at + ttl}, guaranteed_until=sent_at + ttl, estimated_until=sent_at + ttl,
    ))


def _spawned(home, delegation=None):
    """A kept child that finished normally and is idle: ``(model, parent, subagent_id, session_id)``."""
    _configure({} if delegation is None else delegation)
    model, parent = _KeptModel(), _kept_parent(home)
    with patch("run_agent.AIAgent", side_effect=model):
        out, _done = _spawn_kept(parent, "write the parser")
    sid = out["subagent_ids"][0]
    _idle(parent)
    return model, parent, sid, model.turns[0]["session_id"]


def _continue(parent, sid, message, cold_ok=None):
    """The model's own continue; ``cold_ok`` is sent only when a test sets it."""
    from tools.delegate_tool import delegate_task
    extra = {} if cold_ok is None else {"cold_ok": cold_ok}
    return json.loads(delegate_task(action="continue", subagent_id=sid, message=message, background=True,
                                    parent_agent=parent, origin="model", **extra))


# ── past the window: the line, and the way through it ──────────────────────

def test_past_window_returns_cost_without_running(monkeypatch, tmp_path):
    """16 min idle on a 5m child is refused: one line naming ``cold_ok=true``, nothing rebuilt or run, the claim
    handed back (the durable row is not left ``claimed`` and the in-process spec can be claimed again)."""
    clock = _Clock()
    model, parent, sid, session = _spawned(tmp_path)
    _use_clock(monkeypatch, clock)
    _set_clock(parent, session, _event(sent_at=clock.now - 1000))

    cont = _continue(parent, sid, "now add tests")
    error = cont.get("error", "")
    assert "cold_ok=true" in error and "prompt cache is cold" in error, cont
    assert "\n" not in error, cont  # exactly one line
    assert len(model.builds) == 1 and len(model.turns) == 1  # nothing rebuilt, nothing started
    assert _durable(parent, sid)["state"] == "completed"  # not left `claimed`
    from tools.delegate_tool_registry import _recent_subagents
    assert _recent_subagents[sid].get("resume")  # the in-process spec was handed back too

    from tools import delegate_tool_resumable as resumable
    record, err = resumable.claim(parent, sid)
    assert err is None and record is not None and record["state"] == "completed", (record, err)
    resumable.release(parent, sid, record)  # leave the row as we found it


def test_cold_ok_continues(monkeypatch, tmp_path):
    """The same refusal, then the same call with ``cold_ok=true``: the child runs on its own conversation."""
    clock = _Clock()
    model, parent, sid, session = _spawned(tmp_path)
    _use_clock(monkeypatch, clock)
    _set_clock(parent, session, _event(sent_at=clock.now - 1000))
    refused = _continue(parent, sid, "now add tests")
    assert "cold_ok=true" in refused.get("error", ""), refused
    assert len(model.turns) == 1

    with patch("run_agent.AIAgent", side_effect=model):
        cont = _continue(parent, sid, "now add tests", cold_ok=True)
        assert cont.get("status") == "dispatched", cont
        _completion(cont["delegation_id"])
    assert len(model.builds) == 2 and len(model.turns) == 2
    assert model.turns[1]["session_id"] == session  # its own conversation, not a new one
    assert model.turns[1]["message"] == "now add tests"


def test_warning_names_idle_window_and_cost(monkeypatch, tmp_path):
    """The refusal is the plan's sentence, every number from the saved event: 1000 s idle at the FAR clock is 16
    min, the 5m window is 4 min, the prefix is 200000 tokens and the 5m write rate makes that ~$0.50. A route the
    fork's table does not price says ``(cost unknown)`` instead of inventing a number."""
    clock = _Clock()
    _model, parent, sid, session = _spawned(tmp_path)
    _use_clock(monkeypatch, clock)
    _set_clock(parent, session, _event(sent_at=clock.now - 1000))
    cont = _continue(parent, sid, "again")
    assert cont["error"] == (
        f"Subagent '{sid}' (profile default) was idle 16 min, past its 4 min window: its prompt cache is cold; "
        "continuing re-writes about 200000 tokens (~$0.50). Call continue again with cold_ok=true to proceed."
    ), cont

    _model2, parent2, sid2, session2 = _spawned(tmp_path / "unpriced")
    _set_clock(parent2, session2, _event(sent_at=clock.now - 1000, model="unpriced-model", provider="custom"))
    monkeypatch.setattr("agent.usage_pricing.get_pricing_entry", lambda *a, **k: None)
    cont2 = _continue(parent2, sid2, "again")
    assert cont2["error"] == (
        f"Subagent '{sid2}' (profile default) was idle 16 min, past its 4 min window: its prompt cache is cold; "
        "continuing re-writes about 200000 tokens (cost unknown). Call continue again with cold_ok=true to proceed."
    ), cont2


def test_cold_cost_from_clock_event_and_tier_rate(monkeypatch, tmp_path):
    """The cost is the event's ``read + write`` at the write rate FOR ITS TIER on the child's model: 600000 tokens
    on 5m is ~$1.50 (2.50/Mtok) where the event's 200000 would be $0.50, and the same 200000 on 1h is ~$0.80
    (4.00/Mtok: twice the input rate), never the 5m rate."""
    clock = _Clock()
    _use_clock(monkeypatch, clock)
    cases = [  # (dir, tier, read, write, seconds idle, expected parenthetical)
        ("5m-big", "5m", 450_000, 150_000, 1000, "about 600000 tokens (~$1.50)"),
        ("1h", "1h", 150_000, 50_000, 4000, "about 200000 tokens (~$0.80)"),
    ]
    for name, tier, read, write, idle_s, want in cases:
        model, parent, sid, session = _spawned(tmp_path / name)
        _set_clock(parent, session, _event(sent_at=clock.now - idle_s, read=read, write=write, tier=tier))
        cont = _continue(parent, sid, "again")
        assert want in cont.get("error", ""), (name, cont)
        assert len(model.turns) == 1, name


def test_idle_counts_from_request_start(monkeypatch, tmp_path):
    """The age is ``now - sent_at``, the moment the cache's life started, not the record's ``stopped_at`` or the
    session's ``ended_at``: idle 16 min since the last request is refused although it stopped 100 s ago, and a
    100 s-old request runs although the child stopped two hours ago (a long final turn)."""
    clock = _Clock()
    _use_clock(monkeypatch, clock)

    model, parent, sid, session = _spawned(tmp_path / "stale-cache")
    _set_clock(parent, session, _event(sent_at=clock.now - 1000))
    _set_record(parent, sid, stopped_at=clock.now - 100)
    _set_session(parent, session, ended_at=clock.now - 100)
    refused = _continue(parent, sid, "again")
    assert "was idle 16 min, past its 4 min window" in refused.get("error", ""), refused
    assert len(model.turns) == 1

    model2, parent2, sid2, session2 = _spawned(tmp_path / "long-run")
    _set_clock(parent2, session2, _event(sent_at=clock.now - 100))
    _set_record(parent2, sid2, stopped_at=clock.now - 7200)
    _set_session(parent2, session2, ended_at=clock.now - 7200)
    with patch("run_agent.AIAgent", side_effect=model2):
        cont = _continue(parent2, sid2, "again")
        assert cont.get("status") == "dispatched", cont
        _completion(cont["delegation_id"])
    assert len(model2.turns) == 2


def test_window_follows_child_tier(monkeypatch, tmp_path):
    """With no ``delegation.resume_window_seconds`` entry the window is the child's tier: 270 s on 5m (271 s is
    refused, 4 min said) and 3540 s on 1h (1000 s runs, 3541 s is refused, 59 min said)."""
    clock = _Clock()
    _use_clock(monkeypatch, clock)

    model5, parent5, sid5, session5 = _spawned(tmp_path / "5m")
    _set_clock(parent5, session5, _event(sent_at=clock.now - 271, tier="5m"))
    refused5 = _continue(parent5, sid5, "go on")
    assert "was idle 4 min, past its 4 min window" in refused5.get("error", ""), refused5
    assert len(model5.turns) == 1

    model1, parent1, sid1, session1 = _spawned(tmp_path / "1h")
    _set_clock(parent1, session1, _event(sent_at=clock.now - 1000, tier="1h"))
    with patch("run_agent.AIAgent", side_effect=model1):
        cont = _continue(parent1, sid1, "go on")
        assert cont.get("status") == "dispatched", cont
        _completion(cont["delegation_id"])
    assert len(model1.turns) == 2

    model_p, parent_p, sid_p, session_p = _spawned(tmp_path / "1h-past")
    _set_clock(parent_p, session_p, _event(sent_at=clock.now - 3541, tier="1h"))
    refused1 = _continue(parent_p, sid_p, "go on")
    assert "was idle 59 min, past its 59 min window" in refused1.get("error", ""), refused1
    assert len(model_p.turns) == 1


def test_no_clock_event_has_no_window(monkeypatch, tmp_path):
    """Nothing cached to lose, so no window: a child with no saved clock event (a route that reports no cache
    tokens) continues 100000 s after it stopped, and so does one whose event reported no cache tokens at all."""
    clock = _Clock()
    _use_clock(monkeypatch, clock)

    model, parent, sid, _session = _spawned(tmp_path / "absent")
    _set_record(parent, sid, stopped_at=clock.now - 100_000)
    with patch("run_agent.AIAgent", side_effect=model):
        cont = _continue(parent, sid, "go on")
        assert cont.get("status") == "dispatched", cont
        _completion(cont["delegation_id"])
    assert len(model.turns) == 2

    model2, parent2, sid2, session2 = _spawned(tmp_path / "no-tokens")
    _set_clock(parent2, session2, _event(sent_at=clock.now - 100_000, read=0, write=0))
    with patch("run_agent.AIAgent", side_effect=model2):
        cont2 = _continue(parent2, sid2, "go on")
        assert cont2.get("status") == "dispatched", cont2
        _completion(cont2["delegation_id"])
    assert len(model2.turns) == 2


def test_config_window_overrides_tier(monkeypatch, tmp_path):
    """``delegation.resume_window_seconds`` beats the tier in both directions: 600 s lets a 5m child run at 400 s
    (past its 270 s tier), 100 s refuses a 1h child at 200 s (well inside its 3540 s tier), and 0 is no window
    again — a 1h child 100000 s idle runs.

    The reader is monkeypatched with the RAW mapping: the real loader deep-merges its own ``default`` entry in
    before the guard sees it, so a value set through the loader could never reach the tier fallback.
    """
    from tools import delegate_tool_config

    clock = _Clock()
    _use_clock(monkeypatch, clock)

    def window(mapping):
        monkeypatch.setattr(delegate_tool_config, "_load_config",
                            lambda: {"resume_window_seconds": mapping})

    window({"default": 600})
    model, parent, sid, session = _spawned(tmp_path / "wide")
    _set_clock(parent, session, _event(sent_at=clock.now - 400, tier="5m"))
    with patch("run_agent.AIAgent", side_effect=model):
        cont = _continue(parent, sid, "go on")
        assert cont.get("status") == "dispatched", cont
        _completion(cont["delegation_id"])
    assert len(model.turns) == 2

    window({"default": 100})
    model_n, parent_n, sid_n, session_n = _spawned(tmp_path / "narrow")
    _set_clock(parent_n, session_n, _event(sent_at=clock.now - 200, tier="1h"))
    refused = _continue(parent_n, sid_n, "go on")
    assert "was idle 3 min, past its 1 min window" in refused.get("error", ""), refused
    assert len(model_n.turns) == 1

    window({"default": 0})
    model_z, parent_z, sid_z, session_z = _spawned(tmp_path / "off")
    _set_clock(parent_z, session_z, _event(sent_at=clock.now - 100_000, tier="1h"))
    with patch("run_agent.AIAgent", side_effect=model_z):
        cont_z = _continue(parent_z, sid_z, "go on")
        assert cont_z.get("status") == "dispatched", cont_z
        _completion(cont_z["delegation_id"])
    assert len(model_z.turns) == 2


# ── action='list' ──────────────────────────────────────────────────────────

def test_list_shows_cache_state_and_cost(tmp_path):
    """``action='list'`` shows the same assessment ``continue`` acts on: ``cache: warm`` inside the window,
    ``cache: cold (~$<X> to resume)`` past it with the cost the refusal line states, and ``cache: none`` for a
    child whose route reported no cache tokens."""
    now = time.time()
    model, parent = _KeptModel(), _kept_parent(tmp_path)
    with patch("run_agent.AIAgent", side_effect=model):
        spawned = [_spawn_kept(parent, goal)[0] for goal in ("warm one", "cold one", "none one")]
    ids = [out["subagent_ids"][0] for out in spawned]
    sessions = [turn["session_id"] for turn in model.turns]
    wait_until(lambda: len([r for r in _sql_rows(parent) if r["status"] == "idle"]) == 3, what="3 kept rows idle")

    _set_clock(parent, sessions[0], _event(sent_at=now - 100))
    _set_clock(parent, sessions[1], _event(sent_at=now - 1000))
    # the third child's route reported no cache tokens: no event is saved for it

    from tools.delegate_tool import delegate_task
    listed = json.loads(delegate_task(action="list", parent_agent=parent))
    entries = {e["subagent_id"]: e for e in listed["children"]}
    assert set(entries) == set(ids), listed
    warm, cold, none = (entries[ids[0]], entries[ids[1]], entries[ids[2]])
    assert warm["cache"] == "warm", warm
    assert cold["cache"] == "cold (~$0.50 to resume)", cold
    assert none["cache"] == "none", none

    refused = _continue(parent, ids[1], "again")
    assert "(~$0.50)" in refused.get("error", ""), refused  # the listing and the refusal price it the same way


def _sql_rows(parent):
    conn = sqlite3.connect(_db_path(parent))  # health: allow HX015 -- test reads a temp-home store
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(f"SELECT status FROM {dc.TABLE}")]
    finally:
        conn.close()

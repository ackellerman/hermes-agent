"""The structured pass's debug counts (plan keepwarm-port, step 6).

``ctxpkg.debug`` (off by default, beside ``ctxpkg.view``) makes a structured pass's ``passes.jsonl`` row
carry what the never-candidate rules kept out: one count per turn the pass skipped, by the FIRST rule that
skipped it, in the plan's order (``head``, ``current``, ``uid_none``, ``recent``, ``structured``,
``in_note``, ``not_due``), the eligible candidates found, whether the ``max_candidates`` cap ended the
scan, and the request's own rough token estimate. The counts stop where the scan stops; a non-bool
``debug`` value reads as false; with the key off every row is byte-for-byte today's; and nothing the
counts add carries text, an id or a ref, or changes what the pass decides.

The pass is driven through ``run_pass`` with an injected clock and judge over a throwaway ``HERMES_HOME``:
no provider is called and no live profile is read.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import hermes_cli.config as config_module
import plugins.context_engine.ctxpkg.store as store_module
from plugins.context_engine.ctxpkg.compaction import load_settings
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_120000_abcdef12"
OTHER_SESSION = "20260102_090000_deadbeef"
TTL = 300
KEEP_TURNS = 3
MIN_STUB_CHARS = 200
NOW = 1_000_000.0
NOTE_ID = "sa-91-cafebabe"
SHARED_ARGS = json.dumps({"command": "pytest -q"})

# Today's pass row, key for key: the debug keys are the only addition, and only while the key is on.
TODAY_KEYS = {
    "at", "idle_s", "ttl_s", "status", "clock", "tier_s", "candidates", "kept", "structured",
    "marker_only", "stubbed", "refs", "rough_tokens_before", "rough_tokens_after", "latency_s",
    "flash_in", "flash_out",
}
DEBUG_KEYS = {"excluded", "eligible", "capped", "tokens_est"}
RULES = ("head", "current", "uid_none", "recent", "structured", "in_note", "not_due")
ABSENT = object()


# ── fixtures and helpers ───────────────────────────────────────────────────


def _config(*, debug=ABSENT, keep_turns=KEEP_TURNS, max_candidates=40, view="structured"):
    block = {
        "warm_turns": 8,
        "max_episode_chars": 60_000,
        "summary_max_chars": 300,
        "view": view,
        "structure": {
            "keep_turns": keep_turns,
            "old_after_minutes": 120,
            "min_stub_chars": MIN_STUB_CHARS,
            "max_candidates": max_candidates,
            "candidate_chars": 4000,
            "state_note_chars": 1200,
            "timeout_seconds": 45,
        },
    }
    if debug is not ABSENT:
        block["debug"] = debug
    return {"ctxpkg": block}


@pytest.fixture(autouse=True)
def _hermetic_home(tmp_path, monkeypatch):
    """A throwaway home: the episode store and every row land here, and the config is this module's own."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: _config())
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SESSION_SOURCE_EXPLICIT", "HERMES_SINGLE_QUERY_SESSION"):
        monkeypatch.delenv(name, raising=False)


def _configure(monkeypatch, **kwargs):
    """Pin this module's ``ctxpkg`` block; a call replaces the previous one whole."""
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: _config(**kwargs))


def _view():
    """The module under test, imported lazily so a red run fails per test, not at collection."""
    from plugins.context_engine.ctxpkg import view

    return view


def _msg(role, text=None, *, uid=None, tool_calls=None, tool_call_id=None):
    message = {"role": role}
    if text is not None:
        message["content"] = text
    if tool_calls:
        message["tool_calls"] = tool_calls
    if tool_call_id is not None:
        message["tool_call_id"] = tool_call_id
    if uid is not None:
        message["message_uid"] = uid
    return message


def _call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _system(text="You are a driver."):
    return {"role": "system", "content": text}


def _plain_turn(index, *, done=False, uid_none=False, text=None):
    """A turn with no tool calls, so only the turn-level rules can count it."""
    user = _msg("user", f"turn {index}: please look", uid=None if uid_none else f"u{index}")
    body = text if text is not None else (f"work step {index} --done" if done else f"answer {index}")
    return [user, _msg("assistant", body, uid=f"a{index}")]


def _recall_turn(index, ref="ep-0099", *, uid_none=False, done=False):
    """A turn whose ``recall`` result is a candidate while the ref is cold."""
    rows = [_msg("user", f"turn {index}: recall it", uid=None if uid_none else f"u{index}"),
            _msg("assistant", None, uid=f"a{index}",
                 tool_calls=[_call(f"cr{index}", "recall", json.dumps({"ref": ref}))]),
            _msg("tool", "y" * 300, uid=f"tr{index}", tool_call_id=f"cr{index}")]
    rows.append(_msg("assistant", f"work step {index} --done" if done else f"done {index}", uid=f"z{index}"))
    return rows


def _tool_turn(index, *, args=None, uid_none=False, done=False):
    """A turn whose ``terminal`` result is a candidate when a later turn makes the same call again."""
    arguments = args if args is not None else json.dumps({"command": f"run {index}"})
    rows = [_msg("user", f"turn {index}: please run it", uid=None if uid_none else f"u{index}"),
            _msg("assistant", None, uid=f"a{index}",
                 tool_calls=[_call(f"c{index}", "terminal", arguments)]),
            _msg("tool", "y" * 300, uid=f"t{index}", tool_call_id=f"c{index}")]
    rows.append(_msg("assistant", f"work step {index} --done" if done else f"done {index}", uid=f"z{index}"))
    return rows


def _two_result_turn(index, arguments, *, text=None):
    """One turn holding two results of one call that a later turn makes again (step 4's fallthrough case)."""
    return [_msg("user", f"turn {index}: two looks", uid=f"u{index}"),
            _msg("assistant", text, uid=f"a{index}",
                 tool_calls=[_call(f"c{index}a", "terminal", arguments),
                             _call(f"c{index}b", "terminal", arguments)]),
            _msg("tool", "y" * 400, uid=f"t{index}a", tool_call_id=f"c{index}a"),
            _msg("tool", "z" * 400, uid=f"t{index}b", tool_call_id=f"c{index}b")]


def _uids(conversation):
    return [message.get("message_uid") for message in conversation]


def _store_path(tmp_path, session=SESSION):
    return Path(tmp_path) / "ctxpkg" / session


def _store(tmp_path, session=SESSION):
    return EpisodeStore(_store_path(tmp_path, session))


def _state(tmp_path, session=SESSION):
    return _view().ViewState.load(_store(tmp_path, session))


def _seed(tmp_path, session=SESSION, **fields):
    """Write ``view.json`` as a previous process left it."""
    state = _state(tmp_path, session)
    for name, value in fields.items():
        setattr(state, name, value)
    state.save(_store(tmp_path, session))
    return state


def _rows(tmp_path, name="passes.jsonl", session=SESSION):
    path = _store_path(tmp_path, session) / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _raw(tmp_path, name="passes.jsonl", session=SESSION):
    path = _store_path(tmp_path, session) / name
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _recorder(action="structure", summary="the step was finished"):
    """A judge that records exactly what the pass offered it and structures every candidate."""
    seen: list[list[tuple]] = []

    def judge(found, state_note):
        seen.append([(candidate.id, candidate.uid, candidate.kind, candidate.chars, candidate.text)
                     for candidate in found] + [("note", state_note)])
        return {"decisions": [{"id": candidate.id, "action": action, "summary": summary}
                              for candidate in found]}

    judge.seen = seen
    return judge


def _pass(tmp_path, conversation, *, session=SESSION, judge=None, raw=None, request=None,
          prefill=0, now=NOW, ttl=TTL):
    """One pass over ``conversation``, stamped as after a full idle of the tier."""
    view = _view()
    store = _store(tmp_path, session)
    state = view.ViewState.load(store)
    state.last_request_at = now - 2 * ttl
    state.save(store)
    req = request if request is not None else [_system(), *conversation]
    history = [dict(message) for message in (conversation if raw is None else raw)]
    result = view.run_pass(
        req, _uids(conversation), history, state, store,
        judge or _recorder(), now, settings=load_settings(), prefill_count=prefill,
        ttl_s=ttl, clock="cold", tier_s=ttl,
    )
    return result, _rows(tmp_path, session=session), req


def _scenario(*, keep_turns=KEEP_TURNS, max_candidates=40, marker="noted", turn5_text=None):
    """Nine turns: every rule carries a turn it owns, and most of them carry a done signal too.

    Turn 1 is the head (and a uid-None turn, a done turn, an in-note turn); turn 2 is uid-None; turn 3 is
    already structured; turn 4 is named in the state note; turn 5 is the one eligible ``done`` turn; turn 6
    is not due; turns 7-8 are inside ``keep_turns``; turn 9 is the turn in flight (and uid-None).
    """
    rows = _plain_turn(1, uid_none=True, done=True, text=f"work step 1 --done {NOTE_ID}")
    rows += _plain_turn(2, uid_none=True, done=True)
    rows += _plain_turn(3, done=True, text=f"work step 3 --done {NOTE_ID}")
    rows += _plain_turn(4, done=True, text=f"work step 4 --done {NOTE_ID}")
    rows += _plain_turn(5, done=True, text=turn5_text or f"work step 5 --done {marker}")
    rows += _plain_turn(6)
    rows += _plain_turn(7)
    rows += _plain_turn(8)
    rows += _plain_turn(9, uid_none=True, done=True)
    return rows


def _scenario_state(tmp_path, *, session=SESSION):
    """The state the scenario's turns are judged against: turn 3 structured, a note naming turn 4's id."""
    return _seed(tmp_path, session=session, structured={"a3": "ep-0001"},
                 state_note=f"[ctxpkg state]\ngoal: {NOTE_ID}")


# ── the key off: today's rows, byte for byte ───────────────────────────────


def test_debug_off_rows_unchanged(tmp_path, monkeypatch):
    """``debug`` absent and ``debug: False`` write the very same row: today's keys, today's values, same bytes."""
    conversation = _scenario()

    _configure(monkeypatch)
    _scenario_state(tmp_path)
    _result, absent, _req = _pass(tmp_path, conversation, session=SESSION)
    _configure(monkeypatch, debug=False)
    _scenario_state(tmp_path, session=OTHER_SESSION)
    _result, off, _req = _pass(tmp_path, conversation, session=OTHER_SESSION)

    assert set(absent[0]) == TODAY_KEYS
    assert set(off[0]) == TODAY_KEYS, "the debug keys are not written while the key is off"
    assert not (set(absent[0]) & DEBUG_KEYS) and not (set(off[0]) & DEBUG_KEYS)
    # The values are today's too: the one eligible turn was structured, nothing was stubbed or kept.
    assert (off[0]["status"], off[0]["candidates"], off[0]["structured"], off[0]["stubbed"]) == ("ok", 1, 1, 0)
    assert off[0]["refs"] == ["ep-0001"] and off[0]["at"] == NOW and off[0]["idle_s"] == 2 * TTL
    assert _raw(tmp_path, session=OTHER_SESSION) == _raw(tmp_path, session=SESSION), (
        "a row written with ``debug: False`` is byte-for-byte the row written without the key")


# ── the counts, by the first rule that skipped each turn ───────────────────


def test_counts_by_first_rule(tmp_path, monkeypatch):
    """One count per skipped turn, by its FIRST rule; every key present; the eligible turn is not counted."""
    _configure(monkeypatch, debug=True)
    view = _view()
    conversation = _scenario()
    _scenario_state(tmp_path)

    counts: dict = {}
    found = view.candidates([_system(), *conversation], _uids(conversation), conversation,
                            _state(tmp_path), load_settings(), store=_store(tmp_path), now=NOW,
                            counts=counts)

    assert [candidate.uid for candidate in found] == ["u5"], "the eligible turn is the pass's one candidate"
    assert counts == {"head": 1, "current": 1, "uid_none": 1, "recent": 2, "structured": 1,
                      "in_note": 1, "not_due": 1, "eligible": 1, "capped": False}, (
        "each turn counted once: the head turn is also uid-None, the structured turn also in-note and the "
        "turn in flight also uid-None, and the first rule wins")
    assert set(counts) == set(RULES) | {"eligible", "capped"}

    # The out-argument is optional: a caller that does not pass it reads the candidates as today.
    assert [candidate.uid for candidate in view.candidates(
        [_system(), *conversation], _uids(conversation), conversation, _state(tmp_path),
        load_settings(), store=_store(tmp_path), now=NOW)] == ["u5"]

    # ``keep_turns`` covering the whole transcript: recent now owns every turn it can, and it is checked
    # before ``structured``/``in_note``/eligibility, while head, current and uid-None still win over it.
    wide: dict = {}
    found = view.candidates([_system(), *conversation], _uids(conversation), conversation,
                            _state(tmp_path), _settings(keep_turns=9),
                            store=_store(tmp_path), now=NOW, counts=wide)
    assert found == [], "every turn is inside the window: nothing is eligible"
    assert wide == {"head": 1, "current": 1, "uid_none": 1, "recent": 6, "structured": 0,
                    "in_note": 0, "not_due": 0, "eligible": 0, "capped": False}

    # A supplied tally is complete even when the scan never starts: a request that does not align reads no
    # turn, and the dict is zero-filled all the same (a stale key from an earlier pass does not survive).
    stale = {"head": 9, "bogus": 1}
    assert view.candidates([_system()], [], [], _state(tmp_path), load_settings(),
                           store=_store(tmp_path), now=NOW, counts=stale) == [], (
        "an empty uid list does not align, so nothing is read")
    assert stale == {"head": 0, "current": 0, "uid_none": 0, "recent": 0, "structured": 0,
                     "in_note": 0, "not_due": 0, "eligible": 0, "capped": False}, (
        "every key present, 0 when none, and no key the rules do not name")

    # The same early return with the key off leaves the caller's dict exactly as it was passed.
    _configure(monkeypatch)
    untouched = {"head": 9}
    assert view.candidates([_system()], [], [], _state(tmp_path), load_settings(),
                           store=_store(tmp_path), now=NOW, counts=untouched) == []
    assert untouched == {"head": 9}, "the counts exist only while the key is on"


_STRUCTURE_LEAVES = ("keep_turns", "old_after_minutes", "min_stub_chars", "max_candidates",
                     "candidate_chars", "state_note_chars", "timeout_seconds")


def _settings(**overrides):
    """The configured settings with a window or cap replaced; ``debug`` keeps coming from the config."""
    from dataclasses import replace

    settings = load_settings()
    leaves = {name: value for name, value in overrides.items() if name in _STRUCTURE_LEAVES}
    return replace(settings, structure=replace(settings.structure, **leaves))


# ── the head turn, explicitly ─────────────────────────────────────────────


def test_head_turn_counted(tmp_path, monkeypatch):
    """The head is counted once as head however many rows it holds, and its own results are never offered."""
    _configure(monkeypatch, debug=True, keep_turns=2)
    view = _view()
    settings = load_settings()

    head = _recall_turn(1, uid_none=True, done=True)          # a cold recall: a result a pass could take
    conversation = head + _recall_turn(2) + _plain_turn(3) + _plain_turn(4) + _plain_turn(5) + _plain_turn(6)
    counts: dict = {}
    found = view.candidates([_system(), *conversation], _uids(conversation), conversation,
                            _state(tmp_path), settings, store=_store(tmp_path), now=NOW, counts=counts)

    assert [candidate.uid for candidate in found] == ["tr2"], (
        "the head's identical cold recall is kept out; turn 2's is the control that proves it would be offered")
    assert counts["head"] == 1, "four messages in the head turn, one head count"
    assert counts["current"] == 1 and counts["recent"] == 1, "turns 5 and 6: recent and the turn in flight"
    assert counts["not_due"] == 3, "turns 2, 3 and 4 carry no signal and are counted not due"
    assert counts["eligible"] == 1
    assert counts["head"] + counts["current"] + counts["recent"] + counts["not_due"] == _turns_of(
        conversation), "every turn is counted exactly once"

    # ``keep_turns: 0``: the head is still protected, and a one-turn request is head, not current.
    alone = [_msg("user", "the only ask", uid="u1"), _msg("assistant", "the only answer", uid="a1")]
    tight: dict = {}
    view.candidates([_system(), *alone], _uids(alone), alone, _state(tmp_path),
                    _settings(keep_turns=0), store=_store(tmp_path), now=NOW, counts=tight)
    assert tight == {"head": 1, "current": 0, "uid_none": 0, "recent": 0, "structured": 0,
                     "in_note": 0, "not_due": 0, "eligible": 0, "capped": False}, (
        "head comes before current, so the one-turn request is counted head")


def _turns_of(conversation):
    """How many turns ``conversation`` holds: one per user message, leading rows joining the first."""
    turns = 0
    current = False
    for message in conversation:
        if message.get("role") == "user" and current:
            turns += 1
        current = True
    return turns + 1 if current else turns


# ── eligible and the cap ──────────────────────────────────────────────────


def test_eligible_and_capped(tmp_path, monkeypatch):
    """The cap ends a scan: eligible is what was found, capped says it, and the counts stop there."""
    _configure(monkeypatch, debug=True, keep_turns=2)
    view = _view()

    conversation = _plain_turn(1)
    conversation += _plain_turn(2, done=True)
    conversation += _plain_turn(3, done=True)
    conversation += _plain_turn(4, done=True)
    conversation += _plain_turn(5)
    conversation += _plain_turn(6)
    conversation += _plain_turn(7)
    conversation += _plain_turn(8, done=True)                 # the turn in flight, too

    def _tally(settings):
        counts: dict = {}
        found = view.candidates([_system(), *conversation], _uids(conversation), conversation,
                                _state(tmp_path), settings, store=_store(tmp_path), now=NOW, counts=counts)
        return found, counts

    capped_found, capped = _tally(_settings(keep_turns=2, max_candidates=2))
    assert len(capped_found) == 2 and capped["eligible"] == 2 and capped["capped"] is True
    assert capped == {"head": 1, "current": 0, "uid_none": 0, "recent": 0, "structured": 0,
                      "in_note": 0, "not_due": 0, "eligible": 2, "capped": True}, (
        "the scan stopped in turn 3: turns 4-8 are neither counted nor read")

    free_found, free = _tally(_settings(keep_turns=2, max_candidates=40))
    assert len(free_found) == 3 and free["capped"] is False
    assert free == {"head": 1, "current": 1, "uid_none": 0, "recent": 1, "structured": 0,
                    "in_note": 0, "not_due": 2, "eligible": 3, "capped": False}
    assert free["head"] + free["current"] + free["recent"] + free["not_due"] + free["eligible"] == 8

    # A cap reached inside a turn's tool results ends the pass the same way.
    tools = _recall_turn(1) + _tool_turn(2, args=SHARED_ARGS) + _tool_turn(3, args=SHARED_ARGS) \
        + _tool_turn(4, args=SHARED_ARGS) + _plain_turn(5) + _plain_turn(6)
    tool_counts: dict = {}
    found = view.candidates([_system(), *tools], _uids(tools), tools, _state(tmp_path),
                            _settings(keep_turns=2, max_candidates=1), store=_store(tmp_path),
                            now=NOW, counts=tool_counts)
    assert [candidate.uid for candidate in found] == ["t2"]
    assert tool_counts == {"head": 1, "current": 0, "uid_none": 0, "recent": 0, "structured": 0,
                           "in_note": 0, "not_due": 1, "eligible": 1, "capped": True}, (
        "the cap ended the scan inside turn 2's tool result")

    uncapped: dict = {}
    found = view.candidates([_system(), *tools], _uids(tools), tools, _state(tmp_path),
                            _settings(keep_turns=2, max_candidates=40), store=_store(tmp_path),
                            now=NOW, counts=uncapped)
    assert [candidate.uid for candidate in found] == ["t2", "t3"]
    assert (uncapped["eligible"], uncapped["capped"], uncapped["not_due"]) == (2, False, 3)

    # A pass that finds nothing still writes every key, 0 where nothing was counted.
    _configure(monkeypatch, debug=True, keep_turns=2)
    nothing = _plain_turn(1, done=True) + _plain_turn(2, done=True) + _plain_turn(3)
    _result, rows, _req = _pass(tmp_path, nothing, session="20260103_120000_00000000")
    row = rows[0]
    assert row["status"] == "no_candidates" and set(row) == TODAY_KEYS | DEBUG_KEYS
    assert row["excluded"] == {"head": 1, "current": 1, "uid_none": 0, "recent": 1, "structured": 0,
                               "in_note": 0, "not_due": 0}
    assert (row["eligible"], row["capped"]) == (0, False) and type(row["tokens_est"]) is int


# ── the token estimate ───────────────────────────────────────────────────


def test_tokens_est_is_rough(tmp_path, monkeypatch):
    """``tokens_est`` is the request's own ``rough()`` figure, not the history's, and it is an estimate."""
    _configure(monkeypatch, debug=True)
    view = _view()
    conversation = _scenario()
    _scenario_state(tmp_path)
    dropped = _msg("user", "a row the request dropped " + "z" * 4000, uid="u-dropped")
    history = [dict(message) for message in conversation] + [dropped]

    _result, rows, request = _pass(tmp_path, conversation, raw=history)
    row = rows[0]
    assert type(row["tokens_est"]) is int and row["tokens_est"] > 0
    assert row["tokens_est"] == view.rough(request), "the request's own rough estimate"
    assert row["rough_tokens_before"] == view.rough(history), "today's figure still measures the history"
    assert row["tokens_est"] < row["rough_tokens_before"], (
        "a 4000-char row the request dropped is in the history's figure and not in the request's")

    # A bigger request moves the estimate: it is measured, not a constant.
    prefill = _msg("user", "prefill " + "q" * 8000)
    _scenario_state(tmp_path, session=OTHER_SESSION)
    _result, rows, _req = _pass(tmp_path, conversation, session=OTHER_SESSION, raw=history,
                                request=[_system(), prefill, *conversation], prefill=1)
    assert rows[0]["tokens_est"] == view.rough([_system(), prefill, *conversation])
    assert rows[0]["tokens_est"] > row["tokens_est"] + 1000, (
        "the prefill's 8000 chars are in the request's estimate")


# ── the pass decides the same with the key on ────────────────────────────


def test_decisions_unchanged_with_debug(tmp_path, monkeypatch):
    """The candidates, the judge's input and the pass's result are identical with the key on or off."""
    conversation = _tool_turn(1) + _tool_turn(2, args=SHARED_ARGS) + _tool_turn(3, args=SHARED_ARGS) \
        + _plain_turn(4, done=True) + _plain_turn(5) + _plain_turn(6)

    _configure(monkeypatch)
    off_judge = _recorder()
    off_result, off_rows, _req = _pass(tmp_path, conversation, session=SESSION, judge=off_judge)
    _configure(monkeypatch, debug=True)
    on_judge = _recorder()
    on_result, on_rows, _req = _pass(tmp_path, conversation, session=OTHER_SESSION, judge=on_judge)

    assert on_judge.seen == off_judge.seen, "the same candidates, ids, kinds, texts and note reached the judge"
    assert off_rows[0] == {key: value for key, value in on_rows[0].items() if key not in DEBUG_KEYS}, (
        "the row differs only by the four debug aggregates")
    assert (on_result.status, on_result.refs, on_result.structured, on_result.stubbed) == \
        (off_result.status, off_result.refs, off_result.structured, off_result.stubbed)

    # The persisted view is the same file: the same blocks, stubs, structured uids and stamps.
    assert _raw(tmp_path, "view.json", session=OTHER_SESSION) == \
        _raw(tmp_path, "view.json", session=SESSION), "the pass moved the same things either way"
    assert (on_result.kept, on_result.marker_only, on_result.rough_tokens_after) == \
        (off_result.kept, off_result.marker_only, off_result.rough_tokens_after)
    assert on_rows[0]["refs"] and on_rows[0]["refs"] == off_rows[0]["refs"]

    # A turn blocked by ``structured`` or ``in_note`` still offers its own tool results, as step 4 did:
    # the two rules gate the whole-turn move only, never the turn's results. These are the two specimens
    # the r1 review measured on the parent, so their candidate lists and debug-off rows are step 5's.
    view = _view()
    shared = json.dumps({"command": "pytest -q tests/one"})

    def _off_row(session, conversation, **seed):
        """One debug-off pass: today's row, which is the parent's own decision for this conversation."""
        _configure(monkeypatch)
        _seed(tmp_path, session=session, **seed)
        _result, rows, _req = _pass(tmp_path, conversation, session=session)
        assert set(rows[0]) == TODAY_KEYS, "the key is off: today's keys only"
        return rows[0]

    def _on_row(session, conversation, **seed):
        _configure(monkeypatch, debug=True)
        _seed(tmp_path, session=session, **seed)
        _result, rows, _req = _pass(tmp_path, conversation, session=session)
        return rows[0]

    # (a) a turn with one of its uids already structured, holding two results of one repeated call.
    conv_a = _plain_turn(1) + _two_result_turn(2, shared) + _tool_turn(3, args=shared) \
        + _plain_turn(4) + _plain_turn(5) + _plain_turn(6)
    a_session = "20260104_120000_00000001"
    a_seed = {"structured": {"t2a": "ep-0001"}}
    _configure(monkeypatch, debug=True)
    a_state = _seed(tmp_path, session=a_session, **a_seed)
    found = view.candidates([_system(), *conv_a], _uids(conv_a), conv_a, a_state, load_settings(),
                            store=_store(tmp_path, a_session), now=NOW)
    assert [(candidate.uid, candidate.kind) for candidate in found] == [("t2b", "superseded")], (
        "the parent's result: the structured rule blocks the whole turn only, so the turn's other "
        "result is still offered")
    counts: dict = {}
    view.candidates([_system(), *conv_a], _uids(conv_a), conv_a, a_state, load_settings(),
                    store=_store(tmp_path, a_session), now=NOW, counts=counts)
    assert (counts["structured"], counts["eligible"], counts["not_due"]) == (1, 1, 1), (
        "the turn is counted once as structured, its offered result as eligible, and neither as not due")
    row_a = _off_row(a_session, conv_a, **a_seed)
    assert (row_a["status"], row_a["candidates"], row_a["structured"], row_a["stubbed"]) == \
        ("ok", 1, 1, 1), "the parent's debug-off row for the partially structured turn"
    assert row_a["refs"] == ["ep-0001"]
    assert {key: value for key, value in _on_row(a_session, conv_a, **a_seed).items()
            if key not in DEBUG_KEYS} == row_a

    # (b) the same turn with its text naming the state note's id, and nothing structured.
    conv_b = _plain_turn(1) + _two_result_turn(2, shared, text=f"the note holds {NOTE_ID}") \
        + _tool_turn(3, args=shared) + _plain_turn(4) + _plain_turn(5) + _plain_turn(6)
    b_session = "20260104_120000_00000002"
    b_seed = {"state_note": f"[ctxpkg state]\ngoal: {NOTE_ID}"}
    _configure(monkeypatch, debug=True)
    b_state = _seed(tmp_path, session=b_session, **b_seed)
    found = view.candidates([_system(), *conv_b], _uids(conv_b), conv_b, b_state, load_settings(),
                            store=_store(tmp_path, b_session), now=NOW)
    assert [(candidate.uid, candidate.kind) for candidate in found] == \
        [("t2a", "superseded"), ("t2b", "superseded")], (
        "the parent's result: the in-note rule blocks the whole turn only, so both of its results are "
        "offered")
    counts = {}
    view.candidates([_system(), *conv_b], _uids(conv_b), conv_b, b_state, load_settings(),
                    store=_store(tmp_path, b_session), now=NOW, counts=counts)
    assert (counts["in_note"], counts["eligible"], counts["not_due"]) == (1, 2, 1), (
        "the turn is counted once as in note, its two offered results as eligible, and neither as not due")
    row_b = _off_row(b_session, conv_b, **b_seed)
    assert (row_b["status"], row_b["candidates"], row_b["structured"], row_b["stubbed"]) == \
        ("ok", 2, 2, 2), "the parent's debug-off row for the note-named turn"
    assert row_b["refs"] == ["ep-0001", "ep-0002"]
    assert {key: value for key, value in _on_row(b_session, conv_b, **b_seed).items()
            if key not in DEBUG_KEYS} == row_b


# ── a non-bool value reads as false ──────────────────────────────────────


def test_non_bool_debug_is_off(tmp_path, monkeypatch):
    """Only the booleans read as the key; anything else is off, with today's rows and no counts filled."""
    _configure(monkeypatch, debug=True)
    assert load_settings().debug is True
    _configure(monkeypatch, debug=False)
    assert load_settings().debug is False
    _configure(monkeypatch)
    assert load_settings().debug is False, "the key ships off"

    for value in ("true", "1", 1, 0, 1.0, [], {"on": True}):
        _configure(monkeypatch, debug=value)
        assert load_settings().debug is False, f"{value!r} is not a bool"

    conversation = _scenario()
    _configure(monkeypatch, debug="true")
    _scenario_state(tmp_path)
    _result, quoted, _req = _pass(tmp_path, conversation, session=SESSION)
    _configure(monkeypatch)
    _scenario_state(tmp_path, session=OTHER_SESSION)
    _result, _absent, _req = _pass(tmp_path, conversation, session=OTHER_SESSION)

    assert set(quoted[0]) == TODAY_KEYS, "a quoted value writes today's row"
    assert _raw(tmp_path, session=SESSION) == _raw(tmp_path, session=OTHER_SESSION)

    # And the out-argument stays untouched while the key reads false: nothing is counted for nobody.
    counts: dict = {}
    _view().candidates([_system(), *conversation], _uids(conversation), conversation, _state(tmp_path),
                       load_settings(), store=_store(tmp_path), now=NOW, counts=counts)
    assert counts == {}, "the counts exist only while the key is on"


# ── the row carries aggregates only ─────────────────────────────────────


def test_debug_row_has_no_text(tmp_path, monkeypatch):
    """The debug keys hold counts and a flag: no candidate text, no uid, no ref."""
    _configure(monkeypatch, debug=True)
    secret = "candidate-text-marker-7f3a"
    conversation = _scenario(marker=secret)
    _scenario_state(tmp_path)

    _result, rows, _req = _pass(tmp_path, conversation)
    row = rows[0]
    assert set(row) == TODAY_KEYS | DEBUG_KEYS, "today's keys plus exactly the four aggregates"
    assert set(row["excluded"]) == set(RULES), "every rule present, 0 when none"
    assert all(type(value) is int and value >= 0 for value in row["excluded"].values())
    assert type(row["eligible"]) is int and type(row["tokens_est"]) is int and type(row["capped"]) is bool
    assert row["excluded"]["head"] == 1 and row["capped"] is False

    line = _raw(tmp_path)
    for fragment in (secret, "please look", "work step 5", "u5", "a5"):
        assert fragment not in line, f"{fragment!r} is not written by the debug row"

    _configure(monkeypatch)
    _scenario_state(tmp_path, session=OTHER_SESSION)
    _pass(tmp_path, conversation, session=OTHER_SESSION)
    plain = _rows(tmp_path, session=OTHER_SESSION)[0]
    assert set(plain) == TODAY_KEYS and not (set(plain) & DEBUG_KEYS)

"""The structured view and the keep-warm kill switch compose with the prompt-cache clock (plan keepwarm-port, step 3).

The ``ctxpkg`` structured view used to decide a pass on its own ``last_request_at`` stamp alone, so a
keep-alive sent outside ``select_context`` left the stamp stale and the first real request after a warm idle
ran a pass on a warm cache — exactly what K2 forbids. The host now binds the prompt-cache clock to the
context engine as two zero-argument callables (``engine.cache_state``, ``engine.cache_tier_s``) in
``agent/conversation_loop.py::_apply_context_engine_selection``, before its early return, so every engine has
them; the view asks ``cache_state()`` before a pass and keeps today's rule on ``"cold"``/``"unknown"``.

Every ``passes.jsonl`` row says which reading decided it (``clock=``) and which tier it measured against
(``tier_s=``). A structured seat also declines upstream's cold-cache offload: its persisted history is never
rewritten, and the decline is one ``offload_declined`` row. A view-off seat keeps upstream's offload
unchanged. ``prompt_caching.keep_warm: false`` arms no keep-alive timer and nothing else changes.

The engines are driven through the host hook wherever the binding is the claim, and through their own
methods where a row's fields are. Window shapes are real ``CacheEvent``s, so the real clock predicates decide
them; the store and ``cache/pruned`` live under ``tmp_path`` (``HERMES_HOME`` monkeypatched).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.config as config_module
import plugins.context_engine.ctxpkg.store as store_module
from agent.context_compressor import ContextCompressor
from agent.conversation_loop import _apply_context_engine_selection
from agent.prompt_cache_clock import ASSUMED, PROVEN, CacheEvent
from plugins.context_engine.ctxpkg import CtxpkgEngine

SESSION = "20260101_120000_abcdef12"
OTHER_SESSION = "20260102_090000_deadbeef"
TTL = 300


# ── fixtures and helpers ───────────────────────────────────────────────────


def _config(prompt_caching=None):
    return {
        "ctxpkg": {
            "warm_turns": 8,
            "max_episode_chars": 60_000,
            "summary_max_chars": 300,
            "view": "structured",
            "structure": {
                "keep_turns": 3,
                "old_after_minutes": 120,
                "min_stub_chars": 200,
                "max_candidates": 40,
                "candidate_chars": 4000,
                "state_note_chars": 1200,
                "timeout_seconds": 45,
            },
        },
        "prompt_caching": {"cache_ttl": "auto"} if prompt_caching is None else prompt_caching,
    }


@pytest.fixture(autouse=True)
def _hermetic_home(tmp_path, monkeypatch):
    """A throwaway home: the episode store, ``cache/pruned`` and the route store all land here."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: _config())
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SESSION_SOURCE_EXPLICIT", "HERMES_SINGLE_QUERY_SESSION"):
        monkeypatch.delenv(name, raising=False)


def _view():
    """The module under test, imported lazily so a red run fails per test, not at collection."""
    from plugins.context_engine.ctxpkg import view

    return view


class _Clock:
    """The view's own clock (``view.now_epoch``), injected; the prompt-cache clock reads real time."""

    def __init__(self, start: float = 1_000_000.0):
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += float(seconds)
        return self.t


def _clock(monkeypatch, start: float = 1_000_000.0) -> _Clock:
    clock = _Clock(start)
    monkeypatch.setattr(_view(), "now_epoch", clock)
    return clock


def _event(*, confidence=PROVEN, guaranteed=400.0, estimated=700.0, tier="5m", session=SESSION):
    """A real ``CacheEvent`` whose window is shaped by ``guaranteed``/``estimated`` seconds from now."""
    import time

    now = time.time()
    coverage = {} if estimated is None else {tier: now + estimated}
    return CacheEvent(
        route=("anthropic", "", "claude-opus-5-5"), destination=("anthropic", "", "claude-opus-5-5"),
        route_class="anthropic_spec", requested_ttl=tier, sent_at=now - 100, read_tokens=0,
        write_tokens=50_000, tier=tier, confidence=confidence, reason="declared", coverage=coverage,
        guaranteed_until=None if guaranteed is None else now + guaranteed,
        estimated_until=None if estimated is None else now + estimated, session_id=session, generation=None,
    )


def _msg(role, text=None, *, uid=None):
    message = {"role": role}
    if text is not None:
        message["content"] = text
    if uid is not None:
        message["message_uid"] = uid
    return message


def _system(text="You are a driver."):
    return {"role": "system", "content": text}


def _history(turns=4):
    """A short driver transcript with no candidates: a pass that runs records ``no_candidates``."""
    rows = []
    for index in range(1, turns + 1):
        rows.append(_msg("user", f"turn {index}: please look", uid=f"u{index}"))
        rows.append(_msg("assistant", f"answer {index}", uid=f"a{index}"))
    return rows


def _uids(conversation):
    return [message.get("message_uid") for message in conversation]


def _engine(tmp_path, monkeypatch, *, session=SESSION, ttl=TTL):
    """An engine over the throwaway home, with the compression settings the prune reads."""
    engine = CtxpkgEngine(model="test-model")
    engine.quiet_mode = True
    engine.protect_first_n = 2
    engine.protect_last_n = 4
    engine.proactive_prune_tokens = 1_000
    engine.proactive_prune_min_result_chars = 1_000
    engine.proactive_prune_min_reclaim_tokens = 1_000
    engine.context_length = 200_000
    engine.threshold_tokens = 100_000
    engine._session_id = session
    engine.view_allowed = True
    engine.cache_ttl_seconds = ttl
    return engine


def _fake_agent(engine, **overrides):
    agent = SimpleNamespace(
        context_compressor=engine, session_id=SESSION, model="claude-opus-5-5", provider="anthropic",
        base_url="", _cache_ttl="5m", _use_prompt_caching=True, _session_db=None,
        _prompt_cache_clock=None, _prompt_cache_clock_restored=True, _prompt_cache_compression_mark=0,
        _request_message_uids=None, prefill_messages=[], _context_engine_tool_names={"recall"},
        platform="discord", _memory_write_context="foreground", _persist_disabled=False,
        context_length=200_000,
    )
    for name, value in overrides.items():
        setattr(agent, name, value)
    return agent


def _store_path(tmp_path, session=SESSION):
    return Path(tmp_path) / "ctxpkg" / session


def _seed(tmp_path, session=SESSION, **fields):
    """Write ``view.json`` as a previous process left it."""
    state = _view().ViewState.load(store_module.EpisodeStore(_store_path(tmp_path, session)))
    for name, value in fields.items():
        setattr(state, name, value)
    state.save(store_module.EpisodeStore(_store_path(tmp_path, session)))
    return state


def _state(tmp_path, session=SESSION):
    return _view().ViewState.load(store_module.EpisodeStore(_store_path(tmp_path, session)))


def _rows(tmp_path, name, session=SESSION):
    path = _store_path(tmp_path, session) / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ask(agent, conversation, *, uids=None):
    """One provider request through the host hook (which binds the clock callables); returns ``(request, served)``."""
    engine = agent.context_compressor
    engine.request_uids = _uids(conversation) if uids is None else uids
    engine.prefill_count = 0
    agent._request_message_uids = engine.request_uids
    request = [_system(), *conversation]
    served = _apply_context_engine_selection(
        agent, request, [dict(message) for message in conversation], None,
        logger=__import__("logging").getLogger("test"),
    )
    return request, served


def _prune_transcript(rounds=12, chars=12_000):
    """A history whose old tool results are large enough for the cold prune's reclaim gate."""
    messages = [_system(), _msg("user", "read them all")]
    for index in range(rounds):
        call_id = f"call_{index}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{index}.py"})}}]})
        messages.append({"role": "tool", "tool_call_id": call_id,
                         "content": f"line {index}\n" + chr(65 + index % 26) * chars})
    return messages


# ── the keep-alive side (upstream's warmer, replayed from the view) ─────────

_OPUS = SimpleNamespace(input_cost_per_million=5, output_cost_per_million=25,
                        cache_read_cost_per_million=0.5, cache_write_cost_per_million=6.25)


class _Usage:
    def __init__(self, inp, out, read, write):
        self.input_tokens, self.output_tokens = inp, out
        self.cache_read_input_tokens, self.cache_creation_input_tokens = read, write


class _Client:
    """An SDK-shaped double: it sends the payload it is given and reports a cache write."""

    def __init__(self):
        self.calls = []
        self.options = None
        self.messages = SimpleNamespace(create=self._create)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @staticmethod
    def effective_output_cap(*, max_tokens=None, max_completion_tokens=None, **_):
        return max_completion_tokens or max_tokens

    def with_options(self, **kw):
        self.options = kw
        return self

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(usage=_Usage(3, 1, 119_997, 0), content=[], stop_reason="max_tokens")


_RESPONSE = SimpleNamespace(usage=_Usage(50, 30, 0, 119_950))


@pytest.fixture
def priced(monkeypatch):
    """The route is priced, so the warmer's economics admit a keep-alive (no live provider is called)."""
    from decimal import Decimal

    from agent.usage_pricing import PricingEntry

    entry = PricingEntry(**{key: Decimal(str(value)) for key, value in vars(_OPUS).items()},
                         source="official_docs_snapshot")
    monkeypatch.setattr("agent.usage_pricing.get_pricing_entry", lambda *a, **k: entry)
    monkeypatch.setattr("agent.prompt_cache_lifecycle.warmer.PromptCacheWarmer._pricing", lambda self: _OPUS)


def _warm_agent(engine, **overrides):
    """The ctxpkg agent plus what the warmer's clock fold and admission read."""
    return _fake_agent(
        engine, api_mode="anthropic_messages", _cache_disabled=False, _interrupt_requested=False,
        _anthropic_client=_Client(), api_key="", session_api_calls=7, _user_turn_count=4,
        _session_reset_epoch=0, _executing_tools=False, log_prefix="",
        session_prompt_tokens=0, session_completion_tokens=0, session_total_tokens=0, session_input_tokens=0,
        session_output_tokens=0, session_cache_read_tokens=0, session_cache_write_tokens=0,
        session_reasoning_tokens=0, session_estimated_cost_usd=0.0,
        **overrides,
    )


def _warm_request(messages):
    """An Anthropic-shaped request carrying the cache markers, whose messages are the view's served list."""
    return {
        "model": "claude-opus-5-5", "max_tokens": 8192, "stream": True,
        "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "terminal", "input_schema": {"type": "object"}}],
        "messages": [dict(message) for message in messages],
    }


def _fold(agent, request, response=_RESPONSE):
    """What the loop does before arming: fold the response into the shared prompt-cache clock."""
    from agent.prompt_cache_clock import attempt_facts, record_cache_response
    from agent.usage_pricing import normalize_usage

    attempt = attempt_facts(request)
    agent._prompt_cache_attempt = attempt
    return record_cache_response(
        agent, normalize_usage(response.usage, provider=agent.provider, api_mode=agent.api_mode),
        model=agent.model, provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode)


def _arm(agent, request, response=_RESPONSE):
    """Arm keep-alives over the request that just produced ``response``."""
    from agent.prompt_cache_lifecycle import get_prompt_cache_warmer

    _fold(agent, request, response)
    return get_prompt_cache_warmer(agent).start(request, response)


def _fire(warmer):
    """Fire the armed timer inline: cancel the real one, run its callback."""
    run = warmer._run
    assert run is not None and run.timer is not None, warmer.status
    run.timer.cancel()
    warmer._refresh(run)


# ── the view asks the clock before a pass ──────────────────────────────────


def test_no_pass_while_clock_warm(tmp_path, monkeypatch):
    """A warm clock refuses the pass today's stamp rule would run, and the refusal is stamped like any request."""
    clock = _clock(monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    _seed(tmp_path, last_request_at=clock.t - 2 * TTL)
    agent = _fake_agent(engine, _prompt_cache_clock=_event(guaranteed=400.0, estimated=700.0))
    conversation = _history()

    _request, served = _ask(agent, conversation)

    assert served and served != [], "a refused pass still serves the request (the view is not off)"
    rows = _rows(tmp_path, "passes.jsonl")
    assert [(row["status"], row.get("clock")) for row in rows] == [("clock_warm", "warm")], (
        "one row, the refusal's own status, and the reading that refused it")
    assert rows[0].get("tier_s") == TTL and rows[0]["ttl_s"] == TTL
    assert rows[0]["idle_s"] == 2 * TTL
    assert _state(tmp_path).last_pass_at is None, "no pass ran: last_pass_at stays untouched"

    # The request is stamped as on every request, so the next refusal needs another full idle of ttl_s.
    assert _state(tmp_path).last_request_at == clock.t
    clock.advance(TTL - 1)
    _ask(agent, conversation)
    assert len(_rows(tmp_path, "passes.jsonl")) == 1, "no row while today's rule would not pass either"
    clock.advance(TTL)  # a full idle measured from the stamp that request carried
    _ask(agent, conversation)
    assert [row["status"] for row in _rows(tmp_path, "passes.jsonl")] == ["clock_warm", "clock_warm"]


def test_maybe_warm_counts_as_warm(tmp_path, monkeypatch):
    """Guarantee past, estimate still ahead: the maybe-warm stretch counts as warm, so K2 errs toward not rewriting."""
    clock = _clock(monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    _seed(tmp_path, last_request_at=clock.t - 2 * TTL)
    agent = _fake_agent(engine, _prompt_cache_clock=_event(guaranteed=-10.0, estimated=700.0))

    _ask(agent, _history())

    rows = _rows(tmp_path, "passes.jsonl")
    assert [(row["status"], row.get("clock")) for row in rows] == [("clock_warm", "warm")]
    assert _state(tmp_path).last_pass_at is None, "a maybe-warm cache is never passed over"


def test_pass_when_clock_cold(tmp_path, monkeypatch):
    """A cold clock keeps today's rule exactly: once the tier has expired since the last request, the pass runs."""
    clock = _clock(monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    _seed(tmp_path, last_request_at=clock.t - 2 * TTL)
    agent = _fake_agent(engine, _prompt_cache_clock=_event(guaranteed=-700.0, estimated=-10.0))

    _ask(agent, _history())

    rows = _rows(tmp_path, "passes.jsonl")
    assert len(rows) == 1 and rows[0]["status"] != "clock_warm", "a cold clock never refuses"
    assert _state(tmp_path).last_pass_at == clock.t, "the pass ran"


def test_unknown_clock_keeps_stamp_rule(tmp_path, monkeypatch):
    """No window at all: today's two-arm rule decides, unchanged (a pass after an idle, none after a pass)."""
    clock = _clock(monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    _seed(tmp_path, last_request_at=clock.t - 2 * TTL)
    agent = _fake_agent(engine)

    _ask(agent, _history())

    rows = _rows(tmp_path, "passes.jsonl")
    assert len(rows) == 1 and rows[0]["status"] != "clock_warm"
    assert _state(tmp_path).last_pass_at == clock.t

    clock.advance(TTL + 5)
    _ask(agent, _history())
    assert len(_rows(tmp_path, "passes.jsonl")) == 1, (
        "last_pass_at < last_request_at is the second half of today's rule, and an unknown clock does not add to it")


def test_assumed_window_past_estimate_is_unknown(tmp_path, monkeypatch):
    """An assumed window is no proof: past its estimate it reads unknown, not cold, so today's rule still decides."""
    clock = _clock(monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    _seed(tmp_path, last_request_at=clock.t - 2 * TTL)
    agent = _fake_agent(engine, _prompt_cache_clock=_event(confidence=ASSUMED, guaranteed=-10.0, estimated=-5.0))

    _ask(agent, _history())

    rows = _rows(tmp_path, "passes.jsonl")
    assert [row.get("clock") for row in rows] == ["unknown"], "an assumed window past its estimate is unknown"
    assert rows[0]["status"] != "clock_warm" and _state(tmp_path).last_pass_at == clock.t, (
        "unknown keeps today's rule: the pass runs")


def test_pass_row_records_clock_state(tmp_path, monkeypatch):
    """Every row carries the reading and the tier it was measured against: the clock's tier first, the host's ttl as the floor."""
    clock = _clock(monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    _seed(tmp_path, last_request_at=clock.t - 2 * TTL)
    agent = _fake_agent(engine, _prompt_cache_clock=_event(tier="1h", guaranteed=-4000.0, estimated=-10.0))
    conversation = _history()

    _ask(agent, conversation)

    row = _rows(tmp_path, "passes.jsonl")[0]
    assert (row.get("clock"), row["ttl_s"], row.get("tier_s")) == ("cold", TTL, 3600), (
        "the clock's own tier (1h) wins over the host's 5m stamp figure")

    # A window the clock cannot name falls back to the host's ttl_s, and the row still says so.
    other = _engine(tmp_path, monkeypatch, session=OTHER_SESSION)
    _seed(tmp_path, session=OTHER_SESSION, last_request_at=clock.t - 2 * TTL)
    _ask(_fake_agent(other, session_id=OTHER_SESSION), _history())
    fallback = _rows(tmp_path, "passes.jsonl", session=OTHER_SESSION)[0]
    assert (fallback.get("clock"), fallback["ttl_s"], fallback.get("tier_s")) == ("unknown", TTL, TTL)

    # A misaligned request's own row carries the same two fields.
    _ask(agent, conversation, uids=["only-one-uid"])
    off = _rows(tmp_path, "passes.jsonl")[-1]
    assert (off["status"], off.get("clock"), off.get("tier_s")) == ("view_off", "cold", 3600)


# ── the structured seat declines the offload ───────────────────────────────


def test_structured_engine_declines_offload(tmp_path, monkeypatch):
    """A structured seat hands the list back untouched, writes no archive and no state row, and records the decline."""
    clock = _clock(monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    _seed(tmp_path, last_request_at=clock.t - 2 * TTL)
    agent = _fake_agent(engine, _prompt_cache_clock=_event(guaranteed=-700.0, estimated=-10.0))
    _ask(agent, _history())  # the host binds cache_state/cache_tier_s here
    messages = _prune_transcript()
    before = [dict(message) for message in messages]
    database = tmp_path / "state.db"
    database.write_bytes(b"unchanged")

    pruned, count = engine.prune_tool_results_only(messages, 200_000, cold_cache=True, turn_start=None)

    assert pruned is messages and count == 0, "the declined offload hands back the caller's own list"
    assert messages == before, "no message is rewritten"
    assert database.read_bytes() == b"unchanged", "nothing is written to state.db"
    assert not (tmp_path / "cache" / "pruned").exists(), "no result is archived under cache/pruned"
    declined = [row for row in _rows(tmp_path, "passes.jsonl") if row["status"] == "offload_declined"]
    assert len(declined) == 1
    assert (declined[0].get("clock"), declined[0].get("tier_s"), declined[0]["cold_cache"]) == ("cold", TTL, True)
    assert declined[0]["at"] == clock.t

    # cold_cache is recorded as given, and an engine with no callable bound yet records nulls.
    engine.prune_tool_results_only(messages, None, cold_cache=False, turn_start=3)
    engine.prune_tool_results_only(messages, None)
    assert [row["cold_cache"] for row in _rows(tmp_path, "passes.jsonl")
            if row["status"] == "offload_declined"] == [True, False, False]
    unbound = _engine(tmp_path, monkeypatch, session=OTHER_SESSION)
    unbound.prune_tool_results_only(messages, None, cold_cache=True)
    last = _rows(tmp_path, "passes.jsonl", session=OTHER_SESSION)[-1]
    assert (last["status"], last.get("clock"), last.get("tier_s")) == ("offload_declined", None, None)


def test_offload_unchanged_when_view_off(tmp_path, monkeypatch):
    """A view-off ctxpkg seat keeps upstream's cold offload: the inherited prune shortens results and archives them."""
    monkeypatch.setattr(config_module, "load_config_readonly",
                        lambda: {"ctxpkg": {"view": "off"}, "prompt_caching": {"cache_ttl": "auto"}})
    engine = _engine(tmp_path, monkeypatch)
    messages = _prune_transcript()

    pruned, count = engine.prune_tool_results_only(messages, 200_000, cold_cache=True)

    assert count and pruned is not messages, "the inherited prune runs when the view is off"
    archives = list((tmp_path / "cache" / "pruned").iterdir())
    assert archives, "every shortened result keeps its original under cache/pruned"
    assert not [row for row in _rows(tmp_path, "passes.jsonl")
                if row.get("status") == "offload_declined"], "a view-off seat records no decline"


def test_override_accepts_cold_cache_keywords(tmp_path, monkeypatch):
    """The override keeps the base signature, so upstream's callers still pass both keywords to it."""
    base = inspect.signature(ContextCompressor.prune_tool_results_only)
    own = inspect.signature(CtxpkgEngine.prune_tool_results_only)
    assert CtxpkgEngine.prune_tool_results_only is not ContextCompressor.prune_tool_results_only, (
        "ctxpkg must define the override, not inherit the base method")
    assert [(name, parameter.kind, parameter.default) for name, parameter in own.parameters.items()] == \
        [(name, parameter.kind, parameter.default) for name, parameter in base.parameters.items()]

    engine = _engine(tmp_path, monkeypatch)
    messages = _prune_transcript()
    assert engine.prune_tool_results_only(messages, current_tokens=None, cold_cache=True, turn_start=0) \
        == (messages, 0)


def test_edge_compact_uses_ctxpkg_compress(tmp_path, monkeypatch):
    """The edge is upstream's: its trigger reaches the agent's compression with force off, and a ctxpkg seat's
    compaction is ctxpkg's own ``compress`` (the method the compression path calls on the engine)."""
    from agent.conversation_compression_manual import CompressRequest, compress_now
    from agent.prompt_cache_lifecycle.edge import TRIGGER

    assert TRIGGER == "cache_expiry"
    engine = _engine(tmp_path, monkeypatch)
    assert engine.compress.__func__ is CtxpkgEngine.compress, (
        "the compaction an edge job reaches on a ctxpkg seat is CtxpkgEngine.compress")

    seen = {}

    def _compress_context(messages, system_message, **kwargs):
        seen.update(kwargs)
        return messages[-2:], system_message

    agent = SimpleNamespace(_compress_context=_compress_context, compression_summary={"headline": "Compressed"},
                            _compression_skipped_due_to_lock=False)
    result = compress_now(agent, _history(), CompressRequest(), trigger=TRIGGER)

    assert seen["trigger"] == "cache_expiry" and seen["force"] is False
    assert result.status == "compressed"


def test_keepalive_replays_served_view(priced, tmp_path, monkeypatch):
    """A keep-alive re-sends exactly the bytes the view served, and never runs the context engine to build them."""
    _clock(monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    _seed(tmp_path, blocks=["[ctxpkg references ep-0001–ep-0002]\nep-0001 · done · ids: none"], view_turn=3)
    agent = _warm_agent(engine)
    conversation = _history()

    request, served = _ask(agent, conversation)

    assert served != request, "the view changed the request (a block pair sits after the head)"
    calls = {"select": 0}
    real_select = engine.select_context

    def _spy(*args, **kwargs):
        calls["select"] += 1
        return real_select(*args, **kwargs)

    engine.select_context = _spy
    assert _arm(agent, _warm_request(served)) is None, agent._prompt_cache_warmer.status
    _fire(agent._prompt_cache_warmer)

    sent = agent._anthropic_client.calls[-1]
    assert sent["messages"] == [dict(message) for message in served], (
        "the keep-alive re-sends what the view served, byte for byte")
    assert sent["max_tokens"] == 1 and "stream" not in sent
    assert calls["select"] == 0, "a keep-alive never calls select_context"


# ── the kill switch ────────────────────────────────────────────────────────


def test_keep_warm_default_true(tmp_path, monkeypatch):
    """``prompt_caching.keep_warm`` ships on, beside ``cache_ttl``, and a config without it keeps the default."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    block = DEFAULT_CONFIG["prompt_caching"]
    assert block["keep_warm"] is True, "the switch is on by default"
    assert "cache_ttl" in block, "the key sits inside the same prompt_caching block"
    assert DEFAULT_CONFIG["prompt_caching"]["keep_warm"] is True

    from agent.prompt_cache_lifecycle.warmer import keep_warm_enabled

    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"prompt_caching": {}})
    assert keep_warm_enabled() is True, "a raw config mapping without the key keeps the default on"
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"prompt_caching": {"keep_warm": "false"}})
    assert keep_warm_enabled() is False, "the off words a config may carry all read as off"
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"prompt_caching": {"keep_warm": True}})
    assert keep_warm_enabled() is True


def test_keep_warm_false_arms_no_timer(priced, tmp_path, monkeypatch):
    """``keep_warm: false`` returns before arming: no warmer is built and no timer exists; true arms as today."""
    from agent.prompt_cache_lifecycle import start_prompt_cache_warming

    for value, arms in ((False, False), (True, True)):
        monkeypatch.setattr(config_module, "load_config_readonly",
                            lambda value=value: _config({"cache_ttl": "auto", "keep_warm": value}))
        engine = _engine(tmp_path, monkeypatch)
        agent = _warm_agent(engine)
        request = _warm_request(_history())

        _fold(agent, request)  # the loop folds the response into the clock first; it is warm
        start_prompt_cache_warming(agent, request, _RESPONSE)

        warmer = getattr(agent, "_prompt_cache_warmer", None)
        if arms:
            assert warmer is not None and warmer.status["state"] == "scheduled", warmer.status if warmer else None
        else:
            assert warmer is None, "keep_warm: false returns before a warmer (or a timer) exists"

"""Pre-turn spoken brief for Discord voice-input turns (opt-in per profile).

Real seams: ``GatewayRunner._run_agent`` → ``_run_agent_inner`` (the pre-turn position), the real
``gateway.voice_brief`` delivery path, and the real ``DiscordAdapter.play_in_voice_channel``
strict flag. Fakes live only at the edges: the model endpoint, the TTS provider, the platform
adapter (playback / text post).

Order is the contract: model sentence → playback complete → text post → turn starts. Any failure
means no turn. Disabled or typed turns are untouched.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway import voice_brief
_REAL_ASK_MODEL = voice_brief._ask_model

ORDER: list = []
EDGE: list = []
MODEL_OUTPUT = "You want me to check the deployment logs and report the error."
CHAT_ID = "123"
GUILD_ID = 111


class _NoopAgent:
    """Agent stub: records that the turn started, returns immediately."""

    def __init__(self, *args, **kwargs):
        self.tools = []
        self.model = kwargs.get("model", "test-model")
        self.provider = kwargs.get("provider", "test-provider")
        self.session_id = kwargs.get("session_id", "session-1")
        self.context_compressor = None
        self.is_interrupted = False

    def run_conversation(self, user_message, conversation_history=None, task_id=None,
                         persist_user_message=None, persist_user_timestamp=None):
        ORDER.append(("turn",))
        return {"final_response": "Done.", "messages": [], "api_calls": 1, "completed": True}


class _EdgeAdapter:
    """Platform edge: playback + text post + ack, recording observed order."""

    def __init__(self, *, play_ok=True, post_ok=True, hold=None):
        self._voice_text_channels = {GUILD_ID: CHAT_ID}
        self.play_ok, self.post_ok, self.hold = play_ok, post_ok, hold
        self.play_started = asyncio.Event()
        self.posted: list[str] = []
        self.played: list[tuple] = []
        self.acks: list[int] = []

    def voice_mixer_active(self, guild_id):
        return True

    def is_in_voice_channel(self, guild_id):
        return True

    def _should_auto_tts_for_chat(self, chat_id):
        return False

    def get_pending_message(self, session_key):
        return None

    async def play_in_voice_channel(self, guild_id, audio_path, strict=False, *, kind="reply"):
        self.played.append((guild_id, audio_path, strict, os.path.isfile(audio_path)))
        ORDER.append(("play", guild_id, os.path.isfile(audio_path)))
        if self.hold is not None:
            self.play_started.set()
            await self.hold.wait()
        return self.play_ok

    async def play_ack_in_voice(self, guild_id):
        self.acks.append(guild_id)
        ORDER.append(("ack", guild_id))
        return True

    async def send(self, chat_id, content, **kwargs):
        self.posted.append(content)
        ORDER.append(("post", chat_id, content))
        return SimpleNamespace(success=self.post_ok, error=None if self.post_ok else "post failed")


@pytest.fixture(autouse=True)
def _reset_order():
    ORDER.clear()
    yield
    ORDER.clear()


@pytest.fixture
def edge(monkeypatch):
    """Fake the three edges and answer with ``MODEL_OUTPUT``."""
    adapter = _EdgeAdapter()

    async def fake_ask(route, messages):
        ORDER.append(("model", route.get("provider"), route.get("model")))
        assert messages and "The user said this by voice:" in messages[-1]["content"]
        if getattr(monkeypatch, "model_raises", False):
            raise RuntimeError("model exploded")
        return MODEL_OUTPUT

    def fake_tts(text, output_path=None, **_kwargs):
        ORDER.append(("synth", text))
        if getattr(monkeypatch, "tts_fails", False):
            return json.dumps({"success": False, "error": "tts exploded"})
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as fh:
            fh.write(b"ID3fake")
        return json.dumps({"success": True, "file_path": output_path})

    from tools import tts_tool

    monkeypatch.setattr(voice_brief, "_ask_model", fake_ask)
    monkeypatch.setattr(tts_tool, "text_to_speech_tool", fake_tts)
    monkeypatch.setattr(gateway_run.GatewayRunner, "_delivery_adapter_for", lambda self, source: adapter)
    EDGE[:] = [adapter]
    return adapter


@pytest.mark.parametrize("spoken,route", [
    ("Please check the deployment logs", {"provider": "provider-a", "model": "ops-agent"}),
    ("Summarize the main point of this poem.", {"provider": "provider-b", "model": "literary-agent"}),
    ("What is the weather like in Paris?", {"provider": "provider-a", "model": "general-agent"}),
    ("Help me plan a vegetarian dinner for four.", {"provider": "provider-c", "model": "meal-agent"}),
])
def test_model_request_describes_understanding_and_next_action_without_confirmation(monkeypatch, spoken, route):
    from agent import auxiliary_client

    endpoint = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="I'll check the logs."))]
    ))
    monkeypatch.setattr(auxiliary_client, "async_call_llm", endpoint)
    asyncio.run(voice_brief._ask_model(route, voice_brief.brief_messages(spoken)))
    # The brief asks for its own auxiliary task; its route is config, not a call argument (explicit
    # args outrank auxiliary.<task>.*, so a route kwarg here would make every pin unreachable).
    assert endpoint.await_args.kwargs["task"] == "voice_brief"
    assert endpoint.await_args.kwargs["main_runtime"] == {
        "provider": route["provider"], "model": route["model"],
        "base_url": None, "api_key": None, "api_mode": None,
    }
    for key in ("provider", "model", "base_url", "api_key"):
        assert key not in endpoint.await_args.kwargs
    messages = endpoint.await_args.kwargs["messages"]
    assert messages == [
        {"role": "system", "content": (
            "In one brief, natural sentence, tell the requester what you understood, then what you'll "
            "do now. Address them directly in your own words. Avoid answering the request "
            "itself. Keep it under 200 characters."
        )},
        {"role": "user", "content": f'The user said this by voice:\n"""\n{spoken}\n"""'},
    ]
    assert "tools" not in endpoint.await_args.kwargs
    # No token cap: reasoning models bill thinking against max_tokens and starved the sentence.
    assert "max_tokens" not in endpoint.await_args.kwargs
    assert endpoint.await_args.kwargs["reasoning_config"] == {"enabled": False}
    # One budget: the router applies auxiliary.voice_brief.timeout itself.
    assert "timeout" not in endpoint.await_args.kwargs


def _source(chat_id: str = CHAT_ID) -> SessionSource:
    return SessionSource(
        platform=Platform.DISCORD, chat_id=chat_id, chat_type="group", user_id="u1",
        guild_id=str(GUILD_ID),
    )


def _make_runner(brief_enabled: bool = True, proxy: str = "", adapter=None):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._ephemeral_system_prompt = ""
    runner._prefill_messages = []
    runner._reasoning_config = None
    runner._service_tier = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._running_agents = {}
    runner._pending_model_notes = {}
    runner._session_db = None
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner._session_model_overrides = {}
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner.config = SimpleNamespace(streaming=None, multiplex_profiles=False)
    runner.session_store = SimpleNamespace(
        get_or_create_session=lambda source: SimpleNamespace(session_id="session-1"),
        load_transcript=lambda session_id: [],
    )
    runner._get_or_create_gateway_honcho = lambda session_key: (None, None)
    runner._enrich_message_with_vision = AsyncMock(return_value="ENRICHED")
    runner._gateway_loop = None
    runner._get_proxy_url = lambda: proxy
    return runner


def _config(brief_enabled: bool) -> dict:
    return {
        "agent": {"model": "test-model"},
        "discord": {"voice_brief": {"enabled": brief_enabled}},
    }


def _wire(monkeypatch, tmp_path, *, brief_enabled=True, proxy="", api_mode="chat_completions"):
    (tmp_path / "config.yaml").write_text("agent:\n  model: test-model\n", encoding="utf-8")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_env_path", tmp_path / ".env")
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda *a, **k: _config(brief_enabled))
    monkeypatch.setattr(gateway_run, "_resolve_gateway_model", lambda config=None: "test-model")
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs",
        lambda: {"provider": "openrouter", "api_mode": api_mode,
                 "base_url": "https://openrouter.ai/api/v1", "api_key": "k"},
    )
    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = _NoopAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)

    from hermes_cli import tools_config
    monkeypatch.setattr(tools_config, "_get_platform_tools", lambda user_config, platform_key: {"core"})


def _run(runner, message_type):
    if EDGE:
        runner.adapters = {Platform.DISCORD: EDGE[0]}

    async def _go():
        return await runner._run_agent(
            message="check the deploy logs",
            context_prompt="",
            history=[],
            source=_source(),
            session_id="session-1",
            session_key="agent:main:discord:group:123",
            message_type=message_type,
        )

    return asyncio.new_event_loop().run_until_complete(_go())


# ---------------------------------------------------------------------------
# Order / success
# ---------------------------------------------------------------------------

def test_brief_speaks_and_posts_before_the_turn(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path)
    result = _run(_make_runner(), MessageType.VOICE)

    assert [step[0] for step in ORDER] == ["model", "synth", "play", "post", "turn"]
    assert result["final_response"] == "Done."
    assert edge.posted == [MODEL_OUTPUT]
    assert edge.played and edge.played[0][0] == GUILD_ID and edge.played[0][2] is True
    assert edge.played[0][3] is True  # audio existed at playback time


def test_brief_is_the_models_own_sentence_not_a_canned_phrase(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path)
    _run(_make_runner(), MessageType.VOICE)

    spoken = edge.played and ORDER[1][1]
    assert spoken == MODEL_OUTPUT
    assert edge.posted == [MODEL_OUTPUT]
    canned = {"Let me look into that.", "One moment.", "Checking on that now.", "Give it a sec.", "On it."}
    assert edge.posted[0] not in canned


def test_long_model_output_is_capped(edge, monkeypatch, tmp_path):
    global MODEL_OUTPUT
    MODEL_OUTPUT = "You want me to " + ("check every deployment log entry and then " * 20) + "report back."
    try:
        _wire(monkeypatch, tmp_path)
        _run(_make_runner(), MessageType.VOICE)
    finally:
        MODEL_OUTPUT = "You want me to check the deployment logs and report the error."
    assert edge.posted == [] and edge.played == []
    assert ("turn",) not in ORDER
    assert not any(step[0] == "synth" for step in ORDER)


def test_empty_model_output_refuses_instead_of_inventing_a_phrase(edge, monkeypatch, tmp_path):
    global MODEL_OUTPUT
    MODEL_OUTPUT = "   \n  "
    try:
        _wire(monkeypatch, tmp_path)
        result = _run(_make_runner(), MessageType.VOICE)
    finally:
        MODEL_OUTPUT = "You want me to check the deployment logs and report the error."
    assert ("turn",) not in ORDER
    assert "no sentence returned" in result["final_response"]
    assert edge.played == [] and edge.posted == []


def test_clean_brief_unwraps_quotes_and_one_lines_whitespace():
    assert voice_brief.clean_brief('  "You want the\ndeploy logs."  ') == "You want the deploy logs."
    assert voice_brief.clean_brief("\u201cHi\u201d") == "Hi"
    assert voice_brief.clean_brief("   ") == ""


# ---------------------------------------------------------------------------
# Ordering under suspension: playback is awaited before the turn
# ---------------------------------------------------------------------------

def test_playback_held_means_the_turn_never_starts(edge, monkeypatch, tmp_path):
    held = asyncio.Event()
    edge.hold = held
    _wire(monkeypatch, tmp_path)
    runner = _make_runner()
    runner.adapters = {Platform.DISCORD: edge}

    async def _go():
        task = asyncio.create_task(runner._run_agent(
            message="check the deploy logs", context_prompt="", history=[], source=_source(),
            session_id="session-1", session_key="agent:main:discord:group:123",
            message_type=MessageType.VOICE,
        ))
        await asyncio.wait_for(edge.play_started.wait(), timeout=5)
        await asyncio.sleep(0.1)
        assert ("turn",) not in ORDER          # blocked on playback, turn not started
        assert not edge.posted                 # text post is after playback, not before
        held.set()
        return await task

    result = asyncio.new_event_loop().run_until_complete(_go())
    assert [step[0] for step in ORDER] == ["model", "synth", "play", "post", "turn"]
    assert result["final_response"] == "Done."


# ---------------------------------------------------------------------------
# Failures refuse the turn (visible text, no work)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("failure", ["model", "tts", "playback", "post"])
def test_any_failure_refuses_the_turn_visibly(edge, monkeypatch, tmp_path, failure):
    _wire(monkeypatch, tmp_path)
    if failure == "model":
        monkeypatch.model_raises = True
    elif failure == "tts":
        monkeypatch.tts_fails = True
    elif failure == "playback":
        edge.play_ok = False
    else:
        edge.post_ok = False

    result = _run(_make_runner(), MessageType.VOICE)

    assert ("turn",) not in ORDER
    assert voice_brief.FAILED_TEXT in result["final_response"]
    assert "Done." not in result["final_response"]
    if failure == "playback":
        assert edge.posted == []  # post never happens after a playback failure


def test_playback_failure_reports_not_complete(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path)
    edge.play_ok = False
    result = _run(_make_runner(), MessageType.VOICE)
    assert "playback did not complete" in result["final_response"]


def test_missing_voice_binding_refuses_visibly(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path)
    edge._voice_text_channels = {}
    result = _run(_make_runner(), MessageType.VOICE)
    assert ("turn",) not in ORDER
    assert "no bound voice channel" in result["final_response"]


# ---------------------------------------------------------------------------
# Off / typed turns are untouched
# ---------------------------------------------------------------------------

def test_disabled_voice_turn_is_unchanged(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path, brief_enabled=False)
    result = _run(_make_runner(), MessageType.VOICE)
    assert [step[0] for step in ORDER] == ["turn"]
    assert result["final_response"] == "Done."
    assert edge.played == [] and edge.posted == []


def test_typed_turn_is_unchanged_even_when_enabled(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path, brief_enabled=True)
    result = _run(_make_runner(), None)
    assert [step[0] for step in ORDER] == ["turn"]
    for key, value in (("final_response", "Done."), ("messages", []), ("api_calls", 1), ("completed", True)):
        assert result[key] == value
    assert edge.played == [] and edge.posted == []


def test_typed_turn_result_is_identical_with_the_setting_on_and_off(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path, brief_enabled=True)
    with_setting = _run(_make_runner(), None)
    ORDER.clear()
    _wire(monkeypatch, tmp_path, brief_enabled=False)
    without_setting = _run(_make_runner(), None)
    assert with_setting == without_setting


# ---------------------------------------------------------------------------
# No duplicate canned ack
# ---------------------------------------------------------------------------

def test_brief_replaces_the_canned_ack_for_this_turn(edge, monkeypatch, tmp_path):
    captured = {}

    class _CapturingAgent(_NoopAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["agent"] = self

    _wire(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "run_agent", types.ModuleType("run_agent"))
    sys.modules["run_agent"].AIAgent = _CapturingAgent

    _run(_make_runner(), MessageType.VOICE)

    # The ack callback is only wired when a guild slot is present; the brief cleared it.
    assert captured["agent"].tool_start_callback is None
    assert edge.acks == []


def test_disabled_voice_turn_keeps_the_ack_wiring(edge, monkeypatch, tmp_path):
    captured = {}

    class _CapturingAgent(_NoopAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["agent"] = self

    _wire(monkeypatch, tmp_path, brief_enabled=False)
    monkeypatch.setitem(sys.modules, "run_agent", types.ModuleType("run_agent"))
    sys.modules["run_agent"].AIAgent = _CapturingAgent

    _run(_make_runner(), MessageType.VOICE)
    assert captured["agent"].tool_start_callback is not None


# ---------------------------------------------------------------------------
# Routes that own execution refuse before any work
# ---------------------------------------------------------------------------

def test_proxy_route_refuses_before_any_work(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path)
    runner = _make_runner(proxy="http://127.0.0.1:9")
    runner.adapters = {Platform.DISCORD: edge}

    async def _must_not_run(**kwargs):
        raise AssertionError("proxy path must not run")

    monkeypatch.setattr(gateway_run.GatewayRunner, "_run_agent_via_proxy", _must_not_run)
    result = asyncio.new_event_loop().run_until_complete(runner._run_agent(
        message="check the deploy logs", context_prompt="", history=[], source=_source(),
        session_id="session-1", session_key="agent:main:discord:group:123",
        message_type=MessageType.VOICE,
    ))
    assert result["final_response"] == voice_brief.UNSUPPORTED_ROUTE_TEXT
    assert ORDER == []


def test_codex_app_server_route_refuses_before_any_work(edge, monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path, api_mode="codex_app_server")
    result = _run(_make_runner(), MessageType.VOICE)
    assert result["final_response"] == voice_brief.UNSUPPORTED_ROUTE_TEXT
    assert ORDER == []


# ---------------------------------------------------------------------------
# Adapter: the opt-in strict flag cannot change existing callers
# ---------------------------------------------------------------------------

def _bare_adapter():
    from plugins.platforms.discord.adapter import DiscordAdapter

    adapter = object.__new__(DiscordAdapter)
    adapter.platform = Platform.DISCORD
    adapter._voice_clients = {GUILD_ID: MagicMock()}
    adapter._voice_clients[GUILD_ID].is_connected.return_value = True
    adapter._voice_receivers = {}
    adapter._voice_mixers = {}
    adapter._voice_fx_cfg = {"lead_silence_ms": 0}
    adapter._cancel_voice_timeout = lambda guild_id: None
    adapter._reset_voice_timeout = lambda guild_id: None
    adapter._lead_silence_bytes = lambda: b""

    async def _timeout(audio_path):
        return -1  # forces the wait below to time out immediately

    adapter._playback_timeout_for_audio = _timeout
    return adapter


def test_reasoning_only_response_is_not_spoken(edge, monkeypatch, tmp_path):
    from agent import auxiliary_client
    async def response(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, reasoning="secret reasoning"))])
    monkeypatch.setattr(auxiliary_client, "async_call_llm", response)
    monkeypatch.setattr(voice_brief, "_ask_model", _REAL_ASK_MODEL)
    _wire(monkeypatch, tmp_path)
    result = _run(_make_runner(), MessageType.VOICE)
    assert "no sentence returned" in result["final_response"]
    assert not edge.played and not edge.posted and ("turn",) not in ORDER


def test_tts_timeout_cleans_late_file(edge, monkeypatch, tmp_path):
    from tools import tts_tool
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    paths = []
    def slow_tts(text, output_path=None, **kwargs):
        paths.append(output_path)
        started.set()
        assert release.wait(5)
        with open(output_path, "wb") as f:
            f.write(b"late")
        finished.set()
        return json.dumps({"success": True, "file_path": output_path})
    monkeypatch.setattr(tts_tool, "text_to_speech_tool", slow_tts)
    monkeypatch.setattr(voice_brief, "TTS_TIMEOUT_S", 0.05)
    monkeypatch.setattr(voice_brief.tempfile, "tempdir", str(tmp_path))
    async def go():
        try:
            with pytest.raises(voice_brief.VoiceBriefError):
                await voice_brief.deliver_preturn_brief(adapter=edge, guild_id=GUILD_ID, chat_id=CHAT_ID, message="hi", route={})
            assert started.is_set() and not finished.is_set()
            release.set()
            assert await asyncio.to_thread(finished.wait, 5)
            for _ in range(100):
                if not os.path.exists(paths[0]):
                    break
                await asyncio.sleep(.01)
            assert not os.path.exists(paths[0])
        finally:
            release.set()
    asyncio.run(go())


def test_brief_synthesizes_with_the_profile_voice_not_the_root_voice(monkeypatch, tmp_path):
    """The brief's TTS worker runs in the caller's context: a seat's profile home (a ContextVar) picks
    the profile's ``tts.edge.voice``, never the root config's. Real config resolution; only the Edge
    SDK is faked (records the voice it was asked for)."""
    from tools import tts_tool

    root, profile = tmp_path / "root", tmp_path / "profiles" / "seat"
    for home, voice in ((root, "en-US-RootVoiceNeural"), (profile, "en-GB-ProfileVoiceNeural")):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(
            f"tts:\n  provider: edge\n  edge:\n    voice: {voice}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    voices: list[str] = []

    class _Communicate:
        def __init__(self, text, voice=None, **kwargs):
            voices.append(voice)

        async def save(self, path):
            await asyncio.to_thread(Path(path).write_bytes, b"ID3fake")

    monkeypatch.setattr(tts_tool, "_import_edge_tts", lambda: SimpleNamespace(Communicate=_Communicate))
    monkeypatch.setattr(voice_brief, "_ask_model", lambda route, messages: asyncio.sleep(0, MODEL_OUTPUT))
    adapter = _EdgeAdapter()

    async def go():
        with gateway_run._profile_runtime_scope(profile, prepared_secret_scope={}):
            return await voice_brief.deliver_preturn_brief(
                adapter=adapter, guild_id=GUILD_ID, chat_id=CHAT_ID, message="hi", route={})

    assert asyncio.run(go()) == MODEL_OUTPUT
    assert voices == ["en-GB-ProfileVoiceNeural"]


def test_concurrent_briefs_synthesize_with_each_profiles_own_credentials(monkeypatch, tmp_path):
    """Two seats brief at once: each worker-side synthesis (the tool call AND the Edge run inside it)
    resolves the key from its own profile's secret scope, never the root env or the other seat's.
    Real ``_profile_runtime_scope`` and config resolution; only the Edge SDK and the model are faked."""
    from agent.secret_scope import get_secret
    from tools import tts_tool
    from tools.tool_backend_helpers import resolve_provider_secret

    key = "ELEVENLABS_API_KEY"
    root = tmp_path / "root"
    seats = {name: tmp_path / "profiles" / name for name in ("alpha", "beta")}
    for home, voice in ((root, "en-US-RootVoiceNeural"), *((h, f"en-GB-{n}Neural") for n, h in seats.items())):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(
            f"tts:\n  provider: edge\n  edge:\n    voice: {voice}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv(key, "root-key")

    seen: dict[str, list] = {"tool": [], "edge": []}
    both_in_worker = threading.Barrier(2, timeout=5)  # proves the two syntheses overlap
    real_tts = tts_tool.text_to_speech_tool

    def spy_tts(*args, **kwargs):
        seen["tool"].append(resolve_provider_secret(key, "elevenlabs"))
        both_in_worker.wait()
        return real_tts(*args, **kwargs)

    class _Communicate:
        def __init__(self, text, voice=None, **kwargs):
            seen["edge"].append((voice, get_secret(key)))

        async def save(self, path):
            await asyncio.to_thread(Path(path).write_bytes, b"ID3fake")

    monkeypatch.setattr(tts_tool, "text_to_speech_tool", spy_tts)
    monkeypatch.setattr(tts_tool, "_import_edge_tts", lambda: SimpleNamespace(Communicate=_Communicate))
    monkeypatch.setattr(voice_brief, "_ask_model", lambda route, messages: asyncio.sleep(0, MODEL_OUTPUT))

    async def brief(name):
        with gateway_run._profile_runtime_scope(seats[name], prepared_secret_scope={key: f"{name}-key"}):
            return await voice_brief.deliver_preturn_brief(
                adapter=_EdgeAdapter(), guild_id=GUILD_ID, chat_id=CHAT_ID, message="hi", route={})

    async def go():
        return await asyncio.gather(brief("alpha"), brief("beta"))

    assert asyncio.run(go()) == [MODEL_OUTPUT, MODEL_OUTPUT]
    assert sorted(seen["tool"]) == ["alpha-key", "beta-key"]
    assert sorted(seen["edge"]) == [("en-GB-alphaNeural", "alpha-key"), ("en-GB-betaNeural", "beta-key")]


def test_strict_legacy_stop_callback_is_not_completion(monkeypatch):
    adapter = _bare_adapter()
    vc = adapter._voice_clients[GUILD_ID]
    vc.is_playing.return_value = False
    async def timeout(path): return 1
    adapter._playback_timeout_for_audio = timeout
    def play(source, after):
        after(None)  # Discord also invokes this on stop, without reading the source.
    vc.play.side_effect = play
    assert asyncio.run(adapter.play_in_voice_channel(GUILD_ID, "/tmp/nope.mp3", strict=True)) is False


def test_strict_mixer_stop_is_not_completion(monkeypatch):
    from plugins.platforms.discord.voice_mixer import VoiceMixer
    from plugins.platforms.discord import adapter as module
    mixer = VoiceMixer()
    adapter = _bare_adapter()
    adapter._voice_mixers[GUILD_ID] = mixer
    async def timeout(audio_path): return 2
    adapter._playback_timeout_for_audio = timeout
    monkeypatch.setattr(module._voice_mixer_module(), "decode_to_pcm", lambda path: b"1234")
    async def go():
        task = asyncio.create_task(adapter.play_in_voice_channel(GUILD_ID, "unused", strict=True))
        while not mixer.speech_active:
            await asyncio.sleep(.001)
        mixer.stop_speech()
        return await task
    assert asyncio.run(go()) is False


def test_strict_legacy_natural_eof_completes(monkeypatch):
    from plugins.platforms.discord import adapter as module
    adapter = _bare_adapter()
    vc = adapter._voice_clients[GUILD_ID]
    vc.is_playing.return_value = False
    async def timeout(audio_path): return 1
    adapter._playback_timeout_for_audio = timeout
    class PCM:
        def __init__(self, *args, **kwargs): self.frames = iter([b"\x00" * 3840, b""])
        def read(self): return next(self.frames)
        def is_opus(self): return False
        def cleanup(self): pass
    class AudioSource:
        pass
    monkeypatch.setattr(module, "discord", SimpleNamespace(
        AudioSource=AudioSource, FFmpegPCMAudio=PCM,
        PCMVolumeTransformer=lambda source, volume: source,
    ))
    def play(source, after):
        assert source.read()
        assert not source.read()
        after(None)
    vc.play.side_effect = play
    assert asyncio.run(adapter.play_in_voice_channel(GUILD_ID, "unused", strict=True)) is True


def test_strict_mixer_natural_eof_completes(monkeypatch):
    pytest.importorskip("numpy", reason="the voice extra (numpy) is not installed")
    from plugins.platforms.discord.voice_mixer import VoiceMixer
    from plugins.platforms.discord import adapter as module
    mixer = VoiceMixer()
    adapter = _bare_adapter()
    adapter._voice_mixers[GUILD_ID] = mixer
    async def timeout(audio_path): return 2
    adapter._playback_timeout_for_audio = timeout
    monkeypatch.setattr(module._voice_mixer_module(), "decode_to_pcm", lambda path: b"1234")
    async def go():
        task = asyncio.create_task(adapter.play_in_voice_channel(GUILD_ID, "unused", strict=True))
        while not mixer.speech_active:
            await asyncio.sleep(.001)
        mixer.read()
        mixer.read()
        return await task
    assert asyncio.run(go()) is True


def test_playback_timeout_returns_true_by_default_and_false_when_strict(monkeypatch):
    adapter = _bare_adapter()

    async def _go():
        default_result = await adapter.play_in_voice_channel(GUILD_ID, "/tmp/nope.mp3")
        strict_result = await adapter.play_in_voice_channel(GUILD_ID, "/tmp/nope.mp3", strict=True)
        return default_result, strict_result

    default_result, strict_result = asyncio.new_event_loop().run_until_complete(_go())
    assert default_result is True   # historical contract preserved (play_tts / run_voice)
    assert strict_result is False   # the brief can treat a cut-off clip as failure


# ---------------------------------------------------------------------------
# Skips: speech busy, or the user already said something newer
# ---------------------------------------------------------------------------

SESSION_KEY = "agent:main:discord:group:123"


def _skips(caplog) -> list[str]:
    return [
        record.getMessage() for record in caplog.records
        if record.name == "gateway.voice_brief" and "Voice brief skipped" in record.getMessage()
    ]


def _unreadable(*args, **kwargs):
    """A FIFO read that fails the way an unreadable state.db does."""
    raise RuntimeError("state.db is unreadable")


def test_brief_skipped_while_speech_is_busy(edge, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="gateway.voice_brief")
    edge.voice_speech_busy = lambda guild_id: True
    _wire(monkeypatch, tmp_path)
    runner = _make_runner()
    runner._voice_ack_guild_for = lambda source: GUILD_ID
    contexts = []
    real_build = gateway_run.GatewayRunner._run_agent_build_turn_context

    def build(self, *args, **kwargs):
        built = real_build(self, *args, **kwargs)
        contexts.append(built[0])
        return built

    monkeypatch.setattr(gateway_run.GatewayRunner, "_run_agent_build_turn_context", build)

    result = _run(runner, MessageType.VOICE)

    assert [step[0] for step in ORDER] == ["turn"]
    assert edge.posted == [] and edge.played == []
    assert result["final_response"] == "Done."
    assert _skips(caplog) == ["Voice brief skipped (guild=111, reason=speech-busy)"]
    # D2: the skip leaves the canned ack armed, so the turn behaves as it does with the brief off.
    assert [ctx._voice_ack_guild for ctx in contexts] == [[GUILD_ID]]


def test_brief_skipped_when_a_newer_voice_input_is_held(edge, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="gateway.voice_brief")
    newer = MessageEvent(text="next", message_type=MessageType.VOICE, source=_source())
    edge._pending_messages = {SESSION_KEY: newer}
    _wire(monkeypatch, tmp_path)

    result = _run(_make_runner(), MessageType.VOICE)

    assert [step[0] for step in ORDER] == ["turn"]
    assert edge.posted == [] and edge.played == []
    assert result["final_response"] == "Done."
    assert _skips(caplog) == ["Voice brief skipped (guild=111, reason=newer-input)"]
    # Peeked, never popped: the user's next utterance is still queued for its own turn.
    assert edge._pending_messages[SESSION_KEY] is newer


def test_a_newer_text_input_does_not_skip_the_brief(edge, monkeypatch, tmp_path):
    typed = MessageEvent(text="next", message_type=MessageType.TEXT, source=_source())
    edge._pending_messages = {SESSION_KEY: typed}
    _wire(monkeypatch, tmp_path)

    result = _run(_make_runner(), MessageType.VOICE)

    assert [step[0] for step in ORDER] == ["model", "synth", "play", "post", "turn"]
    assert edge.played and edge.posted == [MODEL_OUTPUT]
    assert result["final_response"] == "Done."


def test_a_clip_started_meanwhile_leaves_the_text_post_only(edge, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="gateway.voice_brief")
    calls = []

    def busy(guild_id):
        calls.append(guild_id)
        return len(calls) > 1   # idle at the pre-turn check, busy by the time the clip would play

    edge.voice_speech_busy = busy
    _wire(monkeypatch, tmp_path)

    result = _run(_make_runner(), MessageType.VOICE)

    assert [step[0] for step in ORDER] == ["model", "synth", "post", "turn"]
    assert edge.played == []
    assert edge.posted == [MODEL_OUTPUT]
    assert result["final_response"] == "Done."
    assert _skips(caplog) == ["Voice brief skipped (guild=111, reason=started-meanwhile)"]


def test_newer_voice_input_held_reads_the_fifo(owner, monkeypatch):
    import hermes_state_runtime
    from hermes_state_runtime import (
        admit_session_input, claim_session_input, list_session_admissions, rehome_queued_inputs,
    )

    ref = owner.register(_source())
    session_id = ref.session_id
    session_key = owner.sessions[session_id].route
    runner = SimpleNamespace(session_authority=owner)

    def admit(sid, request_id, text, message_type):
        envelope = {"event": {"message_id": request_id}}
        if message_type:
            envelope["message_type"] = message_type
        return admit_session_input(
            owner.db, epoch=owner.epoch, principal_id="messaging:t", session_id=sid,
            request_id=request_id, payload={"text": text, "native_text_v1": envelope},
        )

    def held(sid=session_id, key=session_key):
        return voice_brief.newer_voice_input_held(
            runner, adapter=None, session_key=key, session_id=sid,
        )

    admit(session_id, "m1", "say this", "voice")
    assert claim_session_input(owner.db, epoch=owner.epoch, session_id=session_id)
    assert held() is False                  # only the head the running turn claimed
    admit(session_id, "m2", "typed behind it", None)
    assert held() is False                  # a queued TEXT input is not a newer voice input
    admit(session_id, "m3", "and then this", "voice")
    assert held() is True                   # a queued VOICE input is

    # A queued voice row at or below the started row's seq is NOT newer: FIFO place is the order of
    # admission, not the moment a row lands in this session's queue. The state is real — a rehome
    # (a /branch hand-off, the compression auto-reset) re-targets still-queued inputs onto another
    # session and keeps their seq, so the destination can hold a queued row older than its own
    # running turn. A floor of -1 would count it and skip a brief for an utterance already answered.
    donor = owner.register(_source(chat_id="456")).session_id
    target = owner.register(_source(chat_id="789")).session_id
    admit(donor, "d1", "older voice", "voice")
    admit(target, "t1", "turn in progress", "voice")
    started = claim_session_input(owner.db, epoch=owner.epoch, session_id=target)
    assert isinstance(started, dict) and started["status"] == "started"
    moved = rehome_queued_inputs(
        owner.db, epoch=owner.epoch, old_session_id=donor, new_session_id=target,
        principal_prefix="messaging:",
    )
    rows = {row["request_id"]: row for row in list_session_admissions(owner.db, session_id=target)}
    assert moved == [rows["d1"]["admission_id"]]
    assert rows["d1"]["status"] == "queued" and rows["t1"]["status"] == "started"
    assert rows["d1"]["seq"] < rows["t1"]["seq"], "the moved row must sit below the started row"
    assert held(target, owner.sessions[target].route) is False

    # The whole probe is guarded: a read that fails reads False instead of raising, so a check that
    # cannot see the FIFO can never block the turn. (The read works just above: it says True.)
    assert held() is True
    monkeypatch.setattr(hermes_state_runtime, "list_session_admissions", _unreadable)
    assert held() is False

    # The floor also leaves a STEERING transfer out of the running turn's place. No writer can make
    # status='started' with outcome='steering' (steer_session_input commits terminal+steering and
    # _requeue_transfer writes it back to queued), so that half of the condition is unreachable
    # through the real FIFO and has no row-level case here; it stays as defence for the receipt
    # reading that maps a transfer to 'started' (SessionAuthority._receipt).



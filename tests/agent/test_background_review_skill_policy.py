"""Automatic skill policy (`auxiliary.background_review.skill_policy`).

The selector is per profile and applies to the AUTOMATIC post-turn review lane only:
unset/native is byte-identical to today, ``off`` suppresses automatic skill writes while
keeping memory, and a bounded UTF-8 prompt file in the profile home replaces only the skill
instruction. Explicit ``/refine`` is attended and unchanged.

These tests drive the real spawn path and the real dispatch whitelist (not just the
resolver): ``spawn_background_review_thread`` builds the prompt, its target runs
``_run_review_in_thread`` against a fake fork, and the whitelist installed for that fork is
captured.
"""

from __future__ import annotations

import hashlib
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import background_review as br
from hermes_constants import get_hermes_home


# Pinned before the selector existed: native prompt bytes must not drift.
_NATIVE_SKILL_PROMPT_SHA256 = "34339ea685172e604be30e369cdd6fb313b4bbcb34bd5e9bd058d9eebd282038"
_NATIVE_COMBINED_PROMPT_SHA256 = "3582eec1d1736d8501ba99122ad257595328a56fcff477db9d74e8d7163b9c7a"
_NATIVE_MEMORY_PROMPT_SHA256 = "b5ceb4e4b14d61e4f27ce084b595813c32ced62cb431bc26067c6ec3096f03a2"


class _FakeFork:
    def __init__(self) -> None:
        self._memory_enabled = True
        self._user_profile_enabled = False
        self._session_messages: list[dict] = []
        self.calls: list[dict] = []
        self._review_attended = None

    def run_conversation(self, **kwargs):
        self.calls.append(kwargs)

    def release_clients(self) -> None:
        pass


def _agent(**overrides):
    agent = SimpleNamespace(
        model="test-model", provider="openai", platform="test", session_id="sess",
        _memory_enabled=True, _user_profile_enabled=False,
        _background_review_agent=None, _background_review_run=None,
        _background_review_lock=threading.Lock(),
        _active_children=[], _active_children_lock=threading.Lock(),
        background_review_callback=None, memory_notifications="on",
        warnings=[],
    )
    agent._emit_warning = agent.warnings.append
    agent._safe_print = lambda *_a, **_k: None
    for key, value in overrides.items():
        setattr(agent, key, value)
    return agent


class _Harness:
    """Runs one spawn end to end and records the fork + the whitelist it was given."""

    def __init__(self) -> None:
        self.forks: list[_FakeFork] = []
        self.whitelists: list[dict] = []

    def __call__(self, monkeypatch):
        harness = self

        def fake_build(agent, task_cfg=None, *, max_iterations, write_origin="background_review"):
            fork = _FakeFork()
            harness.forks.append(fork)
            return fork, {}, False

        def fake_set_whitelist(tools, deny_msg_fmt=None, **kwargs):
            harness.whitelists.append({"tools": set(tools), "deny": deny_msg_fmt})

        monkeypatch.setattr(br, "build_cache_parity_fork", fake_build)
        monkeypatch.setattr(br, "thread_scoped_silence", lambda: nullcontext())
        monkeypatch.setattr(br, "_set_thread_approval_callback", lambda *_a, **_k: None)
        monkeypatch.setattr("hermes_cli.plugins.set_thread_tool_whitelist", fake_set_whitelist)
        monkeypatch.setattr("hermes_cli.plugins.clear_thread_tool_whitelist", lambda: None)
        monkeypatch.setattr("tools.skills_tool.bind_turn_secret_capture", lambda _cb: nullcontext())
        return harness


@pytest.fixture
def run_spawn(monkeypatch):
    return _Harness()(monkeypatch)


def _spawn_and_run(agent, run_spawn, *, review_memory, review_skills, task_cfg, explicit=False):
    target, prompt = br.spawn_background_review_thread(
        agent, [{"role": "user", "content": "hi"}], review_memory=review_memory,
        review_skills=review_skills, task_cfg=task_cfg, explicit=explicit)
    if target is not None:
        target()
    return target, prompt, run_spawn


def _write_policy(home: Path, name: str, text: str) -> Path:
    path = home / name
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Unset / native: byte-identical
# ---------------------------------------------------------------------------

def test_native_prompt_bytes_are_pinned():
    assert hashlib.sha256(br._SKILL_REVIEW_PROMPT.encode("utf-8")).hexdigest() == _NATIVE_SKILL_PROMPT_SHA256
    assert hashlib.sha256(br._COMBINED_REVIEW_PROMPT.encode("utf-8")).hexdigest() == _NATIVE_COMBINED_PROMPT_SHA256
    assert hashlib.sha256(br._MEMORY_REVIEW_PROMPT.encode("utf-8")).hexdigest() == _NATIVE_MEMORY_PROMPT_SHA256
    # The split that enables a custom skill half must not change the composed bytes.
    assert br._COMBINED_REVIEW_PROMPT == br._COMBINED_MEMORY_PREFIX + br._COMBINED_SKILL_SECTION


def test_unset_skill_only_prompt_is_native(run_spawn):
    agent = _agent()
    target, prompt, _h = _spawn_and_run(agent, run_spawn, review_memory=False, review_skills=True, task_cfg={})
    assert prompt == br._SKILL_REVIEW_PROMPT
    assert target is not None


def test_unset_mixed_prompt_is_native(run_spawn):
    agent = _agent()
    _target, prompt, _h = _spawn_and_run(agent, run_spawn, review_memory=True, review_skills=True, task_cfg={})
    assert prompt == br._COMBINED_REVIEW_PROMPT


# ---------------------------------------------------------------------------
# Custom policy
# ---------------------------------------------------------------------------

def test_custom_skills_only_is_exactly_one_fork_with_the_file_text(monkeypatch, run_spawn):
    home = get_hermes_home()
    _write_policy(home, "skill-policy.md", "Review the completed work for one durable improvement.\n")
    agent = _agent()
    target, prompt, harness = _spawn_and_run(
        agent, run_spawn, review_memory=False, review_skills=True,
        task_cfg={"skill_policy": "skill-policy.md"})

    assert target is not None
    assert prompt == "Review the completed work for one durable improvement."
    assert len(harness.forks) == 1, "custom policy must spawn exactly one review fork"
    fork = harness.forks[0]
    assert len(fork.calls) == 1
    sent = fork.calls[0]["user_message"]
    assert sent.startswith(prompt)
    assert "skill_manage" in harness.whitelists[0]["tools"]


def test_custom_mixed_replaces_only_the_skill_half(monkeypatch, run_spawn):
    home = get_hermes_home()
    _write_policy(home, "skill-policy.md", "Find one durable improvement and prove it.")
    agent = _agent()
    _target, prompt, harness = _spawn_and_run(
        agent, run_spawn, review_memory=True, review_skills=True,
        task_cfg={"skill_policy": "skill-policy.md"})

    assert prompt.startswith(br._COMBINED_MEMORY_PREFIX)
    assert prompt.endswith("**Skills**: Find one durable improvement and prove it.")
    # The native memory instruction survives verbatim ...
    assert "USER.md (memory tool, target='user')" in prompt
    # ... and the native skill instruction is gone.
    assert "most sessions produce at least one skill update" not in prompt
    assert len(harness.forks) == 1


def test_custom_does_not_widen_the_write_surface(monkeypatch, run_spawn):
    home = get_hermes_home()
    _write_policy(home, "skill-policy.md", "policy")
    agent = _agent()
    _spawn_and_run(agent, run_spawn, review_memory=False, review_skills=True,
                   task_cfg={"skill_policy": "skill-policy.md"})
    tools = run_spawn.whitelists[0]["tools"]
    assert "skill_manage" in tools
    assert not {"write_file", "patch", "terminal"} & tools


# ---------------------------------------------------------------------------
# Off: memory preserved, skill writer removed everywhere
# ---------------------------------------------------------------------------

def test_off_skill_only_does_not_spawn(run_spawn):
    agent = _agent()
    target, prompt, harness = _spawn_and_run(
        agent, run_spawn, review_memory=False, review_skills=True,
        task_cfg={"skill_policy": "off"})
    assert (target, prompt) == (None, None)
    assert harness.forks == []
    # "off" is a deliberate choice, so it is silent; only an UNUSABLE policy warns.
    assert agent.warnings == []


def test_off_mixed_runs_memory_only_without_skill_manage(run_spawn):
    agent = _agent()
    _target, prompt, harness = _spawn_and_run(
        agent, run_spawn, review_memory=True, review_skills=True,
        task_cfg={"skill_policy": "off", "extra_tools": ["skill_manage", "propose_shared_memory"]})

    assert prompt == br._MEMORY_REVIEW_PROMPT
    assert len(harness.forks) == 1
    whitelist = harness.whitelists[0]
    assert "skill_manage" not in whitelist["tools"]
    assert "memory" in whitelist["tools"]
    assert "read_file" in whitelist["tools"]
    # extra_tools cannot re-arm the writer, but other configured extras still apply.
    assert "propose_shared_memory" in whitelist["tools"]
    assert "skill_manage" not in whitelist["deny"]
    assert "propose_shared_memory" in whitelist["deny"]

    sent = harness.forks[0].calls[0]["user_message"]
    assert sent.startswith(br._MEMORY_REVIEW_PROMPT)
    assert "You can only call memory management tools." in sent
    assert "skill" not in sent.split("You can only call", 1)[1].split(".", 1)[0]


def test_off_memory_only_removes_extra_arm(run_spawn):
    agent = _agent()
    _target, prompt, harness = _spawn_and_run(
        agent, run_spawn, review_memory=True, review_skills=False,
        task_cfg={"skill_policy": "off", "extra_tools": ["skill_manage"]})
    assert prompt == br._MEMORY_REVIEW_PROMPT
    assert "skill_manage" not in harness.whitelists[0]["tools"]
    assert "skill_manage" not in harness.whitelists[0]["deny"]


def test_off_spawn_now_starts_no_thread(monkeypatch):
    from run_agent import AIAgent

    agent = object.__new__(AIAgent)
    agent.session_id = "s"
    agent._background_review_run = None
    agent._background_review_lock = threading.Lock()
    agent._background_review_agent = None
    agent._active_children = []
    agent._active_children_lock = threading.Lock()
    started = []
    monkeypatch.setattr("run_agent.threading.Thread", lambda **kw: started.append(kw) or SimpleNamespace(start=lambda: None))
    AIAgent._spawn_background_review_now(
        agent, messages_snapshot=[], review_memory=False, review_skills=True,
        task_cfg={"skill_policy": "off"})
    assert started == []


# ---------------------------------------------------------------------------
# Missing / unusable policy: off with a visible, content-free diagnostic
# ---------------------------------------------------------------------------

def test_missing_file_is_off_and_memory_still_runs(run_spawn):
    agent = _agent()
    _target, prompt, harness = _spawn_and_run(
        agent, run_spawn, review_memory=True, review_skills=True,
        task_cfg={"skill_policy": "does-not-exist.md"})
    assert prompt == br._MEMORY_REVIEW_PROMPT
    assert "skill_manage" not in harness.whitelists[0]["tools"]
    assert agent.warnings
    assert "does-not-exist.md" in agent.warnings[0]


@pytest.mark.parametrize("kind", ["empty", "oversize", "non_utf8", "escape"])
def test_unusable_policy_file_falls_back_to_off(tmp_path, kind):
    home = tmp_path / "profile"
    home.mkdir()
    name = "policy.md"
    path = home / name
    if kind == "empty":
        path.write_text("\n  \n", encoding="utf-8")
    elif kind == "oversize":
        path.write_bytes(b"x" * (br._SKILL_POLICY_MAX_BYTES + 1))
    elif kind == "non_utf8":
        path.write_bytes(b"\xff\xfe\x00policy")
    else:
        path = tmp_path / "outside.md"
        path.write_text("TOP-SECRET-CONTENT", encoding="utf-8")
        name = "../outside.md"
    policy = br.resolve_skill_policy({"skill_policy": name}, home=home)
    assert policy.mode == "off"
    assert policy.skill_writes_allowed is False
    assert policy.diagnostic
    assert "TOP-SECRET-CONTENT" not in policy.diagnostic


def test_absolute_path_outside_profile_home_is_rejected(tmp_path):
    home = tmp_path / "profile"
    home.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("policy", encoding="utf-8")
    policy = br.resolve_skill_policy({"skill_policy": str(outside)}, home=home)
    assert policy.mode == "off"
    assert "inside the profile home" in policy.diagnostic


def test_non_string_policy_is_rejected_not_ignored():
    policy = br.resolve_skill_policy({"skill_policy": ["off"]})
    assert policy.mode == "off"
    assert policy.diagnostic


def test_yaml_boolean_spellings_of_off_and_native_are_accepted():
    # YAML 1.1 parses a bare ``off``/``on`` in config.yaml as False/True.
    assert br.resolve_skill_policy({"skill_policy": False}).mode == "off"
    assert br.resolve_skill_policy({"skill_policy": False}).diagnostic is None
    assert br.resolve_skill_policy({"skill_policy": True}).mode == "native"


# ---------------------------------------------------------------------------
# Profile isolation
# ---------------------------------------------------------------------------

def test_relative_policy_resolves_per_profile(tmp_path, monkeypatch):
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    _write_policy(first, "policy.md", "first profile policy")
    _write_policy(second, "policy.md", "second profile policy")

    monkeypatch.setenv("HERMES_HOME", str(first))
    assert br.resolve_skill_policy({"skill_policy": "policy.md"}).prompt == "first profile policy"
    monkeypatch.setenv("HERMES_HOME", str(second))
    assert br.resolve_skill_policy({"skill_policy": "policy.md"}).prompt == "second profile policy"


# ---------------------------------------------------------------------------
# Explicit /refine is unchanged
# ---------------------------------------------------------------------------

def test_explicit_refine_ignores_off_and_keeps_native_writer(run_spawn):
    agent = _agent()
    _target, prompt, harness = _spawn_and_run(
        agent, run_spawn, review_memory=True, review_skills=True,
        task_cfg={"skill_policy": "off"}, explicit=True)
    assert prompt == br._COMBINED_REVIEW_PROMPT
    assert "skill_manage" in harness.whitelists[0]["tools"]
    assert agent.warnings == []


def test_explicit_refine_focus_suffix_unchanged():
    agent = _agent()
    _target, prompt = br.spawn_background_review_thread(
        agent, [], review_memory=True, review_skills=True, focus="look at the tests",
        task_cfg={"skill_policy": "off"}, explicit=True)
    assert prompt == br._COMBINED_REVIEW_PROMPT + (
        "\n\nThe user explicitly requested this review with the following "
        "focus — prioritize it over the general instructions above:\nlook at the tests")


# ---------------------------------------------------------------------------
# Instance prompt overrides: honored natively, cannot bypass off
# ---------------------------------------------------------------------------

def test_instance_override_wins_in_native_mode():
    agent = _agent()
    agent._SKILL_REVIEW_PROMPT = "instance skill prompt"
    _target, prompt = br.spawn_background_review_thread(
        agent, [], review_memory=False, review_skills=True, task_cfg={})
    assert prompt == "instance skill prompt"


def test_instance_override_cannot_bypass_off(run_spawn):
    agent = _agent()
    agent._COMBINED_REVIEW_PROMPT = "instance combined prompt that says use skill_manage"
    _target, prompt, harness = _spawn_and_run(
        agent, run_spawn, review_memory=True, review_skills=True,
        task_cfg={"skill_policy": "off"})
    assert prompt == br._MEMORY_REVIEW_PROMPT
    assert "skill_manage" not in harness.whitelists[0]["tools"]


# ---------------------------------------------------------------------------
# Unreadable config: never silently restores native skill writes
# ---------------------------------------------------------------------------

def test_unreadable_config_fails_closed_with_diagnostic(monkeypatch):
    with patch("hermes_cli.config.load_config_readonly", side_effect=RuntimeError("bad config")):
        enabled, task_cfg, readable = br.load_background_review_settings_ex()
    assert (enabled, task_cfg, readable) == (True, {}, False)
    policy = br.resolve_skill_policy(task_cfg, config_readable=readable)
    assert policy.mode == "off"
    assert "could not be read" in policy.diagnostic


def test_unreadable_config_at_spawn_keeps_memory_and_drops_writer(monkeypatch, run_spawn):
    agent = _agent()
    with patch("hermes_cli.config.load_config_readonly", side_effect=RuntimeError("bad config")):
        target, prompt, harness = _spawn_and_run(
            agent, run_spawn, review_memory=True, review_skills=True, task_cfg=None)
    assert target is not None
    assert prompt == br._MEMORY_REVIEW_PROMPT
    assert "skill_manage" not in harness.whitelists[0]["tools"]
    assert "memory" in harness.whitelists[0]["tools"]
    assert agent.warnings


def test_unreadable_config_does_not_spawn_skill_only(monkeypatch, run_spawn):
    agent = _agent()
    with patch("hermes_cli.config.load_config_readonly", side_effect=RuntimeError("bad config")):
        target, prompt, harness = _spawn_and_run(
            agent, run_spawn, review_memory=False, review_skills=True, task_cfg=None)
    assert (target, prompt) == (None, None)
    assert harness.forks == []

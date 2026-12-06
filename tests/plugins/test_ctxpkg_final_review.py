"""Fixes from the final review of the context store (verdicts/steps-3-13-final.md).

F1  Nothing a compaction takes out of the prompt is lost. The rows between the protected head and the first
    user row of the window become a leading episode, and a tool result the compaction's own prune shortens
    outside the window is copied whole as a ``tool`` entry. The test is a coverage property over several
    transcript shapes: every row that is no longer in the prompt as it was is in exactly one stored entry
    (after the host's redaction) and comes back through ``recall``.
F2  No sweep and no store write happens between ``on_session_start`` and the bind that makes a fork's scope
    final: the sweep runs from ``compress`` and from the cold pass. Driven through the host's own
    ``build_cache_parity_fork`` with the daily sweep due and an expired entry in the parent's store.
F3  Under ``ctxpkg.view: structured`` the engine keeps the host's trigger and reported level and starts none
    of the new behaviours; they belong to ``view: off``. Compared with the plugin as it was at 31eb74209e8,
    for Falcor's and Spark's settings (``fixtures/ctxpkg_base_31eb74209e8.json``; see ``_base_engine_class``).
Notes: only a call for part 1 counts as a recall; ``ctxpkg.expire_days`` of 0, a negative number or NaN falls
back to 30 with a WARNING; the cold pass gives its copies a vector.

No test here calls a model or an embedding server.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from agent.context_compressor import ContextCompressor
from agent.redact import redact_derived_text
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import compaction as compaction_module
from plugins.context_engine.ctxpkg import embed as embed_module
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import life as life_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg import sweep as sweep_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
DAY = 86400.0
NOW = 1_800_000_000.0
# Built here so that no literal credential sits in this file.
TOKEN = "ghp_" + "Zk3Lm8Qw1X" * 4
FIXTURE = Path(__file__).parent / "fixtures" / "ctxpkg_base_31eb74209e8.json"
BASE_COMMIT = "31eb74209e8"
BASE_FILES = ("__init__.py", "compaction.py", "episodes.py", "replay.py", "store.py", "view.py")
#: Read from ~/.hermes/profiles/{falcor,spark}/config.yaml on 2026-12-06 (read-only): every ``context.*`` and
#: ``ctxpkg.*`` key, and the ``compression.*`` keys the engine or the host's settings parser reads.
SEATS = {
    "falcor": {
        "context": {"engine": "ctxpkg"},
        "ctxpkg": {"view": "structured", "debug": True},
        "compression": {
            "enabled": True, "threshold": 0.8, "threshold_tokens": 300000, "target_ratio": 0.2,
            "protect_first_n": 3, "protect_last_n": 20, "tail_mode": "lean", "min_tail_user_messages": 1,
            "proactive_prune_tokens": 200000, "proactive_prune_min_result_chars": 8000,
            "proactive_prune_min_reclaim_tokens": 4096, "micro_compact": True,
            "micro_compact_defrag_threshold_tokens": 2000, "micro_compact_every_n_turns": 5,
            "idle_compact_after_seconds": 0, "max_attempts": 3, "progress_notices": False,
            "context_timeout_seconds": 600, "context_total_ceiling_seconds": 1800,
            "codex_app_server_auto": "native", "codex_gpt55_autoraise": True,
            "codex_responses_compact_threshold": 200000, "codex_responses_native": False},
    },
    "spark": {
        "context": {"engine": "ctxpkg"},
        "ctxpkg": {"view": "structured", "debug": True},
        "compression": {
            "enabled": True, "threshold": 0.8, "threshold_tokens": 500000, "target_ratio": 0.2,
            "protect_last_n": 20, "tail_mode": "lean", "min_tail_user_messages": 1,
            "proactive_prune_tokens": 200000, "proactive_prune_min_result_chars": 8000,
            "proactive_prune_min_reclaim_tokens": 4096, "max_attempts": 3,
            "context_timeout_seconds": 600, "context_total_ceiling_seconds": 1800},
    },
}
LEVELS = (150_000, 250_000, 350_000, 500_000)


def _llm(**kwargs):
    prompt = kwargs["messages"][0]["content"]
    if "one-line summaries" in prompt:
        refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
        text = "\n".join(f"{ref}: did the step and passed" for ref in refs)
    elif "You track what a coding agent has in flight" in prompt:
        text = "Goal: run the checks. Next: carry on."
    else:
        text = "## Summary\nThe earlier turns ran the checks and they passed. Next: carry on."
    return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    config: dict = {}
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: config)
    monkeypatch.setattr(auxiliary_client, "call_llm", _llm)
    monkeypatch.setattr(compressor_module, "call_llm", _llm)
    return SimpleNamespace(path=tmp_path, config=config, base=tmp_path / "ctxpkg")


def _engine(host=500_000, platform="discord", first=3, cls=CtxpkgEngine, session=SESSION):
    engine = cls(model="test-model")
    engine._config_context_length = 1_000_000
    engine.quiet_mode = True
    engine.protect_first_n = first
    engine.protect_last_n = 20
    engine._threshold_tokens = host
    engine.on_session_start(session, platform=platform)
    return engine


# ── F1: nothing a compaction takes out of the prompt is lost ─────────────────

def _body(tag, lines):
    return "\n".join(f"{tag} line {number:03d} of the build log for the orchard service" for number in range(lines))


def _call(call_id, tag):
    return {"id": call_id, "type": "function", "function": {
        "name": "terminal", "arguments": json.dumps({"command": f"make {tag}-target --verbose"})}}


def _turn(index, calls=1, lines=6, user=True, secret=False):
    """One turn: a user row (optional), *calls* parallel calls with their results, a final answer."""
    tag = f"t{index:02d}"
    rows = [{"role": "user", "content": f"{tag} user: please run step {index} and report the outcome in full"}] \
        if user else []
    made = [_call(f"{tag}-c{number}", f"{tag}c{number}") for number in range(calls)]
    rows.append({"role": "assistant", "content": f"{tag} assistant: running {calls} command(s) now", "tool_calls": made})
    for number, call in enumerate(made):
        text = _body(f"{tag}r{number}", lines)
        if secret and number == 0:
            text += f"\n{tag} export GITHUB_TOKEN={TOKEN} was printed by the script"
        rows.append({"role": "tool", "content": text, "tool_call_id": call["id"]})
    rows.append({"role": "assistant", "content": f"{tag} answer: step {index} is done and its log is above"})
    return rows


SYSTEM = {"role": "system", "content": "You are a test driver for the orchard service."}


def _shape(name):
    """``(rows, protect_first_n)`` of one scripted transcript."""
    if name == "the reviewer's case":            # B/p4.py: no system row, head 3, 40 turns
        return [row for index in range(1, 41) for row in _turn(index, lines=160)], 3
    if name == "tool calls before the first user row":
        rows = [dict(SYSTEM)] + _turn(0, user=False, lines=30)
        return rows + [row for index in range(1, 31) for row in _turn(index, lines=40)], 2
    if name == "a head with large tool results":
        rows = [dict(SYSTEM)] + _turn(1, lines=400) + _turn(2, lines=400)
        return rows + [row for index in range(3, 31) for row in _turn(index, lines=40)], 6
    if name == "a large tool result just after the head":
        rows = [dict(SYSTEM)] + _turn(1, lines=400)
        return rows + [row for index in range(2, 31) for row in _turn(index, lines=40)], 3
    if name == "parallel calls":
        rows = [dict(SYSTEM)] + _turn(1, calls=3, lines=60)
        return rows + [row for index in range(2, 31) for row in _turn(index, calls=3, lines=20)], 4
    if name == "a transcript that starts with an assistant row":
        rows = [{"role": "assistant", "content": "t00 assistant: I am ready, tell me the first step"}]
        return rows + [row for index in range(1, 31) for row in _turn(index, lines=40)], 3
    if name == "a secret in a tool result":
        rows = [dict(SYSTEM)] + [row for index in range(1, 31) for row in _turn(index, lines=40, secret=index < 12)]
        return rows, 3
    raise AssertionError(name)


SHAPES = ["the reviewer's case", "tool calls before the first user row", "a head with large tool results",
          "a large tool result just after the head", "parallel calls",
          "a transcript that starts with an assistant row", "a secret in a tool result"]


def _entries(engine, base):
    """``{lineage/ref: text}`` of every entry of the index, read through the ``recall`` tool, part by part."""
    out = {}
    with closing(sqlite3.connect(str(base / "index.db"))) as connection:
        names = [f"{lineage}/{ref}" for lineage, ref in
                 connection.execute("SELECT lineage, ref FROM entries ORDER BY id")]
    for name in names:
        first = json.loads(engine.handle_tool_call("recall", {"ref": name}))
        assert "text" in first, (name, first)
        parts = [first["text"]]
        for number in range(2, int(first["parts"]) + 1):
            parts.append(json.loads(engine.handle_tool_call("recall", {"ref": name, "part": number}))["text"])
        out[name] = "".join(parts)
    return out


def _units(rows):
    """``(row index, kind, text)`` of everything a row carries: its content and each call's arguments."""
    for index, row in enumerate(rows):
        if isinstance(row.get("content"), str) and row["content"]:
            yield index, f"{row['role']} content", row["content"]
        for call in row.get("tool_calls") or []:
            yield index, "call arguments", call["function"]["arguments"]


def _in_prompt(kind, text, out):
    for row in out:
        if kind == "call arguments":
            if any(call["function"]["arguments"] == text for call in row.get("tool_calls") or []):
                return True
        elif row.get("role") == kind.split()[0] and isinstance(row.get("content"), str):
            if row["content"] == text or (row["role"] == "system" and row["content"].startswith(text)):
                return True
    return False


def _coverage(engine, base, rows, out):
    """``(lost, twice, left)``: the units in no entry, the units in more than one, how many left the prompt."""
    entries = _entries(engine, base) if (base / "index.db").exists() else {}
    lost, twice, left = [], [], 0
    for index, kind, text in _units(rows):
        if _in_prompt(kind, text, out):
            continue
        left += 1
        stored = redact_derived_text(text)
        holders = [name for name, body in entries.items() if stored in body]
        if not holders:
            lost.append(f"row {index} {kind}: {text[:50]!r}")
        elif len(holders) > 1:
            twice.append(f"row {index} {kind}: {holders}")
    return lost, twice, left


@pytest.mark.parametrize("shape", SHAPES)
def test_every_row_that_leaves_the_prompt_is_in_exactly_one_entry_and_comes_back_through_recall(home, shape):
    rows, first = _shape(shape)
    engine = _engine(first=first)

    out = engine.compress([dict(row) for row in rows], current_tokens=210_000)

    assert len(out) < len(rows), "the compaction cut nothing"
    lost, twice, left = _coverage(engine, home.base, rows, out)
    assert left > 20, f"only {left} units left the prompt: the fixture does not exercise the compaction"
    assert not lost, f"{len(lost)} of {left} units that left the prompt are in no entry: {lost[:6]}"
    assert not twice, f"{len(twice)} units are in more than one entry: {twice[:4]}"
    if shape == "a secret in a tool result":
        assert not [name for name, body in _entries(engine, home.base).items() if TOKEN in body]


def test_the_property_holds_across_a_second_compaction(home):
    """The rows a first compaction kept in its tail are the start of the second one's window."""
    rows, first = _shape("the reviewer's case")
    engine = _engine(first=first)
    out = engine.compress([dict(row) for row in rows], current_tokens=210_000)
    more = [row for index in range(41, 81) for row in _turn(index, lines=40)]

    out = engine.compress(out + [dict(row) for row in more], current_tokens=210_000)

    lost, twice, left = _coverage(engine, home.base, rows + more, out)
    assert left > 200
    assert not lost, f"{len(lost)} of {left} units are in no entry: {lost[:6]}"
    assert not twice, f"{len(twice)} units are in more than one entry: {twice[:4]}"


def test_the_leading_rows_are_one_episode_with_a_line_in_the_block(home):
    """The reviewer's three: turn 1's final answer is the first episode and has a reference line."""
    rows, first = _shape("the reviewer's case")
    engine = _engine(first=first)

    out = engine.compress([dict(row) for row in rows], current_tokens=210_000)

    text = EpisodeStore.for_session(SESSION).read("ep-0001")
    assert text is not None and rows[3]["content"] in text, "turn 1's final answer is not in the first episode"
    assert "t02 user" not in text, "the leading episode ran on into turn 2"
    block = next(row["content"] for row in out if str(row.get("content", "")).startswith("[ctxpkg references "))
    assert block.splitlines()[1].startswith("ep-0001 · turns ")
    # the head's own tool result was shortened by the compaction's prune: its original is a tool entry
    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        tools = connection.execute("SELECT ref, tool FROM entries WHERE kind='tool'").fetchall()
    assert len(tools) == 1 and tools[0][1] == "terminal"
    assert EpisodeStore.for_session(SESSION).read(tools[0][0]) == rows[2]["content"]


# ── F2: nothing is swept or written between a session start and the bind that makes a fork a fork ───────────

def _snapshot(base):
    return {str(path.relative_to(base)): path.read_bytes() for path in sorted(base.rglob("*")) if path.is_file()}


def _parent_store_with_an_expired_entry(base, now):
    """Two entries of the parent's lineage, one expired ten days ago, and a last sweep 39 days old (so due)."""
    parent = EpisodeStore.for_session(SESSION)
    old = parent.write_episode("user: the old orchard note\nassistant: noted\n", turn_first=1, turn_last=1,
                               created_at=now - 40 * DAY)
    parent.write_episode("user: the fresh orchard note\nassistant: noted\n", turn_first=2, turn_last=2,
                         created_at=now - DAY)
    assert sweep_module.sweep(base, now=now - 39 * DAY)["status"] == "ok"        # nothing had expired then
    assert (parent.root / f"{old}.md").exists()
    with closing(sqlite3.connect(str(base / "index.db"))) as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return parent, old


def _fork_class(cfg, session_id):
    """Stands in for ``AIAgent`` inside ``build_cache_parity_fork``: its constructor does what ``AIAgent``'s
    does for the context engine, with the host's own three functions (settings, engine build and bind, tool
    injection and ``on_session_start``)."""
    from agent import agent_init
    from tests.agent.test_background_review_cache_parity import _make_recorder_class

    class _Fork(_make_recorder_class({})):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model, self.provider = kwargs.get("model") or "test/model-1m", "custom"
            self.base_url, self.api_key, self.api_mode = "http://127.0.0.1:1/v1", "x", "chat_completions"
            self.max_tokens, self.quiet_mode = None, True
            self.platform = kwargs.get("platform")
            # AIAgent gives a fork its own fresh id here; build_cache_parity_fork sets the parent's afterwards.
            self.session_id = session_id
            self.tools, self.valid_tool_names, self.enabled_toolsets = [], set(), None
            self._gateway_session_key, self.session_cwd = None, None
            self.compression_checkpoint_required, self._context_engine_session_db = False, None
            self.context_compressor = None
            settings = agent_init._parse_compression_config(self, cfg)
            agent_init._build_context_engine(self, cfg, settings, [], 1_000_000, None, persistence=None)
            agent_init._inject_context_engine_tools(self)

    return _Fork


@pytest.mark.parametrize("origin", ["background_review", "side_question"])
@pytest.mark.parametrize("fork_id", ["a fresh id", "the parent's id"])
def test_a_fork_built_by_the_host_with_the_sweep_due_leaves_the_parents_store_byte_identical(home, origin, fork_id):
    """``build_cache_parity_fork`` (background review, ``/btw``): the fork's engine is started on the parent's
    platform before ``_detach_fork_compression`` binds it to no session. In between it must not sweep."""
    import time

    from agent import background_review
    import run_agent
    from tests.agent.test_background_review_cache_parity import _make_agent_stub
    from tests.agent.test_background_review_routed_effort import ROUTED_RUNTIME

    now = time.time()
    home.config.update({"context": {"engine": "ctxpkg"}})
    parent_store, old = _parent_store_with_an_expired_entry(home.base, now)
    before = _snapshot(home.base)
    parent = _make_agent_stub(run_agent.AIAgent)
    parent.platform, parent.session_id = "discord", SESSION
    fork_session = "20260102_000000_bbbbbbbb" if fork_id == "a fresh id" else SESSION

    with patch.object(run_agent, "AIAgent", _fork_class(home.config, fork_session)), \
            patch.object(background_review, "_resolve_review_runtime", return_value=ROUTED_RUNTIME):
        fork, _runtime, _routed = background_review.build_cache_parity_fork(
            parent, {}, max_iterations=1, write_origin=origin)

    engine = fork.context_compressor
    assert isinstance(engine, CtxpkgEngine) and fork.compression_enabled is True, "the host did not detach it"
    assert engine.scope_interactive is False
    assert _snapshot(home.base) == before, "building the fork changed the parent's store"
    # and what a fork does afterwards writes nothing either
    rows, _first = _shape("parallel calls")
    engine.compress([dict(row) for row in rows], current_tokens=250_000, force=True)
    engine.prune_tool_results_only([dict(row) for row in rows], cold_cache=True)
    engine.on_turn_complete([dict(row) for row in rows[:6]])
    assert _snapshot(home.base) == before, "the detached fork wrote to the parent's store"
    # the fixture discriminates: the sweep WAS due, and the parent's next cold pass runs it
    owner = _engine()
    owner.prune_tool_results_only([dict(row) for row in rows], cold_cache=True)
    assert not (parent_store.root / f"{old}.md").exists(), "the sweep was not due: the fixture proves nothing"


def test_a_session_start_never_sweeps_and_the_compaction_after_it_does(home):
    import time

    parent_store, old = _parent_store_with_an_expired_entry(home.base, time.time())
    before = _snapshot(home.base)

    engine = _engine()                                    # on_session_start of an interactive session

    assert _snapshot(home.base) == before
    rows, _first = _shape("parallel calls")
    engine.compress([dict(row) for row in rows], current_tokens=210_000)
    assert not (parent_store.root / f"{old}.md").exists()
    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        assert connection.execute("SELECT count(*) FROM events WHERE action='expire'").fetchone()[0] == 1


# ── F3: a seat on view: structured keeps the host's levels; the new behaviours belong to view: off ──────────

def _git_show(name):
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(["git", "show", f"{BASE_COMMIT}:plugins/context_engine/ctxpkg/{name}"], cwd=root,
                          capture_output=True, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"}, check=False)
    return done.stdout if done.returncode == 0 else None


def _base_engine_class(tmp_path, monkeypatch):
    """The plugin's engine class as it was at 31eb74209e8, or None when this checkout cannot give it.

    The six files of the plugin at that commit are read with ``git show`` (no fetch) into a package of
    another name under *tmp_path* and imported; the host code is this tree's, which the branch does not
    change. Without a git checkout (an archive of the tree) only the stored fixture is compared.
    """
    package = tmp_path / "basepkg" / "ctxpkg_base_31eb"
    package.mkdir(parents=True)
    for name in BASE_FILES:
        blob = _git_show(name)
        if blob is None:
            return None
        (package / name).write_bytes(blob)
    monkeypatch.syspath_prepend(str(package.parent))
    for name in [name for name in sys.modules if name.startswith("ctxpkg_base_31eb")]:
        monkeypatch.delitem(sys.modules, name)
    module = importlib.import_module("ctxpkg_base_31eb")
    # its own store, beside this tree's: the two runs use the same session ids
    monkeypatch.setattr(importlib.import_module("ctxpkg_base_31eb.store"), "get_hermes_home",
                        lambda: tmp_path / "base-home")
    return module.CtxpkgEngine


def _seat_engine(cfg, cls, session=SESSION):
    """An engine of class *cls* built and started by the host's own functions for the seat config *cfg*."""
    from agent import agent_init

    agent = SimpleNamespace(
        model="test/model-1m", base_url="http://127.0.0.1:1/v1", api_key="x", provider="custom",
        api_mode="chat_completions", max_tokens=None, quiet_mode=True, session_id=session, platform="discord",
        tools=[], valid_tool_names=set(), enabled_toolsets=None, _gateway_session_key=None,
        compression_checkpoint_required=False, _context_engine_session_db=None, context_compressor=None,
        session_cwd=None)
    settings = agent_init._parse_compression_config(agent, cfg)
    with patch.object(agent_init, "_select_context_engine", lambda _cfg: cls(model="")):
        agent_init._build_context_engine(agent, cfg, settings, [], 1_000_000, None, persistence=None)
    agent_init._inject_context_engine_tools(agent)
    return agent.context_compressor, agent


def _seat_rows(big=False):
    """Thirty turns. The host's head is the system row and three more: with a second user row after turn 1's
    answer it ends just before a user row, so the window has no leading rows."""
    rows = [dict(SYSTEM), {"role": "user", "content": "t01 user: say hello to the orchard service"},
            {"role": "assistant", "content": "t01 answer: hello, the orchard service is up"},
            {"role": "user", "content": "t01 user: one more thing before the steps, keep the logs short"}]
    for index in range(2, 31):
        rows += _turn(index, lines=200 if big else 2)
    return rows


def _plain(rows, tmp_path):
    """The list as a provider would get it, without what differs from run to run: the home's path and the
    time (and same-second counter) in the name of an archive the host's prune wrote."""
    import re

    from hermes_constants import get_hermes_home

    kept = [{key: row[key] for key in ("role", "content", "tool_calls", "tool_call_id") if key in row}
            for row in rows]
    text = json.dumps(kept, sort_keys=True)
    for home_path in (str(tmp_path), str(get_hermes_home()), "~/.hermes"):
        text = text.replace(home_path, "<home>")
    text = re.sub(r"_[0-9]{8}T[0-9]{6}Z_", "_<stamp>_", text)
    # two archives of one call written in the same second: the host numbers the second one
    return json.loads(re.sub(r"(_[0-9a-f]{8})_[0-9]+(\.(?:txt|json))", r"\1\2", text))


def _observe(cls, seat, tmp_path):
    """What a seat's engine answers, in three fresh sessions of one home: the levels, a compaction once the
    view latched (the path a structured seat takes), a compaction before it latched, and the cold pass."""
    cfg = SEATS[seat]
    engine, agent = _seat_engine(cfg, cls, session="20260103_000000_cccccccc")
    out = {
        "threshold_tokens": engine.threshold_tokens,
        "should_compress": [bool(engine.should_compress(tokens)) for tokens in LEVELS],
        "micro_compact_enabled": bool(engine._micro_compact_enabled),
        "tools_include_recall": "recall" in {tool["function"]["name"] for tool in agent.tools},
    }
    engine._structured_latch = True                       # what select_context sets on a structured seat
    out["latched_compress"] = _plain(engine.compress(_seat_rows(big=True), current_tokens=350_000), tmp_path)
    engine, _agent = _seat_engine(cfg, cls, session="20260104_000000_dddddddd")
    out["unlatched_compress"] = _plain(engine.compress(_seat_rows(), current_tokens=350_000), tmp_path)
    engine, _agent = _seat_engine(cfg, cls, session="20260105_000000_eeeeeeee")
    rows = _seat_rows(big=True)
    pruned, count = engine.prune_tool_results_only(rows, cold_cache=True)
    out["cold_pass"] = {"same_list": pruned is rows, "count": count}
    out["threshold_after"] = engine.threshold_tokens
    return out


def _digest(observation):
    """The observation with each message list as its length and the sha256 of its canonical JSON."""
    import hashlib

    out = dict(observation)
    for key in ("latched_compress", "unlatched_compress"):
        text = json.dumps(observation[key], sort_keys=True)
        out[key] = {"rows": len(observation[key]), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    return out


@pytest.mark.parametrize("seat", sorted(SEATS))
def test_a_structured_seat_answers_as_the_plugin_did_at_the_base_commit(home, seat, monkeypatch):
    """Falcor's and Spark's settings: the reported level, ``should_compress`` at four sizes, micro-compaction,
    the compressed lists and the cold pass equal the plugin's at 31eb74209e8 on the same input.

    The reference is ``fixtures/ctxpkg_base_31eb74209e8.json``, written from the base plugin by this test when a
    file ``ctxpkg_base_31eb74209e8.write`` lies beside it; in a git checkout the base plugin is also run here
    and compared live.
    The unlatched input has no row between the head and the first user row and no tool result a prune
    shortens: with those, the lists differ from the base by the leading episode and by the size a block
    line shows, which are fixes to what the base lost.
    """
    home.config.update(SEATS[seat])
    now = _digest(_observe(CtxpkgEngine, seat, home.path))

    base_class = _base_engine_class(home.path, monkeypatch)
    if base_class is not None:
        live = _digest(_observe(base_class, seat, home.path))
        if FIXTURE.with_suffix(".write").exists():       # touch this file to rewrite the fixture from the base
            stored = json.loads(FIXTURE.read_text(encoding="utf-8")) if FIXTURE.exists() else {}
            stored[seat] = live
            FIXTURE.parent.mkdir(parents=True, exist_ok=True)
            FIXTURE.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        assert now == live, "differs from the base plugin run on the same input"
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))[seat]
    assert expected["threshold_tokens"] == SEATS[seat]["compression"]["threshold_tokens"]
    assert now == expected


@pytest.mark.parametrize("seat", sorted(SEATS))
def test_a_structured_seat_starts_none_of_the_new_behaviours(home, seat):
    home.config.update(SEATS[seat])
    host = SEATS[seat]["compression"]["threshold_tokens"]
    engine, agent = _seat_engine(home.config, CtxpkgEngine)

    assert engine.scope_interactive is True
    assert engine.threshold_tokens == host, "the reported level is not the host's"
    assert [bool(engine.should_compress(tokens)) for tokens in LEVELS] == [tokens >= host for tokens in LEVELS]
    assert bool(engine.should_compress(host - 1)) is False and bool(engine.should_compress(201_000)) is (host <= 201_000)
    assert bool(engine._micro_compact_enabled) is bool(SEATS[seat]["compression"].get("micro_compact", False)) \
        or seat == "spark", "micro-compaction is held on a structured seat"
    # the cold pass is declined as before: the caller's own list, nothing copied, no index
    rows = _seat_rows(big=True)
    pruned, count = engine.prune_tool_results_only(rows, cold_cache=True)
    assert pruned is rows and count == 0 and not (home.base / "index.db").exists()
    # no net: an episode path that fails raises as it did, and the built-in summary does not run in its place
    with patch.object(EpisodeStore, "write_episode", side_effect=OSError(28, "No space left on device")), \
            patch.object(ContextCompressor, "compress", side_effect=AssertionError("the net ran")):
        with pytest.raises(OSError):
            engine.compress(_seat_rows(), current_tokens=host + 10_000)
    # what it does get: the three tools
    assert {tool["function"]["name"] for tool in agent.tools} == {"context_search", "recall", "context_mark"}


def test_a_view_off_seat_keeps_the_two_levels_and_the_hold(home):
    """The control: the same host settings with ``view: off`` report 100,000 and compact from 200,000."""
    home.config.update({**SEATS["falcor"], "ctxpkg": {"view": "off"}})
    engine, _agent = _seat_engine(home.config, CtxpkgEngine)

    assert engine.threshold_tokens == 100_000
    assert [bool(engine.should_compress(tokens)) for tokens in LEVELS] == [False, True, True, True]
    assert engine._micro_compact_enabled is False


# ── notes ────────────────────────────────────────────────────────────────────

def _life(base, ref):
    with closing(sqlite3.connect(str(base / "index.db"))) as connection:
        row = connection.execute("SELECT expires_at, recalls FROM entries WHERE ref=?", (ref,)).fetchone()
        events = connection.execute("SELECT count(*) FROM events WHERE action='recall'").fetchone()[0]
    return row[0], row[1], events


def test_reading_the_parts_of_one_entry_is_one_recall(home):
    engine = _engine()
    engine.store_clock = lambda: NOW
    text = "".join(f"line {number:05d} of a long episode about the orchard service\n" for number in range(1200))
    ref = engine.store.write_episode(text, turn_first=1, turn_last=1, created_at=NOW - DAY)

    first = json.loads(engine.handle_tool_call("recall", {"ref": ref}))
    assert first["parts"] == 3 and first["part"] == 1
    assert _life(home.base, ref) == (NOW + 30 * DAY, 1, 1)
    rest = [json.loads(engine.handle_tool_call("recall", {"ref": ref, "part": part})) for part in (2, 3)]

    assert first["text"] + rest[0]["text"] + rest[1]["text"] == text
    assert [answer["life"] for answer in rest] == [first["life"]] * 2, "a later part shows another life"
    assert _life(home.base, ref) == (NOW + 30 * DAY, 1, 1), "a later part counted as a recall or moved the expiry"
    # a second read, from part 1, is the second recall: 90 days
    json.loads(engine.handle_tool_call("recall", {"ref": ref, "part": 1}))
    assert _life(home.base, ref) == (NOW + 90 * DAY, 2, 2)


BAD_DAYS = [0, -1, -0.5, float("nan"), float("inf"), True, "7"]


@pytest.mark.parametrize("value", BAD_DAYS, ids=[repr(value) for value in BAD_DAYS])
def test_expire_days_that_is_not_a_positive_number_falls_back_to_30_with_a_warning(home, value, caplog):
    home.base.mkdir()
    with caplog.at_level(logging.WARNING, logger=index_module.logger.name):
        home.config["ctxpkg"] = {"expire_days": value}
        assert compaction_module.load_settings().expire_days == 30
        assert index_module.add_entry(home.base, lineage=SESSION, ref="ep-0001", text="the orchard note",
                                      created_at=NOW, expire_days=value) is not None
        assert _life(home.base, "ep-0001")[0] == NOW + 30 * DAY, "the entry was not created with 30 days"
        outcome = life_module.recall(home.base, SESSION, "ep-0001", now=NOW + 5 * DAY, expire_days=value)
    assert outcome["status"] == "ok" and outcome["expires_at"] == NOW + 35 * DAY
    warnings = [record for record in caplog.records if "expire_days" in record.getMessage()]
    assert len(warnings) >= 3 and all(record.levelno == logging.WARNING for record in warnings)


def test_a_valid_or_absent_expire_days_is_taken_without_a_warning(home, caplog):
    with caplog.at_level(logging.WARNING, logger=index_module.logger.name):
        assert compaction_module.load_settings().expire_days == 30
        home.config["ctxpkg"] = {"expire_days": 7}
        assert compaction_module.load_settings().expire_days == 7
        assert index_module.expire_days_value(None) == 30.0 and index_module.expire_days_value(1.5) == 1.5
    assert not [record for record in caplog.records if "expire_days" in record.getMessage()]


def _cold_rows():
    rows = [dict(SYSTEM)]
    for index in range(1, 9):
        rows += _turn(index, lines=200)
    for index in range(100, 106):
        rows += _turn(index, lines=1)
    return rows


def test_the_cold_pass_gives_its_copies_a_vector_under_the_five_second_budget(home, monkeypatch):
    home.config["ctxpkg"] = {"embed": {"url": "http://127.0.0.1:9", "model": "fake-embed"}}
    sent, calls = [], []
    monkeypatch.setattr(embed_module, "_request", lambda settings, text, timeout: sent.append(timeout) or [1.0, 0.0])
    real = embed_module.embed_missing

    def spy(base, settings, **kwargs):
        calls.append(kwargs)
        return real(base, settings, **kwargs)

    monkeypatch.setattr(embed_module, "embed_missing", spy)
    engine = _engine()

    engine.prune_tool_results_only(_cold_rows(), cold_cache=True)

    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        total, bare = connection.execute("SELECT count(*), sum(vector IS NULL) FROM entries WHERE kind='tool'").fetchone()
    assert total == 8 and bare == 0, f"{bare} of {total} tool copies have no vector after the cold pass"
    assert calls == [{}], "the cold pass did not call embed_missing once with its own limits"
    assert embed_module.MISSING_BUDGET_SECONDS == 5.0 and max(sent) <= 5.0 and len(sent) == 8


def test_the_cold_pass_makes_no_request_when_no_model_is_set(home, monkeypatch):
    monkeypatch.setattr(embed_module, "_request", lambda *args, **kwargs: pytest.fail("an embedding request"))
    engine = _engine()

    engine.prune_tool_results_only(_cold_rows(), cold_cache=True)

    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        assert connection.execute("SELECT count(*), sum(vector IS NULL) FROM entries").fetchone() == (8, 8)

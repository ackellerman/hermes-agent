"""The explicit ``machine_paced`` marker (context store): ``on_session_start(..., machine_paced=True)``.

No host passes it today. The two host conventions stay the working signals (a ``/bg`` session id, a fork's bind
to no session, ``test_ctxpkg_review_fixes_68.py``); this is the firmer one for a host that chooses to say so.
"""

from __future__ import annotations

import json

import pytest

import hermes_cli.config as config_module
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import scope as scope_module
from plugins.context_engine.ctxpkg import store as store_module

SESSION = "20260101_000000_aaaaaaaa"


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)


def _engine():
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine._threshold_tokens = 300_000
    return engine


def test_the_marker_takes_an_interactive_platform_out_of_the_interactive_scope():
    engine = _engine()
    engine._micro_compact_enabled = True

    engine.on_session_start(SESSION, platform="discord", machine_paced=True)

    assert engine.scope_interactive is False
    assert engine._micro_compact_enabled is True, "a machine-paced session lost the host's micro-compaction"
    assert engine.threshold_tokens == 300_000, "a machine-paced session got the interactive offload level"
    assert json.loads(engine.handle_tool_call("context_mark", {"ref": "ep-0001", "level": "flag"})).get("error")
    # a rotation's start names neither a platform nor the marker: the scope is kept
    engine.on_session_start("20260102_000000_bbbbbbbb", boundary_reason="compression")
    assert engine.scope_interactive is False
    # with no platform at all the marker still decides
    other = _engine()
    other.on_session_start(SESSION, machine_paced=True)
    assert other.scope_interactive is False


def test_only_the_boolean_true_is_the_marker():
    for value in (False, None, "true", "yes", 1, [True], {"machine_paced": True}):
        engine = _engine()
        engine.on_session_start(SESSION, platform="discord", machine_paced=value)
        assert engine.scope_interactive is True, repr(value)
        assert scope_module.marked_machine_paced({"machine_paced": value}) is False
    assert scope_module.marked_machine_paced({"machine_paced": True}) is True
    assert scope_module.marked_machine_paced({}) is False


def test_the_marker_never_makes_a_session_interactive():
    engine = _engine()

    engine.on_session_start(SESSION, platform="cron", machine_paced=False)
    assert engine.scope_interactive is False
    engine.on_session_start("bg_101500_a1b2c3", platform="discord", machine_paced=False)
    assert engine.scope_interactive is False, "the /bg convention stopped working beside the marker"
    engine.on_session_start(SESSION, platform="discord")
    assert engine.scope_interactive is True, "a start without the marker reads the platform as before"

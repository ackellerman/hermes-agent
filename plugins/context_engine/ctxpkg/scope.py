"""Which sessions the ``ctxpkg`` store works for: interactive ones only.

A machine-paced session (a delegated child, cron, a one-shot, a webhook, the API server, ...) takes the
built-in compaction and prune at the host's own trigger and writes nothing to the seat's store; it can still
search and recall. The host tells the engine the platform in ``on_session_start``.

Interactive = all of:

* the platform is not ``subagent`` and not in ``MACHINE_PACED_SOURCES`` (a delegated child's session env still
  carries its parent's source, so the platform itself is checked first);
* ``session_source_for(platform)`` is not in ``MACHINE_PACED_SOURCES`` (a cron run delivered to a chat, a
  single query on the cli);
* the turn is not a finite one (``finite_turn_required()``).

Two kinds of agent carry an interactive platform and are machine-paced all the same. The engine tells them
apart by what it is given, with no change to the host:

* a ``/bg`` agent runs under its task id as session id: ``bg_<HHMMSS>_<6 hex>`` from the gateway and the
  CLI, ``bg_<6 hex>`` from the TUI and Desktop. ``background_session`` matches both shapes;
* a fork built by ``build_cache_parity_fork`` (background review, ``/refine``, ``/btw``, a plugin's side
  fork) starts on its parent's platform and session id and is then bound to no session,
  ``bind_session_state(session_db=None, session_id="")``: the engine reads that bind (``__init__.py``).

Beside them an explicit marker is honoured: ``on_session_start(..., machine_paced=True)``
(``marked_machine_paced``).
"""

from __future__ import annotations

import re

_BACKGROUND_SESSION_RE = re.compile(r"bg_(?:[0-9]{6}_)?[0-9a-f]{6}")


def background_session(session_id: object) -> bool:
    """True for the session id of a ``/bg`` agent."""
    return isinstance(session_id, str) and _BACKGROUND_SESSION_RE.fullmatch(session_id) is not None


def marked_machine_paced(kwargs: dict) -> bool:
    """True when ``on_session_start`` was handed ``machine_paced=True`` (the boolean, nothing else).

    No host passes it today; the two conventions above are the working signals. A host that does pass it
    takes the session out of the interactive scope whatever its platform. Any other value says nothing:
    the marker never makes a session interactive.
    """
    return isinstance(kwargs, dict) and kwargs.get("machine_paced") is True


def interactive(platform: str) -> bool:
    """True when a session on *platform* is human-paced. Raises when the host's helpers cannot be read."""
    from agent.prompt_caching import MACHINE_PACED_SOURCES
    from agent.session_source import session_source_for
    from gateway.session_finite import finite_turn_required

    name = platform.strip().lower()
    if name == "subagent" or name in MACHINE_PACED_SOURCES:
        return False
    if str(session_source_for(platform) or "").strip().lower() in MACHINE_PACED_SOURCES:
        return False
    return not finite_turn_required()

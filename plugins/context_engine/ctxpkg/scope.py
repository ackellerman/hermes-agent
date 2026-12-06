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
"""

from __future__ import annotations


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

"""``ctxpkg``: structured driver context — episodes on disk, a reference block, and ``recall``.

Each compaction cuts the compacted span into episodes (one per user turn), writes each one whole to
``<HERMES_HOME>/ctxpkg/<lineage>/ep-<NNNN>.md`` and keeps only a reference line in the prompt. ``recall(ref)``
brings an episode back in full as an ordinary tool result, and that use keeps it warm for
``ctxpkg.warm_turns`` turns. Compaction (``compaction.py``) appends one reference block per compaction and
leaves every earlier block byte-identical, so the prefix up to the newest block stays a prompt-cache read.

Beside the lineages sits the seat's index (``index.py``): every episode has an entry with a life (``life.py``),
is found by ``context_search`` (``search.py``, ``embed.py``), read by ``recall`` from any session as
``<lineage>/ep-<NNNN>``, kept or lowered by ``context_mark``, and removed by the sweep once it has expired
(``sweep.py``). The three tools are in ``tools.py``.

The engine subclasses the built-in ``ContextCompressor`` so the host's token accounting, micro-compaction
settings and ``should_compress`` keep working. The host's ``compression.*`` knobs reach it through
``apply_compression_settings`` (``agent/agent_init.py``'s ``_build_context_engine`` calls it for a plugin engine),
and ``supports_prepared_compaction = False`` keeps the host from attaching a ``PreparedCompaction`` that this
engine would never consume.
"""

from __future__ import annotations

import copy
import json
import logging
from contextlib import contextmanager
from typing import Any, Iterator

from agent.context_compressor import ContextCompressor, _PRUNE_MIN_CHARS

from .compaction import DEFAULT_OFFLOAD_TOKENS, VIEW_STRUCTURED, CtxpkgCompactionMixin, load_settings
from .episodes import message_text
from .offload import COLD_PRUNE_MIN_RESULT_CHARS, copy_pruned_originals
from .store import INDEX_LOCK_MEMORY_SECONDS, RECALL_REF_RE, EpisodeStore

logger = logging.getLogger(__name__)
# How long the net's ``native_fallback`` event waits for a locked index.
NET_EVENT_WAIT_MS = 250

# The engine's own trigger on a warm cache, in tokens: the warm figure is ``min(host trigger, WARM_CAP)``.
WARM_CAP = 200_000


class CtxpkgEngine(CtxpkgCompactionMixin, ContextCompressor):
    """Episode store, ``recall`` tool and episode compaction for a compacted context."""

    @property
    def name(self) -> str:
        return "ctxpkg"

    # The host pre-builds a summary for engines that ask for it; this engine's compaction does not read one.
    supports_prepared_compaction = False
    # The scope ``on_session_start`` last decided (``scope.py``): True interactive, False machine-paced, None
    # before any session start named a platform. Only False changes anything: such a session takes the
    # built-in paths and writes nothing to the store. An engine no host ever started keeps the episode path.
    _scope_interactive: bool | None = None
    # True once the host bound this engine to no session (a detached fork, ``bind_session_state``).
    _detached = False
    # The host's ``compression.micro_compact`` as the last session start found it, to give back to a fork.
    _host_micro_compact: bool | None = None
    # True while this engine holds ``_micro_compact_enabled`` at False over the host's value.
    _micro_held = False
    # Depth of the warm-figure wrappers now open (``_warm_figure``): while above 0 the ``threshold_tokens``
    # getter answers the warm figure instead of the reported level.
    _warm_depth = 0

    def __init__(self, model: str = ""):
        super().__init__(model=model)
        # The host sets these before every ``select_context`` (``agent/conversation_loop.py``); the defaults
        # are the not-allowed state, so an engine driven directly (a test, an older host) serves nothing.
        self.view_allowed = False
        self.request_uids: list[str | None] | None = None
        self.prefill_count = 0
        self.cache_ttl_seconds: int | None = None
        # The prompt-cache clock, bound by the host as zero-argument callables before its early return
        # (``_bind_prompt_cache_state``). None until then: a row written before the binding carries nulls.
        self.cache_state: Any = None
        self.cache_tier_s: Any = None
        self._view_tool_ids: set[str] | None = None
        self._view_anchor_registered = False
        self._view_off_logged = False
        self._view_recent = ""
        self._rough_tokens = 0
        self._structured_latch = False
        try:
            self._view_settings = load_settings()
        except Exception:  # a config read must never break constructing the engine
            logger.debug("ctxpkg settings unreadable at construction", exc_info=True)
            self._view_settings = None
        if self._view_settings is None or self._view_settings.view != VIEW_STRUCTURED:
            # ``view: off`` keeps today's behaviour byte for byte: the host's override check reads this
            # attribute, sees a non-callable and skips the hook — the per-request clone is not even paid.
            self.select_context = None

    # ── host settings ───────────────────────────────────────────────────────

    def apply_compression_settings(self, cs: Any, max_tokens: int | None = None) -> None:
        """Take the ``compression.*`` settings the host would pass to the built-in constructor.

        Runs before ``update_model``, which re-derives the trigger through ``_derive_trigger`` from
        ``_config_threshold_percent`` (``agent/context_compressor.py:2648-2660, 2688-2690``) — so the percent is
        set from ``cs.threshold`` here, not left for ``update_model`` to read a default into.
        """
        self._config_threshold_percent = float(cs.threshold)
        self._configured_threshold_percent = float(cs.threshold)
        self.threshold_tokens_cap = self._coerce_threshold_tokens_cap(cs.threshold_tokens)
        self.protect_first_n = int(cs.protect_first)
        self.protect_last_n = int(cs.protect_last)
        self.summary_target_ratio = self._clamp_summary_target_ratio(cs.target_ratio)
        self.abort_on_summary_failure = bool(cs.abort_on_summary_failure)
        self.max_tokens = self._coerce_max_tokens(max_tokens)
        self.proactive_prune_tokens = int(cs.proactive_prune_tokens or 0)
        self.proactive_prune_min_result_chars = max(_PRUNE_MIN_CHARS,
                                                    int(cs.proactive_prune_min_chars or 8000))
        self.proactive_prune_min_reclaim_tokens = max(0, int(cs.proactive_prune_min_reclaim or 0))
        self.min_tail_user_messages = int(cs.min_tail_users)
        self.tail_mode = cs.tail_mode if cs.tail_mode in ("legacy", "lean") else "lean"

    @staticmethod
    def _clamp_summary_target_ratio(ratio: float) -> float:
        """The clamp ``ContextCompressor.__init__`` applies to ``summary_target_ratio`` (:2841)."""
        return max(0.10, min(float(ratio), 0.80))

    # ── the two levels ──────────────────────────────────────────────────────

    def _host_threshold(self) -> int:
        """The host's own trigger: what ``ContextCompressor`` derives and stores."""
        return ContextCompressor.threshold_tokens.fget(self)

    def _offload_tokens(self) -> int:
        return int(getattr(getattr(self, "_view_settings", None), "offload_tokens", DEFAULT_OFFLOAD_TOKENS))

    def _levels_on(self) -> bool:
        """Whether this engine's own levels and offload behaviours apply: an interactive session of a seat
        whose view is ``off``.

        A seat on ``ctxpkg.view: structured`` keeps the host's trigger and reported level exactly, and none
        of these start for it: the 200,000 warm cap, the reported ``2 x offload_tokens``, the hold on
        micro-compaction, the cold pass's tool copies, the net. It gets them with ``view: off``.
        """
        return self._scope_interactive is True and not self._view_is_structured()

    def _warm_threshold(self) -> int:
        """The warm figure: the level this engine compacts from on a warm cache."""
        return min(self._host_threshold(), WARM_CAP)

    @property
    def threshold_tokens(self) -> int:
        """The level the host reads.

        In an interactive session it is ``min(host trigger, 2 x ctxpkg.offload_tokens)``: the host's cache edge
        compacts an idle chat from half of this figure, so the cold offload starts at ``offload_tokens``.
        Inside ``update_from_response`` and ``should_compress_info`` it is the warm figure, so the anti-thrash
        verdict and the engine's own trigger are judged at ``min(host trigger, WARM_CAP)``. In any other
        session, before ``on_session_start`` named the scope, and on a seat whose view is ``structured``,
        it is the host's value.

        A property, because the host re-derives and re-assigns the value (``update_model``, the cap, the aux
        ceiling): a number set once would not hold.
        """
        host = self._host_threshold()
        if not self._levels_on():
            return host
        if self._warm_depth > 0:
            return min(host, WARM_CAP)
        return min(host, 2 * self._offload_tokens())

    @threshold_tokens.setter
    def threshold_tokens(self, value: int) -> None:
        self._threshold_tokens = value  # as the base stores it

    @contextmanager
    def _warm_figure(self) -> Iterator[None]:
        """While open, ``threshold_tokens`` answers the warm figure (interactive sessions; a no-op otherwise)."""
        self._warm_depth += 1
        try:
            yield
        finally:
            self._warm_depth -= 1

    def update_from_response(self, usage: dict[str, Any]):
        """The host's entry for real usage; the base's anti-thrash verdict is judged against the warm figure.

        The verdict asks whether a compaction got the real prompt under ``threshold_tokens``. Read at the
        reported level, a cold offload that leaves 100,000 to 200,000 tokens would count as ineffective and
        two of them would block the warm cap.
        """
        with self._warm_figure():
            return super().update_from_response(usage)

    # ── store ───────────────────────────────────────────────────────────────

    @property
    def scope_interactive(self) -> bool | None:
        """True in an interactive session, False in a machine-paced one, None before any session start."""
        return self._scope_interactive

    def _machine_paced(self) -> bool:
        return self._scope_interactive is False

    def _read_scope(self, platform: Any, session_id: Any = None, marked: bool = False) -> None:
        """Take the scope from the platform ``on_session_start`` names; no platform keeps the previous one.

        Two agents carry an interactive platform and are machine-paced (``scope.py``): a ``/bg`` agent, known
        by its session id, and a detached fork, known by its bind to no session.
        """
        if self._detached or marked:
            # A fork bound to no session, or a start the host marked ``machine_paced=True``: machine-paced
            # whatever its platform, and with no platform named at all.
            self._scope_interactive = False
            return
        if not isinstance(platform, str) or not platform.strip():
            return  # the host drops an empty value: a rotation's start names no platform
        try:
            from . import scope as scope_module

            self._scope_interactive = bool(scope_module.interactive(platform)) and not (
                scope_module.background_session(session_id))
        except Exception:
            logger.debug("ctxpkg scope unreadable for platform %r; keeping %r", platform, self._scope_interactive,
                         exc_info=True)

    @property
    def store(self) -> EpisodeStore:
        """The episode store for this engine's session (resolved per call; cheap and rotation-stable)."""
        store = EpisodeStore.for_session(self._session_id, self._session_db)
        store.expire_days = getattr(getattr(self, "_view_settings", None), "expire_days", None)
        store.session_id = self._session_id or None
        # One memory of a locked index for every store this engine resolves (60 s, ``store.py``): the
        # compactions and session starts that follow one that waited do not wait again.
        store._lock_memory = self.__dict__.setdefault("_index_lock_memory", {"until": 0.0})
        return store

    # ── the structured view (``ctxpkg.view: structured``) ───────────────────

    def select_context(self, request_messages: list[dict[str, Any]], *,
                       conversation_messages: list[dict[str, Any]] | None = None,
                       incoming_message: dict[str, Any] | None = None,
                       budget_tokens: int = 0, **kwargs: Any) -> list[dict[str, Any]] | None:
        """Serve the request as the structured view, or None to leave it exactly as assembled.

        Returns None unless the host allowed the view for this request (``view_allowed``), and unless the
        request aligns with the uid list the host recorded. Between passes nothing here moves: the view is a
        function of the request, the uid list and ``view.json``, so a new request only appends to the tail.
        """
        if not self.view_allowed or self._machine_paced():
            return None
        from . import view as view_module

        try:
            store = self.store
        except Exception:
            logger.debug("ctxpkg view: no store for this session; serving the request unchanged", exc_info=True)
            return None
        now = view_module.now_epoch()
        state = view_module.ViewState.load(store)
        self._structured_latch = True
        clock = self._clock_state()
        tier_s = self._clock_tier_s()

        _offset, reason = view_module.alignment(request_messages, self.request_uids, self.prefill_count)
        if _offset is None:
            view_module.append_row(store, view_module.PASSES_NAME,
                                   view_module.view_off_row(state, reason, now, clock=clock, tier_s=tier_s,
                                                            ttl_s=self.cache_ttl_seconds))
            if not self._view_off_logged:
                self._view_off_logged = True
                logger.info("ctxpkg structured view off for this request: %s (session=%s)",
                            reason, self._session_id or "-")
            view_module.stamp_request(store, state, now)
            return None

        self._record_reruns(request_messages, state, store, now)
        self._register_newest_anchor(state)
        self._rough_tokens = view_module.rough(conversation_messages)
        if view_module.should_pass(state, self.cache_ttl_seconds, now, clock=clock):
            self._view_recent = view_module.recent_text(
                request_messages, self.request_uids or [], self._view_settings,
                prefill_count=int(self.prefill_count or 0))
            view_module.run_pass(
                request_messages, self.request_uids or [], conversation_messages, state, store,
                self._judge(), now, settings=self._view_settings,
                prefill_count=int(self.prefill_count or 0), ttl_s=self.cache_ttl_seconds,
                clock=clock, tier_s=tier_s,
            )
        elif clock == "warm" and view_module.should_pass(state, self.cache_ttl_seconds, now):
            # Today's stamp rule said pass and the clock refused: no pass runs, and the refusal is recorded
            # (K2: nothing rewrites a cache that is being held warm).
            view_module.append_row(store, view_module.PASSES_NAME,
                                   view_module.clock_warm_row(state, now, self.cache_ttl_seconds, clock, tier_s))
        view_module.stamp_request(store, state, now)
        return view_module.build_view(request_messages, self.request_uids, self.prefill_count, state)

    def _clock_state(self) -> str | None:
        """The prompt-cache clock's reading, or None when the host has bound no callable yet."""
        read = getattr(self, "cache_state", None)
        if not callable(read):
            return None
        try:
            value = read()
        except Exception:
            logger.debug("ctxpkg cache_state callable failed; the row records no reading", exc_info=True)
            return None
        return value if isinstance(value, str) else None

    def _clock_tier_s(self) -> int | None:
        """The clock's tier in seconds, or None when it names none (or no callable is bound)."""
        read = getattr(self, "cache_tier_s", None)
        if not callable(read):
            return None
        try:
            value = read()
        except Exception:
            logger.debug("ctxpkg cache_tier_s callable failed; the row records no tier", exc_info=True)
            return None
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    def _judge(self) -> Any:
        """The pass judge: one flash call per pass, its usage read back as ``flash_in``/``flash_out``."""
        from . import view as view_module

        return view_module.FlashJudge(self._view_settings, recent=self._view_recent)

    def _record_reruns(self, request_messages: list[dict[str, Any]], state: Any, store: Any,
                       now: float) -> None:
        """One ``reruns.jsonl`` row per call this request makes again whose result a pass stubbed."""
        from . import view as view_module

        try:
            current = view_module.tool_call_ids(request_messages)
            previous, self._view_tool_ids = self._view_tool_ids, current
            if previous is None:
                return  # the first allowed request only records the set
            for row in view_module.rerun_rows(request_messages, current - previous, state, now):
                view_module.append_row(store, view_module.RERUNS_NAME, row)
        except Exception:
            logger.debug("ctxpkg rerun detection failed", exc_info=True)

    def _register_newest_anchor(self, state: Any) -> None:
        """Re-register the newest stored block once per engine instance (the registry is process-local)."""
        if self._view_anchor_registered:
            return
        self._view_anchor_registered = True
        if state.blocks:
            from . import view as view_module

            view_module.register_anchor(state.blocks[-1])

    # ── compaction and the backstop (the latch) ─────────────────────────────

    def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:
        """The engine's own trigger: the warm figure in an interactive session, the host's value otherwise.

        Once the view latched, judge the larger of the provider figure and the raw history's rough size.

        The served view can be a fraction of the history, so the provider figure alone would never fire
        again; ``select_context`` records the raw estimate on every allowed request.
        """
        tokens = prompt_tokens
        if self._structured_latch:
            base = prompt_tokens if prompt_tokens is not None else getattr(self, "last_prompt_tokens", 0)
            try:
                tokens = max(int(base or 0), int(self._rough_tokens or 0))
            except (TypeError, ValueError):
                tokens = base
        # The base compares with ``threshold_tokens``: inside the wrapper that is the warm figure, so an
        # interactive session answers (False, None) below it and keeps the cooldown and block reasons above.
        with self._warm_figure():
            return super().should_compress_info(tokens)

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "",
                 bypass_cooldown: bool = False) -> list[dict[str, Any]]:
        """The episode compaction, with the built-in summary compaction under it as the net.

        A machine-paced session gets the built-in compaction and nothing else: no episode, no index row.
        Once the structured view latched it is the built-in too, and the raw estimate resets after it.
        Otherwise the episode path runs; when it raises, or cuts nothing at or over the warm cap, the
        built-in runs on the same input and one ``native_fallback`` event is written. A seat whose view
        is ``structured`` has no net: its episode path answers or raises as it did before the net.

        The store's sweep runs after a compaction of an interactive session (the episode path runs it
        itself): the scope is final here, which it is not at ``on_session_start``.
        """
        if self._machine_paced():
            return ContextCompressor.compress(self, messages, current_tokens, focus_topic, force,
                                              memory_context, bypass_cooldown)
        if self._structured_latch:
            result = ContextCompressor.compress(self, messages, current_tokens, focus_topic, force,
                                                memory_context, bypass_cooldown)
            self._rough_tokens = 0
            self._sweep_store()
            return result
        if self._view_is_structured():
            return super().compress(messages, current_tokens, focus_topic, force, memory_context,
                                    bypass_cooldown)
        try:
            result = super().compress(messages, current_tokens, focus_topic, force, memory_context,
                                      bypass_cooldown)
        except Exception as exc:
            # The net. A cancellation or a stale attempt is a BaseException and passes straight through.
            logger.warning("ctxpkg episode compaction failed (%s: %s); falling through to the built-in summary",
                           type(exc).__name__, exc)
            return self._native_net(f"episode_error:{type(exc).__name__}", messages, current_tokens, focus_topic,
                                    force, memory_context, bypass_cooldown)
        no_op = getattr(self, "_episode_no_op", None)
        if no_op and self._pressure_tokens(current_tokens) >= self._warm_threshold():
            # Nothing to cut into episodes while the prompt is at or over the warm cap: below it the no-op stands.
            return self._native_net(f"no_op:{no_op}", messages, current_tokens, focus_topic, force,
                                    memory_context, bypass_cooldown)
        return result

    def _pressure_tokens(self, current_tokens: int | None) -> int:
        """The figure a compaction was asked for: the caller's, else the last real prompt."""
        try:
            return int(current_tokens if current_tokens else getattr(self, "last_prompt_tokens", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def _native_net(self, reason: str, messages: list[dict[str, Any]], current_tokens: int | None,
                    focus_topic: str | None, force: bool, memory_context: str,
                    bypass_cooldown: bool) -> list[dict[str, Any]]:
        """The built-in summary compaction on the input, and one ``native_fallback`` event (best effort).

        The built-in runs at the reported level, not inside ``_warm_figure``: after an anti-thrash strike it
        skips its summary call for a middle under a tenth of ``threshold_tokens`` and drops the middle
        instead. A tenth of the reported level is the smaller cut-off, so the net asks for a summary more
        often, which is what a net is for.
        """
        try:
            from . import index as _index

            # The net is the slow path already: it does not also wait for a locked index. A lock seen in the
            # last 60 seconds skips the event; otherwise the write waits 250 ms and remembers a lock it meets.
            store = self.store
            if not store._index_locked:
                outcome: dict[str, Any] = {}
                _index.add_event(store.root.parent, "native_fallback", session_id=self._session_id,
                                 reason=reason, now=self.store_clock(), busy_timeout_ms=NET_EVENT_WAIT_MS,
                                 outcome=outcome,
                                 detail={"lineage": store.root.name,
                                         "tokens": self._pressure_tokens(current_tokens)})
                if outcome.get("status") == "locked":
                    store._note_index_locked()
        except Exception:
            logger.debug("ctxpkg native_fallback event not written", exc_info=True)
        return ContextCompressor.compress(self, messages, current_tokens, focus_topic, force, memory_context,
                                          bypass_cooldown)

    def prune_tool_results_only(self, messages: list[dict[str, Any]], current_tokens: int | None = None, *,
                                cold_cache: bool = False, turn_start: int | None = None
                                ) -> tuple[list[dict[str, Any]], int]:
        """Upstream's cold offload is declined while the view is ``structured``: history is never rewritten.

        The signature is the base one (``agent/context_compressor_prune.py``) verbatim, so upstream's callers
        keep passing both keywords; ``turn_preflight`` even checks for them. A structured seat returns the
        caller's own list with a count of 0, writes nothing to ``state.db`` or ``cache/pruned/``, and leaves
        one ``passes.jsonl`` row (``offload_declined``) saying what it refused and the clock reading it had —
        nulls when the host has not bound the callables yet. Any other view runs the inherited prune.
        A machine-paced session gets the built-in prune whatever the view, and no row.

        On a cold cache an interactive session runs the inherited prune with a 2,000-character floor
        (``COLD_PRUNE_MIN_RESULT_CHARS``; the host's own floor is put back in ``finally``) and then copies
        every original that prune shortened into the store as a ``tool`` entry (``offload.py``), gives the
        entries without a vector one, and runs the store's sweep. What the
        host returned is returned unchanged: the stubs and their ``cache/pruned`` pointers are the host's.
        A warm prune is not copied: its originals stay in ``cache/pruned`` only.
        """
        if self._machine_paced():
            return ContextCompressor.prune_tool_results_only(self, messages, current_tokens,
                                                             cold_cache=cold_cache, turn_start=turn_start)
        if self._view_is_structured():
            self._record_offload_declined(cold_cache)
            if cold_cache:
                self._sweep_store()
            return messages, 0
        if not cold_cache:
            return super().prune_tool_results_only(messages, current_tokens, cold_cache=cold_cache,
                                                   turn_start=turn_start)
        host_floor = self.proactive_prune_min_result_chars
        self.proactive_prune_min_result_chars = min(host_floor, COLD_PRUNE_MIN_RESULT_CHARS)
        try:
            pruned, count = super().prune_tool_results_only(messages, current_tokens, cold_cache=cold_cache,
                                                            turn_start=turn_start)
        finally:
            self.proactive_prune_min_result_chars = host_floor
        if pruned is not messages:
            try:
                copy_pruned_originals(self.store, messages, pruned)
            except Exception:  # the copy is an extra: the committed prune stands whatever the store does
                logger.debug("ctxpkg tool copy failed", exc_info=True)
        self._after_cold_pass()
        return pruned, count

    def _after_cold_pass(self) -> None:
        """Give the entries that have no vector one (``embed.embed_missing``: at most 20 rows and 5 seconds of
        wall clock), then run the store's sweep. Both are extras: neither can cost the prune."""
        try:
            self._embed_missing(self.store, load_settings())
        except Exception:
            logger.debug("ctxpkg embedding after the cold pass failed", exc_info=True)
        self._sweep_store()

    def _view_is_structured(self) -> bool:
        """Whether this seat's configured view is the structured one (the setting, not this request's luck)."""
        return bool(self._view_settings is not None and self._view_settings.view == VIEW_STRUCTURED)

    def _record_offload_declined(self, cold_cache: bool) -> None:
        """One ``offload_declined`` row for a refused cold offload (best effort: a store failure logs)."""
        from . import view as view_module

        try:
            store = self.store
            view_module.append_row(
                store, view_module.PASSES_NAME,
                view_module.offload_declined_row(view_module.now_epoch(), self._clock_state(),
                                                 self._clock_tier_s(), cold_cache))
        except Exception:
            logger.debug("ctxpkg offload-declined row failed", exc_info=True)

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        """Decide the scope first, then bind the session. Nothing is swept and nothing is written here.

        In an interactive session of a ``view: off`` seat the host's micro-compaction is held off: the host set
        ``_micro_compact_enabled`` from ``compression.micro_compact`` before this call, and every gate reads
        the attribute. A machine-paced session keeps the host's value.
        """
        if session_id:
            self._detached = False  # a start on a real session ends a fork's detachment
        from . import scope as scope_module

        self._read_scope(kwargs.get("platform"), session_id, scope_module.marked_machine_paced(kwargs))
        # The tail budget derives from ``threshold_tokens``, which the scope has just changed.
        self._tail_token_budget = None
        super().on_session_start(session_id, **kwargs)
        if not self._micro_held:
            self._host_micro_compact = getattr(self, "_micro_compact_enabled", None)
        if self._levels_on():
            self._micro_compact_enabled = False
            self._micro_held = True
        self._rough_tokens = 0
        self._view_tool_ids = None
        self._view_anchor_registered = False
        self._view_off_logged = False
        self._view_recent = ""

    def bind_session_state(self, session_db: Any = None, session_id: str = "", **kwargs: Any) -> None:
        """Bind the session; a bind to NO session marks a detached fork, which is machine-paced.

        ``build_cache_parity_fork`` (background review, ``/refine``, ``/btw``, a plugin's side fork) builds
        its agent on the parent's platform and session id, so ``on_session_start`` reads it as interactive,
        and then calls ``bind_session_state(session_db=None, session_id="")``. From that call on the fork
        takes the built-in path at the host's own levels, writes nothing to the store and gets the host's
        micro-compaction setting back. No ordinary agent is bound to an empty session id.
        """
        super().bind_session_state(session_db, session_id, **kwargs)
        if session_id:
            self._detached = False
            return
        if self._scope_interactive is None:
            return  # no session was ever started on this engine: nothing to tell a fork from
        self._detached = True
        if self._micro_held and self._host_micro_compact is not None:
            self._micro_compact_enabled = self._host_micro_compact
        self._micro_held = False
        self._scope_interactive = False
        self._tail_token_budget = None

    def on_session_reset(self) -> None:
        super().on_session_reset()
        self._rough_tokens = 0

    # ── the tools: context_search, recall, context_mark ─────────────────────

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """``context_search``, ``recall`` and ``context_mark`` (``tools.py``); fresh dicts on every call."""
        from . import tools as tools_module

        return copy.deepcopy(tools_module.SCHEMAS)

    def handle_tool_call(self, name: str, args: dict[str, Any], **kwargs) -> str:
        args = args if isinstance(args, dict) else {}
        if name == "recall":
            response = self._recall(args)
            self._record_recall(args, response)
            return response
        if name == "context_search":
            return self._context_search(args)
        if name == "context_mark":
            return self._context_mark(args)
        from . import tools as tools_module

        return json.dumps({"error": f"Unknown context engine tool: {tools_module.shown(name)}"})

    def _expire_days(self) -> float | None:
        return getattr(getattr(self, "_view_settings", None), "expire_days", None)

    def _recall(self, args: dict[str, Any]) -> str:
        from . import tools as tools_module

        ref = args.get("ref")
        if tools_module.parse_ref(ref) is None:
            # Refused before any path is built: a ref is never interpolated into one.
            return json.dumps(tools_module.bad_ref(ref))
        try:
            return json.dumps(tools_module.recall(self.store, args, now=self.store_clock(),
                                                  expire_days=self._expire_days(), session_id=self._session_id,
                                                  extend=not self._machine_paced()))
        except OSError as exc:
            logger.debug("ctxpkg recall of %s failed", ref, exc_info=True)
            return json.dumps({"error": f"could not read {tools_module.shown(ref)}: {type(exc).__name__}"})

    def _context_search(self, args: dict[str, Any]) -> str:
        from . import tools as tools_module

        try:
            embed_settings = load_settings().embed
        except Exception:  # a config read must never break a search: it answers by keyword
            logger.debug("ctxpkg settings unreadable for a search", exc_info=True)
            embed_settings = None
        try:
            return json.dumps(tools_module.context_search(self.store.root.parent, args, settings=embed_settings,
                                                          now=self.store_clock()))
        except Exception as exc:
            logger.debug("ctxpkg context_search failed", exc_info=True)
            return json.dumps({"error": f"context_search failed: {type(exc).__name__}"})

    def _context_mark(self, args: dict[str, Any]) -> str:
        from . import tools as tools_module

        if tools_module.parse_ref(args.get("ref")) is None:
            return json.dumps(tools_module.bad_ref(args.get("ref")))
        if self._machine_paced():
            return json.dumps({"error": "context_mark works in an interactive session only: this session "
                                        "(a child, cron or one-shot run) does not write to the context store"})
        try:
            return json.dumps(tools_module.context_mark(self.store, args, now=self.store_clock(),
                                                        expire_days=self._expire_days(),
                                                        session_id=self._session_id))
        except Exception as exc:
            logger.debug("ctxpkg context_mark failed", exc_info=True)
            return json.dumps({"error": f"context_mark failed: {type(exc).__name__}"})

    def _record_recall(self, args: dict[str, Any], response: str) -> None:
        """One ``recalls.jsonl`` row for a recall of a ref a pass wrote (only while the view is allowed)."""
        if not self.view_allowed or self._machine_paced():
            return
        from . import view as view_module

        try:
            ref = args.get("ref")
            if not isinstance(ref, str):
                return
            try:
                payload = json.loads(response)
            except (TypeError, ValueError):
                payload = {}
            status = "ok" if isinstance(payload, dict) and "text" in payload else "error"
            if status == "ok" and payload.get("part") != 1:
                return  # reading the parts of one entry is one recall: only part 1 is recorded
            store = self.store
            row = view_module.recall_row(view_module.ViewState.load(store), ref, status,
                                         view_module.now_epoch())
            if row is not None:
                view_module.append_row(store, view_module.RECALLS_NAME, row)
        except Exception:
            logger.debug("ctxpkg recall row failed", exc_info=True)

    def on_turn_complete(self, messages: list[dict[str, Any]], usage: dict[str, Any] | None = None,
                         **kwargs: Any) -> None:
        """Advance the persisted turn counter and renew every known ref the turn's assistant text names.

        While the view is allowed this also advances ``view_turn`` and records the first-seen turn and epoch
        of every uid the finished turn carries — the clock the never-candidate rules and the live gate use.
        A machine-paced session records nothing.
        """
        if self._machine_paced():
            return
        try:
            store = self.store
            turn = store.bump_turn()
            text = "\n".join(message_text(message) for message in messages or []
                             if message.get("role") == "assistant")
            for ref in dict.fromkeys(RECALL_REF_RE.findall(text)):
                if store.exists(ref):
                    store.renew(ref, turn)
        except Exception:
            # Best-effort observation hook: a store failure must not fail the finished turn.
            logger.debug("ctxpkg warmth update failed", exc_info=True)

        if not self.view_allowed:
            return
        from . import view as view_module

        try:
            store = self.store
            state = view_module.ViewState.load(store)
            state.view_turn += 1
            epoch = view_module.now_epoch()
            for message in messages or []:
                uid = message.get("message_uid") if isinstance(message, dict) else None
                if isinstance(uid, str) and uid and uid not in state.seen:
                    state.seen[uid] = [int(state.view_turn), float(epoch)]
            view_module.save_state(store, state)
        except Exception:
            logger.debug("ctxpkg view turn update failed", exc_info=True)


def register(ctx) -> None:
    """Plugin entry point (``plugins/plugin_loader.py`` calls ``register``; its class fallback passes no args)."""
    ctx.register_context_engine(CtxpkgEngine(model=""))
    register_command = getattr(ctx, "register_command", None)
    if callable(register_command):
        from . import reindex as reindex_module

        # The engine is loaded once per agent; the command is registered once per process (a second
        # registration of the same name is refused by the host with a WARNING).
        try:
            from hermes_cli.plugins import get_plugin_manager

            # Read as the engine loader's own collector reads it (no plugin discovery is started here).
            known = getattr(get_plugin_manager(), "_plugin_commands", {}).get(reindex_module.COMMAND) or {}
            if known.get("handler") is reindex_module.handle:
                return
        except Exception:
            logger.debug("ctxpkg could not read the plugin command registry", exc_info=True)
        register_command(reindex_module.COMMAND, handler=reindex_module.handle,
                         description="Index this seat's stored episodes for context_search (dry run unless --apply).",
                         args_hint="reindex [--apply]")

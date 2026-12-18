"""Discord voice capture: decrypts RTP (NaCl transport + DAVE E2EE), decodes Opus per SSRC and
buffers PCM until silence ends an utterance.

The Discord SDK, PyNaCl and davey are imported where a packet needs them: the gateway unit lane
imports this module without the Discord extra installed.
"""
from __future__ import annotations

import logging
import math
import struct
import subprocess
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Optional

from plugins.platforms.discord.ffmpeg_utils import resolve_ffmpeg_executable
from plugins.platforms.discord.voice.speaker import note_packet_speaker

logger = logging.getLogger(__name__)


# Voice-ws ops that announce a DAVE state change: op 4 SESSION_DESCRIPTION (a re-key once DAVE is
# negotiated), op 21 DAVE_PREPARE_TRANSITION, op 22 DAVE_EXECUTE_TRANSITION and op 24
# DAVE_PREPARE_EPOCH.  Each one reinitialises or advances the MLS ratchet, and discord.py does it
# in place — neither ``dave_session`` nor ``dave_protocol_version`` moves — so the receiver needs
# the trigger to know its held payloads' ratchet is gone (``refresh_credentials``).  Binary MLS ops
# (welcome/commit, 28-30) re-key the group too but never reach this hook; the held frames carry
# their capture generation, so ``_replay_dave_pending`` catches those.
_DAVE_TRIGGER_OPS = frozenset({4, 21, 22, 24})


class VoiceReceiver:
    """Captures voice audio from a Discord voice channel: hooks the VoiceClient socket, decrypts
    RTP (NaCl + DAVE E2EE), decodes Opus per user; a polling loop delivers utterances on silence."""

    SILENCE_THRESHOLD = 1.5    # seconds of silence → end of utterance
    MIN_SPEECH_DURATION = 0.5  # minimum seconds to process (skip noise)
    SAMPLE_RATE = 48000        # Discord native rate
    CHANNELS = 2               # Discord sends stereo
    PCM_FRAME_DURATION = 0.02  # Discord/Opus frame duration in seconds
    # A deliberately permissive floor (~-50 dBFS) excludes decoded comfort
    # noise/silence without depending on the user's microphone route or gain.
    ACTIVE_FRAME_RMS = 100
    # Require sustained energy so a join-time pop/click cannot reach STT.
    MIN_ACTIVE_SPEECH_DURATION = 0.1
    # Post-NaCl payloads held per SSRC that DAVE cannot attribute yet:
    # ~2 s of 20 ms frames.  Long enough to cover a late SPEAKING event,
    # short enough that a phantom SSRC cannot grow without bound.
    DAVE_PENDING_MAX_FRAMES = 100
    # Forget a held ring whose SSRC has stayed quiet this long.
    DAVE_PENDING_TTL = 5.0
    REKEY_FAILURE_STREAK = 25  # consecutive NaCl failures → re-resolve creds
    DAVE_MAGIC_MARKER = b"\xfa\xfa"  # last 2 bytes of every DAVE protocol frame
    # davey decrypt-failure reasons that mean the frame is plain Opus, not ciphertext.
    DAVE_PLAIN_OPUS_REASONS = ("NoDecryptorForUser", "UnencryptedWhenPassthroughDisabled")
    # An SSRC nobody claimed (no SPEAKING, inference ambiguous) whose sender never pauses (another
    # bot's mixer sends frames continuously) never reaches silence: cap what it may buffer.
    MAX_UNMAPPED_SECONDS = 15

    def __init__(self, voice_client, allowed_user_ids: set | None = None, *,
                 fleet_bot_ids: Callable[[], set] | None = None, drop_bot_audio: bool = True):
        self._vc = voice_client
        self._allowed_user_ids = allowed_user_ids or set()
        self._running = False
        # Bot-audio exclusion (fork-local): SSRCs mapped to a bot member or a fleet seat's bot are
        # dropped at packet time unless the seat admits bot speech (``drop_bot_audio=False``, the
        # #143368 predicate evaluated at join). ``fleet_bot_ids`` covers a member-cache miss.
        self._fleet_bot_ids = fleet_bot_ids
        self._drop_bot_audio = drop_bot_audio
        self._dropped_ssrcs: set[int] = set()
        self._bot_audio_dropped = 0

        # Decryption state, kept as ONE tuple (secret_key, dave_session,
        # dave_protocol_version, dave_downgraded) so the receive thread
        # reads a consistent generation in a single reference load while
        # refreshes happen on other threads — two separate assignments
        # could pair a new key with an old session for a packet.
        self._creds: tuple = (b"", None, 0, False)
        self._bot_ssrc: int = 0
        # Monotonic deadline while DAVE plaintext passthrough is allowed
        # (mirrors discord.py's set_passthrough_mode windows, see the
        # voice-ws hook).  Replace-semantics: an upgrade's 10s grace
        # SHORTENS a residual downgrade window, never extends it.
        self._dave_passthrough_until: float = 0.0

        # SSRC -> user_id mapping (populated from SPEAKING events)
        self._ssrc_to_user: dict[int, int] = {}
        # SSRC -> the speaker every packet in its buffer named on arrival (0 = none or they differ)
        self._capture_speaker: dict[int, int] = {}
        self._lock = threading.Lock()
        self._buffers: dict[int, bytearray] = defaultdict(bytearray)
        self._last_packet_time: dict[int, float] = {}
        # The join's ready cut (plan step 10): ``_ready_at`` is stamped when the ready tone's play
        # call returned, and any PCM whose frames ARRIVED at or before it is discarded. ``_arrivals``
        # holds each decoded frame's arrival stamp so the cut can be applied at flush time, when the
        # segment is assembled — arrival time, never decode or release time.
        self._ready_at: Optional[float] = None
        self._arrivals: dict[int, deque] = defaultdict(deque)
        self._pre_ready_dropped = 0
        # Opus decoder per SSRC (each user needs own decoder state)
        self._decoders: dict[int, object] = {}
        # Post-NaCl payloads held while DAVE is active and the sender SSRC
        # is neither mapped nor inferable.  (monotonic_ts, payload) entries
        # so the ring can expire on its own; replayed once the SSRC resolves.
        self._dave_pending: dict[int, deque] = {}
        # Don't capture while the bot speaks. A depth, not a flag: an ack and a reply can overlap,
        # and the first to finish must not re-open capture under the other.
        self._pause_depth = 0
        self._paused = False
        # Debug logging counter (instance-level to avoid cross-instance races)
        self._packet_debug_count = 0
        self._dave_fail_count = 0

        # Decode-health counters (logged at teardown) and the NaCl failure
        # streak used to detect stale credentials after a re-key.
        self._decode_ok = 0
        self._decode_failed = 0
        self._dave_unmapped_dropped = 0
        self._nacl_fail_streak = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        """Start listening for voice packets."""
        conn = self._vc._connection
        self._resolve_credentials(conn)

        self._install_speaking_hook(conn)
        conn.add_socket_listener(self._on_packet)
        self._running = True
        logger.info("VoiceReceiver started (bot_ssrc=%d)", self._bot_ssrc)

    def _resolve_credentials(self, conn) -> None:
        """Read the current decryption state from the live connection.

        Discord rotates the transport ``secret_key`` on every voice
        (re)connect (op 4 SESSION_DESCRIPTION), and ``reinit_dave_session``
        REPLACES ``conn.dave_session`` with a new object when none existed
        yet — e.g. when DAVE finishes negotiating after this receiver
        started.  Credentials must therefore be re-resolvable at runtime;
        a one-time snapshot decrypts nothing after either event, silently.

        ``dave_protocol_version`` rides along because a non-null session is
        NOT proof frames are encrypted: after a downgrade transition the
        session object survives with the protocol at 0 and senders emit
        plaintext.
        """
        self._creds = (
            bytes(conn.secret_key),
            conn.dave_session,
            int(getattr(conn, "dave_protocol_version", 0) or 0),
            bool(getattr(conn, "dave_downgraded", False)),
        )
        self._bot_ssrc = conn.ssrc
        # A receiver can start (or refresh) while a downgrade transition is
        # already pending — upstream has passthrough enabled for up to 120s
        # but we never saw the op 21.  Seed the window from the connection's
        # physical pending-transition state; the entry is popped on execute,
        # so this cannot re-grant after the transition completes.
        pending = getattr(conn, "dave_pending_transitions", None) or {}
        if 0 in pending.values() and time.monotonic() >= self._dave_passthrough_until:
            self.note_dave_passthrough_window(120.0)

    @property
    def _secret_key(self) -> bytes:
        return self._creds[0]

    @property
    def _dave_session(self):
        return self._creds[1]

    @property
    def _dave_protocol_version(self) -> int:
        return self._creds[2]

    @property
    def _dave_downgraded(self) -> bool:
        return self._creds[3]

    # --- the join's ready gate (the adapter's cycle stamps it; the cut reads it) ---

    @property
    def dave_settled(self) -> bool:
        """DAVE is done negotiating, so speech can be decrypted.

        ``_dave_protocol_version == 0`` is the plaintext passthrough case — a session object survives
        a downgrade with the protocol at 0 and senders emit plaintext. Above 0 the session must report
        ``ready``: discord.py's own send path trusts exactly that (``VoiceConnectionState.can_encrypt``)
        before it encrypts our audio, and the op-22/24 commit that calls ``refresh_credentials`` is
        what puts a newly ready session into ``_creds``.
        """
        if self._dave_protocol_version == 0:
            return True
        session = self._dave_session
        return session is not None and bool(getattr(session, "ready", False))

    @property
    def ready_at(self) -> Optional[float]:
        """Monotonic time the join's ready tone returned; ``None`` until the gate opens."""
        return self._ready_at

    def mark_ready(self, at: Optional[float] = None) -> None:
        """Stamp ``t_ready`` once per join (the adapter's ready gate), so the cut can be applied."""
        with self._lock:
            if self._ready_at is None:
                self._ready_at = time.monotonic() if at is None else float(at)

    def rearm_ready_gate(self) -> None:
        """Start a new ready cycle for a new room (a ``move_to``): fresh cut, fresh tone.

        Audio buffered for the old channel is dropped too — the new room's binding is not where it
        was spoken. A reconnect inside the same session never calls this.
        """
        with self._lock:
            self._ready_at = None
            self._arrivals.clear()
            self._buffers.clear()
            self._last_packet_time.clear()
            self._capture_speaker.clear()
        self.refresh_credentials("ready gate re-armed")

    def _cut_pre_ready_locked(self, ssrc: int) -> int:
        """Drop the PCM whose frames ARRIVED before the join was ready (call under ``_lock``).

        The arrival stamps, not the flush time, decide: a frame held back by the DAVE ring or by a
        slow poll still counts as heard before the tone.  ``_ready_at is None`` means the gate has
        not opened yet (the deaf window: a cold model load, a DAVE negotiation, or a move's
        re-arm), so every arrival stamped so far is pre-tone and the whole prefix goes — a flush
        inside that window must not hand STT the audio the plan forbids.  Returns the number of
        frames removed.
        """
        ready_at = self._ready_at
        arrivals = self._arrivals.get(ssrc)
        if not arrivals:
            return 0
        cutoff = time.monotonic() if ready_at is None else ready_at
        cut_bytes = 0
        cut_frames = 0
        while arrivals and arrivals[0][0] <= cutoff:
            _arrived_at, nbytes = arrivals.popleft()
            cut_bytes += nbytes
            cut_frames += 1
        if cut_frames:
            buf = self._buffers.get(ssrc)
            if buf:
                # Clamp to the buffer: the deque is a byte-exact prefix of it only while the two
                # stay in step, and deleting past the end would take live post-tone speech with it.
                del buf[:min(cut_bytes, len(buf))]
            self._pre_ready_dropped += cut_frames
            logger.debug(
                "Discarded %d pre-tone PCM frame(s) (ssrc=%d, %d bytes)",
                cut_frames, ssrc, cut_bytes,
            )
        if not arrivals:
            self._arrivals.pop(ssrc, None)
        return cut_frames

    def note_dave_passthrough_window(self, seconds: float) -> None:
        """Open a plaintext-passthrough grace window for unmapped SSRCs.

        Mirrors discord.py's own ``set_passthrough_mode`` calls: a pending
        downgrade transition allows plaintext for up to 120s, and a
        confirmed upgrade-after-downgrade allows a 10s grace while senders
        catch up.  Replace-semantics, matching upstream: each grant resets
        the deadline, so an upgrade's short grace supersedes a residual
        downgrade window instead of being swallowed by it.
        """
        self._dave_passthrough_until = time.monotonic() + seconds

    def refresh_credentials(self, reason: str, *, dave_state_changed: bool = False) -> None:
        """Re-resolve decryption state from the live connection.

        Cheap and idempotent (attribute reads plus one small copy), so
        callers invoke it on every trigger — session description, DAVE
        epoch prepare, a membership change in the channel, or a decrypt
        failure streak — without needing to coalesce.

        ``dave_state_changed`` says the *trigger* was a DAVE state change
        (ops 4/21/22/24, a membership change that bumps the MLS epoch), not a
        re-key on the packet path.  It is needed because discord.py mutates the
        existing ``DaveSession`` in place: ``reinit_dave_session`` calls
        ``.reinit(...)`` on the live object, and an MLS commit (binary op
        28/29/30) advances the epoch without touching ``dave_session`` or
        ``dave_protocol_version`` at all.  Neither shows up as a diff in the
        credential tuple, so the tuple comparison below cannot see an ordinary
        epoch advance — only a 0↔1 protocol flip or a replaced object.  The
        comparison stays as belt-and-braces for the transitions it can see.
        """
        if not self._running:
            return
        try:
            conn = self._vc._connection
            previous = self._creds
            self._resolve_credentials(conn)
            if (
                dave_state_changed
                or previous[1] is not self._dave_session
                or previous[2] != self._dave_protocol_version
            ):
                # Frames held under a ratchet this op supersedes cannot be authenticated
                # afterwards: replay would fail per frame and silently lose the utterance's
                # opening, so drop and count them.
                #
                # WHICH frames those are is decided by the generation each one was captured
                # under, never by the session object's current state.  ``previous`` shares the
                # object discord.py just mutated in place, so "was a ratchet live before the op?"
                # asked now reads the POST-op answer — at the join's own op-22 commit that is
                # "yes", and the deaf window's frames would be purged by the very op that settles
                # DAVE.  Held frames carry their capture generation for exactly this reason.
                #
                # The outer test stays TRIGGER-driven (a DAVE state change at ops 4/21/22/24 or a
                # membership change, plus the tuple diffs it can see) because an in-place reinit
                # changes nothing observable; the inner rule is per FRAME (see
                # ``_drop_superseded_ratchet_locked``).
                self._drop_superseded_ratchet("dave-epoch")
            self._nacl_fail_streak = 0
            logger.info(
                "VoiceReceiver credentials refreshed (%s; bot_ssrc=%d, dave=%s)",
                reason,
                self._bot_ssrc,
                "on" if self._dave_session else "off",
            )
        except Exception as e:
            logger.warning(
                "VoiceReceiver credential refresh failed (%s): %s", reason, e
            )

    def stop(self):
        """Stop listening and clean up."""
        self._running = False
        try:
            self._vc._connection.remove_socket_listener(self._on_packet)
        except Exception:
            pass
        with self._lock:
            self._buffers.clear()
            self._last_packet_time.clear()
            self._arrivals.clear()
            self._decoders.clear()
            self._ssrc_to_user.clear()
            self._capture_speaker.clear()
            self._dropped_ssrcs.clear()
            self._dave_pending.clear()
        logger.info(
            "VoiceReceiver stopped (frames ok=%d, decrypt_failed=%d, "
            "dave_unmapped_dropped=%d, bot_audio_dropped=%d, pre_ready_dropped=%d)",
            self._decode_ok,
            self._decode_failed,
            self._dave_unmapped_dropped,
            self._bot_audio_dropped,
            self._pre_ready_dropped,
        )

    def pause(self):
        self._pause_depth += 1
        self._paused = True

    def resume(self):
        self._pause_depth = max(0, self._pause_depth - 1)
        self._paused = self._pause_depth > 0

    # --- SSRC -> user_id mapping via SPEAKING opcode hook ---

    def map_ssrc(self, ssrc: int, user_id: int):
        with self._lock:
            self._ssrc_to_user[ssrc] = user_id
            self._note_ssrc_owner_locked(ssrc, user_id)

    def _is_bot_user(self, user_id: int) -> bool:
        """A bot member of the channel, or a fleet seat's bot (the member cache may miss it)."""
        try:
            channel = self._vc.channel
            for m in (channel.members if channel else ()):
                if m.id == user_id:
                    if getattr(m, "bot", None) is True:
                        return True
                    break
        except Exception:
            pass
        try:
            return bool(self._fleet_bot_ids) and user_id in (self._fleet_bot_ids() or ())
        except Exception:
            return False

    def _note_ssrc_owner_locked(self, ssrc: int, user_id: int) -> None:
        """Keep the drop set in step with the SSRC's owner (call under ``_lock``); an SSRC Discord
        reassigns to a person is heard again."""
        if self._drop_bot_audio and self._is_bot_user(user_id):
            if ssrc not in self._dropped_ssrcs:
                logger.info("Dropping voice from bot user %d (ssrc=%d)", user_id, ssrc)
            self._dropped_ssrcs.add(ssrc)
            self._buffers.pop(ssrc, None)
            self._last_packet_time.pop(ssrc, None)
            self._capture_speaker.pop(ssrc, None)
            # The arrival deque is a byte-exact prefix of the buffer, so it dies with it: left
            # behind, the stale stamps cut the next owner of this SSRC's post-tone speech.
            self._arrivals.pop(ssrc, None)
            self._discard_dave_pending_locked(ssrc)
        else:
            self._dropped_ssrcs.discard(ssrc)

    def _discard_dave_pending_locked(self, ssrc: int) -> None:
        """Drop payloads held for an SSRC that resolved to a bot (call under ``_lock``).

        Bot audio never leaves the ring: replaying it would hand another bot's speech to STT, or to
        whoever the ring was waiting to attribute it to.
        """
        pending = self._dave_pending.pop(ssrc, None)
        if pending:
            self._bot_audio_dropped += len(pending)
            logger.info("Discarded %d held voice payloads from bot ssrc=%d", len(pending), ssrc)

    def _dave_generation(self) -> tuple:
        """The DAVE generation a held frame is captured (and later decrypted) under.

        ``(protocol_version, session, ready, epoch)``.  The object alone cannot answer which
        ratchet a frame belongs to: discord.py re-keys in place (``reinit_dave_session`` calls
        ``.reinit(...)`` on the live ``DaveSession``), and an MLS commit advances ``.epoch``
        without touching ``conn.dave_session``.  Capturing this with the frame is what lets the
        purge and the replay decide per frame, long after the object has moved on.
        """
        session = self._dave_session
        return (
            self._dave_protocol_version,
            session,
            bool(getattr(session, "ready", False)),
            getattr(session, "epoch", None),
        )

    @staticmethod
    def _generation_ratchet_live(generation: tuple) -> bool:
        """Whether that generation could authenticate a frame at all.

        ``ready`` is discord.py's own ``can_encrypt`` signal on the DAVE session: a generation that
        never reported it established no ratchet, so no frame it captured is tied to one.  Those
        frames were heard during the join's deaf window and the ready cut owns them.
        """
        return generation[0] > 0 and generation[1] is not None and generation[2]

    @staticmethod
    def _same_generation(left: tuple, right: tuple) -> bool:
        """Same protocol version, same session object, same readiness, same epoch."""
        return (left[0] == right[0] and left[1] is right[1]
                and left[2] == right[2] and left[3] == right[3])

    def _drop_superseded_ratchet_locked(self, reason: str) -> int:
        """Drop the held frames a DAVE state change superseded (call under ``_lock``).

        Per FRAME, by the generation that captured it: a frame held while a ratchet was live
        cannot be decrypted under the one that replaced it, while a frame held before DAVE settled
        had no ratchet to lose — that one is left for the ready cut, which drops it by arrival time
        when the ring replays.  Returns the number of frames dropped.
        """
        dropped = 0
        ssrcs = 0
        for ssrc, pending in list(self._dave_pending.items()):
            kept = [frame for frame in pending if not self._generation_ratchet_live(frame[2])]
            if len(kept) == len(pending):
                continue
            dropped += len(pending) - len(kept)
            ssrcs += 1
            pending.clear()
            pending.extend(kept)
            if not kept:
                self._dave_pending.pop(ssrc, None)
        self._dave_unmapped_dropped += dropped
        if dropped:
            logger.info(
                "Discarded %d held voice payloads (%s; ssrcs=%d)", dropped, reason, ssrcs,
            )
        return dropped

    def _drop_superseded_ratchet(self, reason: str) -> int:
        """``_drop_superseded_ratchet_locked`` taking ``_lock`` (the ws hook, the packet path)."""
        with self._lock:
            return self._drop_superseded_ratchet_locked(reason)

    def _drop_held_voice_payloads_locked(self, reason: str) -> int:
        """Drop every held payload and return the frame count (call under ``_lock``).

        Split out of the locking wrapper so ``discard_pending`` can clear the PCM buffers and the
        ring in one critical section: a replay through ``_replay_dave_pending`` landing in the
        gap would push a pre-move frame into the fresh buffer and get it stamped with the new
        binding at flush time (#130311).
        """
        frames = sum(len(pending) for pending in self._dave_pending.values())
        ssrcs = len(self._dave_pending)
        self._dave_pending.clear()
        self._dave_unmapped_dropped += frames
        if frames:
            logger.info(
                "Discarded %d held voice payloads (%s; ssrcs=%d)", frames, reason, ssrcs,
            )
        return frames

    def _install_speaking_hook(self, conn):
        """Wrap the voice websocket hook to capture SPEAKING events (op 5); ``conn.hook`` is
        re-passed on each (re)connect, so wrap it on the state AND the live websocket."""
        original_hook = conn.hook
        receiver_self = self

        async def wrapped_hook(ws, msg):
            if isinstance(msg, dict) and msg.get("op") == 5:
                data = msg.get("d", {})
                ssrc = data.get("ssrc")
                user_id = data.get("user_id")
                if ssrc and user_id:
                    logger.info("SPEAKING event: ssrc=%d -> user=%s", ssrc, user_id)
                    receiver_self.map_ssrc(int(ssrc), int(user_id))
            if original_hook:
                await original_hook(ws, msg)
            # Re-resolve decryption state after the events that change it.
            # DiscordVoiceWebSocket.received_message dispatches the op (which
            # is what updates conn.secret_key / conn.dave_session /
            # conn.dave_protocol_version) BEFORE calling this hook, so the
            # refresh reads the new values:
            #   op 4  SESSION_DESCRIPTION — new transport key; with DAVE
            #         negotiated discord.py re-keys the MLS session
            #         (reinit_dave_session reinit()s the *existing* object,
            #         which the credential tuple cannot see — hence the flag)
            #   op 21 DAVE_PREPARE_TRANSITION with protocol_version 0 —
            #         discord.py opens a 120s plaintext passthrough window
            #         (set_passthrough_mode(True, 120)); mirror it so the
            #         unmapped-SSRC gate doesn't drop legitimate plaintext
            #   op 22 DAVE_EXECUTE_TRANSITION — the protocol version just
            #         changed; refresh, plus a 10s grace mirroring the
            #         upgrade path's set_passthrough_mode(True, 10)
            #   op 24 DAVE_PREPARE_EPOCH  — epoch 1 recreates the MLS group
            # Every one of them is a DAVE state change (``_DAVE_TRIGGER_OPS``), so each passes
            # dave_state_changed: the hold ring must not outlive the ratchet it was captured
            # under.  The purge is per FRAME (see ``_drop_superseded_ratchet_locked``): frames
            # captured while a ratchet was live go, frames from the join's deaf window stay for
            # the ready cut.  The binary MLS ops that re-key the group (welcome/commit, 28-30) are
            # consumed inside discord.py and never reach this hook, so a frame replayed across one
            # is dropped and counted by `_replay_dave_pending` instead.
            if isinstance(msg, dict):
                op = msg.get("op")
                if op in _DAVE_TRIGGER_OPS:
                    # Snapshot before the refresh: the upgrade-after-downgrade EDGE
                    # (dave_downgraded flipping True -> False) is the only case upstream grants
                    # the 10s passthrough grace, and same-version transitions or
                    # unknown/duplicate ids change no state upstream.
                    was_downgraded = receiver_self._dave_downgraded
                    # op 4 is the only trigger that can arrive before DAVE is negotiated: with
                    # no protocol version there is no ratchet to lose, so the join's first
                    # SESSION_DESCRIPTION must leave the deaf-window ring for the ready cut.
                    receiver_self.refresh_credentials(
                        f"voice ws op {op}",
                        dave_state_changed=op != 4 or receiver_self._dave_protocol_version > 0,
                    )
                    if op == 21 and (msg.get("d") or {}).get("protocol_version") == 0:
                        # Pending downgrade: upstream enables plaintext
                        # passthrough for up to 120s (set_passthrough_mode).
                        receiver_self.note_dave_passthrough_window(120.0)
                    elif (
                        op == 22
                        and was_downgraded
                        and not receiver_self._dave_downgraded
                        and receiver_self._dave_protocol_version > 0
                    ):
                        receiver_self.note_dave_passthrough_window(10.0)

        # Set on connection state (for future reconnects)
        conn.hook = wrapped_hook
        try:
            from discord.utils import MISSING
            if hasattr(conn, 'ws') and conn.ws is not MISSING:
                conn.ws._hook = wrapped_hook
                logger.info("Speaking hook installed on live websocket")
        except Exception as e:
            logger.warning("Could not install hook on live ws: %s", e)

    # --- Packet handler (called from SocketReader thread) ---

    def _on_packet(self, data: bytes):
        # The arrival stamp is taken HERE, on receipt, and carried through the transport decrypt,
        # the DAVE hold and the decode: everything downstream can be slow (a cold model load
        # holding the GIL, a ring replay), and a frame heard before `t_ready` must be cut by when
        # it was HEARD, not by when this thread got round to decoding it.
        arrived = time.monotonic()
        if not self._running or self._paused:
            return

        # One consistent credential generation for this packet — a refresh
        # on another thread swaps the whole tuple, never half of it.
        secret_key, dave_session, dave_pver, _dave_downgraded = self._creds

        # Log first few raw packets for debugging
        self._packet_debug_count += 1
        if self._packet_debug_count <= 5:
            logger.debug(
                "Raw UDP packet: len=%d, first_bytes=%s",
                len(data), data[:4].hex() if len(data) >= 4 else "short",
            )
        if len(data) < 16:
            return
        # RTP v2: top 2 bits 10 (rest varies); voice payload type (byte 1 & 0x7F) is 0x78.
        if (data[0] >> 6) != 2 or (data[1] & 0x7F) != 0x78:
            if self._packet_debug_count <= 5:
                logger.debug("Skipped non-RTP: byte0=0x%02x byte1=0x%02x", data[0], data[1])
            return
        first_byte = data[0]
        _, _, seq, _timestamp, ssrc = struct.unpack_from(">BBHII", data, 0)
        if ssrc == self._bot_ssrc:
            return
        if ssrc in self._dropped_ssrcs:  # another bot's audio: never decrypted, buffered or decoded
            self._bot_audio_dropped += 1
            return
        # Calculate dynamic RTP header size (RFC 9335 / rtpsize mode)
        cc = first_byte & 0x0F  # CSRC count
        has_extension = bool(first_byte & 0x10)  # extension bit
        has_padding = bool(first_byte & 0x20)  # padding bit (RFC 3550 §5.1)
        header_size = 12 + (4 * cc) + (4 if has_extension else 0)
        if len(data) < header_size + 4:  # need at least header + nonce
            return
        # Read extension length from preamble (for skipping after decrypt)
        ext_data_len = 0
        if has_extension:
            ext_preamble_offset = 12 + (4 * cc)
            ext_words = struct.unpack_from(">H", data, ext_preamble_offset + 2)[0]
            ext_data_len = ext_words * 4
        if self._packet_debug_count <= 10:
            with self._lock:
                known_user = self._ssrc_to_user.get(ssrc, "unknown")
            logger.debug(
                "RTP packet: ssrc=%d, seq=%d, user=%s, hdr=%d, ext_data=%d",
                ssrc, seq, known_user, header_size, ext_data_len,
            )
        # Speaker decided once on arrival, before any decrypt/decode (the roster may change
        # meanwhile). SPEAKING may never be resent after a rejoin, hence the sole-member inference
        # (the fork's C3 rule; never stored as a mapping). Inference may have just proven this SSRC
        # is a bot's: bot audio is dropped here, never decrypted, held or decoded.
        with self._lock:
            user_id = self._ssrc_to_user.get(ssrc, 0) or self._infer_user_for_ssrc(ssrc)
            bot_owned = ssrc in self._dropped_ssrcs
        if bot_owned:
            self._bot_audio_dropped += 1
            return
        header = bytes(data[:header_size])
        payload_with_nonce = data[header_size:]
        # --- NaCl transport decrypt (aead_xchacha20_poly1305_rtpsize) ---
        if len(payload_with_nonce) < 4:
            return
        nonce = bytearray(24)
        nonce[:4] = payload_with_nonce[-4:]
        encrypted = bytes(payload_with_nonce[:-4])
        try:
            import nacl.secret
            box = nacl.secret.Aead(secret_key)
            decrypted = box.decrypt(encrypted, header, bytes(nonce))
            self._nacl_fail_streak = 0
        except Exception as e:
            self._decode_failed += 1
            self._nacl_fail_streak += 1
            # Never go fully dark: after the first 10 warnings, keep emitting
            # one every 250 failures so a deaf session stays diagnosable.
            if self._packet_debug_count <= 10 or self._nacl_fail_streak % 250 == 0:
                logger.warning(
                    "NaCl decrypt failed: %s (hdr=%d, enc=%d, streak=%d)",
                    e, header_size, len(encrypted), self._nacl_fail_streak,
                )
            # A sustained failure streak means the transport key rotated
            # under us (voice reconnect / re-key) — re-read it from the live
            # connection instead of staying deaf on a stale copy.  The
            # refresh resets the streak, so this retries every
            # REKEY_FAILURE_STREAK packets while the failure persists.
            if self._nacl_fail_streak >= self.REKEY_FAILURE_STREAK:
                self.refresh_credentials("decrypt-failure streak")
            return
        # Skip encrypted extension data to get the actual opus payload
        if ext_data_len and len(decrypted) > ext_data_len:
            decrypted = decrypted[ext_data_len:]
        # Strip RTP padding (RFC 3550 §5.1): last payload byte is the count; leaving it corrupts DAVE/Opus.
        if has_padding:
            if not decrypted:
                if self._packet_debug_count <= 10:
                    logger.warning("RTP padding bit set but no payload (ssrc=%d)", ssrc)
                return
            pad_len = decrypted[-1]
            if pad_len == 0 or pad_len > len(decrypted):
                if self._packet_debug_count <= 10:
                    logger.warning(
                        "Invalid RTP padding length %d for payload size %d (ssrc=%d)",
                        pad_len, len(decrypted), ssrc,
                    )
                return
            decrypted = decrypted[:-pad_len]
            if not decrypted:
                return
        # --- DAVE E2EE decrypt ---
        if dave_session:
            if user_id:
                # Resolved — anything held for this SSRC predates this packet:
                # replay it first so the utterance keeps its temporal order.
                self._replay_dave_pending(ssrc, user_id)
                # The session captured for THIS packet, not a fresh read: a
                # refresh between the NaCl and DAVE steps must not split the
                # credential generation.
                plaintext = self._dave_decrypt(ssrc, user_id, decrypted, session=dave_session)
                if plaintext is None:
                    return
                decrypted = plaintext
            elif (
                dave_pver > 0
                and time.monotonic() >= self._dave_passthrough_until
            ):
                # E2EE is actively on (protocol > 0, no passthrough window),
                # so an unmapped SSRC's payload is still ciphertext.  Opus
                # will happily "decode" it (producing shredded audio and
                # poisoning decoder state), so hold the bytes in a bounded
                # ring until SPEAKING maps the SSRC — bounded loss beats
                # corrupt audio, and replaying keeps the utterance's opening.
                # No decoder is created, so a later mapping starts clean.
                # A non-null session alone is NOT this predicate: the session
                # object survives protocol downgrades to 0 and passthrough
                # transitions, where plaintext is legitimate and must fall
                # through to opus below.
                self._hold_dave_payload(ssrc, decrypted, arrived_at=arrived)
                return

        # --- Opus decode -> PCM ---
        self._decode_into_buffer(ssrc, decrypted, arrived_at=arrived, speaker=user_id)

    def _dave_decrypt(self, ssrc: int, user_id: int, payload: bytes,
                      session=None) -> Optional[bytes]:
        """DAVE-decrypt one payload on behalf of a resolved sender.

        Returns the Opus payload to decode, or None when the packet must be
        discarded.  An "Unencrypted" failure is passthrough, not corruption:
        the NaCl-decrypted bytes are already the Opus payload and are used
        as-is.

        ``session`` is the credential generation the caller captured for this
        packet: ``_on_packet`` snapshots one generation per packet, so a refresh
        landing mid-packet must not hand the DAVE step a session from a
        different generation than the transport key.  The replay path omits it
        and gets the current session, which is the intent there.
        """
        if session is None:
            # Replay path: the current session is the intent.  With no session
            # at all the payload is already the Opus payload (the packet path
            # is guarded by `if dave_session:`); stay explicit anyway, since
            # swallowing an AttributeError below would drop the packet with no
            # usable diagnostic.
            session = self._dave_session
            if session is None:
                return payload
        try:
            import davey
            return session.decrypt(
                user_id, davey.MediaType.audio, payload
            )
        except Exception as e:  # health: allow BLE001 -- any decrypt failure drops this one packet and is logged; it must never kill the receive loop
            return self._dave_fallback_payload(ssrc, payload, e)

    def _dave_fallback_payload(self, ssrc: int, payload: bytes, error: Exception) -> bytes | None:
        """The transport (NaCl-decrypted) payload to decode after a failed DAVE decrypt, or None to
        drop the frame.

        davey raises ValueError("Failed to decrypt: <reason>"). Two reasons mean the sender sent
        plain Opus: NoDecryptorForUser (its decryptor is not negotiated yet) and
        UnencryptedWhenPassthroughDisabled (plaintext outside a passthrough window); those fall
        through. Any other failure is dropped, as is a DAVE protocol frame whatever the reason: it
        ends with the 0xFAFA magic marker (dave-protocol protocol.md, "Magic Marker") and is still
        ciphertext, which Opus cannot reject and decodes as full-scale noise.
        """
        if not payload:
            return None
        plain_opus = isinstance(error, ValueError) and any(
            reason in str(error) for reason in self.DAVE_PLAIN_OPUS_REASONS
        )
        use_payload = plain_opus and payload[-2:] != self.DAVE_MAGIC_MARKER
        if use_payload and "Unencrypted" in str(error):
            return payload
        self._dave_fail_count += 1
        n = self._dave_fail_count
        if n <= 5 or n % 200 == 0:
            action = "using transport payload" if use_payload else "dropping frame"
            logger.warning("DAVE decrypt failed for ssrc=%d (n=%d); %s: %r", ssrc, n, action, error)
        return payload if use_payload else None

    def _hold_dave_payload(self, ssrc: int, payload: bytes, *, arrived_at: Optional[float] = None) -> None:
        """Hold a post-NaCl payload from an as-yet unattributable SSRC, stamped with its arrival."""
        evicted = 0
        held_at = time.monotonic() if arrived_at is None else arrived_at
        with self._lock:
            pending = self._dave_pending.get(ssrc)
            if pending is None:
                pending = deque(maxlen=self.DAVE_PENDING_MAX_FRAMES)
                self._dave_pending[ssrc] = pending
            if len(pending) == pending.maxlen:
                # The ring was full, so appending discards the oldest frame.
                # Count it: a held frame the ring drops must never read as a zero.
                self._dave_unmapped_dropped += 1
                evicted = self._dave_unmapped_dropped
            pending.append((held_at, payload, self._dave_generation()))
        if evicted and (evicted == 1 or evicted % 50 == 0):
            logger.info(
                "DAVE active with unresolved sender: hold ring full, "
                "evicting oldest frames (ssrc=%d evicted=%d)", ssrc, evicted,
            )

    def _replay_dave_pending(self, ssrc: int, user_id: int) -> None:
        """Decode payloads held while this SSRC was unresolved, in order.

        A held frame keeps its ARRIVAL time, so the ready cut can drop it here even though it is
        released after ``t_ready``: the sender was heard before the tone, whatever the ring's timing.
        It also keeps the DAVE generation it was captured under, so a frame whose ratchet has
        since been replaced is dropped (and counted) rather than fed to a decrypt that can only
        fail.
        """
        with self._lock:
            pending = self._dave_pending.pop(ssrc, None)
            ready_at = self._ready_at
            current = self._dave_generation()
            # A held frame named nobody on arrival (that is why it was held). Only SPEAKING
            # attributes it; a packet-time inference never claims audio that predates it.
            mapped = self._ssrc_to_user.get(ssrc) == user_id
        if not pending:
            return
        logger.info(
            "Replaying held voice payloads after SSRC resolution (ssrc=%d frames=%d)",
            ssrc, len(pending),
        )
        for held_at, payload, generation in pending:
            if ready_at is not None and held_at <= ready_at:
                self._pre_ready_dropped += 1
                continue
            if (self._generation_ratchet_live(generation)
                    and not self._same_generation(generation, current)):
                # An MLS commit re-keyed the group between the hold and this replay.  The binary
                # ops that do it (welcome/commit, 28-30) are handled inside discord.py's
                # ``received_binary_message`` and never reach the ws hook, so the first JSON op
                # afterwards is the only announcement — frames replayed in that gap cannot be
                # authenticated.  Counting them here is what keeps them out of the silent,
                # per-frame failure path ``_dave_decrypt`` would otherwise take.
                self._dave_unmapped_dropped += 1
                continue
            plaintext = self._dave_decrypt(ssrc, user_id, payload)
            if plaintext is None:
                # Still ciphertext: the ring replayed this frame before DAVE settled (a deaf-window
                # frame, held at pver>0 with no ready session), so it leaves the ring without ever
                # reaching the ready cut.  Count it — a held frame the ring loses must not read as
                # a zero in both counters.
                self._dave_unmapped_dropped += 1
                continue
            self._decode_into_buffer(ssrc, plaintext, arrived_at=held_at, speaker=user_id if mapped else 0)

    def _decode_into_buffer(self, ssrc: int, payload: bytes, *, arrived_at: Optional[float] = None,
                            speaker: int = 0):
        """Opus-decode one payload and append the PCM to the SSRC buffer.

        ``arrived_at`` is when the packet reached the socket; the ready cut compares that, not the
        moment this decode ran (a ring replay can decode long after arrival). ``speaker`` is the
        packet's arrival-time speaker decision, folded into the buffer's record
        (``note_packet_speaker``).
        """
        arrived = time.monotonic() if arrived_at is None else arrived_at
        try:
            if ssrc not in self._decoders:
                import discord
                # ty's isolated env lacks the SDK; discord/__init__ imports .opus.
                self._decoders[ssrc] = discord.opus.Decoder()  # ty: ignore[missing-attribute]
            pcm = self._decoders[ssrc].decode(payload)
            self._decode_ok += 1
            with self._lock:
                note_packet_speaker(self, ssrc, speaker)
                self._buffers[ssrc].extend(pcm)
                self._last_packet_time[ssrc] = time.monotonic()
                self._arrivals[ssrc].append((arrived, len(pcm)))
        except Exception as e:  # health: allow BLE001 -- any Opus/decoder failure drops this frame and resets the decoder; it must never kill the receive loop
            with self._lock:
                self._decoders.pop(ssrc, None)
            logger.debug("Opus decode error for SSRC %s; reset decoder: %s", ssrc, e)

    # --- Silence detection ---

    @classmethod
    def _pcm_speech_activity(cls, pcm_data: bytes) -> tuple[bool, dict]:
        """Classify structurally valid PCM using sustained frame energy.

        This is not language/transcript filtering.  It rejects only segments
        that contain too little acoustic activity to be speech, which prevents
        OpenAI/Whisper from inventing text for Discord's join-time Opus comfort
        frames while preserving the first real utterance regardless of order.

        "Sustained" means contiguous: the gate requires
        MIN_ACTIVE_SPEECH_DURATION of *uninterrupted* active frames.  The
        streak resets on every inactive frame, so scattered pops totalling
        the same active time never pass.
        """
        bytes_per_frame = int(
            cls.SAMPLE_RATE * cls.CHANNELS * 2 * cls.PCM_FRAME_DURATION
        )
        active_frames = 0
        contiguous_active_frames = 0
        max_contiguous_active_frames = 0
        total_frames = 0
        peak = 0
        sum_squares = 0
        sample_count = 0

        for offset in range(0, len(pcm_data), bytes_per_frame):
            frame = pcm_data[offset:offset + bytes_per_frame]
            # Ignore an odd trailing byte rather than treating malformed PCM
            # as activity. pcm_to_wav uses the same signed 16-bit LE shape.
            frame = frame[:len(frame) - (len(frame) % 2)]
            if not frame:
                continue
            frame_sum_squares = 0
            frame_samples = 0
            for (sample,) in struct.iter_unpack("<h", frame):
                magnitude = abs(sample)
                peak = max(peak, magnitude)
                square = sample * sample
                frame_sum_squares += square
                sum_squares += square
                frame_samples += 1
                sample_count += 1
            total_frames += 1
            frame_rms = math.sqrt(frame_sum_squares / frame_samples)
            if frame_rms >= cls.ACTIVE_FRAME_RMS:
                active_frames += 1
                contiguous_active_frames += 1
                max_contiguous_active_frames = max(
                    max_contiguous_active_frames, contiguous_active_frames
                )
            else:
                contiguous_active_frames = 0

        required_active_frames = math.ceil(
            cls.MIN_ACTIVE_SPEECH_DURATION / cls.PCM_FRAME_DURATION
        )
        total_rms = (
            math.sqrt(sum_squares / sample_count) if sample_count else 0.0
        )
        stats = {
            "duration_ms": round(total_frames * cls.PCM_FRAME_DURATION * 1000),
            "active_ms": round(active_frames * cls.PCM_FRAME_DURATION * 1000),
            "rms": round(total_rms),
            "peak": peak,
        }
        return max_contiguous_active_frames >= required_active_frames, stats

    def _infer_user_for_ssrc(self, ssrc: int) -> int:
        """Infer the speaker of ONE packet from an unmapped SSRC (call under ``_lock``): after a bot
        rejoin Discord may not resend SPEAKING. Infer only when exactly ONE other member is in the
        channel, bots counted, and it is allowlisted; any second member (another bot, or a person
        not on the allowlist) makes the SSRC ambiguous. When the channel exposes ``voice_states``
        (every connected user) it must name that same sole member too: a participant the member
        cache omits is still a possible source. With no user allowlist (a role-only seat) the sole
        member must not be a bot, and the listen loop's role check decides. A sole member that is a
        bot has its SSRC dropped instead. Accepted (plan review M1): with the operator AND another
        bot present, a stream whose SPEAKING event was missed is not inferred, so the operator can go
        unheard on it; guessing would risk attributing the bot's audio to the operator.

        The result is never stored as an SSRC mapping: it holds for the packet it was decided for,
        and a buffer is attributed by it only when every packet in it named the same user
        (``note_packet_speaker``), so a later roster change cannot reuse a stale guess."""
        try:
            channel = self._vc.channel
            if not channel:
                return 0
            bot_id = self._vc.user.id if self._vc.user else 0
            others = [m for m in channel.members if m.id != bot_id]
            if len(others) != 1:
                return 0
            sole = others[0]
            states = getattr(channel, "voice_states", None)
            if states is not None and [int(uid) for uid in states if int(uid) != bot_id] != [sole.id]:
                return 0
            if self._is_bot_user(sole.id):
                self._note_ssrc_owner_locked(ssrc, sole.id)
                return 0
            allowed = self._allowed_user_ids
            if allowed and str(sole.id) not in allowed:
                return 0
            return sole.id
        except (AttributeError, TypeError, ValueError, RuntimeError):  # no channel yet, or a roster mid-update
            pass
        return 0

    def check_silence(self) -> list:
        """Return list of (user_id, pcm_bytes) for completed utterances."""
        now = time.monotonic()
        ready: list[tuple[int, bytes]] = []
        expired_frames = 0
        expired_ssrcs = 0
        with self._lock:
            # Forget held payloads whose SSRC went quiet without ever being
            # attributed — otherwise a phantom SSRC holds its ring until stop().
            # Count them: TTL expiry is the ordinary loss when SPEAKING never
            # arrives at all, so a zero counter must not read as "nothing lost".
            for pending_ssrc, pending in list(self._dave_pending.items()):
                if not pending or now - pending[-1][0] >= self.DAVE_PENDING_TTL:
                    self._dave_pending.pop(pending_ssrc, None)
                    expired_frames += len(pending)
                    # An empty ring yielded no frame, so the log must not name
                    # it as an SSRC whose audio was dropped.
                    if pending:
                        expired_ssrcs += 1
            self._dave_unmapped_dropped += expired_frames

            ssrc_user_map = dict(self._ssrc_to_user)
            ssrc_list = list(self._buffers.keys())
            for ssrc in ssrc_list:
                # Everything that arrived before the join's tone goes, before the segment is judged:
                # the cut is by arrival time, and a hold-ring replay can land here after `t_ready`.
                self._cut_pre_ready_locked(ssrc)
                last_time = self._last_packet_time.get(ssrc, now)
                silence_duration = now - last_time
                buf = self._buffers[ssrc]
                # 48kHz, 16-bit, stereo = 192000 bytes/sec
                buf_duration = len(buf) / (self.SAMPLE_RATE * self.CHANNELS * 2)
                if silence_duration >= self.SILENCE_THRESHOLD and buf_duration >= self.MIN_SPEECH_DURATION:
                    # Detach the segment here, classify it after the lock is
                    # released: the gate is O(samples) pure Python, and holding
                    # _lock through it stalls the event loop and the packet
                    # thread for hundreds of ms on a long segment.
                    # SPEAKING mapping, else the speaker every packet in the buffer named.
                    captured = self._capture_speaker.pop(ssrc, 0)
                    ready.append((ssrc, bytes(buf), ssrc_user_map.get(ssrc) or captured))
                    self._buffers[ssrc] = bytearray()
                    self._last_packet_time.pop(ssrc, None)
                    self._arrivals.pop(ssrc, None)
                elif silence_duration >= self.SILENCE_THRESHOLD * 2:
                    # Stale buffer with no valid user — discard
                    self._buffers.pop(ssrc, None)
                    self._last_packet_time.pop(ssrc, None)
                    self._arrivals.pop(ssrc, None)
                    self._capture_speaker.pop(ssrc, None)
                elif buf_duration >= self.MAX_UNMAPPED_SECONDS and not ssrc_user_map.get(ssrc):
                    # A sender that never pauses and that nobody claims (no packet-time speaker
                    # every frame agreed on): drop what it buffered rather than grow without bound.
                    if not self._capture_speaker.get(ssrc):
                        self._buffers.pop(ssrc, None)
                        self._last_packet_time.pop(ssrc, None)
                        # Its arrival stamps go with its bytes: they are a prefix of THAT buffer,
                        # and a leftover prefix would cut the speech that follows it.
                        self._arrivals.pop(ssrc, None)
                        self._capture_speaker.pop(ssrc, None)
        if expired_frames:
            logger.info(
                "Held voice payloads expired without resolution (frames=%d ssrcs=%d)",
                expired_frames, expired_ssrcs,
            )

        completed = []
        for _ssrc, pcm_data, user_id in ready:
            has_speech, stats = self._pcm_speech_activity(pcm_data)
            if not has_speech:
                logger.info(
                    "Discarded non-speech PCM segment "
                    "(duration_ms=%d active_ms=%d rms=%d peak=%d)",
                    stats["duration_ms"],
                    stats["active_ms"],
                    stats["rms"],
                    stats["peak"],
                )
                # No ``_arrivals`` pop here: the detached segment's stamps went with it above,
                # and anything appended since belongs to frames still in the buffer.
                continue
            # The speaker was decided when the segment was detached (SPEAKING, else the
            # packet-time speaker every frame named); nothing is inferred at drain time.
            if user_id:
                completed.append((user_id, pcm_data))
        return completed

    def drain_pending(self) -> list:
        """Return and clear ALL buffered PCM per user (realtime streaming).

        Unlike :meth:`check_silence` (which waits for an utterance to end),
        this hands audio over continuously — the realtime backend does its
        own server-side VAD, so the energy gate does not apply, but the join's
        ready cut does. Buffers for SSRCs with no user mapping yet are
        kept (SPEAKING event may still arrive) but capped to the last ~2 s
        so an unmappable source can't grow without bound.
        """
        out = []
        max_unmapped = 2 * self.SAMPLE_RATE * self.CHANNELS * 2
        with self._lock:
            for ssrc in list(self._buffers.keys()):
                self._cut_pre_ready_locked(ssrc)
                buf = self._buffers[ssrc]
                if not buf:
                    continue
                # SPEAKING mapping, else the speaker every packet in the buffer named.
                user_id = self._ssrc_to_user.get(ssrc) or self._capture_speaker.get(ssrc, 0)
                if user_id:
                    out.append((user_id, bytes(buf)))
                    self._buffers[ssrc] = bytearray()
                    self._arrivals.pop(ssrc, None)
                    self._capture_speaker.pop(ssrc, None)
                elif len(buf) > max_unmapped:
                    cut = len(buf) - max_unmapped
                    del buf[:cut]
                    # Keep the arrival deque a byte-exact prefix of what is left.
                    arrivals = self._arrivals.get(ssrc)
                    while arrivals and cut > 0:
                        stamp, nbytes = arrivals[0]
                        if nbytes <= cut:
                            arrivals.popleft()
                            cut -= nbytes
                        else:
                            arrivals[0] = (stamp, nbytes - cut)
                            cut = 0
        return out

    def flush_pending(self) -> list:
        """Return buffered utterances that have not yet reached silence."""
        ready: list[tuple[int, bytes]] = []
        with self._lock:
            for ssrc, buf in list(self._buffers.items()):
                # The leave path flushes too, so the ready cut has to apply here as well.
                self._cut_pre_ready_locked(ssrc)
                buf = self._buffers.get(ssrc) or bytearray()
                # 48kHz, 16-bit, stereo = 192000 bytes/sec
                buf_duration = len(buf) / (self.SAMPLE_RATE * self.CHANNELS * 2)
                if buf_duration >= self.MIN_SPEECH_DURATION:
                    # SPEAKING mapping, else the speaker every packet in the buffer named.
                    user_id = self._ssrc_to_user.get(ssrc) or self._capture_speaker.get(ssrc, 0)
                    ready.append((ssrc, bytes(buf), user_id))
                self._buffers.pop(ssrc, None)
                self._last_packet_time.pop(ssrc, None)
                self._arrivals.pop(ssrc, None)
                self._capture_speaker.pop(ssrc, None)

        # Same acoustic gate as the silence-flush path, also outside the lock: a
        # leave-time flush must not carry comfort noise/join artifacts to STT,
        # and must not stall the receiver while it decides.
        completed = []
        for _ssrc, pcm_data, user_id in ready:
            has_speech, stats = self._pcm_speech_activity(pcm_data)
            if not has_speech:
                logger.info(
                    "Discarded non-speech PCM segment "
                    "(duration_ms=%d active_ms=%d rms=%d peak=%d)",
                    stats["duration_ms"],
                    stats["active_ms"],
                    stats["rms"],
                    stats["peak"],
                )
                continue
            if user_id:
                completed.append((user_id, pcm_data))
        return completed

    def discard_pending(self) -> None:
        """Drop buffered PCM and held DAVE payloads that no poll or flush has emitted yet."""
        # One critical section: held payloads are captured speech too, and after a text-binding
        # move a replay through ``_replay_dave_pending`` that landed between the two clears would
        # push them into the fresh buffer and transcribe the old conversation into the new one
        # (#130311).  ``_on_packet`` resolves an SSRC and replays under this same lock, so it
        # cannot observe a cleared buffer with the ring still populated.
        with self._lock:
            self._buffers.clear()
            self._last_packet_time.clear()
            self._arrivals.clear()
            self._capture_speaker.clear()
            self._drop_held_voice_payloads_locked("text-binding move")

    # --- PCM -> WAV conversion (for Whisper STT) ---

    @staticmethod
    def pcm_to_wav(pcm_data: bytes, output_path: str, src_rate: int = 48000, src_channels: int = 2):
        """Convert raw PCM to 16kHz mono WAV via ffmpeg into *output_path* (not stdout: ffmpeg
        can't seek a pipe, so piped WAV carries placeholder RIFF sizes strict readers misreport)."""
        from hermes_cli._subprocess_compat import windows_hide_flags
        subprocess.run(
            [
                resolve_ffmpeg_executable(), "-y", "-loglevel", "error", "-f", "s16le",
                "-ar", str(src_rate), "-ac", str(src_channels), "-i", "pipe:0", "-ar", "16000",
                "-ac", "1", output_path,
            ],
            input=pcm_data,
            check=True,
            timeout=10,
            # Capture stderr so a failure's CalledProcessError carries ffmpeg's real message.
            stderr=subprocess.PIPE,
            creationflags=windows_hide_flags(),
        )

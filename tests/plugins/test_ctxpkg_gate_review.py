"""Fixes from the gate review of the context store (verdicts/gate.md, review of 1ce73f9).

I-1  A window with no user row is stored too. The rows of such a window (the rest of a turn whose opening is
     protected or was stored earlier) are a leading episode; they no longer go to the built-in summary and
     into no entry. The property is the reviewer's: 200 generated transcripts (its generator, ``c1/gen.py``,
     seed 20261206, ported row for row in ``ctxpkg_gate_support.py``), every unit that leaves the prompt is
     in exactly one stored entry and comes back through ``recall``: ``test_ctxpkg_gate_generated_a.py`` to
     ``_d.py``. Two shapes are named tests here: the six-row transcript k=77, and one user row followed by
     60 tool rounds.
I-2  A failing ``offload`` event write costs the event and nothing else: the entry keeps its index row and
     its full-text row, so it is still found by ``context_search`` and still swept.
I-3  A seat on ``ctxpkg.view: structured`` gets the compressed list of the base commit 31eb74209e8, row for
     row, over 40 varied transcripts for Falcor's and Spark's settings (the summariser's prompts too):
     ``test_ctxpkg_gate_seat_falcor_a.py``, ``_b.py`` and ``test_ctxpkg_gate_seat_spark_a.py``, ``_b.py``.
     Under ``view: off`` the ids of a reference line come from the rows as the prune left them, at most
     ``MAX_IDS`` (24) a line, so a block does not grow with the size of a tool result.
Note ``ctxpkg.expire_days`` is a number from 1 to 3650; anything else is 30 with a WARNING.

No test here calls a model or an embedding server.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import time
from contextlib import closing

import pytest

from agent.model_metadata import estimate_messages_tokens_rough
from plugins.context_engine.ctxpkg import compaction as compaction_module
from plugins.context_engine.ctxpkg import episodes as episodes_module
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import sweep as sweep_module
from plugins.context_engine.ctxpkg.store import EpisodeStore
from agent.redact import redact_derived_text
from plugins.context_engine.ctxpkg import CtxpkgEngine
from tests.plugins.ctxpkg_gate_support import SEED, _events, _off_engine, _row_text, run_generated, spec
from tests.plugins.test_ctxpkg_final_review import DAY, SEATS, SESSION, _engine, _seat_engine, home


# ── I-1: the two named shapes ────────────────────────────────────────────────────────────────────────────

def test_the_six_row_transcript_with_no_user_row_in_its_window_is_stored(home):
    """k=77: a system row, head 1, tool calls before any user row and no user row after them. Its rows 1, 2
    and 3 were summarised by the built-in path and stored nowhere."""
    made = spec(SEED, 77)
    assert (len(made["rows"]), made["system"], made["head"], made["shape"]) == (6, True, 1, "tools_first")
    assert not [row for row in made["rows"] if row["role"] == "user"]

    result = run_generated(home, 77)

    assert result["ok"], result
    assert result["left"] >= 3 and result["entries"] >= 1, f"nothing left the prompt: {result}"
    assert result["fallback"] == 0, "the built-in summary ran"


def _long_turn(two_users):
    """The reviewer's ``long1.py``: one user row, then 60 tool rounds of about 9,800 chars each."""
    rows = [{"role": "system", "content": "sys"}, {"role": "user", "content": "do the whole job ZQU0"}]
    for n in range(1, 61):
        rows.append({"role": "assistant", "content": f"step {n} ZQA{n:03d}", "tool_calls": [
            {"id": f"call_{n:03d}", "type": "function",
             "function": {"name": "terminal", "arguments": json.dumps({"command": f"make ZQC{n:03d}"})}}]})
        rows.append({"role": "tool", "tool_call_id": f"call_{n:03d}",
                     "content": f"ZQR{n:03d} line\n" * 700 + f"ZQR{n:03d} END"})
    if two_users:
        rows += [{"role": "user", "content": "now finish ZQU99"}, {"role": "assistant", "content": "ok ZQA999"}]
    return rows


@pytest.mark.parametrize("two_users", [False, True], ids=["one user row", "a second user row in the tail"])
def test_one_user_row_and_sixty_tool_rounds_are_in_the_prompt_or_in_one_entry(home, two_users):
    session = "20261206_100000_abcd1234"
    engine = _off_engine(home.config, session, 100_000, 20, 3)
    rows = _long_turn(two_users)

    out = engine.compress([dict(row) for row in rows], current_tokens=estimate_messages_tokens_rough(rows))

    prompt = "\n".join(_row_text(row) for row in out)
    files = sorted(EpisodeStore.for_session(session).root.glob("ep-*.md"))
    bodies = [path.read_text(encoding="utf-8") for path in files]
    lost, twice = [], []
    for n in range(1, 61):
        for tag in (f"ZQA{n:03d}", f"ZQC{n:03d}", f"ZQR{n:03d} END"):
            if tag in prompt:
                continue
            holders = sum(tag in body for body in bodies)
            if holders == 0:
                lost.append(tag)
            elif holders > 1:
                twice.append(tag)
    # Upstream's reply-turn anchor (#29824, bounded by #131412) keeps the whole active turn in the tail when,
    # with its older tool results pruned to one-line stubs (each full result an entry), it fits the soft
    # ceiling: then no row leaves, the bulk does. Either way the prompt must shrink and units must leave it.
    assert estimate_messages_tokens_rough(out) < estimate_messages_tokens_rough(rows) // 2, "the compaction cut nothing"
    assert any(f"ZQR{n:03d} END" not in prompt for n in range(1, 61)), "no unit left the prompt"
    assert not lost, f"{len(lost)} units are in neither the prompt nor an entry: {lost[:6]}"
    assert not twice, f"{len(twice)} units are in more than one entry: {twice[:6]}"
    assert files, "no entry was written"
    assert _events(home.base, session).get("native_fallback", 0) == 0, "the built-in summary ran as the net"
    assert "## Summary" not in prompt


# ── I-2: a failing event write costs the event, never the entry's rows ───────────────────────────────────

def test_a_failing_offload_event_write_keeps_the_entry_searchable_and_swept(home):
    now = time.time()
    engine = _engine()
    store = engine.store
    store.write_episode("user: the first orchard note\nassistant: noted\n", turn_first=1, turn_last=1,
                        created_at=now - DAY)
    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        connection.execute("CREATE TRIGGER events_fail BEFORE INSERT ON events"
                           " BEGIN SELECT RAISE(ABORT, 'the events table is failing'); END")
        connection.commit()
        events_before = connection.execute("SELECT count(*) FROM events").fetchone()[0]

    ref = store.write_episode("user: where is the quincewharf ledger\nassistant: in the east shed\n",
                              turn_first=2, turn_last=2, created_at=now - DAY)

    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        assert connection.execute("SELECT count(*) FROM events").fetchone()[0] == events_before
        row = connection.execute("SELECT id, expires_at FROM entries WHERE ref=?", (ref,)).fetchone()
        assert row is not None, "the failing event write took the entry's index row with it"
        assert connection.execute("SELECT count(*) FROM entries_fts WHERE rowid=?", (row[0],)).fetchone()[0] == 1
    found = json.loads(engine.handle_tool_call("context_search", {"query": "quincewharf"}))
    assert [hit["ref"].split("/")[-1] for hit in found["results"]] == [ref], found
    # a recall whose own event cannot be written still extends the life and shows it
    assert "expires" in json.loads(engine.handle_tool_call("recall", {"ref": ref}))["life"]
    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        assert connection.execute("SELECT recalls FROM entries WHERE ref=?", (ref,)).fetchone()[0] == 1
    # still swept: with the events table failing, an expired entry's file and rows go all the same
    outcome = sweep_module.sweep(home.base, now=now + 400 * DAY)
    assert outcome["status"] == "ok" and outcome["removed"] == 2, outcome
    assert not list(store.root.glob("ep-*.md")), "an expired file was left for ever"
    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        assert connection.execute("SELECT count(*) FROM entries").fetchone()[0] == 0


def test_the_offload_event_is_still_written_when_nothing_fails(home):
    engine = _engine()
    ref = engine.store.write_episode("user: the plain note\nassistant: noted\n", turn_first=1, turn_last=1)
    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        rows = connection.execute("SELECT action, detail FROM events").fetchall()
    assert len(rows) == 1 and rows[0][0] == "offload" and json.loads(rows[0][1])["ref"] == ref


# ── I-3 under view: off: a reference block does not grow with a tool result ──────────────────────────────

def _block_of(out):
    return next(row["content"] for row in out if str(row.get("content", "")).startswith("[ctxpkg references "))


def _id_rows(result_chars):
    """Twenty-four turns whose tool results are *result_chars* long and full of ids (a path and a sha a line)."""
    rows = [{"role": "system", "content": "You are a test driver. Be brief."}]
    for t in range(1, 25):
        body = "".join(f"/srv/data/t{t:02d}/file_{i:04d}.log {hashlib.sha1(f'{t}-{i}'.encode()).hexdigest()}\n"
                       for i in range(result_chars // 70 + 1))[:result_chars]
        rows += [{"role": "user", "content": f"T{t:02d}: list the files of step {t}"},
                 {"role": "assistant", "content": f"T{t:02d}: listing", "tool_calls": [
                     {"id": f"c{t}", "type": "function",
                      "function": {"name": "terminal", "arguments": json.dumps({"command": f"ls /srv/data/t{t:02d}"})}}]},
                 {"role": "tool", "tool_call_id": f"c{t}", "content": body},
                 {"role": "assistant", "content": f"T{t:02d}: listed"}]
    return rows


def test_under_view_off_a_reference_line_does_not_grow_with_the_size_of_a_tool_result(home):
    """The ids of a line come from the rows as the prune left them (what the base printed), at most
    ``MAX_IDS`` a line: a turn whose result is 240,000 chars of paths and shas gets the line a turn with a
    20,000-char result gets. (A larger result moves the tail cut, and a turn over ``max_episode_chars`` is
    stored in parts with a line each; so the lines are compared turn by turn.) A result short enough for
    the prune to leave it whole (4,000 chars) gives its line up to ``MAX_IDS`` ids, as it did."""
    assert episodes_module.MAX_IDS == 24
    turns: dict[int, dict[str, list[str]]] = {}
    for number, chars in enumerate((20_000, 60_000, 240_000)):
        engine = _off_engine(home.config, f"20261208_{100000 + number}_{number:08x}", 500_000, 20, 3)
        out = engine.compress(_id_rows(chars), current_tokens=210_000)
        lines = [line for line in _block_of(out).splitlines() if line.startswith("ep-")]
        assert len(lines) >= 8
        assert max(len(line.split(" · ids: ")[1].split(", ")) for line in lines) <= 2, \
            "a line carries ids out of a tool result's body"
        assert max(len(line) for line in lines) <= 120, max(lines, key=len)
        turns[chars] = {}
        for line in lines:
            turns[chars].setdefault(line.split(" · ")[1], []).append(re.sub(r"^ep-[0-9]+|[0-9]+k chars", "", line))
        # the stored file holds the result whole all the same (through the host's redaction)
        store = EpisodeStore.for_session(engine._session_id)
        assert sum(len(store.read(line.split(" ", 1)[0]) or "") for line in lines) >= chars * 0.9 * (len(turns[chars]) - 1)

    for chars in (60_000, 240_000):
        shared = [turn for turn in turns[chars] if turn in turns[20_000] and turn != "turns 0-0"]
        assert len(shared) >= 6
        for turn in shared:
            small, large = turns[20_000][turn], turns[chars][turn]
            # a part of a turn with no call in it has no id; the tail cut may divide a turn differently
            assert len(small) == 1 and len(large) <= 3, (turn, large)
            assert max(map(len, large)) <= len(re.sub(r"ids: none", f"ids: /srv/data/t{int(turn.split('-')[1]) + 1:02d}",
                                                      small[0])), (turn, small, large)

    engine = _off_engine(home.config, "20261208_100009_00000009", 500_000, 20, 3)
    lines = [line for line in _block_of(engine.compress(_id_rows(4_000), current_tokens=210_000)).splitlines()
             if line.startswith("ep-")]
    assert max(len(line.split(" · ids: ")[1].split(", ")) for line in lines) == episodes_module.MAX_IDS


def test_a_structured_seat_keeps_the_rows_its_compaction_drops_in_the_first_episodes_file(home):
    """A structured seat's block is the base's: no line for the rows before the first user row, and a head
    cut inside a tool group. Those rows left the prompt and were in no episode; they are now in front of the
    first episode's file, where ``recall`` finds them, and change no ref and no line."""
    home.config.update(SEATS["falcor"])
    engine, _agent = _seat_engine(SEATS["falcor"], CtxpkgEngine, session=SESSION)
    calls = [{"id": f"t1c{n}", "type": "function",
              "function": {"name": "terminal", "arguments": json.dumps({"command": f"make part-{n}"})}} for n in (0, 1)]
    rows = [{"role": "system", "content": "You are a test driver. Be brief."},
            {"role": "user", "content": "T01: build both parts"},
            {"role": "assistant", "content": "T01: building", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "t1c0", "content": "".join(f"part zero line {n:04d}\n" for n in range(600))},
            {"role": "tool", "tool_call_id": "t1c1", "content": "".join(f"part one line {n:04d}\n" for n in range(600))},
            {"role": "assistant", "content": "T01 answer: both parts are built, see the two logs"}]
    for t in range(2, 32):
        rows += [{"role": "user", "content": f"T{t:02d}: run step {t}"},
                 {"role": "assistant", "content": f"T{t:02d} answer: step {t} is done"}]

    out = engine.compress([dict(row) for row in rows], current_tokens=350_000)

    lines = [line for line in _block_of(out).splitlines() if line.startswith("ep-")]
    assert lines[0].startswith("ep-0001 · turns 1-1 "), f"the block opens with a line the base did not print: {lines[0]}"
    prompt = "\n".join(_row_text(row) for row in out)
    first = json.loads(engine.handle_tool_call("recall", {"ref": "ep-0001"}))
    stored = first["text"] + "".join(
        json.loads(engine.handle_tool_call("recall", {"ref": "ep-0001", "part": part}))["text"]
        for part in range(2, first["parts"] + 1))
    for row in rows[4:6]:                                   # the head is the system row and three more
        assert row["content"] not in prompt, "the fixture does not exercise it: the row is still in the prompt"
        assert redact_derived_text(row["content"]) in stored, f"lost: {row['content'][:40]!r} is in no entry"
    assert stored.index("part one line 0000") < stored.index("T01 answer") < stored.index("T02: run step 2")
    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        assert connection.execute("SELECT count(*) FROM entries WHERE kind='tool'").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM entries").fetchone()[0] == len(lines)


# ── note: ctxpkg.expire_days is 1 to 3650 ────────────────────────────────────────────────────────────────

OUT_OF_RANGE = [0.5, 1e-9, 0.999, 3650.5, 3651, 1e9, 1e300, 1e308, 10 ** 400, float("nan"), float("inf"), "30", [30], {}]


@pytest.mark.parametrize("value", OUT_OF_RANGE, ids=[repr(value)[:12] for value in OUT_OF_RANGE])
def test_expire_days_outside_1_to_3650_is_30_with_a_warning(home, value, caplog):
    home.base.mkdir()
    now = 1_800_000_000.0
    home.config["ctxpkg"] = {"expire_days": value, "warm_turns": 3}
    with caplog.at_level(logging.WARNING, logger=index_module.logger.name):
        settings = compaction_module.load_settings()
        assert settings.expire_days == 30 and settings.warm_turns == 3, "the other ctxpkg settings were lost"
        assert index_module.expire_days_value(value) == 30.0
        assert index_module.add_entry(home.base, lineage=SESSION, ref="ep-0001", text="the orchard note",
                                      created_at=now, expire_days=value) is not None
    with closing(sqlite3.connect(str(home.base / "index.db"))) as connection:
        assert connection.execute("SELECT expires_at FROM entries").fetchone()[0] == now + 30 * DAY
    warnings = [record for record in caplog.records if "expire_days" in record.getMessage()]
    assert len(warnings) >= 3 and all(record.levelno == logging.WARNING for record in warnings)
    assert all(len(record.getMessage()) < 400 for record in warnings), "the warning echoes a 400-digit number"


@pytest.mark.parametrize("value", [1, 1.5, 7, 30, 365, 3650, 3650.0])
def test_expire_days_from_1_to_3650_is_taken_without_a_warning(home, value, caplog):
    home.config["ctxpkg"] = {"expire_days": value}
    with caplog.at_level(logging.WARNING, logger=index_module.logger.name):
        assert compaction_module.load_settings().expire_days == value
        assert index_module.expire_days_value(value) == float(value)
    assert not [record for record in caplog.records if "expire_days" in record.getMessage()]

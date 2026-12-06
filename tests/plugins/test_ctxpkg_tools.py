"""The three ``ctxpkg`` tools: ``context_search``, ``recall`` and ``context_mark`` (context store, step 7).

Everything goes through ``get_tool_schemas`` and ``handle_tool_call``, as the host does. The clock is the
engine's ``store_clock``; no embedding model is configured, so every search here is keyword-only and no HTTP
call is made.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest

import hermes_cli.config as config_module
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg import sweep as sweep_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

MINE = "20260101_000000_aaaaaaaa"
OTHER = "20251220_000000_bbbbbbbb"
DAY = 86_400.0
T0 = 1_800_000_000.0
REASON = "superseded by the corrected run in ep-0009"


def day(number: float) -> float:
    return T0 + number * DAY


def date(number: float) -> str:
    return datetime.fromtimestamp(day(number), tz=UTC).strftime("%Y-%m-%d")


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """An engine in lineage MINE over a throwaway home, its clock at day 0."""
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    built = CtxpkgEngine(model="")
    built._session_id = MINE
    built.store_clock = lambda: day(0)
    return built


def _at(engine, number):
    engine.store_clock = lambda: day(number)


def _store(lineage):
    return EpisodeStore.for_session(lineage, None)


def _write(lineage, body, summary="", created_day=0.0, ids=()):
    return _store(lineage).write_episode(body, turn_first=1, turn_last=1, summary=summary, ids=list(ids),
                                         created_at=day(created_day))


def _call(engine, name, **args):
    return json.loads(engine.handle_tool_call(name, args))


def _query(tmp_path, sql, params=()):
    with closing(sqlite3.connect(f"file:{tmp_path / 'ctxpkg' / 'index.db'}?mode=ro", uri=True)) as connection:
        return connection.execute(sql, params).fetchall()


def _expiry(tmp_path, lineage, ref):
    (value,), = _query(tmp_path, "SELECT expires_at FROM entries WHERE lineage=? AND ref=?", (lineage, ref))
    return value


def _events(tmp_path):
    return _query(tmp_path, "SELECT action, session_id, reason FROM events ORDER BY id")


# ── the surface ──────────────────────────────────────────────────────────────

def test_exactly_three_schemas(engine):
    schemas = engine.get_tool_schemas()

    assert [schema["name"] for schema in schemas] == ["context_search", "recall", "context_mark"]
    by_name = {schema["name"]: schema["parameters"] for schema in schemas}
    assert by_name["context_search"]["required"] == ["query"]
    assert set(by_name["context_search"]["properties"]) == {"query", "limit"}
    assert by_name["context_search"]["properties"]["limit"]["maximum"] == 10
    assert by_name["recall"]["required"] == ["ref"]
    assert set(by_name["recall"]["properties"]) == {"ref", "part"}
    assert by_name["context_mark"]["required"] == ["ref", "level"]
    assert set(by_name["context_mark"]["properties"]) == {"ref", "level", "reason", "skill"}
    assert by_name["context_mark"]["properties"]["level"]["enum"] == ["flag", "permanent", "normal"]
    assert all(schema["description"] and schema["parameters"]["type"] == "object" for schema in schemas)
    # each call hands out fresh dicts: a host that edits one does not edit the engine's
    schemas[0]["name"] = "changed"
    assert engine.get_tool_schemas()[0]["name"] == "context_search"
    assert _call(engine, "context_delete", ref="ep-0001") == {"error": "Unknown context engine tool: context_delete"}


# ── context_search ───────────────────────────────────────────────────────────

def test_a_search_returns_at_most_limit_rows_and_no_entry_text(engine, tmp_path):
    for number in range(12):
        _write(MINE if number % 2 else OTHER, f"the quokka report number {number} SECRETBODY{number}",
               summary=f"quokka summary {number} " + "s" * 400)

    answer = _call(engine, "context_search", query="quokka")

    assert answer["mode"] == "keyword"
    assert len(answer["results"]) == 5, "the default limit is 5"
    assert len(_call(engine, "context_search", query="quokka", limit=3)["results"]) == 3
    assert len(_call(engine, "context_search", query="quokka", limit=50)["results"]) == 10, "the maximum is 10"
    assert len(_call(engine, "context_search", query="quokka", limit=0)["results"]) == 1
    assert len(_call(engine, "context_search", query="quokka", limit="many")["results"]) == 5
    row = answer["results"][0]
    assert set(row) == {"ref", "date", "kind", "life", "summary"}
    lineage, _, ref = row["ref"].partition("/")
    assert lineage in (MINE, OTHER) and ref.startswith("ep-")
    assert (row["date"], row["kind"], row["life"]) == (date(0), "turn", f"expires {date(30)}")
    assert len(row["summary"]) <= 200 and row["summary"].startswith("quokka summary")
    assert "SECRETBODY" not in json.dumps(answer)
    assert _call(engine, "context_search", query="nosuchword") == {"mode": "keyword", "results": []}
    assert "error" in _call(engine, "context_search", query="   ")
    assert "error" in _call(engine, "context_search")
    # a search is not a use: no event, no life moved
    assert _events(tmp_path) == []


def test_a_search_row_shows_the_life_and_hides_the_expired(engine, tmp_path):
    flagged = _write(MINE, "the quokka flagged one")
    permanent = _write(MINE, "the quokka permanent one")
    expired = _write(MINE, "the quokka expired one", created_day=-31)
    _call(engine, "context_mark", ref=flagged, level="flag")
    _call(engine, "context_mark", ref=permanent, level="permanent")

    rows = {row["ref"]: row for row in _call(engine, "context_search", query="quokka", limit=10)["results"]}

    assert set(rows) == {f"{MINE}/{flagged}", f"{MINE}/{permanent}"}, f"{expired} is expired and must not show"
    assert rows[f"{MINE}/{flagged}"]["life"] == f"flagged, expires {date(90)}"
    assert rows[f"{MINE}/{permanent}"]["life"] == "permanent"


# ── recall ───────────────────────────────────────────────────────────────────

def test_a_recall_by_a_seat_wide_ref_from_another_lineage_returns_the_text_and_moves_its_expiry(engine, tmp_path):
    ref = _write(OTHER, "the body kept in another lineage", summary="elsewhere")
    found = _call(engine, "context_search", query="another lineage")["results"][0]["ref"]
    assert found == f"{OTHER}/{ref}"
    _at(engine, 20)

    answer = _call(engine, "recall", ref=found)

    assert answer["text"] == "the body kept in another lineage"
    assert (answer["ref"], answer["part"], answer["parts"]) == (found, 1, 1)
    assert answer["life"] == f"expires {date(50)}"
    assert "skill" not in answer
    assert _expiry(tmp_path, OTHER, ref) == day(50)
    assert _events(tmp_path) == [("recall", MINE, None)]
    # the current session's own lineage was not written to
    assert not (tmp_path / "ctxpkg" / MINE).exists()


def test_a_recall_by_a_bare_ref_is_this_sessions_and_a_second_one_extends_longer(engine, tmp_path):
    ref = _write(MINE, "mine")
    _write(OTHER, "theirs")
    _at(engine, 20)

    first = _call(engine, "recall", ref=ref)
    _at(engine, 21)
    second = _call(engine, "recall", ref=ref)

    assert (first["text"], first["ref"], first["life"]) == ("mine", ref, f"expires {date(50)}")
    assert second["life"] == f"expires {date(111)}"
    assert _expiry(tmp_path, MINE, ref) == day(111)
    assert _expiry(tmp_path, OTHER, ref) == day(30), "a bare ref reached another lineage"
    assert _store(MINE).last_use(ref) is not None, "the recall no longer keeps the ref warm"


def test_recall_parts_work_for_a_seat_wide_ref(engine):
    body = "\n".join(f"line {number} " + "x" * 90 for number in range(600))
    ref = _write(OTHER, body)

    first = _call(engine, "recall", ref=f"{OTHER}/{ref}")
    parts = [first["text"]] + [_call(engine, "recall", ref=f"{OTHER}/{ref}", part=number)["text"]
                               for number in range(2, first["parts"] + 1)]

    assert first["parts"] > 1 and all(len(part) <= 24_000 for part in parts)
    assert "".join(parts) == body
    over = _call(engine, "recall", ref=f"{OTHER}/{ref}", part=first["parts"] + 1)
    assert "error" in over and "text" not in over
    assert "error" in _call(engine, "recall", ref=f"{OTHER}/{ref}", part=0)


def test_a_bad_ref_is_refused_before_any_path_is_built(engine, tmp_path, monkeypatch):
    _write(MINE, "inside the store")
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "ep-0001.md").write_text("SENTINEL-OUTSIDE-THE-STORE")
    (tmp_path / "ctxpkg" / "ep-0001.md").write_text("SENTINEL-BESIDE-THE-LINEAGES")
    opened: list[str] = []
    real_path_open, real_os_open = Path.open, os.open

    def path_open(self, *args, **kwargs):
        opened.append(str(self))
        return real_path_open(self, *args, **kwargs)

    def os_open(path, *args, **kwargs):
        opened.append(str(path))
        return real_os_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", path_open)
    monkeypatch.setattr(os, "open", os_open)

    bad_refs = ("../x/ep-0001", "../ep-0001", "./ep-0001", "/ep-0001", "x/../ep-0001", "a/b/ep-0001",
                f"{MINE}/ep-12", f"{MINE}/ep-0001.md", f"{MINE}//ep-0001", f"{MINE}/ep-0001/", "..", "",
                f"{MINE}/../x/ep-0001", "~/ep-0001", "x\x00/ep-0001", "ep-\u0660\u0660\u0660\u0661")
    for bad in bad_refs:
        for answer in (_call(engine, "recall", ref=bad), _call(engine, "context_mark", ref=bad, level="flag")):
            assert set(answer) == {"error"}, f"{bad!r} was not refused: {answer}"
            assert "SENTINEL" not in json.dumps(answer)
    for not_text in (None, 7, ["ep-0001"], {"ref": "ep-0001"}):
        assert "error" in json.loads(engine.handle_tool_call("recall", {"ref": not_text}))

    assert opened == [], f"a refused ref opened a path: {opened}"
    assert _events(tmp_path) == []


def test_a_lineage_that_is_a_link_out_of_the_store_is_refused(engine, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "ep-0001.md").write_text("SENTINEL-OUTSIDE")
    _write(MINE, "inside")
    (tmp_path / "ctxpkg" / "linked").symlink_to(outside, target_is_directory=True)
    index_module.add_entry(tmp_path / "ctxpkg", lineage="linked", ref="ep-0001", text="planted", created_at=day(0))

    answer = _call(engine, "recall", ref="linked/ep-0001")

    assert "error" in answer and "SENTINEL" not in json.dumps(answer)
    assert _events(tmp_path) == []


def test_an_expired_entry_gets_the_expired_answer_before_and_after_the_sweep(engine, tmp_path):
    ref = _write(OTHER, "a body that must not come back")
    mine = _write(MINE, "my own old body")
    _at(engine, 31)

    for name in (f"{OTHER}/{ref}", mine):
        answer = _call(engine, "recall", ref=name)
        assert answer == {"error": f"{name} expired on {date(30)}"}
        assert _call(engine, "context_mark", ref=name, level="permanent") == {
            "error": f"{name} expired on {date(30)}"}
    assert _expiry(tmp_path, OTHER, ref) == day(30) and _events(tmp_path) == []

    assert sweep_module.sweep(tmp_path / "ctxpkg", now=day(31), keep_lineage=MINE)["removed"] == 2
    for name in (f"{OTHER}/{ref}", mine):
        assert _call(engine, "recall", ref=name) == {"error": f"{name} expired on {date(30)}"}
    # a ref that never existed is unknown, not expired
    unknown = _call(engine, "recall", ref=f"{OTHER}/ep-0042")
    assert unknown["error"] == f"unknown episode ref {OTHER}/ep-0042"
    assert "unknown episode ref ep-0042" in _call(engine, "recall", ref="ep-0042")["error"]


def test_an_episode_the_index_does_not_know_is_still_recalled(engine, tmp_path):
    store = _store(MINE)
    ref = _write(MINE, "indexed body")
    (store.root / "ep-0007.md").write_text("a body from before the index existed")
    (tmp_path / "ctxpkg" / OTHER).mkdir()
    (tmp_path / "ctxpkg" / OTHER / "ep-0001.md").write_text("another old body")

    assert _call(engine, "recall", ref="ep-0007") == {
        "ref": "ep-0007", "part": 1, "parts": 1, "text": "a body from before the index existed"}
    assert _call(engine, "recall", ref=f"{OTHER}/ep-0001")["text"] == "another old body"
    # and a broken index never costs a recall
    (tmp_path / "ctxpkg" / "index.db").write_bytes(b"this is not a sqlite database\n" * 200)
    assert _call(engine, "recall", ref=ref) == {"ref": ref, "part": 1, "parts": 1, "text": "indexed body"}
    assert "error" in _call(engine, "context_mark", ref=ref, level="flag")
    assert _call(engine, "context_search", query="indexed") == {"mode": "keyword", "results": []}


# ── context_mark ─────────────────────────────────────────────────────────────

def test_mark_flag_returns_an_expiry_90_days_out_and_permanent_returns_none(engine, tmp_path):
    ref = _write(MINE, "worth keeping")
    other = _write(OTHER, "worth keeping for good")
    _at(engine, 5)

    flagged = _call(engine, "context_mark", ref=ref, level="flag")
    permanent = _call(engine, "context_mark", ref=f"{OTHER}/{other}", level="permanent")

    assert flagged == {
        "ref": ref, "level": "flag",
        "old": {"life": f"expires {date(30)}", "expires_at": day(30)},
        "new": {"life": f"flagged, expires {date(95)}", "expires_at": day(95)},
    }
    assert flagged["new"]["expires_at"] - day(5) == 90 * DAY
    assert permanent == {
        "ref": f"{OTHER}/{other}", "level": "permanent",
        "old": {"life": f"expires {date(30)}", "expires_at": day(30)},
        "new": {"life": "permanent", "expires_at": None},
    }
    assert _expiry(tmp_path, OTHER, other) is None
    assert _events(tmp_path) == [("flag", MINE, None), ("permanent", MINE, None)]
    assert _call(engine, "recall", ref=f"{OTHER}/{other}")["life"] == "permanent"


@pytest.mark.parametrize("reason", [None, "", "too short", " " * 30, 12345])
def test_mark_to_normal_without_a_reason_returns_an_error_and_changes_nothing(engine, tmp_path, reason):
    ref = _write(MINE, "flagged then doubted")
    _call(engine, "context_mark", ref=ref, level="flag")
    before, events = _expiry(tmp_path, MINE, ref), _events(tmp_path)
    _at(engine, 40)
    args = {"ref": ref, "level": "normal"}
    if reason is not None:
        args["reason"] = reason

    answer = json.loads(engine.handle_tool_call("context_mark", args))

    assert set(answer) == {"error"} and "reason" in answer["error"]
    assert _expiry(tmp_path, MINE, ref) == before == day(90)
    assert _events(tmp_path) == events


def test_mark_to_normal_with_a_reason_restarts_the_clock_and_stores_the_reason(engine, tmp_path):
    ref = _write(MINE, "flagged then superseded")
    kept = _write(MINE, "kept for good, then doubted")
    _call(engine, "context_mark", ref=ref, level="flag")
    _call(engine, "context_mark", ref=kept, level="permanent")
    _at(engine, 40)

    assert "error" in _call(engine, "context_mark", ref=kept, level="flag"), "leaving permanent needs a reason"
    answer = _call(engine, "context_mark", ref=ref, level="normal", reason=REASON)
    lowered = _call(engine, "context_mark", ref=kept, level="flag", reason=REASON)

    assert answer["old"] == {"life": f"flagged, expires {date(90)}", "expires_at": day(90)}
    assert answer["new"] == {"life": f"expires {date(70)}", "expires_at": day(70)}
    assert lowered["new"] == {"life": f"flagged, expires {date(130)}", "expires_at": day(130)}
    assert _events(tmp_path)[-2:] == [("degrade", MINE, REASON), ("degrade", MINE, REASON)]
    assert _query(tmp_path, "SELECT count(*) FROM events WHERE action='degrade' AND reason IS NULL") == [(0,)]


def test_mark_with_a_skill_shows_the_pointer_in_a_later_search_and_recall(engine):
    ref = _write(MINE, "the quokka procedure, now a skill")

    marked = _call(engine, "context_mark", ref=ref, level="permanent", skill="x")

    assert marked["new"] == {"life": "permanent", "expires_at": None, "skill": "x"}
    assert "skill" not in marked["old"]
    (row,) = _call(engine, "context_search", query="quokka")["results"]
    assert row["skill"] == "x" and row["life"] == "permanent"
    assert _call(engine, "recall", ref=ref)["skill"] == "x"
    assert "error" in _call(engine, "context_mark", ref=ref, level="permanent", skill="../../etc/passwd")


def test_mark_refuses_what_it_does_not_understand(engine, tmp_path):
    ref = _write(MINE, "a body")

    assert "error" in _call(engine, "context_mark", ref=ref)
    assert "error" in _call(engine, "context_mark", ref=ref, level="delete")
    assert "error" in _call(engine, "context_mark", level="flag")
    assert _call(engine, "context_mark", ref="ep-0042", level="flag") == {"error": "unknown episode ref ep-0042"}
    assert _events(tmp_path) == []

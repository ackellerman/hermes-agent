"""What the gate-review tests share: the reviewer's transcript generator and its coverage check (I-1), and
the side-by-side run of a structured seat against the plugin at 31eb74209e8 (I-3).

The two properties are heavy (200 and 160 compactions), and the test runner is parallel per file, so each is
spread over several small test files that call ``check_generated`` and ``check_seat``.

No test here calls a model or an embedding server.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
from contextlib import closing
from pathlib import Path


import agent.context_compressor as compressor_module
from agent import auxiliary_client
from agent.model_metadata import estimate_messages_tokens_rough
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg.store import EpisodeStore
from tests.plugins.test_ctxpkg_final_review import (
    SEATS,
    TOKEN,
    _base_engine_class,
    _llm,
    _plain,
    _seat_engine,
    home,
)

SEED = 20261206
GATE_FIXTURE = Path(__file__).parent / "fixtures" / "ctxpkg_base_31eb74209e8_gate.json"


# ── I-1: the reviewer's generator (gate-review/c1/gen.py), the same draws in the same order ─────────────────

FILL = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "
MARK = re.compile(r"zq(\d{3})r(\d{3})([a-z]\d?[ame]|[a-z][ame])")


def _mk(k, i, tag):
    return f"zq{k:03d}r{i:03d}{tag}"


def _filler(n):
    return (FILL * (n // len(FILL) + 1))[:n]


def _marked(k, i, tag, size):
    """Start marker, filler, middle marker, filler, end marker (two markers for a short text)."""
    a, m, e = _mk(k, i, tag + "a"), _mk(k, i, tag + "m"), _mk(k, i, tag + "e")
    if size < 80:
        return f"{a} {e}"
    half = max(1, (size - 60) // 2)
    return f"{a} {_filler(half)} {m} {_filler(half)} {e}"


def _result_size(rng):
    r = rng.random()
    if r < 0.3:
        return rng.randint(0, 40)
    if r < 0.55:
        return rng.randint(300, 2500)
    if r < 0.85:
        return rng.randint(4000, 14000)
    return rng.randint(20000, 60000)


def spec(seed, k):
    """Transcript *k* of *seed*: a system row or none, head 0-6, tail 1-20, trigger 1.5k-30k tokens, three
    opening shapes, 1-5 parallel calls, tool results of 0 to 60,000 chars, multimodal user rows."""
    rng = random.Random(f"{seed}-{k}")
    system = rng.random() < 0.6
    head = rng.randint(0, 6)
    last_n = rng.choice([1, 2, 3, 4, 6, 10, 20])
    thresh = rng.choice([1500, 4000, 10000, 30000])
    nturns = rng.choice([0, 1, 2, 3, 4, 6, 8, 12, 16, 24]) if rng.random() < 0.9 else rng.randint(25, 40)
    rows: list[dict] = []
    cid = [0]

    def tool_round():
        calls = rng.choice([1, 1, 1, 2, 3, 5]) if rng.random() < 0.85 else 1
        i = len(rows)
        content = None
        if rng.random() < 0.6:
            content = _marked(k, i, "t", rng.randint(0, 600))
        made = []
        for j in range(calls):
            cid[0] += 1
            a, e = _mk(k, i, f"c{j}a"), _mk(k, i, f"c{j}e")
            arg = '{"command": "echo ' + f"{a} {_filler(rng.randint(0, 200))} {e}" + '"}'
            made.append({"id": f"call_{k:03d}_{cid[0]:04d}", "type": "function", "function": {
                "name": rng.choice(["terminal", "read_file", "search_files"]), "arguments": arg}})
        rows.append({"role": "assistant", "content": content, "tool_calls": made})
        for call in made:
            rows.append({"role": "tool", "tool_call_id": call["id"],
                         "content": _marked(k, len(rows), "x", _result_size(rng))})

    def assistant_text():
        rows.append({"role": "assistant", "content": _marked(k, len(rows), "f", rng.randint(0, 800))})

    def user():
        i = len(rows)
        text = _marked(k, i, "u", rng.choice([20, 100, 400, 3000]))
        if rng.random() < 0.2:
            rows.append({"role": "user", "content": [
                {"type": "text", "text": _marked(k, i, "u", 60)},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "text", "text": _marked(k, i, "w", 60)}]})
        else:
            rows.append({"role": "user", "content": text})

    shape = rng.choice(["user_first", "user_first", "user_first", "assistant_first", "tools_first"])
    if shape == "assistant_first":
        assistant_text()
    elif shape == "tools_first":
        for _ in range(rng.randint(1, 3)):
            tool_round()
        if rng.random() < 0.7:
            assistant_text()
    for t in range(nturns):
        if not (t == 0 and shape != "user_first" and rng.random() < 0.3):
            user()
        for _ in range(rng.choice([0, 1, 1, 1, 2, 3])):
            tool_round()
        if rng.random() < 0.9:
            assistant_text()
    return {"k": k, "system": system, "head": head, "last_n": last_n, "thresh": thresh, "shape": shape,
            "nturns": nturns, "rows": rows}


def _row_text(row):
    content = row.get("content")
    text = content if isinstance(content, str) else json.dumps(content) if content is not None else ""
    return text + json.dumps(row.get("tool_calls") or "")


def _events(base, session):
    if not (base / "index.db").exists():
        return {}
    with closing(sqlite3.connect(str(base / "index.db"))) as connection:
        return dict(connection.execute(
            "SELECT action, count(*) FROM events WHERE session_id=? GROUP BY action", (session,)).fetchall())


def _off_engine(config, session, thresh, last_n, head):
    """An interactive ``view: off`` engine built by the host's own functions (as the reviewer's probe did)."""
    config.clear()
    config.update({"context": {"engine": "ctxpkg"}, "ctxpkg": {"view": "off"},
                   "compression": {"enabled": True, "threshold": 0.8, "threshold_tokens": thresh,
                                   "protect_last_n": last_n, "protect_first_n": head}})
    engine, _agent = _seat_engine(config, CtxpkgEngine, session=session)
    return engine


def _markers_recalled(engine, ref):
    """The markers the ``recall`` tool returns for *ref*, every part read; None when it answers an error."""
    text, part, parts = "", 1, 1
    while part <= parts:
        answer = json.loads(engine.handle_tool_call("recall", {"ref": ref, "part": part}))
        if "error" in answer:
            return None
        parts = int(answer.get("parts", 1))
        text += answer["text"]
        part += 1
    return {found.group(0) for found in MARK.finditer(text)}


def run_generated(env, k):
    """Transcript *k* through one compaction. A unit is one row's content or one call's arguments, known by
    its marker words. It is in the prompt when all its markers are in the returned list; otherwise exactly
    one entry of the session must hold them all, and ``recall`` must return them."""
    made = spec(SEED, k)
    session = f"20261206_{100000 + k}_{k:08x}"
    engine = _off_engine(env.config, session, made["thresh"], made["last_n"], made["head"])
    rows = [dict(row) for row in made["rows"]]
    if made["system"]:
        rows.insert(0, {"role": "system", "content": "You are a test driver. Be brief."})
    units: dict[tuple[int, str], set[str]] = {}
    for row in rows:
        for found in MARK.finditer(_row_text(row)):
            tag = found.group(3)
            units.setdefault((int(found.group(2)), tag[:-1] if tag[0] == "c" else "content"), set()).add(found.group(0))
    out = engine.compress([dict(row) for row in rows], current_tokens=estimate_messages_tokens_rough(rows))
    in_prompt = {found.group(0) for row in out for found in MARK.finditer(_row_text(row))}
    root = EpisodeStore.for_session(session).root
    entries = {path.stem: {found.group(0) for found in MARK.finditer(path.read_text(encoding="utf-8"))}
               for path in sorted(root.glob("ep-*.md"))} if root.exists() else {}
    recalled: dict[str, set[str] | None] = {}
    uncovered, twice, not_recalled, left = [], [], [], 0
    for (index, group), markers in sorted(units.items()):
        if markers <= in_prompt:
            continue
        left += 1
        holders = [ref for ref, held in entries.items() if markers <= held]
        if not holders:
            uncovered.append(f"r{index}:{group}")
            continue
        if len(holders) > 1:
            twice.append(f"r{index}:{group}:{holders}")
        for ref in holders:
            if ref not in recalled:
                recalled[ref] = _markers_recalled(engine, ref)
            if recalled[ref] is None or not markers <= recalled[ref]:
                not_recalled.append(f"r{index}:{group}@{ref}")
    events = _events(env.base, session)
    return {"k": k, "rows": len(rows), "out": len(out), "entries": len(entries), "left": left,
            "uncovered": uncovered, "twice": twice, "not_recalled": not_recalled,
            "fallback": events.get("native_fallback", 0), "offload": events.get("offload", 0),
            "ok": not (uncovered or twice or not_recalled)}


PER_CHUNK = 25


def check_generated(env, first):
    """Transcripts *first* to *first* + 24 of seed 20261206: none failing, no built-in summary as the net."""
    results = [run_generated(env, k) for k in range(first, first + PER_CHUNK)]

    bad = [{key: value for key, value in result.items() if value not in ([], 0)} for result in results
           if not result["ok"]]
    assert not bad, f"{len(bad)} of {len(results)} transcripts have a unit in no entry, in two, or not recalled: {bad[:3]}"
    assert sum(result["left"] for result in results) > 300, "the chunk does not exercise the compaction"
    fell = [result["k"] for result in results if result["fallback"]]
    assert not fell, f"the built-in summary ran as the net for transcripts {fell}"
    assert all(result["offload"] == result["entries"] for result in results)
    return results


# ── I-3: a structured seat against the plugin at the base commit ─────────────────────────────────────────

SIZES = [2600, 9000, 26000, 60000, 4200, 15000]
TOPICS = ["orchard", "ledger", "harbour", "quarry", "lantern"]


def _log(tag, chars):
    line = f"{tag} build log line for /srv/app/{tag}/out.log at 0123456789abcdef0123456789abcdef01234567\n"
    return (line * (chars // len(line) + 1))[:chars]


def _seat_turn(t, calls=1, user=True, secret=False, rounds=1, wide=False):
    """Turn *t*: a user row, *rounds* tool rounds of *calls* parallel calls, a final answer."""
    topic = TOPICS[t % len(TOPICS)]
    key = f" Use credential {TOKEN} if needed." if secret else ""
    rows = [{"role": "user", "content": f"T{t:02d}: please look at the {topic} problem, marker zorblat{t:02d}.{key}"}] \
        if user else []
    for r in range(rounds):
        made = []
        for c in range(calls):
            args = {"command": f"make check-{topic} --id {t:02d}-{r}-{c}" + (f" --token {TOKEN}" if secret else "")} \
                if (t + c) % 2 else {"path": f"/srv/app/{topic}_{t:02d}_{r}_{c}.log"}
            made.append({"id": f"call_{t:03d}_{r}_{c}", "type": "function", "function": {
                "name": "terminal" if (t + c) % 2 else "read_file", "arguments": json.dumps(args)}})
        text = f"On it. {topic} step {t}.{r}. " + (_log(f"T{t:02d}n{r}", 3000) if wide else "")
        rows.append({"role": "assistant", "content": text, "tool_calls": made})
        for c, call in enumerate(made):
            body = _log(f"T{t:02d}r{r}c{c}", SIZES[(t + r + c) % len(SIZES)])
            if secret:
                body += f"\nLEAK {TOKEN} END-LEAK"
            rows.append({"role": "tool", "tool_call_id": call["id"], "content": body})
    rows.append({"role": "assistant", "content": f"T{t:02d} done: {topic} looks fine, finding zorblat{t:02d}-ok."})
    return rows


def seat_transcript(n):
    """``(rows, more rows for a second compaction or None, level, summariser fails)`` of transcript *n* of 40.

    Varied on purpose over what the two plugins could do differently: with and without a system row; a head
    that ends inside a tool group; tool calls before the first user row; an opening assistant row; parallel
    calls; one turn of 30 rounds (a split episode); one user row and 60 rounds (no user row in the window);
    key-shaped text in user rows, arguments and results; a summariser that fails (the mechanical lines);
    a second compaction on top of the first (the ref numbers go on).
    """
    turns = 24 + (n * 7) % 40
    rows = [] if n % 7 == 0 else [{"role": "system", "content": "You are a test driver. Be brief."}]
    shape = n % 8
    if shape == 1:
        rows += _seat_turn(0, user=False)
    elif shape == 2:
        rows.append({"role": "assistant", "content": "T00: I am ready, tell me the first step."})
    elif shape == 5:
        rows += _seat_turn(1, rounds=60)
        turns = 0 if n % 16 == 5 else 6
    elif shape == 6:
        rows += [{"role": "user", "content": "T00: say hello"}, {"role": "assistant", "content": "T00: hello"}]
    for t in range(2 if shape == 5 else 1, turns + 1):
        rows += _seat_turn(t, calls=3 if shape == 3 else 1, secret=n % 3 == 0 and t % 4 == 1,
                           rounds=30 if (shape == 4 and t == 5) else 1, wide=shape == 4 and t == 5)
    more = None
    if n % 2 == 0:
        more = [row for t in range(turns + 1, turns + 21) for row in _seat_turn(t, secret=n % 3 == 0 and t % 4 == 1)]
    return rows, more, (150_000, 250_000, 350_000, 500_000)[n % 4], n % 4 == 0


def _seat_run(cls, seat, n, tmp_path, monkeypatch):
    """Transcript *n* through an engine of class *cls* built for *seat*: the compressed list of each
    compaction and every prompt the summariser was sent, without what differs from run to run."""
    rows, more, level, fails = seat_transcript(n)
    prompts: list[str] = []

    def llm(**kwargs):
        prompts.append(kwargs["messages"][0]["content"])
        if fails and "one-line summaries" in prompts[-1]:
            raise TimeoutError("the summariser timed out")
        return _llm(**kwargs)

    monkeypatch.setattr(auxiliary_client, "call_llm", llm)
    monkeypatch.setattr(compressor_module, "call_llm", llm)
    engine, _agent = _seat_engine(SEATS[seat], cls, session=f"20261207_{100000 + n}_{n:08x}")
    rows = [dict(row) for row in rows]
    engine.on_turn_complete(rows)
    lists = [engine.compress(rows, current_tokens=level)]
    if more is not None:
        again = lists[0] + [dict(row) for row in more]
        engine.on_turn_complete(again)
        lists.append(engine.compress(again, current_tokens=level))
    plain = [_plain(out, tmp_path) for out in lists]
    sent = _plain([{"role": "user", "content": prompt} for prompt in prompts], tmp_path)
    return {"rows": [len(out) for out in plain],
            "lists": hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).hexdigest(),
            "prompts": hashlib.sha256(json.dumps(sent, sort_keys=True).encode()).hexdigest(),
            "cut": [len(out) < before for out, before in zip(lists, (len(rows), len(lists[0]) + len(more or [])))]}


SEAT_TRANSCRIPTS = 40
SEAT_CHUNKS = 4


def check_seat(home, seat, chunk, monkeypatch):
    """Transcripts ``10 * chunk`` to ``10 * chunk + 9`` for *seat*: every compressed list and every summariser
    prompt equals what the plugin at 31eb74209e8 gives on the same input.

    In a git checkout the base plugin is run here (``_base_engine_class``: ``git show`` of its six files into
    a package under tmp_path) and compared live; its digests are also in ``fixtures/
    ctxpkg_base_31eb74209e8_gate.json``, which is all an archive of the tree has (written from the base
    plugin by this function when ``ctxpkg_base_31eb74209e8_gate.write`` lies beside it; run the seat files
    one at a time for that).
    """
    home.config.update(SEATS[seat])
    numbers = range(chunk * (SEAT_TRANSCRIPTS // SEAT_CHUNKS), (chunk + 1) * (SEAT_TRANSCRIPTS // SEAT_CHUNKS))
    now = {str(n): _seat_run(CtxpkgEngine, seat, n, home.path, monkeypatch) for n in numbers}
    assert sum(any(run["cut"]) for run in now.values()) >= 8, "the transcripts do not exercise the compaction"

    base_class = _base_engine_class(home.path, monkeypatch)
    if base_class is not None:
        live = {str(n): _seat_run(base_class, seat, n, home.path, monkeypatch) for n in numbers}
        if GATE_FIXTURE.with_suffix(".write").exists():
            stored = json.loads(GATE_FIXTURE.read_text(encoding="utf-8")) if GATE_FIXTURE.exists() else {}
            stored.setdefault(seat, {}).update(live)
            GATE_FIXTURE.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        differing = [n for n in now if now[n] != live[n]]
        assert not differing, (f"{len(differing)} of {len(now)} transcripts differ from the base plugin run "
                               f"on the same input: {differing}; first {now[differing[0]]} != {live[differing[0]]}")
    expected = json.loads(GATE_FIXTURE.read_text(encoding="utf-8"))[seat]
    differing = [n for n in now if now[n] != expected[n]]
    assert not differing, f"{len(differing)} of {len(now)} transcripts differ from the stored base digests: {differing}"

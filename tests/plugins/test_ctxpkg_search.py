"""``ctxpkg`` embeddings and hybrid search (context store, step 6).

Every HTTP call here goes to a fake ``/v1/embeddings`` server this file starts on an ephemeral loopback port.
No test names a real model or reaches a real embedding server: with no ``ctxpkg.embed.model`` configured the
client makes no call at all.
"""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

LINEAGE = "20260101_000000_aaaaaaaa"
MODEL = "fake-embed"
DAY = 86_400.0
# The fake's "meaning": a text gets the axis of the first concept one of whose words it holds.
CONCEPTS = (
    (("kitten", "feline", "whiskers", "purring"), (1.0, 0.0, 0.0, 0.0)),
    (("tractor", "harvest", "combine", "plough"), (0.0, 1.0, 0.0, 0.0)),
    (("invoice", "ledger", "billing"), (0.0, 0.0, 1.0, 0.0)),
)
OTHER = (0.0, 0.0, 0.0, 1.0)


def _embed():
    from plugins.context_engine.ctxpkg import embed

    return embed


def _search():
    from plugins.context_engine.ctxpkg import search

    return search


class _Fake:
    """A local ``POST /v1/embeddings`` server; ``requests`` holds every body it was sent."""

    def __init__(self):
        self.requests: list[dict] = []
        self.paths: list[str] = []
        self.dims = 4
        self.too_large_over: int | None = None
        self.delay = 0.0
        self.fail_after: int | None = None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the test output quiet
                return

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                fake.paths.append(self.path)
                fake.requests.append(body)
                if fake.delay:
                    time.sleep(fake.delay)
                texts = body.get("input") or []
                if fake.fail_after is not None and len(fake.requests) > fake.fail_after:
                    return self._send(400, {"error": {"message": "the fake refuses this input"}})
                if fake.too_large_over is not None and any(len(text) > fake.too_large_over for text in texts):
                    return self._send(500, {"error": {"code": 500, "type": "server_error", "message":
                                                      "input is too large to process. increase the physical "
                                                      "batch size"}})
                data = [{"index": number, "embedding": fake.vector(text)} for number, text in enumerate(texts)]
                return self._send(200, {"object": "list", "model": body.get("model"), "data": data})

            def _send(self, status, payload):
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def vector(self, text):
        lowered = text.lower()
        axis = next((axis for words, axis in CONCEPTS if any(word in lowered for word in words)), OTHER)
        return list(axis[: self.dims]) if self.dims <= 4 else list(axis) + [0.0] * (self.dims - 4)

    def texts(self):
        return [text for body in self.requests for text in body.get("input") or []]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    server = _Fake()
    yield server
    server.close()


def _settings(fake, **changes):
    values = {"url": fake.url, "model": MODEL}
    values.update(changes)
    return _embed().EmbedSettings(**values)


def _store(tmp_path, monkeypatch, lineage=LINEAGE):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    return EpisodeStore.for_session(lineage, None)


def _base(tmp_path):
    return tmp_path / "ctxpkg"


def _vectors(tmp_path):
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        return connection.execute("SELECT ref, embed_model, vector FROM entries ORDER BY id").fetchall()


def _refs(answer):
    return [f"{row['lineage']}/{row['ref']}" for row in answer["results"]]


def _three_entries(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    cat = store.write_episode("the kitten slept on the warm keyboard all afternoon", turn_first=1, turn_last=1,
                              summary="a pet story")
    farm = store.write_episode("the tractor broke down before the wheat came in", turn_first=2, turn_last=2,
                               summary="farm trouble")
    money = store.write_episode("the invoice was sent twice to the same customer", turn_first=3, turn_last=3,
                                summary="a billing mistake")
    return store, cat, farm, money


# ── meaning search ───────────────────────────────────────────────────────────

def test_a_query_with_no_shared_word_finds_the_entry_whose_vector_is_nearest(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    _, cat, farm, _money = _three_entries(tmp_path, monkeypatch)
    settings = _settings(fake)
    assert embed.embed_missing(_base(tmp_path), settings)["embedded"] == 3
    assert index_module.match(_base(tmp_path), "feline") == [], "the query shares a word with an entry"

    answer = search.search(_base(tmp_path), "feline", settings=settings)

    assert answer["mode"] == "hybrid"
    assert _refs(answer)[0] == f"{LINEAGE}/{cat}"
    assert _refs(search.search(_base(tmp_path), "plough", settings=settings))[0] == f"{LINEAGE}/{farm}"
    # the wire format the plan names
    assert set(fake.paths) == {"/v1/embeddings"}
    assert all(set(body) == {"model", "input"} and body["model"] == MODEL and len(body["input"]) == 1
               for body in fake.requests)
    assert all("text" not in row and "vector" not in row for row in answer["results"])


def test_with_the_server_down_the_same_call_returns_keyword_results(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    _, cat, _farm, _money = _three_entries(tmp_path, monkeypatch)
    settings = _settings(fake)
    embed.embed_missing(_base(tmp_path), settings)
    assert search.search(_base(tmp_path), "kitten", settings=settings)["mode"] == "hybrid"
    fake.close()

    started = time.monotonic()
    answer = search.search(_base(tmp_path), "kitten", settings=settings)

    assert answer["mode"] == "keyword"
    assert _refs(answer) == [f"{LINEAGE}/{cat}"]
    assert time.monotonic() - started < 3.5
    # meaning alone finds nothing without the server
    assert search.search(_base(tmp_path), "feline", settings=settings) == {"mode": "keyword", "results": []}


def test_a_slow_server_costs_the_query_timeout_and_no_more(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    _, cat, _farm, _money = _three_entries(tmp_path, monkeypatch)
    settings = _settings(fake)
    embed.embed_missing(_base(tmp_path), settings)
    assert embed.QUERY_TIMEOUT_SECONDS == 3.0
    fake.delay = 1.5

    started = time.monotonic()
    answer = search.search(_base(tmp_path), "kitten", settings=settings, timeout=0.3)

    assert time.monotonic() - started < 1.2
    assert answer["mode"] == "keyword" and _refs(answer) == [f"{LINEAGE}/{cat}"]


def test_no_model_configured_means_no_call_at_all(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    _, cat, _farm, _money = _three_entries(tmp_path, monkeypatch)
    off = _settings(fake, model="")

    assert embed.embed_missing(_base(tmp_path), off) == {"status": "off", "embedded": 0}
    answer = search.search(_base(tmp_path), "kitten", settings=off)
    default = search.search(_base(tmp_path), "kitten")

    assert answer["mode"] == default["mode"] == "keyword"
    assert _refs(answer) == _refs(default) == [f"{LINEAGE}/{cat}"]
    assert fake.requests == []
    assert all(vector is None and model is None for _, model, vector in _vectors(tmp_path))


def test_the_settings_default_to_the_plans_url_and_to_no_model(monkeypatch):
    from plugins.context_engine.ctxpkg.compaction import load_settings

    embed = _embed()
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    settings = load_settings().embed
    assert (settings.url, settings.model, settings.enabled) == ("http://127.0.0.1:8083", "", False)
    assert embed.EmbedSettings() == settings

    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"embed": {
        "url": "http://127.0.0.1:9/", "model": "some-model", "max_chars": 1234, "query_prefix": "Query: "}}})
    settings = load_settings().embed
    assert (settings.url, settings.model, settings.query_prefix, settings.enabled) == (
        "http://127.0.0.1:9", "some-model", "Query: ", True)
    assert not hasattr(settings, "max_chars") and embed.MAX_CHARS == 8_000  # a constant, not a setting

    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"embed": {
        "url": "file:///etc/passwd", "model": 7, "max_chars": "many"}}})
    settings = load_settings().embed
    assert (settings.url, settings.model, settings.enabled) == ("http://127.0.0.1:8083", "", False)


# ── what is embedded ─────────────────────────────────────────────────────────

def test_an_entry_is_embedded_from_its_summary_ids_head_and_tail(tmp_path, monkeypatch, fake):
    embed = _embed()
    store = _store(tmp_path, monkeypatch)
    body = "HEAD" + "h" * 2996 + "M" * 5000 + "t" * 996 + "TAIL"
    store.write_episode(body, turn_first=1, turn_last=1, summary="the summary line", ids=["/srv/app.py", "abc1234"])

    assert embed.embed_missing(_base(tmp_path), _settings(fake))["embedded"] == 1

    (sent,) = fake.texts()
    assert sent.startswith("the summary line\n/srv/app.py abc1234\nHEAD")
    assert sent.endswith("TAIL") and "M" not in sent
    assert len(sent) == len("the summary line\n/srv/app.py abc1234\n") + 3000 + 1 + 1000
    # a short text is sent whole, once
    assert embed.entry_text("s", ["i"], "short body", 1000) == "s\ni\nshort body"
    # and the cap is by characters
    assert len(embed.entry_text("s", [], "x" * 9000, 500)) == 500


def test_an_input_too_large_is_retried_with_the_text_halved_until_it_fits(tmp_path, monkeypatch, fake):
    embed = _embed()
    store = _store(tmp_path, monkeypatch)
    store.write_episode("kitten " + "k" * 2993, turn_first=1, turn_last=1)
    fake.too_large_over = 2000

    result = embed.embed_missing(_base(tmp_path), _settings(fake))

    assert (result["embedded"], result["failed"]) == (1, False)
    first, second = fake.texts()
    assert (len(first), len(second)) == (3000, 1500) and first.startswith(second)
    assert _vectors(tmp_path)[0][1] == MODEL and _vectors(tmp_path)[0][2] == struct.pack("<4f", 1, 0, 0, 0)
    # still too large after every halving down to 500 characters: the row is refused, marked, and has no vector
    store.write_episode("tractor " + "t" * 9000, turn_first=2, turn_last=2)
    fake.too_large_over = 300
    fake.requests.clear()
    result = embed.embed_missing(_base(tmp_path), _settings(fake))
    assert (result["embedded"], result["failed"], result["skipped"]) == (0, False, 1)
    assert [len(request["input"][0]) for request in fake.requests] == [4001, 2000, 1000, 500]
    # (no row was embedded in that pass, so the refusal does not count: gate round 2, F-1)
    assert _vectors(tmp_path)[1][1:] == (f"{MODEL}#failed-0", None)
    # a larger window: halved until it fits
    fake.too_large_over = 1000
    fake.requests.clear()
    result = embed.embed_missing(_base(tmp_path), _settings(fake))
    assert (result["embedded"], result["failed"], len(fake.requests)) == (1, False, 3)
    assert _vectors(tmp_path)[1][1] == MODEL


def test_a_vector_of_the_wrong_length_is_rejected(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    store, cat, _farm, _money = _three_entries(tmp_path, monkeypatch)
    settings = _settings(fake)
    embed.embed_missing(_base(tmp_path), settings)
    late = store.write_episode("purring on the sofa", turn_first=4, turn_last=4)
    fake.dims = 3

    result = embed.embed_missing(_base(tmp_path), settings)

    assert (result["embedded"], result["failed"]) == (0, True)
    assert "length" in result["error"]
    assert [(ref, model, None if vector is None else len(vector)) for ref, model, vector in _vectors(tmp_path)][-1] == (
        late, None, None)
    # a query vector of the wrong length is not compared: the answer is keyword-only
    answer = search.search(_base(tmp_path), "kitten", settings=settings)
    assert answer["mode"] == "keyword" and _refs(answer) == [f"{LINEAGE}/{cat}"]
    # and a server answer that is not a vector at all is a failure, never a stored blob
    for bad in ([], ["a", "b"], [float("nan")] * 4, [0.0, 0.0, 0.0, 0.0]):
        monkeypatch.setattr(fake, "vector", lambda text, bad=bad: bad)
        assert embed.embed_missing(_base(tmp_path), settings)["failed"] is True
    assert _vectors(tmp_path)[-1][1:] == (None, None)


def test_vectors_are_stored_normalised_float32(tmp_path, monkeypatch, fake):
    embed = _embed()
    store = _store(tmp_path, monkeypatch)
    store.write_episode("anything at all", turn_first=1, turn_last=1)
    monkeypatch.setattr(fake, "vector", lambda text: [3.0, 0.0, 4.0, 0.0])

    embed.embed_missing(_base(tmp_path), _settings(fake))

    (_, model, vector), = _vectors(tmp_path)
    assert model == MODEL
    assert struct.unpack("<4f", vector) == pytest.approx((0.6, 0.0, 0.8, 0.0))


def test_embed_missing_takes_at_most_twenty_rows_and_passes_over_a_refused_row(tmp_path, monkeypatch, fake):
    embed = _embed()
    store = _store(tmp_path, monkeypatch)
    for number in range(25):
        store.write_episode(f"body number {number}", turn_first=number, turn_last=number)
    settings = _settings(fake)
    assert (embed.MISSING_LIMIT, embed.MISSING_TIMEOUT_SECONDS) == (20, 5.0)

    first = embed.embed_missing(_base(tmp_path), settings)
    assert (first["embedded"], first["failed"], len(fake.requests)) == (20, False, 20)
    fake.fail_after = 22
    second = embed.embed_missing(_base(tmp_path), settings)
    # two more succeed; the server refuses the last three (HTTP 400), each is tried and passed over
    assert (second["embedded"], second["failed"], second["skipped"], len(fake.requests)) == (2, False, 3, 25)
    assert sum(vector is not None for _, _, vector in _vectors(tmp_path)) == 22
    fake.fail_after = None
    assert embed.embed_missing(_base(tmp_path), settings)["embedded"] == 3
    assert embed.embed_missing(_base(tmp_path), settings) == {"status": "ok", "embedded": 0, "failed": False}


def test_a_vector_from_another_model_counts_as_missing_and_expired_rows_are_left(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    store = _store(tmp_path, monkeypatch)
    now = time.time()
    old_model = store.write_episode("kitten one", turn_first=1, turn_last=1)
    expired = store.write_episode("kitten two", turn_first=2, turn_last=2, created_at=now - 31 * DAY)
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        connection.execute("UPDATE entries SET embed_model='older-model', vector=? WHERE ref=?",
                           (struct.pack("<4f", 0, 1, 0, 0), old_model))
        connection.commit()
    settings = _settings(fake)
    # the other model's vector is not used for a search
    assert search.search(_base(tmp_path), "feline", settings=settings)["results"] == []

    assert embed.embed_missing(_base(tmp_path), settings)["embedded"] == 1

    rows = {ref: (model, vector) for ref, model, vector in _vectors(tmp_path)}
    assert rows[old_model] == (MODEL, struct.pack("<4f", 1, 0, 0, 0))
    assert rows[expired] == (None, None)
    assert _refs(search.search(_base(tmp_path), "feline", settings=settings)) == [f"{LINEAGE}/{old_model}"]


# ── ranking ──────────────────────────────────────────────────────────────────

def test_keyword_and_meaning_are_merged_by_rank_and_cut_to_the_limit(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    store = _store(tmp_path, monkeypatch)
    both = store.write_episode("the kitten chased the zebra", turn_first=1, turn_last=1)
    meaning_only = store.write_episode("whiskers twitching in the dark", turn_first=2, turn_last=2)
    keyword_only = store.write_episode("a zebra crossing near the ledger office", turn_first=3, turn_last=3)
    store.write_episode("the combine came back from the harvest", turn_first=4, turn_last=4)
    settings = _settings(fake)
    embed.embed_missing(_base(tmp_path), settings)
    assert (search.RRF_K, search.CANDIDATES) == (60, 30)

    answer = search.search(_base(tmp_path), "feline zebra", settings=settings, limit=10)

    # "feline zebra" matches no entry by keyword (both words are required), so query each side:
    assert answer["mode"] == "hybrid"
    assert set(_refs(answer)) == {f"{LINEAGE}/{both}", f"{LINEAGE}/{meaning_only}"}
    answer = search.search(_base(tmp_path), "zebra kitten", settings=settings, limit=10)
    assert _refs(answer)[0] == f"{LINEAGE}/{both}", "the entry in both lists does not rank first"
    assert f"{LINEAGE}/{meaning_only}" in _refs(answer)
    answer = search.search(_base(tmp_path), "zebra", settings=settings, limit=10)
    assert set(_refs(answer)) == {f"{LINEAGE}/{both}", f"{LINEAGE}/{keyword_only}"}
    assert [row["score"] for row in answer["results"]] == sorted((row["score"] for row in answer["results"]),
                                                                reverse=True)
    assert len(search.search(_base(tmp_path), "zebra kitten", settings=settings, limit=1)["results"]) == 1
    assert len(search.search(_base(tmp_path), "zebra kitten", settings=settings, limit=0)["results"]) == 1


def test_the_cosine_needs_no_numpy(tmp_path, monkeypatch, fake):
    """numpy is not a dependency of the core install: without it the meaning side still ranks."""
    import sys

    from plugins.context_engine.ctxpkg import vectors

    embed, search = _embed(), _search()
    _, cat, _farm, _money = _three_entries(tmp_path, monkeypatch)
    settings = _settings(fake)
    embed.embed_missing(_base(tmp_path), settings)
    monkeypatch.setitem(sys.modules, "numpy", None)  # ``import numpy`` now raises ImportError

    answer = search.search(_base(tmp_path), "feline", settings=settings)

    assert answer["mode"] == "hybrid" and _refs(answer) == [f"{LINEAGE}/{cat}"]
    blobs = [struct.pack("<3f", 1, 0, 0), struct.pack("<3f", 0.6, 0.8, 0), struct.pack("<3f", 0, 0, -1)]
    query = struct.pack("<3f", 0, 1, 0)
    assert vectors.cosines(blobs, query) == vectors.cosines_pure(blobs, query) == pytest.approx([0.0, 0.8, 0.0])
    assert vectors.cosines([], query) == []


def test_an_expired_entry_is_in_neither_list(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    store = _store(tmp_path, monkeypatch)
    ref = store.write_episode("the kitten slept", turn_first=1, turn_last=1)
    settings = _settings(fake)
    embed.embed_missing(_base(tmp_path), settings)
    assert _refs(search.search(_base(tmp_path), "feline", settings=settings)) == [f"{LINEAGE}/{ref}"]

    later = time.time() + 31 * DAY
    assert search.search(_base(tmp_path), "feline", settings=settings, now=later)["results"] == []
    assert search.search(_base(tmp_path), "kitten", settings=settings, now=later)["results"] == []


def test_a_query_prefix_is_sent_with_the_query_only(tmp_path, monkeypatch, fake):
    embed, search = _embed(), _search()
    _three_entries(tmp_path, monkeypatch)
    settings = _settings(fake, query_prefix="Instruct: find the episode\nQuery: ")
    embed.embed_missing(_base(tmp_path), settings)
    assert not any(text.startswith("Instruct:") for text in fake.texts())

    search.search(_base(tmp_path), "feline", settings=settings)

    assert fake.texts()[-1] == "Instruct: find the episode\nQuery: feline"


def test_search_never_raises_and_creates_nothing(tmp_path, fake):
    search = _search()
    base = _base(tmp_path)

    assert search.search(base, "kitten", settings=_settings(fake)) == {"mode": "keyword", "results": []}
    assert not base.exists() and fake.requests == []
    base.mkdir(parents=True)
    (base / "index.db").write_bytes(b"this is not a sqlite database\n" * 200)
    assert search.search(base, "kitten", settings=_settings(fake)) == {"mode": "keyword", "results": []}
    assert search.search(base, "", settings=_settings(fake)) == {"mode": "keyword", "results": []}


# ── the cold pass fills vectors ──────────────────────────────────────────────

def _msg(role, text=None, tool_calls=None, tool_call_id=None):
    message = {"role": role}
    if text is not None:
        message["content"] = text
    if tool_calls:
        message["tool_calls"] = tool_calls
    if tool_call_id is not None:
        message["tool_call_id"] = tool_call_id
    return message


def _transcript(turns):
    rows = [_msg("system", "You are a test driver.")]
    for index in range(1, turns + 1):
        rows.append(_msg("user", f"turn {index}: please run the step {index} check"))
        for round_index in range(2):
            call_id = f"c{index}-{round_index}"
            rows.append(_msg("assistant", None, [{"id": call_id, "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": f"cmd {index} {round_index}"})}}]))
            rows.append(_msg("tool", f"result {index}-{round_index} " + "y" * 300, tool_call_id=call_id))
        rows.append(_msg("assistant", f"answer {index}: done"))
    return rows


def _fake_llm(**kwargs):
    prompt = kwargs["messages"][0]["content"]
    if "one-line summaries" in prompt:
        refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
        text = "\n".join(f"{ref}: did the step and passed" for ref in refs)
    else:
        text = "goal: ship step 6. next: run the tests."
    return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


def _engine(tmp_path, monkeypatch, config):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: config)
    monkeypatch.setattr(auxiliary_client, "call_llm", _fake_llm)
    monkeypatch.setattr(compressor_module, "call_llm", _fake_llm)
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._session_id = LINEAGE
    engine._threshold_tokens = 100_000
    return engine


def test_a_row_inserted_without_a_vector_has_one_after_the_cold_pass(tmp_path, monkeypatch, fake):
    store = _store(tmp_path, monkeypatch, "20251231_000000_bbbbbbbb")
    earlier = store.write_episode("the kitten slept", turn_first=1, turn_last=1)
    assert _vectors(tmp_path) == [(earlier, None, None)]
    engine = _engine(tmp_path, monkeypatch, {"ctxpkg": {"embed": {"url": fake.url, "model": MODEL}}})

    engine.compress(_transcript(10), current_tokens=150_000, force=True)

    rows = _vectors(tmp_path)
    assert len(rows) > 1, "the compaction wrote no episode"
    assert all(model == MODEL and vector is not None and len(vector) == 16 for _, model, vector in rows)
    assert rows[0][2] == struct.pack("<4f", 1, 0, 0, 0)
    assert len(fake.requests) == len(rows)


def test_a_compaction_with_no_model_or_a_dead_server_still_completes(tmp_path, monkeypatch, fake):
    engine = _engine(tmp_path, monkeypatch, {"ctxpkg": {}})
    first = engine.compress(_transcript(10), current_tokens=150_000, force=True)
    assert fake.requests == [] and first

    dead_url = fake.url
    fake.close()
    engine = _engine(tmp_path, monkeypatch, {"ctxpkg": {"embed": {"url": dead_url, "model": MODEL}}})
    engine._session_id = "20260103_000000_cccccccc"
    second = engine.compress(_transcript(10), current_tokens=150_000, force=True)

    assert second and engine.store.refs()
    assert all(vector is None for _, _, vector in _vectors(tmp_path))

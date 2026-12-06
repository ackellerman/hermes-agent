"""The embedding client against the real server's refusals (found rehearsing llama-server, embed-service/RESULT.md).

(a) An input over the model's window is refused in two ways, and both mean "halve and try again":
    qwen3 answers HTTP 400 ``exceed_context_size_error`` ("request (N tokens) exceeds the available context
    size (M tokens)"), a bert-family model HTTP 500 "input (N tokens) is too large to process". The text is
    halved until it fits or would go under 500 characters; then that row alone is given up.
(b) A row the server refuses is passed over and the pass goes on; it is tried after the rows never refused,
    and after three refusals it is marked (``entries.embed_model`` = ``<model>#failed-3``, no vector) and
    not sent again. Keyword search still finds it. A service that does not answer, or answers 503, stops
    the pass and marks nothing. The 5-second budget of a pass holds through all of it.

The fake server answers with the real bodies and statuses. No test here calls a model or a real service.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from plugins.context_engine.ctxpkg import embed as embed_module
from plugins.context_engine.ctxpkg import search as search_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
MODEL = "qwen3-embedding:0.6b"
#: 8,000 characters of the llama.cpp README were 2,455 tokens in the rehearsal.
CHARS_PER_TOKEN = 8000 / 2455


class FakeLlama:
    """``POST /v1/embeddings`` as llama-server answers it: a window in tokens, and the two real refusals."""

    def __init__(self, family="qwen3", window=2048, delay=0.0, poison="", status=None,
                 chars_per_token=CHARS_PER_TOKEN):
        self.family, self.window, self.delay, self.poison, self.status = family, window, delay, poison, status
        self.chars_per_token = chars_per_token
        self.sent: list[int] = []
        self.texts: list[str] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _send(self, status, payload):
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    return  # the client gave up on its deadline

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                text = (json.loads(self.rfile.read(length)).get("input") or [""])[0]
                fake.sent.append(len(text))
                fake.texts.append(text)
                if fake.delay:
                    time.sleep(fake.delay)
                tokens = int(len(text) / fake.chars_per_token)
                if fake.status:
                    self._send(fake.status, {"error": {"code": fake.status, "message": "Loading model",
                                                       "type": "unavailable_error"}})
                elif fake.poison and fake.poison in text:
                    # A refusal of this input (a 500 is the service's: gate round 2, F-1).
                    self._send(400, {"error": {"code": 400, "message": "failed to tokenize the input",
                                               "type": "invalid_request_error"}})
                elif tokens > fake.window and fake.family == "qwen3":
                    self._send(400, {"error": {
                        "code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": tokens,
                        "n_ctx": fake.window,
                        "message": f"request ({tokens} tokens) exceeds the available context size "
                                   f"({fake.window} tokens), try increasing it"}})
                elif tokens > fake.window:
                    self._send(500, {"error": {
                        "code": 500, "type": "server_error",
                        "message": f"input ({tokens} tokens) is too large to process. increase the physical "
                                   f"batch size (current batch size: {fake.window})"}})
                else:
                    self._send(200, {"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, float(len(text) % 7)]}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def llama(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    made = []

    def make(**kwargs):
        made.append(FakeLlama(**kwargs))
        return made[-1], embed_module.EmbedSettings(url=made[-1].url, model=MODEL)

    yield make
    for fake in made:
        fake.close()


def _store():
    return EpisodeStore.for_session(SESSION, None)


def _write(store, text, turn):
    return store.write_episode(text, turn_first=turn, turn_last=turn)


def _long(chars):
    line = "the orchard service wrote a long line of its build log here\n"
    return (line * (chars // len(line) + 1))[:chars]


def _rows(base):
    with closing(sqlite3.connect(str(base / "index.db"))) as connection:
        return {ref: (model, vector is not None) for ref, model, vector in
                connection.execute("SELECT ref, embed_model, vector FROM entries ORDER BY id")}


# ── (a) both refusals of an over-window input mean: halve ────────────────────────────────────────────────

@pytest.mark.parametrize("family, status", [("qwen3", 400), ("bert", 500)])
def test_an_oversized_row_is_embedded_after_halving(tmp_path, llama, family, status):
    """8,000 characters are 2,455 tokens for a window of 2,048: refused once, embedded at 4,000. A row
    goes out as at most its summary, ids and 4,001 characters of text; a token-dense one of 2,136 tokens
    is refused the same way and embedded at half."""
    fake, settings = llama(family=family)
    assert len(embed_module.embed_text(settings, _long(8000), 5.0)) == 16
    assert fake.sent == [8000, 4000], f"HTTP {status} of a {family} server was not read as over the window"
    fake.chars_per_token = 1.9
    fake.sent.clear()
    ref = _write(_store(), _long(30_000), 1)

    answer = embed_module.embed_missing(tmp_path / "ctxpkg", settings)

    assert len(fake.sent) == 2 and 4000 <= fake.sent[0] <= 4400 and fake.sent[1] == fake.sent[0] // 2, fake.sent
    assert answer["embedded"] == 1 and answer["failed"] is False
    assert _rows(tmp_path / "ctxpkg")[ref] == (MODEL, True)


def test_the_text_is_halved_until_it_fits(llama):
    fake, settings = llama(window=400)                      # 1,000 characters are 306 tokens

    vector = embed_module.embed_text(settings, _long(8000), 5.0)

    assert fake.sent == [8000, 4000, 2000, 1000] and len(vector) == 16


def test_a_text_that_never_fits_is_given_up_under_500_characters_and_only_that_row(tmp_path, llama):
    fake, settings = llama(window=100)                      # 500 characters are 153 tokens: never fits
    store = _store()
    big = _write(store, _long(9000), 1)
    small = [_write(store, f"short note {n} about the orchard", n + 2) for n in range(3)]

    with pytest.raises(embed_module.EmbedError):
        embed_module.embed_text(settings, _long(8000), 5.0)
    assert fake.sent == [8000, 4000, 2000, 1000, 500], "it went on under 500 characters, or stopped early"
    fake.sent.clear()
    answer = embed_module.embed_missing(tmp_path / "ctxpkg", settings)

    rows = _rows(tmp_path / "ctxpkg")
    assert answer["embedded"] == 3 and answer["failed"] is False and answer["skipped"] == 1
    assert [rows[ref] for ref in small] == [(MODEL, True)] * 3
    assert rows[big] == (f"{MODEL}#failed-1", False)


def test_the_halving_of_one_row_stays_inside_the_rows_time(llama):
    fake, settings = llama(window=100, delay=0.4)       # the third request is cut at 0.9 s, not answered at 1.2 s

    started = time.monotonic()
    with pytest.raises(embed_module.EmbedError):
        embed_module.embed_text(settings, _long(8000), 0.9)

    assert time.monotonic() - started < 1.05 and len(fake.sent) <= 3


# ── (b) a refused row does not stop the pass, and is not sent for ever ───────────────────────────────────

def test_a_permanently_failing_row_does_not_stop_the_twenty_rows_after_it(tmp_path, llama):
    fake, settings = llama(poison="quincewharf")
    store = _store()
    bad = _write(store, "user: the quincewharf ledger breaks the tokenizer\nassistant: noted\n", 1)
    good = [_write(store, f"user: orchard note {n}\nassistant: noted\n", n + 2) for n in range(20)]
    base = tmp_path / "ctxpkg"

    first = embed_module.embed_missing(base, settings)

    rows = _rows(base)
    assert first["embedded"] == 20 and first["failed"] is False and first["skipped"] == 1, first
    assert [rows[ref] for ref in good] == [(MODEL, True)] * 20, "the row before them stopped the pass"
    assert rows[bad] == (f"{MODEL}#failed-1", False)
    # it is tried again twice in passes that embed another row (only those count a refusal), then marked
    # and left alone
    for n in range(2):
        _write(store, f"user: orchard late note {n}\nassistant: noted\n", n + 30)
        again = embed_module.embed_missing(base, settings)
        assert (again["embedded"], again["skipped"]) == (1, 1), again
    assert _rows(base)[bad] == (f"{MODEL}#failed-3", False)
    before = len(fake.sent)
    later = embed_module.embed_missing(base, settings)
    assert later == {"status": "ok", "embedded": 0, "failed": False} and len(fake.sent) == before, \
        "a row that failed three times is still sent on every pass"
    # keyword search still finds it, and the meaning side still answers
    found = search_module.search(base, "quincewharf", settings=settings)
    assert [row["ref"] for row in found["results"]] == [bad] and found["mode"] == "keyword"
    fake.poison = ""
    found = search_module.search(base, "quincewharf", settings=settings)
    assert bad in [row["ref"] for row in found["results"]] and found["mode"] == "hybrid"
    # a rewrite of the entry, or another model, starts it afresh
    other = embed_module.EmbedSettings(url=fake.url, model="another-model")
    assert embed_module.embed_missing(base, other, limit=30)["embedded"] == 23


def test_a_row_refused_before_is_tried_after_the_rows_never_refused(tmp_path, llama):
    fake, settings = llama(poison="quincewharf")
    store = _store()
    for n in range(3):
        _write(store, f"user: quincewharf row {n}\nassistant: noted\n", n + 1)
    base = tmp_path / "ctxpkg"
    assert embed_module.embed_missing(base, settings, limit=3)["embedded"] == 0
    good = [_write(store, f"user: orchard note {n}\nassistant: noted\n", n + 10) for n in range(2)]
    fake.texts.clear()

    answer = embed_module.embed_missing(base, settings, limit=2)

    assert answer["embedded"] == 2, "rows refused before were sent first and used the pass up"
    assert "orchard note 0" in fake.texts[0] and [_rows(base)[ref] for ref in good] == [(MODEL, True)] * 2


@pytest.mark.parametrize("case", ["no answer", "503 while the model loads"])
def test_a_service_that_is_down_or_loading_stops_the_pass_and_marks_nothing(tmp_path, llama, case):
    fake, settings = llama(status=503 if case.startswith("503") else None)
    if case == "no answer":
        fake.close()
    store = _store()
    refs = [_write(store, f"user: orchard note {n}\nassistant: noted\n", n + 1) for n in range(5)]
    base = tmp_path / "ctxpkg"

    for _ in range(4):
        answer = embed_module.embed_missing(base, settings)
        assert answer["embedded"] == 0 and answer["failed"] is True

    assert [_rows(base)[ref] for ref in refs] == [(None, False)] * 5, "a service failure was counted against a row"
    assert len(fake.sent) <= 4, "the pass went on to the next row of a service that does not answer"


def test_a_server_that_refuses_every_row_costs_three_requests_a_pass_and_marks_none_for_good(tmp_path, llama):
    """No row was ever embedded by this model: nothing shows the rows are at fault, so none reaches the mark."""
    fake, settings = llama(poison="orchard")
    store = _store()
    refs = [_write(store, f"user: orchard note {n}\nassistant: noted\n", n + 1) for n in range(8)]
    base = tmp_path / "ctxpkg"

    for _ in range(12):
        answer = embed_module.embed_missing(base, settings)
        assert answer["embedded"] == 0 and answer["failed"] is True

    assert len(fake.sent) == 36
    assert not [ref for ref in refs if _rows(base)[ref][0] == f"{MODEL}#failed-3"]
    fake.poison = ""
    assert embed_module.embed_missing(base, settings)["embedded"] == 8


def test_the_five_second_budget_holds_with_refused_and_oversized_rows(tmp_path, llama):
    _fake, settings = llama(poison="quincewharf", delay=0.12, window=600)   # a long row: three requests
    store = _store()
    for n in range(30):
        text = (f"user: quincewharf row {n}\n" if n % 3 == 0 else f"user: orchard note {n}\n") + \
            (_long(20_000) if n % 3 == 1 else "assistant: noted\n")
        _write(store, text, n + 1)
    base = tmp_path / "ctxpkg"
    assert embed_module.MISSING_BUDGET_SECONDS == 5.0

    started = time.monotonic()
    cut = embed_module.embed_missing(base, settings, limit=40, budget=1.0)
    took = time.monotonic() - started

    assert took < 1.5, f"a pass with a budget of 1.0 s took {took:.2f} s"
    assert cut["budget_spent"] is True and cut["failed"] is False and 1 <= cut["embedded"] < 9
    started = time.monotonic()
    embed_module.embed_missing(base, settings, limit=60)
    assert time.monotonic() - started < 5.6

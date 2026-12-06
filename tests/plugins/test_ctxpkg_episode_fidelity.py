"""Episodes keep tool output whole (context store, step 11).

An episode file is rendered from the un-pruned rows of the compacted span, so a tool result is stored in full
and ``recall`` gives it back; the summariser still reads the shortened rendering, so its input does not grow.
What is stored passes the host's strict redaction for text that outlives a compaction, and the embedding input
is still cut to ``embed.MAX_CHARS`` (8,000; a constant since the review of steps 6 to 8).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import embed as embed_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.compaction import block_line, is_block_user, load_settings
from plugins.context_engine.ctxpkg.episodes import extract_ids, render

SESSION = "20260101_000000_aaaaaaaa"
BIG = 50_000
# How the host's prune shortens a ``terminal`` result of this fixture: ``[terminal] ran `make build-N` ...``.
STUB = "[terminal] ran `make build-"


def _big(tag, chars=BIG):
    """*chars* characters of distinct lines, with a path and a sha an id extractor finds."""
    lines = [f"{tag} line {number:05d} of the build output /srv/{tag}/mod_{number}.py ok" for number in range(2000)]
    text = f"{tag} START commit 31eb74209e88 in /srv/{tag}/main.py\n" + "\n".join(lines)
    return text[:chars - len(f"\n{tag} END")] + f"\n{tag} END"


class _Llm:
    def __init__(self):
        self.prompts: list[str] = []

    def __call__(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        self.prompts.append(prompt)
        if "one-line summaries" in prompt:
            refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
            text = "\n".join(f"{ref}: ran the build and it passed" for ref in refs)
        else:
            text = "goal: ship step 11. next: run the tests."
        return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])

    def summary_prompt(self):
        (prompt,) = [prompt for prompt in self.prompts if "one-line summaries" in prompt]
        return prompt


@pytest.fixture
def llm(tmp_path, monkeypatch):
    fake = _Llm()
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    monkeypatch.setattr(auxiliary_client, "call_llm", fake)
    monkeypatch.setattr(compressor_module, "call_llm", fake)
    return fake


def _engine(session=SESSION):
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._session_id = session
    engine._threshold_tokens = 100_000
    return engine


def _msg(role, text=None, tool_calls=None, tool_call_id=None):
    message = {"role": role}
    if text is not None:
        message["content"] = text
    if tool_calls:
        message["tool_calls"] = tool_calls
    if tool_call_id is not None:
        message["tool_call_id"] = tool_call_id
    return message


def _call(call_id, command):
    return {"id": call_id, "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}


def _small_turns(first, count, answer_chars=0):
    """Small turns; *answer_chars* pads each answer so the turns after the big one fill the protected tail."""
    rows = []
    for index in range(first, first + count):
        rows.append(_msg("user", f"turn {index}: please run the step {index} check"))
        rows.append(_msg("assistant", None, [_call(f"c{index}", f"check {index}")]))
        rows.append(_msg("tool", f"result {index} " + "y" * 300, tool_call_id=f"c{index}"))
        rows.append(_msg("assistant", f"answer {index}: done" + " and more detail" * (answer_chars // 16)))
    return rows


def _transcript(bodies):
    """Two small turns (the protected head), one turn with a tool result per body, then twelve small turns."""
    rows = [_msg("system", "You are a test driver.")] + _small_turns(1, 2)
    rows.append(_msg("user", "turn 3: run the build"))
    for number, body in enumerate(bodies):
        rows.append(_msg("assistant", None, [_call(f"big{number}", f"make build-{number}")]))
        rows.append(_msg("tool", body, tool_call_id=f"big{number}"))
    rows.append(_msg("assistant", "answer 3: the build passed"))
    return rows + _small_turns(4, 12, answer_chars=6_000)


def _files(engine):
    """The episode files of the compaction. The ``tool`` entries beside them are the originals of results the
    compaction's prune shortened OUTSIDE its window (the final review's F1), not episodes."""
    kinds = {row["ref"]: row.get("kind", "turn") for row in engine.store.index()}
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(engine.store.root.glob("ep-*.md"))
            if kinds.get(path.stem, "turn") == "turn"}


def _old_prompt(transcript, tmp_path, monkeypatch):
    """The summariser prompt as it was before this step: the span segmented and rendered from the pruned rows."""
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path / "twin")
    engine = _engine()
    settings = load_settings()
    working, _ = engine._prune_old_tool_results(list(transcript), protect_tail_count=engine.protect_last_n,
                                                protect_tail_tokens=engine.tail_token_budget)
    working = engine._drop_blank_echoes(working)
    start = engine._align_boundary_forward(working, engine._head_end(working))
    end = engine._find_tail_cut_by_tokens(working, start)
    episodes = engine._episodes_for_span(working[start:end], settings, engine.store)
    refs = [f"ep-{number:04d}" for number in range(1, len(episodes) + 1)]
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    return engine._summary_prompt(refs, [render(episode) for episode in episodes], settings), len(episodes)


# ── a tool result is stored whole ────────────────────────────────────────────

def test_a_50000_character_terminal_result_is_in_the_episode_file_byte_for_byte(llm, tmp_path, monkeypatch):
    body = _big("alpha")
    assert len(body) == BIG
    transcript = _transcript([body])
    before_prompt, before_count = _old_prompt(transcript, tmp_path, monkeypatch)
    engine = _engine()

    result = engine.compress(list(transcript), current_tokens=150_000, force=True)

    files = _files(engine)
    holding = [ref for ref, text in files.items() if body in text]
    assert len(holding) == 1, "no episode file holds the 50,000 characters byte for byte"
    assert not [ref for ref, text in files.items() if STUB in text], (
        "an episode file holds the one-line stub of a tool result")
    stored = files[holding[0]]
    assert stored.count("alpha START") == 1 and stored.rstrip().endswith("answer 3: the build passed")
    # recall gives it back, in parts
    first = json.loads(engine.handle_tool_call("recall", {"ref": holding[0]}))
    parts = [first["text"]] + [json.loads(engine.handle_tool_call("recall", {"ref": holding[0], "part": number}))["text"]
                               for number in range(2, first["parts"] + 1)]
    assert first["parts"] == 3 and "".join(parts) == stored

    # the block line's chars are the stored text's; its ids come from the rows as the prune left them, so a
    # line does not grow with a tool result (gate review I-3)
    rows = {row["ref"]: row for row in engine.store.index()}
    row = rows[holding[0]]
    assert row["chars"] == len(stored) > BIG
    assert len(extract_ids(stored)) == 24 and len(row["ids"]) < 24, "the ids were taken from the whole tool result"
    assert all(value in stored for value in row["ids"])
    line = block_line(holding[0], row["turn_first"], row["turn_last"], len(stored), row["summary"], row["ids"])
    block = next(message["content"] for message in result
                 if is_block_user(message))
    assert line in block, "the reference block's line is not built from the stored text"

    # the prompt does not grow: the body is not served, and the summariser reads what it read before
    assert not [message for message in result if body in str(message.get("content"))]
    prompt = llm.summary_prompt()
    assert body not in prompt and "alpha line 00100" not in prompt
    assert STUB in prompt, "the summariser no longer reads the shortened tool result"
    assert prompt == before_prompt, "the summariser's prompt changed"
    assert len(files) == before_count


def test_five_50000_character_results_in_one_turn_give_the_same_episodes_to_the_files_and_the_summariser(
        llm, tmp_path, monkeypatch):
    bodies = [_big(tag) for tag in ("alpha", "bravo", "charlie", "delta", "echo")]
    transcript = _transcript(bodies)
    before_prompt, before_count = _old_prompt(transcript, tmp_path, monkeypatch)
    engine = _engine()

    result = engine.compress(list(transcript), current_tokens=150_000, force=True)

    files = _files(engine)
    for body in bodies:
        assert sum(body in text for text in files.values()) == 1
    assert not [ref for ref, text in files.items() if STUB in text]
    prompt = llm.summary_prompt()
    in_prompt = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
    assert in_prompt == sorted(files), "the summariser was shown other episodes than the files hold"
    rows = [row for row in engine.store.index() if row.get("kind", "turn") == "turn"]
    assert [row["ref"] for row in rows] == in_prompt
    assert all(row["chars"] == len(files[row["ref"]]) for row in rows)
    # one turn, split at tool-call starts because whole it renders over max_episode_chars: its parts share
    # the turn number, in the files' index and in the block the prompt carries
    big_refs = [row["ref"] for row in rows if any(body in files[row["ref"]] for body in bodies)]
    assert len(big_refs) == 5 and len({rows[int(ref[-4:]) - 1]["turn_first"] for ref in big_refs}) == 1
    block = next(message["content"] for message in result
                 if is_block_user(message))
    for row in rows:
        assert block_line(row["ref"], row["turn_first"], row["turn_last"], row["chars"], row["summary"],
                          row["ids"]) in block
    # the summariser's input: no body, and no longer than before but for the extra episode headers
    assert not [body for body in bodies if body in prompt]
    extra = len(files) - before_count
    assert extra == 4
    assert len(prompt) <= len(before_prompt) + extra * len("### ep-0000\nassistant: \n\n\n")
    assert prompt.count(STUB) == before_prompt.count(STUB) == 5


def test_a_small_result_and_plain_text_are_stored_as_before(llm, tmp_path, monkeypatch):
    transcript = [_msg("system", "You are a test driver.")] + _small_turns(1, 16)
    engine = _engine()

    engine.compress(list(transcript), current_tokens=150_000, force=True)

    files = _files(engine)
    turns = [text for text in files.values() if text.startswith("user: ")]     # all but the leading episode
    assert len(turns) == len(files) - 1 and all("y" * 300 in text for text in turns)
    assert not [text for text in files.values() if "[terminal] ran `check" in text]
    # the host's prune leaves a result this small alone, so the summariser reads it whole too, as before
    assert "y" * 300 in llm.summary_prompt()


# ── redaction and the embedding input ────────────────────────────────────────

def test_what_is_stored_passes_the_hosts_redaction(llm, tmp_path, monkeypatch):
    """A secret that reached a tool result is not copied whole into the store, the index or the embedding input."""
    token = "ghp_" + "a1B2c3D4e5" * 4                       # built here: no literal token in this file
    assignment = "MY_SERVICE_TOKEN=" + "abc123randomstringvalue99"
    url = "https://deploy:" + "hunter2secretpass" + "@example.com/repo.git"
    body = _big("alpha", 20_000) + f"\nexport {assignment}\ntoken {token}\nremote {url}\nalpha AFTER"
    transcript = _transcript([body])
    engine = _engine()
    sent: list[str] = []
    monkeypatch.setattr(embed_module, "_request", lambda settings, text, timeout: sent.append(text) or [1.0, 0.0])
    monkeypatch.setattr(config_module, "load_config_readonly",
                        lambda: {"ctxpkg": {"embed": {"url": "http://127.0.0.1:9", "model": "fake-embed"}}})

    engine.compress(list(transcript), current_tokens=150_000, force=True)

    files = _files(engine)
    stored = next(text for text in files.values() if "alpha START" in text)
    for secret in (token, "abc123randomstringvalue99", "hunter2secretpass"):
        assert not [ref for ref, text in files.items() if secret in text], "a secret was stored whole"
    assert "alpha AFTER" in stored and "MY_SERVICE_TOKEN=" in stored and "example.com/repo.git" in stored
    assert _big("alpha", 20_000) in stored, "the redaction changed text that holds no secret"
    recalled = json.loads(engine.handle_tool_call("recall", {"ref": next(iter(files))}))
    assert token not in json.dumps(recalled)
    with closing(sqlite3.connect(str(tmp_path / "ctxpkg" / "index.db"))) as connection:
        rows = connection.execute("SELECT summary, ids FROM entries").fetchall()
        hits = connection.execute("SELECT count(*) FROM entries_fts WHERE entries_fts MATCH ?",
                                  ('"abc123randomstringvalue99"',)).fetchone()[0]
    assert hits == 0 and token not in json.dumps(rows)
    assert sent and not [text for text in sent if token in text or "hunter2secretpass" in text]
    assert token not in json.dumps(engine.store.index())


def test_the_embedding_input_of_a_whole_episode_still_respects_max_chars(llm, tmp_path, monkeypatch):
    body = _big("alpha")
    engine = _engine()
    sent: list[str] = []
    monkeypatch.setattr(embed_module, "_request", lambda settings, text, timeout: sent.append(text) or [1.0, 0.0])
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"embed": {
        "url": "http://127.0.0.1:9", "model": "fake-embed"}}})

    engine.compress(_transcript([body]), current_tokens=150_000, force=True)

    files = _files(engine)
    assert max(len(text) for text in files.values()) > BIG
    assert len(sent) == len(engine.store.index()) >= len(files), "every entry is embedded, tool copies too"
    assert max(len(text) for text in sent) <= 3_000 + 1_000 + 1_000 < embed_module.MAX_CHARS == 8_000
    # with the default cap the head and the tail of the stored text are what is sent, never the middle
    whole = next(text for text in files.values() if body in text)
    default = embed_module.entry_text("summary", ["id"], whole, embed_module.MAX_CHARS)
    assert len(default) <= 3_000 + 1_000 + len("summary\nid\n") + 1 <= embed_module.MAX_CHARS
    assert "alpha line 00500" not in default and default.rstrip().endswith("answer 3: the build passed")


def test_rows_that_do_not_line_up_fall_back_to_the_pruned_rendering(llm, tmp_path, monkeypatch, caplog):
    """If the pruned and the un-pruned lists ever differ in length, the episodes are cut from the pruned list."""
    body = _big("alpha")
    engine = _engine()
    real = type(engine)._drop_blank_echoes
    calls = []

    def drop(self, messages):
        calls.append(len(messages))
        kept = real(self, messages)
        return kept if len(calls) != 1 else kept + [_msg("assistant", "an extra row in the un-pruned copy")]

    monkeypatch.setattr(type(engine), "_drop_blank_echoes", drop)

    with caplog.at_level("WARNING"):
        result = engine.compress(_transcript([body]), current_tokens=150_000, force=True)

    files = _files(engine)
    assert files and result
    assert [text for text in files.values() if STUB in text], "the fallback did not use the pruned rows"
    assert not [text for text in files.values() if body in text]
    assert [record for record in caplog.records if "un-pruned" in record.getMessage()]

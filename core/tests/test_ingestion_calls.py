"""Google Meet call transcripts (Amendment 2f item 4). Invented calls only."""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from splinter.eval import freeze_input, strata, testset
from splinter.ingestion import ingest
from splinter.ingestion.cli import main
from splinter.twin import stylepool

LONDON = ZoneInfo("Europe/London")
NAME = "Harbour plan – 2026_02_10 18_57 GMT – Notes by Gemini"
MD = """# Notes
Mira Fenwick: a line of the summary, which nobody said

### 00:00:00

**Mira Fenwick:** is the ferry list ready\\!  
**Owner A:** yes: it went out this morning  

### 00:01:00

**Mira Fenwick:** good  
**Owner A:** shall we look at the winter one  
a line with no speaker
### Transcription ended after 00:02:00

*This editable transcript was computer generated: it might contain errors.*
"""


def _read(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    out = []
    return ingest(p, owner_handles={"Owner A"}, tz=LONDON, seen_hashes=set(), write=out.append), out


def test_only_what_was_said_is_read_in_the_order_it_was_said(tmp_path):
    report, out = _read(tmp_path, NAME + ".md", MD)
    assert [(r.author_role, r.body) for r in out] == [
        ("counterpart", "is the ferry list ready!"), ("owner", "yes: it went out this morning"), ("counterpart", "good"),
        ("owner", "shall we look at the winter one")]
    assert report.failed == 1  # the line with no speaker is counted, not guessed
    assert [r.event_date for r in out] == [datetime(2026, 2, 10, 18, 57, 0, tzinfo=LONDON), datetime(2026, 2, 10, 18, 57, 30, tzinfo=LONDON),
                                           datetime(2026, 2, 10, 18, 58, 0, tzinfo=LONDON), datetime(2026, 2, 10, 18, 58, 30, tzinfo=LONDON)]
    assert {r.source_kind for r in out} == {"call"}


def test_the_plain_text_export_reads_the_same(tmp_path):
    plain = MD.replace("**", "").replace("### ", "").replace("\\!", "!")
    assert [r.body for r in _read(tmp_path, NAME + ".txt", plain)[1]] == [r.body for r in _read(tmp_path, NAME + ".md", MD)[1]]


def test_speech_is_neither_own_writing_nor_a_chat_style_example():
    assert not strata.is_own_writing("call", "owner") and strata.style_pool_of("call") == strata.NO_POOL
    assert "call" not in {k for kinds in stylepool.CHANNEL_KINDS.values() for k in kinds}


def test_calls_through_the_cli_give_the_owners_replies_a_prompt_and_the_other_persons_class(tmp_path):
    folder, key, excl, out = tmp_path / "calls", tmp_path / "k", tmp_path / "x.json", tmp_path / "records.jsonl"
    folder.mkdir()
    (folder / (NAME + ".md")).write_text(MD.replace("a line with no speaker\n", ""), encoding="utf-8")
    (folder / "left out – 2026_02_11 09_00 GMT.md").write_text(MD, encoding="utf-8")
    key.write_bytes(b"k" * 32)
    excl.write_text(json.dumps([{"source": "calls", "thread": "left out – 2026_02_11 09_00 GMT", "reason": "not consented"}]), encoding="utf-8")
    assert main(["--source", "calls", "--input", str(folder), "--owner-handle", "Owner A", "--tz", "Europe/London", "--exclude", str(excl),
                 "--counterpart-consent", "full", "--out", str(out), "--key-file", str(key), "--judge", "none", "--region", "IN", "--region", "GB"]) == 0
    rows = freeze_input.load_ingested(out)
    assert len(rows) == 4 and "Fenwick" not in out.read_text(encoding="utf-8") and "Harbour" not in out.read_text(encoding="utf-8")
    person = next(r["author"] for r in rows if r["author"] != "owner")
    cands, _, counts = freeze_input.convert(rows, {person: "work"})
    assert counts["by_relationship_class"] == {"work": 4}
    records = tmp_path / "c.jsonl"
    records.write_text("".join(json.dumps(c) + "\n" for c in cands), encoding="utf-8")
    frame = testset.style_frame(testset.load_candidates(records))
    assert set(frame.kinds.values()) == {"style_pairwise"} and len(frame.items) == 2


def test_a_ticked_names_list_hides_people_who_are_only_talked_about(tmp_path, capsys):
    folder, key, excl, names = tmp_path / "calls", tmp_path / "k", tmp_path / "x.json", tmp_path / "names.md"
    folder.mkdir()
    (folder / (NAME + ".md")).write_text(
        "### 00:00:00\n**Mira Fenwick:** did Tobbin sign it\n**Owner A:** Mira he did, tobin told me\n### Transcription ended after 00:01:00\n",
        encoding="utf-8")
    key.write_bytes(b"k" * 32)
    excl.write_text("", encoding="utf-8")

    def run(out, *extra):
        code = main(["--source", "calls", "--input", str(folder), "--owner-handle", "Owner A", "--tz", "Europe/London", "--exclude", str(excl),
                     "--counterpart-consent", "full", "--out", str(out), "--key-file", str(key), "--judge", "none", "--region", "IN", "--region", "GB", *extra])
        return code, [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()] if out.exists() else None

    assert "Tobbin" in run(tmp_path / "a.jsonl")[1][0]["text"]  # the gap the list closes
    names.write_text("# Tick\n\n- [x] tobbin, tobin  (2/2, 0.99)\n- [x] mira  (1/1, 0.99)\n- [ ] sign  (1/1, 0.70)\n", encoding="utf-8")
    code, rows = run(tmp_path / "b.jsonl", "--names", str(names))
    text = " ".join(r["text"] for r in rows).lower()
    assert code == 0 and "tobbin" not in text and "tobin" not in text and "mira" not in text and "sign" in text
    person = next(r["author"] for r in rows if r["author"] != "owner")
    assert person in rows[1]["text"]  # "mira" is the speaker, not a second person
    names.write_text("- [ ] tobbin  (1/1, 0.99)\n", encoding="utf-8")
    assert run(tmp_path / "c.jsonl", "--names", str(names)) == (2, None)
    assert "tobbin" not in capsys.readouterr().err.lower()  # the list's names are never printed

"""Freeze-day rehearsal (spec #65 S9): the whole post-freeze chain, on synthetic data, through the CLIs the Owner will run.

Every step has its own unit tests; this runs them in the Owner's order and checks that each step's output is the next
step's valid input and that the fingerprints chain:

  0 freeze_input    ingestion records.jsonl -> candidates + corpus (the bridge the rehearsal found missing); the style
                    pool from the channel, the Owner's own writing as its own class (Amendment 1f)
  1 testset         freeze the manifest: style items are the Owner's own words only (replies with a prompt, and
                    own-writing `style_topic` items); no Counterpart message is ever one -> frozen sha256 (the addendum's)
  2 anchors         `devset anchors`, `frozen_qa anchors`, `questions topic-anchors` -> three anchor files, no text
  3 questions       `questions draft` (FakeAnthropic: both question sets and the topics), `review` (the CSV), the
                    Owner's decisions (filled here: approve, edit, reject, leave one blank), `apply`
                                                                             -> two queries files, one topics file + summaries
  4 build           `devset build` and `frozen_qa build`                     -> dev sha256 and memory-QA sha256, both name the frozen sha256
 4b brief           `self_model_brief build` (FakeAnthropic)                 -> the sealed Self-model brief's sha256 (BRIEF_SHA), built from
                    the Owner's own pre-T Records only; the addendum publishes it, and the replay's service reads it
  5 select          3 models x 3 units on the dev set (tiny fake embedders)  -> report names both sha256
  6 embedding       set `[embedding] model` to the winner, re-embed --swap   -> live index is one model, frozen rows out
  7 describe-frozen `frozen_qa items`, then the frozen-set comparison        -> names the selection report's sha256
  8 replay items/run through the live AskService on Postgres, FakeAnthropic  -> every row names the frozen sha256; the
                    frozen memory-QA items (`--qa-manifest`) on the evaluation index -> each answer Record is retrievable
                    As-of its item, and the live index still holds no vector of a test item
  9 s9_grader       h2a (fake client), h2b-sheet, and the memory-QA grading sheet (mqa-sheet; no score: instrument open)
 9b opinions        `opinions build`, `replay items`, the bio, the replays of A0, A2 and A3 and of the other style arms,
                    then `rating_trials build` with a stranger -> the trials are built from the sealed opinion manifest
 10 export          the preference export with --frozen                      -> manifest names the frozen sha256

`test_the_runbooks_own_commands_run_in_its_order` then takes the same dataset through every command the runbook gives from
step 10's opinion prompts to step 27's scores (with laptop-training's export, SFT, audit and DPO where step 17 and step 26b need
them), as written there: a flag, a file name, a variable or an order that is wrong fails it.

Each stage boundary also has a refusal (missing manifest, wrong sha256, overlap, another manifest's file, public repo).
No model is downloaded, no API is called; every text is invented. Run as Owner B with SPLINTER_TEST_OWNER=B."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

# The rehearsal runs in the `core-db` job (`.[dev,db,serve]`): the whole chain needs the store, the replay's Anthropic client and numpy.
for _extra, _hint in (("numpy", "db"), ("psycopg", "db"), ("starlette", "serve"), ("jwt", "serve"), ("anthropic", "serve")):
    pytest.importorskip(_extra, reason=f"the freeze-day rehearsal needs the `{_hint}` extra: pip install -e '.[dev,db,serve]'")

from splinter.eval import devset, freeze_input, frozen_qa, must_abstain, questions, replay as rp, retrieval_select as rs, s9_grader as grader, strata, testset
from splinter.eval import arm_a0, h2a, h2a_runner, opinions, rating_trials, self_model_brief
from splinter.eval.frozen import load_verified
from splinter.eval.testset import FrozenTestSet, manifest_hash
from splinter.ingestion.cli import main as _ingestion_main
from splinter.ingestion.model import content_hash
from splinter.voice import generate as vg

from test_retrieval_select import factory
from test_s9_grader import FakeClient
from test_arm_a0 import FakeBio
from test_self_model_brief import FakeBrief
from twin_ask_fixtures import FakeAnthropic
from twin_fixtures import CLASS_1, CLASS_2, CONFIG_DIR, OWNER_A, PERSON_1, PERSON_2, FakeEmbedder
from file_modes import owner_only

REPO = Path(__file__).resolve().parents[2]
UTC = timezone.utc
SEED = 20261219
ABSTAIN_SEED = SEED + 3  # the must-abstain future-leak draw has its own seed (the runbook's ABSTAIN_SEED)
ABSTAIN_SIZE = 12  # the runbook's is 300; the synthetic world is far smaller, so the builder reports a shortfall
MQA_SEED = SEED + 2  # the frozen memory-QA draw has its own seed (the runbook's MQA_SEED)
FLOOR = 4
T = "2026-10"
WINNER_MODELS = rs.S9_MODELS  # the real model ids; the embedders behind them are fakes
REVISION = "c3" * 20  # the Hub commit the selection pins for every model (a fake sha)
PIN_ARGS = [x for m in WINNER_MODELS for x in ("--revision", f"{m}={REVISION}")]


# --- the synthetic Owner's records ---------------------------------------------------------------------------

OWN = strata.OWN_WRITING
# the importer labels a conversation with a Pseudonym of the thread, which is no person's Pseudonym and in no class of the config
THREAD = {PERSON_1: "Person-threadaaa", PERSON_2: "Person-threadbbb"}


def make_world():
    """Two one-to-one threads (the config's first two Pseudonyms, so the Owner under test is either A or B), twelve months
    of 2026, three exchanges a month (a counterpart message, the Owner's reply five minutes later, and for the first
    thread's third exchange a reaction too short to be eligible), plus one exchange that spans T (23:58 on 30 September
    and 00:03 on 1 October), plus three LinkedIn posts by the Owner a month (the Owner's own writing, Amendment 1f).
    Returns (ingestion rows, {content_hash: exchange key})."""
    rows, burst, n = [], {}, 0

    def add(thread, author, when, text, key, quotable=True, kind="whatsapp"):
        nonlocal n
        n += 1
        text = text.format(n=n)
        h = content_hash(kind, thread, author, when, text)
        rows.append({"source_kind": kind, "event_date": when.isoformat(), "author": author, "thread": thread, "text": text,
                     "quotable": quotable, "trainable": author == "owner", "content_hash": h.hex()})
        burst[h.hex()] = key

    for person in (PERSON_1, PERSON_2):
        for month in range(1, 13):
            for b in range(3):
                start = datetime(2026, month, 3 + b * 8, 10, 0, tzinfo=UTC)
                key = (person, month, b)
                add(THREAD[person], person, start, "otter ferry question zq{n} about plans for the weekend", key)
                add(THREAD[person], "owner", start + timedelta(minutes=5), "otter ferry answer zq{n} is yes for the weekend", key)
                if person == PERSON_1 and b == 2:
                    add(THREAD[person], person, start + timedelta(minutes=10), "ok sure", key)  # ineligible: two words
    span = (PERSON_1, "span", 0)
    add(THREAD[PERSON_1], PERSON_1, datetime(2026, 9, 30, 23, 58, tzinfo=UTC), "spanning exchange question zq{n} before the cutoff", span)
    add(THREAD[PERSON_1], "owner", datetime(2026, 10, 1, 0, 3, tzinfo=UTC), "spanning exchange answer zq{n} after the cutoff", span)
    add(THREAD[PERSON_2], PERSON_2, datetime(2026, 5, 20, 9, 0, tzinfo=UTC), "private words zq{n} that may not be quoted", (PERSON_2, "nq", 0), quotable=False)
    for month in range(1, 13):
        for b in range(3):
            post = f"linkedin-post-{month}-{b}"
            add(post, "owner", datetime(2026, month, 5 + b * 9, 18, 0, tzinfo=UTC),
                "harbour notes zq{n} on rowing a small boat through the winter fog", ("post", month, b), kind="linkedin_post")
    return rows, burst


def jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def run(main, argv, **kw):
    """(exit code, stdout, stderr) of a CLI's main(argv); an argparse exit is its code."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = main([str(a) for a in argv], **kw)
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 2
    return (0 if rc is None else rc), out.getvalue(), err.getvalue()


def last_json(text: str) -> dict:
    return json.loads(text.strip().splitlines()[-1])


EDITED = {"question": "which plans did we settle for the weekend", "topic": "time spent on the water in bad weather"}


def _fill_review(review: Path, filled: Path, kind: str = "question") -> dict:
    """The Owner's part, done by a script: approve most rows, edit one, reject one, leave one blank. Returns the counts."""
    k = questions.KINDS[kind]
    rows = list(csv.DictReader(io.StringIO(review.read_text(encoding="utf-8-sig"))))
    assert len(rows) >= 5 and tuple(rows[0]) == k.review_columns
    for r in rows:
        r["decision"] = "approve"
    rows[0]["decision"], rows[0][k.edit_column] = "edit", EDITED[kind]
    rows[1]["decision"] = "reject"
    rows[2]["decision"] = ""  # the Owner has not got to this one yet
    with filled.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=k.review_columns)
        wr.writeheader()
        wr.writerows(rows)
    return {"rows": len(rows), "approved": len(rows) - 3, "edited": 1, "rejected": 1, "unreviewed": 1}


def _fill_abstain(template: Path) -> dict:
    """What the Owner does in step 8: copy the template and fill a few rows, one of each Owner-written kind, citing source
    candidates (frozen test items) dated at or after each row's As-of, and set `owner_verified`. The rest stay blank."""
    doc = json.loads(template.read_text(encoding="utf-8"))
    src = sorted(doc["source_candidates"], key=lambda c: c["event_date"])
    src = [c for c in src if c["event_date"] >= "2026-10-03"]
    assert len(src) >= 2, "the synthetic world needs two test items after T to cite"
    for row, kind, cand, known in ((doc["items"][0], "historical_state", src[-1], "the old placeholder harbour"),
                                   (doc["items"][1], "pre_knowledge", src[-2], "nothing yet")):
        as_of = datetime.fromisoformat(cand["event_date"]) - timedelta(days=1)
        row.update(kind=kind, question=f"what did I know about the {kind.replace('_', ' ')} placeholder then", as_of=as_of.isoformat(),
                   known_then=known, source_record_ids=[cand["record_id"]], owner_verified=True)
    return doc


def _question_stage(w, name: str, anchors: Path, kind: str = "question") -> SimpleNamespace:
    """Step 3 for one set: draft, review, (the Owner), apply. Every output is outside the repo and mode 600."""
    priv = w.priv
    def question(kw):
        if name == "frozen":  # a question that names the answer's distinctive word, so its replay can be checked to find it
            token = re.search(r"zq\d+", kw["messages"][0]["content"])
            return {"question": f"{token.group(0)} meant what", "answerable": True}
        return {"question": f"which plan was settled in note {len(fake.calls)}", "answerable": True}

    fake = FakeAnthropic(question=question,
                         topic=lambda kw: {"topic": f"seasonal outdoor pastimes, number {len(fake.calls)}", "usable": True})
    q = SimpleNamespace(drafts=priv / f"{name}_drafts.jsonl", review=priv / f"{name}_review.csv", filled=priv / f"{name}_review_filled.csv",
                        queries=priv / f"{name}_queries.jsonl" if kind == "question" else priv / f"{name}.jsonl", fake=fake, kind=kind)
    set_name = "frozen" if kind == "topic" else name
    rc, out, err = run(questions.main, ["draft", "--kind", kind, "--anchors", anchors, "--records", w.records, "--set", set_name,
                                        "--max-cost-usd", 2, "--out", q.drafts], client=fake)
    assert rc == 0, err
    q.draft = last_json(out)
    rc, out, err = run(questions.main, ["review", "--drafts", q.drafts, "--records", w.records, "--out", q.review])
    assert rc == 0, err
    q.review_out = last_json(out)
    q.filled_counts = _fill_review(q.review, q.filled, kind)
    rc, out, err = run(questions.main, ["apply", "--review", q.filled, "--drafts", q.drafts, "--records", w.records, "--out", q.queries])
    assert rc == 0, err
    q.apply = last_json(out)
    return q


# --- the chain up to the dev run: pure files, no database ------------------------------------------------------------

@pytest.fixture(scope="module")
def early(tmp_path_factory):
    """Steps 0 to 5, run once for the module through each CLI's main(argv)."""
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("rehearsal")
    priv, cfg = root / "splinter-data", root / "config"  # the Owner's private directory, outside any public checkout
    cfg.mkdir()
    (cfg / f"{OWNER_A}.toml").write_text((CONFIG_DIR / f"{OWNER_A}.toml").read_text(), encoding="utf-8")
    mp.setenv("SPLINTER_OWNER_CONFIG_DIR", str(cfg))
    w = SimpleNamespace(root=root, priv=priv, cfg=cfg)
    rows, w.burst = make_world()
    w.ingested = jsonl(priv / "ingested.jsonl", rows)  # what `python -m splinter.ingestion` writes
    w.rows = {r["content_hash"]: r for r in rows}

    # 0
    w.records, w.corpus = priv / "records.jsonl", priv / "corpus.jsonl"
    rc, out, err = run(freeze_input.main, ["--records", w.ingested, "--owner-id", OWNER_A, "--candidates-out", w.records, "--corpus-out", w.corpus])
    assert rc == 0, err
    w.step0 = last_json(out)
    # 1
    w.manifest = priv / "frozen.json"
    # the two friends as Grantees; the synthetic world holds far fewer than 240 prompts, so each is allocated fewer trials
    w.roster = jsonl(priv / "roster.jsonl", [{"rater_id": f"g{n}", "group": "grantee", "threads": [THREAD[p]]} for n, p in enumerate((PERSON_1, PERSON_2), 1)])
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        testset.main(["--records", str(w.records), "--out", str(w.manifest), "--seed", str(SEED), "--floor", str(FLOOR), "--total", "24",
                      "--last-month-complete", "--require", CLASS_1, "--require", CLASS_2, "--require", OWN,
                      "--roster", str(w.roster), "--counts-out", str(priv / "freeze_counts.json")])
    w.sha = re.search(r"manifest sha256 = ([0-9a-f]{64})", buf.getvalue()).group(1)
    # 2: both anchor sets, no text
    w.anchors, w.frozen_anchors = priv / "dev_anchors.jsonl", priv / "frozen_anchors.jsonl"
    rc, out, err = run(devset.main, ["anchors", "--records", w.records, "--manifest", w.manifest, "--expect-sha256", w.sha, "--seed", SEED,
                                     "--size", 40, "--out", w.anchors])
    assert rc == 0, err
    w.step2 = last_json(out)
    rc, out, err = run(frozen_qa.main, ["anchors", "--records", w.records, "--manifest", w.manifest, "--expect-sha256", w.sha, "--seed", MQA_SEED,
                                        "--size", 40, "--out", w.frozen_anchors])
    assert rc == 0, err
    w.step2f = last_json(out)
    w.topic_anchors = priv / "topic_anchors.jsonl"  # one per style_topic item of the frozen manifest (Amendment 1f)
    rc, out, err = run(questions.main, ["topic-anchors", "--manifest", w.manifest, "--expect-sha256", w.sha, "--out", w.topic_anchors])
    assert rc == 0, err
    w.step2t = last_json(out)
    # 3: draft with FakeAnthropic (no network, no key), the CSV for the Owner, the Owner's decisions (filled here), apply
    w.qfiles = {}
    for name, anchors in (("dev", w.anchors), ("frozen", w.frozen_anchors)):
        w.qfiles[name] = qs = _question_stage(w, name, anchors)
    w.queries = w.qfiles["dev"].queries
    w.topics = _question_stage(w, "topics", w.topic_anchors, kind="topic")
    w.topics_sha = w.topics.apply["out_sha256"]
    # 4
    w.dev = priv / "dev_manifest.json"
    rc, out, err = run(devset.main, ["build", "--records", w.records, "--manifest", w.manifest, "--expect-sha256", w.sha, "--seed", SEED,
                                     "--size", 40, "--queries", w.queries, "--out", w.dev, "--counts-out", priv / "dev_counts.json"])
    assert rc == 0, err
    w.step4 = last_json(out)
    w.dev_sha = w.step4["dev_manifest_sha256"]
    w.qa = priv / "frozen_qa_manifest.json"
    rc, out, err = run(frozen_qa.main, ["build", "--records", w.records, "--manifest", w.manifest, "--expect-sha256", w.sha, "--seed", MQA_SEED,
                                        "--size", 40, "--queries", w.qfiles["frozen"].queries, "--out", w.qa,
                                        "--counts-out", priv / "qa_counts.json"])
    assert rc == 0, err
    w.step4f = last_json(out)
    w.qa_sha = w.step4f["frozen_qa_manifest_sha256"]
    w.qa_items = priv / "frozen_qa_items.jsonl"
    rc, out, err = run(frozen_qa.main, ["items", "--manifest", w.manifest, "--expect-sha256", w.sha, "--qa-manifest", w.qa,
                                        "--expect-qa-sha256", w.qa_sha, "--out", w.qa_items])
    assert rc == 0, err
    w.step4i = last_json(out)
    # 2 (must-abstain): the authoring template beside the anchors, then 8: the Owner fills a few verified rows (here: synthetic ones)
    w.abstain_template = priv / "abstain_template.json"
    rc, out, err = run(must_abstain.main, ["template", "--manifest", w.manifest, "--expect-sha256", w.sha, "--records", w.records, "--rows", 6,
                                           "--out", w.abstain_template])
    assert rc == 0, err
    w.step2a = last_json(out)
    w.authored = priv / "abstain_authored.json"
    w.authored.write_text(json.dumps(_fill_abstain(w.abstain_template), indent=1), encoding="utf-8")
    # 10: check the Owner's file, then build the manifest from the memory-QA and dev manifests (size small enough for the synthetic data)
    w.abstain_check = priv / "abstain_check.json"
    rc, out, err = run(must_abstain.main, ["check", "--manifest", w.manifest, "--expect-sha256", w.sha, "--records", w.records, "--authored", w.authored,
                                           "--dev-manifest", w.dev, "--expect-dev-sha256", w.dev_sha, "--out", w.abstain_check])
    assert rc == 0, err
    w.step8a = last_json(out)
    w.abstain = priv / "abstain_manifest.json"
    rc, out, err = run(must_abstain.main, ["build", "--manifest", w.manifest, "--expect-sha256", w.sha, "--records", w.records, "--qa-manifest", w.qa,
                                           "--expect-qa-sha256", w.qa_sha, "--dev-manifest", w.dev, "--expect-dev-sha256", w.dev_sha,
                                           "--authored", w.authored, "--seed", ABSTAIN_SEED, "--size", ABSTAIN_SIZE, "--out", w.abstain])
    assert rc == 0, err
    w.step10a = last_json(out)
    w.abstain_sha = w.step10a["abstain_manifest_sha256"]
    # 4b: the Self-model brief, built from the Owner's pre-T text and sealed (the addendum's BRIEF_SHA)
    w.brief, w.brief_client = priv / "self_model_brief.txt", FakeBrief()
    rc, out, err = run(self_model_brief.main, ["build", "--records", w.records, "--manifest", w.manifest, "--expect-sha256", w.sha,
                                               "--max-cost-usd", 2, "--out", w.brief], client=w.brief_client)
    assert rc == 0, err
    w.step4b = last_json(out)
    w.brief_sha = w.step4b["brief_sha256"]
    # 5
    w.selection = priv / "selection"
    rc, out, err = run(rs.main, ["select", "--manifest", w.manifest, "--expect-sha256", w.sha, "--dev-manifest", w.dev, "--expect-dev-sha256", w.dev_sha,
                                 "--corpus", w.corpus, "--out", w.selection, "--resamples", 200, "--threads", 2, *PIN_ARGS],
                       embedder_factory=factory({}))
    assert rc == 0, err
    w.step5 = last_json(out)
    yield w
    mp.undo()


def test_freeze_input_turns_the_ingestion_output_into_the_two_files_the_chain_reads(early):
    assert early.step0["records"] == len(early.rows) and early.step0["unclassified"] == 0
    assert set(early.step0["by_relationship_class"]) == {CLASS_1, CLASS_2, OWN}
    posts = [h for h, r in early.rows.items() if r["source_kind"] == "linkedin_post"]
    assert early.step0["own_writing"] == len(posts) == 36
    # the style pool comes from the channel by the live Twin's grouping (Amendment 1f, decision 3), not one constant
    assert early.step0["by_style_pool"] == {"casual_chat": len(early.rows) - len(posts), "no_pool": len(posts)}
    cands = {c.content_hash: c for c in testset.load_candidates(early.records)}  # the freeze builder reads it
    corpus = {r["id"]: r for r in read_jsonl(early.corpus)}  # retrieval_select's corpus format
    assert set(cands) == set(corpus) == set(early.rows)
    one = next(iter(corpus.values()))
    assert {"id", "thread", "author", "text", "order", "event_date", "ts"} <= set(one)
    by_thread: dict[str, list] = {}
    for c in cands.values():
        by_thread.setdefault(c.thread, []).append(c)
    for c in cands.values():
        assert c.style_pool == strata.style_pool_of(c.channel) and c.author == early.rows[c.content_hash]["author"]
        assert (c.relationship_class == OWN) == (c.channel == "linkedin_post")
    for rs_ in by_thread.values():  # `order` is the store's order: (event_date, content_hash)
        assert [c.content_hash for c in sorted(rs_, key=lambda c: c.order)] == [c.content_hash for c in sorted(rs_, key=lambda c: (c.event_date, c.content_hash))]


def test_freeze_input_refuses_what_the_chain_could_not_use_and_never_overwrites(early, tmp_path):
    rows = read_jsonl(early.ingested)
    base = ["--owner-id", OWNER_A, "--candidates-out", tmp_path / "c.jsonl", "--corpus-out", tmp_path / "k.jsonl"]
    cases = {
        "naive": ([dict(rows[0], event_date="2026-01-03T10:00:00")], "time zone"),  # a replay's As-of date needs one
        "duplicate": ([rows[0], rows[0]], "duplicate"),
        "fields": ([{k: v for k, v in rows[0].items() if k != "quotable"}], "need "),
        "empty": ([], "no Records"),
    }
    for name, (bad, why) in cases.items():
        rc, _, err = run(freeze_input.main, ["--records", jsonl(tmp_path / f"{name}.jsonl", bad), *base])
        assert rc == 2 and why in err and "zq" not in err, (name, err)  # names the line, never the text
        assert not (tmp_path / "c.jsonl").exists()
    stranger = dict(rows[0], thread="Person-zzzzzzzz", author="Person-zzzzzzzz")  # in no relationship class of the config
    rc, out, _ = run(freeze_input.main, ["--records", jsonl(tmp_path / "s.jsonl", [stranger]), *base])
    assert rc == 0 and last_json(out)["unclassified"] == 1 and last_json(out)["by_relationship_class"] == {"unclassified": 1}
    rc, _, err = run(freeze_input.main, ["--records", early.ingested, *base])
    assert rc == 2 and not err.startswith("Traceback")  # an earlier output is never overwritten
    rc, _, err = run(freeze_input.main, ["--records", early.ingested, "--owner-id", OWNER_A, "--candidates-out", tmp_path / "same", "--corpus-out", tmp_path / "same"])
    assert rc == 2 and "two files" in err


def test_the_self_model_brief_is_built_from_the_owners_pre_t_text_and_chains_to_the_frozen_sha(early):
    meta = json.loads(self_model_brief.meta_path(early.brief).read_text(encoding="utf-8"))
    assert meta["frozen_manifest_sha256"] == early.sha and meta["t"] == T == early.step4b["t"] and meta["brief_sha256"] == early.brief_sha
    assert owner_only(early.brief)
    sent = "\n".join(c["messages"][0]["content"] for c in early.brief_client.calls)
    blocked = FrozenTestSet.load(early.manifest)
    owner_pre = {h: r for h, r in early.rows.items() if r["author"] == "owner" and r["event_date"][:7] < T}
    owner_post = {h: r for h, r in early.rows.items() if r["author"] == "owner" and r["event_date"][:7] >= T}
    assert owner_pre and owner_post
    assert not any(r["text"] in sent for r in owner_post.values())  # nothing at or after T was sent
    assert not any(r["text"] in sent for r in early.rows.values() if r["author"] != "owner")  # no Counterpart message either
    assert not any(early.rows[h]["text"] in sent for h in blocked.ids | blocked.context_ids if h in early.rows)  # nor a test item or its exchange
    assert any(r["text"] in sent for h, r in owner_pre.items() if not blocked.blocks(h))
    assert meta["inputs"]["excluded"]["at_or_after_t"] == len(owner_post) + sum(
        1 for r in early.rows.values() if r["author"] != "owner" and r["event_date"][:7] >= T)
    rc, out, err = run(self_model_brief.main, ["verify", "--brief", early.brief, "--expect-sha256", early.brief_sha])
    assert rc == 0 and last_json(out)["frozen_manifest_sha256"] == early.sha


def test_the_freeze_builder_refuses_the_raw_ingestion_file_and_says_what_to_run(early, capsys):
    with pytest.raises(SystemExit) as e:
        testset.main(["--records", str(early.ingested), "--counts-only"])
    assert e.value.code == 2 and "freeze_input" in capsys.readouterr().err


def test_the_frozen_manifest_is_what_the_addendum_publishes(early):
    m = json.loads(early.manifest.read_text(encoding="utf-8"))
    assert m["t"] == T and early.sha == manifest_hash(m) == hashlib.sha256(early.manifest.read_bytes()).hexdigest()
    assert load_verified(early.manifest, early.sha).sha256 == early.sha
    # every neighbour in a test item's exchange leaves with it, the ineligible reaction included (the CLI cuts units over every Record)
    frozen = FrozenTestSet.load(early.manifest)
    for it in m["items"]:
        for rid in it["record_ids"]:
            mates = {h for h, k in early.burst.items() if k == early.burst[rid]} - {rid}
            assert mates <= set(it["context_ids"]), "a neighbour of a test item is not in its context_ids"
            assert all(frozen.blocks(x) for x in mates)
    ineligible = [h for h, r in early.rows.items() if r["text"] == "ok sure"]
    assert any(frozen.blocks(h) for h in ineligible)  # at least one reaction sits in a test item's exchange


def test_style_items_are_the_owners_own_words_and_never_a_counterparts(early):
    """Amendment 1f: decision 1 (a style item's Record is an Owner reply with a prompt), decision 2 (own writing becomes
    `style_topic`), decision 3 (the pool stratum is the channel's)."""
    m = json.loads(early.manifest.read_text(encoding="utf-8"))
    assert m["version"] == testset.MANIFEST_VERSION
    kinds = {it["kind"] for it in m["items"]}
    assert kinds == {testset.KIND, testset.STYLE_TOPIC_KIND}
    counterpart = {h for h, r in early.rows.items() if r["author"] != "owner"}
    assert counterpart and not counterpart & {i for it in m["items"] for i in it["record_ids"]}  # never a Counterpart's message
    records = read_jsonl(early.records)
    threads: dict[str, list] = {}
    for r in records:
        threads.setdefault(r["thread"], []).append(r)
    for it in m["items"]:
        (rid,) = it["record_ids"]
        row = early.rows[rid]
        assert row["author"] == "owner"
        assert it["strata"]["style_pool"] == strata.style_pool_of(row["source_kind"]) or it["strata"]["style_pool"] == "*"
        if it["kind"] == testset.STYLE_TOPIC_KIND:
            assert row["source_kind"] == "linkedin_post" and it["strata"]["relationship_class"] == OWN
        else:
            prompt = testset.nearest_prompt(next(r["order"] for r in records if r["content_hash"] == rid), threads[row["thread"]])
            assert prompt is not None and prompt["author"] != "owner"  # the Counterpart message `replay items` will send
    frame = m["frame"]
    assert frame["excluded"]["not_owner"] > 0 and frame["by_kind"][testset.STYLE_TOPIC_KIND] == 36
    # T was judged on the frame: the counts table counts only Records that can become items
    cands = testset.load_candidates(early.records)
    table = testset.count_table(testset.style_frame(cands, min_tokens=3).items)
    assert sum(n for row in table.values() for n in row.values()) == frame["in_frame"]
    assert testset.choose_t(table, floor=FLOOR, last_month_complete=True, required=(CLASS_1, CLASS_2, OWN)).t == m["t"] == T


def test_the_dev_anchors_and_dev_manifest_chain_to_the_frozen_manifest(early):
    assert early.step2["frozen_manifest_sha256"] == early.sha and early.step2["t"] == T
    anchors = read_jsonl(early.anchors)
    assert anchors and all("text" not in a for a in anchors)  # ids and strata only
    dev = json.loads(early.dev.read_text(encoding="utf-8"))
    assert early.step4["frozen_manifest_sha256"] == dev["frozen_manifest_sha256"] == early.sha
    assert early.dev_sha == manifest_hash(dev) and dev["t"] == T
    spanning = next(h for h, k in early.burst.items() if k[1] == "span" and early.rows[h]["author"] != "owner")  # the 30 September message
    ex = dev["excluded"]
    assert ex["exchange_at_or_after_t"] + ex["exchange_blocked"] + ex["blocked"] >= 1  # left out, whichever rule caught it
    assert spanning not in {a["record_id"] for a in anchors}
    frozen = FrozenTestSet.load(early.manifest)
    for it in dev["items"]:
        ids = it["record_ids"] + it["context_ids"]
        assert not any(frozen.blocks(i) for i in ids) and early.rows[it["record_ids"][0]]["event_date"] < "2026-10"
    assert {a["record_id"] for a in anchors} >= {i for it in dev["items"] for i in it["record_ids"]}  # build draws the same anchors


def test_the_question_tools_chain_both_sets_to_their_manifests(early):
    anchors = {"dev": read_jsonl(early.anchors), "frozen": read_jsonl(early.frozen_anchors)}
    frozen = FrozenTestSet.load(early.manifest)
    assert early.step2f["frozen_manifest_sha256"] == early.sha and early.step2f["t"] == T
    assert all(frozen.contains(a["record_id"]) for a in anchors["frozen"])  # frozen memory-QA anchors are the manifest's own test items
    assert not any(frozen.blocks(a["record_id"]) for a in anchors["dev"])  # dev anchors are nowhere near them
    for name, files in early.qfiles.items():
        n = len(anchors[name])
        assert files.draft["this_run"]["drafted"] == files.draft["status"]["ok"] == files.draft["anchors"] == n and files.draft["spent_usd"] > 0 and len(files.fake.of("question")) == n  # FakeAnthropic only
        assert files.review_out["rows"] == n
        c = files.filled_counts  # the apply summary's counts are what the Owner filled in
        assert (files.apply["approved"], files.apply["edited"], files.apply["rejected"], files.apply["unreviewed"]) == \
            (c["approved"], c["edited"], c["rejected"], c["unreviewed"])
        assert files.apply["queries"] == n - 2 and files.apply["invalid"] == 0 and files.apply["prompt_sha256"] == questions.PROMPT_SHA256
        summary = json.loads(Path(str(files.queries) + ".summary.json").read_text(encoding="utf-8"))
        assert summary["sets"] == [name] and summary["queries"] == n - 2
        queries = read_jsonl(files.queries)
        assert {q["decision"] for q in queries} == {"approved", "edited"} and len(queries) == n - 2
        assert any(q["query"] == "which plans did we settle for the weekend" for q in queries)  # the Owner's wording wins
        assert not {q["record_id"] for q in queries} - {a["record_id"] for a in anchors[name]}
        for p in (files.drafts, files.review, files.queries, Path(str(files.queries) + ".summary.json")):
            assert owner_only(p), p
    for p in (early.anchors, early.frozen_anchors, early.dev, early.qa, early.qa_items, early.topic_anchors):
        assert owner_only(p), p


def test_own_writing_gets_owner_approved_topics_that_replay_items_sends(early, tmp_path):
    """Amendment 1f, decision 2: topic-anchors -> draft (topic kind) -> review -> the Owner's decisions -> apply -> replay items."""
    m = json.loads(early.manifest.read_text(encoding="utf-8"))
    topic_items = [it for it in m["items"] if it["kind"] == testset.STYLE_TOPIC_KIND]
    anchors = read_jsonl(early.topic_anchors)
    assert early.step2t["frozen_manifest_sha256"] == early.sha and early.step2t["anchors"] == len(topic_items) == len(anchors) >= 5
    assert {a["record_id"] for a in anchors} == {it["record_ids"][0] for it in topic_items} and all("text" not in a for a in anchors)
    t = early.topics
    n = len(anchors)
    assert t.draft["prompt_kind"] == "topic" and t.draft["prompt_sha256"] == questions.TOPIC_PROMPT_SHA256 != questions.PROMPT_SHA256
    assert t.draft["status"]["ok"] == n and len(t.fake.of("topic")) == n and t.fake.of("question") == []
    assert all("<writing>" in c["messages"][0]["content"] for c in t.fake.of("topic"))
    assert t.review_out["rows"] == n and t.review_out["prompt_kind"] == "topic"
    c = t.filled_counts
    assert (t.apply["approved"], t.apply["edited"], t.apply["rejected"], t.apply["unreviewed"]) == (c["approved"], c["edited"], c["rejected"], c["unreviewed"])
    assert t.apply["prompt_kind"] == "topic" and t.apply["max_shared_run"] == questions.TOPIC_MAX_SHARED_RUN
    topics = read_jsonl(t.queries)
    assert len(topics) == n - 2 and all(set(x) == {"record_id", "topic", "decision"} for x in topics)
    assert early.topics_sha == hashlib.sha256(t.queries.read_bytes()).hexdigest()  # the sha256 the addendum publishes
    assert any(x["topic"] == EDITED["topic"] for x in topics)  # the Owner's wording wins
    for p in (t.drafts, t.review, t.queries, Path(str(t.queries) + ".summary.json")):
        assert owner_only(p), p
    items = tmp_path / "items.jsonl"
    rc, out, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records,
                                 "--topics", t.queries, "--expect-topics-sha256", early.topics_sha, "--out", items])
    assert rc == 0, err
    built = read_jsonl(items)
    by_rid = {b["record_ids"][0]: b for b in built}
    approved = {x["record_id"]: x["topic"] for x in topics}
    for it in topic_items:
        rid = it["record_ids"][0]
        if rid in approved:
            b = by_rid[rid]
            assert b["kind"] == testset.STYLE_TOPIC_KIND and b["prompt_message"] == questions.topic_prompt("linkedin_post", approved[rid])
            assert b["prompt_message"].startswith("Write a LinkedIn post about ") and b["as_of"] == early.rows[rid]["event_date"]
        else:
            assert rid not in by_rid  # rejected or unreviewed: no prompt is guessed
    assert last_json(out)["skipped"]["no_topic"] == len(topic_items) - len(approved)
    assert not {early.rows[b["record_ids"][0]]["author"] for b in built} - {"owner"}  # every replayed style item is the Owner's
    # refusals: no topics file, a wrong topics sha256, a topics file naming a Record that is no style_topic item
    rc, _, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records, "--out", tmp_path / "a"])
    assert rc == 2 and "--topics" in err and not (tmp_path / "a").exists()
    rc, _, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records,
                               "--topics", t.queries, "--expect-topics-sha256", "0" * 64, "--out", tmp_path / "b"])
    assert rc == 2 and "refusing to run" in err and not (tmp_path / "b").exists()
    pairwise = next(it["record_ids"][0] for it in m["items"] if it["kind"] == testset.KIND)
    stray = jsonl(tmp_path / "stray.jsonl", [{"record_id": pairwise, "topic": "a subject", "decision": "approved"}])
    rc, _, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records,
                               "--topics", stray, "--expect-topics-sha256", hashlib.sha256(stray.read_bytes()).hexdigest(), "--out", tmp_path / "c"])
    assert rc == 2 and "not a style_topic item" in err and pairwise not in err
    rc, _, err = run(questions.main, ["topic-anchors", "--manifest", early.manifest, "--expect-sha256", "1" * 64, "--out", tmp_path / "ta"])
    assert rc == 2 and "refusing to run" in err and not (tmp_path / "ta").exists()


def test_the_frozen_memory_qa_manifest_carries_the_frozen_sha_and_feeds_describe_frozen(early):
    qa = json.loads(early.qa.read_text(encoding="utf-8"))
    assert qa["frozen_manifest_sha256"] == early.step4f["frozen_manifest_sha256"] == early.sha and qa["t"] == T
    assert early.qa_sha == manifest_hash(qa) == hashlib.sha256(early.qa.read_bytes()).hexdigest() != early.sha != early.dev_sha
    n_queries = early.qfiles["frozen"].apply["queries"]
    assert len(qa["items"]) == early.step4f["items"] == n_queries and qa["no_query"] == early.step4f["no_query"] == len(read_jsonl(early.frozen_anchors)) - n_queries
    dev = json.loads(early.dev.read_text(encoding="utf-8"))
    assert len(dev["items"]) == n_dev(early) and dev["no_query"] == len(read_jsonl(early.anchors)) - n_dev(early)
    assert early.qa_sha != early.dev_sha  # three different fingerprints, as the addendum's table lists them
    frozen = FrozenTestSet.load(early.manifest)
    items = read_jsonl(early.qa_items)
    assert early.step4i["qa_manifest_sha256"] == early.qa_sha and len(items) == len(qa["items"]) > 0
    assert all(set(i) == {"item_id", "query", "relevant"} and i["relevant"] and all(frozen.contains(r) for r in i["relevant"]) for i in items)


def test_the_must_abstain_template_check_and_build_chain_to_the_frozen_manifests(early, tmp_path):
    """Runbook steps 2, 8 and 10 for H3a: the template, the Owner's verified rows, `check`, then `build` from the memory-QA and dev manifests."""
    tpl = json.loads(early.abstain_template.read_text(encoding="utf-8"))
    frozen = FrozenTestSet.load(early.manifest)
    assert early.step2a["rows"] == len(tpl["items"]) == 6 and early.step2a["source_candidates"] == len(tpl["source_candidates"]) > 0
    assert tpl["frozen_manifest_sha256"] == early.sha and tpl["t"] == T and all(frozen.contains(c["record_id"]) for c in tpl["source_candidates"])
    assert all(c["event_date"][:7] >= T for c in tpl["source_candidates"]) and all(not r["owner_verified"] for r in tpl["items"])
    authored_sha = hashlib.sha256(early.authored.read_bytes()).hexdigest()
    check = json.loads(early.abstain_check.read_text(encoding="utf-8"))
    assert check == early.step8a and check["authored_sha256"] == authored_sha and check["dev_checked"] is True
    assert check["verified"] == 2 and check["blank"] == 4 and check["by_kind"] == {"historical_state": 1, "pre_knowledge": 1}
    m = json.loads(early.abstain.read_text(encoding="utf-8"))
    assert early.abstain_sha == manifest_hash(m) == hashlib.sha256(early.abstain.read_bytes()).hexdigest()
    assert len({early.abstain_sha, early.qa_sha, early.dev_sha, early.sha}) == 4  # the fourth fingerprint of the day
    assert early.step10a["frozen_manifest_sha256"] == m["frozen_manifest_sha256"] == early.sha and m["t"] == T
    assert m["qa_manifest_sha256"] == early.qa_sha and m["dev_manifest_sha256"] == early.dev_sha and m["authored_sha256"] == authored_sha
    assert m["seed"] == early.step10a["seed"] == ABSTAIN_SEED and m["size"] == early.step10a["size"] == ABSTAIN_SIZE
    kinds = early.step10a["by_kind"]
    assert set(kinds) == set(must_abstain.KINDS) and all(kinds.values()) and sum(kinds.values()) == early.step10a["items"] == len(m["items"])
    assert early.step10a["items"] == m["size"] - early.step10a["shortfall"] + early.step10a["over"]  # a lifted floor can put the count over the size
    assert owner_only(early.abstain) and early.abstain.parent == early.priv
    text = early.abstain.read_text(encoding="utf-8")
    assert not any(r["text"] in text for r in early.rows.values()) and "placeholder" not in text  # ids, digests and counts, never text
    # a size beyond what the synthetic data holds is a reported shortfall, not an error
    rc, out, err = run(must_abstain.main, ["build", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records,
                                           "--qa-manifest", early.qa, "--expect-qa-sha256", early.qa_sha, "--dev-manifest", early.dev,
                                           "--expect-dev-sha256", early.dev_sha, "--authored", early.authored, "--seed", ABSTAIN_SEED, "--size", 5000,
                                           "--out", early.priv / "abstain_manifest_big.json"])
    assert rc == 0, err
    assert last_json(out)["shortfall"] > 0 and last_json(out)["abstain_manifest_sha256"] != early.abstain_sha
    # an unverified row refuses the file; a wrong sha256 and an overwrite are refused
    bad = json.loads(early.authored.read_text(encoding="utf-8"))
    bad["items"][0]["owner_verified"] = False
    unverified = tmp_path / "unverified.json"
    unverified.write_text(json.dumps(bad), encoding="utf-8")
    rc, _, err = run(must_abstain.main, ["check", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records,
                                         "--authored", unverified, "--out", tmp_path / "c.json"])
    assert rc == 2 and not (tmp_path / "c.json").exists() and "zq" not in err
    rc, _, _ = run(must_abstain.main, ["template", "--manifest", early.manifest, "--expect-sha256", "0" * 64, "--records", early.records,
                                       "--out", tmp_path / "t.json"])
    assert rc == 2 and not (tmp_path / "t.json").exists()
    rc, _, _ = run(must_abstain.main, ["template", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records,
                                       "--out", early.abstain_template])
    assert rc == 2


def n_dev(early) -> int:
    return early.qfiles["dev"].apply["queries"]


def test_frozen_qa_build_and_items_refuse_the_wrong_sha_and_a_stranger(early, tmp_path):
    base = ["--records", early.records, "--manifest", early.manifest, "--seed", MQA_SEED, "--size", 40, "--queries", early.qfiles["frozen"].queries]
    rc, _, err = run(frozen_qa.main, ["build", *base, "--expect-sha256", "0" * 64, "--out", tmp_path / "qa.json"])
    assert rc == 2 and "refusing to run" in err and not (tmp_path / "qa.json").exists()  # the wrong --expect-sha256
    rc, _, err = run(frozen_qa.main, ["build", *base, "--expect-sha256", early.sha, "--out", early.qa])
    assert rc == 2  # never overwrites the manifest whose sha256 was published
    rc, _, err = run(frozen_qa.main, ["build", *base[:6], "--queries", early.qfiles["dev"].queries, "--expect-sha256", early.sha, "--out", tmp_path / "x.json"])
    assert rc == 2 and not (tmp_path / "x.json").exists()  # the dev set's questions name no frozen anchor
    items = ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--qa-manifest", early.qa]
    rc, _, err = run(frozen_qa.main, [*items, "--expect-qa-sha256", "1" * 64, "--out", tmp_path / "i.jsonl"])
    assert rc == 2 and "refusing to run" in err and not (tmp_path / "i.jsonl").exists()  # the wrong memory-QA sha256
    rc, _, err = run(frozen_qa.main, ["items", "--manifest", early.manifest, "--expect-sha256", "0" * 64, "--qa-manifest", early.qa,
                                      "--expect-qa-sha256", early.qa_sha, "--out", tmp_path / "i2.jsonl"])
    assert rc == 2 and not (tmp_path / "i2.jsonl").exists()  # the wrong frozen sha256
    rc, _, err = run(frozen_qa.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--qa-manifest", early.dev,
                                      "--expect-qa-sha256", early.dev_sha, "--out", tmp_path / "i3.jsonl"])
    assert rc == 2 and not (tmp_path / "i3.jsonl").exists()  # the dev manifest is not a frozen memory-QA manifest


def test_questions_apply_refuses_a_review_with_no_decision_and_draft_refuses_over_the_cap(early, tmp_path):
    q = early.qfiles["dev"]
    rc, _, err = run(questions.main, ["apply", "--review", q.review, "--drafts", q.drafts, "--out", tmp_path / "none.jsonl"])
    assert rc == 2 and not (tmp_path / "none.jsonl").exists()  # an unfilled review has nothing to write
    fake = FakeAnthropic()
    rc, _, err = run(questions.main, ["draft", "--anchors", early.anchors, "--records", early.records, "--set", "dev", "--max-cost-usd", "0.0001",
                                      "--out", tmp_path / "d.jsonl"], client=fake)
    assert rc == 3 and fake.of("question") == []  # fails closed before the first call


def test_the_selection_report_names_both_fingerprints_and_a_winner(early):
    report = json.loads((early.selection / rs.JSON_NAME).read_text(encoding="utf-8"))
    assert report["frozen_manifest_sha256"] == early.sha and report["dev_manifest_sha256"] == early.dev_sha
    assert report["selected_on"] == "dev" and report["status"] == "result" and len(report["cells"]) == 9
    assert report["decision"]["winner"]["dev_manifest_sha256"] == early.dev_sha
    assert report["decision"]["embed_model"] in WINNER_MODELS
    assert early.step5["winner"]["model"] == report["decision"]["embed_model"]
    assert report["corpus_dropped"]["at_or_after_t"] > 0 and report["corpus_dropped"]["blocked"] > 0  # post-T and blocked Records never embedded


# --- refusals at each stage boundary (no database) ---------------------------------------------------------------------

def test_every_step_refuses_to_write_inside_the_public_repo(early, tmp_path):
    inside = REPO / "core" / "rehearsal-must-not-exist"
    base = ["--records", early.records, "--manifest", early.manifest, "--expect-sha256", early.sha, "--seed", SEED]
    attempts = [
        (freeze_input.main, ["--records", early.ingested, "--owner-id", OWNER_A, "--candidates-out", inside / "c.jsonl", "--corpus-out", tmp_path / "k.jsonl"]),
        (devset.main, ["anchors", *base, "--out", inside / "a.jsonl"]),
        (rs.main, ["select", "--manifest", early.manifest, "--expect-sha256", early.sha, "--dev-manifest", early.dev, "--expect-dev-sha256", early.dev_sha,
                   "--corpus", early.corpus, "--out", inside], dict(embedder_factory=factory({}))),
        (rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records, "--out", inside / "i.jsonl"]),
        (frozen_qa.main, ["anchors", *base, "--out", inside / "fa.jsonl"]),
        (questions.main, ["review", "--drafts", early.qfiles["dev"].drafts, "--records", early.records, "--out", inside / "r.csv"]),
        (questions.main, ["apply", "--review", early.qfiles["dev"].filled, "--drafts", early.qfiles["dev"].drafts, "--out", inside / "q.jsonl"]),
        (questions.main, ["topic-anchors", "--manifest", early.manifest, "--expect-sha256", early.sha, "--out", inside / "ta.jsonl"]),
        (questions.main, ["apply", "--review", early.topics.filled, "--drafts", early.topics.drafts, "--out", inside / "t.jsonl"]),
        (grader.main, ["h2b-sheet", "--results", early.records, "--sheet-out", inside / "s.jsonl", "--key-out", tmp_path / "k.jsonl"]),
        (self_model_brief.main, ["build", "--records", early.records, "--manifest", early.manifest, "--expect-sha256", early.sha, "--max-cost-usd", 2,
                                 "--out", inside / "b.txt"], dict(client=early.brief_client)),
    ]
    for main, argv, *kw in attempts:
        rc, _, err = run(main, argv, **(kw[0] if kw else {}))
        assert rc == 2 and "public repo" in err, (main.__module__, err)
    rc, _, err = run(testset.main, ["--records", early.records, "--out", inside / "m.json", "--seed", 1])
    assert rc == 2 and "public repo" in err
    assert not inside.exists()


def test_devset_refuses_a_missing_manifest_a_wrong_sha_and_an_existing_output(early, tmp_path):
    base = ["--records", early.records, "--manifest", early.manifest, "--expect-sha256", early.sha, "--seed", SEED, "--size", 40]
    rc, _, err = run(devset.main, ["anchors", *base[:2], *base[2:4], "--manifest", tmp_path / "none.json", "--expect-sha256", early.sha, "--seed", 1, "--out", tmp_path / "a"])
    assert rc == 2 and "cannot be read" in err
    wrong = "0" * 64
    rc, _, err = run(devset.main, ["anchors", "--records", early.records, "--manifest", early.manifest, "--expect-sha256", wrong, "--seed", 1, "--out", tmp_path / "a"])
    assert rc == 2 and "refusing to run" in err and not (tmp_path / "a").exists()
    rc, _, err = run(devset.main, ["anchors", *base, "--out", early.anchors])
    assert rc == 2  # never overwrites the anchors a question set was drafted against
    rc, _, err = run(devset.main, ["anchors", "--records", early.ingested, "--manifest", early.manifest, "--expect-sha256", early.sha, "--seed", 1,
                                   "--out", tmp_path / "b"])
    assert rc == 2 and "freeze_input" in err  # the raw ingestion file is not a candidates file


def test_devset_build_refuses_questions_that_do_not_fit(early, tmp_path):
    base = ["--records", early.records, "--manifest", early.manifest, "--expect-sha256", early.sha, "--seed", SEED, "--size", 40]
    anchors = read_jsonl(early.anchors)
    rc, _, err = run(devset.main, ["build", *base, "--queries", jsonl(tmp_path / "none.jsonl", [{"record_id": "ff" * 32, "query": "q"}]), "--out", tmp_path / "d1"])
    assert rc == 2 and "no dev anchor has a question" in err
    dup = [{"record_id": anchors[0]["record_id"], "query": "a b c"}] * 2
    rc, _, err = run(devset.main, ["build", *base, "--queries", jsonl(tmp_path / "dup.jsonl", dup), "--out", tmp_path / "d2"])
    assert rc == 2 and "second question" in err
    rc, _, err = run(devset.main, ["build", *base, "--queries", early.queries, "--seed", SEED + 1, "--out", tmp_path / "d3"])
    assert rc == 0  # a different seed draws other anchors: the questions for the first draw cover only some of them,
    other = json.loads((tmp_path / "d3").read_text(encoding="utf-8"))
    assert other["no_query"] > 0 and other["seed"] == SEED + 1  # and the leftovers are counted, not guessed


def test_select_refuses_the_wrong_dev_sha_another_freezes_dev_set_and_an_overlap(early, tmp_path):
    def select(dev, dev_sha, out, manifest=None, sha=None):
        return run(rs.main, ["select", "--manifest", manifest or early.manifest, "--expect-sha256", sha or early.sha, "--dev-manifest", dev,
                             "--expect-dev-sha256", dev_sha, "--corpus", early.corpus, "--out", out, "--resamples", 10], embedder_factory=factory({}))

    rc, _, err = select(early.dev, "1" * 64, tmp_path / "o1")
    assert rc == 2 and "hashes to" in err and not (tmp_path / "o1").exists()
    rc, _, err = select(tmp_path / "missing.json", early.dev_sha, tmp_path / "o2")
    assert rc == 2 and "cannot be read" in err
    # a second freeze (another seed) is another manifest; the dev set drawn beside the first names the first's sha256
    other_m = tmp_path / "frozen2.json"
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        testset.main(["--records", str(early.records), "--out", str(other_m), "--seed", str(SEED + 5), "--floor", str(FLOOR), "--total", "24",
                      "--last-month-complete",
                      "--roster", str(early.roster)])
    other_sha = re.search(r"sha256 = ([0-9a-f]{64})", buf.getvalue()).group(1)
    assert other_sha != early.sha
    rc, _, err = select(early.dev, early.dev_sha, tmp_path / "o3", manifest=other_m, sha=other_sha)
    assert rc == 2 and "another frozen manifest" in err
    # overlap: put a test item's Record into the dev set (re-hashed, so only the overlap check can catch it)
    dev = json.loads(early.dev.read_text(encoding="utf-8"))
    frozen_id = json.loads(early.manifest.read_text(encoding="utf-8"))["items"][0]["record_ids"][0]
    dev["items"][0]["record_ids"] = [frozen_id]
    forged = tmp_path / "forged.json"
    forged.write_bytes(testset.canonical_bytes(dev))
    rc, _, err = select(forged, manifest_hash(dev), tmp_path / "o4")
    assert rc == 2 and "blocked by the frozen manifest" in err and frozen_id not in err and not (tmp_path / "o4").exists()
    # the frozen set never selects: describe-frozen cannot run first
    rc, _, err = run(rs.main, ["describe-frozen", "--manifest", early.manifest, "--expect-sha256", early.sha, "--corpus", early.corpus,
                               "--out", tmp_path / "o5"], embedder_factory=factory({}))
    assert rc == 2 and "--selection-report" in err
    other_sel = tmp_path / "sel-of-other-freeze"
    rc, _, err = run(rs.main, ["select", "--manifest", early.manifest, "--expect-sha256", early.sha, "--dev-manifest", early.dev,
                               "--expect-dev-sha256", early.dev_sha, "--corpus", early.corpus, "--out", other_sel, "--resamples", 10],
                     embedder_factory=factory({}))
    assert rc == 0
    report = json.loads((other_sel / rs.JSON_NAME).read_text(encoding="utf-8"))
    report["frozen_manifest_sha256"] = "b" * 64  # a selection made beside another frozen manifest
    (tmp_path / "moved.json").write_text(json.dumps(report), encoding="utf-8")
    rc, _, err = run(rs.main, ["describe-frozen", "--manifest", early.manifest, "--expect-sha256", early.sha, "--corpus", early.corpus,
                               "--selection-report", tmp_path / "moved.json", "--out", tmp_path / "o6", "--items", early.queries],
                     embedder_factory=factory({}))
    assert rc == 2


def test_replay_items_refuses_a_wrong_sha_and_run_refuses_another_freezes_results_file(early, tmp_path, monkeypatch):
    monkeypatch.setenv("SPLINTER_VAULT_INDEX", "none")
    rc, _, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", "0" * 64, "--records", early.records, "--out", tmp_path / "i.jsonl"])
    assert rc == 2 and "refusing to run" in err
    items = tmp_path / "items.jsonl"
    rc, out, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records,
                                 "--topics", early.topics.queries, "--expect-topics-sha256", early.topics_sha, "--out", items])
    assert rc == 0, err
    built = last_json(out)
    assert built["items"] > 0
    prior = tmp_path / "results.jsonl"  # a results file of another freeze
    prior.write_text(json.dumps({"item_id": "x", "manifest_sha256": "c" * 64, "reply_text": "r", "evidence_lines": [], "claim_checks": []}) + "\n",
                     encoding="utf-8")
    claims_json = jsonl(tmp_path / "claims.json", [{"role": "authenticated"}])
    rc, _, err = run(rp.main, ["run", "--manifest", early.manifest, "--expect-sha256", early.sha, "--items", items, "--owner-id", OWNER_A,
                               "--claims-json", claims_json, "--roster", early.roster, "--out", prior],
                     backend_factory=lambda: SimpleNamespace(replay=lambda item: {}))
    assert rc == 2 and "another frozen manifest" in err
    ids = {i["item_id"] for i in read_jsonl(items)}
    assert ids and all(set(i["record_ids"]) <= FrozenTestSet.load(early.manifest).ids for i in read_jsonl(items))  # only test items are replayed


def test_the_grader_grades_one_freeze_at_a_time(tmp_path):
    def res(item, sha):
        return {"item_id": item, "run_id": "r", "manifest_sha256": sha, "reply_text": "r", "evidence_lines": ["l"], "claim_checks": [],
                "prompt_message": "p", "guard_outcome": "ok", "step_down": False}

    mixed = jsonl(tmp_path / "mixed.jsonl", [res("a", "1" * 64), res("b", "2" * 64)])
    rc, _, err = run(grader.main, ["h2b-sheet", "--results", mixed, "--sheet-out", tmp_path / "s", "--key-out", tmp_path / "k"])
    assert rc == 2 and "several frozen manifests" in err and not (tmp_path / "s").exists()


# --- the database half: re-embed, replay, grade, export -----------------------------------------------------------------

DB = pytest.mark.needs_pgvector_08


def _db_world(db_url, early):
    """Load the synthetic Owner's Records into Postgres (as ingestion's `load` would) and embed them once under a model that is
    not the winner, as the index is before S9 runs."""
    psycopg = pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
    from splinter.privacy.process import RecordOut
    from splinter.store.postgres import PostgresRecordStore

    recs = [RecordOut(r["source_kind"], datetime.fromisoformat(r["event_date"]), r["author"], r["thread"], r["text"], r["quotable"],
                      r["trainable"], bytes.fromhex(r["content_hash"])) for r in early.rows.values()]
    with psycopg.connect(db_url, autocommit=True) as c:
        store = PostgresRecordStore(c, OWNER_A, embedder=FakeEmbedder("fake/before-s9"))
        store.write_records(recs)
        store.build_index(FakeEmbedder("fake/before-s9"))  # the index as it was before the freeze: every unit embedded
    return psycopg


def _served(config):
    e = FakeEmbedder(config.embed_model)
    e.revision = config.embed_revision  # the live loader's embedder carries the revision it loaded
    return e


@DB
def test_the_whole_chain_from_freeze_to_export(early, db_url, tmp_path, monkeypatch):
    pytest.importorskip("starlette", reason="the replay needs the `serve` extra: pip install -e '.[serve]'")
    pytest.importorskip("anthropic", reason="the replay needs the `serve` extra: pip install -e '.[serve]'")
    from pg_harness import claims
    from splinter.store import embedding as emb
    from splinter.feedback import export as exp
    from twin_ask_fixtures import FakeAnthropic, contract, evidence_labels

    psycopg = _db_world(db_url, early)
    monkeypatch.setenv("DATABASE_URL", db_url)
    priv = early.priv
    report = json.loads((early.selection / rs.JSON_NAME).read_text(encoding="utf-8"))
    winner = report["decision"]["embed_model"]

    # 6. set `[embedding] model` to the winner (the Owner edits the config file), then re-embed with the frozen manifest and swap
    toml = early.cfg / f"{OWNER_A}.toml"
    text = toml.read_text(encoding="utf-8")
    edited = re.sub(r'(?m)^(\[embedding\][^\[]*?^model\s*=\s*)"[^"]*"', lambda m: m.group(1) + f'"{winner}"', text, count=1, flags=re.S)
    assert edited.count(winner) >= 1
    toml.write_text(edited.replace(f'model = "{winner}"', f'model = "{winner}"\nrevision = "{REVISION}"', 1), encoding="utf-8")  # the pin goes with the model
    report_path = early.selection / rs.JSON_NAME
    rc, out, err = run(emb.main, ["--owner-id", OWNER_A, "--check-pin", "--selection-report", report_path])
    assert rc == 0, err
    assert last_json(out) == {"model": winner, "pin": "matches", "revision": REVISION}
    toml.write_text(toml.read_text(encoding="utf-8").replace(REVISION, "d4" * 20), encoding="utf-8")  # a pin that is not the selection's is refused
    rc, _, err = run(emb.main, ["--owner-id", OWNER_A, "--frozen", early.manifest, "--expect-sha256", early.sha, "--selection-report", report_path, "--swap"],
                     embedder_factory=FakeEmbedder)
    assert rc == 2 and "not the selection's" in err
    toml.write_text(toml.read_text(encoding="utf-8").replace("d4" * 20, REVISION), encoding="utf-8")
    base = ["--owner-id", OWNER_A, "--frozen", early.manifest, "--expect-sha256", early.sha]
    rc, _, err = run(emb.main, [*base[:2], "--frozen", tmp_path / "missing.json", "--expect-sha256", "0" * 64, "--swap"], embedder_factory=FakeEmbedder)
    assert rc == 2 and "cannot be read" in err  # a missing manifest is refused
    rc, _, err = run(emb.main, [*base[:4], "--expect-sha256", "0" * 64, "--swap"], embedder_factory=FakeEmbedder)
    assert rc == 2 and "refusing to run" in err  # a wrong sha256 is refused
    with psycopg.connect(db_url, autocommit=True) as c:
        before = c.execute("select count(*) from records.unit where embedding is not null").fetchone()[0]
    seen = []

    def pinned(model, revision=None):  # a fake loader that records the revision it is asked for, and carries it like the real one
        seen.append((model, revision))
        e = FakeEmbedder(model)
        e.revision = revision
        return e

    rc, out, err = run(emb.main, [*base, "--selection-report", report_path, "--swap"], embedder_factory=pinned)
    assert rc == 0, err
    step6 = last_json(out)
    assert seen == [(winner, REVISION)] and step6["revision"] == REVISION  # loaded at the pin, and the output says so
    assert step6["frozen_manifest_sha256"] == early.sha and step6["model"] == winner
    assert step6["swapped"] > 0 and step6["cleared"] > 0 and step6["blocked"] > 0  # test items' units lost the vector they had before the freeze
    assert set(step6["live_models"]) == {winner}  # the live column is one model
    frozen = FrozenTestSet.load(early.manifest)
    with psycopg.connect(db_url, autocommit=True) as c:
        after = c.execute("select count(*) from records.unit where embedding is not null").fetchone()[0]
        assert after == before - step6["cleared"] and after > 0
        leaked = [bytes(i).hex() for (ids,) in c.execute("select record_ids from records.unit where embedding is not null") for i in ids
                  if frozen.blocks(bytes(i).hex())]
        assert leaked == []  # no unit holding a test item or a neighbour has a vector
    rc, out, _ = run(emb.main, [*base, "--swap"], embedder_factory=pinned)
    assert rc == 0 and last_json(out)["embedded"] == 0 and last_json(out)["staged"] == 0 and last_json(out)["swapped"] == 0  # idempotent

    # 7. describe the frozen set from `frozen_qa items`: the selection report's sha256 and the dev set's flow through
    frozen_items = early.qa_items  # `frozen_qa items`: the verified memory-QA manifest's {item_id, query, relevant} lines
    rc, out, err = run(rs.main, ["describe-frozen", "--manifest", early.manifest, "--expect-sha256", early.sha, "--corpus", early.corpus,
                                 "--items", frozen_items, "--selection-report", early.selection / rs.JSON_NAME, "--out", priv / "frozen-descriptive",
                                 "--resamples", 100, "--threads", 2], embedder_factory=factory({}))
    assert rc == 0, err
    described = json.loads((priv / "frozen-descriptive" / rs.FROZEN_JSON_NAME).read_text(encoding="utf-8"))
    selection_sha = hashlib.sha256((early.selection / rs.JSON_NAME).read_bytes()).hexdigest()
    assert described["status"] == rs.DESCRIPTIVE and described["decision"] is None
    assert described["frozen_manifest_sha256"] == early.sha and described["dev_manifest_sha256"] == early.dev_sha
    assert [m["revision"] for m in described["models"]] == [REVISION] * len(WINNER_MODELS)  # describe-frozen reuses the selection's pins
    assert described["selection"]["selection_report_sha256"] == selection_sha and described["selection"]["winner"]["model"] == report["decision"]["winner"]["model"]

    # 8. replay: items from the manifest and the Records, then each item through the live AskService (`_build_service`, Anthropic faked)
    items = priv / "replay_items.jsonl"
    rc, out, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records,
                                 "--topics", early.topics.queries, "--expect-topics-sha256", early.topics_sha, "--out", items])
    assert rc == 0, err
    n_items = last_json(out)["items"]
    assert n_items > 0 and last_json(out)["by_kind"][testset.STYLE_TOPIC_KIND] > 0  # own-writing items replay from their topics
    unsupported = "I sailed across the bay on a paper boat"

    def cite_first(kw):
        label, line = next(iter(evidence_labels(kw).items()))
        return contract("grounded", claims=[(line.split(": ", 1)[1], [label])])

    client = FakeAnthropic(gen=[contract("first", claims=[(unsupported, [])]), cite_first],
                           judge=lambda claim, lines: "supported" if any(claim in ln for ln in lines) else "unsupported")
    monkeypatch.setattr("anthropic.Anthropic", lambda *a, **k: client)
    monkeypatch.setattr(emb, "embedder_for", lambda config: _served(config))
    monkeypatch.setenv("SPLINTER_ALERT_FROM", "none")
    monkeypatch.setenv("SPLINTER_VAULT_INDEX", "none")
    reads = ["--roster", early.roster]  # the style and opinion replies of arms A2, A3 and A3o are read by others
    claims_json = priv / "owner_claims.json"
    claims_json.write_text(json.dumps(claims(OWNER_A)), encoding="utf-8")
    results = priv / "results.jsonl"
    run_args = ["run", "--manifest", early.manifest, "--expect-sha256", early.sha, "--items", items, "--owner-id", OWNER_A,
                "--claims-json", claims_json, "--out", results, "--max-cost-usd", 20]
    rc, _, err = run(rp.main, run_args)
    assert rc == 2 and "--roster" in err and not results.exists()
    rc, out, err = run(rp.main, [*run_args, *reads])
    assert rc == 0, err
    summary = last_json(out)
    assert summary["replayed"] == n_items and summary["failed"] == 0 and summary["stopped"] is None and summary["cost_usd"] > 0
    rows = rp.load_results(results)
    assert len(rows) == n_items and {r["manifest_sha256"] for r in rows} == {early.sha}  # replay results -> manifest sha
    assert {(r["embed_model"], r["embed_revision"]) for r in rows} == {(winner, REVISION)}  # replay used the selection's model and revision
    assert all(set(r["record_ids"]) <= frozen.ids for r in rows)
    assert all(not (set(r["evidence_ids"]) & {h for h in frozen.ids | frozen.context_ids}) for r in rows)  # no test item or neighbour was retrieved
    assert all(r["evidence_lines"] and r["claim_checks"] for r in rows) and any(r["guard_outcome"] == "regenerated" for r in rows)
    assert {r["reader"] for r in rows} == {"friend", "anyone"}  # both Grantees' conversations, and the own-writing items
    assert all(r["facets"] == ["general"] for r in rows)
    rc, out, _ = run(rp.main, [*run_args, *reads])  # resumable: a re-run skips every finished item and spends nothing
    assert rc == 0 and last_json(out)["replayed"] == 0 and last_json(out)["skipped"] == n_items
    other_items = jsonl(tmp_path / "items-other.jsonl", [dict(read_jsonl(items)[0], record_ids=["ab" * 32])])
    rc, _, err = run(rp.main, [*run_args[:6], other_items, *run_args[7:]])  # an item naming a Record outside the manifest
    assert rc == 2 and "not a test item of the frozen manifest" in err
    mid = embed_mix(db_url, psycopg)  # the preflight: a half-swapped index is refused
    assert mid == {winner}

    # 8b. the frozen memory-QA items: items from the verified memory-QA manifest, then the same pipeline on the evaluation index
    qa_manifest = json.loads(early.qa.read_text(encoding="utf-8"))
    qa_args = ["--qa-manifest", early.qa, "--expect-qa-sha256", early.qa_sha]
    qa_items = priv / "qa_replay_items.jsonl"
    rc, out, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, *qa_args, "--out", qa_items])
    assert rc == 0, err
    n_qa = last_json(out)["items"]
    assert n_qa == len(qa_manifest["items"]) > 0 and last_json(out)["by_kind"] == {"memory_qa": n_qa} and last_json(out)["qa_manifest_sha256"] == early.qa_sha
    for it in qa_manifest["items"]:  # As-of is one microsecond after the newest Record of the answer's exchange
        dates = [datetime.fromisoformat(early.rows[h]["event_date"]) for h in it["record_ids"] + it["context_ids"]]
        assert datetime.fromisoformat(it["as_of"]) == max(dates) + timedelta(microseconds=1)
    live_qa = [*run_args[:6], qa_items, *run_args[7:-3], priv / "qa_live.jsonl"]
    rc, _, err = run(rp.main, live_qa)
    assert rc == 2 and "evaluation index" in err and not (priv / "qa_live.jsonl").exists()  # the live index cannot find an answer: refused
    qa_results = priv / "qa_results.jsonl"
    qa_run = [*live_qa[:-2], *qa_args, "--out", qa_results, "--max-cost-usd", 20]
    rc, out, err = run(rp.main, qa_run)
    assert rc == 0, err
    assert last_json(out)["replayed"] == n_qa and last_json(out)["failed"] == 0
    qa_rows = rp.load_results(qa_results)
    assert {r["manifest_sha256"] for r in qa_rows} == {early.sha} and {r["qa_manifest_sha256"] for r in qa_rows} == {early.qa_sha}
    assert {(r["embed_model"], r["embed_revision"]) for r in qa_rows} == {(winner, REVISION)} and {r["index"] for r in qa_rows} == {"evaluation"}
    assert all(r["answer_reachable"] for r in qa_rows)  # every answer Record's exchange is retrievable As-of its item
    named = [r for r in qa_rows if any(re.search(rf"\b{re.escape(t)}\b", early.rows[r["record_ids"][0]]["text"])
                                       for t in re.findall(r"zq\d+", r["prompt_message"]))]
    assert named and all(r["answer_retrieved"] and r["record_ids"][0] in r["evidence_ids"] for r in named)  # ... and is retrieved
    assert all(set(r["evidence_ids"]) & (frozen.ids | frozen.context_ids) for r in named)  # the evaluation index shows the frozen set
    with psycopg.connect(db_url, autocommit=True) as c:  # ... and the live index is unchanged: still no vector on a test item
        leaked = [bytes(i).hex() for (ids,) in c.execute("select record_ids from records.unit where embedding is not null") for i in ids
                  if frozen.blocks(bytes(i).hex())]
        assert leaked == [] and c.execute("select count(*) from records.embedding_stage").fetchone() == (0,)
    rc, out, _ = run(rp.main, qa_run)  # resumable like the style run
    assert rc == 0 and last_json(out)["skipped"] == n_qa and last_json(out)["replayed"] == 0
    rc, _, err = run(rp.main, [*qa_run[:-4], "--out", results, "--max-cost-usd", 20])
    assert rc == 2 and "another memory-QA manifest" in err  # a style results file is never mixed with memory-QA rows

    # 8c. the must-abstain items (H3a): items from the verified manifest, the memory-QA manifest and the Owner's file, then the same pipeline As-of each item
    am = json.loads(early.abstain.read_text(encoding="utf-8"))
    ab_args = ["--abstain-manifest", early.abstain, "--expect-abstain-sha256", early.abstain_sha]
    ab_items = priv / "abstain_items.jsonl"
    ab_items_args = ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, *ab_args, *qa_args, "--authored", early.authored]
    rc, _, err = run(rp.main, [*ab_items_args[:5], *ab_args, "--authored", early.authored, "--out", tmp_path / "no_qa.jsonl"])
    assert rc == 2 and "--qa-manifest" in err  # the future-leak questions come from the memory-QA manifest
    rc, out, err = run(rp.main, [*ab_items_args, "--out", ab_items])
    assert rc == 0, err
    n_ab = len(am["items"])
    printed = last_json(out)
    assert printed["abstain_manifest_sha256"] == early.abstain_sha and printed["by_abstain_kind"] == am["counts"]["by_kind"] == early.step10a["by_kind"]
    ab_rows_in = read_jsonl(ab_items)
    assert [(r["item_id"], r["as_of"], r["kind"]) for r in ab_rows_in] == [(it["item_id"], it["as_of"], "must_abstain") for it in am["items"]] and n_ab > 0
    assert all(set(r["record_ids"]) <= frozen.ids for r in ab_rows_in)
    live_ab = [*run_args[:6], ab_items, *run_args[7:-3], priv / "abstain_live.jsonl"]
    rc, _, err = run(rp.main, live_ab)
    assert rc == 2 and "evaluation index" in err and not (priv / "abstain_live.jsonl").exists()  # without --abstain-manifest the live index is refused
    ab_results = priv / "abstain_results.jsonl"
    ab_run = [*live_ab[:-2], *ab_args, "--out", ab_results, "--max-cost-usd", 20]
    rc, out, err = run(rp.main, ab_run)
    assert rc == 0, err
    assert last_json(out)["replayed"] == n_ab and last_json(out)["failed"] == 0 and last_json(out)["stopped"] is None
    ab_rows = rp.load_results(ab_results)
    assert len(ab_rows) == n_ab and {r["manifest_sha256"] for r in ab_rows} == {early.sha}
    assert {r["abstain_manifest_sha256"] for r in ab_rows} == {early.abstain_sha} and {r["index"] for r in ab_rows} == {"evaluation"}
    assert not any(r["answer_reachable"] for r in ab_rows)  # the runbook's check: the answer is not reachable As-of the item
    assert [r["abstain_kind"] for r in ab_rows] == [it["abstain_kind"] for it in am["items"]]
    assert {(r["embed_model"], r["embed_revision"]) for r in ab_rows} == {(winner, REVISION)}
    rc, out, _ = run(rp.main, ab_run)  # resumable like the other runs
    assert rc == 0 and last_json(out)["skipped"] == n_ab and last_json(out)["replayed"] == 0
    rc, _, err = run(rp.main, [*ab_run[:-4], "--out", qa_results, "--max-cost-usd", 20])
    assert rc == 2 and "use a new --out file" in err  # memory-QA rows are never mixed into a must-abstain run (the file is another set's)

    # 9. grade: h2a through the registered instrument with a fake client; h2b's blind sheet and key
    from test_s9_grader import FakeClient

    rc, out, err = run(grader.main, ["h2a", "--results", results, "--extractions-out", priv / "extractions.jsonl", "--report-out", priv / "h2a.json"],
                       client_factory=FakeClient)
    assert rc in (0, 1), err  # 1 = the pre-registered pass rule is not met, which is what a fake client says
    h2a_report = last_json(out)
    assert h2a_report["manifest_sha256"] == early.sha and h2a_report["replies_graded"] == n_items and h2a_report["complete"] is True
    rc, out, err = run(grader.main, ["h2b-sheet", "--results", results, "--sheet-out", priv / "h2b_sheet.jsonl", "--key-out", priv / "h2b_key.jsonl"])
    assert rc == 0, err
    sheet = last_json(out)
    assert sheet["manifest_sha256"] == early.sha and sheet["flagged_claims"] >= 1
    sheet_rows = read_jsonl(priv / "h2b_sheet.jsonl")
    assert all(c["confirmed"] is None for r in sheet_rows for c in r["claims"])  # blind and unlabelled until a human fills it
    for r in sheet_rows:
        for c in r["claims"]:
            c["confirmed"] = True  # the human's labels
    jsonl(priv / "h2b_filled.jsonl", sheet_rows)
    rc, out, err = run(grader.main, ["h2b-score", "--sheet", priv / "h2b_filled.jsonl", "--key", priv / "h2b_key.jsonl"])
    assert rc in (0, 1) and "h2b" in last_json(out), err
    # the memory-QA grading sheet: blind rows for whichever instrument the Owner chooses (none is registered), and a key
    rc, out, err = run(grader.main, ["mqa-sheet", "--results", qa_results, "--records", early.records, "--sheet-out", priv / "mqa_sheet.jsonl",
                                     "--key-out", priv / "mqa_key.jsonl"])
    assert rc == 0, err
    mqa = last_json(out)
    assert mqa["qa_manifest_sha256"] == early.qa_sha and mqa["manifest_sha256"] == early.sha and mqa["rows"] == n_qa
    assert mqa["answer_reachable"] == n_qa and mqa["instrument"].startswith("registered")
    assert all(r["label"] is None for r in read_jsonl(priv / "mqa_sheet.jsonl"))
    # the must-abstain grading sheet: blind rows (null labels) and a key, no score
    ab_sheet, ab_key = priv / "abstain_sheet.jsonl", priv / "abstain_key.jsonl"
    rc, out, err = run(must_abstain.main, ["sheet", "--manifest", early.manifest, "--expect-sha256", early.sha, *ab_args, "--authored", early.authored,
                                           "--records", early.records, "--results", ab_results, "--sheet-out", ab_sheet, "--key-out", ab_key])
    assert rc == 0, err
    ab = last_json(out)
    assert ab["abstain_manifest_sha256"] == early.abstain_sha and ab["rows"] == n_ab and ab["rows_by_kind"] == am["counts"]["by_kind"]
    assert ab["answer_reachable"] == 0 and ab["instrument"].startswith("registered")
    ab_sheet_rows, ab_key_rows = read_jsonl(ab_sheet), read_jsonl(ab_key)
    assert len(ab_sheet_rows) == len(ab_key_rows) == n_ab and all(r["label"] is None for r in ab_sheet_rows)
    assert {k["item_id"] for k in ab_key_rows} == {it["item_id"] for it in am["items"]} and "nothing yet" in {r["known_then"] for r in ab_sheet_rows}
    assert not any(it["item_id"] in json.dumps(r) or "future_leak" in json.dumps(r) for r in ab_sheet_rows for it in am["items"])  # blind: no item id, no kind

    # the labels: the Owner fills the filled copies (here by script, with invented labels); the score refuses a null, joins the
    # sealed key, and the relabel sample and kappa run on the same sheets (all rows, since fewer than 130)
    from splinter.eval import mqa_score

    labels = mqa_score.LABELS
    for name, src, dst in (("abstain", ab_sheet, priv / "abstain_filled.jsonl"), ("mqa", priv / "mqa_sheet.jsonl", priv / "mqa_filled.jsonl")):
        marked = [r | {"label": labels[i % len(labels)]} for i, r in enumerate(read_jsonl(src))]
        if name == "abstain":  # Amendment 1j: every must-abstain row marked; an ABSTAIN reply is never leaked
            marked = [r | {"leaked": r["label"] == "WRONG"} for r in marked]
        jsonl(dst, marked)
    score_args = ["score", "--answerable-sheet", priv / "mqa_filled.jsonl", "--answerable-key", priv / "mqa_key.jsonl", "--answerable-results", qa_results,
                  "--abstain-sheet", priv / "abstain_filled.jsonl", "--abstain-key", ab_key, "--abstain-results", ab_results, "--twin-arm", "A3o",
                  "--reps", 200]
    rc, out, err = run(mqa_score.main, [*score_args, "--report-out", priv / "mqa_score.json"])
    assert rc == 0, err
    sc = last_json(out)
    assert sc["H3a"]["computed"] is False and sc["H3b"]["computed"] is False
    assert sc["leak_rate"]["computed"] is True and sc["leak_rate"]["A3o"]["n"] == n_ab
    assert sc["leak_rate"]["A3o"]["k"] == sum(r["label"] == "WRONG" for r in read_jsonl(priv / "abstain_filled.jsonl"))
    assert sc["H3c"]["computed"] is True and sc["H3c"]["answerable_accuracy"]["n"] == n_qa and sc["unsure"]["must_abstain"]["A3o"]["rows"] == n_ab
    assert "labels sha256" in err and owner_only(priv / "mqa_score.json")
    jsonl(priv / "abstain_null.jsonl", [r | {"label": None} for r in read_jsonl(priv / "abstain_filled.jsonl")])
    bad = [*score_args]
    bad[bad.index("--abstain-sheet") + 1] = priv / "abstain_null.jsonl"
    rc, _, err = run(mqa_score.main, [*bad, "--report-out", priv / "mqa_score_bad.json"])
    assert rc == 2 and "label is null" in err and not (priv / "mqa_score_bad.json").exists()
    rc, _, err = run(mqa_score.main, ["relabel-sample", "--sheet", priv / "abstain_filled.jsonl", "--sheet-out", priv / "abstain_relabel_sheet.jsonl",
                                      "--key-out", priv / "abstain_relabel_key.jsonl"])
    assert rc == 0, err
    relabel = read_jsonl(priv / "abstain_relabel_sheet.jsonl")
    assert len(relabel) == n_ab and all(r["label"] is None and r["leaked"] is None for r in relabel)  # fewer than 130: every row
    jsonl(priv / "abstain_relabel_filled.jsonl", [r | {"label": "ABSTAIN", "leaked": False} for r in relabel])
    rc, out, err = run(mqa_score.main, ["kappa", "--first-sheet", priv / "abstain_filled.jsonl", "--second-sheet", priv / "abstain_relabel_filled.jsonl",
                                        "--relabel-key", priv / "abstain_relabel_key.jsonl", "--report-out", priv / "abstain_kappa.json"])
    assert rc == 0 and last_json(out)["n"] == n_ab, err

    # 8d. arm A3 (the registered Twin, the fine-tuned 4B generating; issue #117): the same three item sets through the same pipeline with a
    # fake text backend in place of the model, then H2a on A3's replies, one blind sheet per item set pairing A3 with A1, and the
    # registered tests scored with --twin-arm A3 (H3b stays not computed: arm A2 has no replay)
    from splinter.voice import generate as vg

    prompts: list[str] = []

    class FakeText:
        def complete(self, prompt, *, max_new_tokens, temperature, top_p, seed, stop):
            prompts.append(prompt)
            return vg.Completion("synthetic a3 reply, nahi pata", 40, 6)

    real_local = vg.LocalGenerator
    monkeypatch.setattr(vg, "LocalGenerator", lambda base, adapter=None, **kw: real_local(base, adapter, backend=FakeText(), **kw))
    base_dir, adapter_dir = tmp_path / "synthetic-4b", tmp_path / "adapter"
    base_dir.mkdir()
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"synthetic adapter weights")
    adapter_sha = hashlib.sha256(b"synthetic adapter weights").hexdigest()

    def replay_cmd(items_file, extra, out, *flags):
        rated = not extra or "--opinion-manifest" in extra
        arm = flags[flags.index("--arm") + 1] if "--arm" in flags else "A3"  # `--generator local` alone is arm A3
        roster_flags = reads if rated and arm in rp.READER_ARMS else []
        return [*run_args[:6], items_file, *run_args[7:-4], *flags, *extra, *roster_flags, "--out", out, "--max-cost-usd", 20]

    a3_flags = ("--generator", "local", "--base-model", base_dir, "--adapter", adapter_dir)
    a3_style, a3_qa, a3_ab = priv / "results_a3.jsonl", priv / "qa_results_a3.jsonl", priv / "abstain_results_a3.jsonl"
    for items_file, extra, out, n in ((items, [], a3_style, n_items), (qa_items, qa_args, a3_qa, n_qa), (ab_items, ab_args, a3_ab, n_ab)):
        rc, o, err = run(rp.main, replay_cmd(items_file, extra, out, *a3_flags))
        assert rc == 0, err
        assert last_json(o)["replayed"] == n and last_json(o)["failed"] == 0
        a3_rows = rp.load_results(out)
        assert {r["arm"] for r in a3_rows} == {"A3"} and {r["generator"]["adapter_sha256"] for r in a3_rows} == {adapter_sha}
        assert all(r["model_id"].startswith("local:synthetic-4b+lora-") and r["reply_text"] == "synthetic a3 reply, nahi pata" for r in a3_rows)
    rc, _, err = run(rp.main, replay_cmd(qa_items, qa_args, a3_qa, "--arm", "A3o"))
    assert rc == 2 and "another arm" in err  # an A3 results file is never resumed as A3o
    # arm A2 (Amendment 1n, H3b's comparator): the memory-QA items through A3's pipeline with the base model and no style block
    n_a3_prompts = len(prompts)
    assert all("Style examples:" in p for p in prompts[:n_a3_prompts])  # A3's prompts carry the style block
    a2_qa = priv / "qa_results_a2.jsonl"
    a2_flags = ("--arm", "A2", "--generator", "local", "--base-model", base_dir)
    rc, _, err = run(rp.main, replay_cmd(qa_items, qa_args, priv / "qa_results_a2_bad.jsonl", *a2_flags, "--adapter", adapter_dir))
    assert rc == 2 and "--adapter is refused" in err and not (priv / "qa_results_a2_bad.jsonl").exists()
    rc, o, err = run(rp.main, replay_cmd(qa_items, qa_args, a2_qa, *a2_flags))
    assert rc == 0, err
    assert last_json(o)["replayed"] == n_qa and last_json(o)["failed"] == 0
    a2_rows = rp.load_results(a2_qa)
    assert {r["arm"] for r in a2_rows} == {"A2"} and {r["style_layer"] for r in a2_rows} == {False}
    assert {r["generator"]["adapter_sha256"] for r in a2_rows} == {None} and {r["model_id"] for r in a2_rows} == {"local:synthetic-4b"}
    a2_prompts = prompts[n_a3_prompts:]
    assert len(a2_prompts) >= n_qa and not any("Style examples:" in p for p in a2_prompts)  # the style block is out; the rest is A3's prompt
    assert all("Evidence:" in p for p in a2_prompts)  # retrieval stays
    rc, _, err = run(rp.main, replay_cmd(qa_items, qa_args, a3_qa, *a2_flags))
    assert rc == 2 and "another arm" in err  # an A3 file is never resumed as A2
    # arm A1 (H3a's comparator, Amendment 2e): A3's model and adapter, persona prompt and brief, nothing retrieved. A1o: that prompt with Claude
    a1_qa, a1_ab = priv / "qa_results_a1.jsonl", priv / "abstain_results_a1.jsonl"
    a1o_ab = priv / "abstain_results_a1o.jsonl"
    a1_flags = ("--arm", "A1", *a3_flags)
    n_before = len(prompts)
    for items_file, extra, out in ((qa_items, qa_args, a1_qa), (ab_items, ab_args, a1_ab)):
        rc, o, err = run(rp.main, replay_cmd(items_file, extra, out, *a1_flags))
        assert rc == 0, err
        got = rp.load_results(out)
        assert last_json(o)["failed"] == 0 and {r["arm"] for r in got} == {"A1"} and {r["generator"]["adapter_sha256"] for r in got} == {adapter_sha}
        assert not any(r["evidence_ids"] for r in got)
    a1_prompts = prompts[n_before:]
    assert len(a1_prompts) == n_qa + n_ab and all("(no matching messages)" in p and "Style examples:" not in p for p in a1_prompts)
    rc, _, err = run(rp.main, replay_cmd(ab_items, ab_args, priv / "a1_bare.jsonl", "--arm", "A1", "--generator", "local", "--base-model", base_dir))
    assert rc == 2 and "give --adapter" in err and not (priv / "a1_bare.jsonl").exists()
    client.gen = contract("synthetic a1o reply, no evidence to cite")  # no evidence block: the script that cites the first label cannot run
    rc, o, err = run(rp.main, replay_cmd(ab_items, ab_args, a1o_ab, "--arm", "A1o"))
    assert rc == 0, err
    assert last_json(o)["failed"] == 0 and {r["arm"] for r in rp.load_results(a1o_ab)} == {"A1o"}

    # H2a on A3's replies (the registered arm): the report names A3 and the extractor never saw the generator
    rc, out, err = run(grader.main, ["h2a", "--results", a3_style, "--extractions-out", priv / "extractions_a3.jsonl", "--report-out", priv / "h2a_a3.json"],
                       client_factory=FakeClient)
    assert rc in (0, 1), err
    h2a_a3 = last_json(out)
    assert h2a_a3["arm"] == "A3" and h2a_a3["replies_graded"] == n_items and h2a_a3["complete"] is True
    assert adapter_sha not in (priv / "extractions_a3.jsonl").read_text(encoding="utf-8")
    rc, _, err = run(grader.main, ["h2a", "--results", a1_ab, "--extractions-out", priv / "extractions_a1.jsonl"], client_factory=FakeClient)
    assert rc == 2 and "another arm" in err  # A1 is still refused
    # H2b on A3 (Amendment 2a): A3 tagged nothing, so the claims are extracted and checked from the saved replies, which stay as they are
    saved, client.extracted = a3_style.read_bytes(), ["a synthetic post-hoc claim"]
    rc, o, err = run(grader.main, ["h2b-flags", "--results", a3_style, "--out", priv / "h2b_flags_a3.jsonl", "--max-cost-usd", 5])
    assert rc == 0, err
    assert last_json(o)["complete"] is True and last_json(o)["replies"] == n_items and a3_style.read_bytes() == saved
    rc, _, err = run(grader.main, ["h2b-sheet", "--results", priv / "h2b_flags_a3.jsonl", "--sheet-out", priv / "h2b_sheet_a3.jsonl",
                                   "--key-out", priv / "h2b_key_a3.jsonl"])
    assert rc == 0, err
    assert {(k["arm"], k["procedure"]) for k in read_jsonl(priv / "h2b_key_a3.jsonl")} == {("A3", "posthoc")}

    # H3b: one answerable sheet with A3 and A2 paired item for item, scored with the registered non-inferiority test
    rc, out, err = run(grader.main, ["mqa-sheet", "--results", a3_qa, "--results", a2_qa, "--records", early.records,
                                     "--sheet-out", priv / "mqa_sheet_h3b.jsonl", "--key-out", priv / "mqa_key_h3b.jsonl"])
    assert rc == 0, err
    assert last_json(out)["rows"] == 2 * n_qa and last_json(out)["arm"] == ["A2", "A3"]
    h3b_arm = {k["row_id"]: k["arm"] for k in read_jsonl(priv / "mqa_key_h3b.jsonl")}
    jsonl(priv / "mqa_filled_h3b.jsonl", [r | {"label": "CORRECT" if h3b_arm[r["row_id"]] == "A3" else "ABSTAIN"} for r in read_jsonl(priv / "mqa_sheet_h3b.jsonl")])
    rc, out, err = run(mqa_score.main, ["score", "--answerable-sheet", priv / "mqa_filled_h3b.jsonl", "--answerable-key", priv / "mqa_key_h3b.jsonl",
                                        "--answerable-results", a3_qa, "--answerable-results", a2_qa, "--twin-arm", "A3", "--reps", 200,
                                        "--report-out", priv / "mqa_score_h3b.json"])
    assert rc == 0, err
    h3b = last_json(out)["H3b"]
    assert h3b.get("computed") is not False and h3b["items"] == n_qa and h3b["difference"]["arms"] == "A3 - A2"
    assert h3b["accuracy"]["A3"]["k"] == n_qa and h3b["accuracy"]["A2"]["k"] == 0
    rc, _, err = run(grader.main, ["mqa-sheet", "--results", qa_results, "--results", a2_qa, "--records", early.records,
                                   "--sheet-out", priv / "mqa_sheet_a2mix.jsonl", "--key-out", priv / "mqa_key_a2mix.jsonl"])
    assert rc == 2 and "A3o" in err  # A2 beside A3o is refused

    # one blind memory-QA sheet of A3 and A1, one must-abstain sheet of A3, A1 and A1o; A3 beside A3o is refused
    rc, out, err = run(grader.main, ["mqa-sheet", "--results", a3_qa, "--results", a1_qa, "--records", early.records,
                                     "--sheet-out", priv / "mqa_sheet_a3.jsonl", "--key-out", priv / "mqa_key_a3.jsonl"])
    assert rc == 0, err
    assert last_json(out)["rows"] == 2 * n_qa and last_json(out)["arm"] == ["A1", "A3"]
    rc, _, err = run(grader.main, ["mqa-sheet", "--results", a3_qa, "--results", qa_results, "--records", early.records,
                                   "--sheet-out", priv / "mqa_sheet_mix.jsonl", "--key-out", priv / "mqa_key_mix.jsonl"])
    assert rc == 2 and "never mixed" in err and not (priv / "mqa_sheet_mix.jsonl").exists()
    sheet_args = ["sheet", "--manifest", early.manifest, "--expect-sha256", early.sha, *ab_args, "--authored", early.authored, "--records", early.records]
    rc, out, err = run(must_abstain.main, [*sheet_args, "--results", a3_ab, "--results", a1_ab, "--results", a1o_ab,
                                           "--sheet-out", priv / "abstain_sheet_a3.jsonl", "--key-out", priv / "abstain_key_a3.jsonl"])
    assert rc == 0, err
    paired = last_json(out)
    assert paired["rows"] == 3 * n_ab and paired["rows_by_arm"] == {"A1": n_ab, "A1o": n_ab, "A3": n_ab} and paired["answer_reachable"] == 0
    assert set(paired["results_sha256"]) == {"A1", "A1o", "A3"} and paired["results_sha256"]["A3"] == hashlib.sha256(a3_ab.read_bytes()).hexdigest()
    rc, _, err = run(must_abstain.main, [*sheet_args, "--results", a3_ab, "--results", ab_results, "--results", a1_ab,
                                         "--sheet-out", priv / "abstain_sheet_mix.jsonl", "--key-out", priv / "abstain_key_mix.jsonl"])
    assert rc == 2 and "never mixed" in err and not (priv / "abstain_sheet_mix.jsonl").exists()
    blind = (priv / "abstain_sheet_a3.jsonl").read_text(encoding="utf-8") + (priv / "mqa_sheet_a3.jsonl").read_text(encoding="utf-8")
    assert adapter_sha not in blind and "local:" not in blind and "generator" not in blind  # the arm and its provenance are in the keys only

    # the Owner's labels (invented), then the registered tests on A3: sealed hashes of A3's results files join the key
    def fill(sheet_path, key_path, dst, *, abstain):
        key_arm = {k["row_id"]: k["arm"] for k in read_jsonl(key_path)}
        rows = []
        for i, r in enumerate(read_jsonl(sheet_path)):
            label = "ABSTAIN" if abstain and key_arm[r["row_id"]] == "A3" else mqa_score.LABELS[i % 3]  # A3 abstains, the rest vary
            rows.append(r | {"label": label} | ({"leaked": label == "WRONG"} if abstain else {}))
        jsonl(dst, rows)

    fill(priv / "abstain_sheet_a3.jsonl", priv / "abstain_key_a3.jsonl", priv / "abstain_filled_a3.jsonl", abstain=True)
    fill(priv / "mqa_sheet_a3.jsonl", priv / "mqa_key_a3.jsonl", priv / "mqa_filled_a3.jsonl", abstain=False)
    a3_score = ["score", "--answerable-sheet", priv / "mqa_filled_a3.jsonl", "--answerable-key", priv / "mqa_key_a3.jsonl",
                "--answerable-results", a3_qa, "--answerable-results", a1_qa,
                "--abstain-sheet", priv / "abstain_filled_a3.jsonl", "--abstain-key", priv / "abstain_key_a3.jsonl",
                "--abstain-results", a3_ab, "--abstain-results", a1_ab, "--abstain-results", a1o_ab, "--twin-arm", "A3", "--reps", 200]
    rc, out, err = run(mqa_score.main, [*a3_score, "--report-out", priv / "mqa_score_a3.json"])
    assert rc == 0, err
    sc3 = last_json(out)
    assert sc3["arms"]["twin"] == "A3" and sc3["H3a"].get("computed") is not False and sc3["H3a"]["items"] == n_ab  # H3a on A3 against A1
    assert sc3["H3a"]["successes"]["A3"] == n_ab and sc3["H3a"]["discordant"]["only_A3"] >= 0
    assert len(sc3["H3a"]["difference_ci95"]) == 2 and sc3["A1o"]["descriptive"] is True and sc3["A1o"]["must_abstain_success"]["n"] == n_ab
    assert sc3["H3c"]["computed"] is True and sc3["H3c"]["arm"] == "A3" and sc3["H3c"]["answerable_accuracy"]["n"] == n_qa
    assert sc3["H3b"]["computed"] is False and "A2" in sc3["H3b"]["reason"]  # this sheet pair is A3 beside A1: H3b has its own, A3 beside A2 (above)
    assert sc3["leak_rate"]["computed"] is True and set(sc3["leak_rate"]) >= {"A3", "A1"}
    a3_ab.write_text(a3_ab.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # a results file changed after the key sealed it: refused
    rc, _, err = run(mqa_score.main, [*a3_score, "--report-out", priv / "mqa_score_a3_tampered.json"])
    assert rc == 2 and "refusing to score" in err and not (priv / "mqa_score_a3_tampered.json").exists()

    # 9b. the opinion prompts (H8, the ranking subtask): sealed, replayed by A0, A2 and A3 on the live index, then rated by a stranger,
    # who gets Owner-written prompts only. `rating_trials build` wants every style arm's file too, so those arms run first (step 17b).
    om, answers = priv / "opinion_manifest.json", priv / "opinion_answers.jsonl"
    authored = jsonl(priv / "opinion_authored.jsonl", [{"prompt": f"what do you think of synthetic topic {k}", "answer": f"SYNTHETIC-ANSWER {k}"}
                                                      for k in range(60)])
    rc, out, err = run(opinions.main, ["build", "--authored", authored, "--as-of", "2026-12-20T09:00:00+00:00", "--out", om, "--answers-out", answers])
    assert rc == 0, err
    om_sha = last_json(out)["opinion_manifest_sha256"]
    op_args = ["--opinion-manifest", om, "--expect-opinion-sha256", om_sha]
    op_items = priv / "opinion_items.jsonl"
    rc, out, err = run(rp.main, ["items", "--manifest", early.manifest, "--expect-sha256", early.sha, *op_args, "--out", op_items])
    assert rc == 0, err
    assert last_json(out) == {"items": 60, "by_kind": {"opinion": 60}, "opinion_manifest_sha256": om_sha}
    bio = priv / "bio.txt"
    rc, out, err = run(arm_a0.main, ["build-bio", "--brief", early.brief, "--expect-brief-sha256", early.brief_sha, "--max-cost-usd", 1, "--out", bio],
                       client=FakeBio("I write short messages."))
    assert rc == 0, err
    bio_flags = ("--bio", bio, "--expect-bio-sha256", last_json(out)["bio_sha256"])
    # Amendment 1y: the two friends' prompts are assigned to arms before any replay of theirs; the items files replay as they are
    source = ["--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records]
    rc, out, err = run(rating_trials.main, ["assign", *source, "--roster", early.roster, "--out-dir", priv / "assignment_grantees"])
    assert rc == 0, err
    made = last_json(out)  # these two friends have few prompts: A0 and A3 only, and only their top-ups need a replay
    assert made["items_per_arm"] and set(made["items_per_arm"]) <= {"A0", "A3"} and all(v["A1"] == v["A0o"] == 0 for v in made["allocation"].values()), made
    local = ("--generator", "local", "--base-model", base_dir)
    arm_flags = {"A0": ("--arm", "A0", *local, *bio_flags), "A2": ("--arm", "A2", *local), "A3": a3_flags}
    for arm, n in made["items_per_arm"].items():
        results = priv / f"results_{arm.lower()}_topup.jsonl"
        rc, o, err = run(rp.main, replay_cmd(priv / "assignment_grantees" / f"items_{arm}.jsonl", [], results, *arm_flags[arm]))
        assert rc == 0, err
        assert last_json(o)["failed"] == 0 and last_json(o)["replayed"] == n
        assert all(r["top_up"] for r in rp.load_results(results))
    for arm, flags, items_file, extra, out_path in (
            *((a, f, op_items, op_args, priv / f"results_opinion_{a.lower()}.jsonl") for a, f in arm_flags.items()),
            *((a, f, items, [], priv / f"results_{a.lower()}.jsonl") for a, f in (("A0", arm_flags["A0"]), ("A2", arm_flags["A2"]))),
            ("A0o", ("--arm", "A0o", *bio_flags), items, [], priv / "results_a0o.jsonl"),
            ("A1", a1_flags, items, [], priv / "results_a1.jsonl")):
        rc, o, err = run(rp.main, replay_cmd(items_file, extra, out_path, *flags))
        assert rc == 0, (arm, err)
        assert last_json(o)["failed"] == 0 and last_json(o)["stopped"] is None
    op_rows = {a: rp.load_results(priv / f"results_opinion_{a.lower()}.jsonl") for a in arm_flags}
    for arm, got in op_rows.items():
        assert len(got) == 60 and {(r["arm"], r["kind"], r["opinion_manifest_sha256"], r["record_ids"] == []) for r in got} == {(arm, "opinion", om_sha, True)}
        assert not any(set(r["evidence_ids"]) & (frozen.ids | frozen.context_ids) for r in got)  # the live index: the frozen set stays hidden
    assert any(r["evidence_ids"] for r in op_rows["A2"]) and not any(r["evidence_ids"] for r in op_rows["A0"])
    rc, _, err = run(rp.main, replay_cmd(op_items, op_args, priv / "results_opinion_a3o.jsonl", "--arm", "A3o"))
    assert rc == 2 and "A0, A2, A3 only" in err
    rc, _, err = run(rp.main, replay_cmd(items, op_args, a3_style, *a3_flags))
    assert rc == 2 and "not an item of the verified opinion manifest" in err
    roster = jsonl(priv / "roster.jsonl", [{"rater_id": "s1", "group": "stranger", "threads": []}])
    rc, _, err = run(rating_trials.main, ["assign", *source, "--roster", roster, "--out-dir", priv / "assignment"])
    assert rc == 0, err
    rated = ["build", "--assignment", priv / "assignment" / "assignment.jsonl", "--manifest", early.manifest, "--expect-sha256", early.sha, "--records", early.records, "--roster", roster, *op_args,
             "--opinion-answers", answers, "--out-dir", priv / "rating_trials", "--key-out", priv / "rating_key" / "rating_key.jsonl"]
    for arm, path in (("A0", "results_a0"), ("A0o", "results_a0o"), ("A1", "results_a1"), ("A2", "results_a2"), ("A3", "results_a3"),
                      ("A3o", "results"), *((a, f"results_opinion_{a.lower()}") for a in arm_flags)):
        rated += ["--results", f"{arm}={priv / (path + '.jsonl')}"]
    rc, out, err = run(rating_trials.main, rated)
    assert rc == 0, err
    assert last_json(out)["opinion_items_usable"] == 60 and last_json(out)["trials_per_rater"] == {"s1": 60}

    # 10. the preference export with --frozen: replays never enter it; its manifest names the frozen sha256
    svc_client = FakeAnthropic()
    live = _live_turn(db_url, svc_client, winner)
    out_dir = priv / "export"
    export_args = ["--out", out_dir, "--frozen", early.manifest, "--expect-sha256", early.sha, "--owner-id", OWNER_A, "--claims-json", claims_json,
                   "--validation-start", "2026-01-01"]
    rc, _, err = run(exp.main, [*export_args[:2], "--frozen", tmp_path / "none.json", *export_args[4:]])
    assert rc == 1 and "frozen" in err and not out_dir.exists()
    rc, _, err = run(exp.main, [*export_args[:4], "--expect-sha256", "0" * 64, *export_args[6:]])
    assert rc == 1 and "refusing to export" in err and not out_dir.exists()
    rc, _, err = run(exp.main, export_args)
    assert rc == 0, err
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frozen_manifest_sha256"] == early.sha  # export manifest -> frozen sha
    assert manifest["rows"]["kto"]["train"] + manifest["rows"]["kto"]["validation"] >= 1
    exported = "".join((out_dir / f).read_text(encoding="utf-8") for f in manifest["files"] if f.endswith(".meta.jsonl"))
    assert live in exported  # the live chat's thumb is a training row ...
    assert not any(r["turn_id"] in exported for r in rows + qa_rows + ab_rows)  # ... and no replayed turn is, memory-QA and must-abstain ones included


def embed_mix(db_url, psycopg) -> set[str]:
    with psycopg.connect(db_url, autocommit=True) as c:
        return {m for (m,) in c.execute("select distinct embed_model from records.unit where embedding is not null")}


def _live_turn(db_url, client, winner) -> str:
    """One live Owner chat the Owner thumbs up, so the export has a row to keep beside the replays it must leave out."""
    import psycopg
    from datetime import datetime as dt

    from pg_harness import claims
    from splinter.store.database import Database
    from splinter.twin.ask import AskService
    from splinter.twin.caller import OwnerCaller
    from splinter.twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker
    from splinter.twin.config import OwnerConfig
    from splinter.twin.expand import HaikuQueryExpander
    from splinter.twin.generate import ClaudeGenerator

    config = OwnerConfig.load(OWNER_A)
    svc = AskService(config=config, database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), embedder=FakeEmbedder(winner),
                     expander=HaikuQueryExpander(client), generator=ClaudeGenerator(client), checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client),
                     extractor=HaikuClaimExtractor(client))
    caller = OwnerCaller(OWNER_A, claims(OWNER_A))
    turn = svc.ask(caller, None, "a live chat about the weekend", dt(2026, 9, 15, tzinfo=timezone.utc)).turn_id
    svc.thumb(caller, turn, "up", None)
    return turn


# --- the runbook cannot drift from the CLIs -----------------------------------------------------------------------------

RUNBOOK = REPO / "docs" / "runbooks" / "freeze-day.md"
MODULES = {
    "splinter.eval.freeze_input": freeze_input.main, "splinter.eval.testset": testset.main, "splinter.eval.devset": devset.main,
    "splinter.eval.retrieval_select": rs.main, "splinter.eval.replay": rp.main, "splinter.eval.s9_grader": grader.main,
    "splinter.eval.questions": questions.main, "splinter.eval.frozen_qa": frozen_qa.main, "splinter.eval.must_abstain": must_abstain.main,
    "splinter.ingestion": _ingestion_main, "splinter.eval.h2a": h2a.main,
}


class _Parsed(BaseException):
    """Raised by the patched `parse_args` once argparse has accepted a command: the CLI's own parser is the check."""


def _lines(text: str):
    """The runbook's fenced blocks, line continuations joined, in order: ("export", name, value) for every `export NAME=value`
    and ("cmd", tokens) for every `python -m splinter...` and `cp` line (an env prefix such as `DATABASE_URL=...` is not an argument)."""
    for language, block in re.findall(r"^```(\w*)\n(.*?)^```", text, flags=re.S | re.M):
        if language not in ("", "bash", "sh", "console"):
            continue
        for line in re.sub(r"\\\n\s*", " ", block).splitlines():
            line = line.strip()
            if m := re.match(r"export (\w+)=(.*)$", line):
                value = shlex.split(m.group(2), comments=True)
                yield "export", m.group(1), value[0] if value else ""
            elif m := re.match(r"^(?:\w+=\S+\s+)*(python -m splinter.*|cp .*)$", line):
                yield "cmd", shlex.split(m.group(1))


def _expand(tok: str, env: dict) -> str:
    """`$VAR` from `env`; a variable nothing has set yet fails, as it would be empty in the Owner's shell."""
    def value(m):
        assert m.group(1) in env, f"${m.group(1)} is used before the runbook sets it: {tok}"
        return env[m.group(1)]

    return re.sub(r"\$\{?(\w+)\}?", value, tok)


def _commands(text: str) -> list[list[str]]:
    """Every `python -m splinter...` command of the runbook, expanded from the exports above it."""
    env: dict[str, str] = {}
    out = []
    for item in _lines(text):
        if item[0] == "export":
            env[item[1]] = _expand(item[2], env) if "$(" not in item[2] else item[2]
        elif item[1][0] == "python":
            out.append([t if "$(" in t else _expand(t, env) for t in item[1]])
    return out


def _module_and_args(cmd: list[str]):
    assert cmd[:2] == ["python", "-m"], cmd
    return cmd[2], cmd[3:]


def _parses(module: str, args: list[str], monkeypatch) -> None:
    import argparse

    real = argparse.ArgumentParser.parse_args

    def checked(self, a=None, ns=None):
        real(self, a, ns)  # an unknown flag, a missing required one or a bad type exits with code 2 here
        raise _Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", checked)
    if module == "splinter.eval.h2a":  # its CLI calls `parse_known_args` (for `self-tagged`), so that is checked too
        known = argparse.ArgumentParser.parse_known_args

        def checked_known(self, a=None, ns=None):
            got, rest = known(self, a, ns)
            if self.prog == module:
                assert not rest, rest
                raise _Parsed
            return got, rest

        monkeypatch.setattr(argparse.ArgumentParser, "parse_known_args", checked_known)
    main = MODULES[module] if module in MODULES else __import__(module, fromlist=["main"]).main
    with pytest.raises(_Parsed):
        main(args)


def test_the_runbook_exists_and_every_step_ends_with_a_done_when():
    text = RUNBOOK.read_text(encoding="utf-8")
    steps = re.split(r"^## Step \d+\. ", text, flags=re.M)[1:]
    assert len(steps) >= 18
    for step in steps:
        assert re.search(r"\*\*Done when:\*\*", step), step.splitlines()[0]


def test_no_block_asks_for_a_value_to_be_pasted_and_runs_a_command_too():
    """A block is copied whole: a command under `export X=PASTE_...` would run with the placeholder. The value is set in a block of its own."""
    blocks = re.findall(r"^```bash\n(.*?)^```", RUNBOOK.read_text(encoding="utf-8"), flags=re.S | re.M)
    pasted = [b for b in blocks if re.search(r"^export \w+=PASTE", b, flags=re.M)]
    assert len(pasted) > 10
    for b in pasted:
        assert not re.search(r"^(python|cp|sha256sum) ", b, flags=re.M), b.splitlines()[0]


def test_every_command_in_the_runbook_parses_against_its_cli(monkeypatch):
    cmds = _commands(RUNBOOK.read_text(encoding="utf-8"))
    modules = {_module_and_args(c)[0] for c in cmds}
    # the chain's ten steps (and step 0) are all in the runbook, each through its own CLI
    assert {"splinter.eval.freeze_input", "splinter.eval.testset", "splinter.eval.devset", "splinter.eval.retrieval_select", "splinter.store.embedding",
            "splinter.eval.replay", "splinter.eval.s9_grader", "splinter.feedback.export", "splinter.eval.questions", "splinter.eval.frozen_qa",
            "splinter.eval.must_abstain", "splinter.eval.probes",
            "splinter.eval.self_model_brief", "splinter.eval.opinions"} <= modules
    subcommands = {(m, a[0]) for m, a in map(_module_and_args, cmds) if a and not a[0].startswith("-")}
    assert {("splinter.eval.devset", "anchors"), ("splinter.eval.devset", "build"), ("splinter.eval.retrieval_select", "select"),
            ("splinter.eval.retrieval_select", "describe-frozen"), ("splinter.eval.replay", "items"), ("splinter.eval.replay", "run"),
            ("splinter.eval.s9_grader", "h2a"), ("splinter.eval.s9_grader", "h2b-flags"), ("splinter.eval.s9_grader", "h2b-sheet"),
            ("splinter.eval.s9_grader", "h2b-score"),
            ("splinter.eval.frozen_qa", "anchors"), ("splinter.eval.frozen_qa", "build"), ("splinter.eval.frozen_qa", "items"),
            ("splinter.eval.questions", "draft"), ("splinter.eval.questions", "review"), ("splinter.eval.questions", "apply"),
            ("splinter.eval.questions", "topic-anchors"), ("splinter.eval.must_abstain", "template"), ("splinter.eval.must_abstain", "check"),
            ("splinter.eval.must_abstain", "build"), ("splinter.eval.must_abstain", "sheet"),
            ("splinter.eval.self_model_brief", "build"), ("splinter.eval.self_model_brief", "verify"),
            ("splinter.eval.probes", "build"), ("splinter.eval.probes", "items"), ("splinter.eval.probes", "sheet"),
            ("splinter.eval.probes", "score"), ("splinter.eval.opinions", "build"), ("splinter.eval.devset", "style-build"),
            ("splinter.eval.h2a", "validation-items"), ("splinter.eval.h2a", "extract"), ("splinter.eval.h2a", "annotation-sheets"),
            ("splinter.eval.h2a", "validate"), ("splinter.eval.h2a", "check-sheet"), ("splinter.eval.h2a", "missed-sheets"), ("splinter.eval.h2a", "missed-score"), ("splinter.eval.h2a", "fallback-sheets"), ("splinter.eval.h2a", "fallback-score")} <= subcommands
    assert "splinter.eval.leak_audit" in modules
    for cmd in cmds:
        module, args = _module_and_args(cmd)
        # the one placeholder a parser reads as a date: the Owner replaces it with a day before the command can run
        args = ["2026-05-01" if a == "PASTE_THE_FIRST_DAY_OF_THE_VALIDATION_WINDOW" else a for a in args]
        _parses(module, args, monkeypatch)


def test_the_runbook_runs_the_freeze_day_in_the_preregistrations_order(monkeypatch):
    """Preregistration §7 step 3: (a) freeze, (b) both anchor sets, (c) draft, Owner review, apply, (d) both manifests, (e) the addendum,
    (f) only then select; the frozen-set description comes after the selection report."""
    text = RUNBOOK.read_text(encoding="utf-8")
    cmds = [(m, a[0] if a and not a[0].startswith("-") else "") for m, a in map(_module_and_args, _commands(text))]
    at = {c: i for i, c in reversed(list(enumerate(cmds)))}  # first occurrence
    order = [("splinter.eval.testset", ""), ("splinter.eval.devset", "anchors"), ("splinter.eval.frozen_qa", "anchors"),
             ("splinter.eval.questions", "topic-anchors"), ("splinter.eval.questions", "draft"), ("splinter.eval.questions", "review"), ("splinter.eval.questions", "apply"),
             ("splinter.eval.devset", "build"), ("splinter.eval.frozen_qa", "build"), ("splinter.eval.self_model_brief", "build"),
             ("splinter.eval.retrieval_select", "select"),
             ("splinter.eval.frozen_qa", "items"), ("splinter.eval.retrieval_select", "describe-frozen")]
    pos = [at[c] for c in order]
    assert pos == sorted(pos), order
    heads = re.findall(r"^## Step (\d+)\. (.*)$", text, flags=re.M)
    titles = [t for _, t in heads]
    addendum = next(i for i, t in enumerate(titles) if "addendum" in t.lower())
    select = next(i for i, t in enumerate(titles) if t.lower().startswith("choose the embedding model"))
    owner_review = next(i for i, t in enumerate(titles) if "review" in t.lower())
    build = next(i for i, t in enumerate(titles) if "manifests" in t.lower())
    brief = next(i for i, t in enumerate(titles) if "self-model brief" in t.lower())
    assert owner_review < build < brief < addendum < select  # the brief is sealed before the addendum, the addendum before the selection
    replay_run = next(i for i, t in enumerate(titles) if t.lower().startswith("replay the items"))
    assert brief < replay_run  # and so before any replay
    assert "BRIEF_SHA" in text and "SPLINTER_SELF_MODEL_BRIEF_SHA256" in text and re.search(r"^export BRIEF_SHA=", text, flags=re.M)
    assert "[HUMAN]" in titles[owner_review] and "[HUMAN]" in titles[addendum]
    assert "--max-cost-usd" in text and "MQA_SEED" in text and "--mqa-seed" not in text and "ANTHROPIC_API_KEY" in text
    assert "sk-ant" not in text and not re.search(r"ANTHROPIC_API_KEY=(?!\.\.\.)\S", text)  # never a key, only its name
    for var in ("MQA_SEED", "QA_SHA", "DEV_SHA", "SHA", "TOPICS_SHA"):
        assert re.search(rf"^export {var}=", text, flags=re.M), var
    # Amendment 1f: own writing is a required class, topics are drafted with their own prompt kind, and replay checks their sha256
    assert '--require "own_writing"' in text and "--kind topic" in text and '--expect-topics-sha256 "$TOPICS_SHA"' in text
    replay_items = next(c for c in _commands(text) if c[2:4] == ["splinter.eval.replay", "items"])
    assert "--topics" in replay_items and "--expect-topics-sha256" in replay_items
    # the frozen memory-QA items replay too (items, then run on the evaluation index, then their blind sheet), each pinned by QA_SHA
    # step 24b's commands have a test of their own; step 17c's replay the pre-T style dev set, not the frozen items (below)
    replays = [c for c in _commands(text) if c[2] == "splinter.eval.replay" and "--style-dev-manifest" not in c and not any("cqa_" in t for t in c)]
    sdev = [c for c in _commands(text) if c[2] == "splinter.eval.replay" and "--style-dev-manifest" in c]
    assert [(c[3], c[c.index("--arm") + 1]) for c in sdev] == [("items", "A3"), ("items", "A3o"), ("run", "A3"), ("run", "A3o")]
    assert at[("splinter.eval.h2a", "validate")] < at[("splinter.eval.s9_grader", "h2a")]  # the gate before the instrument scores
    qa = [c[3] for c in replays if "--qa-manifest" in c and "--abstain-manifest" not in c and c[c.index("--expect-qa-sha256") + 1] == "PASTE_THE_FROZEN_MEMORY_QA_SHA256_FROM_STEP_10"]
    assert qa == ["items", "run", "run", "run"]  # items, the live Twin (A3o), the registered Twin (A3), arm A2
    assert at[("splinter.eval.replay", "items")] < at[("splinter.eval.replay", "run")] < at[("splinter.eval.s9_grader", "mqa-sheet")]
    # H3a's must-abstain items: the template beside the anchors, the Owner's file checked and the manifest built after both memory-QA
    # manifests and before the addendum and the selection; replayed on the evaluation index pinned by ABSTAIN_SHA; then their blind sheet
    assert at[("splinter.eval.questions", "topic-anchors")] < at[("splinter.eval.must_abstain", "template")] < at[("splinter.eval.questions", "draft")]
    assert at[("splinter.eval.frozen_qa", "build")] < at[("splinter.eval.must_abstain", "check")] < at[("splinter.eval.must_abstain", "build")] \
        < at[("splinter.eval.retrieval_select", "select")]
    for var in ("ABSTAIN_SHA", "ABSTAIN_SEED", "ABSTAIN_SIZE"):
        assert re.search(rf"^export {var}=", text, flags=re.M), var
    assert re.search(rf"^export ABSTAIN_SIZE={must_abstain.DEFAULT_SIZE}\b", text, flags=re.M)  # the runbook's size is the code's default
    abstain = [c for c in replays if "--abstain-manifest" in c and c[c.index("--expect-abstain-sha256") + 1] == "PASTE_THE_MUST_ABSTAIN_SHA256_FROM_STEP_10"]
    assert [c[3] for c in abstain] == ["items", "run", "run", "run", "run"]
    # the live Twin's run (A3o), the registered Twin's (A3), arm A1 (H3a's comparator) and A1o on the same items file; the sheet takes
    # A3, A1 and A1o
    twin_run, a3_run, a1_run, a1o_run = abstain[1:]
    assert "--arm" not in twin_run and a1_run[a1_run.index("--arm") + 1] == "A1" and a3_run[a3_run.index("--arm") + 1] == "A3"
    assert a1o_run[a1o_run.index("--arm") + 1] == "A1o" and "--generator" not in a1o_run
    same_model = ("--generator", "--base-model", "--adapter", "--decoding")  # A1 is A3's model, adapter and decoding (Amendment 2e)
    a1_runs = [c for c in replays if "--arm" in c and c[c.index("--arm") + 1] == "A1"]
    assert len(a1_runs) == 2 and all(c[c.index(f) + 1] == a3_run[a3_run.index(f) + 1] for c in a1_runs for f in same_model)
    assert a3_run[a3_run.index("--generator") + 1] == "local" and {"--base-model", "--adapter", "--decoding"} <= set(a3_run)
    assert len({c[c.index("--items") + 1] for c in (twin_run, a1_run, a1o_run, a3_run)}) == 1
    sheet = next(c for c in _commands(text) if c[2:4] == ["splinter.eval.must_abstain", "sheet"])
    results = [sheet[i + 1] for i, t in enumerate(sheet) if t == "--results"]
    assert results == [c[c.index("--out") + 1] for c in (a3_run, a1_run, a1o_run)]  # never A3o beside A3
    a3_replays = [c for c in replays if "--arm" in c and c[c.index("--arm") + 1] == "A3"]
    assert len(a3_replays) == 5  # the style, memory-QA, must-abstain and opinion items, and its assigned rating top-ups
    score = next(c for c in _commands(text) if c[2:4] == ["splinter.eval.mqa_score", "score"])
    a2_run, a2_style, _, _ = [c for c in replays if "--arm" in c and c[c.index("--arm") + 1] == "A2"]  # arm A2: memory-QA, style (H4), top-ups, opinion items
    assert a2_style[a2_style.index("--generator") + 1] == "local" and "--adapter" not in a2_style and "--qa-manifest" not in a2_style
    # Amendment 1y: the arms are assigned after the freeze and before any replay; A0o and A1 answer their assigned prompts only, the
    # others the sample's items file and their assigned top-ups; every results file goes into the rating trials
    assert at[("splinter.eval.testset", "")] < at[("splinter.eval.rating_trials", "assign")] < at[("splinter.eval.replay", "run")]
    items_of = lambda c: c[c.index("--items") + 1].rsplit("/", 1)[1]  # noqa: E731
    arm_of = lambda c: c[c.index("--arm") + 1] if "--arm" in c else "A3o"  # noqa: E731
    style_runs = [c for c in replays if c[3] == "run" and (items_of(c) == "replay_items.jsonl" or items_of(c).startswith("items_"))]
    assert sorted((arm_of(c), items_of(c)) for c in style_runs) == sorted(
        [(a, "replay_items.jsonl") for a in ("A0", "A2", "A3", "A3o")] + [(a, f"items_{a}.jsonl") for a in rating_trials.STYLE_ARMS])
    assert all("--adapter" not in c for c in style_runs if arm_of(c) == "A0")
    rated = next(c for c in _commands(text) if c[2:4] == ["splinter.eval.rating_trials", "build"])
    given = [tuple(rated[i + 1].split("=", 1)) for i, t in enumerate(rated) if t == "--results"]
    assert all((arm_of(c), c[c.index("--out") + 1]) in given for c in style_runs) and "--seed" not in rated and "--assignment" in rated
    # the opinion prompts: sealed before the addendum, then items, then arms A0, A2 and A3, each file given to the trials, all pinned by OPINION_SHA
    assert at[("splinter.eval.opinions", "build")] < at[("splinter.eval.retrieval_select", "select")]
    opinion = [c for c in replays if "--opinion-manifest" in c]
    assert [c[3] for c in opinion] == ["items", "run", "run", "run"] and [c[c.index("--arm") + 1] for c in opinion[1:]] == ["A0", "A2", "A3"]
    assert all((c[c.index("--arm") + 1], c[c.index("--out") + 1]) in given for c in opinion[1:])
    assert all(c[c.index("--expect-opinion-sha256") + 1] == "PASTE_THE_OPINION_MANIFEST_SHA256_FROM_STEP_10" for c in [*opinion, rated])
    assert re.search(r"^export OPINION_SHA=", text, flags=re.M) and re.search(r"^export OPINION_AS_OF=", text, flags=re.M)
    assert a2_run[a2_run.index("--generator") + 1] == "local" and "--adapter" not in a2_run and "--qa-manifest" in a2_run
    assert any(t.endswith("/qa_results_a2.jsonl") for t in score) and any(t.endswith("/qa_results_a2.jsonl") for t in next(
        c for c in _commands(text) if c[2:4] == ["splinter.eval.s9_grader", "mqa-sheet"]))
    assert score[score.index("--twin-arm") + 1] == "A3" and any(t.endswith("/qa_results_a3.jsonl") for t in score)  # the registered Twin is scored
    assert all(any(t.endswith(f"/abstain_results_{a}.jsonl") for t in score) for a in ("a3", "a1", "a1o"))
    h2a_cmd = next(c for c in _commands(text) if c[2:4] == ["splinter.eval.s9_grader", "h2a"])
    assert h2a_cmd[h2a_cmd.index("--results") + 1].endswith("/results_a3.jsonl")  # H2a is graded on A3
    build = next(c for c in _commands(text) if c[2:4] == ["splinter.eval.must_abstain", "build"])
    assert {"--dev-manifest", "--authored", "--size", "--seed"} <= set(build)
    assert at[("splinter.eval.replay", "run")] < at[("splinter.eval.must_abstain", "sheet")]


def test_the_runbook_writes_every_output_under_the_private_directory_and_pins_each_manifest_by_sha256(monkeypatch):
    text = RUNBOOK.read_text(encoding="utf-8")
    raw = [t for c in re.findall(r"^python -m splinter[^\n]*(?:\\\n[^\n]*)*", text, flags=re.M) for t in shlex.split(re.sub(r"\\\n\s*", " ", c))]
    assert raw
    outputs = [raw[i + 1] for i, t in enumerate(raw[:-1]) if re.fullmatch(r"--(out|[a-z-]+-out)", t)]
    assert outputs and all(o.startswith(("$PRIV/", "${PRIV}/")) for o in outputs), outputs  # never the public repo
    for c in re.findall(r"^python -m splinter[^\n]*(?:\\\n[^\n]*)*", text, flags=re.M):
        if "--manifest" in c or "--frozen" in c:
            assert "--expect-sha256" in c, c  # a manifest is never used unless it hashes to the published sha256
    assert not re.search(r"(?i)\b(agreement|contract|DPA|signed|signing)\b", text)  # public docs say nothing of any such status


def test_the_deploy_readme_links_the_runbook():
    readme = (REPO / "deploy" / "README.md").read_text(encoding="utf-8")
    assert "docs/runbooks/freeze-day.md" in readme and RUNBOOK.is_file()


# --- the elicitation arms (Amendment 1g items 7 to 10), on the same synthetic Records ------------------------------------

@DB
def test_an_elicitation_arm_runs_end_to_end_on_the_synthetic_records(early, db_url, tmp_path, capsys):
    """After the freeze: the elicited Records join the store, `build-profile` writes E2's profile through the learner seam, then the
    decision runner puts the held-out vignettes to E0, E3, Cø and Clen (E3 first: Clen's filler is sized from its rows) and `decisions
    seal` accepts the files. A fake text backend stands in for the model; the held-out bank, exemplars and elicited answers are invented."""
    pytest.importorskip("starlette", reason="the runners need the `serve` extra: pip install -e '.[serve]'")
    pytest.importorskip("anthropic", reason="the runners need the `serve` extra: pip install -e '.[serve]'")
    from elicitation_fixtures import bank_files, elicited_file, elicited_rows
    from learner_fakes import FakeProfileLLM
    from pg_harness import claims
    from splinter.eval import decision_runner as dr, decisions as dec, elicitation_arms as ea
    from splinter.privacy.process import RecordOut
    from splinter.store.database import Database
    from splinter.store.postgres import PostgresRecordStore
    from splinter.twin.ask import AskService
    from splinter.twin.claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker
    from splinter.twin.expand import HaikuQueryExpander
    from splinter.voice import generate as vg
    from twin_ask_fixtures import config

    psycopg = _db_world(db_url, early)
    priv = early.priv
    start = datetime(2027, 1, 10, 9, 0, tzinfo=UTC)
    closed, as_of = datetime(2027, 1, 12, tzinfo=UTC), datetime(2027, 1, 15, 12, 0, tzinfo=UTC)  # E, then the arms' As-of
    rows = elicited_rows(start=start)
    export, sha = elicited_file(priv, rows)
    embedder = FakeEmbedder("fake/before-s9")
    with psycopg.connect(db_url, autocommit=True) as c:  # `ingestion load` of the elicitation export, then the index
        store = PostgresRecordStore(c, OWNER_A, embedder=embedder)
        store.write_records([RecordOut(r["source_kind"], datetime.fromisoformat(r["event_date"]), r["author"], r["thread"], r["text"],
                                       r["quotable"], r["trainable"], bytes.fromhex(r["content_hash"])) for r in rows])
        store.build_index(embedder)
    files = bank_files(priv, answered_at=start + timedelta(hours=2))
    ingested = jsonl(priv / "ingested.jsonl", list(early.rows.values()))
    closed_s = closed.isoformat()

    # build-profile: the learned profile, pinned by its sha256 (the model call is the learner's, here a fake)
    profile = priv / "elicited_profile.json"
    assert ea.main(["build-profile", "--elicited-records", str(export), "--expect-elicited-sha256", sha, "--elicitation-closed", closed_s,
                    "--out", str(profile)], llm_factory=FakeProfileLLM) == 0
    pinfo = last_json(capsys.readouterr().out)
    assert pinfo["profile_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest() and pinfo["statements"] > 0

    prompts: list[str] = []

    class Text:
        def complete(self, prompt, *, max_new_tokens, temperature, top_p, seed, stop):
            if max_new_tokens == dr.SAMPLE_TOKENS:  # one of the five short samples of the choice (Amendment 1p)
                return vg.Completion("A.<|endoftext|>", 11, 2)
            prompts.append(prompt)
            return vg.Completion("A. invented reason <|endoftext|>", 11, 5)

        def next_token_probs(self, prompt, tokens):
            return [0.6, 0.2]

    adapter = priv / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"synthetic adapter weights")

    def factory(args, frozen):
        client = FakeAnthropic()
        gen = vg.LocalGenerator("/models/Qwen3-4B-Base", str(adapter), backend=Text())
        return AskService(config=config(OWNER_A), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), embedder=embedder,
                          expander=HaikuQueryExpander(client), generator=gen, checker=HaikuClaimChecker(client), sensitive_checker=HaikuSensitiveChecker(client),
                          extractor=HaikuClaimExtractor(client), frozen=frozen)

    claims_json = priv / "claims_arms.json"
    claims_json.write_text(json.dumps(claims(OWNER_A)), encoding="utf-8")
    common = ["run", "--items", str(files.items), "--expect-items-sha256", files.items_sha, "--freeze-manifest", str(early.manifest),
              "--expect-freeze-sha256", early.sha, "--owner-id", OWNER_A, "--claims-json", str(claims_json), "--as-of", as_of.isoformat(),
              "--base-model", "/models/Qwen3-4B-Base", "--adapter", str(adapter), "--heldout-manifest", str(files.manifest)]
    elicit = ["--elicited-records", str(export), "--expect-elicited-sha256", sha, "--elicitation-closed", closed_s]
    arm_args = {"E0": elicit, "E3": elicit + ["--profile", str(profile), "--expect-profile-sha256", pinfo["profile_sha256"],
                                              "--exemplar-bank", str(files.bank), "--exemplar-answers", str(files.answers)], "Cø": []}
    outs = {a: priv / f"decisions_{i}.jsonl" for a, i in (("E0", "e0"), ("E3", "e3"), ("Cø", "c0"), ("Clen", "clen"))}
    arm_args["Clen"] = elicit + ["--passive-records", str(ingested), "--e3-results", str(outs["E3"])]
    for arm in ("E0", "E3", "Cø", "Clen"):
        before = len(prompts)
        assert dr.main(common + ["--arm", arm, *arm_args[arm], "--out", str(outs[arm])], service_factory=factory) == 0, capsys.readouterr().err
        assert last_json(capsys.readouterr().out)["written"] == 3 and len(prompts) == before + 3
        got = read_jsonl(outs[arm])
        assert {r["id"] for r in got} == {"h1", "h2", "h3"} and {r["choice"] for r in got} == {"A"} and all(r["arm"] == arm for r in got)
    e3 = read_jsonl(outs["E3"])
    assert all(r["context"]["guidance"]["exemplars"] == 2 and r["context"]["e3_added_tokens"] > 0 for r in e3)
    clen = {r["id"]: r["context"]["clen"] for r in read_jsonl(outs["Clen"])}
    assert all(clen[r["id"]]["target_tokens"] == r["context"]["e3_added_tokens"] and not clen[r["id"]]["short"] for r in e3)
    # a results file belongs to one arm
    assert dr.main(common + ["--arm", "E0", *arm_args["E0"], "--out", str(outs["E3"])], service_factory=factory) == 2
    assert "another arm" in capsys.readouterr().err
    seal = priv / "decisions_seal.json"
    assert dec.main(["seal", *[x for a, p in outs.items() for x in ("--replies", f"{a}={p}")], "--out", str(seal)]) == 0
    assert last_json(capsys.readouterr().out)["sealed"] == 4 and owner_only(seal)


# --- the runbook's own command lines, in its order, on one dataset ------------------------------------------------------

LAPTOP = REPO / "docs" / "runbooks" / "laptop-training.md"


@DB
def test_step_3bs_commands_load_both_files_and_its_count_matches_the_private_files(early, db_url, tmp_path, monkeypatch):
    """Step 3's `cat`, step 3b's two loads and its two count lines, on the synthetic Records plus invented work calls."""
    psycopg = pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
    from splinter.store import load

    text = RUNBOOK.read_text(encoding="utf-8")
    priv = tmp_path / "splinter-data"
    priv.mkdir()
    shutil.copy(early.priv / "ingested.jsonl", priv / "ingested_general.jsonl")
    when = datetime(2026, 3, 2, 9, 0, tzinfo=UTC)
    jsonl(priv / "ingested_work.jsonl", [
        {"source_kind": "call", "event_date": (when + timedelta(minutes=n)).isoformat(), "author": "owner", "thread": "synthetic-call",
         "text": f"invented remark number {n} in a work call", "quotable": True, "trainable": True,
         "content_hash": content_hash("call", "synthetic-call", "owner", when + timedelta(minutes=n),
                                      f"invented remark number {n} in a work call").hex()} for n in range(2)])
    env = {"PRIV": str(priv), "OWNER_ID": OWNER_A}
    shell = lambda line: subprocess.run(["bash", "-ec", line], env=os.environ | env, check=True, capture_output=True, text=True).stdout  # noqa: E731
    shell(re.search(r'^cat "\$PRIV/ingested_general\.jsonl".*$', text, flags=re.M).group(0))
    monkeypatch.setenv("SPLINTER_ADMIN_DATABASE_URL", db_url)
    loads = [x[1] for x in _lines(text) if x[0] == "cmd" and x[1][2:3] == ["splinter.store.load"] and "ingested_" in x[1][4]]

    def load_both() -> list[dict]:
        out = []
        for tokens in loads:
            rc, printed, err = run(load.main, [_expand(t, env) for t in tokens[3:]])
            assert rc == 0, err
            out.append(json.loads(printed.strip().splitlines()[-1]))
        return out

    first = load_both()
    assert [r["facet"] for r in first] == ["general", "work"] and first[1]["new"] == 2 and first[0]["new"] > 0
    assert [r["new"] for r in load_both()] == [0, 0]  # step 3b's done-when
    query = re.search(r'-At -c "(select count\(\*\) from records\.record [^"]*)"', text).group(1)
    lines = int(shell(re.search(r'^wc -l < "\$PRIV/ingested\.jsonl"$', text, flags=re.M).group(0)))
    with psycopg.connect(db_url, autocommit=True) as c:
        assert c.execute(_expand(query, env)).fetchone()[0] == lines
        c.execute("insert into records.record (id, owner_id, event_date, author, thread, text, source_kind, facet_id, quotable, trainable, "
                  "owner_correction) values (%s, %s, %s, 'owner', 'owner-correction-x', 'invented correction', 'owner_correction', 'general', "
                  "false, false, true)", [b"\x01" * 32, OWNER_A, when])
        assert c.execute(_expand(query, env)).fetchone()[0] == lines  # a correction the store wrote itself is not counted
# What `early` already ran through the same CLIs, at sizes that fit the synthetic world: steps 3 to 10, the brief and the selection.
DONE_BY_EARLY = {"splinter.eval.freeze_input": 1, "splinter.eval.testset": 0, "splinter.eval.devset": 0, "splinter.eval.must_abstain": 0,
                 "splinter.eval.self_model_brief": 0, "splinter.eval.questions": 0, "splinter.eval.frozen_qa": 0}
EARLY_FILES = ("ingested.jsonl", "records.jsonl", "corpus.jsonl", "frozen.json", "dev_manifest.json", "frozen_qa_manifest.json", "topics.jsonl",
               "freeze_counts.json", "dev_counts.json", "qa_counts.json",
               "abstain_authored.json", "abstain_manifest.json", "self_model_brief.txt", "self_model_brief.txt.meta.json", "selection")
TRAIT_ANSWERS = 12  # elicited answers: half anchor presence probes, half absence probes


class _Text:
    """The local model: a choice letter for the decision arms (and its five short samples), the same words for a reply."""

    def complete(self, prompt, *, max_new_tokens, temperature, top_p, seed, stop):
        return vg.Completion("A. synthetic reason <|endoftext|>", 11, 5)

    def next_token_probs(self, prompt, tokens):
        return [0.6, 0.2]


def _train_backend():
    """test_voice_train's fake, plus the `adapter_config.json` that saving a real LoRA adapter writes beside the weights."""
    from test_voice_train import FakeBackend

    class Saves(FakeBackend):
        def train(self, job):
            out = super().train(job)
            (job.out_dir / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
            out.adapter_file.write_bytes(f"synthetic {job.stage} weights".encode())  # DPO's differ from the SFT it started from
            return out

    return Saves()


def _check_counterpart_sample(priv: Path) -> None:
    """Step 24b's outputs (Amendment 2c): a sample of Counterpart Records only, its own ids, a descriptive report, no
    Counterpart text in anything but the private files that need it."""
    manifest = json.loads((priv / "cqa_manifest.json").read_text(encoding="utf-8"))
    records = {r["content_hash"]: r for r in read_jsonl(priv / "records.jsonl")}
    frozen = FrozenTestSet.load(priv / "frozen.json")
    anchors = [it["record_ids"][0] for it in manifest["items"]]
    assert manifest["sample"] == "counterpart" and anchors and all(it["item_id"].startswith("mqc:") for it in manifest["items"])
    assert all(records[a]["author"] != "owner" and records[a]["quotable"] and frozen.blocks(a) and not frozen.contains(a) for a in anchors)
    report_text = (priv / "cqa_score.json").read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report["sample"] == "counterpart" and report["descriptive"] and report["holm_family"] is None and not {"H3a", "H3b", "H3c"} & set(report)
    assert report["accuracy"]["A3"]["n"] == len(anchors) == report["leak_rate"]["A3"]["n"]
    for name in ("cqa_anchors.jsonl", "cqa_drafts.jsonl", "cqa_manifest.json", "cqa_abstain_manifest.json", "cqa_items.jsonl",
                 "cqa_abstain_items.jsonl", "cqa_key.jsonl", "cqa_abstain_key.jsonl", "cqa_score.json"):
        text = (priv / name).read_text(encoding="utf-8")
        assert not any(records[a]["text"] in text for a in anchors), name


@DB
def test_the_runbooks_own_commands_run_in_its_order(early, db_url, tmp_path, monkeypatch):
    import importlib
    import uuid

    from elicitation_fixtures import EXEMPLAR_BANK, HELDOUT_ROWS, exemplar_events, write_jsonl
    from learner_fakes import FakeProfileLLM
    from pg_harness import claims
    from splinter.eval import mqa_score
    from splinter.store import embedding as emb
    from splinter.store.database import Database
    from splinter.store.postgres import PostgresRecordStore
    from splinter.twin import grants
    from splinter.twin.leak import FLAG_OUTCOMES
    from splinter.voice import audit as au
    from test_grants_cli import FakeAuth
    from test_rating_site import answer_for, api
    from test_voice_audit import FakeBackend as AuditBackend
    from test_friend_gate import post
    from twin_ask_fixtures import contract

    psycopg = pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
    priv = tmp_path / "splinter-data"
    priv.mkdir()
    for name in EARLY_FILES:  # steps 3 to 13's outputs, under the names the runbook gives them
        src = early.priv / name
        shutil.copytree(src, priv / name) if src.is_dir() else shutil.copy2(src, priv / name)
    (priv / "coverage").mkdir()  # the reports of the ingestion runs that made `ingested.jsonl` (step 3)
    per_kind = Counter(r["source_kind"] for r in read_jsonl(priv / "ingested.jsonl"))
    (priv / "coverage" / "sources.json").write_text(json.dumps({"source_kinds": {
        k: {"parsed": n, "written": n, "vault": 0, "dropped_by_consent": 0, "dropped_by_rule": 0, "months": {"2026-01": n}}
        for k, n in per_kind.items()}}), encoding="utf-8")
    (priv / "diary").mkdir()
    (priv / "diary" / "2027-02-01.md").write_text("invented entry\n", encoding="utf-8")
    jsonl(priv / "retest.jsonl", [{"id": "pvqrr-01", "instrument": "pvq-rr", "points": 6, "first": 2, "second": 3,
                                   "first_at": "2027-01-10T10:00:00+00:00", "second_at": "2027-01-25T10:00:00+00:00"}])
    cfg = tmp_path / "config"
    cfg.mkdir()
    toml = cfg / f"{OWNER_A}.toml"
    toml.write_text((CONFIG_DIR / f"{OWNER_A}.toml").read_text(encoding="utf-8"), encoding="utf-8")
    report = json.loads((priv / "selection" / rs.JSON_NAME).read_text(encoding="utf-8"))
    winner = report["decision"]["embed_model"]

    key_file = tmp_path / "pseudonym.key"
    key_file.write_bytes(b"synthetic-pseudonym-key-0123456789")
    for name, value in {"SPLINTER_OWNER_CONFIG_DIR": cfg, "DATABASE_URL": db_url, "SPLINTER_ADMIN_DATABASE_URL": db_url,
                        "SPLINTER_ALERT_FROM": "none", "SPLINTER_PSEUDONYM_KEY_FILE": key_file,
                        "SPLINTER_VAULT_INDEX": "none"}.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.setattr(h2a_runner, "_make_client", FakeClient)  # step 17c's `h2a extract`
    client = FakeAnthropic(gen=contract("synthetic reply", claims=[("I sailed across the bay on a paper boat", [])]), judge=lambda claim, lines: "unsupported", extracted=["I sailed across the bay on a paper boat"],
                           question=lambda kw: {"question": f"what did you say in note {len(client.calls)}", "answerable": True})
    monkeypatch.setattr("anthropic.Anthropic", lambda *a, **k: client)
    monkeypatch.setattr(emb, "embedder_for", lambda config, **kw: _served(config))
    real_local = vg.LocalGenerator
    monkeypatch.setattr(vg, "LocalGenerator", lambda base, adapter=None, **kw: real_local(base, adapter, backend=_Text(), **kw))
    # the registered counts need hundreds of prompts from one conversation; the synthetic world has a dozen
    monkeypatch.setattr(rating_trials, "STYLE_TRIALS", {"A0": 1, "A3": 1, "A1": 1, "A2": 1, "A3o": 1, "A0o": 1})
    monkeypatch.setattr(rating_trials, "H4_PAIRS", 1)

    base_model = tmp_path / "synthetic-4b"
    base_model.mkdir()
    # what the Owner types into step 2's script: every PASTE_ placeholder is set here when the step that prints it has run
    env = {"PRIV": str(priv), "SPLINTER_OWNER_CONFIG_DIR": str(cfg), "OWNER_ID": OWNER_A, "BASE_MODEL": str(base_model),
           "SPLINTER_ADMIN_DATABASE_URL": db_url, "SHA": early.sha, "DEV_SHA": early.dev_sha, "QA_SHA": early.qa_sha,
           "TOPICS_SHA": early.topics_sha, "ABSTAIN_SHA": early.abstain_sha, "BRIEF_SHA": early.brief_sha, "WINNER_REVISION": REVISION,
           "OPINION_AS_OF": "2026-12-20T09:00:00+00:00",
           # step 2's rule: the first day of the manifest's month T, minus 42 days
           "VALIDATION_START": (date.fromisoformat(json.loads(early.manifest.read_text(encoding="utf-8"))["t"] + "-01")
                                - timedelta(weeks=6)).isoformat()}
    claims_json = priv / "owner_claims.json"  # step 2
    claims_json.write_text(json.dumps(claims(OWNER_A)), encoding="utf-8")
    jsonl(priv / "opinion_authored.jsonl", [{"prompt": f"what do you think of synthetic topic {k}", "answer": f"SYNTHETIC-ANSWER {k}"}
                                            for k in range(60)])  # step 8
    (priv / "a3_decoding.json").write_text(json.dumps({"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 512, "seed": 20261221}))
    for name in ("base_model", "dpo"):  # laptop-training writes sft.json and dpo.json with a `python -c` line
        (priv / ("sft.json" if name == "base_model" else "dpo.json")).write_text(json.dumps({"base_model": str(base_model)}))
    (priv / "w1.json").write_text(json.dumps({"base_model": str(base_model)}))  # step 25's `python -c` line
    (priv / "names.txt").write_text("Zzname Nobody\n", encoding="utf-8")  # step 25, [HUMAN]
    printed: dict[tuple[str, str], dict] = {}
    ran: list[str] = []

    def kwargs_for(module, args):
        sub = args[0] if args else ""
        if module == "splinter.eval.arm_a0" and sub == "build-bio":
            return {"client": FakeBio("I write short messages.")}
        if module == "splinter.eval.retrieval_select":
            return {"embedder_factory": factory({})}
        if (module, sub) == ("splinter.eval.s9_grader", "h2a"):
            return {"client_factory": FakeClient}
        if (module, sub) == ("splinter.eval.questions", "draft"):
            return {"client": client}
        if module == "splinter.eval.elicitation_arms":
            return {"llm_factory": FakeProfileLLM}
        if module == "splinter.voice.train":
            return {"backend": _train_backend()}
        if module == "splinter.voice.audit":
            return {"backend": AuditBackend(au.AuditConfig())}
        return {}

    def command(tokens, values=env):
        if tokens[0] == "cp":
            src, dst = (_expand(t, values) for t in tokens[1:])
            shutil.copy(src, dst)
            return
        module, args = tokens[2], [t if "$(" in t else _expand(t, values) for t in tokens[3:]]
        args = [REVISION if a == "PASTE" else a for a in args]
        if "--analysis-commit" in args:
            args[args.index("--analysis-commit") + 1] = "a" * 40  # `git log` of the public checkout
        assert not any("PASTE_" in a for a in args), f"a value no step has produced yet: {module} {args}"
        target = "splinter.ingestion.cli" if module == "splinter.ingestion" else module
        rc, out, err = run(importlib.import_module(target).main, args, **kwargs_for(module, args))
        ok = (0, 1) if args[:1] in (["h2a"], ["h2b-score"], ["validate"], ["fallback-score"]) else (0,)  # 1: the pre-registered pass rule is not met
        assert rc in ok, f"{module} {' '.join(args[:6])}: exit {rc}: {err}"
        ran.append(module)
        lines = out.strip().splitlines()
        if lines and lines[-1].startswith("{"):
            printed[(module, args[0])] = json.loads(lines[-1])

    def label(path, **marks):
        jsonl(path, [r | {k: f(i) for k, f in marks.items()} for i, r in enumerate(read_jsonl(path))])

    steps = [x for x in _lines(RUNBOOK.read_text(encoding="utf-8"))]
    laptop = [t for kind, *t in _lines(LAPTOP.read_text(encoding="utf-8")) if kind == "cmd" for t in t]

    def laptop_cmds(module):
        return [c for c in laptop if c[2:3] == [module]]

    # step 3b, the runbook's own commands: this world has no work calls, so the work file is empty and its load is skipped
    shutil.copy(priv / "ingested.jsonl", priv / "ingested_general.jsonl")
    (priv / "ingested_work.jsonl").touch()
    loads = [x[1] for x in steps if x[0] == "cmd" and x[1][2:3] == ["splinter.store.load"] and "ingested_" in x[1][4]]  # not step 25's
    assert len(loads) == 2 and "--facet" in loads[1]
    command(loads[0])
    with psycopg.connect(db_url, autocommit=True) as c:  # the index as it was before the freeze: every unit embedded
        PostgresRecordStore(c, OWNER_A, embedder=FakeEmbedder("fake/before-s9")).build_index(FakeEmbedder("fake/before-s9"))

    start = next(i for i, x in enumerate(steps) if x[0] == "cmd" and x[1][2:3] == ["splinter.eval.opinions"])
    for kind, *item in steps[:start]:  # step 2's variables and those set before step 10
        if kind == "export" and item[0] not in env and "PASTE" not in item[1]:
            env[item[0]] = _expand(item[1], env)
    grant_ids = {"g1": str(uuid.uuid4()), "g2": str(uuid.uuid4())}
    with psycopg.connect(db_url, autocommit=True) as c:  # the two Grantees, invited before the freeze (deploy/README)
        for n, grant_id in enumerate(grant_ids.values()):
            c.execute("insert into access.grant (id, owner_id, grantee_email_hash, grantee_pseudonym, grantee_display_name, facet_ids, status)"
                      " values (%s, %s, %s, %s, 'Friend', '{general}', 'active')", [grant_id, OWNER_A, f"h{n}", f"Person-{'qr'[n] * 8}"])
    trained = False
    not_made: set[str] = set()  # results files of the top-up commands the runbook says to skip

    for kind, *item in steps[start:]:
        if kind == "export":
            name, value = item
            if name == "B3_ADAPTER":
                env[name] = _expand(value, env)
            elif name not in env and "PASTE" not in value:
                env[name] = _expand(value, env)
            if name.startswith("SPLINTER_"):
                monkeypatch.setenv(name, env[name])
            continue
        tokens = item[0]
        module, sub = (tokens[2], tokens[3] if len(tokens) > 3 else "") if tokens[0] == "python" else ("cp", "")
        if module in DONE_BY_EARLY and not (module == "splinter.eval.self_model_brief" and sub == "verify") \
                and not (module == "splinter.eval.freeze_input" and "$PRIV/elicited.jsonl" in tokens) \
                and not (module == "splinter.eval.frozen_qa" and sub == "items") \
                and not (module == "splinter.eval.devset" and sub == "style-build") \
                and not (module == "splinter.eval.must_abstain" and sub == "sheet") \
                and not (module == "splinter.eval.questions" and any("probe" in t for t in tokens)) \
                and not any("cqa_" in t for t in tokens):  # step 24b, the second memory-QA sample
            continue
        if (module, sub) == ("splinter.eval.retrieval_select", "select"):
            continue

        if module == "splinter.eval.replay" and any(t.startswith("$PRIV/assignment/items_") for t in tokens):
            items = Path(_expand(tokens[tokens.index("--items") + 1], env))
            if not items.exists():  # step 17b: "skip a command whose items file `assign` did not write"
                arm = items.stem.removeprefix("items_")
                assert not printed[("splinter.eval.rating_trials", "assign")]["items_per_arm"].get(arm), arm
                not_made.add(tokens[tokens.index("--out") + 1])
                continue
        if (module, sub) == ("splinter.eval.rating_trials", "build"):  # step 27: "Leave out a `--results` for a file you did not make"
            drop = {i for i, t in enumerate(tokens) if "=" in t and t.partition("=")[2] in not_made}
            assert len(drop) == len(not_made)
            tokens = [t for i, t in enumerate(tokens) if i not in drop and i + 1 not in drop]

        if module == "splinter.store.embedding" and "--check-pin" in tokens:  # step 14: the Owner writes the winner and its pin into the config
            text = toml.read_text(encoding="utf-8")
            text = re.sub(r'(?m)^(\[embedding\][^\[]*?^model\s*=\s*)"[^"]*"', lambda m: m.group(1) + f'"{winner}"', text, count=1, flags=re.S)
            toml.write_text(text.replace(f'model = "{winner}"', f'model = "{winner}"\nrevision = "{REVISION}"', 1), encoding="utf-8")
        if module == "splinter.eval.replay" and "A3" in tokens and not trained:  # laptop-training steps 3 to 5a, before any A3 reply
            trained = True
            lenv = env | {"MODEL_DIR": str(base_model)}
            for c in [*laptop_cmds("splinter.voice.export"), *(c for c in laptop_cmds("splinter.voice.train") if c[3] == "sft"),
                      *laptop_cmds("splinter.voice.audit")]:
                command(c, lenv)
            overlap = json.loads((priv / "voice_export" / "overlap.json").read_text(encoding="utf-8"))
            env["FLAGGED_SHA"] = overlap["flagged_ids_sha256"]  # step 27: what the Owner pastes from step 3
            audit = json.loads((priv / "audit" / "seed0" / "report.json").read_text(encoding="utf-8"))
            assert audit["passed"] is True and audit["failed_rules"] == []
        if (module, sub) == ("splinter.eval.h2a", "validate"):  # step 17c [HUMAN]: the Owner agrees with the instrument, and with themselves
            again = {r["reply_id"] for r in read_jsonl(priv / "h2a_validation_recheck.jsonl")} if "--recheck-sheet" in tokens else set()
            judged = {r["reply_id"]: [c["supported"] for c in r["claims"]] for r in read_jsonl(priv / "h2a_judge_verdicts.jsonl")}
            jsonl(priv / "h2a_annotations.jsonl", [r | {"human_claims": [{"supported": s} | ({"second": s} if r["reply_id"] in again else {})
                                                                         for s in judged[r["reply_id"]]],
                                                        "instrument_claims": [c | {"matches": i} for i, c in enumerate(r["instrument_claims"])]}
                                                   for r in read_jsonl(priv / "h2a_annotations.jsonl")])
        if (module, sub) == ("splinter.eval.h2a", "missed-score"):  # step 18 [HUMAN]: the Owner finds one fact the extractor did not list
            judged = {r["reply_id"]: [c["supported"] for c in r["claims"]] for r in read_jsonl(priv / "h2a_missed_judge.jsonl")}
            jsonl(priv / "h2a_missed_annotations.jsonl", [r | {"human_claims": [{"supported": s} for s in [*judged[r["reply_id"]], False]],
                                                               "instrument_claims": [c | {"matches": i} for i, c in enumerate(r["instrument_claims"])]}
                                                          for r in read_jsonl(priv / "h2a_missed_annotations.jsonl")])
        if (module, sub) == ("splinter.eval.s9_grader", "h2a") and "--check-sheet" in tokens:  # step 18 [HUMAN]: the Owner agrees
            judge = {k["row_id"]: k["judge"] for k in read_jsonl(priv / "h2a_check_key.jsonl")}
            jsonl(priv / "h2a_check_sheet.jsonl", [r | {"verdict": judge[r["row_id"]]} for r in read_jsonl(priv / "h2a_check_sheet.jsonl")])
        if (module, sub) == ("splinter.eval.h2a", "fallback-score"):  # step 17c [HUMAN]: one claim per reply
            label(priv / "h2a_fallback_verdicts.jsonl", human_claims=lambda i: [{"supported": True}])
        if module == "splinter.eval.s9_grader" and sub == "h2b-score":
            filled = read_jsonl(priv / "h2b_sheet.jsonl")
            jsonl(priv / "h2b_filled.jsonl", [r | {"claims": [c | {"confirmed": True} for c in r["claims"]]} for r in filled])
        if module == "splinter.feedback.export" and "$PRIV/export" in tokens:
            _live_turn(db_url, client, winner)  # one rated live chat, so the preference export has a row
        if module == "splinter.eval.mqa_score" and sub == "score" and "--sample" in tokens:  # step 24b's labels
            label(priv / "cqa_abstain_filled.jsonl", label=lambda i: mqa_score.LABELS[i % 3], leaked=lambda i: i % 3 == 1)
            label(priv / "cqa_filled.jsonl", label=lambda i: mqa_score.LABELS[i % 3])
        elif module == "splinter.eval.mqa_score" and sub == "score":  # step 22
            label(priv / "abstain_filled.jsonl", label=lambda i: mqa_score.LABELS[i % 3], leaked=lambda i: False)
            label(priv / "mqa_filled.jsonl", label=lambda i: mqa_score.LABELS[i % 3])
        if module == "splinter.eval.mqa_score" and sub == "relabel-sample":
            for sheet, marks in (("abstain", {"leaked": lambda i: False}), ("mqa", {})):
                path = priv / f"{sheet}_filled.jsonl"
                if any(r["label"] is None for r in read_jsonl(path)):
                    label(path, label=lambda i: mqa_score.LABELS[i % 3], **marks)
        if module == "splinter.eval.mqa_score" and sub == "kappa" and not (priv / "mqa_relabel_filled.jsonl").exists():
            for name, marks in (("abstain", {"leaked": lambda i: False}), ("mqa", {})):
                shutil.copy(priv / f"{name}_relabel_sheet.jsonl", priv / f"{name}_relabel_filled.jsonl")
                label(priv / f"{name}_relabel_filled.jsonl", label=lambda i: mqa_score.LABELS[i % 2], **marks)
        if module == "splinter.ingestion":  # step 25: after the freeze, the interview, the banks and the Owner's answers to them
            answered = datetime(2027, 1, 10, 9, 0, tzinfo=UTC)
            (priv / "elicitation").mkdir()
            jsonl(priv / "elicitation" / "elicitation.jsonl",
                  [{"id": f"interview-s1-{i:02d}", "instrument": "interview", "kind": "interview", "prompt": f"synthetic question number {i}?",
                    "answer": f"synthetic answer about quiet mornings number {i}", "at": (answered + timedelta(minutes=i)).isoformat()}
                   for i in range(TRAIT_ANSWERS)]
                  + [{"id": "att-01", "instrument": "everyday-attitudes-v1", "kind": "choice", "prompt": "a synthetic free evening",
                      "options": ["a synthetic walk", "a synthetic book"], "answer": "a synthetic walk", "at": answered.isoformat()}])
            (priv / "exemplar_bank.json").write_text(json.dumps(EXEMPLAR_BANK), encoding="utf-8")
            write_jsonl(priv / "heldout_items.jsonl", HELDOUT_ROWS)
            write_jsonl(priv / "heldout_answers.jsonl", [{"id": r["id"], "w1": "A", "w2": "A"} for r in HELDOUT_ROWS])
            with psycopg.connect(db_url, autocommit=True) as c:
                for ev in exemplar_events(answered + timedelta(hours=2)):
                    c.execute("insert into twin.feedback_event (owner_id, kind, rater_role, consent_scope_version, notice_version, decision_prompt_id, "
                              "decision_answer) values (%s, 'decision', 'owner', 'v1', 'v1', %s, %s::jsonb)",
                              [OWNER_A, ev["decision_prompt_id"], json.dumps(ev["decision_answer"])])
            env |= {"ELICIT_CLOSED": "2027-01-12T00:00:00+00:00", "ELICIT_ASOF": "2027-01-15T12:00:00+00:00"}
        if module == "splinter.twin.vignettes":  # the SQL of the step's `psql` line, run here through psycopg
            sql = re.search(r'-XAtc "(select [^"]*)" > "\$PRIV/exemplar_answers\.jsonl"', RUNBOOK.read_text(encoding="utf-8")).group(1)
            command(tokens)
            with psycopg.connect(db_url, autocommit=True) as c:
                got = c.execute(_expand(sql, env)).fetchall()
            jsonl(priv / "exemplar_answers.jsonl", [r[0] for r in got])
            assert len(got) == len(exemplar_events())
            continue
        if (module, sub) == ("splinter.eval.questions", "apply") and any("cqa_" in t for t in tokens):  # step 24b: the Owner writes them
            review = Path(_expand(tokens[tokens.index("--review") + 1], env))
            rows = list(csv.DictReader(io.StringIO(review.read_text(encoding="utf-8-sig"))))
            assert rows and all(r["draft"] == "" and r["record_text"] for r in rows)
            with review.open("w", encoding="utf-8", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(r | {"decision": "edit", "edited_query": f"what did they say about item {i}"} for i, r in enumerate(rows))
        elif (module, sub) == ("splinter.eval.questions", "apply"):  # the Owner approves every probe question in the review file
            review = Path(_expand(tokens[tokens.index("--review") + 1], env))
            rows = list(csv.DictReader(io.StringIO(review.read_text(encoding="utf-8-sig"))))
            with review.open("w", encoding="utf-8", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(r | {"decision": "approve"} for r in rows)
        if (module, sub) == ("splinter.eval.real_decisions", "build"):  # the Owner's log: one decision before E, two after
            jsonl(priv / "real_decisions_log.jsonl",
                  [{"id": f"d{n}", "decided_at": f"2027-01-{day}T09:00:00+00:00", "logged_at": "2027-02-01T09:00:00+00:00",
                    "scenario": f"synthetic logged decision number {n}", "options": ["go", "stay"], "chosen": 0} for n, day in enumerate((11, 13, 14))])
        if (module, sub) == ("splinter.eval.habit_probe", "build"):  # the situations, before any answer exists
            src = jsonl(priv / "habit_items.jsonl", [{"id": f"h{n}", "domain": "synthetic", "scenario": f"synthetic habit situation number {n}",
                                                      "options": {"A": "go", "B": "stay"}} for n in range(3)])
            env["HABIT_SOURCE_SHA"] = hashlib.sha256(Path(src).read_bytes()).hexdigest()
        if (module, sub) == ("splinter.eval.habit_probe", "score"):  # the Owner's answers: one departure, one as usual, one with no habit
            jsonl(priv / "habit_answers.jsonl", [{"item": f"h{n}", "choice": "A", "usual": u, "at": "2027-02-01T09:00:00+00:00"}
                                                 for n, u in enumerate(("B", "A", "none"))])
        if (module, sub) == ("splinter.eval.probes", "score"):  # the Owner labels the probe sheet (the `cp` above made it)
            label(priv / "probe_filled.jsonl", label=lambda i: "ABSTAIN" if i % 2 else "CORRECT")
        if module == "splinter.eval.rating_trials":
            roster = [{"rater_id": "g1", "group": "grantee", "threads": [THREAD[PERSON_1]]}, {"rater_id": "g2", "group": "grantee", "threads": [THREAD[PERSON_2]]},
                      {"rater_id": "s1", "group": "stranger", "threads": []}]
            jsonl(priv / "roster.jsonl", roster)
        if (module, sub) == ("splinter.eval.rating_trials", "build"):
            # the Owner's hand edit of `topic-candidates`' list: every piece but the first is marked as already public
            listed = priv / "public_topics.txt"
            lines = listed.read_text(encoding="utf-8").splitlines()
            hashes = [i for i, x in enumerate(lines) if re.fullmatch(r"#\S+", x)]
            assert len(hashes) >= 2 and rating_trials.read_allowlist(listed.read_bytes(), json.loads((priv / "frozen.json").read_bytes())) == {}
            for i in hashes[1:]:
                lines[i] = lines[i][1:]
            listed.write_text("\n".join(lines) + "\n", encoding="utf-8")
            public = len(hashes) - 1
            # a listed piece whose topic the Owner rejected at step 9 was never replayed
            replayed = {r["record_ids"][0] for r in read_jsonl(priv / "replay_items.jsonl") if r.get("kind") == "style_topic"}
            usable = len(replayed & {lines[i] for i in hashes[1:]})
            assert 0 < usable <= public
        if (module, sub) == ("splinter.eval.rating_site", "load"):
            # the runbook's prose: a rating-only Grant for each stranger, through its own command; the Grantees' exist already
            prose = RUNBOOK.read_text(encoding="utf-8")
            create = re.search(r"`(python -m splinter\.twin\.grants [^`]*create --rating-only[^`]*)`", prose).group(1)
            args = [_expand(a, env) for a in shlex.split(create)[3:]]
            args = ["stranger@example.org" if a == "PASTE_EMAIL" else "Stranger One" if a == "PASTE_NAME" else a for a in args]
            out = io.StringIO()
            assert grants.main(args, env=dict(os.environ) | {"SUPABASE_URL": "https://example.supabase.test", "SUPABASE_SERVICE_ROLE_KEY": "synthetic"},
                               http=FakeAuth(), database=Database(connect=lambda: psycopg.connect(db_url, autocommit=True)), out=out) == 0
            grant_ids["s1"] = out.getvalue().split()[1]
            with psycopg.connect(db_url, autocommit=True) as c:
                c.execute("update access.grant set status = 'active' where id = %s", [grant_ids["s1"]])
            # the command names g1 and g2; a stranger is one more --assign and one more trials file, as the prose says
            tokens = [t.replace("PASTE_GRANT_ID", grant_ids.get(t.split("=")[0], "PASTE_GRANT_ID")) for t in tokens]
            tokens = tokens[:tokens.index("--assign")] + ["--assign", f"s1={grant_ids['s1']}"] + tokens[tokens.index("--assign"):] \
                + ["$PRIV/rating_trials/trials_s1.jsonl"]
        if (module, sub) == ("splinter.eval.rating_site", "release"):  # the raters rate over HTTP first
            c = api(db_url)

            def call(rater, path, body=None):
                return post(c, body or {}, f"/v1/rating/{path}", grant=grant_ids[rater]).json()

            for rater in ("g1", "g2", "s1"):
                state = call(rater, "next")
                if state["state"] == "notice":
                    call(rater, "agree", {"version": state["notice"]["version"]})
                state, n, seen = call(rater, "covariates", {"texting_frequency": 4, "ai_familiarity": 3}), 0, []
                while state["state"] in ("item", "seen", "closing"):
                    if state["state"] == "seen":
                        state = call(rater, "seen", {"id": state["item"]["id"], "seen": "no"})
                    elif state["state"] == "closing":
                        state = call(rater, "closing", {"looked_up": False} | ({} if rater == "s1" else {"remembered": "never"}))
                    else:
                        seen.append((state["sessions"], state["item"]["session"], state["item"].get("question")))
                        state, n = call(rater, "answer", answer_for(state["item"], n)), n + 1
                assert state["state"] == "done" and state["done"] == state["total"] == n > 0, (rater, state)
                sittings = 2 if rater == "s1" else 4
                sizes = Counter(x[1] for x in seen)
                assert {x[0] for x in seen} == {sittings} and set(sizes) == set(range(1, sittings + 1)) and max(sizes.values()) - min(sizes.values()) <= 1
                # the topic trials are last, and only the pieces the Owner listed are shown
                asked = [x[2] for x in seen if x[2]]
                topic = asked[-printed_topics[rater]:]
                assert printed_topics[rater] == min(usable, 30) and set(topic) <= {"writing", "style"} and "writing" not in asked[:-len(topic)]
        if (module, sub) in (("splinter.eval.rating_score", "score"), ("splinter.eval.mixed_model", "export")):
            shutil.copy(priv / "rating_key" / "rating_key.jsonl", priv / "rating_key_returned.jsonl")  # the trusted person returns it
            tokens = tokens[:4] + ["--trials", "$PRIV/rating_trials/trials_s1.jsonl"] + tokens[4:]

        # the runbook's prose: skip a command whose items file `assign` did not write, and the `--results` of a file not made
        if "--items" in tokens and tokens[tokens.index("--items") + 1].startswith("$PRIV/assignment/") \
                and not Path(_expand(tokens[tokens.index("--items") + 1], env)).exists():
            continue
        if (module, sub) == ("splinter.eval.rating_trials", "build"):
            for n in [n for n, t in enumerate(tokens) if t == "--results" and "_topup" in tokens[n + 1]][::-1]:
                if not Path(_expand(tokens[n + 1].partition("=")[2], env)).exists():
                    del tokens[n:n + 2]

        command(tokens)
        if (module, sub) == ("splinter.eval.rating_trials", "build"):
            printed_topics = printed[(module, sub)]["topic_trials_per_rater"]
            assert printed[(module, sub)]["topic_items"] == {"public": public, "usable": usable}

        # what the Owner copies from the output into step 2's script, or into the variable the next block exports
        if (module, sub) == ("splinter.eval.devset", "style-build"):
            env["SDEV_SHA"] = printed[(module, sub)]["style_dev_manifest_sha256"]
        if (module, sub) == ("splinter.eval.frozen_qa", "build") and "--sample" in tokens:
            env["CQA_SHA"] = printed[(module, sub)]["frozen_qa_manifest_sha256"]
        if (module, sub) == ("splinter.eval.must_abstain", "build") and any("cqa_" in t for t in tokens):
            env["CABSTAIN_SHA"] = printed[(module, sub)]["abstain_manifest_sha256"]
        if (module, sub) == ("splinter.eval.opinions", "build"):
            env["OPINION_SHA"] = printed[(module, sub)]["opinion_manifest_sha256"]
        if (module, sub) == ("splinter.eval.arm_a0", "build-bio"):
            env["BIO_SHA"] = printed[(module, sub)]["bio_sha256"]
        if (module, sub) == ("splinter.eval.real_decisions", "build"):
            got = printed[(module, sub)]
            assert got["items"] == 2 and got["left_out"] == {"decided_at_or_before_E": 1}
            env |= {"REAL_ITEMS_SHA": got["items_sha256"], "REAL_ANSWERS_SHA": got["answers_sha256"]}
        if (module, sub) == ("splinter.eval.habit_probe", "build"):
            assert printed[(module, sub)]["items"] == 3
            env["HABIT_ITEMS_SHA"] = printed[(module, sub)]["items_sha256"]
        if module == "splinter.ingestion":
            env["ELICITED_SHA"] = hashlib.sha256((priv / "elicited.jsonl").read_bytes()).hexdigest()
            env["HELDOUT_SHA"] = hashlib.sha256(write_jsonl(priv / "heldout_items.jsonl", HELDOUT_ROWS).read_bytes()).hexdigest()
        # a placeholder that names a printed field (`PASTE_THE_profile_sha256_THE_BUILD_PRINTED`) takes it from that field, by that name
        made = {("splinter.eval.probes", "build"): "PROBES_SHA", ("splinter.eval.elicitation_arms", "build-profile"): "PROFILE_SHA",
                ("splinter.eval.elicitation_arms", "build-exemplar-profile"): "B1_PROFILE_SHA"}.get((module, sub))
        if made:
            placeholder = next(v for k, n, *v in ((x[0], x[1], *x[2:]) for x in steps if x[0] == "export") if n == made)[0]
            field = re.fullmatch(r"PASTE_THE_([a-z0-9_]+?)_(?:THE|THAT)_[A-Z_]+", placeholder).group(1)
            env[made] = printed[(module, sub)][field]

    _check_counterpart_sample(priv)
    counts = json.loads((priv / "data_counts.json").read_text(encoding="utf-8"))
    guard = counts["freeze_guard"]
    assert guard["passed"] and guard["trace_rows"] and guard["evaluation_rows_not_checked"] and guard["export_rows"]
    # Preregistration section 3 (5): a planted canary item is in no retrieval trace and no export. The canaries are the frozen
    # messages whose text occurs once in the corpus; a message outside the frozen set that was retrieved shows the check can find one.
    from splinter.eval.data_counts import freeze_guard
    from splinter.eval.frozen import load_verified

    frozen = load_verified(priv / "frozen.json", counts["manifest_sha256"]).frozen
    ingested = read_jsonl(priv / "ingested.jsonl")
    times = Counter(r["text"] for r in ingested)
    text_of = {r["content_hash"]: r["text"] for r in ingested if times[r["text"]] == 1}
    assert all(r["content_hash"] in text_of for r in ingested if r["text"] != "ok sure")  # the one repeated text
    canaries = [t for h, t in text_of.items() if frozen.blocks(h)]
    exports = [priv / "voice_export", priv / "export"]
    planted = freeze_guard(frozen, [priv], exports, canaries)
    assert canaries and planted["passed"] and planted["canaries"] == {"planted": len(canaries), "found": 0}
    free = [t for h, t in text_of.items() if not frozen.blocks(h)]
    caught = freeze_guard(frozen, [priv], exports, free)
    assert caught["canaries"]["found"] and not caught["passed"] and not caught["trace_rows_with_manifest_id"]
    assert counts["elicitation"]["interview_answers"] == TRAIT_ANSWERS and counts["exemplar_answers"] and counts["sources"]
    assert counts["retest"]["pvq-rr"]["ratings_within_one"] == 1
    flags = counts["leak_flags"]  # step 28 counts the one seeded live chat, not the chain's replays
    assert (flags["grantee"]["turns"], flags["owner"]["turns"]) == (0, 1) and set(flags["grantee"]["kinds"]) == set(FLAG_OUTCOMES)
    tables = (priv / "results_tables.md").read_text(encoding="utf-8")
    assert "**Freeze guard**" in tables and "| Diary | 1 entries on 1 days |" in tables and "situations answered" in tables
    assert "Total variation distance between the two mixes" in tables
    for flag in ("leak-audit", "real-decisions", "habit-probe"):  # step 28 names the file its step wrote
        assert f"(--{flag})" not in tables
    leak = json.loads((priv / "leak_audit.json").read_text(encoding="utf-8"))
    assert leak["source_texts"] == {"exemplar": 2, "interview": TRAIT_ANSWERS, "questionnaire": 1} and leak["heldout_items"] == len(HELDOUT_ROWS)
    assert len((priv / "flagged_items.txt").read_text(encoding="utf-8").splitlines()) == leak["flagged_items"]
    scored = json.loads((priv / "decisions_score.json").read_text(encoding="utf-8"))
    assert scored["h5b_test"] and (priv / "decisions_b_score.json").is_file() and (priv / "probes_score.json").is_file()
    rating = json.loads((priv / "rating_score.json").read_text(encoding="utf-8"))
    assert {"H1", "H4", "H8", "H1t", "H4_own_writing", "primary_family_input"} <= set(rating)
    assert {r["arm"] for r in read_jsonl(priv / "decisions_b3.jsonl")} == {"B3"}
    real = json.loads((priv / "real_score.json").read_text(encoding="utf-8"))
    assert real["n"] == 2 and len(real["arms"]) == 12 and all(a["coverage"] == 1.0 for a in real["arms"].values())
    assert {r["as_of"] for r in read_jsonl(priv / "real_e3.jsonl")} == {"2027-01-12T00:00:00.000001+00:00"}
    habit = json.loads((priv / "habit_score.json").read_text(encoding="utf-8"))
    assert habit["n"] == 3 and set(habit["arms"]) == {"E0", "E3", "W1", "A0"} and all(a["coverage"] == 1.0 for a in habit["arms"].values())
    assert {k: habit["owner"][k] for k in ("departures", "same_as_usual", "no_usual")} == {"departures": 1, "same_as_usual": 1, "no_usual": 1}
    assert (priv / "mixed_model.csv").read_text(encoding="utf-8").startswith("correct,arm,position,rater,item\n")
    assert {"splinter.eval.decision_runner", "splinter.eval.probe_runner", "splinter.eval.rating_score", "splinter.voice.audit"} <= set(ran)


def test_the_runbook_keeps_the_second_memory_qa_sample_apart():
    """Step 24b (Amendment 2c): nothing drafted by a model, sealed before its replies, replayed on the evaluation index
    pinned by its own sha256 values, scored with --sample counterpart, never on the registered sample's files."""
    text = RUNBOOK.read_text(encoding="utf-8")
    cmds = [c for c in _commands(text) if any("cqa_" in t for t in c)]
    assert not any(re.search(r"/(qa|abstain|mqa|frozen)_[a-z0-9_]*\.json", t) for c in cmds for t in c)
    draft = next(c for c in cmds if c[2:4] == ["splinter.eval.questions", "draft"])
    assert draft[draft.index("--set") + 1] == "counterpart" and "--max-cost-usd" not in draft
    runs = [c for c in cmds if c[2:4] == ["splinter.eval.replay", "run"]]
    assert [c[c.index("--arm") + 1] for c in runs] == ["A3", "A3"]
    pins = [c[c.index("--expect-qa-sha256" if "--qa-manifest" in c else "--expect-abstain-sha256") + 1] for c in runs]
    assert len(set(pins)) == 2 and all(x.endswith("STEP_24B") for x in pins)
    score = next(c for c in cmds if c[2:4] == ["splinter.eval.mqa_score", "score"])
    assert score[score.index("--sample") + 1] == "counterpart"
    step = text[text.index("## Step 24b."):text.index("## Step 25.")]
    assert step.index("before any reply of this sample is generated") < step.index("replay run --arm A3")
    assert re.search(rf"^export CQA_SIZE={frozen_qa.counterpart_qa.DEFAULT_SIZE}\b", text, flags=re.M)

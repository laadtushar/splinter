"""S8, preference export: TRL DPO and KTO files from feedback, without a database (the rules are pure).
The Postgres reader and the CLI end to end are in test_feedback_export_db.py."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import preference_fixtures as fx
from elicitation_fixtures import bank_files
from splinter.eval.testset import FrozenTestSet
from splinter.feedback import export as exp
from splinter.feedback.build import REASONS, FrozenSetNotLoaded, build_export
from splinter.feedback.exemplars import is_choice
from splinter.feedback.model import ExportSource
from splinter.private_files import PublicRepoError, refuse_public_repo
from splinter.twin.guidance import ExemplarSet
from splinter.twin.vignettes import HeldOutSet, VignetteBank
from splinter.voice.train import load_preference_dir

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "docs" / "examples" / "preference-export"
FIXED_TIME = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)


def build(src=None, frozen=None, **kw):
    return build_export(src or fx.mixed_source(), frozen or fx.frozen(), validation_start=fx.VAL_START, validation_end=fx.VAL_END, **kw)


def write(src, out: Path, frozen=None, **kw) -> dict:
    return exp.export_to_dir(src, frozen or fx.frozen(), out, validation_start=fx.VAL_START, validation_end=fx.VAL_END,
                             exported_at=FIXED_TIME, code_version="test", **kw)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- TRL dataset formats: https://huggingface.co/docs/trl/dataset_formats (Preference; Unpaired preference) ------------

def check_messages(msgs, *, last_role: str) -> None:
    assert isinstance(msgs, list) and msgs
    for m in msgs:
        assert set(m) == {"role", "content"} and m["role"] in ("user", "assistant", "system")
        assert isinstance(m["content"], str) and m["content"].strip()
    assert msgs[-1]["role"] == last_role


def check_trl(row: dict, fmt: str) -> None:
    """The documented conversational shapes, with an explicit prompt: preference = prompt/chosen/rejected message
    lists; unpaired preference = prompt/completion message lists and a boolean label. Nothing else is in the row."""
    if fmt == "dpo":
        assert set(row) == {"prompt", "chosen", "rejected"}
        check_messages(row["prompt"], last_role="user")
        for k in ("chosen", "rejected"):
            assert len(row[k]) == 1
            check_messages(row[k], last_role="assistant")
        assert row["chosen"] != row["rejected"]
    else:
        assert set(row) == {"prompt", "completion", "label"}
        check_messages(row["prompt"], last_role="user")
        assert len(row["completion"]) == 1
        check_messages(row["completion"], last_role="assistant")
        assert type(row["label"]) is bool
    roles = [m["role"] for m in row["prompt"]]
    assert all(a != b for a, b in zip(roles, roles[1:], strict=False))  # turns alternate


def test_output_validates_against_the_trl_dataset_formats(tmp_path):  # S8 acceptance 1
    out = tmp_path / "o"
    m = write(fx.mixed_source(), out)
    n = 0
    for fmt in exp.FORMATS:
        for split in exp.SPLITS:
            rows = read_jsonl(out / f"{fmt}.{split}.jsonl")
            assert len(rows) == m["rows"][fmt][split]
            for r in rows:
                check_trl(r, fmt)
                n += 1
    assert n == 8 and m["rows"] == {"dpo": {"train": 4, "validation": 1}, "kto": {"train": 3, "validation": 0}}
    # the validator itself rejects the shapes TRL would not take
    with pytest.raises(AssertionError):
        check_trl({"prompt": "plain string", "chosen": "x", "rejected": "y"}, "dpo")
    with pytest.raises(AssertionError):
        check_trl({"prompt": [{"role": "user", "content": "hi"}], "completion": [{"role": "assistant", "content": "yo"}], "label": 1}, "kto")


def test_rows_carry_the_expected_pairs_labels_and_prompts():
    rows = {r.meta["event_id"]: r for r in build().rows}
    r1 = rows[fx.uid(5001)]  # style rewrite: chosen = the Owner's rewrite, rejected = the Twin's reply
    assert r1.fmt == "dpo" and r1.split == "train"
    assert r1.body == {"prompt": [{"role": "user", "content": "what are you doing on saturday?"}],
                       "chosen": [{"role": "assistant", "content": "owner rewrite 1"}],
                       "rejected": [{"role": "assistant", "content": "nothing much, maybe the market"}]}
    r2 = rows[fx.uid(5002)]  # the prompt carries the conversation's earlier turns
    assert [m["content"] for m in r2.body["prompt"]] == ["what are you doing on saturday?", "nothing much, maybe the market", "which market?"]
    r7 = rows[fx.uid(5007)]  # pick position 1: chosen = candidate 1, rejected = the other; sampling probability kept
    assert r7.body["chosen"][0]["content"] == "lazy day" and r7.body["rejected"][0]["content"] == "lazy day, maybe a walk"
    assert r7.meta["sampling_probability"] == pytest.approx(0.2) and r7.meta["source"] == "pick"
    assert rows[fx.uid(5008)].body["label"] is True and rows[fx.uid(5009)].body["label"] is False
    assert rows[fx.uid(5008)].meta["source"] == "thumb_up"
    r4 = rows[fx.uid(5004)]
    assert r4.split == "validation" and r4.meta["source"] == "rewrite_style"
    assert len(r4.body["prompt"]) == 2 * 3 + 1  # three earlier turns of the conversation, then this one


def test_prompt_window_skips_erased_turns_and_is_capped():
    c = fx.uid(950)
    ts = [fx.turn(i, conv=c, idx=i, user=f"u{i}", reply=f"r{i}") for i in range(6)]
    ts[2] = dataclasses.replace(ts[2], erased=True, user_message="", reply_text="")
    e = fx.rewrite(1, ts[5], "style")
    full = build(fx.source(ts, [e], agreed=()), max_prior_turns=10).rows[0].body["prompt"]
    assert [m["content"] for m in full] == ["u0", "r0", "u1", "r1", "u3", "r3", "u4", "r4", "u5"]
    short = build(fx.source(ts, [e], agreed=()), max_prior_turns=1).rows[0].body["prompt"]
    assert [m["content"] for m in short] == ["u4", "r4", "u5"]
    assert [m["content"] for m in build(fx.source(ts, [e], agreed=()), max_prior_turns=0).rows[0].body["prompt"]] == ["u5"]


def test_every_exclusion_is_counted_once_under_its_reason():
    b = build()
    assert b.events_seen == 29 and len(b.rows) == 8
    assert sum(b.excluded.values()) == b.events_seen - len(b.rows)
    assert set(b.excluded) <= set(REASONS)
    assert dict(b.excluded) == {
        "fact_rewrite": 1, "rewrite_untagged": 1, "outside_windows": 1, "grant_not_active": 1, "consent_withdrawn": 1,
        "no_agreement": 1, "revoked_event": 1, "exclude_from_training": 2, "paused_turn": 1, "canned_reply": 1,
        "failed_claim_check": 1, "frozen_evidence": 3, "frozen_text": 1, "erased_turn": 1, "other_owner": 1,
        "unsupported_kind": 1, "identical_pair": 1, "duplicate": 1}


# --- acceptance 2: consent and revocation are applied at export time -----------------------------------------------------

def test_an_event_revoked_after_a_first_export_disappears_from_a_second(tmp_path):  # S8 acceptance 2
    src = fx.mixed_source()
    first = write(src, tmp_path / "one")
    revoked = {fx.uid(5001), fx.uid(5008)}
    src2 = dataclasses.replace(src, events=[dataclasses.replace(e, revoked_at=fx.day(130)) if e.id in revoked else e for e in src.events])
    second = write(src2, tmp_path / "two")
    ids1 = {r["event_id"] for r in read_jsonl(tmp_path / "one" / "dpo.train.meta.jsonl") + read_jsonl(tmp_path / "one" / "kto.train.meta.jsonl")}
    ids2 = {r["event_id"] for r in read_jsonl(tmp_path / "two" / "dpo.train.meta.jsonl") + read_jsonl(tmp_path / "two" / "kto.train.meta.jsonl")}
    assert revoked <= ids1 and not (revoked & ids2) and ids1 - revoked == ids2
    assert first["excluded_by_reason"]["revoked_event"] == 1 and second["excluded_by_reason"]["revoked_event"] == 3


def test_a_grant_revoked_or_consent_withdrawn_after_a_first_export_drops_that_grantees_rows():
    src = fx.mixed_source()
    before = {r.meta["event_id"] for r in build(src).rows}
    assert fx.uid(5008) in before and fx.uid(5009) in before
    grants = dict(src.grants) | {fx.G_OK: fx.GrantState(fx.G_OK, "revoked")}
    after = {r.meta["event_id"] for r in build(dataclasses.replace(src, grants=grants)).rows}
    assert not ({fx.uid(5008), fx.uid(5009), fx.uid(5010)} & after)  # all three sit on that Grantee's turns
    withdrawn = {r.meta["event_id"] for r in build(dataclasses.replace(src, withdrawn_grants=frozenset({fx.G_OK, fx.G_WITHDRAWN}))).rows}
    assert withdrawn == after


def test_withdrawn_revoked_unagreed_and_erased_grantee_rows_never_appear():
    ids = {r.meta["event_id"] for r in build().rows}
    for n in (11, 12, 13, 24):  # revoked Grant, withdrawn consent, no agreement, erased turn
        assert fx.uid(5000 + n) not in ids


def test_a_missing_grant_is_treated_as_not_active():
    src = fx.mixed_source()
    b = build(dataclasses.replace(src, grants={}))
    assert not any(r.meta["turn_id"] in {fx.uid(1010), fx.uid(1011)} for r in b.rows)  # the active Grantee's turns


# --- acceptance 3: the frozen set ------------------------------------------------------------------------------------------

def test_no_row_contains_frozen_text_and_frozen_evidence_is_dropped(tmp_path):  # S8 acceptance 3
    out = tmp_path / "o"
    m = write(fx.mixed_source(), out)
    blob = " ".join(p.read_text(encoding="utf-8").casefold() for p in out.glob("*.jsonl"))
    assert fx.FROZEN_TEXT not in blob
    assert "frozen evidence" not in blob and "neighbour" not in blob
    assert m["excluded_by_reason"]["frozen_evidence"] == 3 and m["excluded_by_reason"]["frozen_text"] == 1
    for r in build().rows:  # normalised check over prompt, chosen and rejected
        for k in ("prompt", "chosen", "rejected", "completion"):
            for msg in r.body.get(k, ()):
                assert fx.FROZEN_TEXT not in " ".join(msg["content"].casefold().split())


def test_frozen_text_in_a_prior_turn_of_the_prompt_drops_the_row():
    c = fx.uid(951)
    t0 = fx.turn(1, conv=c, idx=0, user=f"remember that {fx.FROZEN_TEXT}?", reply="yes")
    t1 = fx.turn(2, conv=c, idx=1, user="and then?", reply="nothing")
    b = build(fx.source([t0, t1], [fx.rewrite(1, t1)], agreed=()))
    assert not b.rows and b.excluded["frozen_text"] == 1


def test_a_prior_turn_whose_evidence_is_frozen_drops_the_row():
    c = fx.uid(952)
    t0 = fx.turn(1, conv=c, idx=0, evidence=(fx.FROZEN_ID,))
    t1 = fx.turn(2, conv=c, idx=1)
    b = build(fx.source([t0, t1], [fx.rewrite(1, t1)], agreed=()))
    assert not b.rows and b.excluded["frozen_evidence"] == 1


def test_the_export_fails_closed_without_a_loaded_frozen_set(tmp_path):
    src = fx.mixed_source()
    for bad in (None, FrozenTestSet([]), FrozenTestSet([fx.FROZEN_ID]), "manifest.json"):  # none, empty, no sha256, not a FrozenTestSet
        with pytest.raises(FrozenSetNotLoaded):
            build_export(src, bad, validation_start=fx.VAL_START, validation_end=fx.VAL_END)
        with pytest.raises(FrozenSetNotLoaded):
            exp.export_to_dir(src, bad, tmp_path / "never", validation_start=fx.VAL_START, validation_end=fx.VAL_END)
    assert not (tmp_path / "never").exists()


def test_frozen_texts_too_short_to_tell_apart_are_left_to_the_id_check():
    t = fx.turn(1, conv=fx.uid(953), reply="ok")
    b = build(fx.source([t], [fx.thumb(1, t)], frozen_texts=("ok",), agreed=()))
    assert len(b.rows) == 1


# --- acceptance 4: the time split -------------------------------------------------------------------------------------------

def windows_ok(b, start: datetime, end: datetime) -> None:
    train = [datetime.fromisoformat(r.meta["date"]) for r in b.rows if r.split == "train"]
    val = [datetime.fromisoformat(r.meta["date"]) for r in b.rows if r.split == "validation"]
    assert all(d < start for d in train) and all(start <= d < end for d in val)
    assert not train or not val or max(train) < min(val)  # no overlap
    ids_t = {r.meta["event_id"] for r in b.rows if r.split == "train"}
    ids_v = {r.meta["event_id"] for r in b.rows if r.split == "validation"}
    assert not (ids_t & ids_v)


@settings(max_examples=60, deadline=None)
@given(days=st.lists(st.integers(min_value=0, max_value=400), min_size=1, max_size=40),
       start=st.integers(min_value=1, max_value=390), width=st.integers(min_value=1, max_value=60),
       basis=st.sampled_from(["as_of", "created_at"]))
def test_train_rows_all_precede_the_validation_window_and_never_overlap(days, start, width, basis):  # S8 acceptance 4
    vs, ve = fx.day(start), fx.day(start + width)
    turns, events = [], []
    for i, d in enumerate(days):
        t = dataclasses.replace(fx.turn(i, conv=fx.uid(3000 + i), when=fx.day(d)), as_of=fx.day(d), created_at=fx.day(d) + timedelta(hours=5))
        turns.append(t)
        events.append(fx.thumb(i, t, "up" if i % 2 else "down"))
    b = build_export(fx.source(turns, events, agreed=()), fx.frozen(), validation_start=vs, validation_end=ve, date_basis=basis)
    windows_ok(b, vs, ve if basis == "as_of" else ve)
    inside = [t for t in turns if (t.as_of if basis == "as_of" else t.created_at) < ve]
    assert len(b.rows) == len(inside)  # nothing dropped inside the windows, everything at or after the end dropped


def test_the_split_boundary_is_a_parameter_and_a_row_on_it_is_validation():
    t = fx.turn(1, conv=fx.uid(954), when=fx.day(10))
    src = fx.source([t], [fx.thumb(1, t)], agreed=())
    on = build_export(src, fx.frozen(), validation_start=fx.day(10), validation_end=fx.day(20))
    assert [r.split for r in on.rows] == ["validation"]
    after = build_export(src, fx.frozen(), validation_start=fx.day(11), validation_end=fx.day(20))
    assert [r.split for r in after.rows] == ["train"]
    at_end = build_export(src, fx.frozen(), validation_start=fx.day(5), validation_end=fx.day(10))
    assert not at_end.rows and at_end.excluded["outside_windows"] == 1


def test_bad_windows_are_refused():
    src = fx.mixed_source()
    with pytest.raises(ValueError):
        build_export(src, fx.frozen(), validation_start=datetime(2026, 3, 1), validation_end=fx.VAL_END)  # naive
    with pytest.raises(ValueError):
        build_export(src, fx.frozen(), validation_start=fx.VAL_END, validation_end=fx.VAL_START)
    with pytest.raises(ValueError):
        build(src, date_basis="wall_clock")


def test_a_seeded_shuffle_of_the_input_changes_nothing(tmp_path):
    src = fx.mixed_source()
    rng = random.Random(65)
    turns, events = list(src.turns), list(src.events)
    rng.shuffle(turns), rng.shuffle(events)
    write(src, tmp_path / "a")
    write(dataclasses.replace(src, turns=turns, events=events), tmp_path / "b")
    for p in sorted((tmp_path / "a").iterdir()):
        assert p.read_bytes() == (tmp_path / "b" / p.name).read_bytes()


# --- acceptance 5: fact rewrites and failed-check thumbs -----------------------------------------------------------------------

def test_fact_rewrites_and_thumbs_on_failed_claim_checks_never_appear(tmp_path):  # S8 acceptance 5
    b = build()
    ids = {r.meta["event_id"] for r in b.rows}
    assert fx.uid(5003) not in ids  # fact rewrite
    assert fx.uid(5018) not in ids and fx.uid(5019) not in ids  # thumbs on the failed-check turn, flagged or not
    assert all(r.meta["source"] != "rewrite_fact" for r in b.rows)
    assert {r.meta["source"] for r in b.rows} <= {"rewrite_style", "rewrite_judgement", "pick", "thumb_up", "thumb_down"}


def test_a_thumb_with_a_stale_flag_is_still_caught_from_the_turns_claim_check():
    t = fx.turn(1, conv=fx.uid(955), claim_check=({"index": 0, "passed": True}, {"index": 1, "passed": False}))
    b = build(fx.source([t], [fx.thumb(1, t, exclude_from_training=False)], agreed=()))
    assert not b.rows and b.excluded["failed_claim_check"] == 1
    ok = fx.turn(2, conv=fx.uid(956), claim_check=({"index": 0, "passed": True},))
    assert len(build(fx.source([ok], [fx.thumb(2, ok)], agreed=())).rows) == 1


def test_a_rewrite_on_a_failed_check_turn_is_kept_it_is_the_owners_own_correction():
    t = fx.turn(1, conv=fx.uid(957), claim_check=({"index": 0, "passed": False},))
    assert len(build(fx.source([t], [fx.rewrite(1, t, "judgement")], agreed=())).rows) == 1


# --- Owner-only scope, picks ----------------------------------------------------------------------------------------------------

def test_another_owners_rows_never_appear():
    mine = fx.turn(1, conv=fx.uid(958))
    theirs = fx.turn(2, conv=fx.uid(959), owner=fx.OTHER_OWNER, reply="their reply")
    # an event of this Owner pointing at another Owner's turn, and the other Owner's own event
    cross = dataclasses.replace(fx.thumb(1, mine), twin_turn_id=theirs.id)
    b = build(fx.source([mine, theirs], [cross, fx.thumb(2, theirs), fx.thumb(3, mine)], agreed=()))
    assert [r.meta["event_id"] for r in b.rows] == [fx.uid(5003)]
    assert b.excluded["other_owner"] == 2


def test_picks_need_a_resolvable_pair():
    cand = (fx.uid(7101), fx.uid(7102))
    t = fx.turn(1, conv=fx.uid(960), candidates=cand)
    texts = {cand[0]: "first", cand[1]: "second"}
    ok = build(fx.source([t], [fx.pick(1, t, 0)], candidate_texts=texts, agreed=()))
    assert ok.rows[0].body["chosen"][0]["content"] == "first" and ok.rows[0].body["rejected"][0]["content"] == "second"
    assert build(fx.source([t], [fx.pick(1, t, 0)], candidate_texts={cand[0]: "first"}, agreed=())).excluded["candidate_unresolved"] == 1
    one = fx.turn(2, conv=fx.uid(961), candidates=(cand[0],))
    assert build(fx.source([one], [fx.pick(2, one, 0)], candidate_texts=texts, agreed=())).excluded["pick_not_pair"] == 1
    none = fx.turn(3, conv=fx.uid(962))
    assert build(fx.source([none], [fx.pick(3, none, 0)], agreed=())).excluded["pick_not_pair"] == 1
    clash = dataclasses.replace(fx.pick(1, t, 0), chosen_candidate_id=cand[1])
    assert build(fx.source([t], [clash], candidate_texts=texts, agreed=())).excluded["pick_inconsistent"] == 1
    by_id = dataclasses.replace(fx.pick(1, t, 0), pick_position=None)
    assert build(fx.source([t], [by_id], candidate_texts=texts, agreed=())).rows[0].body["chosen"][0]["content"] == "first"


def test_a_grantee_cannot_be_the_rater_of_a_rewrite_or_pick():
    t = fx.turn(1, conv=fx.uid(963), grant=fx.G_OK)
    e = fx.rewrite(1, t, "style", rater_role="grantee", rater_grant_id=fx.G_OK)
    b = build(fx.source([t], [e], agreed={t.conversation_id}))
    assert not b.rows and b.excluded["not_owner_rater"] == 1


def test_a_grantee_thumb_needs_both_the_turns_and_the_raters_grant_to_be_active():
    t = fx.turn(1, conv=fx.uid(964), grant=fx.G_OK)
    other = dataclasses.replace(fx.thumb(1, t), rater_grant_id=fx.G_REVOKED)
    b = build(fx.source([t], [other], agreed={t.conversation_id}))
    assert not b.rows and b.excluded["grant_not_active"] == 1


# --- manifest and files --------------------------------------------------------------------------------------------------------

def test_the_manifest_has_counts_hashes_and_no_text(tmp_path):
    out = tmp_path / "o"
    m = write(fx.mixed_source(), out)
    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == m
    assert m["frozen_manifest_sha256"] == "f" * 64 and m["exported_at"] == "2026-12-19T12:00:00+00:00" and m["code_version"] == "test"
    assert m["events_seen"] == 29 and set(m["excluded_by_reason"]) == set(REASONS)
    assert sum(m["excluded_by_reason"].values()) + sum(sum(v.values()) for v in m["rows"].values()) == m["events_seen"]
    assert m["rows_by_source"] == {"pick": 1, "rewrite_judgement": 1, "rewrite_style": 3, "thumb_down": 2, "thumb_up": 1}
    assert set(m["files"]) == {f"{f}.{s}{x}.jsonl" for f in exp.FORMATS for s in exp.SPLITS for x in ("", ".meta")}
    for name, digest in m["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    text = (out / "manifest.json").read_text(encoding="utf-8")
    for t in fx.mixed_source().turns:
        assert (not t.reply_text or t.reply_text not in text) and (not t.user_message or t.user_message not in text)
    assert m["parameters"]["validation_start"] == fx.VAL_START.isoformat() and m["parameters"]["date_basis"] == "as_of"


def test_meta_lines_align_with_rows_and_name_no_text(tmp_path):
    out = tmp_path / "o"
    write(fx.mixed_source(), out)
    for fmt in exp.FORMATS:
        for split in exp.SPLITS:
            rows, meta = read_jsonl(out / f"{fmt}.{split}.jsonl"), read_jsonl(out / f"{fmt}.{split}.meta.jsonl")
            assert len(rows) == len(meta)
            for m in meta:
                assert set(m) == {"event_id", "turn_id", "date", "rater_role", "sampling_probability", "source"}


def test_the_committed_synthetic_example_is_what_the_code_writes(tmp_path):
    """`docs/examples/preference-export/` is generated from the synthetic fixtures. Regenerate after a deliberate change:
    UPDATE_EXPORT_EXAMPLE=1 pytest tests/test_feedback_export.py -k committed"""
    out = EXAMPLE if os.environ.get("UPDATE_EXPORT_EXAMPLE") else tmp_path / "o"
    write(fx.mixed_source(), out)
    assert sorted(p.name for p in EXAMPLE.iterdir()) == sorted(p.name for p in out.iterdir())
    for p in EXAMPLE.iterdir():
        assert p.read_bytes() == (out / p.name).read_bytes(), f"{p.name} is stale: rerun with UPDATE_EXPORT_EXAMPLE=1"


# --- acceptance 6: the CLI and the public repo ----------------------------------------------------------------------------------------

def test_the_cli_refuses_an_output_inside_the_public_repo(capsys, monkeypatch, tmp_path):  # S8 acceptance 6
    monkeypatch.delenv("DATABASE_URL", raising=False)
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    for sub in ("export-out", "core/tests/out", "docs/examples/preference-export", "."):
        target = REPO / sub
        before = target.exists()
        rc = exp.main(["--out", str(target), "--frozen", str(tmp_path / "m.json"), "--expect-sha256", "0" * 64, "--owner-id", fx.OWNER, "--claims-json", str(claims),
                       "--validation-start", "2026-03-01"])
        assert rc == 1 and "public repo" in capsys.readouterr().err
        assert target.exists() == before
    assert not (REPO / "export-out").exists()


def test_a_symlink_into_the_public_repo_is_refused(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(REPO, target_is_directory=True)
    with pytest.raises(PublicRepoError):
        refuse_public_repo(link / "out")


def test_the_cli_fails_closed_without_a_readable_frozen_manifest(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused.invalid/none")  # never reached: the manifest is read first
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    out = tmp_path / "private" / "out"
    rc = exp.main(["--out", str(out), "--frozen", str(tmp_path / "missing.json"), "--expect-sha256", "0" * 64, "--owner-id", fx.OWNER, "--claims-json", str(claims),
                   "--validation-start", "2026-03-01"])
    assert rc == 1 and "frozen" in capsys.readouterr().err and not out.exists()


def test_the_export_package_imports_no_database_driver():
    import ast

    pkg = REPO / "core" / "src" / "splinter" / "feedback"
    for f in pkg.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
            assert not any(n.split(".")[0] in ("psycopg", "psycopg_pool") for n in names), f.name


# --- the exemplar bank's pairs (arm B3) --------------------------------------------------------------------------------

def _exemplars(tmp_path):
    f = bank_files(tmp_path)
    return f, ExemplarSet.build(VignetteBank.load(f.bank), read_jsonl(f.answers), heldout=HeldOutSet.load(f.manifest))


def test_exemplar_pairs_join_the_dpo_train_file_in_both_orders_with_the_letter_alone(tmp_path):
    _, ex = _exemplars(tmp_path)
    out = tmp_path / "out"
    base, m = write(fx.mixed_source(), tmp_path / "base"), write(fx.mixed_source(), out, exemplars=ex)
    n = len(ex.items)
    assert n and m["rows"]["dpo"]["train"] == base["rows"]["dpo"]["train"] + 2 * n and m["rows"]["dpo"]["validation"] == base["rows"]["dpo"]["validation"]
    assert m["rows_by_source"]["decision"] == 2 * n and "exemplars" not in base
    assert m["exemplars"] == {"exemplar_set_sha256": ex.sha256, "pairs": n, "pairs_with_frozen_text": 0}
    _, train, _, _ = load_preference_dir(out)  # the trainer reads it
    rows = [r for r, meta in zip(train, read_jsonl(out / "dpo.train.meta.jsonl")) if meta["source"] == "decision"]
    for r in rows:
        check_trl(r, "dpo")
    assert [is_choice(r) for r in train] == [r in rows for r in train]  # what the trainer scores on the letter alone: these rows, no other
    assert sorted(r["chosen"][0]["content"] for r in rows) == ["A."] * n + ["B."] * n  # neither letter is favoured
    for e in ex.items:
        mine = {r["chosen"][0]["content"][0]: r["prompt"][0]["content"] for r in rows if e.scenario in r["prompt"][0]["content"]}
        assert all(f"Option {letter}: {e.chosen}" in text for letter, text in mine.items()) and set(mine) == {"A", "B"}


def test_an_exemplar_pair_holding_frozen_text_is_dropped_and_none_left_is_refused(tmp_path):
    _, ex = _exemplars(tmp_path)
    src = dataclasses.replace(fx.mixed_source(), frozen_texts=[ex.items[0].scenario])
    held = sum(ex.items[0].scenario in e.scenario for e in ex.items)
    assert write(src, tmp_path / "out", exemplars=ex)["exemplars"]["pairs_with_frozen_text"] == held
    with pytest.raises(ValueError, match="no decision pair"):
        write(dataclasses.replace(src, frozen_texts=[e.scenario for e in ex.items]), tmp_path / "none", exemplars=ex)


def test_the_cli_takes_the_three_exemplar_files_together(tmp_path, capsys):
    with pytest.raises(SystemExit):
        exp.main(["--out", str(tmp_path / "o"), "--frozen", "m", "--expect-sha256", "0" * 64, "--owner-id", fx.OWNER, "--claims-json", "c", "--validation-start", "2026-05-01",
                  "--exemplar-bank", "b"])
    assert "go together" in capsys.readouterr().err


@pytest.mark.parametrize("basis", ["as_of", "created_at"])
def test_a_grantees_turn_is_never_dated_before_it_was_typed(basis):
    """A back-dated As-of would put a friend's words into the train window."""
    t = dataclasses.replace(fx.turn(1, conv=fx.uid(960), grant=fx.G_OK, when=fx.VAL_END + timedelta(days=1)), as_of=fx.day(1))
    b = build(fx.source([t], [fx.thumb(1, t)]), date_basis=basis)
    assert not b.rows and b.excluded["outside_windows"] == 1
    forward = dataclasses.replace(t, created_at=fx.day(1), as_of=fx.VAL_END + timedelta(days=1))
    assert not build(fx.source([forward], [fx.thumb(1, forward)]), date_basis=basis).rows  # nor before its As-of


def test_a_paused_turn_is_not_part_of_a_later_prompt():
    c = fx.uid(961)
    ts = [fx.turn(i, conv=c, idx=i, user=f"u{i}", reply=f"r{i}") for i in range(3)]
    ts[1] = dataclasses.replace(ts[1], guard_outcome="paused", user_message="", reply_text="pause line")
    prompt = build(fx.source(ts, [fx.rewrite(1, ts[2], "style")], agreed=())).rows[0].body["prompt"]
    assert [m["content"] for m in prompt] == ["u0", "r0", "u2"]


# --- an export is never overwritten ---------------------------------------------------------------------------------------

def test_the_cli_refuses_an_out_that_holds_an_export_before_it_reads_the_database(tmp_path, monkeypatch, capsys):
    out = tmp_path / "export"
    out.mkdir()
    (out / "manifest.json").write_bytes(b"an earlier export\n")
    mpath = tmp_path / "frozen.json"
    mpath.write_text('{"t": "2026-06", "items": [{"record_ids": ["aa"]}]}', encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")

    def read(*a):
        raise AssertionError("the database was read")

    monkeypatch.setattr(exp, "_source_from_db", read)
    rc = exp.main(["--out", str(out), "--frozen", str(mpath), "--expect-sha256", "0" * 64, "--owner-id", fx.OWNER, "--claims-json", "c", "--validation-start", "2026-05-01"])
    assert rc == 2 and "export/manifest.json already exists; outputs are never overwritten" in capsys.readouterr().err
    assert [p.name for p in out.iterdir()] == ["manifest.json"] and (out / "manifest.json").read_bytes() == b"an earlier export\n"


def test_no_file_of_an_earlier_export_is_replaced(tmp_path):
    out = tmp_path / "export"
    write(fx.mixed_source(), out)
    (out / "manifest.json").unlink()  # as an export that stopped before its last file leaves it
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        write(fx.source([], []), out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before

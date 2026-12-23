"""Voice training-set export: A3's data scope rules, examples and loss masks, the manifest and the CLI. No database, no GPU, no torch;
synthetic Records only."""

from __future__ import annotations

import hashlib
import json
import random
import stat
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from splinter.voice import export as ex
from splinter.voice import render
from voice_fixtures import BASE, OWNER, T, frozen, grants, rec, rid, write_frozen, write_grants, write_records

REPO = Path(ex.__file__).resolve().parents[4]
G = grants(("general", "work"), ("general", "friends"))  # every Grant holds "general" only in common


def build(records, gs=G, fz=None, cutoff=T, **kw):
    return ex.build_training_set(records, gs, fz or frozen(), cutoff, ex.Settings(**kw))


def target_ids(ts):
    return [e["id"] for e in ts.examples]


# --- the template ---------------------------------------------------------------------------------------------------------

def test_the_template_is_pinned():
    spec = {"version": "plain-turns-v3", "labels": {"user": "User:", "assistant": "Assistant:"}, "system": "{text}\n\n", "system_join": "\n\n",
            "turn": "{label} {text}\n", "assistant_open": "Assistant:", "reply_end": "<|endoftext|>"}
    want = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    assert len(want) == 64 and render.TEMPLATE_SPEC == spec and render.TEMPLATE_SHA256 == want


def test_a_rendered_example_is_the_generators_prompt_then_the_reply_and_the_trained_end_token():
    text, spans = render.render_example([{"role": "user", "content": "hi there"}, {"role": "assistant", "content": "hello"}], [1])
    assert text == "User: hi there\nAssistant:" + " hello<|endoftext|>\n"
    assert [text[a:b] for a, b in spans] == [" hello<|endoftext|>"]


def test_a_turn_of_another_role_is_refused_without_its_text():
    with pytest.raises(render.RenderError) as e:
        render.render_example([{"role": "system", "content": "SECRET"}, {"role": "assistant", "content": "y"}], [1])
    assert "SECRET" not in str(e.value)


# --- scope ----------------------------------------------------------------------------------------------------------------

def test_the_vault_is_excluded_whatever_its_case_and_even_if_every_grant_names_it():
    gs = grants(("general", "Vault"), ("general", "Vault"))
    ts = build([rec("a", 0), rec("v1", 1, facet="vault"), rec("v2", 2, facet="Vault"), rec("v3", 3, facet=" VAULT ")], gs)
    assert target_ids(ts) == [rid("a")]
    assert ts.excluded["vault_facet"] == 3
    assert "vault" not in {f.lower() for f in ts.scope.facets}


def test_a_record_visible_to_only_some_grants_is_excluded():
    ts = build([rec("all", 0), rec("work", 1, facet="work"), rec("friends", 2, facet="friends")])
    assert target_ids(ts) == [rid("all")]
    assert ts.excluded["facet_not_in_every_grant"] == 2


def test_a_revoked_grant_does_not_narrow_the_scope_unless_asked():
    gs = grants(("general", "work"), ("general",), status="active")[:1] + [replace(grants(("general",))[0], id="gr", status="revoked")]
    recs = [rec("w", 0, facet="work")]
    assert target_ids(build(recs, gs)) == [rid("w")]
    assert target_ids(build(recs + [rec("g", 1)], gs, include_revoked_grants=True)) == [rid("g")]


def test_no_grant_refuses_unless_allowed():
    with pytest.raises(ex.ExportError, match="no Grant"):
        build([rec("a", 0)], [])
    with pytest.raises(ex.ExportError, match="no Grant"):
        build([rec("a", 0)], grants(("general",), status="revoked"))
    ts = build([rec("a", 0), rec("v", 1, facet="vault"), rec("w", 2, facet="work")], [], allow_no_grants=True)
    assert target_ids(ts) == [rid("a")] and ts.scope.n_grants == 0  # a Facet kept apart is not trained on because nobody has a Grant


def test_event_date_at_T_is_excluded_and_before_T_is_in():
    ts = build([rec("before", when=T - timedelta(microseconds=1)), rec("at", when=T), rec("after", when=T + timedelta(days=1))])
    assert target_ids(ts) == [rid("before")]
    assert ts.excluded["not_before_cutoff"] == 2


def test_the_cutoff_must_carry_a_zone():
    with pytest.raises(ex.ExportError, match="timezone"):
        build([rec("a", 0)], cutoff=T.replace(tzinfo=None))


def test_frozen_items_and_their_manifest_neighbours_are_excluded():
    fz = frozen(ids=["item"], context=["neighbour"])
    ts = build([rec("item", 0, thread="t1"), rec("neighbour", 1, thread="t2"), rec("fine", 2, thread="t3")], fz=fz)
    assert target_ids(ts) == [rid("fine")]
    assert ts.excluded["frozen_item"] == 1 and ts.excluded["frozen_neighbour"] == 1


def test_a_record_in_a_test_items_exchange_is_excluded_even_when_the_manifest_does_not_list_it():
    # same thread, minutes apart: one exchange unit (`testset.exchange_context`); the manifest names only the item
    recs = [rec("item", 0, thread="t1"), rec("mate", 1, thread="t1"),
            rec("far", 0, thread="t1", when=BASE + timedelta(days=5)), rec("other-thread", 1, thread="t2")]
    ts = build(recs, fz=frozen(ids=["item"]))
    assert sorted(target_ids(ts)) == sorted([rid("far"), rid("other-thread")])
    assert ts.excluded["frozen_neighbour"] == 1


def test_a_frozen_set_is_required():
    with pytest.raises(ex.ExportError, match="frozen"):
        ex.build_training_set([rec("a")], G, None, T)  # type: ignore[arg-type]
    with pytest.raises(ex.ExportError, match="frozen"):
        ex.build_training_set([rec("a")], G, frozen(sha=None), T)  # type: ignore[arg-type]


def test_an_out_of_scope_context_turn_ends_the_context_and_never_enters_the_text():
    recs = [rec("vault-msg", 0, author="Pia-aaaa", facet="vault", text="vault words"), rec("cp", 1, author="Pia-aaaa"), rec("mine", 2)]
    ts = build(recs, context_turns=3)
    (e,) = [e for e in ts.examples if e["id"] == rid("mine")]
    assert [m["content"] for m in e["messages"]] == [recs[1].text, recs[2].text]
    assert all("vault words" not in json.dumps(e) for e in ts.examples)
    # a frozen neighbour as the only preceding turn leaves no context at all
    ts2 = build([rec("n", 0, author="Pia-aaaa"), rec("mine", 1)], fz=frozen(context=["n"]))
    assert ts2.examples[0]["messages"] == [{"role": "assistant", "content": "invented words mine"}]


# --- examples and loss masks ----------------------------------------------------------------------------------------------

def test_targets_are_the_owners_trainable_non_empty_records_only():
    recs = [rec("cp", 0, author="Pia-aaaa"), rec("mine", 1), rec("untrainable", 2, trainable=False), rec("blank", 3, text="  "),
            rec("media", 4, text="<Media omitted>"), rec("cp2", 5, author="Pia-aaaa", trainable=True)]
    ts = build(recs)
    assert target_ids(ts) == [rid("mine")]
    assert ts.excluded["not_trainable"] == 1 and ts.excluded["empty_text"] == 2 and ts.excluded["not_owner"] == 2


def test_context_is_the_preceding_turns_of_the_same_thread_in_time_order_and_empty_media_is_not_a_turn():
    recs = [rec("c1", 0, author="Pia-aaaa"), rec("c2", 1, author="Raj-bbbb"), rec("media", 2, author="Pia-aaaa", text="<Media omitted>"),
            rec("mine", 3), rec("elsewhere", 2, thread="other", author="Zed-cccc")]
    (e,) = [e for e in build(recs, context_turns=2).examples if e["id"] == rid("mine")]
    assert e["context_ids"] == [rid("c1"), rid("c2")]
    assert [m["role"] for m in e["messages"]] == ["user", "user", "assistant"]
    (e1,) = [e for e in build(recs, context_turns=1).examples if e["id"] == rid("mine")]
    assert e1["context_ids"] == [rid("c2")]
    (e0,) = [e for e in build(recs, context_turns=0).examples if e["id"] == rid("mine")]
    assert e0["messages"] == [{"role": "assistant", "content": recs[3].text}] and e0["context_ids"] == []


def test_min_context_drops_targets_without_enough_context():
    recs = [rec("first", 0), rec("cp", 1, author="Pia-aaaa"), rec("second", 2)]
    assert target_ids(build(recs)) == [rid("first"), rid("second")]
    ts = build(recs, min_context=1)
    assert target_ids(ts) == [rid("second")] and ts.excluded["too_little_context"] == 1
    with pytest.raises(ex.ExportError):
        ex.Settings(context_turns=1, min_context=2)


def test_loss_is_on_the_target_only_and_only_on_an_owner_turn():
    recs = [rec("o1", 0), rec("cp", 1, author="Pia-aaaa"), rec("o2", 2)]
    ts = build(recs, context_turns=2)
    for e in ts.examples:
        ex.check_example(e, 1)
        assert e["loss_turns"] == [len(e["messages"]) - 1]
        assert all(e["messages"][i]["role"] == "assistant" for i in e["loss_turns"])
        text, spans = render.render_example(e["messages"], e["loss_turns"])
        assert [text[a:b] for a, b in spans] == [" " + e["messages"][-1]["content"] + "<|endoftext|>"]
    last = [e for e in ts.examples if e["id"] == rid("o2")][0]
    assert [m["role"] for m in last["messages"]] == ["assistant", "user", "assistant"]  # the earlier Owner turn is context, masked


def test_loss_on_a_counterpart_turn_is_refused():
    with pytest.raises(render.RenderError, match="not the Owner"):
        render.render_example([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], [0, 1])
    bad = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "loss_turns": [0, 1]}
    with pytest.raises(ex.ExportError, match="row 3"):
        ex.check_example(bad, 3)


def test_token_labels_mask_everything_outside_the_span():
    text, spans = render.render_example([{"role": "user", "content": "ab"}, {"role": "assistant", "content": "cd"}], [1])
    ids = list(range(len(text)))  # a character-level "tokenizer"
    labels = render.token_labels(ids, [(i, i + 1) for i in ids], spans)
    kept = [i for i, v in enumerate(labels) if v != render.IGNORE]
    assert text[kept[0]:kept[-1] + 1] == " cd<|endoftext|>" and len(kept) == len(" cd<|endoftext|>")
    with pytest.raises(render.RenderError):
        render.token_labels([1], [], spans)


# --- manifest -------------------------------------------------------------------------------------------------------------

def sample_records():
    return [rec("c1", 0, author="Raj-bbbb"), rec("o1", 1), rec("c2", 2, author="Pia-aaaa"), rec("o2", 3), rec("old-vault", 4, facet="vault"),
            rec("late", 5, when=T + timedelta(days=2)), rec("feb", thread="Feb-thread", when=T - timedelta(days=3))]


def manifest_of(records, **kw):
    ts = build(records, **kw)
    return ts, ex.build_manifest(ts, frozen_sha256="f" * 64, cutoff=T, settings=ex.Settings(**kw))


def test_manifest_fields_and_hashes():
    ts, m = manifest_of(sample_records())
    assert m["format"] == ex.FORMAT and m["n_examples"] == 3 == len(ts.examples)
    assert m["record_ids_sha256"] == hashlib.sha256("\n".join(sorted(ts.record_ids)).encode()).hexdigest()
    assert set(ts.record_ids) == {rid("c1"), rid("o1"), rid("c2"), rid("o2"), rid("feb")}
    assert m["pseudonyms"] == ["Pia-aaaa", "Raj-bbbb"]  # sorted; the Owner is not one
    assert m["cutoff_T"] == "2026-03-01T00:00:00+00:00" and m["frozen_manifest_sha256"] == "f" * 64
    assert m["data_version"] == "sft-" + m["record_ids_sha256"][:12]
    assert m["template_sha256"] == render.TEMPLATE_SHA256 and m["template"] == "plain-turns-v3"
    assert m["settings"]["context_turns"] == 1 and m["settings"]["n_grants"] == 2 and m["settings"]["facets_in_scope"] == ["general"]
    assert m["n_tokens_estimate"] == sum(max(1, -(-len(msg["content"].split()) * 13 // 10)) for e in ts.examples for msg in e["messages"])
    assert m["excluded_by_reason"]["vault_facet"] == 1 and m["excluded_by_reason"]["not_before_cutoff"] == 1
    assert m["examples_sha256"] == hashlib.sha256(ex.train_bytes(ts.examples)).hexdigest()


def test_a_pseudonym_appears_only_when_its_text_is_context():
    _, m = manifest_of([rec("c1", 0, author="Raj-bbbb"), rec("o1", 1, thread="other"), rec("c2", 2, author="Pia-aaaa"), rec("o2", 3)], context_turns=1)
    assert m["pseudonyms"] == ["Pia-aaaa"]  # Raj's message precedes the first target in another thread


def test_the_same_records_give_the_same_bytes_in_any_order():
    recs = sample_records()
    first = manifest_of(recs)
    for seed in range(5):
        shuffled = recs[:]
        random.Random(seed).shuffle(shuffled)
        ts, m = manifest_of(shuffled)
        assert ex.train_bytes(ts.examples) == ex.train_bytes(first[0].examples)
        assert m == first[1]


def test_manifest_records_the_validation_window_and_split_counts():
    ts, m = manifest_of(sample_records())
    assert m["validation"] == {"weeks": 6, "window_start": "2026-01-18T00:00:00+00:00", "n_train": 2, "n_validation": 1}
    assert m["settings"]["validation_weeks"] == 6
    assert m["n_examples"] == m["validation"]["n_train"] + m["validation"]["n_validation"]


def test_a_changed_record_set_changes_the_ids_hash():
    assert manifest_of(sample_records())[1]["record_ids_sha256"] != manifest_of(sample_records()[:4])[1]["record_ids_sha256"]


# --- the validation split ------------------------------------------------------------------------------------------------

START = T - timedelta(weeks=6)


def splits(records, **kw):
    return {e["id"]: e["split"] for e in build(records, **kw).examples}


def test_validation_is_the_last_w_weeks_before_T_with_the_start_included():
    got = splits([rec("old", thread="a", when=START - timedelta(microseconds=1)), rec("start", thread="b", when=START),
                  rec("mid", thread="c", when=T - timedelta(days=1))])
    assert got == {rid("old"): "train", rid("start"): "validation", rid("mid"): "validation"}


def test_a_session_that_crosses_the_window_start_goes_wholly_to_validation():
    recs = [rec("before", 0, thread="s", when=START - timedelta(minutes=2)), rec("after", 0, thread="s", when=START + timedelta(minutes=2)),
            rec("days-earlier", thread="s", when=START - timedelta(days=4)),
            rec("other-before", thread="t", when=START - timedelta(minutes=2)), rec("other-days-later", thread="t", when=START + timedelta(days=2))]
    got = splits(recs)
    assert got[rid("before")] == got[rid("after")] == "validation"  # one exchange unit across the start
    assert got[rid("days-earlier")] == "train"  # a gap over six hours is another session
    assert got[rid("other-before")] == "train" and got[rid("other-days-later")] == "validation"


def test_sessions_never_straddle_the_splits():
    recs = [rec(f"m{i}", thread=f"th{i % 5}", when=START + timedelta(hours=7 * i - 70)) for i in range(20)]
    by_id = {e["id"]: e["split"] for e in build(recs).examples}
    neighbours = ex.exchange_neighbours(recs)
    for i, split in by_id.items():
        assert all(by_id[n] == split for n in neighbours.get(i, ()) if n in by_id)


def test_the_window_width_is_a_parameter_between_four_and_eight_weeks():
    r = [rec("w5", thread="a", when=T - timedelta(weeks=5)), rec("w7", thread="b", when=T - timedelta(weeks=7))]
    assert splits(r, validation_weeks=4) == {rid("w5"): "train", rid("w7"): "train"}
    assert splits(r, validation_weeks=6) == {rid("w5"): "validation", rid("w7"): "train"}
    assert splits(r, validation_weeks=8) == {rid("w5"): "validation", rid("w7"): "validation"}
    for bad in (3, 9, 0, -1):
        with pytest.raises(ex.ExportError, match="validation_weeks"):
            ex.Settings(validation_weeks=bad)


def test_each_example_carries_its_split_and_target_date():
    (e,) = build([rec("x", when=T - timedelta(days=1))]).examples
    assert e["split"] == "validation" and e["date"] == "2026-02-28T00:00:00+00:00"
    bad = {**e, "split": "test"}
    with pytest.raises(ex.ExportError, match="row 2"):
        ex.check_example(bad, 2)


# --- the CLI --------------------------------------------------------------------------------------------------------------

def cli_inputs(tmp_path, records=None, gs=G, frozen_ids=("sentinel",)):
    write_records(tmp_path / "records.jsonl", records or sample_records())
    write_grants(tmp_path / "grants.json", gs)
    sha = write_frozen(tmp_path / "frozen.json", ids=frozen_ids)
    return ["--frozen", str(tmp_path / "frozen.json"), "--expect-sha256", sha, "--records", str(tmp_path / "records.jsonl"),
            "--grants", str(tmp_path / "grants.json")]


def test_cli_writes_a_private_manifest_and_examples_and_the_trainer_reads_them_back(tmp_path, capsys):
    out = tmp_path / "out"
    assert ex.main(["--out", str(out), *cli_inputs(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    manifest, examples, sha = ex.load_training_dir(out)
    assert summary["n_examples"] == manifest["n_examples"] == len(examples) == 3
    assert summary["manifest_sha256"] == sha and manifest["cutoff_T"] == "2026-03-01T00:00:00+00:00"  # from the frozen manifest's t
    assert stat.S_IMODE((out / "train.jsonl").stat().st_mode) == 0o600
    assert ex.main(["--out", str(out), *cli_inputs(tmp_path)]) == 2  # nothing is overwritten


def test_cli_refuses_a_wrong_sha256_a_public_repo_out_and_an_empty_result(tmp_path, capsys):
    args = cli_inputs(tmp_path)
    args[3] = "0" * 64
    assert ex.main(["--out", str(tmp_path / "o1"), *args]) == 2 and "refusing to run" in capsys.readouterr().err
    assert ex.main(["--out", str(REPO / "core" / "voice-export-test-out"), *cli_inputs(tmp_path)]) == 2
    assert "public repo" in capsys.readouterr().err and not (REPO / "core" / "voice-export-test-out").exists()
    only_vault = [rec("v", 0, facet="vault")]
    assert ex.main(["--out", str(tmp_path / "o2"), *cli_inputs(tmp_path, records=only_vault)]) == 2
    assert "no example survives" in capsys.readouterr().err
    all_train = [rec("t", 0)]
    assert ex.main(["--out", str(tmp_path / "o3"), *cli_inputs(tmp_path, records=all_train)]) == 2
    assert "validation window" in capsys.readouterr().err


def test_errors_name_a_line_number_never_text(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"content_hash": "zz", "text": "SECRET-WORDS"}\n', encoding="utf-8")
    with pytest.raises(ex.ExportError, match="line 1") as e:
        ex.load_records(p)
    assert "SECRET-WORDS" not in str(e.value)


def test_the_loader_refuses_a_tampered_training_file(tmp_path, capsys):
    out = tmp_path / "out"
    assert ex.main(["--out", str(out), *cli_inputs(tmp_path)]) == 0
    (out / "train.jsonl").write_bytes((out / "train.jsonl").read_bytes() + b"\n")
    with pytest.raises(ex.ExportError, match="examples_sha256"):
        ex.load_training_dir(out)


def test_parse_cutoff():
    assert ex.parse_cutoff("2026-03") == T and ex.parse_cutoff("2026-03-01T00:00:00+00:00") == T
    for bad in ("2026-03-01T00:00:00", "march", "2026-13"):
        with pytest.raises(ex.ExportError):
            ex.parse_cutoff(bad)

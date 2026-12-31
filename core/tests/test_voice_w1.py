"""W1's training set, trainer stage, provenance and audit (Amendment 1g item 8, Amendment 1z), on invented answers and fake backends. The
two adapters on a real (tiny) model are in `test_voice_stack.py`, which needs torch."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("presidio_analyzer", reason="the export finds names with Privacy's detector: pip install -e '.[dev]'")

from elicitation_fixtures import CLOSED, ELICIT_AT, HELDOUT_ROWS, bank_files, elicited_file, elicited_rows, write_jsonl  # noqa: E402
from splinter.eval import decisions as dec  # noqa: E402
from splinter.eval import elicitation_arms as ea  # noqa: E402
from splinter.ingestion.model import content_hash  # noqa: E402
from splinter.ingestion.parsers.elicitation import body_of  # noqa: E402
from splinter.voice import audit as au  # noqa: E402
from splinter.voice import elicitation_export as w1  # noqa: E402
from splinter.voice import export as ex  # noqa: E402
from splinter.voice import generate as vg  # noqa: E402
from splinter.voice import render  # noqa: E402
from splinter.voice import train as tr  # noqa: E402
from test_voice_audit import FakeBackend as AuditBackend  # noqa: E402
from test_voice_train import FakeBackend  # noqa: E402
from file_modes import owner_only  # noqa: E402


def row(body: str, thread: str = "interview", i: int = 0) -> dict:
    when = ELICIT_AT + timedelta(minutes=i)
    return {"source_kind": "elicitation", "event_date": when.isoformat(), "author": "owner", "thread": thread, "text": body,
            "quotable": True, "trainable": True, "content_hash": content_hash("elicitation", thread, "owner", when, body).hex()}


def package(n: int = 12) -> list[dict]:
    """One of each body form, then `n` plain interview answers."""
    lines = [("ipip-neo-120", {"kind": "rating", "frame": "describes", "prompt": "I keep a tidy desk", "answer": "Moderately Accurate", "n": 4, "points": 5}),
             ("pvq-rr", {"kind": "rating", "frame": "like", "prompt": "It matters to them to be safe", "answer": "like me", "n": 5, "points": 6}),
             ("everyday-attitudes-v1", {"kind": "choice", "prompt": "A free day?", "answer": "a walk", "options": ["a walk", "a film"]})]
    lines += [("interview", {"kind": "interview", "prompt": f"Invented question {k}?", "answer": f"invented answer number {k}"}) for k in range(n)]
    return [row(body_of(line), thread, i) for i, (thread, line) in enumerate(lines)]


def run_export(tmp: Path, rows=None, *, answers=None, vault=(), names="Zelda Quux\n", out="w1_export", **over):
    records, sha = elicited_file(tmp, package() if rows is None else rows)
    files = bank_files(tmp)
    if answers is not None:
        write_jsonl(files.answers, answers)
    write_jsonl(tmp / "vault.jsonl", vault)
    (tmp / "names.txt").write_text(names, encoding="utf-8")
    argv = {"--elicited-records": records, "--expect-elicited-sha256": sha, "--elicitation-closed": CLOSED.isoformat(), "--vault": tmp / "vault.jsonl",
            "--exemplar-bank": files.bank, "--exemplar-answers": files.answers, "--heldout-manifest": files.manifest, "--names": tmp / "names.txt",
            "--region": "GB", "--out": tmp / out} | over
    return w1.main([str(x) for pair in argv.items() for x in pair]), tmp / out, files


def test_every_item_becomes_a_question_and_the_owners_answer(tmp_path, capsys):
    rc, out, _ = run_export(tmp_path)
    assert rc == 0, capsys.readouterr().err
    printed = capsys.readouterr().out
    assert "invented" not in printed and "tidy" not in printed and "weekend" not in printed  # counts and sha256 only
    manifest, examples, _ = ex.load_training_dir(out)
    assert manifest["source"] == "elicitation_package" and manifest["items_by_kind"] == {"choice": 1, "exemplar": 2, "interview": 12, "rating": 2}
    assert manifest["template_sha256"] == render.TEMPLATE_SHA256 and len(examples) == 3 + 12 + 4  # a vignette in both option orders
    by_q = {e["messages"][0]["content"]: e["messages"][1]["content"] for e in examples}
    assert by_q['How well does "I keep a tidy desk" describe you?'] == "Moderately Accurate (4 of 5)"
    assert by_q['How much is "It matters to them to be safe" like you?'] == "like me (5 of 6)"
    assert by_q["A free day?\n\nOption: a walk\nOption: a film"] == "a walk"
    assert by_q["Invented question 3?"] == "invented answer number 3"
    vignette = [e for e in examples if e["id"].startswith("ex1:")]
    assert [e["messages"][1]["content"] for e in vignette] == ["A. new things are worth a weekend", "B. new things are worth a weekend"]
    assert vignette[0]["messages"][0]["content"].startswith("A synthetic offer arrives") and "Option A: go to the pottery weekend" in vignette[0]["messages"][0]["content"]
    assert "Option A: stay home and read" in vignette[1]["messages"][0]["content"] and len({e["split"] for e in vignette}) == 1
    for e in examples:  # the loss is on the Owner's answer only
        text, spans = render.render_example(e["messages"], e["loss_turns"])
        assert [text[a:b] for a, b in spans] == [f" {e['messages'][1]['content']}{render.REPLY_END}"]
    assert all(owner_only(out / n) for n in ("train.jsonl", "manifest.json"))
    items = {e["id"].split(":")[0] for e in examples}
    held = {e["id"].split(":")[0] for e in examples if e["split"] == "validation"}
    assert len(held) == max(1, round(0.1 * len(items)))


def test_the_split_is_seeded_and_the_export_is_never_overwritten(tmp_path, capsys):
    assert run_export(tmp_path)[0] == 0 and run_export(tmp_path, out="again")[0] == 0 and run_export(tmp_path, out="other", **{"--seed": 3})[0] == 0
    a, b, c = [(tmp_path / d / "train.jsonl").read_bytes() for d in ("w1_export", "again", "other")]
    assert a == b and a != c
    assert run_export(tmp_path)[0] == 2 and "exists" in capsys.readouterr().err


@pytest.mark.parametrize("why,kwargs,says", [
    ("not a body of the package", {"rows": [row("I like tea", i=1), *package()]}, "not an answer of the elicitation package"),
    ("another instrument", {"rows": [row('Asked "Q?", I answered:\nfine', "diary", 1), *package()]}, "not an answer of the elicitation package"),
    ("another source", {"rows": [package()[0] | {"source_kind": "whatsapp"}]}, "not an Owner-authored elicitation"),
    ("in the Vault file", {"vault": package()[:1]}, "Vault"),
    ("a held-out question", {"rows": [row(f'Asked "{HELDOUT_ROWS[0]["scenario"]}", I answered:\nrun', i=1), *package()]}, "held-out"),
    ("a credential", {"rows": [row('Asked "Q?", I answered:\nthe password is Tr0ub4dor&9zQx', i=1), *package()]}, "credential"),
    ("a held-out vignette answered", {"answers": [{"decision_prompt_id": "h1", "decision_answer": {"chosen": "a", "vignette_version": "ex-v1",
                                                                                                   "answered_at": ELICIT_AT.isoformat()}}]}, "held-out"),
    ("no names", {"names": "\n"}, "--names is empty"),
])
def test_the_export_refuses(tmp_path, capsys, why, kwargs, says):
    rc, out, _ = run_export(tmp_path, **kwargs)
    assert rc == 2 and not out.exists() and says in capsys.readouterr().err


def test_an_exemplar_bank_holding_a_held_out_scenario_and_an_unpinned_export_are_refused(tmp_path, capsys):
    bank = tmp_path / "leaky.json"
    bank.write_text(json.dumps({"version": "ex-v1", "vignettes": [{"id": "x9", "scenario": HELDOUT_ROWS[1]["scenario"], "options": {"a": "y", "b": "n"}}]}))
    assert run_export(tmp_path, answers=[], **{"--exemplar-bank": bank})[0] == 2 and "held-out" in capsys.readouterr().err
    assert run_export(tmp_path, **{"--expect-elicited-sha256": "0" * 64})[0] == 2 and "hashes to" in capsys.readouterr().err
    assert run_export(tmp_path, **{"--out": Path(tr.__file__).parents[1] / "w1_export"})[0] == 2


def test_an_answer_that_names_a_person_or_hits_the_word_list_is_left_out_and_counted(tmp_path, capsys):
    named = row('Asked "Q?", I answered:\nZelda taught me that', i=40)
    mailed = row('Asked "R?", I answered:\nwrite to someone@example.org', i=41)
    drunk = row('Asked "S?", I answered:\nI was drunk that night', i=42)
    reasons = [{"decision_prompt_id": "ex1", "decision_answer": {"chosen": "a", "rejected": "b", "vignette_version": "ex-v1",
                                                                 "answered_at": ELICIT_AT.isoformat(), "reason": "Zelda Quux would go"}}]
    rc, out, _ = run_export(tmp_path, [*package(), named, mailed, drunk], answers=reasons)
    assert rc == 0, capsys.readouterr().err
    manifest, examples, _ = ex.load_training_dir(out)
    assert manifest["left_out"] == {"names_a_person_or_contact_detail": 3, "vault_word_list": 1}
    text = (out / "train.jsonl").read_text()
    assert "Zelda" not in text and "example.org" not in text and "drunk" not in text and "weekend" not in text


def test_a_local_number_and_address_count_in_the_named_country(tmp_path, capsys):
    rows = [*package(), row('Asked "Q?", I answered:\nllama al 612 345 678', i=40), row('Asked "R?", I answered:\nCalle Falsa 3, 28013 Villaficticia', i=41)]
    for region, left in (("GB", {}), ("ES", {"names_a_person_or_contact_detail": 2})):
        rc, out, _ = run_export(tmp_path, rows, out=region, **{"--region": region})
        assert rc == 0, capsys.readouterr().err
        assert ex.load_training_dir(out)[0]["left_out"] == left


# --- the trainer ----------------------------------------------------------------------------------------------------------------

def a3_adapter(tmp: Path, name: str = "a3", weights: bytes = b"synthetic A3 weights") -> Path:
    d = tmp / name / "adapter"
    d.mkdir(parents=True)
    (d / tr.ADAPTER_FILE).write_bytes(weights)
    (d / "adapter_config.json").write_text("{}", encoding="utf-8")
    return d


def train_w1(tmp: Path, capsys, backend=None, name="w1") -> tuple[int, Path, Path]:
    export = run_export(tmp, out=f"{name}_export")[1]
    a3 = a3_adapter(tmp, f"{name}_a3")
    (tmp / "w1.json").write_text("{}", encoding="utf-8")
    capsys.readouterr()
    rc = tr.main(["w1", "--config", str(tmp / "w1.json"), "--data", str(export), "--a3-adapter", str(a3), "--out", str(tmp / name), "--where", "laptop"],
                 backend=backend or FakeBackend())
    return rc, tmp / name, a3


def test_the_w1_stage_records_a3_and_the_training_set_and_leaves_a3_alone(tmp_path, capsys):
    backend = FakeBackend()
    rc, out, a3 = train_w1(tmp_path, capsys, backend)
    assert rc == 0, capsys.readouterr().err
    run = json.loads((out / "run.json").read_text())
    manifest = json.loads((tmp_path / "w1_export" / "manifest.json").read_text())
    assert run["stage"] == "w1" and run["seed"] == 0 and run["init_adapter_sha256"] == ea.file_sha256(a3 / tr.ADAPTER_FILE)
    assert run["data"]["examples_sha256"] == manifest["examples_sha256"] and run["data"]["elicited_records_sha256"] == manifest["elicited_records_sha256"]
    cfg = run["config"]
    assert (cfg["lora_rank"], cfg["lora_alpha"], cfg["epochs"], cfg["max_seq_len"], cfg["learning_rate"]) == (16, 32, 3, 2048, 2e-4)
    assert (a3 / tr.ADAPTER_FILE).read_bytes() == b"synthetic A3 weights"
    assert backend.jobs[0].init_adapter == a3 and backend.jobs[0].stage == "w1" and isinstance(backend.jobs[0].config, tr.W1Config)


def test_a_run_that_changes_a3s_file_is_refused(tmp_path, capsys):
    class Writes(FakeBackend):
        def train(self, job):
            (job.init_adapter / tr.ADAPTER_FILE).write_bytes(b"rewritten")
            return super().train(job)

    rc, out, _ = train_w1(tmp_path, capsys, Writes())
    assert rc == 2 and "changed while it trained" in capsys.readouterr().err and json.loads((out / "run.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("raw,key", [({"lora_rank": 17}, "lora_rank"), ({"epochs": 4}, "epochs")])
def test_the_recipes_limits_are_enforced(raw, key):
    with pytest.raises(tr.TrainError, match=key):
        tr.load_config("w1", raw)


def test_a3_is_never_trained_on_the_elicitation_export_nor_w1_on_a3s(tmp_path, capsys):
    export = run_export(tmp_path)[1]
    with pytest.raises(tr.TrainError, match="not trained on elicited"):
        tr.plan_sft(tr.load_config("sft", {}), export)
    from test_voice_train import make_export

    with pytest.raises(tr.TrainError, match="not an elicitation export"):
        tr.plan_w1(make_export(tmp_path), a3_adapter(tmp_path))


# --- provenance: what the runners accept as W1's adapter -----------------------------------------------------------------------

def w1_dir(tmp: Path, a3: Path, weights: bytes = b"synthetic W1 weights", name: str = "w1run", **over) -> Path:
    d = tmp / name / "adapter"
    d.mkdir(parents=True, exist_ok=True)
    (d / tr.ADAPTER_FILE).write_bytes(weights)
    run = {"stage": "w1", "status": "completed", "adapter_sha256": vg.adapter_sha256(d), "init_adapter_sha256": vg.adapter_sha256(a3),
           "data": {"manifest_sha256": "m" * 64, "elicited_records_sha256": "e" * 64}} | over
    (d.parent / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return d


def test_only_a_w1_adapter_trained_beside_this_a3_is_accepted(tmp_path):
    a3, other = a3_adapter(tmp_path), a3_adapter(tmp_path, "other", b"another A3")
    good = w1_dir(tmp_path, a3)
    facts = ea.check_w1_adapter(good, a3)
    assert facts["a3_adapter_sha256"] == vg.adapter_sha256(a3) and facts["w1_elicited_records_sha256"] == "e" * 64
    for adapter, under, says in ((a3, a3, "A3's own"), (good, other, "init_adapter_sha256"),
                                 (w1_dir(tmp_path, a3, b"b3", "b3", stage="dpo"), a3, "stage"),
                                 (w1_dir(tmp_path, a3, b"f", "failed", status="failed"), a3, "status"),
                                 (w1_dir(tmp_path, a3, b"c", "canary", data={"manifest_sha256": "m", "elicited_records_sha256": "e", "canary_audit": {}}), a3, "audit")):
        with pytest.raises(ea.ArmError, match=says):
            ea.check_w1_adapter(adapter, under)
    (good.parent / "run.json").unlink()
    with pytest.raises(ea.ArmError, match="run.json"):
        ea.check_w1_adapter(good, a3)


def test_w1_and_w2_need_the_check_and_the_same_elicited_export(tmp_path):
    class Base:
        frozen = None

        def derived(self, **changes):
            return self

    records, sha = elicited_file(tmp_path, elicited_rows())
    el = ea.load_elicited(records, sha, CLOSED)
    with pytest.raises(ea.ArmError, match="--a3-adapter"):
        ea.build_arm("W1", Base(), elicited=el)
    with pytest.raises(ea.ArmError, match="another elicited export"):
        ea.build_arm("W1", Base(), elicited=el, w1={"w1_elicited_records_sha256": "0" * 64})
    ctx = ea.build_arm("W1", Base(), elicited=el, w1={"w1_elicited_records_sha256": sha, "w1_adapter_sha256": "w" * 64})
    assert ctx.facts["w1_adapter_sha256"] == "w" * 64


def test_the_generator_records_both_adapters(tmp_path):
    a3 = a3_adapter(tmp_path)
    good = w1_dir(tmp_path, a3)
    gen = vg.LocalGenerator("/models/Qwen3-4B-Base", str(good), backend=object(), under=str(a3))
    p = gen.provenance()
    assert p["a3_adapter_sha256"] == vg.adapter_sha256(a3) and p["adapter_sha256"] == vg.adapter_sha256(good)
    assert gen.model == f"local:Qwen3-4B-Base+lora-{p['a3_adapter_sha256'][:12]}+lora-{p['adapter_sha256'][:12]}"
    assert "a3_adapter_sha256" not in vg.LocalGenerator("/m", str(a3), backend=object()).provenance()
    with pytest.raises(ValueError, match="merged"):
        vg.LocalGenerator("/m", str(good), backend=object(), under=str(a3), merge_adapter=True)


def test_arms_whose_w1_sits_on_another_a3_cannot_be_compared(tmp_path):
    def arm(name, **gen):
        return write_jsonl(tmp_path / name, [{"id": "h1", "choice": "A", "generator": {"seed": 1} | gen}])

    e0, good, bad = arm("e0", adapter_sha256="a"), arm("w1", adapter_sha256="w", a3_adapter_sha256="a"), arm("bad", adapter_sha256="w", a3_adapter_sha256="z")
    dec.check_same_generator({"E0": e0, "W1": good})
    with pytest.raises(dec.DecisionsError, match="another A3"):
        dec.check_same_generator({"E0": e0, "W1": bad})


# --- the memorisation audit of W1's recipe --------------------------------------------------------------------------------------

def test_the_audit_runs_on_the_elicitation_export_with_a3_beneath(tmp_path, capsys):
    export = run_export(tmp_path, package(n=30))[1]
    a3 = a3_adapter(tmp_path)
    (tmp_path / "w1.json").write_text("{}", encoding="utf-8")
    argv = ["--config", str(tmp_path / "w1.json"), "--data", str(export), "--where", "laptop", "--out", str(tmp_path / "audit")]
    capsys.readouterr()
    assert au.main(argv, backend=AuditBackend(au.AuditConfig())) == 2 and "--a3-adapter" in capsys.readouterr().err
    assert au.main(argv + ["--a3-adapter", str(a3)], backend=AuditBackend(au.AuditConfig())) in (0, 1), capsys.readouterr().err
    copy, _, _ = tr.plan_w1(tmp_path / "audit" / "export", a3)
    data = tr.plan_w1(tmp_path / "audit" / "export", a3)[2]
    assert data["canary_audit"]["n_canaries"] == 30 and len(copy) > 30  # marked: `check_w1_adapter` refuses the model trained on it

"""Voice trainer: config validation, the validation split, the schedule and DPO loss, the preference reader, and the run JSON with a
fake backend injected. No GPU and no torch: the torch backend is not exercised here."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from splinter.feedback.exemplars import is_choice
from splinter.voice import audit as au
from splinter.voice import export as ex
from splinter.voice import render
from splinter.voice import train as tr
from datetime import timedelta

from voice_fixtures import T, grants, rec, write_frozen, write_grants, write_records
from file_modes import owner_only

REPO = Path(tr.__file__).resolve().parents[4]
PREF = REPO / "docs" / "examples" / "preference-export"


# --- config ---------------------------------------------------------------------------------------------------------------

def test_defaults_follow_the_registered_recipe():
    c = tr.load_config("sft", {})
    assert (c.lora_alpha, c.lora_dropout, c.patience, c.gradient_checkpointing) == (2 * c.lora_rank, 0.05, 3, True)
    assert tr.load_config("sft", {"lora_rank": 64}).lora_alpha == 128
    assert tr.config_dict(tr.load_config("sft", {"lora_rank": 64}))["lora_alpha"] == 128


@pytest.mark.parametrize("stage,raw,key", [
    ("sft", {"lora_alpa": 1}, "lora_alpa"),
    ("sft", {"lora_rank": 16, "lora_alpha": 16}, "lora_alpha"),
    ("sft", {"lora_rank": 0}, "lora_rank"),
    ("sft", {"lora_rank": "16"}, "lora_rank"),
    ("sft", {"lora_rank": True}, "lora_rank"),
    ("sft", {"val_fraction": 0.1}, "val_fraction"),
    ("sft", {"split_seed": 1}, "split_seed"),
    ("sft", {"patience": 0}, "patience"),
    ("dpo", {"patience": 0}, "patience"),
    ("sft", {"learning_rate": 0}, "learning_rate"),
    ("sft", {"epochs": 0}, "epochs"),
    ("sft", {"max_batch_tokens": 511}, "max_batch_tokens"),
    ("dpo", {"max_batch_tokens": 2048}, "max_batch_tokens"),
    ("sft", {"gradient_checkpointing": 1}, "gradient_checkpointing"),
    ("sft", {"lora_dropout": 1.0}, "lora_dropout"),
    ("dpo", {"beta": 0}, "beta"),
    ("dpo", {"lora_rank": 8}, "lora_rank"),
    ("kto", {}, "stage"),
])
def test_a_bad_config_is_refused_naming_the_key(stage, raw, key):
    with pytest.raises(tr.TrainError, match=key):
        tr.load_config(stage, raw)


def test_alpha_equal_to_twice_the_rank_is_accepted_and_the_config_hash_is_stable():
    a = tr.load_config("sft", {"lora_rank": 8, "lora_alpha": 16, "seed": 3})
    b = tr.load_config("sft", {"seed": 3, "lora_rank": 8})
    assert tr.config_hash(a) == tr.config_hash(b) and len(tr.config_hash(a)) == 64
    assert tr.config_hash(a) != tr.config_hash(tr.load_config("sft", {"seed": 4, "lora_rank": 8}))


# --- the pure pieces ------------------------------------------------------------------------------------------------------

def ex_row(i, split):
    return {"id": f"id{i}", "split": split, "messages": [{"role": "assistant", "content": f"m{i}"}], "loss_turns": [0]}


def test_partition_follows_the_exports_split_field():
    rows = [ex_row(0, "train"), ex_row(1, "validation"), ex_row(2, "train")]
    train, val = tr.partition(rows)
    assert [e["id"] for e in train] == ["id0", "id2"] and [e["id"] for e in val] == ["id1"]
    for bad in ([ex_row(0, "train")], [ex_row(0, "validation")], []):
        with pytest.raises(tr.TrainError, match="both splits"):
            tr.partition(bad)


def test_early_stopper_stops_after_patience_evaluations_without_a_new_best():
    es = tr.EarlyStopper(3)
    assert [es.update(x) for x in (3.0, 2.0)] == [(True, False), (True, False)]
    assert [es.update(x) for x in (2.5, 2.0, 2.2)] == [(False, False), (False, False), (False, True)]  # equal is not an improvement
    es = tr.EarlyStopper(3)
    assert [es.update(x) for x in (3.0, 3.5, 3.4, 2.0, 2.1)] == [(True, False), (False, False), (False, False), (True, False), (False, False)]
    assert tr.EarlyStopper(1).update(1.0) == (True, False) and tr.EarlyStopper(1).update(math.inf) == (False, True)


def test_early_stop_summary_names_the_best_epoch_and_whether_it_stopped_early():
    eps = [{"epoch": 1, "val_loss": 3.0, "improved": True}, {"epoch": 2, "val_loss": 2.0, "improved": True},
           {"epoch": 3, "val_loss": 2.5, "improved": False}]
    assert tr.early_stop_summary(eps, 3, 10) == {"patience": 3, "evaluated_every": "epoch", "n_evaluations": 3, "best_epoch": 2,
                                                 "best_val_loss": 2.0, "kept_epoch": 2, "stopped_early": True}
    assert tr.early_stop_summary(eps, 3, 3)["stopped_early"] is False
    assert tr.early_stop_summary([{"epoch": 1, "val_loss": None}], 3, 2)["best_epoch"] is None


def test_micro_batches_without_a_cap_are_the_data_order_cut_by_size():
    assert tr.micro_batches([5, 3, 9, 1, 7], [0] * 10, 2) == [[5, 3], [9, 1], [7]]


def test_micro_batches_with_a_cap_hold_every_example_once_and_never_pass_it():
    lengths = [500, 60, 70, 512, 66, 61, 300, 60]
    parts = tr.micro_batches(range(8), lengths, 16, 1024)
    assert parts == [[3, 0], [6, 2, 4], [5, 1, 7]]
    assert sorted(i for p in parts for i in p) == list(range(8))
    assert all(max(lengths[i] for i in p) * len(p) <= 1024 for p in parts)
    assert tr.micro_batches(range(8), [60] * 8, 4, 1024) == [[0, 1, 2, 3], [4, 5, 6, 7]]  # `size` still binds


def test_cosine_schedule():
    assert tr.cosine_lr(0, 100, 10) == 0 and tr.cosine_lr(5, 100, 10) == 0.5 and tr.cosine_lr(10, 100, 10) == pytest.approx(1.0)
    assert tr.cosine_lr(55, 100, 10) == pytest.approx(0.5) and tr.cosine_lr(100, 100, 10) == pytest.approx(0, abs=1e-12)
    assert tr.cosine_lr(0, 100, 0) == 1.0 and tr.cosine_lr(500, 100, 10) == pytest.approx(0, abs=1e-12)


def test_dpo_loss_matches_the_sigmoid_form():
    assert tr.dpo_loss(-5, -5, -5, -5, 0.1) == pytest.approx(math.log(2))  # policy equals reference
    z = 0.1 * ((-3 - -5) - (-9 - -5))
    assert tr.dpo_loss(-3, -9, -5, -5, 0.1) == pytest.approx(-math.log(1 / (1 + math.exp(-z))))
    assert tr.dpo_loss(-3, -9, -5, -5, 0.1) < math.log(2) < tr.dpo_loss(-9, -3, -5, -5, 0.1)
    assert tr.dpo_loss(-1e4, 0, 0, 0, 1.0) == pytest.approx(1e4)  # no overflow


def test_library_versions_report_none_for_a_missing_package():
    v = tr.library_versions()
    assert set(v) == {"torch", "transformers", "peft", "bitsandbytes", "accelerate"}


def test_the_package_imports_without_the_heavy_libraries():
    code = ("import sys, splinter.voice.train, splinter.voice.export, splinter.voice.render\n"
            "bad = [m for m in ('torch', 'transformers', 'peft', 'bitsandbytes', 'psycopg') if m in sys.modules]\nassert not bad, bad")
    root = Path(tr.__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(root), "PATH": ""}, capture_output=True)


def test_the_backend_names_the_missing_extra_when_torch_is_absent():
    try:
        import torch  # noqa: F401
        pytest.skip("torch is installed")
    except ImportError:
        pass
    with pytest.raises(tr.TrainError, match="train"):
        tr.TorchBackend().environment()


# --- the preference reader ------------------------------------------------------------------------------------------------

def test_the_example_preference_export_loads():
    manifest, train, val, sha = tr.load_preference_dir(PREF)
    assert len(train) == manifest["rows"]["dpo"]["train"] if isinstance(manifest["rows"]["dpo"], dict) else len(train) > 0
    assert len(sha) == 64 and all(r["chosen"][0]["role"] == "assistant" for r in train + val)


def test_a_preference_file_that_does_not_hash_to_its_manifest_is_refused(tmp_path):
    for f in PREF.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    tr.load_preference_dir(tmp_path)
    (tmp_path / "dpo.train.jsonl").write_bytes((tmp_path / "dpo.train.jsonl").read_bytes() + b"\n")
    with pytest.raises(tr.TrainError, match="manifest"):
        tr.load_preference_dir(tmp_path)


def test_a_malformed_preference_row_names_its_number_only():
    with pytest.raises(tr.TrainError, match="row 4") as e:
        tr.check_preference_row({"prompt": [{"role": "user", "content": "SECRET"}], "chosen": [], "rejected": []}, 4, "dpo.train.jsonl")
    assert "SECRET" not in str(e.value)


# --- the run, with a fake backend -----------------------------------------------------------------------------------------

class FakeBackend:
    def __init__(self, fail: bool = False):
        self.fail, self.jobs = fail, []

    def environment(self):
        return tr.Environment("Fake GPU 12GB", 2, {"torch": "0.0", "transformers": "4.57.6", "peft": "0.22.0", "bitsandbytes": "0.51.0", "accelerate": None})

    def train(self, job):
        self.jobs.append(job)
        if self.fail:
            raise RuntimeError("SECRET-WORDS in a library message")
        d = job.out_dir / "adapter"
        d.mkdir()
        (d / tr.ADAPTER_FILE).write_bytes(b"fake adapter weights")
        return tr.Outcome([{"epoch": 1, "train_loss": 2.5, "val_loss": 2.75, "improved": True}, {"epoch": 2, "train_loss": 2.0, "val_loss": 2.5, "improved": True}],
                          d / tr.ADAPTER_FILE, "rev123", {"peak_vram_gb": 9.5})


def make_export(tmp_path) -> Path:
    recs = []
    for i in range(30):  # three-day spacing: every pair is its own session; the last fourteen are in the validation window (T minus six weeks)
        when = T - timedelta(days=3 * (30 - i))
        recs += [rec(f"c{i}", author="Pia-aaaa", when=when, thread=f"th{i}"), rec(f"o{i}", when=when + timedelta(minutes=1), thread=f"th{i}")]
    recs.append(rec("sentinel", when=T + timedelta(days=9), thread="Test-thread"))  # the frozen test item: the export reads its text
    write_records(tmp_path / "records.jsonl", recs)
    write_grants(tmp_path / "grants.json", grants(("general",)))
    sha = write_frozen(tmp_path / "frozen.json", ids=("sentinel",))
    out = tmp_path / "export"
    with contextlib.redirect_stdout(io.StringIO()):
        code = ex.main(["--out", str(out), "--frozen", str(tmp_path / "frozen.json"), "--expect-sha256", sha, "--records", str(tmp_path / "records.jsonl"),
                    "--grants", str(tmp_path / "grants.json")])
    assert code == 0
    return out


def test_an_export_without_its_comparison_with_the_test_set_is_refused_by_the_check_and_the_audit(tmp_path, capsys):
    export = make_export(tmp_path)
    (export / "overlap.json").unlink()
    (tmp_path / "sft.json").write_text("{}")
    assert tr.main(["sft", "--config", str(tmp_path / "sft.json"), "--data", str(export), "--out", str(tmp_path / "run"), "--where", "laptop", "--check"]) == 2
    assert "without the comparison" in capsys.readouterr().err
    assert au.main(["--config", str(tmp_path / "sft.json"), "--data", str(export), "--out", str(tmp_path / "audit"), "--where", "laptop", "--check"]) == 2
    assert "without the comparison" in capsys.readouterr().err


def test_sft_run_writes_the_run_json_amendment_1l_requires(tmp_path):
    export = make_export(tmp_path)
    cfg = tr.load_config("sft", {"seed": 5})
    train, val, data = tr.plan_sft(cfg, export)
    assert (len(train), len(val)) == (16, 14) and all(e["date"] < "2026-01-18T00:00:00+00:00" for e in train)
    assert all(e["date"] >= "2026-01-18T00:00:00+00:00" for e in val)
    clock = iter([100.0, 7300.0])
    out = tmp_path / "run"
    run = tr.run_job("sft", cfg, train_rows=train, val_rows=val, data=data, where="modal", out_dir=out, backend=FakeBackend(), clock=lambda: next(clock))
    on_disk = json.loads((out / "run.json").read_text())
    assert on_disk == json.loads(json.dumps(run))
    assert owner_only(out / "run.json")
    assert on_disk["status"] == "completed" and on_disk["where"] == "modal" and on_disk["stage"] == "sft"
    assert on_disk["seed"] == 5 and "split_seed" not in on_disk
    assert on_disk["config"] == tr.config_dict(cfg) and on_disk["config_hash"] == tr.config_hash(cfg)
    assert on_disk["data"]["manifest_sha256"] == ex.load_training_dir(export)[2]
    assert on_disk["data"]["overlap_sha256"] == hashlib.sha256((export / "overlap.json").read_bytes()).hexdigest()
    assert on_disk["data"]["overlap"]["items_compared"]["n"] == 1 and on_disk["data"]["overlap"]["removed"]["n"] == 0
    assert on_disk["data"]["n_train"] == 16 and on_disk["data"]["validation"]["weeks"] == 6 and len(on_disk["data"]["train_ids_sha256"]) == 64 and len(on_disk["data"]["val_ids_sha256"]) == 64
    assert on_disk["gpu_name"] == "Fake GPU 12GB" and on_disk["n_gpus"] == 2
    assert set(on_disk["versions"]) == {"torch", "transformers", "peft", "bitsandbytes", "accelerate"}
    assert on_disk["wall_time_s"] == 7200.0 and on_disk["gpu_hours"] == 4.0
    assert [e["val_loss"] for e in on_disk["epochs"]] == [2.75, 2.5] and all(e["improved"] for e in on_disk["epochs"])
    assert on_disk["early_stopping"] == {"patience": 3, "evaluated_every": "epoch", "n_evaluations": 2, "best_epoch": 2, "best_val_loss": 2.5,
                                         "kept_epoch": 2, "stopped_early": True}  # 2 of the default 3 epochs ran
    assert on_disk["adapter_sha256"] == hashlib.sha256(b"fake adapter weights").hexdigest()
    assert on_disk["base_model"] == "Qwen/Qwen3-4B-Base" and on_disk["base_revision"] == "rev123"
    assert on_disk["template_sha256"] == render.TEMPLATE_SHA256 and on_disk["code_version"]
    assert on_disk["counts"] == {"peak_vram_gb": 9.5}


def _no_revision_backend():
    class NoRevision(FakeBackend):
        def train(self, job):
            o = super().train(job)
            return tr.Outcome(o.epochs, o.adapter_file, None, o.extra)

    return NoRevision()


def _run(tmp_path, cfg_dict, backend):
    tmp_path.mkdir(exist_ok=True)
    export = make_export(tmp_path)
    cfg = tr.load_config("sft", cfg_dict)
    train, val, data = tr.plan_sft(cfg, export)
    return tr.run_job("sft", cfg, train_rows=train, val_rows=val, data=data, where="laptop", out_dir=tmp_path / "out", backend=backend)


def test_run_json_records_the_local_base_models_download_commit(tmp_path):
    local = tmp_path / "model"
    d = local / ".cache" / "huggingface" / "download"
    d.mkdir(parents=True)
    (d / "config.json.metadata").write_text("f" * 40 + "\netag-synthetic\n1766000000.0\n", encoding="utf-8")
    run = _run(tmp_path, {"base_model": str(local)}, _no_revision_backend())
    assert run["base_revision"] == "f" * 40
    assert json.loads((tmp_path / "out" / "run.json").read_text())["base_revision"] == "f" * 40


def test_run_json_base_revision_stays_null_when_none_is_knowable(tmp_path):
    local = tmp_path / "model"
    local.mkdir()
    assert _run(tmp_path, {"base_model": str(local)}, _no_revision_backend())["base_revision"] is None
    assert _run(tmp_path / "hub", {}, _no_revision_backend())["base_revision"] is None  # a Hub id: nothing on disk to read


def test_a_revision_the_backend_or_the_config_names_wins_over_the_directory(tmp_path):
    local = tmp_path / "model"
    d = local / ".cache" / "huggingface" / "download"
    d.mkdir(parents=True)
    (d / "config.json.metadata").write_text("f" * 40 + "\n", encoding="utf-8")
    assert _run(tmp_path, {"base_model": str(local)}, FakeBackend())["base_revision"] == "rev123"
    assert _run(tmp_path / "b", {"base_model": str(local), "base_revision": "pinned"}, _no_revision_backend())["base_revision"] == "pinned"


def test_the_backend_gets_the_split_and_the_config(tmp_path):
    export = make_export(tmp_path)
    cfg = tr.load_config("sft", {})
    train, val, data = tr.plan_sft(cfg, export)
    b = FakeBackend()
    tr.run_job("sft", cfg, train_rows=train, val_rows=val, data=data, where="laptop", out_dir=tmp_path / "r", backend=b)
    (job,) = b.jobs
    assert job.config == cfg and job.train_rows == train and job.val_rows == val
    assert all(e["loss_turns"] == [len(e["messages"]) - 1] for e in job.train_rows + job.val_rows)


def test_a_failed_run_still_writes_run_json_with_the_error_class_only(tmp_path):
    export = make_export(tmp_path)
    cfg = tr.load_config("sft", {})
    train, val, data = tr.plan_sft(cfg, export)
    with pytest.raises(RuntimeError):
        tr.run_job("sft", cfg, train_rows=train, val_rows=val, data=data, where="laptop", out_dir=tmp_path / "bad", backend=FakeBackend(fail=True))
    run = json.loads((tmp_path / "bad" / "run.json").read_text())
    assert run["status"] == "failed" and run["error"] == "RuntimeError" and "SECRET" not in json.dumps(run) and "adapter_sha256" not in run


def test_run_refuses_a_bad_where_an_existing_directory_and_the_public_repo(tmp_path):
    cfg = tr.load_config("sft", {})
    kw = dict(train_rows=[], val_rows=[], data={}, backend=FakeBackend())
    with pytest.raises(tr.TrainError, match="--where"):
        tr.run_job("sft", cfg, where="cloud", out_dir=tmp_path / "x", **kw)
    (tmp_path / "there").mkdir()
    with pytest.raises(tr.TrainError, match="exists"):
        tr.run_job("sft", cfg, where="laptop", out_dir=tmp_path / "there", **kw)
    with pytest.raises(tr.PublicRepoError):
        tr.run_job("sft", cfg, where="laptop", out_dir=REPO / "core" / "voice-train-test-out", **kw)
    assert not (REPO / "core" / "voice-train-test-out").exists()


def test_sft_refuses_an_export_rendered_for_another_template(tmp_path):
    export = make_export(tmp_path)
    m = json.loads((export / "manifest.json").read_text())
    m["template_sha256"] = "0" * 64
    (export / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(tr.TrainError, match="template"):
        tr.plan_sft(tr.load_config("sft", {}), export)


def test_dpo_run_records_the_init_adapter_and_preference_manifest(tmp_path):
    adapter = tmp_path / "sft_adapter"
    adapter.mkdir()
    (adapter / tr.ADAPTER_FILE).write_bytes(b"sft weights")
    (adapter / "adapter_config.json").write_text("{}")
    cfg = tr.load_config("dpo", {"beta": 0.2})
    train, val, data = tr.plan_dpo(PREF, adapter)
    run = tr.run_job("dpo", cfg, train_rows=train, val_rows=val, data=data, where="laptop", out_dir=tmp_path / "dpo", backend=FakeBackend(), init_adapter=adapter)
    assert run["stage"] == "dpo" and run["init_adapter_sha256"] == hashlib.sha256(b"sft weights").hexdigest()
    assert run["data"]["manifest_sha256"] == tr.load_preference_dir(PREF)[3] and run["config"]["beta"] == 0.2
    with pytest.raises(tr.TrainError, match="--adapter"):
        tr.plan_dpo(PREF, tmp_path)


# --- the CLI --------------------------------------------------------------------------------------------------------------

def test_cli_check_prints_the_plan_without_training(tmp_path, capsys):
    export = make_export(tmp_path)
    (tmp_path / "cfg.json").write_text(json.dumps({"lora_rank": 32}))
    assert tr.main(["sft", "--config", str(tmp_path / "cfg.json"), "--data", str(export), "--out", str(tmp_path / "o"), "--where", "laptop", "--check"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["data"]["n_train"] == 16 and plan["where"] == "laptop" and not (tmp_path / "o").exists()


def test_cli_trains_with_an_injected_backend_and_the_seed_flag_overrides_the_config(tmp_path, capsys):
    export = make_export(tmp_path)
    (tmp_path / "cfg.json").write_text(json.dumps({"seed": 1}))
    argv = ["sft", "--config", str(tmp_path / "cfg.json"), "--data", str(export), "--out", str(tmp_path / "o"), "--where", "modal", "--seed", "9"]
    assert tr.main(argv, backend=FakeBackend()) == 0
    assert json.loads((tmp_path / "o" / "run.json").read_text())["seed"] == 9
    assert json.loads(capsys.readouterr().out)["adapter_sha256"] == hashlib.sha256(b"fake adapter weights").hexdigest()
    assert tr.main(argv, backend=FakeBackend()) == 2  # the directory exists now


def test_cli_refuses_a_bad_config_and_a_required_where(tmp_path, capsys):
    export = make_export(tmp_path)
    (tmp_path / "cfg.json").write_text(json.dumps({"lora_rank": -1}))
    assert tr.main(["sft", "--config", str(tmp_path / "cfg.json"), "--data", str(export), "--out", str(tmp_path / "o"), "--where", "laptop"]) == 2
    assert "lora_rank" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        tr.main(["sft", "--config", str(tmp_path / "cfg.json"), "--data", str(export), "--out", str(tmp_path / "o")])


def test_argparse_help_has_no_bare_percent_sign():
    for mod in (tr, ex):
        for argv in (["--help"], ["sft", "--help"], ["dpo", "--help"]) if mod is tr else (["--help"],):
            with pytest.raises(SystemExit) as e:
                mod.main(argv)
            assert e.value.code == 0


def test_a_whole_dpo_completion_ending_on_the_untrained_newline_is_kept():
    # Found by the Modal verification run on 2026-12-21: every pair was refused because a whole completion ends with the
    # template's newline after the end token, which carries no loss.
    from splinter.voice.train import IGNORE, completion_is_whole

    whole = ([1, 2, 3, 4], [IGNORE, 7, 8, IGNORE])
    assert completion_is_whole(*whole, max_len=512)
    assert completion_is_whole(*whole, max_len=4)  # fills max_len but still ends on the untrained newline
    cut = ([1, 2, 3, 4], [IGNORE, 7, 8, 9])
    assert not completion_is_whole(*cut, max_len=4)
    assert completion_is_whole(*cut, max_len=8)  # shorter than max_len: nothing was cut


def test_a_decision_pair_is_scored_on_its_letter_alone():
    # Found by the review of 2026-12-26 on a GPU: with the full stop and the end token in the loss, B3 lowered its loss by making those
    # two unlikely after the wrong letter, and its choices did not change.
    ids, labels = [5, 6, 32, 13, 9, 198], [tr.IGNORE, tr.IGNORE, 32, 13, 9, tr.IGNORE]
    assert tr.letter_only(ids, labels) == [tr.IGNORE, tr.IGNORE, 32, tr.IGNORE, tr.IGNORE, tr.IGNORE]


def test_only_a_pair_of_the_two_letters_is_a_choice():
    def pair(a, b):
        return {"chosen": [{"role": "assistant", "content": a}], "rejected": [{"role": "assistant", "content": b}]}
    assert is_choice(pair("A.", "B.")) and is_choice(pair("B.", "A."))
    assert not is_choice(pair("A.", "A.")) and not is_choice(pair("yes", "B.")) and not is_choice(pair("A", "B"))


def test_a_validation_split_without_decisions_does_not_pick_the_epoch_of_a_run_that_trains_on_them():
    letter = {"chosen": [{"role": "assistant", "content": "A."}], "rejected": [{"role": "assistant", "content": "B."}]}
    rewrite = {"chosen": [{"role": "assistant", "content": "haan"}], "rejected": [{"role": "assistant", "content": "Yes, certainly."}]}
    assert not tr.validation_picks([letter, rewrite], [rewrite])  # arm B3: every decision pair is a training pair
    assert not tr.validation_picks([letter], [])
    assert tr.validation_picks([letter], [letter, rewrite]) and tr.validation_picks([rewrite], [rewrite])
    # every epoch runs and the last is kept, although the best loss was the first
    eps = [{"epoch": n, "val_loss": float(n), "improved": True} for n in range(1, 9)]
    assert (lambda s: (s["best_epoch"], s["kept_epoch"], s["stopped_early"]))(tr.early_stop_summary(eps, 3, 8)) == (1, 8, False)

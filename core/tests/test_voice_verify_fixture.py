"""The synthetic export `scripts/modal_verify_voice.py` trains on passes the trainer's own loaders and checks. No torch, no GPU."""

from __future__ import annotations

import contextlib
import io
import json

from splinter.voice import render, verify_fixture as vf
from splinter.voice import export as ex
from splinter.voice import train as tr


def _sft(tmp_path):
    return vf.write_files(vf.build_sft_export(), tmp_path / "sft")


def test_builders_are_deterministic():
    assert vf.build_sft_export() == vf.build_sft_export()
    assert vf.build_preference_export() == vf.build_preference_export()
    assert vf.build_sft_export(seed=1) != vf.build_sft_export(seed=2)


def test_sft_export_loads_with_the_trainers_own_loader(tmp_path):
    manifest, examples, sha = ex.load_training_dir(_sft(tmp_path))
    assert manifest["template_sha256"] == render.TEMPLATE_SHA256
    assert manifest["data_version"] == vf.DATA_VERSION and sha == vf.sha256_manifest(vf.build_sft_export())
    assert len(examples) == 230
    assert sum(e["split"] == "validation" for e in examples) == 30
    assert all(len(e["messages"]) == 2 and e["loss_turns"] == [1] for e in examples)  # one context turn, loss on the target only
    for e in examples:  # every example renders with the trainer's template
        text, spans = render.render_chatml(e["messages"], e["loss_turns"])
        assert text and len(spans) == 1


def test_sft_plan_passes_the_trainers_validation(tmp_path):
    train, val, data = tr.plan_sft(tr.load_config("sft", {"epochs": 2}), _sft(tmp_path))
    assert (len(train), len(val)) == (200, 30)
    assert data["n_examples"] == 230 and data["validation"]["n_validation"] == 30


def test_preference_export_loads_and_plans_with_a_dpo_adapter_dir(tmp_path):
    pref = vf.write_files(vf.build_preference_export(), tmp_path / "pref")
    manifest, train, val, _ = tr.load_preference_dir(pref)
    assert (len(train), len(val)) == (24, 6) and manifest["format_version"] == 1
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / tr.ADAPTER_FILE).write_bytes(b"x")
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    t, v, data = tr.plan_dpo(pref, adapter)
    assert (len(t), len(v)) == (24, 6) and data["kind"] == "dpo"


def test_the_cli_check_accepts_both_exports(tmp_path):
    sft, pref = _sft(tmp_path), vf.write_files(vf.build_preference_export(), tmp_path / "pref")
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}", encoding="utf-8")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / tr.ADAPTER_FILE).write_bytes(b"x")
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    for argv in (["sft", "--config", str(cfg), "--data", str(sft), "--out", str(tmp_path / "o1"), "--where", "modal", "--check"],
                 ["dpo", "--config", str(cfg), "--data", str(pref), "--adapter", str(adapter), "--out", str(tmp_path / "o2"), "--where", "modal", "--check"]):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert tr.main(argv) == 0
        assert json.loads(buf.getvalue())["stage"] == argv[0]

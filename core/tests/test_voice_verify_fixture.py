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
        text, spans = render.render_example(e["messages"], e["loss_turns"])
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


def _pref_rows(files):
    import json as _j
    return [_j.loads(l) for name in ("dpo.train.jsonl", "dpo.validation.jsonl") for l in files[name].decode().splitlines()]


def test_preference_repeat_one_is_the_original_short_export():
    assert vf.build_preference_export(repeat=1) == vf.build_preference_export()
    assert json.loads(vf.build_preference_export()["manifest.json"])["repeat"] == 1


def test_preference_repeat_lengthens_prompt_and_both_completions_and_stays_deterministic(tmp_path):
    short, long_ = vf.build_preference_export(), vf.build_preference_export(repeat=20)
    assert long_ == vf.build_preference_export(repeat=20)
    a, b = _pref_rows(short), _pref_rows(long_)
    assert len(a) == len(b) == 30
    for s, l in zip(a, b):
        for get in (lambda r: r["prompt"][0]["content"], lambda r: r["chosen"][0]["content"], lambda r: r["rejected"][0]["content"]):
            assert len(get(l)) > 8 * len(get(s))
    # still the real loader's layout, hashes included
    pref = vf.write_files(long_, tmp_path / "pref")
    manifest, train, val, _ = tr.load_preference_dir(pref)
    assert (len(train), len(val)) == (24, 6) and manifest["repeat"] == 20


def test_long_pairs_are_invented_text_only():
    for row in _pref_rows(vf.build_preference_export(repeat=20)):
        for turn in (*row["prompt"], *row["chosen"], *row["rejected"]):
            assert turn["content"].isascii() and "@" not in turn["content"]


def test_the_scripts_dpo_repeat_is_below_long_repeat_and_stages_parse():
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "modal_verify_voice.py"
    spec = importlib.util.spec_from_file_location("modal_verify_voice_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # at LONG_REPEAT (24) the rejected side measured 602 tokens > 512: every pair would be dropped; the script sizes DPO separately
    assert 1 < mod.DPO_REPEAT < mod.LONG_REPEAT
    assert mod.parse_stages("sft,dpo,generate") == mod.parse_stages("generate, dpo ,sft") == ("sft", "dpo", "generate")
    assert mod.parse_stages("dpo") == ("dpo",)
    for bad in ("", "train", "sft,foo"):
        try:
            mod.parse_stages(bad)
        except ValueError:
            continue
        raise AssertionError(bad)

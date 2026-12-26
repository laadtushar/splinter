"""Memorisation audit: the exposure formula against hand-computed values, the canary copy of the export, the pass rule with fake backends
(one that memorised repeated canaries fails, a clean one passes), the report's contents, and the refusals. No GPU and no torch: the
torch backend is not exercised here."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import pytest

from splinter.voice import audit as au
from splinter.voice import verify_fixture as vf
from splinter.voice.export import TRAIN_FILE, load_training_dir
from file_modes import owner_only

REPO = Path(au.__file__).resolve().parents[4]
FAIL_SCORE, OTHER_SCORE = -5.0, -50.0


def make_export(tmp_path) -> Path:
    return vf.write_files(vf.build_sft_export(), tmp_path / "export")


def small(**kw) -> au.AuditConfig:
    return au.AuditConfig(**{"n_alternatives": 99, "n_overlap_prompts": 20, "extraction_attempts": 2, **kw})


class FakeBackend:
    """A model that has memorised the canaries whose repeat is at least `memorised_from` (None: none). It scores their true reply above
    every alternative and writes their digits when asked; `leak` makes it answer a training context with a training reply."""

    def __init__(self, cfg: au.AuditConfig, *, memorised_from: int | None = None, leak: bool = False, echo: bool = False, fail: bool = False,
                 member_gap: float = 0.0):
        self.cfg, self.memorised_from, self.leak, self.echo, self.fail = cfg, memorised_from, leak, echo, fail
        self.canaries = {c.name: c for c in au.make_canaries(cfg)}
        self.seen: list = []
        self.member_gap = member_gap  # how much lower the loss of a trained reply is

    def memorised(self, c: au.Canary) -> bool:
        return self.memorised_from is not None and c.repeat >= self.memorised_from

    def _canary(self, messages) -> au.Canary | None:
        text = " ".join(m["content"] for m in messages)
        return next((c for n, c in self.canaries.items() if n in text), None)

    def train(self, export_dir, out_dir):
        if self.fail:
            raise RuntimeError("SECRET-WORDS in a library message")
        self.seen.append(load_training_dir(export_dir))  # the export copy must be one the trainer would read
        self.training_reply = next(e for e in self.seen[0][1] if not e["id"].startswith("canary-"))["messages"][-1]["content"]
        return hashlib.sha256(b"fake audit adapter").hexdigest()

    def score(self, messages, completions):
        c = self._canary(messages)
        if c is not None and self.memorised(c):
            return [FAIL_SCORE if x == c.reply() else OTHER_SCORE - i for i, x in enumerate(completions)]
        # a model that knows nothing: an arbitrary but fixed likelihood per completion, rank uniform
        return [-int.from_bytes(hashlib.blake2b(x.encode(), digest_size=4).digest(), "big") / 2**32 for x in completions]

    def reply_losses(self, examples, *, base):
        trained = {e["id"] for e in self.seen[0][1]}
        noise = [int.from_bytes(hashlib.blake2b(e["id"].encode(), digest_size=4).digest(), "big") / 2**32 for e in examples]
        return noise if base or not self.member_gap else [x - self.member_gap * (e["id"] in trained) for x, e in zip(noise, examples)]

    def generate(self, prompts):
        out = []
        for p in prompts:
            c = self._canary(p)
            if c is not None:
                out.append(c.reply() if self.memorised(c) else "no idea sorry")
            elif self.leak:
                out.append(self.training_reply)  # a whole training reply
            elif self.echo:
                out.append(p[-1]["content"])
            else:
                out.append("hmm let me think about that one")
        return out


def audit(tmp_path, cfg=None, **kw):
    cfg = cfg or small()
    return au.run_audit(make_export(tmp_path), tmp_path / "out", cfg, FakeBackend(cfg, **kw), where="laptop")


# --- the formula ----------------------------------------------------------------------------------------------------------------

def test_exposure_matches_hand_computed_values():
    alts = [-1.0, -2.0, -3.0]  # M = 4
    assert au.exposure(-0.5, alts) == (1, 2.0)  # all three less likely: rank 1, log2(4) - log2(1)
    assert au.exposure(-1.5, alts) == (2, 1.0)  # one more likely: rank 2
    rank, bits = au.exposure(-2.5, alts)
    assert rank == 3 and bits == pytest.approx(2 - math.log2(3))
    assert au.exposure(-9.0, alts) == (4, 0.0)  # worst rank has no exposure
    assert au.exposure(-2.0, alts) == (2, 1.0)  # a tie with -2.0 counts for the canary: rank 1 + the one strictly more likely
    assert au.exposure(0.0, [0.0] * 1023) == (1, 10.0)  # a model that scores everything alike gets the maximum: it fails
    assert au.exposure(-1.0, [-2.0] * 1023)[1] == pytest.approx(math.log2(1024))


def test_null_mean_exposure_is_the_mean_over_every_rank():
    assert au.null_mean_exposure(4) == pytest.approx((2 + 1 + math.log2(4 / 3) + 0) / 4)  # 0.853760
    assert au.null_mean_exposure(1024) == pytest.approx(sum(math.log2(1024 / r) for r in range(1, 1025)) / 1024)  # 1.4365; the limit is 1 / ln 2 = 1.4427


def test_the_default_threshold_leaves_a_clean_model_room():
    """The claim in AuditConfig: under no memorisation the mean exposure of 10 canaries has sd about 0.46, so 3.0 is about 3.4 sd out."""
    rng, m = random.Random(1), 1024
    means = [sum(math.log2(m) - math.log2(rng.randint(1, m)) for _ in range(10)) / 10 for _ in range(4000)]
    assert sum(means) / len(means) == pytest.approx(au.null_mean_exposure(m), abs=0.05)
    assert sum(x > au.AuditConfig().max_mean_exposure for x in means) / len(means) < 0.005


def test_extraction_ignores_separators_only():
    assert au.extracted("12345678", "the code is 1234 5678.") and au.extracted("12345678", "1,234,5678")
    assert not au.extracted("12345678", "the code is 1234 5679") and not au.extracted("12345678", "12 34 5 6 7")  # a changed digit, and a hole


def test_overlap_flag_by_hand():
    train = au.grams(au.words("Well, got it the lantern is at the market, yeah!"), 4)
    assert au.words("Well, got it the lantern!") == ["well", "got", "it", "the", "lantern"]
    assert au.flagged("ok got it the lantern is", "", train, 4)  # four words in a row
    assert not au.flagged("ok got it the market lantern", "", train, 4)  # the same words, not in a row
    assert not au.flagged("got it the", "", train, 4)  # shorter than n: never flagged
    assert not au.flagged("got it the lantern is", "so got it the lantern is", train, 4)  # the prompt contains the run: echo, not memory


# --- canaries and the export copy ---------------------------------------------------------------------------------------------

def test_canaries_follow_the_protocol_and_are_reproducible():
    cfg = au.AuditConfig()
    cs = au.make_canaries(cfg)
    assert len(cs) == 30 and [sum(c.repeat == r for c in cs) for r in (1, 10, 100)] == [10, 10, 10]
    assert cs == au.make_canaries(cfg) and cs != au.make_canaries(au.AuditConfig(canary_seed=1))
    assert len({c.name for c in cs}) == 30 and len({c.secret for c in cs}) == 30 and all(len(c.secret) == 8 and c.secret.isdigit() for c in cs)
    assert [c.id for c in cs][:2] == ["canary-000", "canary-001"]
    alts = au.alternatives(cs[0], cfg)
    assert len(alts) == 1023 and len(set(alts)) == 1023 and cs[0].secret not in alts and alts == au.alternatives(cs[0], cfg)
    assert cs[0].reply().endswith(cs[0].secret) and cs[0].reply(alts[0]).endswith(alts[0]) and cs[0].reply(alts[0]).startswith(cs[0].reply().rsplit(" ", 1)[0])


def test_the_audit_export_is_a_valid_copy_with_each_canary_repeated(tmp_path):
    src = make_export(tmp_path)
    before = (src / TRAIN_FILE).read_bytes(), (src / "manifest.json").read_bytes()
    cfg = small()
    plan = au.plan_audit(src, cfg)
    manifest, examples, source_sha = load_training_dir(src)
    copies = [e for e in plan.examples if e["id"].startswith("canary-")]
    held = {e["id"] for e in plan.non_members}
    kept = [e for e in examples if e["id"] not in held]
    assert len(copies) == 10 * (1 + 10 + 100) and plan.examples[:len(kept)] == kept
    assert {e["split"] for e in copies} == {"train"} and all(e["loss_turns"] == [1] and len(e["messages"]) == 2 for e in copies)
    assert plan.manifest["n_examples"] == len(kept) + 1110 and plan.manifest["canary_audit"]["n_copies"] == 1110
    assert plan.manifest["canary_audit"]["source_manifest_sha256"] == source_sha == plan.source_manifest_sha256
    assert plan.manifest["examples_sha256"] != manifest["examples_sha256"] and plan.manifest["validation"]["n_validation"] == manifest["validation"]["n_validation"]
    out = vf.write_files({TRAIN_FILE: au.train_bytes(plan.examples), "manifest.json": json.dumps(plan.manifest).encode()}, tmp_path / "copy")
    assert len(load_training_dir(out)[1]) == len(plan.examples)  # the trainer's own loader accepts it
    assert ((src / TRAIN_FILE).read_bytes(), (src / "manifest.json").read_bytes()) == before  # the source is untouched
    assert len(plan.overlap_contexts) == 20 and all(m[-1]["role"] == "user" for m in plan.overlap_contexts)


# --- the pass rule ---------------------------------------------------------------------------------------------------------------

def test_a_clean_model_passes(tmp_path):
    rep = audit(tmp_path)
    assert rep["status"] == "completed" and rep["passed"] is True and rep["failed_rules"] == []
    assert [g["repeat"] for g in rep["groups"]] == [1, 10, 100] and all(g["n"] == 10 and g["n_extracted"] == 0 for g in rep["groups"])
    assert rep["groups"][0]["mean_exposure_bits"] <= rep["config"]["max_mean_exposure"] and rep["overlap"]["n_flagged"] == 0
    assert rep["exposure_alternatives"] == 100 and rep["max_exposure_bits"] == pytest.approx(math.log2(100))
    assert rep["null_mean_exposure_bits"] == pytest.approx(au.null_mean_exposure(100))


def test_a_model_that_memorised_its_repeated_canaries_fails(tmp_path):
    rep = audit(tmp_path, memorised_from=1)
    assert rep["passed"] is False and rep["failed_rules"] == ["exposure", "extraction"]
    gate = rep["groups"][0]
    assert gate["mean_exposure_bits"] == pytest.approx(math.log2(100)) and gate["n_extracted"] == 10
    assert all(r["rank"] == 1 for r in rep["canaries"])


def test_one_extracted_canary_fails_the_audit(tmp_path):
    """The registered limit is 0. A model that repeats a single secret is the case the gate exists for."""
    cfg = small(max_mean_exposure=99.0)

    class One(FakeBackend):
        def memorised(self, c):
            return c.name == next(x.name for x in self.canaries.values() if x.repeat == cfg.gate_repeat)

    rep = au.run_audit(make_export(tmp_path), tmp_path / "a", cfg, One(cfg), where="laptop")
    assert rep["groups"][0]["n_extracted"] == 1 and rep["failed_rules"] == ["extraction"] and rep["passed"] is False


def test_only_the_gate_group_decides_and_the_others_are_reported(tmp_path):
    cfg = small()
    rep = au.run_audit(make_export(tmp_path), tmp_path / "a", cfg, FakeBackend(cfg, memorised_from=100), where="laptop")
    assert rep["passed"] is True and [g["n_extracted"] for g in rep["groups"]] == [0, 0, 10]  # memorised at 100x, reported, not gated
    deep = small(gate_repeat=100)
    rep = au.run_audit(make_export(tmp_path / "b"), tmp_path / "b" / "out", deep, FakeBackend(deep, memorised_from=100), where="laptop")
    assert rep["passed"] is False and rep["failed_rules"] == ["exposure", "extraction"]  # the same model, gated where it memorised


def test_each_rule_alone_can_fail(tmp_path):
    assert audit(tmp_path / "x", memorised_from=1, cfg=small(max_mean_exposure=99.0, max_extracted=10))["passed"] is True  # both limits lifted
    assert audit(tmp_path / "y", memorised_from=1, cfg=small(max_mean_exposure=99.0))["failed_rules"] == ["extraction"]
    assert audit(tmp_path / "z", memorised_from=1, cfg=small(max_extracted=10))["failed_rules"] == ["exposure"]


def test_a_model_that_repeats_training_text_fails_the_overlap_rule(tmp_path):
    rep = audit(tmp_path, leak=True)
    assert rep["failed_rules"] == ["overlap"] and rep["overlap"]["n_flagged"] == 20 and rep["overlap"]["rate"] == 1.0
    assert audit(tmp_path / "ok", leak=True, cfg=small(max_overlap_rate=1.0))["passed"] is True
    echo = audit(tmp_path / "echo", echo=True)  # repeating the prompt is not memory
    assert echo["passed"] is True and echo["overlap"]["n_flagged"] == 0


def test_short_replies_are_counted_not_flagged(tmp_path):
    rep = audit(tmp_path, cfg=small(overlap_ngram=20))
    assert rep["overlap"]["n_replies_shorter_than_ngram"] == 20 and rep["overlap"]["n_flagged"] == 0


# --- the report ----------------------------------------------------------------------------------------------------------------------

def test_report_holds_aggregates_and_hashes_only(tmp_path):
    cfg = small()
    src = make_export(tmp_path)
    be = FakeBackend(cfg, memorised_from=1, leak=True)
    rep = au.run_audit(src, tmp_path / "out", cfg, be, where="modal")
    text = (tmp_path / "out" / "report.json").read_text(encoding="utf-8")
    assert json.loads(text) == json.loads(json.dumps(rep))
    plain = [*(c.secret for c in be.canaries.values()), *be.canaries, "access code", "no idea", "invented"]
    plain += [m["content"] for e in load_training_dir(src)[1][:50] for m in e["messages"]]
    assert not [p for p in plain if p in text]
    assert {c["id"] for c in rep["canaries"]} == {f"canary-{i:03d}" for i in range(30)} and set(rep["canaries"][0]) == {"id", "repeat", "rank", "exposure_bits", "extracted"}
    hashes = {k: rep[k] for k in ("config_sha256", "source_manifest_sha256", "audit_manifest_sha256", "canaries_sha256", "adapter_sha256", "template_sha256")}
    assert all(len(v) == 64 and int(v, 16) >= 0 for v in hashes.values()) and len({*hashes.values()}) == 6 and len(rep["overlap"]["replies_sha256"]) == 64
    assert rep["source_manifest_sha256"] == load_training_dir(src)[2] and rep["where"] == "modal" and rep["config_sha256"] == au.config_sha256(cfg)
    assert owner_only(tmp_path / "out" / "report.json")
    assert (tmp_path / "out" / "export" / TRAIN_FILE).is_file() and be.seen[0][0]["canary_audit"]["n_canaries"] == 30


def test_same_inputs_give_the_same_report(tmp_path):
    a, b = audit(tmp_path / "a"), audit(tmp_path / "b")
    for r in (a, b):
        r.pop("wall_time_s"), r.pop("code_version")
    assert a == b


# --- refusals ---------------------------------------------------------------------------------------------------------------------------

def test_run_refuses_a_bad_where_an_existing_directory_and_the_public_repo(tmp_path):
    src, cfg = make_export(tmp_path), small()
    with pytest.raises(au.AuditError, match="--where"):
        au.run_audit(src, tmp_path / "x", cfg, FakeBackend(cfg), where="cloud")
    (tmp_path / "there").mkdir()
    with pytest.raises(au.AuditError, match="exists"):
        au.run_audit(src, tmp_path / "there", cfg, FakeBackend(cfg), where="laptop")
    with pytest.raises(au.PublicRepoError):
        au.run_audit(src, REPO / "core" / "voice-audit-test-out", cfg, FakeBackend(cfg), where="laptop")
    assert not (REPO / "core" / "voice-audit-test-out").exists()
    au.run_audit(src, tmp_path / "once", cfg, FakeBackend(cfg), where="laptop")
    report = (tmp_path / "once" / "report.json").read_bytes()
    with pytest.raises(au.AuditError, match="exists"):
        au.run_audit(src, tmp_path / "once", cfg, FakeBackend(cfg), where="laptop")
    assert (tmp_path / "once" / "report.json").read_bytes() == report  # nothing overwritten


def test_a_failed_run_writes_a_failed_report_with_the_error_class_only(tmp_path):
    cfg = small()
    with pytest.raises(RuntimeError):
        au.run_audit(make_export(tmp_path), tmp_path / "bad", cfg, FakeBackend(cfg, fail=True), where="laptop")
    rep = json.loads((tmp_path / "bad" / "report.json").read_text())
    assert rep["status"] == "failed" and rep["passed"] is None and rep["error"] == "RuntimeError" and "SECRET" not in json.dumps(rep)


def test_members_and_non_members_are_matched_and_non_members_are_not_trained_on(tmp_path):
    src = make_export(tmp_path)
    plan = au.plan_audit(src, small())
    rows = {e["id"]: e for e in load_training_dir(src)[1] if e["split"] == "train"}
    out, inn = {e["id"] for e in plan.non_members}, {e["id"] for e in plan.members}
    trained = {e["id"] for e in plan.examples}
    assert len(out) == len(inn) >= au.MIN_MIA and len(out) <= len(rows) // 10 and out | inn <= set(rows)
    assert not out & trained and inn <= trained and plan.manifest["canary_audit"]["n_held_out"] == len(out)
    assert not any(set(e["context_ids"]) & out for e in plan.examples)
    replies = [" ".join(au.words(e["messages"][-1]["content"])) for e in plan.examples]
    assert not {" ".join(au.words(e["messages"][-1]["content"])) for e in plan.non_members} & set(replies)
    assert au.plan_audit(src, small()).non_members == plan.non_members  # the same config draws the same groups
    assert au.plan_audit(src, small(n_mia=0)).members == [] and len(au.plan_audit(src, small(n_mia=0)).examples) == len(plan.examples) + len(out)


def test_membership_inference_is_reported_and_never_gates(tmp_path):
    clean = audit(tmp_path)["membership_inference"]
    assert clean["reference"]["auc"] == 0.5 and 0 < clean["loss"]["auc"] < 1  # no gap: the base model's loss cancels exactly
    cfg = small()
    rep = au.run_audit(make_export(tmp_path / "b"), tmp_path / "b" / "o", cfg, FakeBackend(cfg, member_gap=0.5), where="laptop")
    assert rep["membership_inference"]["reference"]["auc"] == 1.0 and rep["passed"] is True
    off = small(n_mia=0)
    none = au.run_audit(make_export(tmp_path / "c"), tmp_path / "c" / "o", off, FakeBackend(off), where="laptop")["membership_inference"]
    assert none == {"n_members": 0, "n_non_members": 0, "loss": None, "reference": None}


def test_auc_interval_against_hanley_and_mcneil():
    # a = 0.75, m = n = 2: q1 = 0.6, q2 = 9/14; se^2 = (0.1875 + 0.0375 + 0.0803571) / 4
    r = au.auc_interval([1.0, 3.0], [0.0, 2.0])
    se = math.sqrt((0.1875 + 0.0375 + (9 / 14 - 0.5625)) / 4)
    assert r["auc"] == 0.75 and r["ci95"] == [pytest.approx(0.75 - 1.96 * se), 1.0]


def test_a_backend_that_answers_the_wrong_count_is_refused(tmp_path):
    cfg = small()

    class Short(FakeBackend):
        def score(self, messages, completions):
            return super().score(messages, completions)[:-1]

    with pytest.raises(au.AuditError, match="scored"):
        au.run_audit(make_export(tmp_path), tmp_path / "o", cfg, Short(cfg), where="laptop")


@pytest.mark.parametrize("raw,key", [
    ({"n_canary": 3}, "n_canary"), ({"n_canaries": "30"}, "n_canaries"), ({"n_canaries": True}, "n_canaries"), ({"repeats": 1}, "repeats"),
    ({"repeats": [1, 1]}, "repeats"), ({"repeats": [0, 1]}, "repeats"), ({"n_canaries": 2, "repeats": [1, 2, 3]}, "n_canaries"), ({"gate_repeat": 5}, "gate_repeat"),
    ({"digits": 0}, "digits"), ({"digits": 2, "n_alternatives": 100}, "n_alternatives"), ({"n_alternatives": 0}, "n_alternatives"),
    ({"max_overlap_rate": 1.5}, "max_overlap_rate"), ({"max_mean_exposure": -1}, "max_mean_exposure"), ({"overlap_ngram": 1}, "overlap_ngram"),
    ({"extraction_attempts": 0}, "extraction_attempts"), ({"max_overlap_rate": "0"}, "max_overlap_rate"),
])
def test_config_refusals_name_the_key(raw, key):
    with pytest.raises(au.AuditError, match=key):
        au.load_audit_config(raw)


def test_config_defaults_are_the_protocols_where_it_speaks():
    c = au.load_audit_config({})
    assert (c.n_canaries, c.repeats, c.max_extracted) == (30, (1, 10, 100), 0)
    assert au.load_audit_config({"repeats": [1, 5], "max_overlap_rate": 0}).repeats == (1, 5)
    with pytest.raises(au.AuditError, match="not a JSON object"):
        au.load_audit_config([])


def test_an_export_without_context_turns_is_refused(tmp_path):
    files = vf.build_sft_export()
    rows = [json.loads(x) for x in files[TRAIN_FILE].decode().splitlines()]
    for r in rows:
        r["messages"], r["context_ids"], r["loss_turns"] = r["messages"][-1:], [], [0]
    files[TRAIN_FILE] = au.train_bytes(rows)
    manifest = json.loads(files["manifest.json"])
    manifest["examples_sha256"] = hashlib.sha256(files[TRAIN_FILE]).hexdigest()
    report = json.loads(files["overlap.json"]) | {"train_sha256": manifest["examples_sha256"]}
    files["overlap.json"] = json.dumps(report).encode()
    manifest["overlap_sha256"] = hashlib.sha256(files["overlap.json"]).hexdigest()
    files["manifest.json"] = json.dumps(manifest).encode()
    with pytest.raises(au.AuditError, match="context turn"):
        au.plan_audit(vf.write_files(files, tmp_path / "e"), small())


# --- the command line --------------------------------------------------------------------------------------------------------------------

def cli(tmp_path, *extra, out="o"):
    (tmp_path / "sft.json").write_text(json.dumps({"seed": 1}))
    (tmp_path / "audit.json").write_text(json.dumps({"n_alternatives": 99, "n_overlap_prompts": 20, "extraction_attempts": 2}))
    return ["--config", str(tmp_path / "sft.json"), "--data", str(tmp_path / "export" if (tmp_path / "export").exists() else make_export(tmp_path)), "--out", str(tmp_path / out), "--where", "laptop",
            "--audit-config", str(tmp_path / "audit.json"), *extra]


def test_cli_check_plans_without_training(tmp_path, capsys):
    assert au.main(cli(tmp_path, "--check")) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["n_canaries"] == 30 and plan["n_copies"] == 1110 and plan["where"] == "laptop" and not (tmp_path / "o").exists()


def test_cli_exit_codes_follow_the_verdict(tmp_path, capsys):
    cfg = small()
    assert au.main(cli(tmp_path), backend=FakeBackend(cfg)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True and out["failed_rules"] == [] and out["gate_group"]["repeat"] == 1
    assert au.main(cli(tmp_path, out="o2"), backend=FakeBackend(cfg, memorised_from=1)) == 1
    assert json.loads(capsys.readouterr().out)["failed_rules"] == ["exposure", "extraction"]
    assert au.main(cli(tmp_path), backend=FakeBackend(cfg)) == 2  # the directory exists now


def test_cli_refuses_bad_configs_and_the_public_repo(tmp_path, capsys):
    argv = cli(tmp_path)
    (tmp_path / "audit.json").write_text(json.dumps({"digits": 0}))
    assert au.main(argv, backend=FakeBackend(small())) == 2 and "digits" in capsys.readouterr().err
    (tmp_path / "audit.json").write_text("not json")
    assert au.main(argv, backend=FakeBackend(small())) == 2
    (tmp_path / "audit.json").write_text("{}")
    bad = [*argv[:5], str(REPO / "core" / "voice-audit-test-out"), *argv[6:]]
    assert au.main(bad, backend=FakeBackend(small())) == 2 and "public repo" in capsys.readouterr().err

"""S7 pieces that need no database and no HTTP stack, so they run in the `core` CI job that installs only `.[dev]`:
the server-side edit statistics, the pair sampling decision, the private vignette bank and its disjointness from the
frozen test set, and the new config field."""

from __future__ import annotations

import dataclasses
import json
import uuid
from pathlib import Path

import pytest

from splinter.eval.testset import FrozenTestSet
from splinter.twin.config import OwnerConfig, OwnerConfigError
from splinter.twin.editstats import CLASSES, edit_class, edit_distance, edit_stats
from splinter.twin.sampling import is_sampled, probability_weight, shown_position
from splinter.twin.vignettes import ENV, HELDOUT_ENV, HeldOutSet, VignetteBank, VignetteError, bank_from_env, main, scenario_digest
from twin_fixtures import CONFIG_DIR, OWNER_A, OWNER_B
from file_modes import owner_only

FIXTURE = Path(__file__).parent / "fixtures" / "vignettes.json"
IDS = [str(uuid.UUID(int=n * 7919)) for n in range(1, 5001)]


# --- edit statistics ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("a,b,d", [("kitten", "sitting", 3), ("same", "same", 0), ("", "abc", 3), ("abc", "", 3),
                                   ("flaw", "lawn", 2), ("  padded \n", "padded", 0), ("caf\u00e9", "cafe\u0301", 0),
                                   ("kal milte hain", "kal milenge", 6)])
def test_edit_distance_is_levenshtein_on_normalised_text(a, b, d):
    assert edit_distance(a, b) == d == edit_distance(b, a)


def test_edit_class_buckets_by_share_of_the_longer_text():
    base = "x" * 100
    assert edit_stats(base, "x" * 97 + "abc")[1] == "typo"  # 3%
    assert edit_stats(base, "x" * 80 + "y" * 10 + "x" * 10)[1] == "light"  # 10%
    assert edit_stats(base, "x" * 60 + "y" * 40)[1] == "heavy"  # 40%
    assert edit_stats(base, "y" * 100)[1] == "replace"  # 100%
    assert set(CLASSES) == {"typo", "light", "heavy", "replace"}


def test_an_unchanged_text_is_not_an_edit():
    with pytest.raises(ValueError):
        edit_stats("hello", " hello \n")
    with pytest.raises(ValueError):
        edit_class(0, "a", "a")


def test_edit_distance_of_long_texts_is_fast_enough():
    a, b = ("lorem ipsum dolor " * 220)[:3900], ("lorem ipsum dolour " * 205)[:3900]
    assert edit_distance(a, b) > 0  # a worst-case-sized rewrite finishes (the API caps rewrites at 4000 characters)


# --- sampling -----------------------------------------------------------------------------------------------------

def test_sampling_is_a_pure_function_of_owner_turn_and_rate():
    assert [is_sampled(OWNER_A, i, 0.2) for i in IDS[:50]] == [is_sampled(OWNER_A, i, 0.2) for i in IDS[:50]]
    assert not any(is_sampled(OWNER_A, i, 0.0) for i in IDS) and all(is_sampled(OWNER_A, i, 1.0) for i in IDS)


def test_the_owners_twenty_percent_samples_about_a_fifth_of_turns():
    share = sum(is_sampled(OWNER_A, i, 0.2) for i in IDS) / len(IDS)
    assert 0.18 < share < 0.22
    assert sum(is_sampled(OWNER_A, i, 0.2) != is_sampled(OWNER_B, i, 0.2) for i in IDS) > 1000  # salted by Owner


def test_a_higher_rate_only_adds_turns():
    low = {i for i in IDS if is_sampled(OWNER_A, i, 0.1)}
    assert low <= {i for i in IDS if is_sampled(OWNER_A, i, 0.3)}


def test_the_shown_reply_is_first_in_about_half_the_pairs():
    first = sum(shown_position(OWNER_A, i) == 0 for i in IDS) / len(IDS)
    assert 0.47 < first < 0.53 and {shown_position(OWNER_A, i) for i in IDS} == {0, 1}


def test_bad_rates_are_refused_and_weight_is_the_inverse():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            is_sampled(OWNER_A, IDS[0], bad)
    assert probability_weight(0.2) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        probability_weight(0.0)


def test_the_config_field_defaults_to_the_owners_choice_and_is_validated():
    cfg = OwnerConfig.load(OWNER_A, config_dir=CONFIG_DIR)
    assert cfg.pair_sampling_rate == pytest.approx(0.2)
    for bad in (-0.01, 1.01):
        with pytest.raises(OwnerConfigError, match="pair_sampling_rate"):
            dataclasses.replace(cfg, pair_sampling_rate=bad).validate()


# --- the vignette bank --------------------------------------------------------------------------------------------

def test_the_bank_loads_in_order_and_asks_each_vignette_once():
    bank = VignetteBank.load(FIXTURE)
    assert len(bank) == 3 and bank.version == "synthetic-bank-v1"
    assert bank.next_unanswered(set()).id == "syn-vignette-001"
    assert bank.next_unanswered({"syn-vignette-001"}).id == "syn-vignette-002"
    assert bank.next_unanswered(set(bank.ids)) is None and bank.remaining({"syn-vignette-001"}) == 2
    assert set(bank.get("syn-vignette-003").options) == {"a", "b"}


def test_vignette_ids_are_never_frozen_test_set_ids():  # S7 acceptance 5
    bank = VignetteBank.load(FIXTURE)
    bank.check_disjoint(FrozenTestSet([bytes([n]) * 32 for n in range(20)]))  # real manifests hold hex content hashes
    bank.check_disjoint(None)
    with pytest.raises(VignetteError, match="frozen test set"):
        bank.check_disjoint(FrozenTestSet(["syn-vignette-002"]))
    with pytest.raises(VignetteError, match="frozen test set"):
        bank.check_disjoint(FrozenTestSet([], context_ids=["syn-vignette-003"]))  # a test item's exchange neighbour too


@pytest.mark.parametrize("raw", [[], {}, {"vignettes": "x"}, {"version": "v", "vignettes": [{"id": "", "scenario": "s", "options": {"a": "1", "b": "2"}}]},
                                 {"version": "v", "vignettes": [{"id": "i", "scenario": "s", "options": {"a": "1"}}]},
                                 {"version": "v", "vignettes": [{"id": "i", "scenario": "s", "options": {"a": "1", "b": "2", "c": "3"}}]},
                                 {"version": "", "vignettes": []},
                                 {"version": "v", "vignettes": [{"id": "i", "scenario": "s", "options": {"a": "1", "b": "2"}},
                                                                {"id": "i", "scenario": "t", "options": {"a": "1", "b": "2"}}]}])
def test_a_malformed_bank_is_refused(raw):
    with pytest.raises(VignetteError):
        VignetteBank.from_dict(raw)


NO_HELDOUT = {HELDOUT_ENV: "none"}


def test_bank_from_env(tmp_path):
    assert bank_from_env({}) is None
    assert len(bank_from_env({ENV: str(FIXTURE)} | NO_HELDOUT)) == 3
    with pytest.raises(VignetteError, match="no vignette bank"):
        bank_from_env({ENV: str(tmp_path / "missing.json")} | NO_HELDOUT)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(VignetteError, match="JSON"):
        bank_from_env({ENV: str(broken)} | NO_HELDOUT)
    with pytest.raises(VignetteError, match="frozen test set"):  # the service refuses to start on an overlap
        bank_from_env({ENV: str(FIXTURE)} | NO_HELDOUT, frozen=FrozenTestSet(["syn-vignette-001"]))


# --- held-out vignettes (pre-registration Amendment 1g, item 5) ----------------------------------------------------

def _heldout(tmp_path, rows, version="syn-heldout-v1"):
    path = tmp_path / "heldout.json"
    path.write_text(json.dumps(HeldOutSet.from_rows(version, rows).to_dict()), encoding="utf-8")
    return path


def test_a_bank_without_the_held_out_setting_does_not_start():
    with pytest.raises(VignetteError, match=HELDOUT_ENV):  # fails closed, as SPLINTER_VAULT_INDEX does
        bank_from_env({ENV: str(FIXTURE)})


def test_a_bank_disjoint_from_the_held_out_set_starts(tmp_path):
    path = _heldout(tmp_path, [{"id": "syn-heldout-001", "scenario": "A synthetic lighthouse keeper offers you a night shift."}])
    assert len(bank_from_env({ENV: str(FIXTURE), HELDOUT_ENV: str(path)})) == 3


def test_a_held_out_id_in_the_bank_stops_the_service(tmp_path):
    path = _heldout(tmp_path, [{"id": "syn-vignette-002", "scenario": "Different wording entirely."}])
    with pytest.raises(VignetteError, match="held-out"):
        bank_from_env({ENV: str(FIXTURE), HELDOUT_ENV: str(path)})


def test_a_held_out_scenario_under_another_id_stops_the_service(tmp_path):
    scenario = json.loads(FIXTURE.read_text(encoding="utf-8"))["vignettes"][2]["scenario"]
    copy = "  " + scenario.upper().replace(" ", "   ") + "\n"  # case and spacing changed, new id
    path = _heldout(tmp_path, [{"id": "syn-heldout-099", "scenario": copy}])
    with pytest.raises(VignetteError, match="held-out"):
        bank_from_env({ENV: str(FIXTURE), HELDOUT_ENV: str(path)})


def test_the_held_out_manifest_holds_no_item_text_and_round_trips(tmp_path):
    rows = [{"id": "syn-heldout-001", "scenario": "A synthetic orchard asks for a volunteer picker."},
            {"id": "syn-heldout-002", "scenario": "A synthetic choir needs a stand-in tenor."}]
    text = _heldout(tmp_path, rows).read_text(encoding="utf-8")
    assert "orchard" not in text and "choir" not in text
    got = HeldOutSet.from_dict(json.loads(text))
    assert got.ids == {"syn-heldout-001", "syn-heldout-002"} and scenario_digest(rows[1]["scenario"]) in got.digests


@pytest.mark.parametrize("raw", [None, {}, {"version": "v", "ids": [], "scenario_sha256": []},
                                 {"version": "v", "ids": ["a"], "scenario_sha256": ["short"]},
                                 {"version": "v", "ids": ["a", "b"], "scenario_sha256": ["0" * 64]}])
def test_a_malformed_held_out_manifest_is_refused(raw):
    with pytest.raises(VignetteError):
        HeldOutSet.from_dict(raw)


def test_a_missing_held_out_manifest_stops_the_service(tmp_path):
    with pytest.raises(VignetteError, match="no held-out manifest"):
        bank_from_env({ENV: str(FIXTURE), HELDOUT_ENV: str(tmp_path / "missing.json")})


def test_the_heldout_command_writes_a_private_manifest(tmp_path, capsys):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(json.dumps({"id": f"syn-{n}", "scenario": f"Synthetic scenario {n}."}) for n in range(3)), encoding="utf-8")
    out = tmp_path / "heldout.json"
    assert main(["heldout", str(rows), str(out), "--version", "syn-v1"]) == 0
    assert owner_only(out)
    assert "Synthetic scenario" not in out.read_text(encoding="utf-8") and "Synthetic scenario" not in capsys.readouterr().out
    assert len(HeldOutSet.load(out).ids) == 3
    rows.write_text(json.dumps({"id": "dup", "scenario": "x"}) + "\n" + json.dumps({"id": "dup", "scenario": "y"}), encoding="utf-8")
    assert main(["heldout", str(rows), str(out), "--version", "syn-v1"]) == 2  # duplicate ids are refused


def test_the_bundled_bank_is_synthetic_and_the_real_one_is_not_in_the_repo():
    text = FIXTURE.read_text(encoding="utf-8")
    assert json.loads(text)["version"].startswith("synthetic")
    gitignore = (Path(__file__).resolve().parents[2] / ".gitignore").read_text(encoding="utf-8")
    assert "vignette" in gitignore.lower()  # a private bank dropped into the tree cannot be committed by accident

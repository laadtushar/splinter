"""`--region`, and the two runs that write a list for a person (`--propose-names`, `--codes-out`). Invented people and
addresses only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from file_modes import owner_only
from splinter.ingestion.cli import main
from splinter.privacy.address import find_addresses
from splinter.privacy.detect import Detector
from splinter.privacy.pseudonyms import Pseudonymiser
from splinter.synthetic import generate

SPANISH_ADDRESS = "Calle Inventada 7, 2º, 28013 Villaficticia"
US_ADDRESS = "742 Mockingbird Avenue, Sampleton, IL 62704-1234"


def _chats(tmp_path: Path, **chats: list[tuple[str, str]]) -> Path:
    folder = tmp_path / "chats"
    folder.mkdir()
    for name, lines in chats.items():
        text = "".join(f"[12/03/2025, 10:{i:02d}:00] {who}: {body}\n" for i, (who, body) in enumerate(lines))
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    return folder


def _run(tmp_path: Path, folder: Path, *argv: str, exclude: list | None = None, consent="context-only", finder=None) -> int:
    (tmp_path / "pseudonym.key").write_bytes(b"k" * 32)
    (tmp_path / "excl.json").write_text(json.dumps(exclude or []), encoding="utf-8")
    return main(["--source", "whatsapp", "--input", str(folder), "--owner-handle", "Owner A", "--tz", "Europe/Madrid",
                 "--exclude", str(tmp_path / "excl.json"), "--counterpart-consent", consent,
                 "--key-file", str(tmp_path / "pseudonym.key"), *argv], finder=finder)


def _import(tmp_path: Path, folder: Path, *regions: str, extra: tuple[str, ...] = ()) -> tuple[int, str]:
    out = tmp_path / "records.jsonl"
    flags = [x for r in regions for x in ("--region", r)]
    code = _run(tmp_path, folder, "--judge", "none", "--out", str(out), *flags, *extra)
    return code, out.read_text(encoding="utf-8") if out.exists() else ""


@pytest.mark.parametrize("region,text,gone", [
    ("ES", "llámame al 612 345 678 mañana", "612 345 678"),
    ("ES", "el fijo es 912 34 56 78", "912 34 56 78"),
    ("ES", f"vivo en {SPANISH_ADDRESS}", "Villaficticia"),
    ("ES", "c/ Falsa 3 41001 Puebla de Ejemplo, ven", "Puebla de Ejemplo"),
    ("US", f"I moved to {US_ADDRESS}", "Sampleton"),
    ("us", "the flat is in Austin TX 78701", "78701"),  # lower-case code, one comma-free address word
])
def test_a_named_region_hides_its_numbers_and_addresses(tmp_path, region, text, gone):
    code, out = _import(tmp_path, _chats(tmp_path, friend=[("Owner A", text)]), region)
    assert code == 0 and gone not in out and ("<phone>" in out or "<address>" in out)


def test_street_words_and_patterns_apply_only_to_their_region():
    assert find_addresses(f"vivo en {SPANISH_ADDRESS}") == find_addresses(f"at {US_ADDRESS}") == []
    assert find_addresses(f"at {US_ADDRESS}", ("US",)) and find_addresses(f"en {SPANISH_ADDRESS}", ("ES",))
    assert find_addresses("avenida 28013 Villaficticia", ("ES",))


@pytest.mark.parametrize("region,text,hidden", [
    ("US", "742 Mockingbird Blvd, Sampleton, Colorado 80203", "742 Mockingbird Blvd, Sampleton, Colorado 80203"),
    ("US", "742 Mockingbird Blvd, Sampleton CO, 80203", "742 Mockingbird Blvd, Sampleton CO, 80203"),
    ("US", "742 Mockingbird Street is the blue house", "742 Mockingbird Street"),
    ("US", "dinner at 350 W 42nd St, bring wine", "350 W 42nd St"),
    ("US", "the keys are at 12 Invented Ave Apt 4B now", "12 Invented Ave Apt 4B"),
    ("ES", "Avda. de la Invención, 7, 41013 Villaficticia", "Avda. de la Invención, 7, 41013 Villaficticia"),
    ("ES", "Carrer de Prova 20, 08007 Villaficticia", "Carrer de Prova 20, 08007 Villaficticia"),
    ("ES", "avenida Falsa 12, 28013 (Villaficticia)", "avenida Falsa 12, 28013 (Villaficticia)"),
    ("ES", "estoy en la calle Inventada 12, 2º izq", "calle Inventada 12, 2º izq"),
])
def test_an_address_with_no_code_or_another_form_of_it_is_hidden_whole(region, text, hidden):
    (a, b), = find_addresses(text, (region,))
    assert text[a:b] == hidden
    assert find_addresses(text) == []  # India and Britain, the default, find what they always found


@pytest.mark.parametrize("text", [
    "nos vemos en la calle a las 12", "la calle Mayor 12:30 en punto", "la plaza tiene 20000 personas", "son 12000 Euros, avenida llena",
    "I ran 5 miles down the street", "we drove 300 Miles on the road", "$20 Main Street fee", "see https://example.com/12 Oak Street",
])
def test_talk_of_streets_and_numbers_is_not_an_address(text):
    assert find_addresses(text, ("US", "ES")) == [], text


@pytest.mark.parametrize("text", [
    "see https://example.com/calle/28013 Madrid and more, x, y",
    "order no. CA 94107, the flat one, shipped, today",
    "Order ID 83702 for the apartment",
    "pedido 28013 Calle cortada",
    "número 28013 Plaza llena",
    "tengo 10000 Euros",  # no address context
    "OK 12345 then",
    "plaza 53001 Nowhere",  # past the last Spanish postal code
])
def test_noise_is_not_an_address(text):
    assert find_addresses(text, ("US", "ES")) == [], text


def test_a_short_number_of_a_region_that_is_not_named_stays():
    assert not Detector([]).find("llama al 612 345 678")
    assert [s.kind for s in Detector([], phone_regions=("ES",)).find("llama al 612 345 678")] == ["phone"]


def test_india_and_britain_find_the_same_on_the_synthetic_corpus_with_other_regions_named(tmp_path):
    truth = generate(tmp_path / "chats")
    assert truth["messages"]
    texts = [m["text"] for m in truth["messages"]]
    default, named = Detector([]), Detector([], phone_regions=("IN", "GB"))
    assert [default.find(t) for t in texts] == [named.find(t) for t in texts]
    assert [find_addresses(t) for t in texts] == [find_addresses(t, ("GB", "IN")) for t in texts]


def test_a_region_without_an_address_pattern_stops_and_writes_nothing(tmp_path, capsys):
    folder = _chats(tmp_path, friend=[("Owner A", "salut")])
    code, _ = _import(tmp_path, folder, "GB", "FR", extra=("--vault-out", str(tmp_path / "vault.jsonl"),
                                                           "--coverage", str(tmp_path / "cov.json")))
    assert code == 2 and not any((tmp_path / f).exists() for f in ("records.jsonl", "vault.jsonl", "cov.json"))
    err = capsys.readouterr().err
    assert "FR" in err and "street addresses there would stay readable" in err and "--addresses-stay-readable" in err

    code, out = _import(tmp_path, folder, "FR", extra=("--addresses-stay-readable",))
    assert code == 0 and "salut" in out
    assert "warning: no street-address pattern for region FR" in capsys.readouterr().err


@pytest.mark.parametrize("flags,why", [((), "--region"), (("--region", "UK"), "not an ISO two-letter country code"),
                                       (("--region", "XX"), "not an ISO two-letter country code")])
def test_the_region_is_required_and_must_be_a_country_code(tmp_path, capsys, flags, why):
    folder = _chats(tmp_path, friend=[("Owner A", "hi")])
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path, folder, "--judge", "none", "--out", str(tmp_path / "records.jsonl"), *flags)
    assert exc.value.code == 2 and why in capsys.readouterr().err and not (tmp_path / "records.jsonl").exists()


def _stub(seen: list[str]):
    def find(text: str):
        seen.append(text)
        return [(w, 0.9) for w in ("Zubin", "Farida", "Hidden") if w in text]

    return find


@pytest.mark.parametrize("consent,found", [("context-only", ["farida", "zubin"]), ("none", ["zubin"])])
def test_the_name_list_reads_only_what_the_import_would(tmp_path, capsys, consent, found):
    folder = _chats(tmp_path, friend=[("Owner A", "Zubin is late"), ("Kiran Mock", "tell Farida"),
                                      ("Owner A", "my password is Hidden@123")],
                    secretchat=[("Owner A", "Hidden is here")])
    seen: list[str] = []
    names = tmp_path / "names.md"
    exclude = [{"source": "whatsapp", "thread": "secretchat", "reason": "not consented"}]
    assert _run(tmp_path, folder, "--propose-names", str(names), exclude=exclude, consent=consent, finder=_stub(seen)) == 0
    assert not any("Hidden" in t for t in seen)
    lines = [x.split()[3] for x in names.read_text(encoding="utf-8").splitlines() if x.startswith("- [ ]")]
    assert sorted(lines) == found and owner_only(names)
    io = capsys.readouterr()
    assert f"{len(found)} proposed names" in io.err and "Zubin" not in io.err + io.out
    assert not list(tmp_path.glob("*.jsonl"))

    with pytest.raises(SystemExit):  # the ticks of an earlier list are not overwritten
        _run(tmp_path, folder, "--propose-names", str(names), finder=_stub([]))


def test_the_name_list_says_how_to_install_the_model(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "gliner", None)
    folder = _chats(tmp_path, friend=[("Owner A", "hi")])
    assert _run(tmp_path, folder, "--propose-names", str(tmp_path / "names.md")) == 2
    assert "uv pip install -e '.[names]'" in capsys.readouterr().err and not (tmp_path / "names.md").exists()


def test_the_code_list_names_each_person_in_the_file_only(tmp_path, capsys):
    folder = _chats(tmp_path, friend=[("Owner A", "hi"), ("Kiran Mock", "hello")],
                    secretchat=[("Hidden Person", "psst")])
    (tmp_path / "names.md").write_text("- [x] Zubin Fake, Zubi\n- [x] Kiran\n", encoding="utf-8")
    codes = tmp_path / "codes.jsonl"
    exclude = [{"source": "whatsapp", "thread": "secretchat", "reason": "not consented"}]
    assert _run(tmp_path, folder, "--codes-out", str(codes), "--names", str(tmp_path / "names.md"), exclude=exclude) == 0
    key = Pseudonymiser(b"k" * 32)
    assert [json.loads(x) for x in codes.read_text(encoding="utf-8").splitlines()] == [
        {"handle": "Kiran Mock", "spellings": ["Kiran"], "code": key.for_identity("contact:kiran mock")},
        {"handle": "Zubin Fake", "spellings": ["Zubi"], "code": key.for_identity("contact:zubin fake")},
    ]
    assert owner_only(codes)
    io = capsys.readouterr()
    assert "2 codes written" in io.err
    assert not any(x in io.err + io.out for x in ("Kiran", "Zubin", "Person-"))


@pytest.mark.parametrize("flag", ["--propose-names", "--codes-out"])
def test_a_list_is_refused_inside_the_public_repo_and_takes_no_out(tmp_path, capsys, flag):
    folder = _chats(tmp_path, friend=[("Owner A", "hi")])
    inside = Path(__file__).parent / "never_written.txt"
    for argv, why in (((flag, str(inside)), "public repo"),
                      ((flag, str(tmp_path / "list"), "--out", str(tmp_path / "o")), "write only their list")):
        with pytest.raises(SystemExit):
            _run(tmp_path, folder, *argv, finder=_stub([]))
        assert why in capsys.readouterr().err
    assert not inside.exists() and not (tmp_path / "o").exists()

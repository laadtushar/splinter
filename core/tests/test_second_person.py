"""laadtushar/splinter#248's test of done: an invented second person, who writes Spanish and lives in Spain, is imported, frozen, replayed and scored
with a private configuration file and a language pack alone. Every step is a command's `main`; only the models are stand-ins."""

from __future__ import annotations

import contextlib
import io
import json
import re

import pytest

for _extra, _hint in (("presidio_analyzer", "dev"), ("numpy", "db"), ("psycopg", "db"), ("starlette", "serve"), ("jwt", "serve"), ("anthropic", "serve")):
    pytest.importorskip(_extra, reason=f"the whole path needs the `{_hint}` extra: pip install -e '.[dev,db,serve]'")

from pg_harness import claims  # noqa: E402
from splinter.eval import freeze_input, replay, s9_grader, testset  # noqa: E402
from splinter.ingestion import cli  # noqa: E402
from splinter.store import embedding, load  # noqa: E402
from splinter.twin.config import OwnerConfig  # noqa: E402
from splinter.twin.prompts import ANSWER_FORMAT, BundledPromptTemplates, LanguagePack, fill, templates_for  # noqa: E402
from test_freeze_rehearsal import jsonl, last_json, read_jsonl, run  # noqa: E402
from test_ingestion_regions import SPANISH_ADDRESS  # noqa: E402
from test_language_pack import TEXTS, write_pack  # noqa: E402
from test_s9_grader import FakeClient  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, contract  # noqa: E402
from twin_fixtures import CONFIG_DIR, SYNTHETIC_B, FakeEmbedder  # noqa: E402

PERSON = "00000000-0000-4000-8000-0000000000e5"
NAME, FRIENDS = "Ondina Arrabal", ("Ciro Valdemoro", "Brais Ferreruela")
CLASSES = ("vecindario", "cuadrilla")
STYLE = "Ejemplos de estilo de {owner_name}. No son hechos: no los cites ni los repitas.\n\n{examples}"
LANGUAGE = "Responde a {owner_name} en la lengua en que te escriban."
NOTICE = "Esto es una IA, no {owner_name}, y puede equivocarse. Si aceptas, guardamos la conversacion para el estudio. Contacto: {contact}."
SENSITIVE = "llevo con depresión desde marzo y casi no salgo"
PASSWORD = "la contraseña del wifi es casa1234, apuntala bien"
PHONE, ADDRESS = "llámame al 612 345 678 cuando llegues al puerto", f"ahora vivo en {SPANISH_ADDRESS}, pasa cuando quieras"


def exports(folder):
    """One chat with each friend: three exchanges a month through 2025. Returns every line the person wrote."""
    folder.mkdir()
    mine = []
    for f, friend in enumerate(FRIENDS):
        lines = []
        for month in range(1, 13):
            for day in (3, 13, 23):
                n = f"{f}{month:02d}{day:02d}"
                reply = f"claro, llevo la barca y los bocadillos para el plan {n}"
                if f == 0 and month == 1:
                    reply = {3: PHONE, 13: ADDRESS, 23: SENSITIVE}[day]
                elif f == 0 and month == 2 and day == 3:
                    reply = PASSWORD
                mine.append(reply)
                lines += [f"[{day:02d}/{month:02d}/2025, 10:00:00] {friend}: vienes al puerto este fin de semana, plan {n}",
                          f"[{day:02d}/{month:02d}/2025, 10:05:00] {NAME}: {reply}"]
        (folder / f"chat{f}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mine


def configuration(path, pack, classes):
    """What the person writes: the synthetic Owner B's file made their own."""
    text = (CONFIG_DIR / f"{SYNTHETIC_B}.toml").read_text(encoding="utf-8")
    edits = {
        SYNTHETIC_B: PERSON,
        r'display_name = ".*"': f'display_name = "{NAME}"',
        r'contact_email = ".*"': 'contact_email = "ondina.buzon@example.org"',
        r"(?m)^names = \[.*\]": 'names = ["Xiana Montoliu"]',
        r"\[relationship_classes\][^\[]*": "[relationship_classes]\n" + "".join(f'"{c}" = "{r}"\n' for c, r in classes.items()) + "\n",
        r'\[notice\]\nversion = ".*"': '[notice]\nlanguage = "es"\nversion = "ondina-notice-v1"',
        r'consent_scope_version = ".*"': 'consent_scope_version = "ondina-scope-v1"',
        r"(?m)^template = .*$": f"template = {json.dumps(NOTICE.replace('{owner_name}', 'Ondina'))}",
        r'\[prompts\]\nversion = ".*"\nsha256 = ".*"': f'[prompts]\npack = "es"\nversion = "ondina-prompts-v1"\nsha256 = "{LanguagePack(pack).pack_sha256}"',
    }
    for old, new in edits.items():
        text, n = re.subn(old, lambda _, new=new: new, text)
        assert n >= 1, old
    path.write_text(text, encoding="utf-8")


@pytest.mark.needs_pgvector_08
def test_a_second_person_in_another_language_and_country_is_imported_frozen_and_scored_with_a_configuration_file(db_url, tmp_path, monkeypatch):
    private = tmp_path / "private"
    pack = write_pack(private / "es", texts=TEXTS | {"style": STYLE, "language": LANGUAGE})
    mine = exports(private / "chats")
    monkeypatch.setenv("SPLINTER_OWNER_CONFIG_DIR", str(private))
    (private / "key").write_bytes(b"ondina-invented-key-0123456789abc")
    (private / "exclusions.json").write_text("[]", encoding="utf-8")
    chats = ["--source", "whatsapp", "--input", private / "chats", "--owner-handle", NAME, "--tz", "Europe/Madrid",
             "--exclude", private / "exclusions.json", "--counterpart-consent", "context-only", "--key-file", private / "key"]

    # the friends' codes come first: the configuration file names their relationship classes by them
    rc, _, err = run(cli.main, [*chats, "--codes-out", private / "codes.jsonl"])
    assert rc == 0, err
    codes = {r["handle"]: r["code"] for r in read_jsonl(private / "codes.jsonl")}
    configuration(private / f"{PERSON}.toml", pack, {codes[f]: c for f, c in zip(FRIENDS, CLASSES, strict=True)})

    # import
    ingested, vault = private / "ingested.jsonl", private / "vault.jsonl"
    rc, _, err = run(cli.main, [*chats, "--region", "ES", "--language-pack", pack, "--judge", "none", "--out", ingested, "--vault-out", vault])
    assert rc == 0, err
    kept, held = ingested.read_text(encoding="utf-8"), vault.read_text(encoding="utf-8")
    assert "612 345 678" not in kept and "<phone>" in kept and "Villaficticia" not in kept and "<address>" in kept
    assert SENSITIVE not in kept and [r["text"] for r in read_jsonl(vault)] == [SENSITIVE]
    assert "casa1234" not in kept + held
    assert not any(name in kept for name in (NAME, *FRIENDS))

    # freeze
    records, manifest = private / "records.jsonl", private / "frozen.json"
    rc, out, err = run(freeze_input.main, ["--records", ingested, "--owner-id", PERSON, "--candidates-out", records, "--corpus-out", private / "corpus.jsonl"])
    assert rc == 0 and last_json(out)["unclassified"] == 0, err
    rows = {r["content_hash"]: r for r in read_jsonl(records)}
    roster = jsonl(private / "roster.jsonl", [{"rater_id": f"g{n}", "group": "grantee",
                                               "threads": sorted({r["thread"] for r in rows.values() if r["author"] == codes[f]})}
                                              for n, f in enumerate(FRIENDS, 1)])
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        testset.main([str(a) for a in ("--records", records, "--out", manifest, "--seed", 7, "--floor", 4, "--total", 24, "--last-month-complete",
                                       "--require", CLASSES[0], "--require", CLASSES[1], "--roster", roster)])
    sha = re.search(r"manifest sha256 = ([0-9a-f]{64})", printed.getvalue()).group(1)
    frozen = json.loads(manifest.read_text(encoding="utf-8"))["items"]
    tested = [rows[h] for item in frozen for h in item["record_ids"]]
    spoken = {line.replace(SPANISH_ADDRESS, "<address>").replace("612 345 678", "<phone>") for line in mine}
    assert frozen and {i["kind"] for i in frozen} == {testset.KIND}
    assert {r["author"] for r in tested} == {"owner"} and {r["text"] for r in tested} <= spoken

    # load and index, then replay one frozen item through the live AskService
    config = OwnerConfig.load(PERSON)
    for name in ("DATABASE_URL", "SPLINTER_ADMIN_DATABASE_URL"):
        monkeypatch.setenv(name, db_url)
    for name in ("SPLINTER_ALERT_FROM", "SPLINTER_VAULT_INDEX"):
        monkeypatch.setenv(name, "none")
    rc, _, err = run(load.main, ["--records", ingested, "--owner-id", PERSON, "--frozen", manifest, "--expect-sha256", sha])
    assert rc == 0, err
    rc, _, err = run(embedding.main, ["--owner-id", PERSON, "--frozen", manifest, "--expect-sha256", sha], embedder_factory=FakeEmbedder)
    assert rc == 0, err
    items = private / "items.jsonl"
    rc, _, err = run(replay.main, ["items", "--manifest", manifest, "--expect-sha256", sha, "--records", records, "--out", items])
    assert rc == 0, err
    one = jsonl(private / "one.jsonl", read_jsonl(items)[:1])
    client = FakeAnthropic(gen=contract("vale, nos vemos el sabado en el puerto"), expansion="barca puerto")
    monkeypatch.setattr("anthropic.Anthropic", lambda *a, **k: client)

    def served(cfg):
        e = FakeEmbedder(cfg.embed_model)
        e.revision = cfg.embed_revision
        return e

    monkeypatch.setattr(embedding, "embedder_for", served)
    (private / "claims.json").write_text(json.dumps(claims(PERSON)), encoding="utf-8")
    results = private / "results.jsonl"
    rc, out, err = run(replay.main, ["run", "--manifest", manifest, "--expect-sha256", sha, "--items", one, "--owner-id", PERSON,
                                     "--claims-json", private / "claims.json", "--roster", roster, "--out", results, "--max-cost-usd", 5])
    assert rc == 0 and last_json(out)["replayed"] == 1, err
    (row,) = read_jsonl(results)
    assert row["reader"] == "friend" and row["evidence_ids"] and row["reply_text"].startswith("vale")
    templates = templates_for(config)
    asked = client.of("generation")
    system = [block["text"] for call in asked for block in call["system"]]
    assert asked and asked[0]["system"][0]["text"] == fill(templates.get(PERSON, "system"), config) and system[0].startswith(f"Respondes como {NAME}")
    assert any(text.startswith("Ejemplos de estilo") for text in system) and ANSWER_FORMAT.strip() in system[0]
    english = BundledPromptTemplates().get(PERSON, "system").text.partition(ANSWER_FORMAT)[0].replace("{owner_name}", NAME)
    assert not [line for line in english.splitlines() if line.strip() and line in "\n".join(system)]
    assert [call["system"] for call in client.of("expansion")] == [TEXTS["expand"]]

    # score
    rc, out, err = run(s9_grader.main, ["h2a", "--results", results, "--extractions-out", private / "extractions.jsonl"], client_factory=FakeClient)
    assert rc in (0, 1), err  # 1: the pass rule is not met, which is what a stand-in judge says
    report = last_json(out)
    assert report["manifest_sha256"] == sha and report["replies_graded"] == 1 and report["complete"] is True
    score = report["h2a"]["sample"]
    assert (score["claims"], score["events"], score["rate"]) == (2, 1, 0.5) and report["h2a"]["passed"] is (rc == 0)

"""A person who writes another language, as data (laadtushar/splinter#248): the language pack an Owner's private config names. The person here
is invented and writes Spanish. The first test pins the texts and word lists everybody else gets, byte for byte."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from importlib import resources
from types import SimpleNamespace

import pytest

pytest.importorskip("presidio_analyzer", reason="the import and the exports use Privacy's detector: pip install -e '.[dev]'")

from elicitation_fixtures import CLOSED, bank_files, elicited_file  # noqa: E402
from splinter.eval import decision_runner as dr  # noqa: E402
from splinter.feedback.exemplars import exemplar_rows  # noqa: E402
from splinter.ingestion import cli  # noqa: E402
from splinter.ingestion.parsers.elicitation import FILE_NAME, body_of  # noqa: E402
from splinter.privacy import sensitive as s  # noqa: E402
from splinter.privacy.sensitive import WORD_KINDS, WordLists, classify, looks_like_credential  # noqa: E402
from splinter.twin import expand, leak  # noqa: E402
from splinter.twin.config import OwnerConfig, OwnerConfigError  # noqa: E402
from splinter.twin.guidance import ExemplarSet  # noqa: E402
from splinter.twin.notice import current_notice  # noqa: E402
from splinter.twin.prompts import BundledPromptTemplates, LanguagePack, fill, templates_for  # noqa: E402
from splinter.voice import elicitation_export as w1  # noqa: E402
from test_voice_w1 import row  # noqa: E402
from twin_ask_fixtures import FakeAnthropic, config, contract  # noqa: E402
from twin_fixtures import CONFIG_DIR, OWNER_A, FakeEmbedder  # noqa: E402

# What the person gets who has no pack. A changed line here changes every existing Owner's prompts or what reaches their Vault.
SHIPPED_TEXTS = {
    "brief": "4098916df7731bb3fcdda00a584820d17593aa7574645b5863224c85653c6340",
    "budget_pause": "556e7da95f5ade2292d8919a48583ef9846cb404f3b9952c850b0328088c0635",
    "conversation_pause": "b8b3889d1299a7d5cfb6e9b2bf0a82f12570a523e211ff419b7564320b1f6bd9",
    "decision": "e3c4103608e68b9c5d249e88200cf859f0c7441849806861ef450ad29f574b06",
    "deferral": "8e488625e94ba510ca9e57aa4f1596cca7ccf5c002fbe93d185a83fb769e616a",
    "dodge": "cbc091cf568387127583eaa029b783b4b5dea0fc4f238621400119bbbcc22e5b",
    "expand": "d68d56df4b180364e2621bbd07aff1756b5ba67a5b48171eb90524247288971b",
    "guidance": "162af33b1db19ee3d35440d313e4b375ac63605be2240c69d1641d86e8d3b8a1",
    "language": "cbf40179f4b6cf208392e41e4949c20faaee40540bae69b60afe718cce75ac54",
    "pause": "76c0b841f51ad7f814b4e4f426588102391f2a1bb90a65817b7b217bba7e56cc",
    "rating_notice": "433357d4242dd1bbbf78bfd8c180722c6c54b6c6460d0ab07bcb5e9a9fa77177",
    "refusal": "acf05d5c12ac4400699cc7b71f72b80f35e8971dfbad9b2743dd370872ff264a",
    "retry": "cc23e55145bea61ec2aee464354dbe2a48354ce9245d6936db19c199dbed177a",
    "retry_names": "2048ec8efe45f5e8ed303a27e94e991517f0acaca889e7ce0db0fa93b5b6a6a0",
    "retry_quotes": "fdccf369212155f2b873f8fe43f7b45bed2ab64337d0b3ccad80a17dd4df393e",
    "retry_sensitive": "13a71a4f6071468f555edd739489772675f251b9bd2e3c4f39c2bc4e6f5a0633",
    "style": "1cca6bf36a352228e7de0ef4c2c485ec8863a787b5fcd64ea093afcb314a1333",
    "system": "961c4ff8c3e773ef70cc8a8d6a53d2f21fed3aedec84a2dd6b1a148d6ed54ce8",
}
EXPANSION_PROMPT = "210c2faca87e7e94bd5a55cbb6aff799ed41c4b2fb65ba8e4e936b33b7865fe3"  # as sent, before it was a file
LISTS = ("health", "secret", "vice", "intimate", "religion_or_caste", "money_trouble", "other_person", "password")
SHIPPED_WORDS = dict(zip(LISTS, (  # apart from their names: a scanner takes a digest beside the word "secret" for one
    "7b077cc375939c86988c5d4b02e23bb3238023a373ad6fce4ff42bb55e668564",
    "c308e72a1992956afda3988a31ffb99fcc4125f9d3ea30493d05cd1650755bda",
    "3deadaa54a4dc197883589077a098ead5224e676f5168ecf9e156fc3a7791f16",
    "e3f1df9434636549216c5cc96ed7b10bd553037325860d11abd5f14b2f218982",
    "92b33d2cfc99e514638bd637700c31a5a9747539cd9fc9cf2f094ce5e81cafea",
    "09364d257f999e6220704683e6f8995157e1d1b8ed44ddbda93ff44dace1e44c",
    "6bebadca4cf787abbb344c57d5181f8efcd9b9b18bfc5ae617b3973d6d904153",
    "c1ae98def04ac8613d5deb9a86176806c90d6a3a266b2a8e81b72d1cb29afbf6",
), strict=True))

SYSTEM_ES = """Respondes como {owner_name}, en español y en primera persona.

Answer format:
Un objeto JSON: "reply_text" (la respuesta), "factual_claims" (cada una con "text" y "record_ids") y "commitments"."""
TEXTS = {
    "system": SYSTEM_ES,
    "dodge": "uf, de eso mejor hablamos otro dia",
    "retry_sensitive": "Escríbelo otra vez sin la salud de otras personas.",
    "expand": "Escribe palabras de busqueda en español para un archivo de mensajes. Una sola linea.",
    "decision": "{scenario}\n\nOpción A: {option_a}\nOpción B: {option_b}\n\nEmpieza con la letra A o B.",
    "rating_notice": "Vas a comparar respuestas de {owner_name} hasta el {study_ends}. Contacto: {contact}.",
}
REPLACE = {
    "health": ["depresión", "deprim*", "hospital", "médic*", "enferm*", "ataque de pánico"],
    "secret": ["no se lo digas a nadie", "en secreto"],
    "vice": ["borrach*", "porro"],
    "intimate": ["mi novio", "mi novia", "sexo"],
    "religion_or_caste": ["católic*", "judí*"],
    "money_trouble": ["deuda*", "no puedo pagar"],
    "other_person": ["ella", "su", "mi hermana", "mi primo", "mi madre"],
}
ADD = {"password": ["contraseña"]}


def pack_toml(language="es", replace=REPLACE, add=ADD, more="") -> str:
    tables = "".join(f"\n[{name}]\n" + "".join(f"{k} = {json.dumps(v, ensure_ascii=False)}\n" for k, v in table.items())
                     for name, table in (("replace", replace), ("add", add)) if table)
    return f'language = "{language}"\n{more}{tables}'


def write_pack(folder, *, toml: str | None = None, texts=TEXTS):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pack.toml").write_text(pack_toml() if toml is None else toml, encoding="utf-8")
    for name, text in texts.items():
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    return folder


def spanish_config(tmp_path, *, sha256: str | None = None, notice_language: str | None = "es") -> OwnerConfig:
    """The synthetic Owner's own file with the pack `es` beside it, and the pack's sha256 unless another is given."""
    pack = write_pack(tmp_path / "es")
    text = (CONFIG_DIR / f"{OWNER_A}.toml").read_text(encoding="utf-8")
    text, n = re.subn(r'(\[prompts\]\nversion = .*\n)sha256 = ".*"', lambda m: f'{m[1]}pack = "es"\nsha256 = "{sha256 or LanguagePack(pack).pack_sha256}"', text)
    assert n == 1
    if notice_language:
        text = text.replace("[notice]\n", f'[notice]\nlanguage = "{notice_language}"\n')
    (tmp_path / f"{OWNER_A}.toml").write_text(text, encoding="utf-8")
    return OwnerConfig.load(OWNER_A, config_dir=tmp_path)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- nobody else notices ---------------------------------------------------------------------------------------------------------

def test_without_a_pack_every_text_and_word_list_is_the_one_it_was():
    files = {f.name.removesuffix(".txt"): f.read_bytes() for f in resources.files("splinter.twin").joinpath("templates").iterdir()}
    assert {n: hashlib.sha256(b).hexdigest() for n, b in files.items()} == SHIPPED_TEXTS
    templates = templates_for(config())
    assert type(templates) is BundledPromptTemplates and templates.words is s.SHIPPED and templates.pack_sha256 is None
    assert {n: templates.get(OWNER_A, n).sha256 for n in SHIPPED_TEXTS} == SHIPPED_TEXTS
    assert sha(expand.SYSTEM) == EXPANSION_PROMPT
    patterns = {**s._PATTERNS, **leak._MORE_SENSITIVE, "other_person": leak._OTHER_PERSON}
    words = {k: sha(p.pattern) for k, p in patterns.items()} | {"password": sha("\n".join(p.pattern for p in s._NEAR_PASSWORD))}
    assert words == SHIPPED_WORDS and set(words) == set(WORD_KINDS)  # and a pack is asked for each of them
    assert current_notice(config()).language == "en"


def test_the_configs_sha256_is_read_only_where_there_is_a_pack():
    assert set(config().prompt_sha256) in ({"1"}, {"2"})  # the synthetic files hold a dummy, as any config without a pack may
    assert templates_for(config()).get(OWNER_A, "system").sha256 == SHIPPED_TEXTS["system"]


# --- the pack --------------------------------------------------------------------------------------------------------------------

def test_a_pack_replaces_what_it_holds_and_leaves_the_rest_shipped(tmp_path):
    cfg = spanish_config(tmp_path)
    templates = templates_for(cfg)
    for name, text in TEXTS.items():
        got = templates.get(OWNER_A, name)
        assert (got.text, got.sha256, got.language) == (text, sha(text), "es")
    rest = templates.get(OWNER_A, "guidance")
    assert (rest.sha256, rest.language) == (SHIPPED_TEXTS["guidance"], "en")
    lines = sorted((f"{sha(p.read_text(encoding='utf-8'))}  {p.name}\n" for p in (tmp_path / "es").iterdir()), key=lambda ln: ln[66:])
    assert templates.pack_sha256 == sha("".join(lines)) == cfg.prompt_sha256  # what `LC_ALL=C sha256sum * | sha256sum` prints in the folder


def test_a_pack_is_read_once_so_a_later_edit_does_not_part_a_text_from_its_sha256(tmp_path):
    templates = templates_for(spanish_config(tmp_path))
    (tmp_path / "es" / "dodge.txt").write_text("otra cosa", encoding="utf-8")
    assert templates.get(OWNER_A, "dodge").text == TEXTS["dodge"]
    with pytest.raises(OwnerConfigError, match="its sha256 is"):  # and the next start refuses the edited one
        templates_for(OwnerConfig.load(OWNER_A, config_dir=tmp_path))


def test_a_pack_that_is_not_the_one_the_config_names_is_refused_with_its_own_sha256(tmp_path):
    cfg = spanish_config(tmp_path, sha256="1" * 64)
    with pytest.raises(OwnerConfigError, match=LanguagePack(tmp_path / "es").pack_sha256):
        templates_for(cfg)


@pytest.mark.parametrize("toml,texts,says", [
    ('language = "es"\n', {}, "no word list for health, secret, vice, intimate, religion_or_caste, money_trouble, other_person, password"),
    ('language = "hi"\n', {}, "no word list for health"),  # Hindi in its own script is not what the shipped lists hold
    (pack_toml(replace={k: v for k, v in REPLACE.items() if k != "health"}), {}, "no word list for health:"),
    (pack_toml(replace=REPLACE | {"health": []}), {}, "health must be a list with at least one word"),
    (pack_toml(replace=REPLACE | {"health": "fiebre"}), {}, "health must be a list"),
    (pack_toml(add=ADD | {"health": ["fiebre"]}), {}, "health is under both"),
    (pack_toml(replace=REPLACE | {"salud": ["fiebre"]}), {}, "unknown word list 'salud'"),
    (pack_toml(replace=REPLACE | {"health": ["*"]}), {}, "not a word or phrase"),
    (pack_toml(replace=REPLACE | {"health": ["de*sión"]}), {}, "not a word or phrase"),
    (pack_toml(replace=REPLACE | {"vice": ["xxx"]}), {}, "three times running"),
    (pack_toml(language="Español!"), {}, "language must be a language tag"),
    (pack_toml(more="health = ['fiebre']\n"), {}, "unknown setting 'health'"),
    ("language = es", {}, "not valid TOML"),
    (None, {"sistema": "Hola"}, "sistema.txt replaces no shipped template"),
    (None, {"dodge": " \n"}, "dodge.txt is empty"),
    (None, {"system": SYSTEM_ES.replace("Answer format:", "Formato:")}, "system.txt lacks Answer format:"),
    (None, {"system": SYSTEM_ES.replace("commitments", "promesas")}, "system.txt lacks commitments"),
    (None, {"retry": "Corrige esto."}, r"retry.txt lacks \{failed_claims\}"),
    (None, {"decision": TEXTS["decision"].replace("{option_b}", "{opcion_b}")}, r"lacks \{option_b\}.*has \{opcion_b\}"),
])
def test_what_would_fall_back_or_break_unnoticed_is_refused(tmp_path, toml, texts, says):
    with pytest.raises(OwnerConfigError, match=says):
        LanguagePack(write_pack(tmp_path / "es", toml=toml, texts=texts))


def test_a_folder_that_is_not_there_or_not_text_is_refused(tmp_path):
    with pytest.raises(OwnerConfigError, match="no pack.toml"):
        LanguagePack(tmp_path / "nowhere")
    (write_pack(tmp_path / "es") / "pause.txt").write_bytes("mañana".encode("latin-1"))
    with pytest.raises(OwnerConfigError, match="cannot read pause.txt as UTF-8"):
        LanguagePack(tmp_path / "es")


def test_somebody_who_writes_the_shipped_languages_may_replace_texts_alone(tmp_path):
    for language in ("en-GB", "hi-Latn"):
        pack = LanguagePack(write_pack(tmp_path / language, toml=f'language = "{language}"\n', texts={"dodge": "ask me tomorrow"}))
        assert classify("the hospital called", pack.words) == ("health",) and pack.get(OWNER_A, "dodge").text == "ask me tomorrow"


# --- the words -------------------------------------------------------------------------------------------------------------------

def spanish() -> WordLists:
    return WordLists.of_pack("es", ADD, REPLACE)


@pytest.mark.parametrize("text,kinds", [
    ("Tengo DEPRESIÓN desde marzo", ("health",)), ("tengo depresion", ("health",)), ("estoy deprimida", ("health",)),
    ("depresio\u0301n", ("health",)),  # the accent as a character of its own
    ("me dio un ataque  de\npanico", ("health",)), ("borrachooooo", ("vice",)), ("está en el hospital de su madre", ("health",)),
    ("fui a la hospitalidad", ()), ("me gusta caminar", ()), ("my doctor called", ()),  # whole words; [replace] drops the English list
])
def test_plain_words_match_whole_with_any_accent_case_or_stretch(text, kinds):
    assert classify(text, spanish()) == kinds


def test_add_keeps_the_shipped_list_and_a_star_serves_a_script_without_spaces():
    words = WordLists.of_pack("zh", {k: ["*癌*" if k == "health" else "*很久*"] for k in WORD_KINDS if k != "password"} | {"password": ["*密码*"]}, {})
    assert classify("我妈妈得了癌症", words) == ("health",) and classify("the hospital called", words) == ("health",)
    assert looks_like_credential("密码是abc12345", words) and not looks_like_credential("密码是abc12345")
    hindi = WordLists.of_pack("hi", {}, {k: ["बुखार"] for k in WORD_KINDS})
    assert "health" in classify("मुझे बुखार है", hindi) and classify("मुझे बखर है", hindi) == ()  # a vowel sign is a letter, not an accent


@pytest.mark.parametrize("text,found", [
    ("la contraseña del wifi es casa1234", True), ("Contrasena: casa1234", True), ("casa1234 es la contraseña", False),
    ("casa1234 contraseña", True), ("the password is casa1234", True), ("olvidé la contraseña otra vez", False),
])
def test_a_password_is_found_by_the_packs_word_for_it(text, found):
    assert looks_like_credential(text, spanish()) is found


def test_a_spanish_draft_about_a_third_persons_health_is_caught():
    evidence = [(b"1", "Person-aaaaaaaa", "ella esta enferma"), (b"2", "owner", "nos vemos el lunes")]
    assert leak.sensitive_third_party("Mi hermana tiene depresion.", None, evidence, spanish()) == (b"1",)
    assert leak.sensitive_third_party("Hablé con mi primo. Tiene muchas deudas.", None, (), spanish()) == ()
    assert leak.sensitive_third_party("Yo tuve depresion.", None, (), spanish()) is None  # the Owner's own
    assert leak.sensitive_third_party("Mi hermana tiene depresion.", None, evidence) is None  # what the shipped lists make of it


# --- the callers -----------------------------------------------------------------------------------------------------------------

ANSWERS = ["Me gusta caminar por el puerto", "Estuve en el hospital con depresion", "la contraseña del wifi es casa1234"]


def import_answers(tmp_path, *more):
    source = tmp_path / "answers"
    source.mkdir(exist_ok=True)
    lines = [{"id": f"i{n}", "instrument": "interview", "kind": "interview", "prompt": f"Pregunta {n}", "answer": a, "at": f"2027-01-20T19:0{n}:00+00:00"}
             for n, a in enumerate(ANSWERS)]
    (source / FILE_NAME).write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    (tmp_path / "key").write_bytes(b"synthetic-key-0123456789")
    out, vault = tmp_path / "records.jsonl", tmp_path / "vault.jsonl"
    assert cli.main(["--source", "elicitation", "--input", str(source), "--out", str(out), "--vault-out", str(vault), "--key-file", str(tmp_path / "key"),
                     "--judge", "none", "--region", "ES", *map(str, more)]) == 0
    return [[json.loads(line)["text"].split("\n")[1] for line in p.read_text(encoding="utf-8").splitlines()] for p in (out, vault)]


def test_the_import_sends_a_spanish_sensitive_message_to_the_vault(tmp_path, capsys):
    pack = write_pack(tmp_path / "es")
    assert import_answers(tmp_path, "--language-pack", pack) == [ANSWERS[:1], ANSWERS[1:2]]  # and the password is dropped
    assert LanguagePack(pack).pack_sha256 in capsys.readouterr().err
    pack.joinpath("pack.toml").write_text('language = "es"\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        import_answers(tmp_path, "--language-pack", pack)
    assert "--language-pack" in (said := capsys.readouterr().err) and "no word list for health" in said


def test_the_list_of_proposed_names_leaves_out_a_message_with_a_password_in_the_packs_words(tmp_path):
    from test_ingestion_regions import _chats, _run

    folder = _chats(tmp_path, friend=[("Owner A", "Zubin llega tarde"), ("Owner A", "la contraseña del wifi es casa1234")])
    for out, more in (("with.md", ("--language-pack", str(write_pack(tmp_path / "es")))), ("without.md", ())):
        read: list[str] = []
        assert _run(tmp_path, folder, "--propose-names", str(tmp_path / out), *more, finder=lambda t: read.append(t) or [(w, 0.9) for w in ("Zubin",) if w in t]) == 0
        assert any("casa1234" in t for t in read) is (not more)  # the shipped lists do not know "contraseña"


def test_the_decision_question_and_its_training_rows_use_the_packs_text(tmp_path):
    pack, files = LanguagePack(write_pack(tmp_path / "es")), bank_files(tmp_path)
    from splinter.eval.elicitation_arms import load_events
    from splinter.twin.vignettes import HeldOutSet, VignetteBank

    exemplars = ExemplarSet.build(VignetteBank.load(files.bank), load_events(files.answers), heldout=HeldOutSet.load(files.manifest))
    rows, _ = exemplar_rows(exemplars, (), OWNER_A, pack)
    assert rows and all("\nOpción A: " in r.body["prompt"][0]["content"] for r in rows)
    ctx = SimpleNamespace(arm="E0", spec=SimpleNamespace(filler=False, bio=False), generator=SimpleNamespace(provenance=dict),
                          service=SimpleNamespace(config=SimpleNamespace(owner_id=OWNER_A), templates=pack))
    assert dr.ArmDecisionBackend(ctx, SimpleNamespace()).template.sha256 == sha(TEXTS["decision"])


def test_the_elicitation_export_reads_the_packs_words_and_names_the_pack(tmp_path, capsys):
    pack = write_pack(tmp_path / "es")
    rows = [row(body_of({"kind": "interview", "prompt": f"Pregunta {k}", "answer": a}), i=k) for k, a in enumerate(["camino mucho", "leo", "tengo depresion"])]
    records, digest = elicited_file(tmp_path, rows)
    files = bank_files(tmp_path)
    (tmp_path / "vault.jsonl").write_text("")
    (tmp_path / "names.txt").write_text("Zelda Quux\n")
    argv = ["--elicited-records", records, "--expect-elicited-sha256", digest, "--elicitation-closed", CLOSED.isoformat(), "--vault", tmp_path / "vault.jsonl",
            "--exemplar-bank", files.bank, "--exemplar-answers", files.answers, "--heldout-manifest", files.manifest, "--names", tmp_path / "names.txt",
            "--region", "ES"]
    manifests = []
    for out, more in (("with", ["--language-pack", pack]), ("without", [])):
        assert w1.main([str(x) for x in [*argv, "--out", tmp_path / out, *more]]) == 0, capsys.readouterr().err
        manifests.append(json.loads((tmp_path / out / "manifest.json").read_text(encoding="utf-8")))
    with_pack, without = manifests
    assert with_pack["left_out"] == {"vault_word_list": 1} and with_pack["language_pack_sha256"] == LanguagePack(pack).pack_sha256
    assert without["left_out"] == {} and "language_pack_sha256" not in without
    assert "Opción A: " in (tmp_path / "with" / "train.jsonl").read_text(encoding="utf-8")


def test_the_consent_records_say_what_language_the_notices_are_in(tmp_path):
    pytest.importorskip("psycopg", reason="the rating session needs the `db` extra: pip install -e '.[db]'")
    from splinter.twin.rating import RatingService
    cfg = spanish_config(tmp_path)
    assert RatingService(None, config()).notice.language == "en"
    notice = RatingService(None, cfg).notice
    assert notice.language == "es" and notice.text.startswith("Vas a comparar respuestas de ") and cfg.contact_email in notice.text
    assert current_notice(cfg).language == "es"
    (tmp_path / "es" / "rating_notice.txt").unlink()  # the shipped English notice is shown, so English is recorded
    assert RatingService(None, cfg, LanguagePack(tmp_path / "es")).notice.language == "en"


def test_the_expansion_prompt_is_the_packs_and_its_words_keep_their_script():
    client = FakeAnthropic(expansion=" दवा  farmacia\n")
    assert expand.HaikuQueryExpander(client).expand("q").text == "farmacia"  # the shipped prompt promises Latin letters
    assert expand.HaikuQueryExpander(client, TEXTS["expand"] + "\n").expand("q").text == "दवा farmacia"
    assert [c["system"] for c in client.of("expansion")] == [expand.SYSTEM, TEXTS["expand"]]


def test_the_live_service_and_the_replays_are_built_on_the_owners_pack(tmp_path, monkeypatch):
    pytest.importorskip("starlette", reason="the service needs the `serve` extra: pip install -e '.[serve]'")
    pytest.importorskip("anthropic", reason="the service needs the `serve` extra: pip install -e '.[serve]'")
    pytest.importorskip("psycopg", reason="the service needs the `db` extra: pip install -e '.[db]'")
    from splinter.eval import replay
    from splinter.store import embedding
    from splinter.twin import serve

    for key, value in {"SPLINTER_OWNER_ID": OWNER_A, "SPLINTER_OWNER_CONFIG_DIR": str(tmp_path), "DATABASE_URL": "postgresql://nobody@nowhere/none",
                       "ANTHROPIC_API_KEY": "not-a-real-key", "SUPABASE_JWT_SECRET": "not-a-real-secret"}.items():
        monkeypatch.setenv(key, value)
    for module in (embedding, serve):
        monkeypatch.setattr(module, "embedder_for", lambda cfg: FakeEmbedder(cfg.embed_model))
    monkeypatch.setattr(serve, "configure_logging", lambda: None)
    built = {}
    monkeypatch.setattr(serve, "create_app", lambda service, **kw: built.update(kw, service=service))
    cfg = spanish_config(tmp_path)
    serve.build_app()
    for service in (built["service"], replay._build_service(OWNER_A, None)):
        assert service.templates.pack_sha256 == cfg.prompt_sha256 and service.expander.system == TEXTS["expand"]
    assert built["rating"].notice.language == "es"
    (tmp_path / "es" / "pack.toml").write_text(pack_toml(add={}), encoding="utf-8")
    for build in (serve.build_app, lambda: replay._build_service(OWNER_A, None)):
        with pytest.raises(OwnerConfigError, match="no word list for password"):
            build()


def zipped(folder, to, prefix=""):
    with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED) as z:
        for p in folder.iterdir():
            z.write(p, prefix + p.name)
    return to


def test_a_deployed_service_reads_the_pack_from_one_mounted_zip_file(tmp_path, monkeypatch):
    """Cloud Run mounts a secret as one file, so the pack travels as a zip (scripts/deploy_owner.sh). It is the same pack: same sha256."""
    cfg = spanish_config(tmp_path)
    pack = zipped(tmp_path / "es", tmp_path / "pack.zip")
    for p in (tmp_path / "es").iterdir():  # the folder is not on the service
        p.unlink()
    (tmp_path / "es").rmdir()
    with pytest.raises(OwnerConfigError, match="no pack.toml"):
        templates_for(OwnerConfig.load(OWNER_A, config_dir=tmp_path))
    monkeypatch.setenv("SPLINTER_LANGUAGE_PACK", str(pack))
    templates = templates_for(OwnerConfig.load(OWNER_A, config_dir=tmp_path))
    assert templates.pack_sha256 == cfg.prompt_sha256 and templates.language == "es"
    assert templates.get(OWNER_A, "dodge").text == TEXTS["dodge"] and "password" in templates.words.own


def test_a_mounted_pack_that_is_wrong_stops_the_service(tmp_path, monkeypatch):
    spanish_config(tmp_path)
    load = lambda: templates_for(OwnerConfig.load(OWNER_A, config_dir=tmp_path))  # noqa: E731
    monkeypatch.setenv("SPLINTER_LANGUAGE_PACK", str(zipped(tmp_path / "es", tmp_path / "nested.zip", "es/")))
    with pytest.raises(OwnerConfigError, match="no pack.toml"):  # the folder was zipped, not its files
        load()
    (tmp_path / "text.zip").write_text("not a zip")
    monkeypatch.setenv("SPLINTER_LANGUAGE_PACK", str(tmp_path / "text.zip"))
    with pytest.raises(OwnerConfigError, match="neither a folder nor a zip file"):
        load()
    monkeypatch.setenv("SPLINTER_LANGUAGE_PACK", str(tmp_path / "absent.zip"))  # never falls back to the folder beside the config
    with pytest.raises(OwnerConfigError, match="no pack.toml"):
        load()
    (tmp_path / "es" / "dodge.txt").write_text("otro dia", encoding="utf-8")
    monkeypatch.setenv("SPLINTER_LANGUAGE_PACK", str(zipped(tmp_path / "es", tmp_path / "edited.zip")))
    with pytest.raises(OwnerConfigError, match="its sha256 is"):
        load()
    with pytest.raises(OwnerConfigError, match="names no language pack"):  # a mounted pack the config does not name
        OwnerConfig.load(OWNER_A, config_dir=CONFIG_DIR)


@pytest.mark.needs_pgvector_08
def test_a_friends_turn_is_written_and_guarded_in_the_packs_language(db_url, tmp_path):
    pytest.importorskip("psycopg", reason="database tests need the `db` extra: pip install -e '.[db]'")
    pytest.importorskip("starlette", reason="the HTTP tests need the `serve` extra: pip install -e '.[serve]'")
    from test_friend_gate import chat, http, rows, seed, service

    seed(db_url)
    cfg = spanish_config(tmp_path)
    bad, good = "Mi hermana tiene depresion desde marzo.", "Todo bien por aqui, nos vemos el lunes."
    client = FakeAnthropic(gen=[contract(bad), contract(good)], expansion="cita दवा")
    svc = service(db_url, client, cfg=cfg)
    svc.expander = expand.HaikuQueryExpander(client, svc.templates.get(OWNER_A, "expand").text)
    reply = chat(http(svc), "como va todo?").json()
    assert reply["reply"] == good
    first, second = client.of("generation")
    assert first["system"][0]["text"] == fill(svc.templates.get(OWNER_A, "system"), cfg) and first["system"][0]["text"].startswith("Respondes como ")
    assert TEXTS["retry_sensitive"] in json.dumps(second["messages"], ensure_ascii=False)
    ((template_sha, expanded, flags),) = rows(db_url, "select template_sha, expanded_query, leak_flags from twin.twin_turn")
    assert template_sha == sha(SYSTEM_ES) and expanded == "cita दवा"
    assert [(f["kind"], f["outcome"]) for f in flags] == [("sensitive_third_party", "regenerated")]

    client = FakeAnthropic(gen=contract(bad))  # it says so again: the dodge is the pack's
    assert chat(http(service(db_url, client, cfg=cfg)), "y tu hermana?").json()["reply"] == TEXTS["dodge"]
    client = FakeAnthropic(gen=contract(bad))  # without the pack the lists see nothing, and only the model's check stands in the way
    assert chat(http(service(db_url, client)), "y tu hermana?").json()["reply"] == bad and client.of("sensitive_check")

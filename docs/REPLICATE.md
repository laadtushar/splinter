# Doing this with another person

For somebody who wants to repeat the study, or build a Twin, with their own messages. It says what runs today, what the code assumes, what you have to write yourself, and where each step is described. The study's own data and questions are private and are not needed.

## Try it on invented data

You need Python 3.12 or newer, [uv](https://github.com/astral-sh/uv) and, for the database tests, PostgreSQL with [pgvector](https://github.com/pgvector/pgvector) 0.8 or newer installed on the machine (Linux or macOS; the tests start a database of their own from `initdb`, or use the one in `SPLINTER_TEST_DATABASE_URL`).

```bash
cd core && uv venv && uv pip install -e '.[dev,db,serve]'
```

The whole test suite. It needs no key and sends nothing. The part named `test_freeze_rehearsal.py` runs the freeze-day runbook's own commands, from sealing the test set to the results tables, on an invented person with stand-in models. `SPLINTER_TEST_OWNER=B` in front runs all of it as a second invented person. Without `SPLINTER_REQUIRE_DB=1` the database tests are skipped and the run still looks green.

```bash
SPLINTER_REQUIRE_DB=1 uv run --no-sync pytest -q
```

An import of invented WhatsApp chats, in four commands. Done when it prints `written 251, vault 12` and `try/records.jsonl` holds codes such as `Person-cgenmdqj` in place of names (your key is random, so your codes differ).

```bash
uv run --no-sync python -c "from pathlib import Path; from splinter.synthetic import generate; generate(Path('try/chats'))" && mv try/chats/truth.json try/
```

```bash
uv run --no-sync python -c "import os; from pathlib import Path; p = Path('try/pseudonym.key'); p.touch(mode=0o600); p.write_bytes(os.urandom(32))"
```

```bash
echo '[]' > try/exclusions.json
```

```bash
uv run --no-sync python -m splinter.ingestion --source whatsapp --input try/chats --owner-handle "Owner Synth" --tz Asia/Kolkata --exclude try/exclusions.json --counterpart-consent context-only --out try/records.jsonl --vault-out try/vault.jsonl --key-file try/pseudonym.key --judge none --region IN --region GB
```

The web pages: `cd web && pnpm install --frozen-lockfile && pnpm test` (`web/README.md`). A Twin that answers needs accounts with Supabase, Google Cloud, Vercel, Resend and Anthropic: `deploy/README.md`. Nothing in this repo runs a whole Twin on one computer.

## What the code assumes

Check these before you use real messages. Unless the last column says that the import stops, nothing warns you when one does not hold.

| Assumption | Where | If it does not hold |
|---|---|---|
| The person writes English or romanised Hindi | `twin/templates/*.txt` (the prompts, the search words, the lines a friend reads), the word lists in `twin/leak.py` and `privacy/sensitive.py` | Write a language pack and name it in the person's configuration file: "Another language" below. No code changes |
| Local phone numbers belong to the countries you name with `--region` (numbers written with a country code are found anyway) | `privacy/detect.py`, `phone_regions` | A local number of an unnamed country can stay readable. Name every country that occurs |
| The app that wrote the export was set to English | `ingestion/parsers/whatsapp.py`, `instagram.py`, `linkedin.py` | What WhatsApp writes itself is left out in any language on an iPhone, and for photos, files and places on Android. Android's "message deleted" is known in English, Hindi, Marathi and Spanish. Its other notices ("missed voice call"), Instagram's ("reacted to your message") and LinkedIn's ("sent you a recommendation") are known in English only: in another language they stay, as if somebody had typed them. Look at the most repeated lines after the import |
| Addresses hold a British postcode, an Indian PIN code, a US state and ZIP, or a Spanish postal code and place name, of a country you name with `--region`. In the US and Spain a street with its number is enough | `privacy/address.py` | Other addresses stay readable. The import stops for a `--region` without a pattern unless you pass `--addresses-stay-readable`. The US and Spanish patterns have been tried on invented text only |
| Sensitive messages are found by `--judge claude` or `panel` | `ingestion/cli.py` | `--judge none` uses the word list, which reads English and Hinglish only, or the language pack's with `--language-pack` |
| Exports have the English names that Instagram and LinkedIn give their files and columns | `ingestion/parsers/` | The import stops, or counts the lines it could not read |

## Another language

A *language pack* is a folder with one person's texts and words. It stands beside their private configuration file, which names it:

```toml
[notice]
language = "es"   # what you wrote the notice template in; the consent record states it

[prompts]
version = "ondina-prompts-v1"
pack = "es"       # the folder, relative to this file
sha256 = "..."    # the pack's own, printed by the command below
```

**`pack.toml`** (required) states the language and the words that the checks for sensitive messages look for:

```toml
language = "es"

[replace]         # only these words
health = ["depresión", "deprim*", "ataque de pánico"]
secret = ["en secreto"]
vice = ["borrach*"]
intimate = ["mi novia", "mi novio"]
religion_or_caste = ["católic*"]
money_trouble = ["deuda*"]
other_person = ["ella", "mi hermana", "mi primo"]   # words that show a draft is about somebody else

[add]             # these beside the shipped ones
password = ["contraseña"]                           # a message with a password next to this word is dropped
```

These are too short for real use: write every word the person and their friends use, slang too. The rules:

- Every list must be there, under `[replace]` or `[add]`, with at least one word. A pack without them is refused, because the English lists would find next to nothing and say nothing about it. Only a pack in English or romanised Hindi (`en`, `hi-Latn`) may leave them out.
- An entry is a plain word or phrase, not a pattern. It matches whole words, in any case and with or without accents. So leave out a word that is an ordinary word without its accent: `él` would match every `el`.
- `*` at an end lets the word go on: `deprim*` finds "deprimida". A script written without spaces needs it at both ends: `*癌*`. In a script that writes vowels as signs, such as Devanagari, a word can also match the start of a longer one.

**The texts** (optional) are files with the names of those in `core/src/splinter/twin/templates/`. Each replaces the shipped one; one you leave out stays the shipped English text, with no warning. Write at least `system`, `style`, `language`, `expand` (the search words; the shipped one asks for Latin letters), the four `retry` files, and every line a friend reads: `dodge`, `deferral`, `refusal`, `pause`, `conversation_pause`, `budget_pause`, `rating_notice`. Keep the marks the code fills in, such as `{scenario}`. In `system.txt` keep the last part, from the words `Answer format:` on, with its English field names. `decision.txt` must still ask for an answer that begins with A or B.

Check the pack from `core/`. Done when it prints the language and the sha256, which goes into the configuration file; after any edit to the pack it is another one, and the service refuses to start until the file states it.

```bash
uv run --no-sync python -c "from splinter.twin.prompts import LanguagePack as P; p = P('/private/es'); print(p.language, p.pack_sha256)"
```

The live chat, the rating notice and the replays read the pack from the configuration file. Three commands read no configuration file, so give each of them `--language-pack /private/es`: `splinter.ingestion`, `splinter.voice.elicitation_export` and `splinter.feedback.export` (with `--exemplar-bank`). Without it they use the shipped words and texts, with no warning.

**On the deployed service** the pack travels as one zip file in a secret, because Cloud Run mounts a secret as one file. Zip the files themselves, not the folder around them, and check the zip as you checked the folder: it must print the same sha256.

```bash
(cd /private/es && python3 -m zipfile -c ../pack.zip pack.toml *.txt)     # without *.txt when the pack has no texts
uv run --no-sync python -c "from splinter.twin.prompts import LanguagePack as P; print(P('/private/pack.zip').pack_sha256)"
gcloud secrets create twin-<short>-pack --data-file=/private/pack.zip      # a secret holds at most 64 KiB
```

Then deploy with `LANGUAGE_PACK_SECRET=twin-<short>-pack` (`deploy/README.md`, step 9). Without it, or with a pack that is not the one the configuration file states, the service refuses to start. After an edit, add a new version of both secrets (the pack and the configuration file, which holds its sha256) and deploy again. Not yet run on a real Cloud Run service.

What a pack does not change:

- **Search.** The database splits text at spaces, does not know word forms and tells accents apart: "médica" does not find "médicas", nor "depresion" "depresión". The search by letter groups finds those two all the same. For Chinese, Japanese or Thai, which put no spaces between words, both find next to nothing, and only the search by meaning is left (BAAI/bge-m3, made for many languages; not measured here on any but the shipped two). Devanagari and other scripts with vowel signs lose the word search, because the question is cut at each sign.
- **The checks for repeated wording** (the Vault index, another friend's words) count words between spaces, so they find nothing in a script without spaces.
- **The instructions to the judges, the claim checker, the grader and the drafter of questions** stay English. They read any language, but were tried on English and romanised Hindi only.
- **English that stays:** the web pages, the headings around the evidence in a prompt, "a" or "an" before the role that replaces a code name, and the study's registered prompts.

## What you write yourself

- **Consent and ethics.** An agreement with every person whose messages you use, an independent ethics opinion (this study has none; two comparable studies report ethics approval), a data protection assessment, the notices. `docs/research/legal-pii.md`, `docs/research/ethics-review-routes.md`, `docs/ethics/README.md`.
- **A private place for the data**, with the exclusion file (`ingestion/chat_exclusions.py`) and a record of who agreed to what.
- **The questions.** Decision questions (200 kept for the test, 60 with reasons for training), 60 opinion prompts, the interviewer's brief, the attitude items, and the questions about the past. Ours are about one person's life, so they are not published. Their number and kinds are in `docs/research/preregistration-draft.md`; the questionnaires we did not write are named there with their sources.
- **The list of names** that the privacy step cannot know. Run the import command with `--propose-names names.md` in place of `--out` and `--vault-out`, tick each real person in the file, and import with `--names names.md`. It needs a name model: `uv pip install -e '.[names]'` in `core/`, downloaded once. To see which code each person was given, run it with `--codes-out codes.jsonl` in the same way. Both files hold real names: keep them in your private place.

## What it takes

Estimates, not measurements, unless a source is named. Money: the training runs fit in one 12 GB graphics card or in USD 30 of cloud GPU a month (`docs/research/training-protocol.md` section 4); the runs and prices of a freeze day are in its cost table (`docs/runbooks/freeze-day.md`); the live service has a monthly ceiling that you set. Time: about 75 to 85 hours of the person's own work, most of it answering, marking and labelling; about two hours of each friend's.

## The order

1. Write your plan and make it public, best in a registry, before you look at the test period. Ours is public in this repository and not in a registry: `docs/research/preregistration-draft.md`; its amendments record what was found to be missing, and when. Write every departure from it in a file like `docs/deviations.md` before you open the results it could affect.
2. Import and check the messages (`python -m splinter.ingestion --help`; `docs/runbooks/gmail-import.md` for mail). With `--judge claude` or `panel`, give `--judge-labels labels.jsonl` from the first import on: a newer export of the same chats is then judged, and paid for, only for its new messages. Keep that file with the Records.
3. Seal the test set and make the replies: `docs/runbooks/freeze-day.md`. Train the style adapter: `docs/runbooks/laptop-training.md`.
4. Let friends in, collect the ratings, score them: `deploy/README.md`, then steps 21 to 27 of the freeze-day runbook.
5. End it: `docs/runbooks/study-end.md`. Somebody leaves earlier: `docs/runbooks/withdrawal.md`.

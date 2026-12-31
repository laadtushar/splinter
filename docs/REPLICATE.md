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

Check these before you use real messages. Where one does not hold, the code gives no warning.

| Assumption | Where | If it does not hold |
|---|---|---|
| The person writes English or romanised Hindi | `twin/templates/*.txt`, the search words in `twin/expand.py`, the word lists in `twin/leak.py` and `privacy/sensitive.py` | Change those texts. A configuration file cannot: it holds the person's names, limits, notice and budget, not the prompts |
| Local phone numbers belong to the countries you name with `--region` (numbers written with a country code are found anyway) | `privacy/detect.py`, `phone_regions` | A local number of an unnamed country can stay readable. Name every country that occurs |
| The app that wrote the export was set to English | `ingestion/parsers/whatsapp.py`, `instagram.py` | What WhatsApp writes itself is left out in any language on an iPhone, and for photos, files and places on Android. Android's "message deleted" and Instagram's notices ("reacted to your message") are known in English only: in another language they stay, as if somebody had typed them. Look at the most repeated lines after the import |
| Addresses hold a British postcode, an Indian PIN code, a US state code and ZIP, or a Spanish postal code and place name, of a country you name with `--region` | `privacy/address.py` | Other addresses stay readable. The import stops for a `--region` without a pattern unless you pass `--addresses-stay-readable`. The US and Spanish patterns have been tried on invented text only |
| Sensitive messages are found by `--judge claude` or `panel` | `ingestion/cli.py` | `--judge none` uses the word list, which reads English and Hinglish only |
| Exports have the English names that WhatsApp, Instagram and LinkedIn give them | `ingestion/parsers/` | The import stops, or counts the lines it could not read |

## What you write yourself

- **Consent and ethics.** An agreement with every person whose messages you use, an ethics opinion, a data protection assessment, the notices. `docs/research/legal-pii.md`, `docs/research/ethics-review-routes.md`, `docs/ethics/README.md`.
- **A private place for the data**, with the exclusion file (`ingestion/chat_exclusions.py`) and a record of who agreed to what.
- **The questions.** Decision questions (200 kept for the test, 60 with reasons for training), 60 opinion prompts, the interviewer's brief, the attitude items, and the questions about the past. Ours are about one person's life, so they are not published. Their number and kinds are in `docs/research/preregistration-draft.md`; the questionnaires we did not write are named there with their sources.
- **The list of names** that the privacy step cannot know. Run the import command with `--propose-names names.md` in place of `--out` and `--vault-out`, tick each real person in the file, and import with `--names names.md`. It needs a name model: `uv pip install -e '.[names]'` in `core/`, downloaded once. To see which code each person was given, run it with `--codes-out codes.jsonl` in the same way. Both files hold real names: keep them in your private place.

## What it takes

Estimates, not measurements, unless a source is named. Money: the training runs fit in one 12 GB graphics card or in USD 30 of cloud GPU a month (`docs/research/training-protocol.md` section 4); the runs and prices of a freeze day are in its cost table (`docs/runbooks/freeze-day.md`); the live service has a monthly ceiling that you set. Time: about 75 to 85 hours of the person's own work, most of it answering, marking and labelling; about two hours of each friend's.

## The order

1. Write your plan and make it public, best in a registry, before you look at the test period. Ours is public in this repository and not in a registry: `docs/research/preregistration-draft.md`; its amendments record what was found to be missing, and when.
2. Import and check the messages (`python -m splinter.ingestion --help`; `docs/runbooks/gmail-import.md` for mail).
3. Seal the test set and make the replies: `docs/runbooks/freeze-day.md`. Train the style adapter: `docs/runbooks/laptop-training.md`.
4. Let friends in, collect the ratings, score them: `deploy/README.md`, then steps 21 to 27 of the freeze-day runbook.
5. End it: `docs/runbooks/study-end.md`. Somebody leaves earlier: `docs/runbooks/withdrawal.md`.

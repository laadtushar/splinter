# Freeze-day runbook

Follow this on the day the held-out test set is frozen and the S9 pipeline runs on the Owner's laptop. It runs the whole chain: freeze the manifest, draw the pre-T development set, choose the embedding model on it, re-embed, describe the frozen set, replay the frozen items through the live Twin, grade them and export the preference data. Each step has one exact command and ends with a "done when" you can check.

`core/tests/test_freeze_rehearsal.py` runs this chain on synthetic data through the same CLIs, in this order, and checks that every step's output is the next step's valid input and that the fingerprints chain. A second test parses every command below against its CLI's argparse, so the flags here cannot drift from the code. Where the rehearsal used a stand-in for something that does not exist yet, this runbook says so (steps 7 and 12).

Terms (Owner, Record, Vault) are in `CONTEXT.md`. The pre-registration is `docs/research/preregistration-draft.md` (§3 for the sampling and the guard, §7 for the timeline, Amendment 1e for where the embedding model is chosen). The decisions behind each tool are in `docs/RESEARCH_LOG.md` (the S9 and dev-set entries of 2026-12-19).

**Who does what.** Steps 4, 7, 9 and 16 need the Owner's judgement and cannot be scripted: they are marked **[HUMAN]**. Everything else is a command.

**Where everything lives.** Every file this chain writes holds Record text, reply text or sample ids. It goes in the Owner's private directory (`$PRIV`, in the private data repo or another directory outside every clone of this repository), never in this repo. Every CLI below refuses an output path inside a checkout of the public repo, and refuses to overwrite an earlier output. Only three things are ever published: the **frozen manifest's sha256**, the **dev manifest's sha256** and the seeds, in the freeze addendum (step 9). Nothing in `$PRIV` is committed to this repo.

| File in `$PRIV` | Written by | Holds | Read by |
|---|---|---|---|
| `records.jsonl`, `corpus.jsonl` | step 3 | every Record, with strata | steps 4 to 14 |
| `frozen.json` | step 5 | the frozen manifest (ids and strata) | steps 6 to 17 |
| `dev_anchors.jsonl` | step 6 | the drawn Record ids and strata, no text | step 7 |
| `dev_queries.jsonl` | step 7 | one question per anchor | step 8 |
| `dev_manifest.json` | step 8 | the dev set | step 10 |
| `selection/` | step 10 | the selection report (`retrieval_selection.json`, `.md`) | steps 11, 12 |
| `frozen-descriptive/` | step 12 | the descriptive frozen-set report | the paper's tables |
| `frozen_qa.jsonl` | step 12 | the frozen memory-QA questions | step 12 |
| `replay_items.jsonl`, `results.jsonl` | steps 13, 14 | prompts, replies, evidence, claim checks | steps 15, 16 |
| `extractions.jsonl`, `h2a.json` | step 15 | extracted claims, the H2a report | the paper |
| `h2b_sheet.jsonl`, `h2b_key.jsonl`, `h2b_filled.jsonl`, `h2b.json` | step 16 | the blind sheet, its key, the labels, the report | the paper |
| `export/` | step 17 | the DPO and KTO files | training |
| `owner_claims.json` | step 14 | the Owner's verified JWT claims | steps 14, 17 |

## Step 1. Set up the laptop

Install the package with the extras the chain imports (run from `core/`; use a fresh virtual environment). `db` is psycopg and numpy (the store), `serve` brings the Anthropic client the replay and the grader use, `bench` brings sentence-transformers. Install the **CPU** build of torch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`), as `pyproject.toml` says: the CUDA build is several GiB larger and never used here.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[db,serve,bench]'
```

What it costs, from `docs/research/embedding-cpu-benchmark.md` and the S9 log (measured on a 4-vCPU Xeon VM, fp32, 256-token passages; short messages may run at a different rate [Guessing]):

| | Estimate |
|---|---|
| Disk | Hugging Face caches of 1.12 GiB (`Qwen/Qwen3-Embedding-0.6B`), 4.25 GiB (`BAAI/bge-m3`) and 1.06 GiB (`intfloat/multilingual-e5-large-instruct`): about 6.4 GiB for all three, plus about 1 GiB for the private files. **Keep the winner's cache until step 11 is done** (see its note). |
| Memory | 2.4 to 3.8 GiB peak per model at 2 to 4 threads, one model at a time |
| Selection (step 10) | the bench embeds the pre-T corpus for each of three models, twice (messages, exchanges): about 1.2 to 1.8 h per model per million corpus tokens at 4 threads (2 to 3 h at 2), **4 to 5.5 h for all three** |
| Re-embed (step 11) | one model over the whole index, about 1.2 to 1.8 h per million tokens at 4 threads |
| Frozen-set description (step 12) | the same 3 models over the whole corpus again: the selection's time again, in proportion to the post-T share. The S9 log puts selection plus description at about 8 to 11 h per million corpus tokens at 4 threads [Guessing] |
| Replay (step 14) | about $0.015 to $0.03 a turn (spec §9), so 800 items cost about $12 to $24 and count toward the Owner's monthly ceiling; wall-clock time not measured |
| Grading (step 15) | one extraction and one judge call per reply (Haiku); cost and time not measured |

Plan for one long day, or two: steps 10 to 12 run for hours and can run overnight. Every long step is resumable or restartable (the re-embed commits per batch; the replay and the H2a extractions append per item; the bench is not resumable and restarts).

The first run of a model downloads it, so steps 10 and 12 need the network once. After step 10 has downloaded the models, set `HF_HUB_OFFLINE=1` for the rest (step 2 shows where).

**Done when:** `python -c "import psycopg, anthropic, sentence_transformers, numpy; print('ok')"` prints `ok`, `df -h "$HOME"` shows more than 12 GiB free, and `python -m splinter.eval.testset --help` prints the usage.

## Step 2. Set the variables

Put these in a shell script outside this repo (for example `$PRIV/env.sh`) and `source` it in every shell you use for this chain. **The two secrets are not in the script**: type them into the shell, never into a file that is committed.

```bash
export PRIV=~/splinter-data/s9
export SPLINTER_OWNER_CONFIG_DIR=~/splinter-data/config/owners
export OWNER_ID=00000000-0000-4000-8000-000000000000
export CLASS_1=first_registered_class
export CLASS_2=second_registered_class
export SEED=20261219
export DEV_SEED=20261220
export SHA=PASTE_THE_FROZEN_SHA256_FROM_STEP_5
export DEV_SHA=PASTE_THE_DEV_SHA256_FROM_STEP_8
export WINNER_REVISION=PASTE_THE_WINNER_REVISION_FROM_STEP_10
mkdir -p "$PRIV"
# the service connection (the role the Twin runs as; row-level security sees the Owner) and the Owner's own admin connection:
#   export DATABASE_URL=...                 (read by the replay, the grader and the export)
#   export SPLINTER_ADMIN_DATABASE_URL=...  (read by the re-embed in step 11 only)
#   export ANTHROPIC_API_KEY=...            (read by the replay and the H2a grader)
```

Replace `OWNER_ID` with the Owner's id, `CLASS_1` and `CLASS_2` with relationship classes of the Owner's config (step 4) and pick your own seeds (the two above are examples; write the ones you use in the addendum). Use a different `DEV_SEED` from `SEED`.

**Done when:** `echo "$PRIV"` prints a path that is not inside any clone of this repo (`git -C "$PRIV" rev-parse --show-toplevel` either fails or names the private data repo), and `python -c "from splinter.twin.config import OwnerConfig as C; c = C.load('$OWNER_ID'); print(c.embed_model)"` prints a model id and no `OwnerConfigError`.

## Step 3. Make the candidates and corpus files

The ingestion CLI's `records.jsonl` is not the freeze builder's input: it has no relationship class, style pool or per-thread order, and the retrieval bench reads a third shape (`id`, `thread`, `author`, `text`, `order`, a date). This step converts it, deterministically, for the Owner under `$OWNER_ID` (the relationship class comes from the config's `[relationship_classes]`). Give it the ingestion output (if there are several files, concatenate them first into `$PRIV/ingested.jsonl`; a repeated `content_hash` is refused).

```bash
python -m splinter.eval.freeze_input --records "$PRIV/ingested.jsonl" --owner-id "$OWNER_ID" --candidates-out "$PRIV/records.jsonl" --corpus-out "$PRIV/corpus.jsonl"
```

Read the printed counts. `unclassified` is the number of Records whose thread and author are in no relationship class of the config: they form a stratum of their own, so a large number means the config's map is incomplete. `style_pool` is one constant for every Record (the rule is in the module docstring [Guessing: the three pools of §3 are not derivable from a stored Record]); changing it changes the strata, so decide before step 5.

**Done when:** the command exits 0, prints `"records": <N>` equal to the number of lines in `$PRIV/ingested.jsonl`, and `unclassified` is 0 or a number you have decided to accept (write it in the private note).

## Step 4. Count, and choose T by the rule **[HUMAN]**

T is chosen by the counts-only rule D7 (`preregistration-draft.md` §3): the latest month boundary at which every stratum reaches the floor, with at least three full months after it. This prints counts and T, no text, and writes nothing. Give one `--require` for each registered relationship class, spelled as in the config (the preregistration lists five: friends one to one, friend group chats, professional, work, the Owner's own writing); drop `--last-month-complete` if the newest month in the data is partial.

```bash
python -m splinter.eval.testset --records "$PRIV/records.jsonl" --counts-only --floor 20 --min-tokens 3 --min-months-after 3 --last-month-complete --require "$CLASS_1" --require "$CLASS_2"
```

Add one `--require` per registered class beyond the two shown, and use the same list in step 5. Look at the table: if it prints `T = none`, stop; the rule says no T qualifies and the registration needs a decision, not a different flag. Copy the month by stratum table into the private note: the addendum publishes counts.

**Done when:** the output ends in `T = YYYY-MM`, the table is in the private note, and you have not looked at any Record text.

## Step 5. Freeze the manifest

Same flags as step 4, plus the seed and `--out`. This writes the manifest and prints its sha256. It is the one number the preregistration publishes. The command can overwrite an earlier manifest at the same path: run it **once**.

```bash
python -m splinter.eval.testset --records "$PRIV/records.jsonl" --out "$PRIV/frozen.json" --seed "$SEED" --floor 20 --total 800 --min-tokens 3 --min-months-after 3 --last-month-complete --require "$CLASS_1" --require "$CLASS_2"
chmod a-w "$PRIV/frozen.json"
```

Copy the printed `manifest sha256 = …` into `SHA` (step 2's script), the private note and, in step 9, the addendum. A test item's whole exchange (the other Records of its retrieval unit, eligible or not) is listed in its `context_ids` and leaves retrieval, style pools and exports with it.

**Done when:** `sha256sum "$PRIV/frozen.json"` prints the same value as `SHA` (the manifest is stored in canonical form, so the file's hash is the published hash), and `T` in the file equals the T from step 4 (`python -c "import json; print(json.load(open('$PRIV/frozen.json'))['t'])"`).

## Step 6. Draw the dev anchors

The dev set is drawn after the manifest (it must avoid the manifest's ids and their neighbours) from pre-T Records only. This lists the 320 (by default) anchor Records, ids and strata with no text, for their questions to be written. The seed decides the draw: write `DEV_SEED` down now.

```bash
python -m splinter.eval.devset anchors --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$DEV_SEED" --out "$PRIV/dev_anchors.jsonl"
```

**Done when:** the command exits 0 and its JSON line shows `frozen_manifest_sha256` equal to `SHA`, `t` equal to the manifest's T and `anchors` of about 320 (a few more: the sampler lifts each group to the floor). A wrong `SHA`, a missing manifest or an existing `dev_anchors.jsonl` exits 2 and writes nothing.

## Step 7. Write and verify one question per anchor **[HUMAN]**

A dev item is a memory-QA item: a question whose answer is the anchor Record. Draft one question for each line of `dev_anchors.jsonl`, as the frozen memory-QA questions are drafted (`preregistration-draft.md` §3, "Memory QA"), and have the Owner verify each. The drafting tool is built separately: **the rehearsal used a stub that wrote `{record_id, query}` lines from the Records' own text**, so this step's command does not exist here. The output format is JSON Lines, one object per anchor, no duplicates:

```
{"record_id": "<an anchor's record_id>", "query": "<the verified question>"}
```

Save it as `$PRIV/dev_queries.jsonl`. An anchor with no question is left out and counted (`no_query`), as an item the Owner rejects is. A question for a Record that is not an anchor is ignored and counted.

**Done when:** `$PRIV/dev_queries.jsonl` has a verified question for at least the number of items the selection should be as precise as (the plan is 320; fewer widens the intervals, it does not change the rule), and no line repeats a `record_id`.

## Step 8. Build the dev manifest

This draws the same anchors again (same seed, same Records) and attaches the questions. It prints the dev manifest's sha256: the second fingerprint.

```bash
python -m splinter.eval.devset build --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$DEV_SEED" --queries "$PRIV/dev_queries.jsonl" --out "$PRIV/dev_manifest.json"
```

Copy `dev_manifest_sha256` into `DEV_SHA` and the private note. Check `items`, `no_query` and (in the file) `excluded`, `strata_mix`: the dev set's relationship-class mix is reported beside the frozen set's with their total variation distance; it is reported, not enforced.

**Done when:** the printed `frozen_manifest_sha256` equals `SHA`, `items` is the number of verified questions less any left out, and `sha256sum "$PRIV/dev_manifest.json"` equals `DEV_SHA`.

## Step 9. Write the freeze addendum **[HUMAN]**

Before the selection runs (and before any tuning, `preregistration-draft.md` §7 steps 3 and 4), write the dated freeze addendum and commit it to the preregistration. It carries: T; the counts table from step 4; the **frozen manifest's sha256** (`SHA`) and seed (`SEED`); the **dev manifest's sha256** (`DEV_SHA`) and seed (`DEV_SEED`); the number of dev items and the `no_query` count; the flags of steps 3, 4 and 5 as run; the code version (`git rev-parse HEAD`); and the arm configurations the addendum already lists in §7. Publish only those values: no Record id, no text, no stratum smaller than the counts table.

**Done when:** the addendum is committed with both sha256 values and both seeds, its date is earlier than every file in `$PRIV/selection/`, and `git log -1 --format=%H` of that commit is in the private note.

## Step 10. Choose the embedding model on the dev set

This is the step that chooses. It reads the frozen manifest only to prove the dev set is disjoint from it (every dev item, its Record and their exchange neighbours must be dated before T and not blocked), cuts the corpus to Records before T that the frozen set does not block, then scores 3 models × 3 units (about 4 to 5.5 hours). Any overlap, a wrong sha256 or a Record with no date refuses the run before a model loads. `--threads 4` is for a 4-core laptop; use 2 if you need the machine meanwhile.

```bash
python -m splinter.eval.retrieval_select select --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --dev-manifest "$PRIV/dev_manifest.json" --expect-dev-sha256 "$DEV_SHA" --corpus "$PRIV/corpus.jsonl" --out "$PRIV/selection" --threads 4
```

The report names the winning model and pins every model's Hub revision. Read the winner and its revision from it:

```bash
python -c "import json; r = json.load(open('$PRIV/selection/retrieval_selection.json')); w = r['decision']['embed_model']; print(w, [m['revision'] for m in r['models'] if m['name'] == w][0])"
```

Put the revision in `WINNER_REVISION`, set `export HF_HUB_OFFLINE=1`, and write the model, its revision and `sha256sum "$PRIV/selection/retrieval_selection.json"` in the private note.

**Done when:** the command exits 0 and prints `"status": "result"` with `frozen_manifest_sha256` equal to `SHA` and `dev_manifest_sha256` equal to `DEV_SHA`; `retrieval_selection.json` lists nine cells with paired intervals; and `winner.selected_on` is `dev`.

## Step 11. Set the model and re-embed

Edit the Owner's private config: set `model` under `[embedding]` to the winner (the report's `decision.embed_model`; `targets` stays `["unit"]` unless the report says the winning unit is not the deployed one, in which case stop and read it). Then re-embed with the frozen manifest and swap. The job embeds every exchange unit of the index into a staging table, never leaves two models in the live column, clears the vectors of every unit that holds a test item or a neighbour (the freeze guard), and swaps in one transaction. It uses the Owner's own admin connection. Commit-per-batch: if it stops, run the same command again.

```bash
DATABASE_URL="$SPLINTER_ADMIN_DATABASE_URL" python -m splinter.store.embedding --owner-id "$OWNER_ID" --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA" --swap
```

**The revision matters.** This job and the live service load the model by name, so they use the revision in the local Hugging Face cache: the one step 10 downloaded and pinned, as long as the machine stays offline (`HF_HUB_OFFLINE=1`) and that cache was not deleted. Check it before you start: `ls "$HF_HOME/hub/models--<org>--<name>/snapshots"` (default `HF_HOME` is `~/.cache/huggingface`) lists exactly one directory, equal to `WINNER_REVISION`. If you deleted the cache to save disk, download the model again at the pinned revision first (`huggingface-cli download <model> --revision "$WINNER_REVISION"`).

**Done when:** the command prints `"swapped"` above 0 on the first run, `"frozen_manifest_sha256"` equal to `SHA`, and `live_models` with exactly one key, the winner; a second run prints `"embedded": 0`, `"staged": 0`, `"swapped": 0`; and `psql "$SPLINTER_ADMIN_DATABASE_URL" -At -c "select distinct embed_model from records.unit where embedding is not null"` prints the winner and nothing else.

## Step 12. Describe the frozen set

The same 3 × 3 on the frozen set, over the whole index (post-T Records included, `preregistration-draft.md` §3 point 4). It is **descriptive** and decides nothing: the code runs only after the selection report exists, checks it was made beside this manifest, stamps its output "DESCRIPTIVE, NOT USED FOR SELECTION" and copies the dev run's winner into it. It reuses the selection's pinned revisions.

It needs questions for frozen test items: `$PRIV/frozen_qa.jsonl`, JSON Lines `{"item_id": "…", "query": "…", "relevant": ["<a test item's record id>"]}`, every `relevant` id a test item of the manifest. **Nothing builds this file yet** (the freeze builder makes style items only, with no questions; `docs/RESEARCH_LOG.md`, dev-set entry, FLAG 1): the rehearsal used a stub. Draft and verify these questions as in step 7, and do not run this step until they exist; the manifest's own memory-QA items would be read instead if a later freeze builder writes them.

```bash
python -m splinter.eval.retrieval_select describe-frozen --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --corpus "$PRIV/corpus.jsonl" --items "$PRIV/frozen_qa.jsonl" --selection-report "$PRIV/selection/retrieval_selection.json" --out "$PRIV/frozen-descriptive" --threads 4
```

**Done when:** the command exits 0 and prints `"status": "descriptive"` with `frozen_manifest_sha256` equal to `SHA` and `dev_manifest_sha256` equal to `DEV_SHA`, and no `winner` key; `retrieval_frozen_descriptive.json` holds `selection.selection_report_sha256` equal to `sha256sum "$PRIV/selection/retrieval_selection.json"`.

## Step 13. Build the replay items

Each frozen item becomes a prompt the Twin answers as the Owner, As-of the item's date. For a style item the prompt is the nearest earlier message in its thread written by someone else and the Owner's own Record is the reply being matched; a memory-QA item asks its query. Items that cannot be built (no earlier message, no date) are counted, not guessed.

```bash
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --out "$PRIV/replay_items.jsonl"
```

**Done when:** the command exits 0, prints `items` and a `skipped` count by reason that you have written in the private note, and every item's `record_ids` are test items of the manifest (`replay run` re-checks this and refuses otherwise).

## Step 14. Replay the items through the live Twin

Each item goes through `AskService.ask` exactly as an Owner chat does, with `replay=True`: the turn is marked, so it never reaches a Grantee's caps, the review queue or the preference export. It costs real money and counts toward the Owner's monthly ceiling; `--max-cost-usd` stops the run once this run's replays have cost that much. Write the Owner's verified JWT claims (the same JSON the Owner's other private tools take) to `$PRIV/owner_claims.json` first. The run refuses to start while the live index holds any model other than the configured one (step 11 must be done), and stops after a turn generated by the step-down model (raise the ceiling and re-run: finished items are skipped).

```bash
python -m splinter.eval.replay run --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/replay_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results.jsonl" --max-cost-usd 20
```

**Done when:** the command exits 0 with `"failed": 0` and `"stopped": null`, the number of lines in `$PRIV/results.jsonl` equals the number of lines in `$PRIV/replay_items.jsonl`, every line's `manifest_sha256` equals `SHA` (`python -c "import json; print({json.loads(l)['manifest_sha256'] for l in open('$PRIV/results.jsonl')})"`), and no `evidence_ids` value is a test item or one of its neighbours. A non-zero exit (a failed item or an early stop) means: re-run the same command until it finishes.

## Step 15. Grade H2a

H2a (the ungrounded-fact rate) runs the registered instrument: a blinded extractor, then the evidence judge, on every replayed reply against the evidence the pipeline showed the generator. The instrument's sha256 is pinned in the code; a different instrument refuses to run. Replies from the step-down model and paused turns are left out and counted. Extraction is resumable (append per reply). Exit code 1 means the pre-registered pass rule is not met, not that the command failed: read the report.

```bash
python -m splinter.eval.s9_grader h2a --results "$PRIV/results.jsonl" --extractions-out "$PRIV/extractions.jsonl" --report-out "$PRIV/h2a.json"
```

The live path is arm A3o (Opus); Amendment 1b registers H2a and H2b on A3, so this report is descriptive until A3's replies go through the same grader. The report says so.

**Done when:** the printed report has `"complete": true`, `manifest_sha256` equal to `SHA`, `instrument_sha256` equal to the registered one and `replies_graded` equal to the results minus the left-out counts; `$PRIV/h2a.json` exists.

## Step 16. Grade H2b: the blind sheet, the labels, the score **[HUMAN]**

H2b (claim-check precision) needs a human to label every claim the claim check flagged. The first command writes a blind sheet (per reply: the prompt, the evidence and the flagged claims in shuffled order, each with `confirmed: null`, no verdict, reason, draft or model id) and a separate key.

```bash
python -m splinter.eval.s9_grader h2b-sheet --results "$PRIV/results.jsonl" --sheet-out "$PRIV/h2b_sheet.jsonl" --key-out "$PRIV/h2b_key.jsonl"
```

Copy the sheet to `$PRIV/h2b_filled.jsonl` and set every claim's `confirmed` to `true` (the claim is ungrounded: the flag was right) or `false`. Do not open the key while labelling. The instrument's own validation gate (Amendment 1c) is a separate human task and is not run here. Then score:

```bash
python -m splinter.eval.s9_grader h2b-score --sheet "$PRIV/h2b_filled.jsonl" --key "$PRIV/h2b_key.jsonl" --report-out "$PRIV/h2b.json"
```

**Done when:** `h2b-sheet` exits 0 and prints `flagged_claims` equal to the number of claims in the sheet, every `confirmed` in `h2b_filled.jsonl` is `true` or `false` (the score refuses a null), and `h2b-score` prints the H2b report and writes `$PRIV/h2b.json`. Exit 1 from `h2b-score` means the pass rule is not met (or there are too few flags), not an error.

## Step 17. Export the preference data

The DPO and KTO export for adapter training, from the Owner's feedback. It refuses a frozen manifest that does not hash to the published value, excludes every test item and neighbour, every replayed turn and everything dated at or after T (the validation window ends at T by default), and refuses an `--out` inside the public repo. `--validation-start` is the first day of the validation window: the Owner's choice, written in the addendum for step 4b.

```bash
python -m splinter.feedback.export --out "$PRIV/export" --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --validation-start 2026-05-01
```

**Done when:** the command exits 0 and prints the row counts, `$PRIV/export/manifest.json` has `frozen_manifest_sha256` equal to `SHA`, and `python -c "import json, glob; t = {json.loads(l)['turn_id'] for l in open('$PRIV/results.jsonl')}; print(any(x in open(f).read() for f in glob.glob('$PRIV/export/*.meta.jsonl') for x in t))"` prints `False` (replays never enter the export).

## Step 18. Close the day

Archive `$PRIV` in the private data repo, with the private note. Re-check that nothing from `$PRIV` is in this repo: `cd` into your clone of this repo and run `git status --short` (nothing under `core/`, `docs/` or `data/` that you did not write on purpose) and the leak guard (`python3 scripts/leak_guard.py`). Then update the tracking issue and `docs/RESEARCH_LOG.md` with: T, the counts, `SHA`, `DEV_SHA`, the seeds, the selection's winner and revision, and what was skipped or stubbed.

**Done when:** the private note holds every sha256, seed, flag and count above, the leak guard reports 0 findings, and `git status --short` in this repo shows only what you intended.

## What this runbook cannot rehearse

- Real Records: the strata counts, whether T qualifies, the relationship-class map's coverage, the size of `unclassified` and `no_query`.
- Real models: download sizes and times, the winner, whether it ties.
- The question-drafting tool (step 7) and the frozen memory-QA questions (step 12).
- The Anthropic API: replay cost and wall-clock time, rate limits, the step-down level, the H2a instrument's output on real replies.
- Postgres at scale: re-embed time against the hosted database over the Owner's connection.

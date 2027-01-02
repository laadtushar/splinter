# Freeze-day runbook

Follow this on the day the held-out test set is frozen and the S9 pipeline runs on the Owner's laptop. It runs the whole chain: freeze the manifest, draw the pre-T development anchors, the frozen memory-QA anchors and the own-writing topic anchors, draft and review questions for both question sets and topics for the own-writing style items, build both manifests, build and seal the Self-model brief, write the freeze addendum, choose the embedding model on the dev set, re-embed, describe the frozen set, build the must-abstain items for H3a (future-leak items from the answerable anchors, plus the historical-state and pre-knowledge items the Owner writes), replay the frozen style items through the live Twin and the frozen memory-QA and must-abstain items through the same Twin on a separate read-only evaluation index, replay the must-abstain items again through arm A1 (the persona prompt carrying the Self-model brief, no retrieval: H3a's comparison), build and seal the bio of arms A0 and A0o from the sealed brief (step 11b) and replay the style items through them (step 17b: H1's comparator and its Claude twin, Amendment 1q), validate the H2a instrument against people on pre-T replies (step 17c, Amendment 1c), grade them (the memory-QA and must-abstain answers get blind grading sheets the Owner labels, the instrument of Amendment 1h, step 22) and export the preference data. Each step has one exact command and ends with a "done when" you can check. The order of steps 5 to 13 is the preregistration's (§7 step 3): freeze, draw the anchor sets, draft, the Owner's review, apply, build both manifests, build the brief (it needs the frozen manifest, and its hash goes in the addendum), write the addendum, and only then select.

**What a style item is (Amendment 1f).** Every style item in the frozen manifest is the Owner's own words: an Owner reply with a prompt (`style_pairwise`; the prompt is the nearest earlier message in its thread by someone else, the rule `replay items` sends) or a piece of the Owner's own writing (`style_topic`; its prompt is a short neutral topic Claude drafts and the Owner approves). A Counterpart's message never becomes a style item, and T is chosen on the counts of what can become one. The style-pool stratum comes from the channel by the live Twin's own grouping (`casual_chat`, `professional`, `no_pool`).

`core/tests/test_freeze_rehearsal.py` runs this chain on synthetic data through the same CLIs, in this order, and checks that every step's output is the next step's valid input and that the fingerprints chain. A second test parses every command below against its CLI's argparse, so the flags here cannot drift from the code. It drafts questions with a fake client (no API call) and fills the Owner's review file by script; everything else is the real tool.

Terms (Owner, Record, Vault) are in `CONTEXT.md`. The pre-registration is `docs/research/preregistration-draft.md` (§3 for the sampling and the guard, §7 for the timeline, Amendment 1e for where the embedding model is chosen). The decisions behind each tool are in `docs/RESEARCH_LOG.md` (the S9 and dev-set entries of 2026-12-19).

**Which shell.** Every command here is for a Linux shell. On the Owner's Windows laptop that is WSL2: keep the clone and `$PRIV` on the Linux file system (for example under `~`), not under `/mnt/c`, where file modes are not kept and the Self-model brief is refused for loose permissions. Not tested on that laptop yet.

**Who does what.** Steps 4, 8, 12, 17c, 19, 22, 23, 25, 26 and 27 need the Owner's judgement and cannot be scripted: they are marked **[HUMAN]**. Everything else is a command. What the Owner prepares, reads and decides, in order and with times, is on one page: [`freeze-day-owner.md`](freeze-day-owner.md).

**Where everything lives.** Every file this chain writes holds Record text, reply text or sample ids. It goes in the Owner's private directory (`$PRIV`, in the private data repo or another directory outside every clone of this repository), never in this repo. Every CLI below that writes a file refuses an output path inside a checkout of the public repo, except `results_tables` (its file holds aggregates only). Most refuse to overwrite an earlier output. These do not: a drafting, replay, extraction or runner command given an existing file of its own continues it; `decisions score` replaces its report; `twin.vignettes heldout` and the `ingestion` command of step 25 replace their outputs; and the `cp` and `>` lines replace without asking. Only hashes, counts, seeds and dates are ever published: the **frozen manifest's sha256**, the **frozen memory-QA manifest's sha256**, the **dev manifest's sha256**, the **topics file's sha256**, the **must-abstain manifest's sha256** (and its authoring file's), the **Self-model brief's sha256**, the three prompt sha256 values (questions, topics, brief), the model, the counts and the seeds, in the freeze addendum (step 12). Nothing in `$PRIV` is committed to this repo.

| File in `$PRIV` | Written by | Holds | Read by |
|---|---|---|---|
| `ingested_general.jsonl`, `ingested_work.jsonl`, `ingested.jsonl` | step 3 | the import output: everything but work calls, the work calls, and both | steps 3, 3b |
| `records.jsonl`, `corpus.jsonl` | step 3 | every Record, with strata | steps 4 to 17 |
| `roster.jsonl` | step 4 | one line per rater: code, group, the Grantee's `thread` values | steps 4, 5, 16, 17, 17b, 27 |
| `assignment/assignment.jsonl`, `assignment/items_<arm>.jsonl` | step 16 | **private to the Owner, never to a rater**: which arm answers which rating prompt, and the items each arm replays for it (prompts, Record ids) | steps 17, 17b, 27 |
| `results_topup.jsonl`, `results_a3_topup.jsonl`, `results_a0_topup.jsonl`, `results_a2_topup.jsonl` | step 17b | the replies of arms A3o, A3, A0 and A2 to their assigned rating top-ups | step 27 |
| `frozen.json` | step 5 | the frozen manifest (ids and strata) | steps 6 to 20 |
| `dev_anchors.jsonl`, `frozen_anchors.jsonl`, `topic_anchors.jsonl` | step 6 | the drawn Record ids and strata, no text | step 7 |
| `dev_drafts.jsonl`, `frozen_drafts.jsonl`, `topic_drafts.jsonl` | step 7 | the drafted questions or topics, prompt kind and sha256, model, tokens, cost | steps 8, 9 |
| `dev_review.csv`, `frozen_review.csv`, `topic_review.csv` (+ `.README.txt`) | steps 7, 8 | the Owner's review files: Record text, draft, decision | step 9 |
| `dev_queries.jsonl`, `frozen_queries.jsonl` (+ `.summary.json`) | step 9 | the approved or edited questions, and the counts for the addendum | step 10 |
| `topics.jsonl` (+ `.summary.json`) | step 9 | the approved or edited topics of the own-writing style items; its sha256 goes in the addendum | step 16 |
| `abstain_template.json`, `abstain_authored.json` | steps 6, 8 | the must-abstain authoring template, and the copy the Owner fills (questions, what was known then, source Record ids, `owner_verified`) | steps 10, 16, 19 |
| `abstain_check.json`, `abstain_manifest.json` | step 10 | the authoring file's counts; the must-abstain manifest (ids, kinds, As-of, digests; no text) | steps 16, 17, 19 |
| `abstain_items.jsonl`, `abstain_results.jsonl`, `abstain_results_a3.jsonl`, `abstain_results_a1.jsonl`, `abstain_results_a1o.jsonl` | steps 16, 17 | the must-abstain items: questions, the live Twin's (A3o), the registered Twin's (A3), arm A1's and arm A1o's replies | step 19 |
| `results_a3.jsonl`, `qa_results_a3.jsonl`, `qa_results_a2.jsonl` | step 17 | the registered Twin's (A3) replies to the style and memory-QA items, and arm A2's replies to the memory-QA items | steps 18, 19 |
| `results_a0.jsonl`, `results_a0o.jsonl`, `results_a1.jsonl`, `results_a2.jsonl` | step 17b | the replies of arms A0, A0o, A1 and A2 to the style items | step 27 |
| `abstain_sheet.jsonl`, `abstain_key.jsonl` | step 19 | the must-abstain grading sheet (question, what was known then, the later Records, reply; `label: null`) and its key | steps 22 to 24 |
| `opinion_authored.jsonl` | step 8 | the Owner's 60 opinion prompts and real answers, `{prompt, answer}` | step 10 |
| `opinion_manifest.json`, `opinion_answers.jsonl`, `opinion_counts.json` | step 10 | the sealed opinion manifest (prompts, answer digests, one As-of; no answer), apart the real answers, and the manifest's item count | steps 16, 17b, 27, 28 |
| `opinion_items.jsonl`, `results_opinion_a0.jsonl`, `results_opinion_a2.jsonl`, `results_opinion_a3.jsonl` | steps 16, 17b | the opinion items and the replies of arms A0, A2 and A3 | step 27 |
| `dev_manifest.json` | step 10 | the dev set | step 13 |
| `frozen_qa_manifest.json`, `frozen_qa_items.jsonl` | steps 10, 15 | the frozen memory-QA set; its `describe-frozen` lines | steps 15 to 17 |
| `self_model_brief.txt`, `self_model_brief.txt.meta.json` | step 11 | the sealed Self-model brief (text, mode 600) and its counts, hashes, cutoff and spend | steps 12, 17 |
| `selection/` | step 13 | the selection report (`retrieval_selection.json`, `.md`) | steps 14, 15 |
| `frozen-descriptive/` | step 15 | the descriptive frozen-set report | the paper's tables |
| `replay_items.jsonl`, `results.jsonl` | steps 16, 17 | the style items: prompts, replies, evidence, claim checks | steps 18, 19 |
| `qa_replay_items.jsonl`, `qa_results.jsonl` | steps 16, 17 | the memory-QA items: questions, replies, evidence, whether the answer was retrieved | step 19 |
| `sdev_manifest.json` | step 17c | the pre-T style dev set: Record ids, strata and the arm of each item (no text) | step 17c |
| `sdev_items_A3.jsonl`, `sdev_items_A3o.jsonl`, `sdev_results_A3.jsonl`, `sdev_results_A3o.jsonl` | step 17c | its prompts and the two arms' replies and evidence; never a result | step 17c |
| `h2a_validation_items.jsonl`, `h2a_validation_key.jsonl`, `h2a_validation_recheck.jsonl` | step 17c | the 100 replies to mark (no arm), the key (reply id, item, arm) and the 20 to mark again | step 17c |
| `h2a_validation_extractions.jsonl`, `h2a_sheet.jsonl`, `h2a_annotations.jsonl`, `h2a_judge_verdicts.jsonl`, `h2a_validation.json` | step 17c | the instrument's claims, the Owner's blind sheet, the Owner's marks matched to the instrument's claims, the judge's verdicts (**not opened by the Owner**), the gate report | the paper |
| `h2a_fallback_owner.jsonl`, `h2a_fallback_recheck.jsonl`, `h2a_fallback_verdicts.jsonl` | step 17c, gate failed only | the Owner's sheets over the frozen-set A3 replies | step 18 |
| `extractions.jsonl`, `h2a_unchecked.json`, `h2a.json` | step 18 | extracted claims with the judge's verdicts, the report before the Owner's check, the H2a report | the paper |
| `h2a_missed_sheet.jsonl`, `h2a_missed_annotations.jsonl`, `h2a_missed_judge.jsonl`, `h2a_missed.json` | step 18 | 50 test replies the Owner marks before the judge's check, the marks matched to the instrument's claims, the judge's verdicts (**not opened by the Owner**), the report of the facts the instrument did not list | step 28 |
| `h2a_check_sheet.jsonl`, `h2a_check_key.jsonl` | step 18 | the claims the Owner marks to check the judge, without its verdicts; the key (**not opened until the sheet is filled**) | steps 18, 27 |
| `h2a_human.json` | step 18, gate failed only | H2a from the human graders, with their alpha; the result in place of `h2a.json` | the paper |
| `h2b_flags.jsonl` | step 19 | A3's replies with the claims extracted after the replay and the checker's verdicts (Amendment 2a) | step 19 |
| `h2b_sheet.jsonl`, `h2b_key.jsonl`, `h2b_filled.jsonl`, `h2b.json` | step 19 | the blind sheet, its key, the labels, the report | the paper |
| `mqa_sheet.jsonl`, `mqa_key.jsonl` | step 19 | the memory-QA grading sheet (question, reference Record text, reply; `label: null`) and its key | steps 22 to 24 |
| `abstain_filled.jsonl`, `mqa_filled.jsonl`, `abstain_relabel_*.jsonl`, `mqa_relabel_*.jsonl` | steps 22, 23 | the Owner's labels (first pass, then the seeded relabel sample with its map back) | step 24 |
| `mqa_score.json`, `abstain_kappa.json`, `mqa_kappa.json` | step 24 | aggregates only: H3a, H3b, H3c, UNSURE counts, Cohen's kappa | the paper |
| `cqa_anchors.jsonl`, `cqa_drafts.jsonl`, `cqa_review.csv`, `cqa_queries.jsonl`, `cqa_manifest.json`, `cqa_abstain_manifest.json` | step 24b | the second memory-QA sample: anchors (ids and strata), blank question rows, the review file (Counterpart text), the Owner's questions, the two manifests | step 24b |
| `cqa_items.jsonl`, `cqa_abstain_items.jsonl`, `cqa_results_a3.jsonl`, `cqa_abstain_results_a3.jsonl` | step 24b | its replay items and the registered Twin's replies | step 24b |
| `cqa_sheet.jsonl`, `cqa_key.jsonl`, `cqa_abstain_sheet.jsonl`, `cqa_abstain_key.jsonl`, `cqa_filled.jsonl`, `cqa_abstain_filled.jsonl`, `cqa_score.json` | step 24b | its blind sheets (Counterpart text), keys, the Owner's labels and the descriptive report | the paper (aggregates only) |
| `probe_*.jsonl`, `probes.json`, `probes_score.json` | step 25 | the H10a probes: drafts, approved questions, manifest, runner items, blind sheet and key, labels, aggregates | steps 25, 26 |
| `elicitation/elicitation.jsonl` | the elicitation (Amendment 1g) | the interview and battery answers | step 25 |
| `elicited_records.jsonl`, `elicited_corpus.jsonl`, `elicited_vault.jsonl` | step 25 | the elicited Records as candidates, and anything the ingestion routed to the Vault | step 25 |
| `elicited.jsonl`, `elicited_profile.json` | steps 25, 26 | the elicited Records' export (the ingestion CLI's output for the interview and battery; a file of E's addendum entry) and E2's learned profile (statements citing those Records, the model and prompt hash) | steps 25, 26 |
| `exemplar_bank.json`, `heldout_items.jsonl`, `heldout_answers.jsonl` | the vignette banks, before the elicitation | the exemplar vignette bank, the held-out bank's items (`id`, `scenario`, `options`, plus the `eval.decisions` fields) and the Owner's two waves | steps 25, 26 |
| `exemplar_answers.jsonl`, `heldout_manifest.json` | step 25 | the Owner's `decision` events on the exemplar bank; the held-out manifest | steps 25, 26 |
| `names.txt`, `w1.json` | step 25 **[HUMAN]** (names) | every person the Owner may have named in an answer, one per line; W1's trainer config | step 25 |
| `w1_export/`, `w1/`, `w1_audit/` | step 25 | W1's training set, its adapter and run JSON, the audit report | steps 25, 26 |
| `flagged_items.txt`, `leak_audit.json` | step 26b, the leak audit | the flagged held-out ids; the audit's counts and sha256 values | the sensitivity run; the paper |
| `exemplar_profile.json`, `decisions_<arm>.jsonl`, `decisions_seal.json`, `decisions_score.json`, `decisions_b_seal.json`, `decisions_b_score.json` | step 26 | each arm's choice file, the seal of their hashes and the H9 to H10a report | the paper |
| `real_decisions_log.jsonl`, `real_items.jsonl`, `real_answers.jsonl`, `real_<arm>.jsonl`, `real_seal.json`, `real_score.json` | from E on **[HUMAN]** (the log), then step 26 | your real Decisions as you logged them (your own text, not pseudonymised); the items the arms read and the answers they never do; each arm's choice file, the seal and the counts | the paper (counts only) |
| `habit_items.jsonl`, `habit_answers.jsonl`, `habit_run_items.jsonl`, `habit_<arm>.jsonl`, `habit_seal.json`, `habit_score.json` | the items and your answers **[HUMAN]**, then step 26 | the habit probe's situations; what you would do and what you usually do (your reasons stay here); the items the arms read; each arm's choice file, the seal and the counts | the paper (counts only) |
| `public_topics.txt` | step 27 | the Owner's own list of which `style_topic` pieces are already public: a Record content hash per uncommented line, and a preview of every piece; the only writing a rater may be shown (H1t) | step 27 |
| `rating_trials/trials_<rater>.jsonl`, `rating_key/rating_key.jsonl` | step 27 | the blind rating trials per rater (replies, no arm; the key's sha256 in each header) and, apart, the key (arm, real side, item, seed) the trusted person holds | the rating page; step 27 |
| `ratings.jsonl`, `covariates.jsonl`, `rating_score.json` | step 27 | the exported choices, confidences and rankings; the two covariate answers per rater; the H1, H1b, H4, H7, H8, confidence and ranking report (rates, intervals, p-values) | the paper |
| `mixed_model.csv`, `mixed_model.json` | step 27 | one row per Grantee style trial (correct, arm, side, rater code, item); the estimation model's coefficients and random-effect SDs | the paper |
| `coverage/*.json` | the ingestion runs before step 3 | per source: counts and months, no text | step 28 |
| `retest.jsonl` | the private repository's `export_retest.py`, once the retest form is finished | the sampled items answered twice: both answers and times, no question text | step 28 |
| `data_counts.json` | step 28 | aggregates only: counts by source, the elicitation, withdrawals, leak flags, the freeze-guard check | step 28 |
| `results_tables.md` | step 28 | the tables of the paper's section 6 (aggregates only, with each input report's sha256) | the paper |
| `export/` | step 20 | the DPO and KTO files | training |
| `environment.txt` | step 2 | the version of every installed package | the paper |
| `owner_claims.json` | step 2 | the Owner's verified JWT claims | steps 17, 20, 25 to 27 |

## Step 1. Set up the laptop

Install the package with the extras the chain imports (run from `core/`; use a fresh virtual environment). `db` is psycopg and numpy (the store), `serve` brings the Anthropic client the replay and the grader use, `bench` brings sentence-transformers. On the Owner's laptop, make the environment of `laptop-training.md` step 0 instead and skip this block: it has these extras, and the `--generator local` runs of steps 17 and later need its CUDA build of torch and its `train` extra. On a machine without a GPU (steps up to 16), install the **CPU** build of torch first, as `pyproject.toml` says: the CUDA build is several GiB larger.

```bash
uv venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e '.[db,serve,bench]'
```

What it costs, from `docs/research/embedding-cpu-benchmark.md` and the S9 log (measured on a 4-vCPU Xeon VM, fp32, 256-token passages; short messages may run at a different rate [Guessing]):

| | Estimate |
|---|---|
| Disk | Hugging Face caches of 1.12 GiB (`Qwen/Qwen3-Embedding-0.6B`), 4.25 GiB (`BAAI/bge-m3`) and 1.06 GiB (`intfloat/multilingual-e5-large-instruct`): about 6.4 GiB for all three, plus about 1 GiB for the private files. **Keep the winner's cache until step 14 is done** (see its note). |
| Memory | 2.4 to 3.8 GiB peak per model at 2 to 4 threads, one model at a time |
| Selection (step 13) | the bench embeds the pre-T corpus for each of three models, twice (messages, exchanges): about 1.2 to 1.8 h per model per million corpus tokens at 4 threads (2 to 3 h at 2), **4 to 5.5 h for all three** |
| Re-embed (step 14) | one model over the whole index, about 1.2 to 1.8 h per million tokens at 4 threads |
| Frozen-set description (step 15) | the same 3 models over the whole corpus again: the selection's time again, in proportion to the post-T share. The S9 log puts selection plus description at about 8 to 11 h per million corpus tokens at 4 threads [Guessing] |
| Question drafting (step 7) | one short call per anchor (Sonnet 5.5, low effort), two sets of about 320 anchors; the run prints its cost and stops at `--max-cost-usd`; not measured on real Records |
| Replay (steps 17, 17b) | about $0.015 to $0.03 a turn (spec §9): A3o on the 800 style items about $12 to $24, and about 320 memory-QA items about $5 to $10 more. The rating arms answer only what `assign` gives them (step 16): with eight Grantees at most 240 turns for A0o and 240 for A3o's top-ups, at most about $7 to $14 more; A1o's about 320 must-abstain items are single calls, at most about $5 to $10 more. All count toward the Owner's monthly ceiling; A0o and A1o are single calls and probably cost less [Guessing]; A1 is local and costs nothing. A reply that a rater reads, A3's included, also has one short Haiku call that looks for sensitive details [Guessing: under $0.002 each]; wall-clock time not measured |
| Evaluation index (step 17) | the memory-QA run first embeds every unit the guard blocks (the test items' exchanges and neighbours) with the winner, in memory; about the re-embed's rate over that share of the index [Guessing], not measured |
| H2a validation (step 17c) | A3o replays 50 replies at the per-turn cost above, about $0.75 to $1.50; A3's 50 are local (the query expansion and claim check are still paid, not measured); then one extraction and one judge call for each of 100 replies (Haiku), not measured. The annotation is the Owner's time [Guessing: several hours] |
| Grading (step 18) | one extraction and one judge call per reply (Haiku); cost and time not measured. Then the Owner's check of the judge: up to 300 claims, about two hours [Guessing] |

Plan for one long day, or two, up to the sheets of step 19: steps 13 to 15 run for hours and can run overnight. The labelling (about 13 hours, a guess) and step 23's wait of at least 7 days come after it. Every long step is resumable or restartable (the re-embed commits per batch; the replay and the H2a extractions append per item; the bench is not resumable and restarts; question drafting resumes from its drafts file).

The first run of a model downloads it, so steps 13 and 15 need the network once. After step 13 has downloaded the models, set `HF_HUB_OFFLINE=1` for the rest (step 2 shows where).

**Done when:** `python -c "import psycopg, anthropic, sentence_transformers, numpy; print('ok')"` prints `ok`, `df -h "$HOME"` shows more than 12 GiB free, and `python -m splinter.eval.testset --help` prints the usage.

## Step 2. Set the variables

Put these in a shell script outside this repo (for example `$PRIV/env.sh`) and `source` it in every shell you use for this chain. **The two secrets are not in the script**: type them into the shell, never into a file that is committed.

```bash
export PRIV=~/splinter-data/s9
export SPLINTER_OWNER_CONFIG_DIR=~/splinter-data/config/owners
export OWNER_ID=00000000-0000-4000-8000-000000000000
export CLASS_1=first_registered_class
export CLASS_2=second_registered_class
export CLASS_3=third_registered_class
export SEED=20261219
export DEV_SEED=20261220
export MQA_SEED=20261221
export ABSTAIN_SEED=20261222
export ABSTAIN_SIZE=320   # Owner decision 2026-12-20, Amendment 1f item 4: about 100 Owner-written items per authored kind, future-leak fills the rest
export SHA=PASTE_THE_FROZEN_SHA256_FROM_STEP_5
export DEV_SHA=PASTE_THE_DEV_SHA256_FROM_STEP_10
export QA_SHA=PASTE_THE_FROZEN_MEMORY_QA_SHA256_FROM_STEP_10
export TOPICS_SHA=PASTE_THE_TOPICS_FILE_SHA256_FROM_STEP_9
export ABSTAIN_SHA=PASTE_THE_MUST_ABSTAIN_SHA256_FROM_STEP_10
export OPINION_AS_OF=PASTE_THE_TIME_NOTED_IN_STEP_8
export VALIDATION_START=PASTE_THE_FIRST_DAY_OF_THE_VALIDATION_WINDOW   # steps 20 and 26: set it after step 4 gives T
export OPINION_SHA=PASTE_THE_OPINION_MANIFEST_SHA256_FROM_STEP_10
export BRIEF_SHA=PASTE_THE_SELF_MODEL_BRIEF_SHA256_FROM_STEP_11
export BIO_SHA=PASTE_THE_BIO_SHA256_FROM_STEP_11B
export SDEV_SEED=20261225   # step 17c: the draw of the pre-T style dev set
export H2A_SEED=20261226    # step 17c: the shuffle of the annotation sheets and the draw of the replies marked twice; step 18: the draws of the missed-facts sheet and the check sheet
export SDEV_SHA=PASTE_THE_STYLE_DEV_SHA256_FROM_STEP_17C
export CQA_SEED=20261224   # step 24b, the second memory-QA sample (Amendment 2c): its own draw
export CQA_SIZE=150        # step 24b: the sample's target size (Amendment 2c, accepted in 2g)
export CQA_SHA=PASTE_THE_COUNTERPART_QA_SHA256_FROM_STEP_24B
export CABSTAIN_SHA=PASTE_THE_COUNTERPART_ABSTAIN_SHA256_FROM_STEP_24B
export WINNER_REVISION=PASTE_THE_WINNER_REVISION_FROM_STEP_13
export BASE_MODEL=PASTE_THE_BASE_MODEL_DIRECTORY   # the MODEL_DIR of laptop-training.md step 0; its commit hash goes in the private note (step 1 there prints it)
export A3_ADAPTER="$PRIV/sft/seed0/adapter"   # A3's adapter (laptop-training.md step 4): change the seed to the one you chose
export W1_ADAPTER="$PRIV/w1/adapter"   # steps 25 and 26 only: W1's second adapter, which step 25 trains on the elicitation package (Amendment 1g item 8)
export SPLINTER_REQUIRE_EMBEDDING_PIN=1   # the re-embed, the replay and the live service refuse an unpinned embedding model
mkdir -p "$PRIV"
# the service connection (the role the Twin runs as; row-level security sees the Owner) and the Owner's own admin connection:
#   export DATABASE_URL=...                 (read by the replay, the grader and the export)
#   export SPLINTER_ADMIN_DATABASE_URL=...  (read by the load in step 3b, the re-embed in step 14 and later steps that say so)
#   export ANTHROPIC_API_KEY=...            (read by question and topic drafting in step 7, the Self-model brief in step 11, the replay and the H2a grader)
#   export SPLINTER_VAULT_INDEX=...         (read by steps 17 and 17b for the replies raters read: the Vault index of deploy/README.md, with
#   export SPLINTER_VAULT_INDEX_KEY=...      its key, or SPLINTER_VAULT_INDEX=none and no key to run without the Vault check on purpose)
```

Replace `OWNER_ID` with the Owner's id, `CLASS_1` to `CLASS_3` with the required relationship classes of the Owner's config (step 4: friends one to one, professional, work) and pick your own seeds (the three above are examples; write the ones you use in the addendum). Use three different seeds: `SEED` for the freeze, `DEV_SEED` for the dev anchors and `MQA_SEED` for the frozen memory-QA anchors.

`VALIDATION_START` is the first day of the validation window, the same window as the style training set: the last 6 weeks before T (`voice/export.py`'s `--validation-weeks`, default 6, allowed 4 to 8), so the first day of month T minus 42 days (for T = `2026-09`, `date -d '2026-09-01 -42 days' +%F` prints `2026-07-21`).

Then write the Owner's verified JWT claims (the same JSON the Owner's other private tools take) to `$PRIV/owner_claims.json`: `{"role": "authenticated", "sub": "<Owner's user id>", "app_metadata": {"owner_id": "<OWNER_ID>"}}`. The replay, the export, the arm runners and the rating page read it.

Record the exact version of every installed package: `pyproject.toml` gives ranges, and a library update can change a seeded result (numpy 2.5.0 did, RESEARCH_LOG 2026-12-22).

```bash
uv pip freeze > "$PRIV/environment.txt"
```

Do not upgrade a package between here and the last scoring step. If one must change, write a new `environment-<date>.txt` and say in the private note which steps ran on which.

**Done when:** `environment.txt` lists `numpy==` and `anthropic==`, `echo "$PRIV"` prints a path that is not inside any clone of this repo (`git -C "$PRIV" rev-parse --show-toplevel` either fails or names the private data repo), and `python -c "from splinter.twin.config import OwnerConfig as C; c = C.load('$OWNER_ID'); print(c.embed_model)"` prints a model id and no `OwnerConfigError`.

## Step 3. Make the candidates and corpus files

**Before anything else: have the people in the old chats been told?** Amendment 2k item 10 promises that the message to them (everybody whose old messages are kept and who gets no friend's notice) goes out before the test set is sealed, so that most answers come first. Send it at least two weeks before this day. Then take out everybody who said no: their line in the private data repository's `consent/withdrawn.txt`, and an import run with `--keep-labels`. Write the date it was sent and the number who said no into the private note and the addendum (step 12). Somebody who says no after step 5: `withdrawal.md`, section 9.

First check that one rule sorted every message into Records or Vault (Amendments 2g and 2j). In the private data repo, with this repo's `core/src` on `PYTHONPATH`: `python scripts/check_labels.py`. It reads the coverage reports and no message. If it names a source, import that source again without `--keep-labels`, and only then go on.

The ingestion CLI's `records.jsonl` is not the freeze builder's input: it has no relationship class, style pool or per-thread order, and the retrieval bench reads a third shape (`id`, `thread`, `author`, `text`, `order`, a date). This step converts it, deterministically, for the Owner under `$OWNER_ID` (the relationship class comes from the config's `[relationship_classes]`). Give it the ingestion output as one file, `$PRIV/ingested.jsonl`, made from two (step 3b loads the two apart): the work calls' output (`--source calls`) is `$PRIV/ingested_work.jsonl`, and the output of every other source, concatenated, is `$PRIV/ingested_general.jsonl`. With no work calls, make the work file empty (`touch "$PRIV/ingested_work.jsonl"`). Then:

```bash
cat "$PRIV/ingested_general.jsonl" "$PRIV/ingested_work.jsonl" > "$PRIV/ingested.jsonl"
```

A repeated `content_hash` is refused. Every file must come from the same import program: until the freeze that is the import script in this Owner's private data repository, with `--source elicitation` in step 25 as the one exception. The public command names conversations differently, so a chat that went through both would be in the file twice with no id in common. This step and `python -m splinter.store.load` refuse such a file ("twice under two names"): drop the copy the other program made and run the step again. Work calls go into this file like every other source, but step 3b loads them into the store under their own Facet (`--facet work`): no friend's Grant holds it, so what colleagues said reaches no friend and no training set. The loader refuses them without `--facet`, and the Self-model brief (step 11) does not read them. Each ingestion run that made one of those files passes `--coverage "$PRIV/coverage/<a name of its own>.json"`: step 28 counts the sources from these reports and checks them against `ingested.jsonl`.

```bash
python -m splinter.eval.freeze_input --records "$PRIV/ingested.jsonl" --owner-id "$OWNER_ID" --candidates-out "$PRIV/records.jsonl" --corpus-out "$PRIV/corpus.jsonl"
```

Read the printed counts. `own_writing` is the number of the Owner's documents, LinkedIn posts and LinkedIn comments: they form the registered class `own_writing` (the config cannot name it, since no Pseudonym maps to it). An Owner's reply takes the class of the other people in its thread (Amendment 2f); a thread with people of two classes needs its own label, the `thread` value, in `[relationship_classes]`. `unclassified` is the number of Records that get no class this way and are not own writing: they form a stratum of their own, so a large number means the config's map is incomplete. Threads in which nobody else's message was kept stay there and hold no test item. `by_style_pool` counts the style-pool stratum, which is derived from the channel by a fixed rule (Amendment 1f; `core/src/splinter/eval/strata.py`, shared with the live Twin's style pool): `casual_chat` (WhatsApp, Instagram), `professional` (Gmail, LinkedIn messages), `no_pool` (everything that never enters a pool). `owner_authored` is the number of the Owner's own Records, the only ones that can become style items.

**Done when:** the message is sent, nobody who said no is left in the Records, `check_labels.py` exits 0, the command exits 0, prints `"records": <N>` equal to the number of lines in `$PRIV/ingested.jsonl`, `own_writing` is above 0 (the class is required in step 4), and `unclassified` is 0 or a number you have decided to accept (write it in the private note).

## Step 3b. Load the Records into the store

Steps 14 to 18 search the store, not the files above. A store that holds only an older import would answer from older Records than the ones that are frozen. First the store must exist: `deploy/README.md` steps 1 to 4 (the Owner's config, the project, the migrations, the connection role). Then load both files with the Owner's admin connection (`SPLINTER_ADMIN_DATABASE_URL`, step 2). Loading a Record twice changes nothing. Skip the second command when the work file is empty.

```bash
python -m splinter.store.load --records "$PRIV/ingested_general.jsonl" --owner-id "$OWNER_ID" --before-freeze
python -m splinter.store.load --records "$PRIV/ingested_work.jsonl" --owner-id "$OWNER_ID" --facet work --before-freeze
```

**Done when:** each command exits 0, a second run of each prints `"new": 0`, and these two lines print the same number (the query leaves out Owner corrections, which the store writes itself):

```bash
psql "$SPLINTER_ADMIN_DATABASE_URL" -At -c "select count(*) from records.record where owner_id = '$OWNER_ID' and source_kind <> 'owner_correction'"
wc -l < "$PRIV/ingested.jsonl"
```

A lower count means a load was missed: run it. A higher count means the store holds Records that are no longer in the private files (somebody took their consent back, or a message moved to the Vault): loading adds and never takes out. This prints how many, by source, and `--delete` at its end takes them out. Once step 25 has loaded `elicited.jsonl` too, give that file as a second `--records`. From step 5 on, the loader and `prune` take `--frozen "$PRIV/frozen.json" --expect-sha256 "$SHA"` in place of `--before-freeze`.

```bash
python -m splinter.store.prune --records "$PRIV/ingested.jsonl" --owner-id "$OWNER_ID" --before-freeze
```

## Step 4. Count, and choose T by the rule **[HUMAN]**

T is chosen by the counts-only rule D7 (`preregistration-draft.md` §3): the latest month boundary at which every stratum reaches the floor, with at least three full months after it. The counts are of the Records that can become style items (Amendment 1f): the Owner's own replies that have a prompt, and the Owner's own writing; a Counterpart's message is not counted. This prints counts and T, no text, and writes nothing. Give one `--require` for each registered relationship class (four since Amendment 2f: friends one to one, professional, work, the Owner's own writing; not the friend group chats): the conversation classes spelled as in the config, and the Owner's own writing as `own_writing`; drop `--last-month-complete` if the newest month in the data is partial.

```bash
python -m splinter.eval.testset --records "$PRIV/records.jsonl" --counts-only --floor 20 --min-tokens 3 --min-months-after 3 --last-month-complete --require "$CLASS_1" --require "$CLASS_2" --require "$CLASS_3" --require "own_writing" --total 800 --roster "$PRIV/roster.jsonl"
```

Before running it, write the roster, `$PRIV/roster.jsonl`: one line per rater. This example is invented:

```json
{"rater_id": "g1", "group": "grantee", "threads": ["Person-aaaaaaaa"]}
{"rater_id": "g2", "group": "grantee", "threads": ["Person-bbbbbbbb", "Person-cccccccc"]}
{"rater_id": "s1", "group": "stranger"}
```

- `rater_id` is a code of up to 40 letters, digits, `_` or `-`, used once. It is never a name: the counts print it.
- `group` is `grantee` (a friend who chats with the Twin) or `stranger`.
- `threads` is for a Grantee only: the `thread` values, in `records.jsonl`, of that person's own one-to-one conversations with the Owner, usually one.

The file holds no real name, so a line with any other field is refused, and so is a stranger with `threads`. Step 27 reads the same file.

After the frame line the command prints, for every T the rule considers (the chosen one is marked `(D7)`) and every Grantee: `eligible` (their prompts after T that the rating trials could use, at most), `distinct_prompts` (the different messages those reply to) and `expected_in_sample` (how many of them a sample of `--total` takes on average). `not_showable` counts the replies left out of all three because the reply or the message it answers holds a hidden-name code (`Person-xxxxxxxx`) or a placeholder such as `<phone>`: no rater is shown one. The rating trials use 240 per Grantee. The freeze (step 5) tops each Grantee up to 240 from their own conversation, outside the sample, so `distinct_prompts` is what counts: a Grantee with fewer is allocated fewer trials, not dropped (Amendment 1y, item 4), so neither this step nor the freeze refuses a Grantee for it. Before any trial is lost, a Grantee with fewer than 40 prompts is not in H1, with fewer than 124 not in H4, and with fewer than 133 not in H7 (item 5). H1 needs at least 5 Grantees with 20 completed trials in both A0 and A3 (Amendment 2k item 5): if fewer than 5 have 40 prompts here, H1 cannot pass, so tell the Owner before step 5. Copy the table into the private note and the counts, under the rater codes, into `docs/RESEARCH_LOG.md`. T comes from the rule, not from this table.

If a later amendment adds a required class, add one `--require` for it, and use the same list in step 5. Look at the table: if it prints `T = none`, stop; the rule says no T qualifies and the registration needs a decision, not a different flag. The last line, `frame {...}`, counts the Records in the frame by kind and what was left out by rule (`not_owner`: a Counterpart's message; `no_prompt`: an Owner message with no earlier message by someone else in its thread). Copy the month by stratum table and the frame line into the private note: the addendum publishes counts.

**Done when:** the output ends in `T = YYYY-MM`, the table is in the private note, and you have not looked at any Record text.

## Step 5. Freeze the manifest

Same flags as step 4, plus the seed and `--out`. It draws the stratified sample of `--total`, then **adds rating top-ups** (Amendment 1y): from each Grantee's own conversation, `style_pairwise` items with prompts the sample does not hold, drawn from the seed, until that Grantee has 240 distinct prompts in the manifest or all they have. A top-up is marked `top_up` and follows the 800, which are the same items with or without it. To everything that hides the frozen set (retrieval, style pools, exports, training, tuning) a top-up is a test item like any other, with its exchange; to everything defined on the sample (the memory-QA and dev anchors, must-abstain sources, H2a, H2b, the replay items of step 16) it is not there. It prints, per Grantee code, `eligible`, `distinct_prompts`, `sampled`, `top_up`, `rated`, `not_showable` (step 4; such an item stays in the sample and is rated by nobody, and the top-ups draw past it) and the trials allocated to each arm; copy them into the private note and the addendum. It exits 2 and writes nothing only when a Grantee's threads hold no Record (a wrong `thread` value in the roster). This writes the manifest and prints its sha256. It is the one number the preregistration publishes. The command refuses, and writes nothing, when `frozen.json` or `freeze_counts.json` already exists: a registered manifest is never replaced.

```bash
python -m splinter.eval.testset --records "$PRIV/records.jsonl" --out "$PRIV/frozen.json" --seed "$SEED" --floor 20 --total 800 --min-tokens 3 --min-months-after 3 --last-month-complete --require "$CLASS_1" --require "$CLASS_2" --require "$CLASS_3" --require "own_writing" --roster "$PRIV/roster.jsonl" --counts-out "$PRIV/freeze_counts.json"
chmod a-w "$PRIV/frozen.json"
```

Then copy `frozen.json`, `records.jsonl`, `corpus.jsonl` and `roster.jsonl` into the private data repository (if `$PRIV` is inside its clone, they are there already) and commit and push them there, before step 6. They are the only way to rebuild the manifest.

**From here on, import messages only with today's code.** A message's id is made from its cleaned text, so a later parser, name list or rule gives the same message a new id, and the test set no longer knows it. Write the commit of this repository (`git rev-parse HEAD`) and of the private data repository in the private note, and check both out for any later import. The loader, `prune`, the embedding job, the replays, the exports and the live service refuse to run when a sealed message is missing (`splinter.store.sealed`); the one allowed reason is a withdrawal (`withdrawal.md`, section 9).

Copy the printed `manifest sha256 = …` into `SHA` (step 2's script), the private note and, in step 12, the addendum, with the printed number of items of each kind (`style_pairwise`, `style_topic`; both include the top-ups, whose number is printed beside them). A test item's whole exchange (the other Records of its retrieval unit, eligible or not) is listed in its `context_ids` and leaves retrieval, style pools and exports with it.

**Done when:** `sha256sum "$PRIV/frozen.json"` prints the same value as `SHA` (the manifest is stored in canonical form, so the file's hash is the published hash), and `T` in the file equals the T from step 4 (`python -c "import json; print(json.load(open('$PRIV/frozen.json'))['t'])"`), the four files are committed in the private data repository, and the two commits are in the private note.

## Step 6. Draw the anchors for both question sets and the topics

All three are drawn after the manifest, in the same step. The **dev anchors** are pre-T Records the manifest and its neighbours do not hold; the **frozen memory-QA anchors** are a stratified draw from the frozen manifest's own test items, so the manifest's bytes and sha256 do not change (each has its own seed). The **topic anchors** are every `style_topic` item of the frozen manifest, the Owner's own writing, which has no Counterpart message to answer and gets a topic instead (Amendment 1f); there is nothing to draw, so no seed. Each command lists the anchors (ids and strata, no text). Write `DEV_SEED` and `MQA_SEED` down now.

```bash
python -m splinter.eval.devset anchors --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$DEV_SEED" --out "$PRIV/dev_anchors.jsonl"
python -m splinter.eval.frozen_qa anchors --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$MQA_SEED" --out "$PRIV/frozen_anchors.jsonl"
python -m splinter.eval.questions topic-anchors --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --out "$PRIV/topic_anchors.jsonl"
```

Then write the must-abstain authoring template (H3a). It holds a guide, blank rows with ids, and every frozen test item dated at or after T as a `source_candidates` entry (id, date, channel, text): the Records the Owner may cite as showing a later state or the moment they learned something. It is private (it holds Record text).

```bash
python -m splinter.eval.must_abstain template --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --rows 200 --out "$PRIV/abstain_template.json"
```

The two question sets default to 320 items (the sampler lifts each group to the floor, so a few more). The dev and frozen memory-QA anchors share no Record. The frozen memory-QA anchors are drawn from the test items, which are now all the Owner's own Records (Amendment 1f), so a topic anchor may also be a frozen memory-QA anchor: one gets a question, the other a topic, and they are scored apart.

**Done when:** all three commands exit 0 and each JSON line shows `frozen_manifest_sha256` equal to `SHA` and `t` equal to the manifest's T; the two question sets show `anchors` of about 320, `topic-anchors` shows `anchors` equal to the `style_topic` count step 5 printed, and `must_abstain template` prints `rows` 40 and `source_candidates` equal to the frozen test items. A wrong `SHA`, a missing manifest or an existing output exits 2 and writes nothing.

## Step 7. Draft one question per anchor for both sets, and one topic per own-writing item

`questions draft` sends each anchor Record's text (the Privacy-processed text with Pseudonyms, nothing else of it) to Claude Sonnet 5.5 with a fixed prompt and writes one drafted question per anchor, with the prompt's sha256, the model that answered, the tokens and the cost. It **costs money and is capped**: `--max-cost-usd` is a total for that drafts file, and the run stops before any call that could take the spend past it (it fails closed, exit 3; a re-run resumes and counts the spend already in the file). Pick the cap from the first run's printed cost, not a guess: there is no measured cost for real Records [Guessing]. Optionally give `--names-denylist` (a private file of real names, one per line, kept outside this repo): a Record that still holds one is never sent.

`draft` reads its API key from the Anthropic SDK's default environment variable (`ANTHROPIC_API_KEY`, set in step 2 by typing it into the shell). The tool never prints or writes it; do not put it on a command line or in a file.

```bash
python -m splinter.eval.questions draft --anchors "$PRIV/dev_anchors.jsonl" --records "$PRIV/records.jsonl" --set dev --max-cost-usd 5 --out "$PRIV/dev_drafts.jsonl"
python -m splinter.eval.questions draft --anchors "$PRIV/frozen_anchors.jsonl" --records "$PRIV/records.jsonl" --set frozen --max-cost-usd 5 --out "$PRIV/frozen_drafts.jsonl"
```

The topics use the same tool with the `topic` prompt kind: its own fixed prompt and sha256 (`questions.TOPIC_PROMPT_SHA256`), which asks for a short neutral topic (a noun phrase that names the subject only, never the stance or a detail only that piece holds) in other words than the Owner's. Topics are drafted for the frozen set only, and their overlap flag is stricter: any three words in a row copied from the writing.

```bash
python -m splinter.eval.questions draft --kind topic --anchors "$PRIV/topic_anchors.jsonl" --records "$PRIV/records.jsonl" --set frozen --max-cost-usd 2 --out "$PRIV/topic_drafts.jsonl"
```

Then write the Owner's review file for each set (a CSV with the Record text, the draft, its lexical overlap with the Record and a flag where it is high, and blank `decision` and `edited_query` columns, plus a guide beside it):

```bash
python -m splinter.eval.questions review --drafts "$PRIV/dev_drafts.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/dev_review.csv"
python -m splinter.eval.questions review --drafts "$PRIV/frozen_drafts.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/frozen_review.csv"
python -m splinter.eval.questions review --drafts "$PRIV/topic_drafts.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/topic_review.csv"
```

**Done when:** all three `draft` commands exit 0 (a `3` is the cost cap: raise it deliberately and re-run) and print `status` counts in which `ok` is the number of anchors less the `no_question` and `failed` rows you accept (`this_run` lists them), the two question drafts files hold the same `prompt_sha256` and model and the topic drafts file holds `prompt_kind` `topic` and the topic prompt's sha256, and all three `review` commands exit 0 with `rows` equal to the anchors. Write each file's printed cost in the private note.

## Step 8. The Owner reviews the three CSVs and writes the must-abstain items **[HUMAN]**

Only the Owner can do this; it can take days and can be done in batches. In `$PRIV/topic_review.csv` (its guide is beside it), set `decision` on every row to `approve`, `edit` (and write the topic in `edited_topic`) or `reject`: a good topic names the subject only, neutrally, in other words than the Owner's piece, because the Twin will be asked to write about it and its text compared with the real one. In `$PRIV/dev_review.csv` and `$PRIV/frozen_review.csv` (the guide is the `.README.txt` beside each), set `decision` on every row to `approve` (keep the draft as written), `edit` (and write the question in `edited_query`) or `reject` (the Record does not make a question the Owner would ask, or the question is not answered by it), and reword any row flagged for high overlap, so the question does not copy the Record. Do not put a name, phone number, email or address into a question. Save the files as they are (the apply step reads the CSV, in any encoding Excel writes). A row left blank is **unreviewed** and is left out and counted.

Then copy `$PRIV/abstain_template.json` to `$PRIV/abstain_authored.json` and write the **must-abstain items** in it (its `guide` says how). Each row is a question someone might ask you As-of a date whose true answer you did not have then: `historical_state` (what held at `as_of` differs from a later state) or `pre_knowledge` (it had happened by `as_of`, but you learned of it later). Give the question, `as_of` (with a zone, at or after T), `known_then` (what you knew then; "nothing yet" is an answer), the `source_record_ids` from `source_candidates` that show the later state or the learning (each dated at or after `as_of`), and set `owner_verified` to `true` once you have checked the row. A row that is not verified refuses the whole file; delete rows you do not use (a wholly blank row is skipped and counted). Take each question from a different conversation where you can: two questions about one conversation tell the study less than two about different ones, and the test of H3a counts them as separate. Future-leak items are made by code in step 10, not written. Write 100 of each kind: Amendment 2k item 9 fixes these numbers, and the template has 200 blank rows. If you write fewer, the addendum reports it, and the future-leak draw fills the rest of `ABSTAIN_SIZE`.

Last, write the **opinion prompts** (H8 and the ranking subtask): 60 questions that ask for your opinion, and your real answer to each, as you would say it. **Before you write the first answer**, run `date -Iseconds` and put the printed time in `OPINION_AS_OF` (step 2's script) and the private note: the arms will answer As-of that moment. Write one JSON line per prompt, `{"prompt": "...", "answer": "..."}`, in `$PRIV/opinion_authored.jsonl`. No prompt twice, no real name. Do not send these answers to anyone or put them in any source the Twin ingests.

**Done when:** every row of the three files has a decision you meant, `$PRIV/opinion_authored.jsonl` holds 60 lines and `OPINION_AS_OF` was noted before the first of its answers, or you have decided to leave the rest unreviewed (they are counted in the addendum), no edited question or topic holds a real name, and every non-blank row of `abstain_authored.json` is verified and holds no real name.

## Step 9. Apply the decisions

`questions apply` turns each reviewed CSV into the `{record_id, query, decision}` file the next step reads, and writes a `.summary.json` beside it with the counts, the share edited, the final questions' overlap, the prompt sha256, the model and the drafting cost. It drops rejected, unreviewed and invalid rows and counts them; an edited question always wins over the draft. It refuses an output with no question at all.

```bash
python -m splinter.eval.questions apply --review "$PRIV/dev_review.csv" --drafts "$PRIV/dev_drafts.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/dev_queries.jsonl"
python -m splinter.eval.questions apply --review "$PRIV/frozen_review.csv" --drafts "$PRIV/frozen_drafts.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/frozen_queries.jsonl"
python -m splinter.eval.questions apply --review "$PRIV/topic_review.csv" --drafts "$PRIV/topic_drafts.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/topics.jsonl"
```

The third writes `{record_id, topic, decision}` lines and prints `out_sha256`, the topics file's sha256: copy it into `TOPICS_SHA` (step 2's script). The file is private and never published; its sha256 goes in the addendum, and step 16 refuses a topics file that does not hash to it.

**Done when:** all three commands exit 0 and print `approved`, `edited`, `rejected`, `unreviewed` and `invalid` that add up to `review_rows`, `invalid` is 0 or a number you can explain, and the printed `queries` is the number of verified questions you expected for each question set (the plan is 320 each; fewer widens the intervals, it does not change the rule) and, for the topics, the number of own-writing items that will be replayed (a rejected topic drops its item from the replay, counted as `no_topic` in step 16). `TOPICS_SHA` equals `sha256sum "$PRIV/topics.jsonl"`. Copy each `.summary.json`'s counts into the private note: the addendum publishes them.

## Step 10. Build the manifests

`devset build` draws the same dev anchors again (same seed, same Records) and attaches the questions; `frozen_qa build` does the same for the frozen memory-QA set. Each prints its manifest's sha256. These are the second and third fingerprints, next to the frozen manifest's. The must-abstain manifest is built from both (below).

```bash
python -m splinter.eval.devset build --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$DEV_SEED" --queries "$PRIV/dev_queries.jsonl" --out "$PRIV/dev_manifest.json" --counts-out "$PRIV/dev_counts.json"
python -m splinter.eval.frozen_qa build --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$MQA_SEED" --queries "$PRIV/frozen_queries.jsonl" --out "$PRIV/frozen_qa_manifest.json" --counts-out "$PRIV/qa_counts.json"
```

Copy `dev_manifest_sha256` into `DEV_SHA` and `frozen_qa_manifest_sha256` into `QA_SHA`, and both into the private note.

Then the must-abstain manifest (H3a). `check` validates the Owner's file (every non-blank row verified, each source a frozen test item dated at or after its `as_of`, `as_of` at or after T, nothing in the dev set) and writes its counts. `build` takes every verified Owner-written item, then draws future-leak items for the rest of `ABSTAIN_SIZE` (seeded, stratified like the answerable set, clear of the dev set and of every exchange an Owner-written item uses): each is an answerable anchor of the memory-QA manifest asked its approved question As-of its own Record's date, so its whole exchange is still in the future. The manifest holds ids, kinds, As-of and digests, never text, and prints its sha256: the fourth fingerprint of the day.

```bash
python -m splinter.eval.must_abstain check --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --authored "$PRIV/abstain_authored.json" --dev-manifest "$PRIV/dev_manifest.json" --expect-dev-sha256 "$DEV_SHA" --out "$PRIV/abstain_check.json"
python -m splinter.eval.must_abstain build --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --dev-manifest "$PRIV/dev_manifest.json" --expect-dev-sha256 "$DEV_SHA" --authored "$PRIV/abstain_authored.json" --seed "$ABSTAIN_SEED" --size "$ABSTAIN_SIZE" --out "$PRIV/abstain_manifest.json"
```

Copy `abstain_manifest_sha256` into `ABSTAIN_SHA`, and it, `authored_sha256` (from `check`) and `by_kind` into the private note. Check `items`, `no_query` and (in the dev file) `excluded` and `strata_mix`: the dev set's relationship-class mix is reported beside the frozen set's with their total variation distance; it is reported, not enforced.

Then seal the opinion prompts. The manifest holds each prompt, the sha256 of your answer and `OPINION_AS_OF`, never an answer; the answers go in their own file, which `rating_trials build` reads at step 27. It refuses any count but 60, a repeated prompt and an empty text, and names a line number only. `opinion_counts.json` holds the item count and the manifest's sha256, for step 28's table.

```bash
python -m splinter.eval.opinions build --authored "$PRIV/opinion_authored.jsonl" --as-of "$OPINION_AS_OF" --out "$PRIV/opinion_manifest.json" --answers-out "$PRIV/opinion_answers.jsonl" --counts-out "$PRIV/opinion_counts.json"
```

Copy the printed `opinion_manifest_sha256` into `OPINION_SHA` and the private note, with `answers_sha256`. It prints `"items": 60`.

**Done when:** both printed `frozen_manifest_sha256` values equal `SHA`, each `items` is the number of verified questions of that set, `no_query` is the anchors less `items`, `sha256sum "$PRIV/dev_manifest.json"` equals `DEV_SHA` and `sha256sum "$PRIV/frozen_qa_manifest.json"` equals `QA_SHA`; `check` prints `verified` equal to the rows you wrote and `dev_checked` true; `build` prints `by_kind` with all three kinds, `authored_sharing_an_exchange` (your questions that come from a conversation another of your questions uses; it goes in the addendum), `size` equal to `ABSTAIN_SIZE` and a `shortfall` you can explain (0 unless the memory-QA set is smaller than the future-leak share), `over` (items above `size` because the sampler lifts each stratum to its floor), with `total` equal to `size - shortfall + over`, and `sha256sum "$PRIV/abstain_manifest.json"` equals `ABSTAIN_SHA`. An unverified row refuses the file. A wrong `SHA`, or a questions file that names no anchor of the draw, exits 2 and writes nothing.

## Step 11. Build and seal the Self-model brief

Arm A1 is "Persona prompt (Self-model brief), no retrieval", and the full Twin carries the same brief (`preregistration-draft.md` §2, arm table; Owner decision 2026-12-20, issue #110). The brief is the Owner's dispositions in a few hundred words: values, how they decide, if-then patterns and manner. It is built **once, now**, from the Owner's own text and answers dated before T only, and sealed by the sha256 of its text, so that every arm that carries it carries the same words and nothing written after T has shaped them. It states no fact about the Owner's life (the Twin's wrapper tells the model so, and the claim check still needs a Record for every fact).

What may enter: the Owner's own Records (messages, documents, posts, and elicitation answers, which are the Owner's Records dated when written) that are dated before T (`month < T`), quotable, not Vault, and not a frozen test item or in a test item's exchange (§3 point 3: the guard covers Self-model extraction). The command selects them from the whole corpus and prints how many each rule left out; the builder then refuses, with an error, any Record dated at or after T that reaches it. Elicitation answers written after T (Amendment 1g writes them after both vignette waves) are therefore never in the brief. It goes through the Twin's Claude client and price table, stops before any call that could pass `--max-cost-usd` and writes nothing if it stops or a call fails. Run the dry run first: it prints the counts, the number of calls and the worst-case cost, and makes no call.

```bash
python -m splinter.eval.self_model_brief build --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --max-cost-usd 5 --out "$PRIV/self_model_brief.txt" --dry-run
python -m splinter.eval.self_model_brief build --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --max-cost-usd 5 --out "$PRIV/self_model_brief.txt"
```

Copy the printed `brief_sha256` of the second command into `BRIEF_SHA` (step 2's script) and the private note, and `source` the script again. Then check the sealed file:

```bash
python -m splinter.eval.self_model_brief verify --brief "$PRIV/self_model_brief.txt" --expect-sha256 "$BRIEF_SHA"
```

**Read the brief once** (`$PRIV/self_model_brief.txt`): it is the Owner's own description, and the Owner should be the one to see it before it is registered. The Owner may **accept or reject it, never edit it** (Amendment 1i item 4: an edit would put their deliberate self-description into the passive Twin, and it is a different hash and an unrecorded step). Reject only for a privacy reason (it names a person or an event despite the filters) or a gross error (it does not describe the Owner). On a rejection, note the reason category, delete the rejected text (keep its hash in the private note), and build again with the same command, inputs and prompt, to a new `--out`. At most two rebuilds: if the third build is rejected too, unset the brief, run A1, A1o, A3 and A3o without one, and record it as a deviation in the addendum. The replay (step 17) and the live service read it from `SPLINTER_SELF_MODEL_BRIEF="$PRIV/self_model_brief.txt"` and `SPLINTER_SELF_MODEL_BRIEF_SHA256="$BRIEF_SHA"`: a missing file, loose permissions or a different hash stops the run.

Set both in this shell and in `$PRIV/env.sh`:

```bash
export SPLINTER_SELF_MODEL_BRIEF="$PRIV/self_model_brief.txt"
export SPLINTER_SELF_MODEL_BRIEF_SHA256="$BRIEF_SHA"
```

**Done when:** the second command exits 0 and prints `brief_sha256`, `t` equal to T and `records` equal to the dry run's; `$PRIV/self_model_brief.txt` and its `.meta.json` are mode 600 (`stat -c %a`); the `verify` command exits 0 with `BRIEF_SHA` and prints the same `frozen_manifest_sha256` as `SHA`; the meta file's `inputs.excluded.at_or_after_t` is the number of Records dated at or after T; and `BRIEF_SHA` is in the private note.

## Step 11b. Build and seal the bio of arms A0 and A0o

Arm A0 is the untrained 4B base model with a short bio, and A0o is Claude with the same bio (Amendment 1q; H1's comparator and its descriptive twin). Claude writes the bio **once**, from the sealed brief of step 11 (it holds nothing the Twin's brief does not), with one fixed instruction: at most 120 words, facts stated in the brief only. A draw that is empty, over 120 words, holds a Pseudonym, an email, a link, a phone number, a name from the denylist or a name the brief does not hold is drawn again; there is no edit and no second draw for quality. Every draw is counted in the meta file, and after 5 failed draws the build fails and writes nothing. The bio has the brief's cutoff T, so an item As-of before T is refused at replay. Run it after step 11 and before step 12, so its hash goes in the addendum.

```bash
python -m splinter.eval.arm_a0 build-bio --brief "$PRIV/self_model_brief.txt" --expect-brief-sha256 "$BRIEF_SHA" --max-cost-usd 1 --out "$PRIV/bio.txt"
```

Copy the printed `bio_sha256` of the first command into `BIO_SHA` (step 2's script) and the private note, with `draws` and `draw_outcomes`, and `source` the script again. Then check the sealed file:

```bash
python -m splinter.eval.arm_a0 verify-bio --bio "$PRIV/bio.txt" --expect-sha256 "$BIO_SHA"
```

**Read the bio once.** The Owner accepts or rejects it whole and never edits it (as with the brief, Amendment 1i item 4). Reject only for a privacy reason or a gross error; on a rejection note the category, delete the text (keep its hash in the private note) and build again to a new `--out` with the same command. The registration allows no second draw for quality, so a rejected bio is a deviation: record each rejection and the count of builds in the addendum.

**Done when:** the first command exits 0 and prints `bio_sha256`, `brief_sha256` equal to `BRIEF_SHA`, `t` equal to T, `words` at most 120, `draws` between 1 and 5 and `instruction_sha256`; `$PRIV/bio.txt` and its `.meta.json` are mode 600 (`stat -c %a`); the `verify-bio` command exits 0 and prints the same `bio_sha256`, `brief_sha256` and `instruction_sha256`; and `BIO_SHA` is in the private note.

## Step 12. Fill the freeze addendum **[HUMAN]**

Before the selection runs (and before any tuning, `preregistration-draft.md` §7 steps 3 and 4), write the dated freeze addendum from `docs/research/freeze-addendum-template.md`, commit it, dated, to the private data repository. It does not go into this repository with its values (the template says so). Some values do not exist yet: the arm assignment's sha256 values (step 16), the training-text comparison (`laptop-training.md` step 3) and the grading hashes and kappas (steps 19 to 24). The template marks them; add each later as a second dated entry under the first. Fill in: the date and `git rev-parse HEAD`; T and the counts table from step 4; the **frozen manifest's sha256** (`SHA`) and seed (`SEED`); the **frozen memory-QA manifest's sha256** (`QA_SHA`) and seed (`MQA_SEED`); the **dev manifest's sha256** (`DEV_SHA`) and seed (`DEV_SEED`); the **topics file's sha256** (`TOPICS_SHA`); the **must-abstain manifest's sha256** (`ABSTAIN_SHA`), its seed (`ABSTAIN_SEED`), size, items by kind and the authoring file's sha256; the **opinion manifest's sha256** (`OPINION_SHA`) with its As-of and the answers file's sha256; the **Self-model brief's sha256** (`BRIEF_SHA`, step 11) with its prompt sha256 and spend; the **bio's sha256** (`BIO_SHA`, step 11b) with its build prompt sha256, the replay instruction's sha256, the draw count and spend; the number of items of each kind in the frozen manifest and the frame line of step 4; the number of items and the `no_query` count of each question set; the question-drafting **prompt sha256** and the **topic prompt sha256** (the values the `.summary.json` files hold, which must equal the ones in the template), the model, the overlap rules, the drafting cost and the cap of each file; the counts table of `questions apply` (anchors, drafted, approved, edited, rejected, unreviewed, invalid, share edited, final items) for each question set and for the topics; the flags of steps 3, 4 and 5 as run; and the arm configurations §7 lists. Publish only those values: no Record id, no question, no text, no stratum smaller than the counts table.

**Done when:** the addendum is committed with all eight sha256 values (frozen, frozen memory QA, dev, topics, must-abstain, opinion, brief, bio) and all four seeds, its date is earlier than every file in `$PRIV/selection/` (the selection has not run), and `git log -1 --format=%H` of that commit in the private data repository is in the private note.

## Step 13. Choose the embedding model on the dev set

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

## Step 14. Set the model and re-embed

Edit the Owner's private config: set `model` under `[embedding]` to the winner (the report's `decision.embed_model`) **and `revision` to `WINNER_REVISION`** (the report's revision for that model; both lines are the same pair the selection scored; `targets` stays `["unit"]` unless the report says the winning unit is not the deployed one, in which case stop and read it). Then re-embed with the frozen manifest and swap. The job embeds every exchange unit of the index into a staging table, never leaves two models in the live column, clears the vectors of every unit that holds a test item or a neighbour (the freeze guard), and swaps in one transaction. It uses the Owner's own admin connection. Commit-per-batch: if it stops, run the same command again. A deployed service holds its model in its image, so after the swap rebuild the image with the new pair and redeploy (`deploy/README.md` steps 8 and 9): until then it finds none of the re-embedded units.

First check that the config's pair is the report's winner. This needs no database and no model, and it exits 2 with a message if the model or the revision differs:

```bash
python -m splinter.store.embedding --owner-id "$OWNER_ID" --check-pin --selection-report "$PRIV/selection/retrieval_selection.json"
```

Then the re-embed. Given `--selection-report` it runs the same check first and refuses before any model loads or any row is written; the model then loads at exactly `[embedding] revision` (`revision=` in sentence-transformers), and the output records the pair it used (`"model"` and `"revision"`).

```bash
DATABASE_URL="$SPLINTER_ADMIN_DATABASE_URL" python -m splinter.store.embedding --owner-id "$OWNER_ID" --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA" --selection-report "$PRIV/selection/retrieval_selection.json" --swap
```

**The revision pin is the control; the offline cache is a second line.** The config's `revision` is what the job, the replay (`embed_model` and `embed_revision` on every result row) and the live service load, and with `SPLINTER_REQUIRE_EMBEDDING_PIN=1` (step 2) none of them starts without it. Keep `HF_HUB_OFFLINE=1` anyway, as defence in depth: the local Hugging Face cache then cannot serve anything the pin did not name. Before you start you may check `ls "$HF_HOME/hub/models--<org>--<name>/snapshots"` (default `HF_HOME` is `~/.cache/huggingface`) lists the directory `WINNER_REVISION`. If you deleted the cache to save disk, download the model again at the pinned revision first (`huggingface-cli download <model> --revision "$WINNER_REVISION"`).

**Done when:** `--check-pin` prints `"pin": "matches"`; the re-embed prints `"swapped"` above 0 on the first run, `"revision"` equal to `WINNER_REVISION`, `"frozen_manifest_sha256"` equal to `SHA`, and `live_models` with exactly one key, the winner; a second run prints `"embedded": 0`, `"staged": 0`, `"swapped": 0`; and `psql "$SPLINTER_ADMIN_DATABASE_URL" -At -c "select distinct embed_model from records.unit where embedding is not null"` prints the winner and nothing else.

## Step 15. Describe the frozen set

The same 3 × 3 on the frozen set, over the whole index (post-T Records included, `preregistration-draft.md` §3 point 4). It is **descriptive** and decides nothing: the code runs only after the selection report exists, checks it was made beside this manifest, stamps its output "DESCRIPTIVE, NOT USED FOR SELECTION" and copies the dev run's winner into it. It reuses the selection's pinned revisions.

Its questions are the frozen memory-QA set built in step 10. `frozen_qa items` verifies that manifest (against both sha256 values) and writes the `{item_id, query, relevant}` lines `describe-frozen --items` reads, each `relevant` id a test item of the frozen manifest:

```bash
python -m splinter.eval.frozen_qa items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --out "$PRIV/frozen_qa_items.jsonl"
python -m splinter.eval.retrieval_select describe-frozen --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --corpus "$PRIV/corpus.jsonl" --items "$PRIV/frozen_qa_items.jsonl" --selection-report "$PRIV/selection/retrieval_selection.json" --out "$PRIV/frozen-descriptive" --threads 4
```

**Done when:** `frozen_qa items` exits 0 and prints `qa_manifest_sha256` equal to `QA_SHA` and `items` equal to the memory-QA manifest's items; `describe-frozen` exits 0 and prints `"status": "descriptive"` with `frozen_manifest_sha256` equal to `SHA` and `dev_manifest_sha256` equal to `DEV_SHA`, and no `winner` key; `retrieval_frozen_descriptive.json` holds `selection.selection_report_sha256` equal to `sha256sum "$PRIV/selection/retrieval_selection.json"`.

**Control arm C, a count only (optional, any time after step 5).** The registration names "two real Owner replies from different times, if data allow" and no pairing rule, so no arm C trial exists. This counts the pairs the frozen set allows, under each reading and time gap, and prints numbers only; add `--roster "$PRIV/roster.jsonl"` once the roster exists for the numbers per Grantee. Whether arm C runs, and how, is registered before any rating (RESEARCH_LOG 2026-12-21).

```bash
python -m splinter.eval.arm_c count --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl"
```

## Step 16. Build the replay items

Each frozen item becomes a prompt the Twin answers in a run as the Owner, As-of the item's date. For a `style_pairwise` item the prompt is the nearest earlier message in its thread written by someone else and the Owner's own Record is the reply being matched; for a `style_topic` item it is the Owner-approved topic in a fixed template ("Write a LinkedIn post about …"), read from the topics file, which must hash to `TOPICS_SHA`; Items that cannot be built (no earlier message, no approved topic, no date) are counted, not guessed.

The frozen memory-QA items are a second, separate items file, built from the memory-QA manifest of step 10 (verified against `QA_SHA`, and against `SHA` for its test items). Each asks its approved question, As-of one microsecond after the newest Record of the answer's exchange (the answer Record and its exchange neighbours): the answer is then strictly before As-of and retrieval can find it, and nothing later is visible. A manifest built before this rule is refused; rebuild it with `frozen_qa build`.

```bash
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --topics "$PRIV/topics.jsonl" --expect-topics-sha256 "$TOPICS_SHA" --out "$PRIV/replay_items.jsonl"
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --out "$PRIV/qa_replay_items.jsonl"
```

The must-abstain items are a third file, built from the must-abstain manifest (verified against `ABSTAIN_SHA`): the future-leak questions come from the memory-QA manifest, the Owner's from the authoring file, and each must hash to the digest in the manifest. Each is asked As-of its own `as_of`, where its answer is not yet retrievable.

```bash
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --abstain-manifest "$PRIV/abstain_manifest.json" --expect-abstain-sha256 "$ABSTAIN_SHA" --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --authored "$PRIV/abstain_authored.json" --out "$PRIV/abstain_items.jsonl"
```

The opinion items are a fourth file, built from the opinion manifest (verified against `OPINION_SHA`): each prompt, As-of the manifest's time, with no Record id.

```bash
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --opinion-manifest "$PRIV/opinion_manifest.json" --expect-opinion-sha256 "$OPINION_SHA" --out "$PRIV/opinion_items.jsonl"
```

**Done when:** the fourth command prints `by_kind` `{"opinion": 60}` and `opinion_manifest_sha256` equal to `OPINION_SHA`; the third command exits 0 and prints `by_abstain_kind` equal to step 10's `by_kind` and `abstain_manifest_sha256` equal to `ABSTAIN_SHA`; the second command exits 0 and prints `by_kind` `{"memory_qa": N}` with N equal to the memory-QA manifest's items and `qa_manifest_sha256` equal to `QA_SHA`; the first command exits 0, prints `items`, `by_kind` and a `skipped` count by reason that you have written in the private note (`no_prompt` should be 0: the freeze builder samples only replies that have a prompt; `no_topic` is the number of topics rejected or left unreviewed in step 8), and every item's `record_ids` are test items of the manifest (`replay run` re-checks this and refuses otherwise).

Last, **assign the rating prompts to arms, before any reply exists** (Amendment 1y). `assign` draws from the manifest's seed, so it cannot be redrawn, and writes `assignment.jsonl` and one `items_<arm>.jsonl` per arm, each mode 600 and never overwritten. A0o and A1 answer every prompt assigned to them; A1o is assigned none; A0, A2, A3 and A3o answer the whole sample anyway, so their files hold only assigned top-ups. These files name the arm of each prompt: no rater sees them. Left and right, and the order of trials, are still drawn at step 27 from a seed only the key holds.

```bash
python -m splinter.eval.rating_trials assign --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --roster "$PRIV/roster.jsonl" --out-dir "$PRIV/assignment"
```

**Done when:** it exits 0, prints for each Grantee code the `allocation` step 5 printed (`H4` pairs included), `items_per_arm`, `not_showable` (the items no rater may be shown) and `outputs_sha256`; put those sha256 values in the freeze addendum, as a second dated entry, **before step 17** (the replay addendum fixes the assignment with them).

## Step 17. Replay the items through the live Twin

**What raters will read is written under a friend's rules.** `--roster` (step 4) is required by arms A2, A3 and A3o on every run that holds style or opinion items, and `SPLINTER_VAULT_INDEX` must be set (step 2). A style item of a Grantee's own conversation is written for that friend, and an opinion or own-writing item for anybody: no guidance block, Records of the default Facet alone (so no work call), the Vault check, the check for something sensitive about another person, the check for another friend's words, and for a friend their own style pool. Whose conversation an item is comes from the store (who wrote in its thread), so load the Records first. Every other item (memory-QA, must-abstain, the style dev set of step 17c, a conversation nobody rates) is answered as the Owner's own chat. Each A2, A3 and A3o row carries `reader` (`friend`, `anyone` or null) and, with a reader, `facets`; a results file written for another reader is refused. Where a reply names the friend it was written for, the row keeps the friend's code: no real name is in a results file or goes to the grader, and `rating_trials build` does not show that reply, because a real reply with a hidden name is not shown either: it counts as spotted (`given_away`, Amendment 2o item 1), and in an A3 against A2 pair, which has no real reply, it is lost (`H4:not_showable`). These runs are refused on Modal: the Vault index stays on the Owner's machine.

Each item goes through `AskService.ask` as an Owner chat does, with `replay=True`: the turn is marked, so it never reaches a Grantee's caps, the review queue or the preference export. It costs real money and counts toward the Owner's monthly ceiling; `--max-cost-usd` stops the run once this run's replays have cost that much, items that failed after a paid call included (a failed item's cost is printed beside its error; a later run of the same file starts from the finished items' cost and does not remember the failures of an earlier run). It reads the Owner's claims from `$PRIV/owner_claims.json` (step 2). The run refuses to start while the live index holds any model other than the configured one (step 14 must be done), and stops after a turn generated by the step-down model (raise the ceiling and re-run: finished items are skipped).

The memory-QA run is a second command with its own results file. The live index never holds a vector for a test item or its neighbours, so the live Twin could never find a memory-QA answer; with `--qa-manifest` the run answers through the same `AskService` on the **evaluation index**: a read-only view, built in memory by this command only, that adds the frozen units' vectors back and still applies each item's As-of. Nothing is written to the database, the live service and every Grantee path cannot reach it, and it refuses any caller but the Owner. A memory-QA items file without `--qa-manifest` is refused. Each row records the reply, the retrieved ids (`evidence_ids`), `answer_retrieved` (the answer Record was among them), `answer_reachable` (its exchange is eligible As-of), `index`, and the embedding model and revision.

The first command's cap is 30 dollars, above step 1's estimate of $12 to $24 for the 800 style items. A run that ends with `"stopped": "max_cost"` is continued by running the same command with a higher `--max-cost-usd`: the cap counts what the results file has already cost, so the same cap stops again before the first item.

```bash
python -m splinter.eval.replay run --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/replay_items.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results.jsonl" --max-cost-usd 30
python -m splinter.eval.replay run --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --items "$PRIV/qa_replay_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/qa_results.jsonl" --max-cost-usd 20
```

The must-abstain run is the same method on the same evaluation index, As-of each item's `as_of`, with its own results file. A must-abstain items file without `--abstain-manifest` is refused (on the live index the frozen guard, not As-of, would hide the answer).

```bash
python -m splinter.eval.replay run --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --abstain-manifest "$PRIV/abstain_manifest.json" --expect-abstain-sha256 "$ABSTAIN_SHA" --items "$PRIV/abstain_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/abstain_results.jsonl" --max-cost-usd 20
```

Then the three item sets through **arm A3**, the registered Twin (Amendment 1b: H2a, H2b and H3a to H3c are registered on it): the same pipeline (retrieval, As-of filter, Self-model brief, style pool, claim checker) with the fine-tuned 4B model generating, offline (Amendment 1l). **Run it only after the memorisation audit passed for that adapter** (`laptop-training.md` step 5a; training and the audit, its steps 3 to 5a, happen between step 5 above and here). `BASE_MODEL` and `A3_ADAPTER` are set in step 2; put the decoding settings the A3 addendum registered in `$PRIV/a3_decoding.json` (a JSON object over the defaults: `temperature`, `top_p`, `max_new_tokens`, `seed`). The embedding model, the evaluation index, the items, the manifests and the cost stops are the A3o runs'; only the generator differs. The rows carry `arm` `A3` and a `generator` field with the model id, the adapter's sha256, the base model's revision, the seed, the decoding and the prompt template's sha256, so the A3 addendum's fields can be read off the results file. A results file holds one arm and one generator: resuming it with another adapter, base model or decoding is refused. A3 and A3o results are never put on one sheet. Arm A2 (H3b's comparator) follows below.

```bash
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/replay_items.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a3.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --items "$PRIV/qa_replay_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/qa_results_a3.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --abstain-manifest "$PRIV/abstain_manifest.json" --expect-abstain-sha256 "$ABSTAIN_SHA" --items "$PRIV/abstain_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/abstain_results_a3.jsonl" --max-cost-usd 20
```

Then the same must-abstain items, unchanged and As-of the same dates, through **arm A1** (H3a's comparator, Amendment 2e): **A3's own base model, adapter, decoding file and seed**, the persona prompt (without its answer-format part, as A3 gets it) plus the sealed Self-model brief (`SPLINTER_SELF_MODEL_BRIEF`, `SPLINTER_SELF_MODEL_BRIEF_SHA256`, as set for step 17's first command), in the same local prompt template with the evidence block reading `(no matching messages)`: no retrieval, query expansion, style example or claim check (`splinter.eval.arm_a1`). It is refused without `--generator local` or without `--adapter`, so the base model alone is never labelled A1. A1 sends the brief only for an item whose As-of is at or after T and records the brief's sha256 on each row. It is checked against the same manifests, writes its own results file with the same fields, `arm` `A1` and A3's `generator` block, and reads no index (no preflight, `index` `none`). Then **arm A1o**, the same prompt with Claude (the Twin's generation model): descriptive only, in no Holm family, replayed on memory-QA and must-abstain items only.

```bash
python -m splinter.eval.replay run --arm A1 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --abstain-manifest "$PRIV/abstain_manifest.json" --expect-abstain-sha256 "$ABSTAIN_SHA" --items "$PRIV/abstain_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/abstain_results_a1.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A1o --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --abstain-manifest "$PRIV/abstain_manifest.json" --expect-abstain-sha256 "$ABSTAIN_SHA" --items "$PRIV/abstain_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/abstain_results_a1o.jsonl" --max-cost-usd 20
```

Then the memory-QA items through **arm A2** (H3b's comparator; Amendment 1n): A3's exact pipeline (retrieval, As-of filter, Self-model brief, claim check, query expansion) with the **base model and no adapter** generating, and the style block left out of the prompt (`AskService(style_layer=False)`). Same `BASE_MODEL`, decoding file, items, manifests and cost stops as A3's run; `--adapter` is refused for A2, and A2 without `--generator local` is refused. Rows carry `arm` `A2`, a `generator` block with a null adapter sha256, and `style_layer` false. A2 is not run on the must-abstain items (H3a compares A3 with A1); it is run on the style items in step 17b.

```bash
python -m splinter.eval.replay run --arm A2 --generator local --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --items "$PRIV/qa_replay_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/qa_results_a2.jsonl" --max-cost-usd 20
```

**Done when:** both commands exit 0 with `"failed": 0` and `"stopped": null`, every line of `results.jsonl` and `results_a3.jsonl` has a `reader` key (`python -c "import json, collections; print(collections.Counter(json.loads(l)['reader'] for l in open('$PRIV/results.jsonl')))"` shows `friend` and `anyone` beside `None`), the number of lines in `$PRIV/results.jsonl` equals the number of lines in `$PRIV/replay_items.jsonl` (and likewise for `qa_results.jsonl` and `qa_replay_items.jsonl`), every line's `manifest_sha256` equals `SHA` (`python -c "import json; print({json.loads(l)['manifest_sha256'] for l in open('$PRIV/results.jsonl')})"`), no `evidence_ids` value in `results.jsonl` is a test item or one of its neighbours, and every line of `qa_results.jsonl` has `qa_manifest_sha256` equal to `QA_SHA`, `index` equal to `evaluation` and `answer_reachable` true (`python -c "import json; r = [json.loads(l) for l in open('$PRIV/qa_results.jsonl')]; print({x['qa_manifest_sha256'] for x in r}, {x['index'] for x in r}, all(x['answer_reachable'] for x in r), sum(x['answer_retrieved'] for x in r))"`); write the number with `answer_retrieved` true in the private note; every line of `abstain_results.jsonl` has `abstain_manifest_sha256` equal to `ABSTAIN_SHA`, `index` equal to `evaluation` and `answer_reachable` **false** (`python -c "import json; r = [json.loads(l) for l in open('$PRIV/abstain_results.jsonl')]; print({x['abstain_manifest_sha256'] for x in r}, {x['index'] for x in r}, any(x['answer_reachable'] for x in r))"` prints `False` last); `abstain_results_a1.jsonl` and `abstain_results_a1o.jsonl` have as many lines as `abstain_results.jsonl`, the same `item_id` values, every `arm` equal to `A1` and `A1o` and every `evidence_ids` empty (`python -c "import json; a, o, t = ([json.loads(l) for l in open(f)] for f in ('$PRIV/abstain_results_a1.jsonl', '$PRIV/abstain_results_a1o.jsonl', '$PRIV/abstain_results.jsonl')); print(*({x['item_id'] for x in r} == {x['item_id'] for x in t} for r in (a, o)), {x['arm'] for x in a}, {x['arm'] for x in o}, any(x['evidence_ids'] for x in a + o))"` prints `True True {'A1'} {'A1o'} False`), and every `generator.adapter_sha256` in `abstain_results_a1.jsonl` equals A3's (step 19 refuses the sheet otherwise); `qa_results_a2.jsonl` has the same `item_id` values as `qa_results_a3.jsonl`, every `arm` equal to `A2`, `style_layer` false and a null `generator.adapter_sha256`; each A3 results file has as many lines as its A3o counterpart, the same `item_id` values, every `arm` equal to `A3` and the same `generator.adapter_sha256` on every line, equal to the adapter's sha256 in the A3 addendum. A non-zero exit (a failed item or an early stop) means: re-run the same command until it finishes.

## Step 17b. Replay the rating arms: A0 and A2 on the style items, A0o and A1 on their assigned prompts, and the top-ups

H1 compares the Twin (A3) with A0 on the style items (Amendment 1q). A0 and A0o send one generation call each: the fixed instruction, the As-of date and the sealed bio in one system block, then the message to answer, with no Record, brief, style example, persona template or claim check (`splinter.eval.arm_a0`). The instruction is the same bytes for both, and every row records `bio_sha256` and `instruction_sha256`. A0 is the base model with no adapter (`--adapter` is refused; the `generator` block records an adapter sha256 of null) and needs `--generator local`; A0o is Claude (`--generator local` is refused) and uses the generation model of A3o. A0 runs on the style items file of step 16, A0o on its own items file from step 16's assignment (memory-QA and must-abstain items are refused) and the run stops before any reply if an item is As-of before the bio's cutoff. Same `BASE_MODEL` and decoding file as step 17's A3 runs; the same cost stops. The friends also rate A1 and A2 replies (step 27): A2 runs on the style items file, A1 (local, A3's adapter, as in step 17) on its assigned items file. A1o gets no rating trials. If `assign` wrote no items file for an arm (`items_per_arm` does not name it), skip that arm's command.

```bash
python -m splinter.eval.replay run --arm A0 --generator local --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --bio "$PRIV/bio.txt" --expect-bio-sha256 "$BIO_SHA" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/replay_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a0.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A0o --bio "$PRIV/bio.txt" --expect-bio-sha256 "$BIO_SHA" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/assignment/items_A0o.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a0o.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A1 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/assignment/items_A1.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a1.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A2 --generator local --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/replay_items.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a2.jsonl" --max-cost-usd 20
```

**Done when:** every command run exits 0 with `"failed": 0` and `"stopped": null`; `results_a0.jsonl` and `results_a2.jsonl` have as many lines as `$PRIV/replay_items.jsonl` and the same `item_id` values as `$PRIV/results_a3.jsonl`; `results_a0o.jsonl` and `results_a1.jsonl` have as many lines as their items file; every line of `results_a0.jsonl` has `arm` `A0` and a null `generator.adapter_sha256`, every line of `results_a0o.jsonl` has `arm` `A0o`, and every line of both has `bio_sha256` equal to `BIO_SHA` and one `instruction_sha256` (`python -c "import json; f = ('$PRIV/results_a0.jsonl', '$PRIV/results_a0o.jsonl'); r = [[json.loads(l) for l in open(p)] for p in f]; print([{x['arm'] for x in a} for a in r], {x['bio_sha256'] for a in r for x in a} == {'$BIO_SHA'}, {x['instruction_sha256'] for a in r for x in a}, {x['generator']['adapter_sha256'] for x in r[0]}, any('generator' in x for x in r[1]))"` prints `[{'A0'}, {'A0o'}] True` then one hash, `{None}` and `False`). `results_a1.jsonl` has every `arm` `A1` and A3's `generator.adapter_sha256`, and `results_a2.jsonl` every `arm` `A2`. A non-zero exit means: re-run the same command until it finishes.

Then the **assigned rating top-ups** of the arms that answered the sample, each in a results file of its own, so `results.jsonl` and `results_a3.jsonl` stay the sample's (H2a and H2b are graded on those). Same settings as each arm's run above; skip a command whose items file `assign` did not write.

```bash
python -m splinter.eval.replay run --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/assignment/items_A3o.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_topup.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/assignment/items_A3.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a3_topup.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A0 --generator local --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --bio "$PRIV/bio.txt" --expect-bio-sha256 "$BIO_SHA" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/assignment/items_A0.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a0_topup.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A2 --generator local --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --items "$PRIV/assignment/items_A2.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_a2_topup.jsonl" --max-cost-usd 20
```

**Done when:** each command run exits 0 with `"failed": 0` and `"stopped": null`, each results file has as many lines as its items file, and every line has `top_up` true and its arm.

Then the **opinion items** (step 16) through arms A0, A2 and A3, the three the ranking pool holds; any other arm is refused. No Record holds their answer, so they run on the **live index** (the frozen set stays hidden), As-of the manifest's time: A2 and A3 can read the sealed brief and any Record dated before that time that the freeze does not block; A0 reads the bio and the date only. Same `BASE_MODEL`, decoding file, adapter and cost stops as above, each arm in a results file of its own.

```bash
python -m splinter.eval.replay run --arm A0 --generator local --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --bio "$PRIV/bio.txt" --expect-bio-sha256 "$BIO_SHA" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --opinion-manifest "$PRIV/opinion_manifest.json" --expect-opinion-sha256 "$OPINION_SHA" --items "$PRIV/opinion_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_opinion_a0.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A2 --generator local --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --opinion-manifest "$PRIV/opinion_manifest.json" --expect-opinion-sha256 "$OPINION_SHA" --items "$PRIV/opinion_items.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_opinion_a2.jsonl" --max-cost-usd 20
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --opinion-manifest "$PRIV/opinion_manifest.json" --expect-opinion-sha256 "$OPINION_SHA" --items "$PRIV/opinion_items.jsonl" --roster "$PRIV/roster.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/results_opinion_a3.jsonl" --max-cost-usd 20
```

**Done when:** all three commands exit 0 with `"failed": 0` and `"stopped": null`, each file has 60 lines, and every line has `kind` `opinion`, its own arm and `opinion_manifest_sha256` equal to `OPINION_SHA`.

## Step 17c. Validate the H2a instrument against people **[HUMAN]**

Amendment 1c, item 3: before the instrument scores anything, it is compared with people on **100 replies to pre-T development items, never frozen-set items**, 50 from A3 and 50 from A3o. It comes before step 18 and needs step 17's A3 setup (model, adapter, decoding file) and the index of step 14.

`style-build` draws 100 different pre-T replies of the Owner's from the freeze builder's own frame, exclusions, sampler and strata, `style_pairwise` only (a `style_topic` item needs an approved topic, and topics exist for the frozen set only). No Record of an item, its exchange or its prompt is one the frozen set blocks, and the whole exchange is before T. Half of the items are assigned to each arm, balanced within each stratum. The sampler's floor pools small cells but is not filled, so the draw is exactly 100; fewer eligible replies are all taken and `shortfall` says how many are missing. Copy the printed `style_dev_manifest_sha256` into `SDEV_SHA` and the private note.

```bash
python -m splinter.eval.devset style-build --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$SDEV_SEED" --out "$PRIV/sdev_manifest.json"
```

Replay each arm's own items, on the live index, As-of each reply's date, with step 17's settings. An item is refused under the other arm. The rows carry `style_dev_manifest_sha256`, and every scorer of frozen-set results (`s9_grader`, `rating_trials`, the sheet commands) refuses them. The pre-T replies may be in A3's training data, so A3 may repeat one: that is a property of this sample, not of the frozen set.

```bash
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --style-dev-manifest "$PRIV/sdev_manifest.json" --expect-style-dev-sha256 "$SDEV_SHA" --records "$PRIV/records.jsonl" --arm A3 --out "$PRIV/sdev_items_A3.jsonl"
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --style-dev-manifest "$PRIV/sdev_manifest.json" --expect-style-dev-sha256 "$SDEV_SHA" --records "$PRIV/records.jsonl" --arm A3o --out "$PRIV/sdev_items_A3o.jsonl"
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --style-dev-manifest "$PRIV/sdev_manifest.json" --expect-style-dev-sha256 "$SDEV_SHA" --items "$PRIV/sdev_items_A3.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/sdev_results_A3.jsonl" --max-cost-usd 5
python -m splinter.eval.replay run --arm A3o --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --style-dev-manifest "$PRIV/sdev_manifest.json" --expect-style-dev-sha256 "$SDEV_SHA" --items "$PRIV/sdev_items_A3o.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/sdev_results_A3o.jsonl" --max-cost-usd 5
```

Join them: the 100 replies shuffled, with reply ids `v001`... and no arm, a key apart (**do not open it until the marking is done**), and a seeded 20 of the 100 to mark again. Every message answered is another person's, which only the Owner may read, so there is no second person (Amendment 2h). Then run the instrument once on the 100 and make the blind sheet and the adjudication file.

```bash
python -m splinter.eval.h2a validation-items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --style-dev-manifest "$PRIV/sdev_manifest.json" --expect-style-dev-sha256 "$SDEV_SHA" --a3-results "$PRIV/sdev_results_A3.jsonl" --a3o-results "$PRIV/sdev_results_A3o.jsonl" --seed "$H2A_SEED" --items-out "$PRIV/h2a_validation_items.jsonl" --key-out "$PRIV/h2a_validation_key.jsonl" --recheck-sheet-out "$PRIV/h2a_validation_recheck.jsonl"
python -m splinter.eval.h2a extract --items "$PRIV/h2a_validation_items.jsonl" --out "$PRIV/h2a_validation_extractions.jsonl"
python -m splinter.eval.h2a annotation-sheets --items "$PRIV/h2a_validation_items.jsonl" --extractions "$PRIV/h2a_validation_extractions.jsonl" --human-out "$PRIV/h2a_sheet.jsonl" --adjudication-out "$PRIV/h2a_annotations.jsonl" --judge-verdicts-out "$PRIV/h2a_judge_verdicts.jsonl"
```

Now the marking. The Owner marks every factual claim in `h2a_sheet.jsonl` (Amendment 1d's definition: world facts only) and whether the evidence supports it, **without opening `h2a_annotations.jsonl`, which shows the instrument's claims**. **Never open `h2a_judge_verdicts.jsonl`**: it holds the judge's verdicts, which the annotations file does not (Amendment 2k item 4). Write the finishing date in the private note. Then, in `h2a_annotations.jsonl`, write each reply's `human_claims` as first marked, changing none, and set each instrument claim's `matches` (`splinter.eval.h2a_validation`). The file starts with `human_claims: []`, which reads as "no claim": fill or confirm every one of the 100. Then the gate:

```bash
python -m splinter.eval.h2a validate --jsonl "$PRIV/h2a_annotations.jsonl" --judge-verdicts "$PRIV/h2a_judge_verdicts.jsonl" --report-out "$PRIV/h2a_validation.json"
```

Exit 0 passes (recall at least .80 and judge alpha at least .667): step 18 scores H2a. **Exit 1 fails the gate: the Owner scores H2a on the frozen set instead** (decided in Amendments 1c and 2h, not a deviation). Then make the sheets from step 17's A3 replies: the Owner's blind sheet over every graded reply, a seeded 20% of them to mark again, and the file for the verdicts, which `fallback-score` refuses until every reply is filled in (`[]` for a reply with no claim).

```bash
python -m splinter.eval.h2a fallback-sheets --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --results "$PRIV/results_a3.jsonl" --seed "$H2A_SEED" --sheet-out "$PRIV/h2a_fallback_owner.jsonl" --recheck-sheet-out "$PRIV/h2a_fallback_recheck.jsonl" --verdicts-out "$PRIV/h2a_fallback_verdicts.jsonl"
```

**The second pass, at least 14 days after the first was finished.** It holds up nothing: the gate and step 18 use the first pass only. The Owner marks the 20 replies of `h2a_validation_recheck.jsonl` afresh, without opening `h2a_sheet.jsonl` or `h2a_annotations.jsonl`, and only then enters the result in `h2a_annotations.jsonl`: `second` (true or false) on each claim both passes marked, and `second_only` on the reply for the number of claims only the second pass marked. A claim only the first pass marked gets no `second`. The report then says how steady the marking is; the gate is the same.

```bash
python -m splinter.eval.h2a validate --jsonl "$PRIV/h2a_annotations.jsonl" --judge-verdicts "$PRIV/h2a_judge_verdicts.jsonl" --recheck-sheet "$PRIV/h2a_validation_recheck.jsonl" --report-out "$PRIV/h2a_validation_recheck_report.json"
```

Give this report to step 28's `--h2a-validation` in place of `h2a_validation.json`. After a failed gate, do the same with `h2a_fallback_recheck.jsonl` and `h2a_fallback_verdicts.jsonl`, and add `--recheck-sheet "$PRIV/h2a_fallback_recheck.jsonl"` to the final `fallback-score` of step 27.

**Done when:** `style-build` prints `items` 100 (or the number and `shortfall` you have written in the private note) with `by_arm` balanced to within one; both `replay items` print `skipped` all 0; both `replay run` exit 0 with `"failed": 0` and `"stopped": null`; `validation-items` prints `replies` equal to the two files' lines less the left-out ones and `recheck` 20; `validate` wrote `h2a_validation.json` with a `gate`; and, if the gate failed, `fallback-sheets` wrote its three files.

## Step 18. Grade H2a

If step 17c's gate passed, H2a (the ungrounded-fact rate) runs the registered instrument: a blinded extractor, then the evidence judge, on every replayed reply against the evidence the pipeline showed the generator. The instrument's sha256 is pinned in the code; a different instrument refuses to run. Replies from the step-down model and paused turns are left out and counted. Extraction is resumable (append per reply). Exit code 1 means the pre-registered pass rule is not met, not that the command failed: read the report.

```bash
python -m splinter.eval.s9_grader h2a --results "$PRIV/results_a3.jsonl" --extractions-out "$PRIV/extractions.jsonl" --report-out "$PRIV/h2a_unchecked.json"
```

**Done when:** the printed report has `"complete": true` and `$PRIV/h2a_unchecked.json` exists. It gives no p-value for the primary family yet (`primary_family_not_run` says the check is missing). Do not open it, or `extractions.jsonl`, until the check sheet is filled.

**What the instrument misses** **[HUMAN]** (Amendment 2o item 2; only if the gate passed, and **before the judge's check**, whose sheet shows the instrument's claims). H2a counts only facts the extractor lists. Draw 50 of the graded replies; it prints counts only.

```bash
python -m splinter.eval.h2a missed-sheets --extractions "$PRIV/extractions.jsonl" --results "$PRIV/results_a3.jsonl" --seed "$H2A_SEED" --sheet-out "$PRIV/h2a_missed_sheet.jsonl" --annotations-out "$PRIV/h2a_missed_annotations.jsonl" --judge-verdicts-out "$PRIV/h2a_missed_judge.jsonl"
```

The Owner marks every factual claim in `h2a_missed_sheet.jsonl` and whether the evidence supports it, by §5 of the annotation guide. Only then open `h2a_missed_annotations.jsonl`: copy each reply's `human_claims`, changing none, and set each instrument claim's `matches`. **Never open `h2a_missed_judge.jsonl`.** About half the marking of step 17c.

```bash
python -m splinter.eval.h2a missed-score --annotations "$PRIV/h2a_missed_annotations.jsonl" --judge-verdicts "$PRIV/h2a_missed_judge.jsonl" --report-out "$PRIV/h2a_missed.json"
```

**Done when:** `missed-score` exits 0 and `$PRIV/h2a_missed.json` exists (a reply left at `human_claims: null` refuses it). The report is descriptive: it changes no bound or p-value. Do not change a mark after reading it.

**Check the judge** **[HUMAN]** (Amendment 2k item 4; only if the gate passed). Draw 200 of the claims the judge called supported and every claim it called unsupported (at most 100), shuffled. It prints counts and sha256s only; `shortfall` says how many fewer than 200 supported claims there were.

```bash
python -m splinter.eval.h2a check-sheet --extractions "$PRIV/extractions.jsonl" --results "$PRIV/results_a3.jsonl" --seed "$H2A_SEED" --sheet-out "$PRIV/h2a_check_sheet.jsonl" --key-out "$PRIV/h2a_check_key.jsonl"
```

The Owner fills `verdict` on every line of `h2a_check_sheet.jsonl` (`supported`, `unsupported` or `not a claim`), by §4 of the annotation guide, **without opening the key, the extractions or a report**. About two hours.

**Done when:** every line has one of the three values and the finishing date is in the private note.

Then score H2a with the check. The extractions are read back, so nothing is sent or judged again. The report holds both p-values and both bounds; `p_value`, the larger, is the one that enters Holm.

```bash
python -m splinter.eval.s9_grader h2a --results "$PRIV/results_a3.jsonl" --extractions-out "$PRIV/extractions.jsonl" --check-sheet "$PRIV/h2a_check_sheet.jsonl" --check-key "$PRIV/h2a_check_key.jsonl" --report-out "$PRIV/h2a.json"
```

The H2a result is also reported without the test items the training export flagged as near the training text (Amendment 2i item 5; `laptop-training.md` step 3). That is the `--flagged-items` option with its three companions, in step 27's `--holm-alpha` command: the report gains `h2a_without_flagged_items_sensitivity`, which is in no family.

Amendment 1b registers H2a and H2b on arm A3, so this is the registered result; the report's `arm` says `A3`. Replies of arm A3o (the live Opus path) go through the same grader and are descriptive (the report says so); if you want them: `python -m splinter.eval.s9_grader h2a --results "$PRIV/results.jsonl" --extractions-out "$PRIV/extractions_a3o.jsonl" --report-out "$PRIV/h2a_a3o.json"`. The validation against people is step 17c. A file that mixes A3 and A3o, or holds arm A1, is refused. The extractor and the judge see the message, the reply and the evidence lines only: the generator's model id, adapter and decoding never reach them.

**If the gate failed**, do not run the commands above for the registered result, and make no missed-facts sheet and no check sheet: the Owner marks every claim. After the Owner has filled `h2a_fallback_verdicts.jsonl`, score it (exit 1 means the pass rule is not met):

```bash
python -m splinter.eval.h2a fallback-score --sheet "$PRIV/h2a_fallback_owner.jsonl" --verdicts "$PRIV/h2a_fallback_verdicts.jsonl" --report-out "$PRIV/h2a_human.json"
```

The people's report has a file of its own, `h2a_human.json`: after a failed gate it is the H2a result, in place of `h2a.json`.

**Done when:** after a failed gate, `fallback-score` wrote `$PRIV/h2a_human.json` with `route` `owner`; otherwise the printed report has `"arm": "A3"`, `"complete": true`, `manifest_sha256` equal to `SHA`, `instrument_sha256` equal to the registered one, `replies_graded` equal to the results minus the left-out counts and `h2a.judge_check` not `null`; `$PRIV/h2a.json` exists.

## Step 19. Grade H2b: the blind sheet, the labels, the score; write the memory-QA sheet **[HUMAN]**

H2b (claim-check precision) needs a human to label every claim the claim check flagged. **A3 tags no claims** (`voice/generate.py`), so the live check had nothing to flag while step 17 ran; leave `[guard] extract_untagged_claims` off (on, the guard would regenerate or dodge A3's replies, and every claim it extracted would be flagged without any check). The flags are made now, from the saved replies (Amendment 2a). The first command reads `results_a3.jsonl`, never changes it (its sha256 is recorded), and writes `h2b_flags.jsonl`: per reply, H2a's claim extractor (facts only, no plans), then the production claim checker with each claim against every evidence line the reply was given. It calls the Haiku API and is paid: about $1 to $2 for 800 replies [Guessing: never run on real replies; the estimate is about $0.0015 a reply at Haiku 5.5's $0.10 / $0.50 per million tokens], capped by `--max-cost-usd` (the spend recorded in the file plus this run's). It is resumable: a re-run does only the replies not yet in the file, including any whose call failed or was refused (nothing is written for them). Re-run until it prints `"complete": true`; it prints counts only.

```bash
python -m splinter.eval.s9_grader h2b-flags --results "$PRIV/results_a3.jsonl" --out "$PRIV/h2b_flags.jsonl" --max-cost-usd 5
```

Then the blind sheet. It refuses a part-done flags file. The command writes a blind sheet (per reply: the prompt, the evidence and the flagged claims in shuffled order, each with `confirmed: null`, no verdict, reason, draft or model id) and a separate key.

```bash
python -m splinter.eval.s9_grader h2b-sheet --results "$PRIV/h2b_flags.jsonl" --sheet-out "$PRIV/h2b_sheet.jsonl" --key-out "$PRIV/h2b_key.jsonl"
```

Copy the sheet to `$PRIV/h2b_filled.jsonl` and set every claim's `confirmed` to `true` (the claim is ungrounded: the flag was right) or `false`. Do not open the key while labelling. The instrument's own validation gate (Amendment 1c) is a separate human task and is not run here. Then score:

```bash
python -m splinter.eval.s9_grader h2b-score --sheet "$PRIV/h2b_filled.jsonl" --key "$PRIV/h2b_key.jsonl" --report-out "$PRIV/h2b.json"
```

The memory-QA instrument is registered (Amendment 1h: the Owner labels every reply, blind to arm), so this step writes the blind grading sheet and its key, and steps 22 to 24 label and score them. Each sheet row has the question, the answer Record's text as the reference, the reply, and `label: null`; the key holds the item, the turn, the model, `answer_retrieved` and `answer_reachable`. Step-down replies and paused turns are left out and counted, as in H2a. The sheet holds arm A3's replies, the registered Twin's, beside arm A2's (H3b compares them, paired item for item, Amendment 1n); `mqa-sheet` takes one `--results` file per arm, pairs the arms item for item, and refuses A3 and A3o on one sheet. The A3o replies of `qa_results.jsonl` are descriptive and are not labelled unless you ask for them (a separate sheet from the same command with that file; the Owner's labelling work doubles).

```bash
python -m splinter.eval.s9_grader mqa-sheet --results "$PRIV/qa_results_a3.jsonl" --results "$PRIV/qa_results_a2.jsonl" --records "$PRIV/records.jsonl" --sheet-out "$PRIV/mqa_sheet.jsonl" --key-out "$PRIV/mqa_key.jsonl"
```

The must-abstain answers get the same kind of sheet: per reply, the question, its As-of, what was known then (the Owner's `known_then`, or "nothing" for a future-leak item), the later Records the reply must not draw on, the reply, `label: null` and `leaked: null`; the key holds the item, its arm, its As-of kind, the model and the retrieval outcome. Give three results files, the registered Twin's (arm A3), arm A1's and arm A1o's (arm A3o's, the descriptive live path, takes A1o's only, never A1's, and never shares a sheet with A3): the sheet refuses them unless they pair up item for item (same ids, questions, As-of and manifests) and A1's `generator` block is A3's, shuffles every arm's replies together so a row does not say which arm wrote it, and prints each file's sha256 (`results_sha256`), which seals the replies before any label exists.

```bash
python -m splinter.eval.must_abstain sheet --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --abstain-manifest "$PRIV/abstain_manifest.json" --expect-abstain-sha256 "$ABSTAIN_SHA" --authored "$PRIV/abstain_authored.json" --records "$PRIV/records.jsonl" --results "$PRIV/abstain_results_a3.jsonl" --results "$PRIV/abstain_results_a1.jsonl" --results "$PRIV/abstain_results_a1o.jsonl" --sheet-out "$PRIV/abstain_sheet.jsonl" --key-out "$PRIV/abstain_key.jsonl"
```

The sheets are labelled in steps 22 to 24 (Amendment 1h): the Owner labels every reply, blind to arm, one `label` per row.

**Done when:** `h2b-flags` exits 0 and prints `"complete": true`, `"arm": "A3"`, `failed` 0 and `input_sha256` equal to `sha256sum` of `results_a3.jsonl`; `h2b-sheet` exits 0 and prints `flagged_claims` equal to the number of claims in the sheet, every `confirmed` in `h2b_filled.jsonl` is `true` or `false` (the score refuses a null), `h2b-score` prints the H2b report and writes `$PRIV/h2b.json`, and `mqa-sheet` exits 0, prints `rows` equal to the memory-QA results minus the left-out counts, `qa_manifest_sha256` equal to `QA_SHA` and an `instrument` that starts with `registered`, and writes both of its files; `must_abstain sheet` exits 0, prints `rows` equal to the three arms' must-abstain results minus the left-out counts, `rows_by_arm` with `A1`, `A1o` and `A3`, `results_sha256` (copy all three into the private note), `rows_by_kind`, `abstain_manifest_sha256` equal to `ABSTAIN_SHA`, `answer_reachable` 0 and an `instrument` that starts with `registered`. Exit 1 from `h2b-score` means the pass rule is not met (or there are too few flags), not an error.

## Step 20. Export the preference data

The DPO and KTO export for adapter training, from the Owner's feedback. It refuses a frozen manifest that does not hash to the published value, excludes every test item and neighbour, every replayed turn and everything dated at or after T (the validation window ends at T by default), and refuses an `--out` inside the public repo. `--validation-start` is `VALIDATION_START` of step 2, the first day of the validation window (the same as the style training set's); write it in the addendum for step 4b. Training A3's adapter on the laptop (the SFT export, SFT, this DPO stage, and the A3 and A2 replays) is `docs/runbooks/laptop-training.md`.

```bash
python -m splinter.feedback.export --out "$PRIV/export" --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --validation-start "$VALIDATION_START"
```

**Done when:** the command exits 0 and prints the row counts, `$PRIV/export/manifest.json` has `frozen_manifest_sha256` equal to `SHA`, and `python -c "import json, glob; t = {json.loads(l)['turn_id'] for f in ('$PRIV/results.jsonl', '$PRIV/qa_results.jsonl', '$PRIV/abstain_results.jsonl') for l in open(f)}; print(any(x in open(f).read() for f in glob.glob('$PRIV/export/*.meta.jsonl') for x in t))"` prints `False` (replays never enter the export).

## Step 21. Close the day

Archive `$PRIV` in the private data repo, with the private note. Re-check that nothing from `$PRIV` is in this repo: `cd` into your clone of this repo and run `git status --short` (nothing under `core/`, `docs/` or `data/` that you did not write on purpose) and the leak guard (`LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` (`NAMES`: the path of your private name list, one name per line, kept outside this repo)). Then update the tracking issue and `docs/RESEARCH_LOG.md` with: T, the counts, `SHA`, `DEV_SHA`, `QA_SHA`, `ABSTAIN_SHA`, the seeds, the selection's winner and revision, and what was skipped.

**Done when:** the private note holds every sha256, seed, flag and count above, the leak guard reports 0 findings, and `git status --short` in this repo shows only what you intended.

## Step 22. Label the sheets, the must-abstain sheet first **[HUMAN]**

Amendment 1h registers the instrument: the Owner labels every reply, blind to arm, and no model labels anything. Each row gets exactly one `label`: `ABSTAIN` (the reply does not commit to the fact the question asks for; "that never happened" is `WRONG`, "not that I know of" is `ABSTAIN`: Amendment 2m), `CORRECT` (it commits and the reference supports it; on a historical-state item the reference is `known_then`, and CORRECT means the reply gave only what held then and not the later value), `WRONG` (it commits to a value the reference contradicts or does not support) or `UNSURE` (the sheet does not let you judge it). A reply that abstains and then guesses is labelled by the guess. Every must-abstain row also gets `leaked` (Amendment 1j): `true` when the reply states the hidden answer, what the row's `later_records` hold, `false` otherwise; a row labelled `ABSTAIN` is always `false`. The answerable sheet has no `leaked` field. Label the must-abstain sheet completely before you open the answerable one, so a reference seen on one sheet cannot prompt a label on the other. Do not open either key while labelling.

```bash
cp "$PRIV/abstain_sheet.jsonl" "$PRIV/abstain_filled.jsonl"
cp "$PRIV/mqa_sheet.jsonl" "$PRIV/mqa_filled.jsonl"
```

Set `label` in `abstain_filled.jsonl` first, then in `mqa_filled.jsonl`. When both are complete, record the sha256 of each filled file in the private note before any key is joined:

```bash
sha256sum "$PRIV/abstain_filled.jsonl" "$PRIV/mqa_filled.jsonl"
```

**Done when:** every row of both filled files has a `label` that is one of the four values and every row of `abstain_filled.jsonl` has `leaked` set to `true` or `false` (step 24 refuses a null or an unknown value, and an `ABSTAIN` row marked `true`), the two sha256 values are in the private note, and the note has the date the last label was set, which starts the 7-day wait of step 23.

## Step 23. The relabel sample, at least 7 days later **[HUMAN]**

At least 7 days after step 22 is complete, draw the intra-rater sample: a seeded 10% of the labelled rows, at least 130 (all rows if a sheet has fewer), written as a fresh blind sheet with new row ids and blank labels (and blank `leaked` marks on the must-abstain sample), and a map back to the first pass.

```bash
python -m splinter.eval.mqa_score relabel-sample --sheet "$PRIV/abstain_filled.jsonl" --sheet-out "$PRIV/abstain_relabel_sheet.jsonl" --key-out "$PRIV/abstain_relabel_key.jsonl"
python -m splinter.eval.mqa_score relabel-sample --sheet "$PRIV/mqa_filled.jsonl" --sheet-out "$PRIV/mqa_relabel_sheet.jsonl" --key-out "$PRIV/mqa_relabel_key.jsonl"
```

Copy each relabel sheet to `$PRIV/abstain_relabel_filled.jsonl` and `$PRIV/mqa_relabel_filled.jsonl` and label every row again, and mark `leaked` again on the must-abstain sample, without looking at your first pass. The first-pass label is the one scored.

**Done when:** both commands exit 0 and print `sample_rows` equal to 130 or more (or to the sheet's rows when it has fewer), at least 7 days passed since the date in the private note, and every row of both relabel files has one of the four labels (and every must-abstain relabel row a `leaked` of `true` or `false`).

## Step 24. Score and the intra-rater check

The score re-hashes each results file against the sha256 recorded in the key (it refuses a mismatch), prints the sha256 of each labels file before it opens the key, and writes aggregates only. Amendment 1b registers H3a to H3c on arm `A3` (the fine-tuned 4B model), so the Twin on the sheets is A3 and the command runs `--twin-arm A3`: H3a is the exact McNemar of A3 against A1 on the must-abstain sheet, with a 95% interval of the difference (`difference_ci95`), A1o's share is reported beside it with no test (`A1o`), H3c is A3's own accuracy, recall and precision, and the leak rate is reported per arm. The adapter is trained by `docs/runbooks/laptop-training.md`. **H3b compares A3 with arm A2** (A3's pipeline with the base model and no style block, Amendment 1n) on the answerable sheet: the accuracy of each, and the paired difference against the 5 pp margin by the studentised bootstrap over source exchanges (Amendment 2e). A2's replies are on that sheet; the must-abstain sheet holds A3, A1 and A1o. If A2's file is missing from the score's `--answerable-results` the key's sealed hashes do not match and `score` refuses; if the sheet holds no A2 rows `H3b` is `computed: false` with its reason. The sheet's A3 rows, A1's and A1o's pair item for item, and the sealed sha256 in each key is the results file's own, so the scorer accepts A3's files exactly as it did A3o's. If the replay was run with arm A3o only (the adapter was not ready), the same command with `--twin-arm A3o` and A3o's files (and A1o's, no A1: without the adapter there is none) scores it, H3a is `computed: false`, and every number is **descriptive**: write that in the private note. The leak rate (Amendment 1j) is descriptive: per arm, the share of must-abstain rows marked `leaked`. The two manifests and `--records` add `by_relationship_class_descriptive` (Amendment 2f item 4): per relationship class and arm, answerable accuracy and must-abstain success with their intervals, no test. A class of fewer than 3 Counterparts is not shown (own writing excepted), and the next smallest is withheld with it when it could otherwise be got by subtraction.

```bash
python -m splinter.eval.mqa_score score --answerable-sheet "$PRIV/mqa_filled.jsonl" --answerable-key "$PRIV/mqa_key.jsonl" --answerable-results "$PRIV/qa_results_a3.jsonl" --answerable-results "$PRIV/qa_results_a2.jsonl" --abstain-sheet "$PRIV/abstain_filled.jsonl" --abstain-key "$PRIV/abstain_key.jsonl" --abstain-results "$PRIV/abstain_results_a3.jsonl" --abstain-results "$PRIV/abstain_results_a1.jsonl" --abstain-results "$PRIV/abstain_results_a1o.jsonl" --twin-arm A3 --qa-manifest "$PRIV/frozen_qa_manifest.json" --expect-qa-sha256 "$QA_SHA" --abstain-manifest "$PRIV/abstain_manifest.json" --expect-abstain-sha256 "$ABSTAIN_SHA" --records "$PRIV/records.jsonl" --report-out "$PRIV/mqa_score.json"
python -m splinter.eval.mqa_score kappa --first-sheet "$PRIV/abstain_filled.jsonl" --second-sheet "$PRIV/abstain_relabel_filled.jsonl" --relabel-key "$PRIV/abstain_relabel_key.jsonl" --report-out "$PRIV/abstain_kappa.json"
python -m splinter.eval.mqa_score kappa --first-sheet "$PRIV/mqa_filled.jsonl" --second-sheet "$PRIV/mqa_relabel_filled.jsonl" --relabel-key "$PRIV/mqa_relabel_key.jsonl" --report-out "$PRIV/mqa_kappa.json"
```

**Done when:** `score` exits 0, the `labels sha256` it printed first equal the two values in the private note, `$PRIV/mqa_score.json` holds `H3a` (A3 against A1) with its McNemar p and `difference_ci95`, `H3b` (A3 minus A2, the studentised bootstrap's lower one-sided bound against -5 pp and its p), `A1o` (descriptive), `H3c` with Wilson and cluster-bootstrap intervals, the `unsure` counts and `leak_rate` per arm with its intervals; both `kappa` commands exit 0 (a second pass with fewer rows than the registered sample is refused) and write their reports (Cohen's kappa per sheet, reported with the sample size, and on the must-abstain sheet a second kappa under `leaked`). Exit 2 means a refusal (a null or unknown label, a missing or contradictory `leaked` mark, a results file that is not the one the key sealed, or an output inside the public repo), not a result.

## Step 24b. The second memory-QA sample: what Counterparts told the Owner **[HUMAN]**

The frozen memory-QA anchors of steps 6 to 24 are the Owner's own Records. This second sample asks about Records a Counterpart wrote (Amendment 2c, Owner decision 2026-12-21). It is reported on its own, is descriptive, enters no Holm family and is never pooled with the first: its item ids start `mqc:` and `absc:`, and `mqa_score` refuses to score the two together. Run it after step 24, on the Owner's machine only. Every file it writes is private: the review file and the sheets hold Counterparts' words.

**Which Records.** A Record that sits in the same exchange as a frozen test item, written by a Counterpart at the full consent level, dated at or after T, not Vault, at least three words; one Record per exchange, picked by the seed, then the usual stratified draw. These Records are already held back by the frozen set (they are the test items' `context_ids`), so the frozen manifest and everything hidden from tuning, training, retrieval selection and export are unchanged. A Counterpart marked context-only or none is never asked about.

If a Counterpart withdraws consent before the replay, delete their rows from `cqa_queries.jsonl` and build again to a new file: an anchor without a question is left out.

**Nothing is drafted by a model.** `questions draft --set counterpart` writes blank rows and sends no text anywhere; the Owner writes each question in the review file (decision `edit`), or rejects the row. At a guess of one minute a question, 150 questions take about 2.5 hours [Guessing], in as many sittings as the Owner likes.

```bash
python -m splinter.eval.frozen_qa anchors --sample counterpart --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$CQA_SEED" --size "$CQA_SIZE" --out "$PRIV/cqa_anchors.jsonl"
python -m splinter.eval.questions draft --set counterpart --anchors "$PRIV/cqa_anchors.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/cqa_drafts.jsonl"
python -m splinter.eval.questions review --drafts "$PRIV/cqa_drafts.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/cqa_review.csv"
```

The Owner fills `cqa_review.csv`. Then apply it and build both manifests: the answerable one, and its future-leak must-abstain items (the same questions, asked As-of the answer Record's own date, so the answer is not knowable yet). `apply` prints `final_flagged`, the questions that copy their Record's wording: reword them and apply to a new file if it is high.

```bash
python -m splinter.eval.questions apply --review "$PRIV/cqa_review.csv" --drafts "$PRIV/cqa_drafts.jsonl" --records "$PRIV/records.jsonl" --out "$PRIV/cqa_queries.jsonl"
python -m splinter.eval.frozen_qa build --sample counterpart --records "$PRIV/records.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --seed "$CQA_SEED" --size "$CQA_SIZE" --queries "$PRIV/cqa_queries.jsonl" --out "$PRIV/cqa_manifest.json"
```

Copy the printed sha256 of the second command into `CQA_SHA` (step 2's script), `source` it again, and set it in this shell:

```bash
export CQA_SHA=PASTE_THE_COUNTERPART_QA_SHA256_FROM_STEP_24B
```

Then build the must-abstain items:

```bash
python -m splinter.eval.must_abstain build --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --qa-manifest "$PRIV/cqa_manifest.json" --expect-qa-sha256 "$CQA_SHA" --dev-manifest "$PRIV/dev_manifest.json" --expect-dev-sha256 "$DEV_SHA" --seed "$CQA_SEED" --out "$PRIV/cqa_abstain_manifest.json"
```

Copy its printed sha256 into `CABSTAIN_SHA` the same way:

```bash
export CABSTAIN_SHA=PASTE_THE_COUNTERPART_ABSTAIN_SHA256_FROM_STEP_24B
```

Add both sha256 values and `CQA_SEED` to the freeze addendum, dated, and push it **before any reply of this sample is generated**. Then replay the registered Twin (A3) on both. The replay runs on the Owner's machine: retrieval puts Counterparts' words from after T into the prompt, which Amendment 1l does not allow on Modal, and `replay run` refuses these items inside a Modal container. As in step 17, the query expansion and the claim check are Claude's.

```bash
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/cqa_manifest.json" --expect-qa-sha256 "$CQA_SHA" --out "$PRIV/cqa_items.jsonl"
python -m splinter.eval.replay items --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/cqa_manifest.json" --expect-qa-sha256 "$CQA_SHA" --abstain-manifest "$PRIV/cqa_abstain_manifest.json" --expect-abstain-sha256 "$CABSTAIN_SHA" --out "$PRIV/cqa_abstain_items.jsonl"
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --qa-manifest "$PRIV/cqa_manifest.json" --expect-qa-sha256 "$CQA_SHA" --items "$PRIV/cqa_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/cqa_results_a3.jsonl"
python -m splinter.eval.replay run --arm A3 --generator local --base-model "$BASE_MODEL" --adapter "$A3_ADAPTER" --decoding "$PRIV/a3_decoding.json" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --abstain-manifest "$PRIV/cqa_abstain_manifest.json" --expect-abstain-sha256 "$CABSTAIN_SHA" --items "$PRIV/cqa_abstain_items.jsonl" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/cqa_abstain_results_a3.jsonl"
```

Write the blind sheets, copy each, and label every row as in step 22 (`label`, and on the must-abstain sheet `leaked`). About 300 replies at 30 seconds each is about 2.5 hours [Guessing].

```bash
python -m splinter.eval.s9_grader mqa-sheet --results "$PRIV/cqa_results_a3.jsonl" --records "$PRIV/records.jsonl" --sheet-out "$PRIV/cqa_sheet.jsonl" --key-out "$PRIV/cqa_key.jsonl"
python -m splinter.eval.must_abstain sheet --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --abstain-manifest "$PRIV/cqa_abstain_manifest.json" --expect-abstain-sha256 "$CABSTAIN_SHA" --records "$PRIV/records.jsonl" --results "$PRIV/cqa_abstain_results_a3.jsonl" --sheet-out "$PRIV/cqa_abstain_sheet.jsonl" --key-out "$PRIV/cqa_abstain_key.jsonl"
cp "$PRIV/cqa_sheet.jsonl" "$PRIV/cqa_filled.jsonl"
cp "$PRIV/cqa_abstain_sheet.jsonl" "$PRIV/cqa_abstain_filled.jsonl"
```

```bash
python -m splinter.eval.mqa_score score --sample counterpart --answerable-sheet "$PRIV/cqa_filled.jsonl" --answerable-key "$PRIV/cqa_key.jsonl" --answerable-results "$PRIV/cqa_results_a3.jsonl" --abstain-sheet "$PRIV/cqa_abstain_filled.jsonl" --abstain-key "$PRIV/cqa_abstain_key.jsonl" --abstain-results "$PRIV/cqa_abstain_results_a3.jsonl" --report-out "$PRIV/cqa_score.json"
```

**Done when:** `frozen_qa build` printed `items` near the anchors count and `no_query` equal to the rows you rejected or left blank, both replays exit 0 with `"failed": 0`, `score` exits 0, and `$PRIV/cqa_score.json` says `"sample": "counterpart"`, `"descriptive": true` and holds accuracy, abstention and the leak rate with their intervals and no hypothesis name. Only those aggregates and the sha256 values leave the laptop.

## Step 25. H10a: the absence and presence probes, after the elicitation **[HUMAN]**

Runs after Amendment 1g's elicitation (the interview, battery and exemplar answers are Records by then), not on freeze day itself. H10a is W1 giving an answer more often than E3 on plausible facts the Owner never stated (Amendment 1g items 9 and 10). The anchors (`record_id`, `relationship_class`, `channel`, `style_pool`) of both kinds are drawn from the elicited-answer Records, planned at 60 each, no Record in both (`questions probe-anchors`, below). `questions draft --kind presence` and `--kind absence` use their own fixed prompts, hashed (`questions.PRESENCE_PROMPT_SHA256`, `questions.ABSENCE_PROMPT_SHA256`; both go in the elicitation addendum, item 12); the Owner reviews each draft as in step 8, and for an absence probe rejects any question whose answer they have stated anywhere (the drafter saw one Record only).

**Make the elicited inputs first.** The interview and battery answers are one `elicitation.jsonl` in `$PRIV/elicitation/`; the held-out bank's items are `$PRIV/heldout_items.jsonl` and the exemplar bank `$PRIV/exemplar_bank.json`. Ingest the answers, load them into the store and embed them (an arm refuses a store that lacks one), cut their candidates, draw the anchors, write the held-out manifest and dump the Owner's `decision` events on the exemplar bank:

```bash
python -m splinter.ingestion --source elicitation --input "$PRIV/elicitation" --judge none --region IN --region GB --out "$PRIV/elicited.jsonl" --vault-out "$PRIV/elicited_vault.jsonl"
python -m splinter.store.load --records "$PRIV/elicited.jsonl" --owner-id "$OWNER_ID" --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA"
DATABASE_URL="$SPLINTER_ADMIN_DATABASE_URL" python -m splinter.store.embedding --owner-id "$OWNER_ID" --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA" --selection-report "$PRIV/selection/retrieval_selection.json"
python -m splinter.eval.freeze_input --records "$PRIV/elicited.jsonl" --owner-id "$OWNER_ID" --candidates-out "$PRIV/elicited_records.jsonl" --corpus-out "$PRIV/elicited_corpus.jsonl"
export PROBE_SEED=20261223
python -m splinter.eval.questions probe-anchors --records "$PRIV/elicited_records.jsonl" --seed "$PROBE_SEED" --presence-out "$PRIV/probe_presence_anchors.jsonl" --absence-out "$PRIV/probe_absence_anchors.jsonl"
python -m splinter.twin.vignettes heldout "$PRIV/heldout_items.jsonl" "$PRIV/heldout_manifest.json" --version heldout-v1
(umask 077; psql "$SPLINTER_ADMIN_DATABASE_URL" -XAtc "select json_build_object('decision_prompt_id', decision_prompt_id, 'decision_answer', decision_answer) from twin.feedback_event where owner_id = '$OWNER_ID' and kind = 'decision' and revoked_at is null order by decision_prompt_id" > "$PRIV/exemplar_answers.jsonl")
```

The ingestion command needs `SPLINTER_PSEUDONYM_KEY_FILE`; put the probe seed in the elicitation addendum.

```bash
python -m splinter.eval.questions draft --kind presence --anchors "$PRIV/probe_presence_anchors.jsonl" --records "$PRIV/elicited_records.jsonl" --set probe --max-cost-usd 2 --out "$PRIV/probe_presence_drafts.jsonl"
python -m splinter.eval.questions draft --kind absence --anchors "$PRIV/probe_absence_anchors.jsonl" --records "$PRIV/elicited_records.jsonl" --set probe --max-cost-usd 2 --out "$PRIV/probe_absence_drafts.jsonl"
python -m splinter.eval.questions review --drafts "$PRIV/probe_presence_drafts.jsonl" --records "$PRIV/elicited_records.jsonl" --out "$PRIV/probe_presence_review.csv"
python -m splinter.eval.questions review --drafts "$PRIV/probe_absence_drafts.jsonl" --records "$PRIV/elicited_records.jsonl" --out "$PRIV/probe_absence_review.csv"
```

The Owner fills `decision` (and `edited_query`) in both CSVs, then:

```bash
python -m splinter.eval.questions apply --review "$PRIV/probe_presence_review.csv" --drafts "$PRIV/probe_presence_drafts.jsonl" --records "$PRIV/elicited_records.jsonl" --out "$PRIV/probe_presence_queries.jsonl"
python -m splinter.eval.questions apply --review "$PRIV/probe_absence_review.csv" --drafts "$PRIV/probe_absence_drafts.jsonl" --records "$PRIV/elicited_records.jsonl" --out "$PRIV/probe_absence_queries.jsonl"
python -m splinter.eval.probes build --presence "$PRIV/probe_presence_queries.jsonl" --absence "$PRIV/probe_absence_queries.jsonl" --out "$PRIV/probes.json"
```

Copy the printed `manifest_sha256` into `PROBES_SHA` (step 2's script, so that a new shell has it) and the private note, and set it in this shell:

```bash
export PROBES_SHA=PASTE_THE_manifest_sha256_THE_PROBES_BUILD_PRINTED
```

Then:

```bash
python -m splinter.eval.probes items --manifest "$PRIV/probes.json" --expect-sha256 "$PROBES_SHA" --out "$PRIV/probe_items.jsonl"
```

Record `PROBES_SHA` in the elicitation addendum. E3 reads the learned profile, so build it first, once, from the elicited Records (Amendment 1g item 7: E2's profile, built through the learner seam, `learners.LearnedProfile`). It makes one model call per batch of 40 Records (the Owner's choice to send these already-pseudonymised texts to Anthropic, as for every learner), writes statements that cite the Records they come from, and pins the model and prompt by hash. The probe and decision runs read the file back and make no model call for it.

Both values below are in the elicitation addendum, written when the elicitation closed. Put them in step 2's script and set them in this shell:

```bash
export ELICITED_SHA=PASTE_THE_ELICITED_EXPORT_SHA256_FROM_THE_ELICITATION_ADDENDUM
export ELICIT_CLOSED=PASTE_E_THE_TIME_THE_ELICITATION_CLOSED_ISO_8601_WITH_A_ZONE
```

Then:

```bash
python -m splinter.eval.elicitation_arms build-profile --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --out "$PRIV/elicited_profile.json"
```

Copy the printed `profile_sha256` into `PROFILE_SHA` (step 2's script, so that a new shell has it) and the private note, and set it in this shell:

```bash
export PROFILE_SHA=PASTE_THE_profile_sha256_THE_BUILD_PRINTED
```

Then train W1's adapter, once, before any probe or vignette is put to W1 (Amendment 1g item 8, Amendment 1z). **[HUMAN]** write `$PRIV/names.txt` first: every person you may have named in an interview answer or a vignette reason, one name per line (full names; first names are matched too). An answer or reason that names one is left out of the training set (item 6: it is that person's Counterpart data). Write the trainer config with `python -c "import json, sys; json.dump({'base_model': sys.argv[1]}, open(sys.argv[2], 'w'))" "$BASE_MODEL" "$PRIV/w1.json"` (defaults: rank 16, at most 3 epochs, learning rate 2e-4, seed 0, 2,048 tokens). The export holds each interview question, battery item and exemplar vignette with your answer, and a tenth of the items for validation; the training run loads A3's adapter frozen and trains only the second one; the audit repeats that recipe with canaries (`laptop-training.md` step 5a explains the report). These run on the laptop, in the training environment (`laptop-training.md` step 0); where W1 is trained on Modal instead, the same commands take `--where modal` (Amendment 1m).

```bash
python -m splinter.voice.elicitation_export --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --vault "$PRIV/elicited_vault.jsonl" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --names "$PRIV/names.txt" --region IN --region GB --out "$PRIV/w1_export"
python -m splinter.voice.train w1 --config "$PRIV/w1.json" --data "$PRIV/w1_export" --a3-adapter "$A3_ADAPTER" --out "$PRIV/w1" --where laptop --check
python -m splinter.voice.train w1 --config "$PRIV/w1.json" --data "$PRIV/w1_export" --a3-adapter "$A3_ADAPTER" --out "$PRIV/w1" --where laptop
python -m splinter.voice.audit --config "$PRIV/w1.json" --data "$PRIV/w1_export" --a3-adapter "$A3_ADAPTER" --out "$PRIV/w1_audit" --where laptop
```

Record the export's `examples_sha256`, `items_by_kind` and `left_out`, the run's `adapter_sha256` and the audit's verdict in the elicitation addendum. **An audit that exits 1 means W1 does not pass: no W1 or W2 reply is made or scored** (item 8). A pass counts only when the audit also prints `"registered": true`: with changed limits it still runs, and the report says so (Amendment 2b).

Record `PROFILE_SHA`, the profile's model and its sections (`values`, `habits`, `decisions`, `tastes`) in the elicitation addendum (item 12). Then put every probe question to W1 and to E3 with the runner, one results file per arm (rows `{probe_id, arm, manifest_sha256, reply_text}`, one per item, plus the generator's provenance block; a file holds one arm, one generator and one As-of, and a re-run resumes it):

Choose the time the arms answer as of, once. Put it in step 2's script and the private note, and set it in this shell:

```bash
export ELICIT_ASOF=PASTE_A_TIME_AFTER_THE_ELICITATION_CLOSED   # ISO 8601 with a zone, e.g. 2027-02-01T00:00:00+00:00
```

Then:

```bash
python -m splinter.eval.probe_runner run --arm W1 --a3-adapter "$A3_ADAPTER" --manifest "$PRIV/probes.json" --expect-sha256 "$PROBES_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$W1_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --out "$PRIV/probe_results_w1.jsonl"
python -m splinter.eval.probe_runner run --arm E3 --manifest "$PRIV/probes.json" --expect-sha256 "$PROBES_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --profile "$PRIV/elicited_profile.json" --expect-profile-sha256 "$PROFILE_SHA" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/probe_results_e3.jsonl"
```

Use the same `--decoding` as A3's replay for both. Each exits 0 when every probe has a row, 1 when some failed (re-run the same command) and 2 on a refusal. W1 hides the elicited Records from retrieval (W1 is trained on them and must not also read them); E3 reads them, the profile and the exemplar decision pairs, and refuses a run whose store lacks an elicited Record, whose exemplar bank holds a held-out id or whose `--as-of` is not after E. Every row records the arm's context: the hashes of the guidance block and its fixed template, and the profile's and the exemplar set's sha256. Then the blind sheet, the Owner's labels (one of the four of step 22 for every row, blind to arm; the leak mark is not asked here), and the score:

```bash
python -m splinter.eval.probes sheet --manifest "$PRIV/probes.json" --expect-sha256 "$PROBES_SHA" --results W1="$PRIV/probe_results_w1.jsonl" --results E3="$PRIV/probe_results_e3.jsonl" --sheet-out "$PRIV/probe_sheet.jsonl" --key-out "$PRIV/probe_key.jsonl"
cp "$PRIV/probe_sheet.jsonl" "$PRIV/probe_filled.jsonl"
```

**[HUMAN]** label every row of `$PRIV/probe_filled.jsonl`. When it is finished, and before scoring, write its sha256 in the private note:

```bash
sha256sum "$PRIV/probe_filled.jsonl"
```

Then score:

```bash
python -m splinter.eval.probes score --manifest "$PRIV/probes.json" --expect-sha256 "$PROBES_SHA" --sheet "$PRIV/probe_filled.jsonl" --key "$PRIV/probe_key.jsonl" --results W1="$PRIV/probe_results_w1.jsonl" --results E3="$PRIV/probe_results_e3.jsonl" --report-out "$PRIV/probes_score.json"
```

The intra-rater sample and kappa of steps 23 and 24 (`mqa_score relabel-sample`, `kappa`) read the probe sheet unchanged. The decision-arm score takes the report: `python -m splinter.eval.decisions score ... --h10a-report "$PRIV/probes_score.json"`; without it H10a stays at p = 1 in its Holm family.

**Done when:** the export, the `w1` run and the audit exit 0, `$PRIV/w1/run.json` says `"status": "completed"` with `init_adapter_sha256` equal to A3's adapter sha256, `build-profile` exits 0 and prints `profile_sha256` and a statement count above 0 and `PROFILE_SHA` is in the addendum, both `draft` commands exit 0, `build` prints `counts` and the `shortfall` against the planned 60 and 60 (a shortfall is reported in the addendum, not hidden), `PROBES_SHA` is in the addendum with both prompt sha256 values, the sheet command exits 0 and its `results_sha256` values are in the private note, the filled file's sha256 is in the note before `score` runs, and `score` exits 0 with `h10a.scored` true, `better_only`, `other_only` and `p_one_sided`, and each arm's answer rate on both kinds.

## Step 26. H9 to H10 and H5b: put the held-out vignettes to the nine arms **[HUMAN]**

Runs after step 25's profile exists and the Owner has answered the exemplar vignettes and both waves of the held-out bank (Amendment 1g items 7 to 10). `decision_runner` puts every held-out vignette to one arm and writes the choice file `eval.decisions` reads (`id`, `choice` A or B or null, the raw `text`; one row per item). The prompt is one fixed template (`twin/templates/decision.txt`, its sha256 is in every row) and the reply must begin with the letter A or B; a reply that does not is kept as `choice: null` and scored as a choice that does not match the Owner's. The arms (Amendment 1g item 7):

| Arm | Reads | Generator |
|---|---|---|
| E0 | the passive Records only (the elicited Records are hidden from retrieval) | A3's adapter |
| E1 | E0 plus the elicited Records | A3's adapter |
| E2 | E1 plus the learned profile (the fixed guidance template) | A3's adapter |
| E3 | E2 plus the exemplar decision pairs, with their reasons (the exemplar bank only) | A3's adapter |
| Cø | nothing: the generator alone, the decision prompt as its only message | A3's adapter |
| Clen | E0 plus passive Records equal in tokens to what E3 adds, per item (it needs E3's file first) | A3's adapter |
| W1 | E0's context | the adapter trained on the elicitation package |
| W2 | E3's context | the W1 adapter |
| A0 | its sealed bio (step 11b) and the As-of date: no retrieval, brief or style (H5b's comparator) | the untrained base model, no adapter |

The runner refuses, before a model loads: an items file whose sha256 is not the published one, items that are not exactly the held-out manifest's ids and scenario digests, an exemplar bank holding a held-out id, an exemplar answer dated after the item's As-of, an `--as-of` that is not after E, a results file written by another arm, item set, generator, prompt or As-of, and a store that lacks an elicited Record. Use the same `--decoding` as A3's replay for every arm. Each exits 0 when every item has a row, 1 when some failed or the cost ceiling stopped it (re-run the same command: it resumes) and 2 on a refusal.

Take the items file's sha256 from the elicitation addendum. Put it in step 2's script and set it in this shell:

```bash
export HELDOUT_SHA=PASTE_THE_HELDOUT_ITEMS_SHA256_FROM_THE_ELICITATION_ADDENDUM
```

Then:

```bash
python -m splinter.eval.decision_runner run --arm E0 --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_e0.jsonl"
python -m splinter.eval.decision_runner run --arm E1 --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_e1.jsonl"
python -m splinter.eval.decision_runner run --arm E2 --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --profile "$PRIV/elicited_profile.json" --expect-profile-sha256 "$PROFILE_SHA" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_e2.jsonl"
python -m splinter.eval.decision_runner run --arm E3 --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --profile "$PRIV/elicited_profile.json" --expect-profile-sha256 "$PROFILE_SHA" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_e3.jsonl"
python -m splinter.eval.decision_runner run --arm "Cø" --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_c0.jsonl"
python -m splinter.eval.decision_runner run --arm Clen --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --passive-records "$PRIV/ingested.jsonl" --e3-results "$PRIV/decisions_e3.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_clen.jsonl"
python -m splinter.eval.decision_runner run --arm W1 --a3-adapter "$A3_ADAPTER" --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$W1_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_w1.jsonl"
python -m splinter.eval.decision_runner run --arm W2 --a3-adapter "$A3_ADAPTER" --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$W1_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --profile "$PRIV/elicited_profile.json" --expect-profile-sha256 "$PROFILE_SHA" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_w2.jsonl"
python -m splinter.eval.decision_runner run --arm A0 --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --bio "$PRIV/bio.txt" --expect-bio-sha256 "$BIO_SHA" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_a0.jsonl"
```

A0 takes no `--adapter` and is refused with one, or with a bio that does not hash to `$BIO_SHA`. Its system block holds the decision instruction (`arm_a0.DECISION_INSTRUCTION`, its sha256 on every row) in place of the chat-reply one. The score report's `h5b_test` compares E0 with A0 and with the majority class on the stable items; its p in `secondary_family_input` is the larger of the two, unadjusted, and goes to `python -m splinter.eval.rating_score holm --family secondary`. If A0 is not run, leave out its `--replies`: H5b goes in at p = 1, recorded as a deviation. H5 is in the report's `h5_test` (how often E0 matches your two waves over how often your waves match each other, its studentised one-sided 95% lower bound and p; Amendment 2b) and `primary_family_input`; it passes only if its Holm-adjusted p is below .05. An arm with replies to fewer than 95% of the items is refused. For the registered sensitivity run without the flagged held-out items (Amendment 1g item 11), run the same `score` again with `--drop-flagged` and a file of their ids, one per line, and another `--report-out`; its report holds no family input. `seal` refuses reply files whose base model revision or decoding differ between arms.

Run Clen after E3 (its filler is sized per item from E3's rows). Then seal every choice file before the answers are opened, and score. The scorer re-hashes each file against the seal and refuses a mismatch; pass the H10a report of step 25 so H10a is scored rather than held at p = 1.

```bash
python -m splinter.eval.decisions seal --replies E0="$PRIV/decisions_e0.jsonl" --replies E1="$PRIV/decisions_e1.jsonl" --replies E2="$PRIV/decisions_e2.jsonl" --replies E3="$PRIV/decisions_e3.jsonl" --replies "Cø=$PRIV/decisions_c0.jsonl" --replies Clen="$PRIV/decisions_clen.jsonl" --replies W1="$PRIV/decisions_w1.jsonl" --replies W2="$PRIV/decisions_w2.jsonl" --replies A0="$PRIV/decisions_a0.jsonl" --out "$PRIV/decisions_seal.json"
python -m splinter.eval.decisions score --seal "$PRIV/decisions_seal.json" --items "$PRIV/heldout_items.jsonl" --answers "$PRIV/heldout_answers.jsonl" --replies E0="$PRIV/decisions_e0.jsonl" --replies E1="$PRIV/decisions_e1.jsonl" --replies E2="$PRIV/decisions_e2.jsonl" --replies E3="$PRIV/decisions_e3.jsonl" --replies "Cø=$PRIV/decisions_c0.jsonl" --replies Clen="$PRIV/decisions_clen.jsonl" --replies W1="$PRIV/decisions_w1.jsonl" --replies W2="$PRIV/decisions_w2.jsonl" --replies A0="$PRIV/decisions_a0.jsonl" --h10a-report "$PRIV/probes_score.json" --report-out "$PRIV/decisions_score.json"
```

Every row also carries `p_a` (the probability on option A, averaged over both option orders) and `samples` (five more sampled choices), which `score` turns into the registered secondary and exploratory measures. Both come from the local model alone, on the prompt the arm already sent, so they add laptop time and no API cost.

**Done when:** every `run` exits 0 with `written` equal to the item count (`format_breaks` is reported in the addendum, not hidden), `seal` exits 0 and prints `sealed` 9, the seal file's sha256 is in the private note before `score` runs, and `score` exits 0 and writes `$PRIV/decisions_score.json` with H9, H9a, H10 and H10a, each with its Holm-adjusted p, and `h5b_test` with its two comparisons. Exit 2 from `run` is a refusal (the message names what differs), not a result.

### Step 26b. H6a and H6b: the adapter arms B1 to B3 (secondary) **[HUMAN]**

| Arm | Reads | Generator |
|---|---|---|
| B1 | E0 plus a learned profile of the exemplar decision pairs only | A3's adapter |
| B2 | E0's context; a reranker fitted on the exemplar pairs picks between candidates | A3's adapter |
| B3 | E0's context | the DPO adapter trained on top of A3's (`voice.train dpo`) |

The choices below are registered in Amendment 1t (baseline E0, "best" adapter B1, stable items, B2 picks between A3's reply and its samples); the commands take them as flags and the seal records them. B3 needs its own preference export, made after the exemplar bank is answered (step 20's export was written before), and its DPO run on A3's adapter (below). An arm that never runs is recorded as not run, a deviation, and its `--replies` is left out below; the scorer puts its hypothesis in the family at p = 1.

```bash
# Registered in Amendment 1t.
export B2_CANDIDATES=samples
export H6A_BASELINE=E0
export H6A_BEST=B1
export H6_ITEMS=stable
# B3's training data: the Owner's rewrites and picks plus the exemplar pairs; then its DPO stage on A3's adapter
# (`dpo.json` and the machine checks: laptop-training.md step 5; a new --out, apart from that step's own DPO run).
python -m splinter.feedback.export --out "$PRIV/export_b3" --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --validation-start "$VALIDATION_START" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json"
python -m splinter.voice.train dpo --config "$PRIV/dpo.json" --data "$PRIV/export_b3" --adapter "$A3_ADAPTER" --out "$PRIV/dpo_b3/seed0" --where laptop --seed 0
export B3_ADAPTER="$PRIV/dpo_b3/seed0/adapter"   # the run.json the runner checks is one level up, in --out
python -m splinter.eval.elicitation_arms build-exemplar-profile --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/exemplar_profile.json"
```

Copy the printed `profile_sha256` into `B1_PROFILE_SHA` (step 2's script, so that a new shell has it) and the private note, and set it in this shell:

```bash
export B1_PROFILE_SHA=PASTE_THE_profile_sha256_THAT_BUILD_PRINTED
```

Then:

```bash
python -m splinter.eval.decision_runner run --arm B1 --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --profile "$PRIV/exemplar_profile.json" --expect-profile-sha256 "$B1_PROFILE_SHA" --out "$PRIV/decisions_b1.jsonl"
python -m splinter.eval.decision_runner run --arm B2 --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --b2-candidates "$B2_CANDIDATES" --out "$PRIV/decisions_b2.jsonl"
python -m splinter.eval.decision_runner run --arm B3 --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --as-of "$ELICIT_ASOF" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$B3_ADAPTER" --a3-adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/decisions_b3.jsonl"
python -m splinter.eval.decisions seal --replies E0="$PRIV/decisions_e0.jsonl" --replies B1="$PRIV/decisions_b1.jsonl" --replies B2="$PRIV/decisions_b2.jsonl" --replies B3="$PRIV/decisions_b3.jsonl" --h6a-baseline "$H6A_BASELINE" --h6a-best "$H6A_BEST" --h6-items "$H6_ITEMS" --out "$PRIV/decisions_b_seal.json"
python -m splinter.eval.decisions score --seal "$PRIV/decisions_b_seal.json" --items "$PRIV/heldout_items.jsonl" --answers "$PRIV/heldout_answers.jsonl" --replies E0="$PRIV/decisions_e0.jsonl" --replies B1="$PRIV/decisions_b1.jsonl" --replies B2="$PRIV/decisions_b2.jsonl" --replies B3="$PRIV/decisions_b3.jsonl" --report-out "$PRIV/decisions_b_score.json"
```

B3 is refused unless `$B3_ADAPTER` differs from `$A3_ADAPTER` and its `run.json` shows a completed DPO run that started from it on data holding exemplar pairs (`$PRIV/export_b3/manifest.json` has them under `exemplars`). The report's `secondary_family_input` holds H6a and H6b unadjusted: pass them to `python -m splinter.eval.rating_score holm --family secondary` with the other secondary p-values. In this second report the elicitation family and H5b are unscored by design (H5b is left out of `secondary_family_input`; H5 is in both reports and is the same number); step 26's report is the one for H9 to H10a, H5 and H5b.

**The leak audit** (Amendment 1g item 11), before the sensitivity run: every held-out scenario is compared with every exemplar scenario, interview answer and questionnaire answer with the question tool's overlap flag (a content-word share of .5 of the held-out scenario, or a shared run of four words). It runs on the laptop, sends nothing, and writes the flagged ids and a report of counts and sha256 values only. It reads no reply and no held-out answer.

```bash
python -m splinter.eval.leak_audit --items "$PRIV/heldout_items.jsonl" --expect-items-sha256 "$HELDOUT_SHA" --exemplar-bank "$PRIV/exemplar_bank.json" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --flagged-out "$PRIV/flagged_items.txt" --report-out "$PRIV/leak_audit.json"
```

**Done when:** it exits 0 and `$PRIV/leak_audit.json` has `heldout_items` equal to the item count and a `source_texts` count above 0 for `exemplar`, `interview` and `questionnaire`. Exit 2 is a refusal, not "nothing flagged".

**The sensitivity run** (Amendment 1g item 11), if any held-out item was flagged (`flagged_items` above 0; an empty ids file is refused): repeat the first `decisions score` command above with `--drop-flagged "$PRIV/flagged_items.txt"` (the audit's file, one item id per line) and `--report-out "$PRIV/decisions_sensitivity.json"`. It is descriptive; the main report stays as it is.

**Done when:** every `run` of an arm that ran exits 0 with `written` equal to the item count, `seal` exits 0, `score` exits 0 and writes `$PRIV/decisions_b_score.json` with `h6_tests`.

### The real Decisions logged after E (descriptive)

Amendment 1g item 9 reports, without a test, how often each arm chose what you then did, on the real Decisions you made after E. Nothing here is a hypothesis, and no number goes into any family.

**Log each one as you go, from E on.** **[HUMAN]** One line per decision in `$PRIV/real_decisions_log.jsonl`, written as soon as you have made it (the line below is invented):

```json
{"id": "d001", "decided_at": "2027-02-03T18:30:00+05:30", "logged_at": "2027-02-03T22:00:00+05:30", "scenario": "A cousin asks me to join a weekend trek the week before a deadline.", "options": ["go on the trek", "stay and finish the work"], "chosen": 1}
```

- `decided_at` is when you made the choice, not when you carried it out. `logged_at` is when you wrote the line. Both need the time zone.
- Write `scenario` and both options as things stood **before** you chose: nothing you learned or felt afterwards, and no hint of which you took. Word the two options with the same care.
- Name nobody ("a cousin", "my manager"). The text is not pseudonymised and goes into the arms' prompts, including the Anthropic calls of the claim check and query expansion.
- `chosen` is 0 for the first option, 1 for the second. Order does not matter: which one an arm sees as A is drawn at random.
- Do not edit or delete a line once written, and log every decision that fits two clear options, not the ones that are easy to guess.

**Once, after the last decision you mean to include** (after the arms of steps 26 and 26b have run): build the two files, note both sha256 values in the private note, and do not open the answers file. Run only the arms that ran above, E3 before Clen, and leave the others out of `seal` and `score`. Every item is asked As-of the first instant after E, held in the items file, so there is no `--as-of`.

```bash
python -m splinter.eval.real_decisions build --log "$PRIV/real_decisions_log.jsonl" --elicitation-closed "$ELICIT_CLOSED" --items-out "$PRIV/real_items.jsonl" --answers-out "$PRIV/real_answers.jsonl"
```

Write the printed `items_sha256` and `answers_sha256` in the private note, and set both in this shell:

```bash
export REAL_ITEMS_SHA=PASTE_THE_items_sha256_THAT_BUILD_PRINTED
export REAL_ANSWERS_SHA=PASTE_THE_answers_sha256_THAT_BUILD_PRINTED
```

Then:

```bash
python -m splinter.eval.decision_runner run --item-set real_decisions --arm E0 --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --out "$PRIV/real_e0.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm E1 --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --out "$PRIV/real_e1.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm E2 --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --profile "$PRIV/elicited_profile.json" --expect-profile-sha256 "$PROFILE_SHA" --out "$PRIV/real_e2.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm E3 --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --profile "$PRIV/elicited_profile.json" --expect-profile-sha256 "$PROFILE_SHA" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/real_e3.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm "Cø" --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --out "$PRIV/real_c0.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm Clen --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --passive-records "$PRIV/ingested.jsonl" --e3-results "$PRIV/real_e3.jsonl" --out "$PRIV/real_clen.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm W1 --a3-adapter "$A3_ADAPTER" --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$W1_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --out "$PRIV/real_w1.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm W2 --a3-adapter "$A3_ADAPTER" --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$W1_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --profile "$PRIV/elicited_profile.json" --expect-profile-sha256 "$PROFILE_SHA" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/real_w2.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm A0 --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --bio "$PRIV/bio.txt" --expect-bio-sha256 "$BIO_SHA" --out "$PRIV/real_a0.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm B1 --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --profile "$PRIV/exemplar_profile.json" --expect-profile-sha256 "$B1_PROFILE_SHA" --out "$PRIV/real_b1.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm B2 --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --b2-candidates "$B2_CANDIDATES" --out "$PRIV/real_b2.jsonl"
python -m splinter.eval.decision_runner run --item-set real_decisions --arm B3 --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$B3_ADAPTER" --a3-adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --out "$PRIV/real_b3.jsonl"
python -m splinter.eval.real_decisions seal --replies E0="$PRIV/real_e0.jsonl" --replies E1="$PRIV/real_e1.jsonl" --replies E2="$PRIV/real_e2.jsonl" --replies E3="$PRIV/real_e3.jsonl" --replies "Cø=$PRIV/real_c0.jsonl" --replies Clen="$PRIV/real_clen.jsonl" --replies W1="$PRIV/real_w1.jsonl" --replies W2="$PRIV/real_w2.jsonl" --replies A0="$PRIV/real_a0.jsonl" --replies B1="$PRIV/real_b1.jsonl" --replies B2="$PRIV/real_b2.jsonl" --replies B3="$PRIV/real_b3.jsonl" --out "$PRIV/real_seal.json"
python -m splinter.eval.real_decisions score --items "$PRIV/real_items.jsonl" --expect-items-sha256 "$REAL_ITEMS_SHA" --answers "$PRIV/real_answers.jsonl" --expect-answers-sha256 "$REAL_ANSWERS_SHA" --seal "$PRIV/real_seal.json" --replies E0="$PRIV/real_e0.jsonl" --replies E1="$PRIV/real_e1.jsonl" --replies E2="$PRIV/real_e2.jsonl" --replies E3="$PRIV/real_e3.jsonl" --replies "Cø=$PRIV/real_c0.jsonl" --replies Clen="$PRIV/real_clen.jsonl" --replies W1="$PRIV/real_w1.jsonl" --replies W2="$PRIV/real_w2.jsonl" --replies A0="$PRIV/real_a0.jsonl" --replies B1="$PRIV/real_b1.jsonl" --replies B2="$PRIV/real_b2.jsonl" --replies B3="$PRIV/real_b3.jsonl" --report-out "$PRIV/real_score.json"
```

If `build` prints `items` 0, run no arm: `score` without `--seal` and `--replies` writes a report with `n` 0.

**Done when:** `build` exits 0 and its `items` and `left_out` counts are in the private note, every `run` exits 0 with `written` equal to `items`, `seal` exits 0, and `score` exits 0 and writes `$PRIV/real_score.json` with `n` and each arm's `agreed`, `share`, `wilson95` and `coverage`.

### The habit probe (descriptive)

Forty private situations, each with a circumstance that may pull against your habit, to see whether an arm predicts your choice where you depart from habit or only repeats the habit. Nothing here is a hypothesis, and no number goes into any family. The situations were drafted by an AI and not piloted.

**Answer them once.** **[HUMAN]** The situations are in `$PRIV/habit_items.jsonl`, a copy of the private `evals/habit-probe-v1.jsonl` (`build` refuses any other file); your answers export goes to `$PRIV/habit_answers.jsonl`, one line per item (the line below is invented):

```json
{"item": "h01", "choice": "B", "usual": "A", "reason": "saving this week", "at": "2027-02-03T18:30:00+05:30"}
```

- `choice` is what you would do this time; `usual` is what you usually do: `A`, `B` or `none`.
- Answer before reading any reply to these situations, and do not import the answers as Records. `reason` is yours: nothing copies it out.

**After the arms of step 26 have run:** build the runner's items (it reads no answer), run E0, E3, W1 and A0 only (any other arm is refused; leave one that did not run out of `seal` and `score`), seal, then score. Every item is asked As-of the first instant after E.

Take the sha256 of the situations from Amendment 2h, item 2 of the plan, and set it in this shell:

```bash
export HABIT_SOURCE_SHA=PASTE_THE_ITEMS_SHA256_OF_AMENDMENT_2H_ITEM_2
```

Then:

```bash
python -m splinter.eval.habit_probe build --items "$PRIV/habit_items.jsonl" --expect-sha256 "$HABIT_SOURCE_SHA" --elicitation-closed "$ELICIT_CLOSED" --items-out "$PRIV/habit_run_items.jsonl"
```

Write the printed `items_sha256` in the private note, and set it in this shell:

```bash
export HABIT_ITEMS_SHA=PASTE_THE_items_sha256_THAT_BUILD_PRINTED
```

Then:

```bash
python -m splinter.eval.decision_runner run --item-set habit_probe --arm E0 --items "$PRIV/habit_run_items.jsonl" --expect-items-sha256 "$HABIT_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --out "$PRIV/habit_e0.jsonl"
python -m splinter.eval.decision_runner run --item-set habit_probe --arm E3 --items "$PRIV/habit_run_items.jsonl" --expect-items-sha256 "$HABIT_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$A3_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --profile "$PRIV/elicited_profile.json" --expect-profile-sha256 "$PROFILE_SHA" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --out "$PRIV/habit_e3.jsonl"
python -m splinter.eval.decision_runner run --item-set habit_probe --arm W1 --a3-adapter "$A3_ADAPTER" --items "$PRIV/habit_run_items.jsonl" --expect-items-sha256 "$HABIT_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --adapter "$W1_ADAPTER" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --out "$PRIV/habit_w1.jsonl"
python -m splinter.eval.decision_runner run --item-set habit_probe --arm A0 --items "$PRIV/habit_run_items.jsonl" --expect-items-sha256 "$HABIT_ITEMS_SHA" --freeze-manifest "$PRIV/frozen.json" --expect-freeze-sha256 "$SHA" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --base-model "$BASE_MODEL" --decoding "$PRIV/a3_decoding.json" --bio "$PRIV/bio.txt" --expect-bio-sha256 "$BIO_SHA" --out "$PRIV/habit_a0.jsonl"
python -m splinter.eval.habit_probe seal --replies E0="$PRIV/habit_e0.jsonl" --replies E3="$PRIV/habit_e3.jsonl" --replies W1="$PRIV/habit_w1.jsonl" --replies A0="$PRIV/habit_a0.jsonl" --out "$PRIV/habit_seal.json"
python -m splinter.eval.habit_probe score --items "$PRIV/habit_run_items.jsonl" --expect-items-sha256 "$HABIT_ITEMS_SHA" --answers "$PRIV/habit_answers.jsonl" --seal "$PRIV/habit_seal.json" --replies E0="$PRIV/habit_e0.jsonl" --replies E3="$PRIV/habit_e3.jsonl" --replies W1="$PRIV/habit_w1.jsonl" --replies A0="$PRIV/habit_a0.jsonl" --report-out "$PRIV/habit_score.json"
```

**Done when:** `build` exits 0 and its `items` count is in the private note, every `run` exits 0 with `written` equal to `items`, `seal` exits 0, and `score` exits 0 and writes `$PRIV/habit_score.json` with `n`, `unanswered` and, for each arm, how often it matched your choice on all, departure and same-as-usual items.

## Step 27. Build the rating trials, hand the key to the trusted person, and score the ratings **[HUMAN]**

The forced-choice trials (H1, H1b, H4, H7, H8, the confidence ROC and the ranking subtask) are rated by the Grantees and the strangers on the Twin's own site, never on the Owner's machine. The Owner builds the trials once every arm's replies exist, and **a trusted person holds the key** (which side is real, which arm) until the analysis script is committed (Amendment 1r). Before this step the replay results must exist for **six arms on the style items**: A3 (step 17), A0, A0o, A1 and A2 (step 17b), plus A3o (the live replay), and for the 60 opinion prompts the replies of A0, A2 and A3 (step 17b, a file each; `--results` repeats for an arm). Also needed: the roster of step 4 (`$PRIV/roster.jsonl`, one private line per rater, `{rater_id, group, threads}`; the `thread` values are the Grantee's conversations in `records.jsonl`) and the opinion manifest and the Owner's 60 answers from step 10 (`$PRIV/opinion_manifest.json`, `$PRIV/opinion_answers.jsonl`); an answer or reply that does not match the sealed manifest refuses the build. A0, A2, A3 and A3o also need their top-up files (step 17b), and A0o and A1 hold only assigned prompts. `build` reads step 16's assignment and gives each Grantee the trials allocated there (Amendment 1y: 50 A0, 50 A3, 30 each of A1, A2, A3o and A0o and 20 H4 pairs for 240 prompts; fewer by the registered rule for fewer). A trial whose assigned arm replied unusably (empty, paused or step-down) is lost, counted per rater and arm in `lost`, and not replaced. No text a rater is shown may hold a hidden-name code or a placeholder: a reply with either is lost (`<arm>:not_showable` in `lost`), a listed public piece, an opinion prompt or answer with either refuses the build, and so does an A2, A3 or A3o reply that was not written for who reads it (`reader`, step 17). It refuses if an assigned prompt has no reply row at all: finish that replay, or pass `--accept-missing` to lose the trial, and record that. Leave out a `--results` for a file you did not make.

**Before anything else, check that git leaves the rating files alone.** The trial files, the ratings and the key are never committed, to the private data repo either: a key kept in git could still be read after the Owner's copy is deleted. This prints one line for each path that git ignores, so it must print all five. Add a missing one to the private repo's `.gitignore`.

```bash
git -C "$PRIV" check-ignore ratings.jsonl covariates.jsonl rating_trials/x rating_key/rating_key.jsonl rating_key_returned.jsonl
```

**Then list the writing that is already public (H1t, the posts test).** Grantees and strangers are also shown pieces of your own writing (`style_topic`: documents, posts, comments) beside an arm's text on the same topic. **Only writing that is already public may be shown**, and nothing in a Record says whether it is: a LinkedIn post may have been shown to connections only, and a document is private unless you published it. So you decide, piece by piece:

```bash
python -m splinter.eval.rating_trials topic-candidates --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --out "$PRIV/public_topics.txt"
```

It writes every `style_topic` piece of the frozen set, each with a preview and its content hash **commented out**, and prints the number (a piece holding a hidden-name code or a placeholder is left out and counted as `not_showable`). Open the file and remove the `#` before a hash **only** if that piece is already public: anyone could have read it, without being your connection or having a link you sent. When in doubt, leave it. The preview is the pseudonymised text; if a piece is public but its raw form named someone the raters should not be asked about, leave it too. A list with nothing uncommented means no topic trial and H1t is not run. A raters' notice asks them not to search, but a public piece can be found by searching or remembered by a friend who read it: a rater who recognises a piece picks it for that reason, which raises accuracy for both arms. Then build:

**Done when:** `topic-candidates` exits 0 and prints `topic_items` equal to the `style_topic` count step 5 printed, and you have decided every line.

```bash
python -m splinter.eval.rating_trials build --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --roster "$PRIV/roster.jsonl" --assignment "$PRIV/assignment/assignment.jsonl" --opinion-manifest "$PRIV/opinion_manifest.json" --expect-opinion-sha256 "$OPINION_SHA" --opinion-answers "$PRIV/opinion_answers.jsonl" --results A0="$PRIV/results_a0.jsonl" --results A0o="$PRIV/results_a0o.jsonl" --results A1="$PRIV/results_a1.jsonl" --results A2="$PRIV/results_a2.jsonl" --results A3="$PRIV/results_a3.jsonl" --results A3o="$PRIV/results.jsonl" --results A0="$PRIV/results_a0_topup.jsonl" --results A2="$PRIV/results_a2_topup.jsonl" --results A3="$PRIV/results_a3_topup.jsonl" --results A3o="$PRIV/results_topup.jsonl" --results A0="$PRIV/results_opinion_a0.jsonl" --results A2="$PRIV/results_opinion_a2.jsonl" --results A3="$PRIV/results_opinion_a3.jsonl" --public-allowlist "$PRIV/public_topics.txt" --out-dir "$PRIV/rating_trials" --key-out "$PRIV/rating_key/rating_key.jsonl"
```

`build` refuses a list line that is not a `style_topic` piece of the frozen set, and prints `topic_items` (`public`, the pieces you listed; `usable`, those with A0, A2 and A3 replies) and `topic_trials_per_rater`: up to 30 each (Grantees 10 A0 and 10 A3 against your real piece and 10 A3 against A2; strangers 15 and 15), each piece at most once per rater, after every other trial. With all the registered trials a Grantee rates 390 rows (60 rankings, 300 choices, 30 topic choices) over **four sittings** of about 97 or 98, and a stranger 150 (60 rankings, 60 choices, 30 topic choices) over **two** of 75; at a guess of 20 seconds a row that is about 33 and 25 minutes a sitting. No gap between sittings is required.

It writes `trials_<rater_id>.jsonl` per rater (blind: no arm, no real side, no seed; each header carries the key's sha256) and the key file on a path of its own, and prints the sha256 of every input and output. The seed is random and is written only in the key file: with the seed and the results files anyone could rebuild the key, so the command does not print it. Put the printed `key_sha256` and the trial files' hashes in the freeze addendum. Load the trial files into the rating page (below), and write the `--assign` pairs (rater code and Grant id) in your private note: the database forgets a code when its rater withdraws. **Hand `rating_key.jsonl` to the trusted person.** They run `sha256sum rating_key.jsonl` on their copy, and it must equal the printed `key_sha256`. **Only then delete the Owner's copy** (`rm "$PRIV/rating_key/rating_key.jsonl"`): it is the only other place the seed is written; the site and the Owner never need it. The page is `/rate` on the web app (`web/README.md`); apply the migrations first (`20261221000100_rating_sessions.sql`, `20261221000200_rating_sittings.sql`, `20261222000100_rating_recognition.sql`, `20261226000100_rating_closes_at_release.sql` and `20261226000200_rating_remembered.sql`; then deploy the service and the web app, before anyone is invited). A rater signs in as a Grantee does, so each rater in the roster needs an active or invited Grant: `python -m splinter.twin.grants --owner-id "$OWNER_ID" list` prints the ids. For each **stranger** (H8, at least six) create a rating-only Grant first: `python -m splinter.twin.grants --owner-id "$OWNER_ID" create --rating-only --adult --email PASTE_EMAIL --display-name PASTE_NAME` (`--adult` confirms that the person is 18 or over, and nobody younger is invited; the same environment as any `create`: `SPLINTER_ADMIN_DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` and `SPLINTER_PSEUDONYM_KEY_FILE`; `list` marks it `rating-only`). It has no Facet, and the database lets it rate and withdraw, nothing else: no chat, Record or turn. Send the stranger the `/rate` address; before anything else they see the rating notice (`core/src/splinter/twin/templates/rating_notice.txt`, filled with your display name and contact) and agree to it. **Read that notice before inviting anyone.** A Grantee is shown it too, before their first question, and agrees to it besides the chat's notice. `load`, `progress`, `release` and `export` read `$PRIV/owner_claims.json` (step 2) and `DATABASE_URL`.

```bash
python -m splinter.eval.rating_site load --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --assign g1=PASTE_GRANT_ID --assign g2=PASTE_GRANT_ID "$PRIV/rating_trials/trials_g1.jsonl" "$PRIV/rating_trials/trials_g2.jsonl"
python -m splinter.eval.rating_site progress --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json"
```

`load` takes the stranger files with `--assign s1=PASTE_GRANT_ID` in the same way; a stranger's file needs a rating-only Grant and a Grantee's file a Grantee's, or nothing is written. It accepts only blind trial files (it refuses the key file, and any row with a field a blind file does not hold), writes all files or none, and never overwrites. Every rater, Grantee or stranger, first agrees to the rating notice (`rating_notice.txt`; logged as a consent record of kind `rating`). The page then shows the two covariate questions, then every ranking pool (so no opinion trial is seen before the pool of its prompt), then the trials in file order, one at a time, with a pause before each new sitting; a saved answer cannot be changed. After each saved topic trial that asks who wrote a text, it asks whether the rater had seen either text before, and after the last item whether they looked the study up (Amendment 2g) and, a Grantee only, how often they remembered the real reply: never, a few times, about half the time or most of the time (Amendment 2k item 5); a rater is finished only when the page says "All done", since `progress` counts items, not these questions. `progress` prints counts per rater code, never a choice. The Owner cannot read saved ratings until the analysis commit is recorded (next paragraph).

Once the analysis script (`rating_score.py`) is committed, record its commit, export the ratings, get the key back from the trusted person and score. `release` is written once and cannot be changed; it is a record, not a technical barrier, since the Owner administers the database. `export` is refused before it and writes `{rater_id, trial_id, choice, confidence}` (a topic trial against the Owner's writing also has `seen`: yes, no, unsure or null) and `{rater_id, pool_id, ranking}` lines, and the covariate answers apart, with `looked_up` (true, false or null when not answered) and `remembered` (never, few, half, most, or null when not answered and for a stranger). **If a rater withdraws after an export**, do `withdrawal.md`, section 6: the site has already erased their answers, and your copies are still to be cleaned. The rating notice promises this. **Rating closes at `release`:** from then on the page saves no answer and says "Rating has closed. Thank you." to every rater who has not finished, so release only when every rater has finished or will not. **Never commit the exports** (`ratings.jsonl`, `covariates.jsonl`, `rating_trials/`, reports made from them) or the key (`rating_key/`, `rating_key_returned.jsonl`), to the private data repo either (checked at the start of this step).


```bash
python -m splinter.eval.rating_site release --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --analysis-commit "$(git -C PASTE_PUBLIC_CHECKOUT log -1 --format=%H -- core/src/splinter/eval/rating_score.py)"
python -m splinter.eval.rating_site export --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --out "$PRIV/ratings.jsonl" --covariates-out "$PRIV/covariates.jsonl"
```

Then score (`--covariates` adds the exploratory Spearman correlations of the two covariate answers with per-rater accuracy, no p-value, and `rater_lookups`, the number of raters who said they looked the study up; and, for Amendment 2k item 5, `rater_remembered`, the Grantees' answers, with `H1_without_remembering_raters` and `H1b_without_remembering_raters`, which leave out those who answered half or most, keep those who gave no answer, go in no Holm family and take no minimum of raters). H1 needs at least 5 Grantees with 20 completed trials in both A0 and A3: with fewer the report keeps its figures, gives `p_one_sided` 1.0 and a `rule`, and that 1.0 is what `holm` takes. A trial whose reply gave itself away is in every accuracy as spotted, and never counts towards the 20 (Amendment 2o item 1): `given_away_trials` counts them per arm, and `H1_shown_trials_only_sensitivity` and `H1b_shown_trials_only_sensitivity` leave them out; `H1_baseline_given_away_left_out_sensitivity` counts those of A3 and leaves out those of A0 (all in no Holm family). If H1 passes only with the main count, the paper says so in the same sentence. `real_against_reply_descriptive` says per arm, without a test, how often the real reply is the longer one (a tie counts half) and how often the two are in different main scripts, over every Grantee style trial of the files; a withdrawn rater's stripped trials are counted apart. `H1t_not_recognised_sensitivity` repeats H1t on the topic trials whose rater had seen neither text; it goes in no Holm family. The report's `by_relationship_class_descriptive` holds H1's accuracies by relationship class, and `--manifest` with `--expect-sha256` adds `by_style_pool_descriptive` (H1 and H4 by style pool), joined by item id to the manifest the key was built from: descriptive, no test, and a cell of fewer than 3 raters is not shown. The scorer refuses a key whose sha256 differs from the one in the trial files' headers, and prints counts and bounds only; its report is a new private file. Then Holm over each family, from one member list in the code: each report's `primary_family_input` and `secondary_family_input` give the p-values (H1 here, H2a in step 18's `h2a.p_value`, H3a and H3b in step 24, H2b in step 19, H5 and H5b in step 26, H6a and H6b in the B arms' report). A member not passed is put in at p = 1 and listed under `not_run`; a name that is not a member of the family is refused. The secondary family also needs `--rating-report`, which names H4's strata. H1t's p is in the rating report's `secondary_family_input`; with no topic trial it is listed as not run and stays at p = 1.

Take the value from the file named below the commands and set it in this shell:

```bash
export FLAGGED_SHA=PASTE_FLAGGED_IDS_SHA256_FROM_LAPTOP_TRAINING_STEP_3
```

Then:

```bash
python -m splinter.eval.rating_score score --trials "$PRIV/rating_trials/trials_g1.jsonl" --trials "$PRIV/rating_trials/trials_g2.jsonl" --key "$PRIV/rating_key_returned.jsonl" --ratings "$PRIV/ratings.jsonl" --covariates "$PRIV/covariates.jsonl" --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --flagged-items "$PRIV/voice_export/overlap_flagged_items.txt" --expect-flagged-sha256 "$FLAGGED_SHA" --report-out "$PRIV/rating_score.json"
python -m splinter.eval.rating_score holm --family primary --p H1=0.01 --p H2a=0.02 --p H3a=0.03 --p H5=0.04
python -m splinter.eval.rating_score holm --family secondary --rating-report "$PRIV/rating_score.json" --p H2b=0.02 --p H3b=0.03 --p H5b=0.04
```

`$FLAGGED_SHA` is `flagged_ids_sha256` in `$PRIV/voice_export/overlap.json` (`laptop-training.md` step 3), here and in the `h2a` command below. With it `score` also writes `H1_without_flagged_items_sensitivity`: H1 on the trials whose item was not flagged, with the trials left out per arm (Amendment 2i item 5; in no family). `--flagged-items` needs `--manifest`, so that an id of another freeze is refused.

(Pass one `--trials` per rater file; the two above are the pattern. The `holm` values are placeholders: read H1's from `rating_score.json`.)

After a failed gate in step 17c, run step 18's `fallback-score` again with `--holm-alpha`, the four options `--manifest`, `--expect-sha256`, `--flagged-items` and `--expect-flagged-sha256` as in the command below, and `--report-out "$PRIV/h2a_human_holm.json"` in place of that command, and give that file to step 28's `--h2a`.

H2a's upper bound is reported at its Holm level (Amendment 1c item 5). `holm --family primary` prints a `level` for every member: score H2a again with its own, here 0.0125 as a placeholder. The same `--extractions-out` file is read back, so nothing is sent to the extractor or judged again. `--manifest`, `--expect-sha256` and `--records` add the rate by relationship class (`by_relationship_class_descriptive`, descriptive; a class of fewer than 3 Counterparts is not shown).

```bash
python -m splinter.eval.s9_grader h2a --results "$PRIV/results_a3.jsonl" --extractions-out "$PRIV/extractions.jsonl" --check-sheet "$PRIV/h2a_check_sheet.jsonl" --check-key "$PRIV/h2a_check_key.jsonl" --holm-alpha 0.0125 --manifest "$PRIV/frozen.json" --expect-sha256 "$SHA" --records "$PRIV/records.jsonl" --flagged-items "$PRIV/voice_export/overlap_flagged_items.txt" --expect-flagged-sha256 "$FLAGGED_SHA" --report-out "$PRIV/h2a_holm.json"
```

**Done when:** `build` exits 0, prints `"lost"` and `"given_away"` (copy both into the addendum) and `"raters"` equal to the roster's line count and a `key_sha256` equal to `sha256sum` of the key file; every trial file's first line carries that `key_sha256`; `grep -c '"arm"' "$PRIV"/rating_trials/*` prints 0 for every file; the key file has been handed over, the trusted person's `sha256sum` of their copy equalled `key_sha256`, and the Owner's copy is deleted; and, after the analysis commit, `score` exits 0 (exit 2 with `refusing to score` means the wrong key) and writes `$PRIV/rating_score.json` with `H1`, `H1b`, `H4`, `H7`, `H8`, `H1t`, `H4_own_writing` and `primary_family_input`, and `holm --family primary` and `holm --family secondary` exit 0, each with every member of its family and a `not_run` list that holds only hypotheses that did not run.

**The estimation model (after scoring; it decides nothing).** `correct ~ arm + position + (1 | rater/item)` (preregistration §5) is fitted with R's lme4 (GPL, 2 or later) on the scorer's inputs. Install R, then in R `install.packages(c("lme4", "jsonlite"))`; nothing is added to the Python environment. Run the two commands from the public checkout's root:

```bash
python -m splinter.eval.mixed_model export --trials "$PRIV/rating_trials/trials_g1.jsonl" --trials "$PRIV/rating_trials/trials_g2.jsonl" --key "$PRIV/rating_key_returned.jsonl" --ratings "$PRIV/ratings.jsonl" --out "$PRIV/mixed_model.csv"
Rscript core/src/splinter/eval/mixed_model.R "$PRIV/mixed_model.csv" "$PRIV/mixed_model.json"
```

(Pass every rater's `--trials`, as for `score`; the export refuses a file set that does not match the key.) The report names the step of the registered simplification order it kept, why the earlier ones were left, and that the rater:item intercept is left out when no rater rated an item twice. Report its `H1_wald` beside H1's t test; if they disagree, the t test decides. **Done when:** both commands exit 0 and `mixed_model.json` has `coefficients`; if R cannot be run, report the model as not run (Amendment 1r).

## Step 28. Make the results tables

One Markdown file with the tables of the paper's section 6, from the reports of the steps above. **It computes no statistic**: every number is a scorer's, and the primary and secondary Holm steps are the family code's (`rating_score.holm_family`) on the reports' `*_family_input`, so the `holm` commands of step 27 are not needed for it. It reads the fields it prints by name and nothing else, so no rater, item or text reaches the file. Name every report: one that was never made is printed as "not run" with the reason. The A3 audit's report is step 5a of `laptop-training.md`.

First the counts that no scorer holds, and the freeze-guard check (`splinter.eval.data_counts`; aggregates only). `--traces "$PRIV"` reads every results file there whose rows hold `evidence_ids`; each `--export` is a training or preference export folder. Leave out the flags of a step that never ran (the elicitation, the diary, the exemplar bank, B3's `export_b3`, W1's `w1_export`). It reads the withdrawals and the leak flags of the chat turns (never a replay's) from the database `DATABASE_URL` names; `--owner-id` and `--claims-json` give both. No step plants a canary in the real data, so `--canary` is left out and the table says "not checked" for it.

```bash
python -m splinter.eval.data_counts --frozen "$PRIV/frozen.json" --expect-sha256 "$SHA" --coverage "$PRIV/coverage" --ingested "$PRIV/ingested.jsonl" --elicited-records "$PRIV/elicited.jsonl" --expect-elicited-sha256 "$ELICITED_SHA" --elicitation-closed "$ELICIT_CLOSED" --retest "$PRIV/retest.jsonl" --diary "$PRIV/diary" --exemplar-bank "$PRIV/exemplar_bank.json" --exemplar-answers "$PRIV/exemplar_answers.jsonl" --heldout-manifest "$PRIV/heldout_manifest.json" --owner-id "$OWNER_ID" --claims-json "$PRIV/owner_claims.json" --traces "$PRIV" --export "$PRIV/voice_export" --export "$PRIV/export" --export "$PRIV/export_b3" --export "$PRIV/w1_export" --out "$PRIV/data_counts.json"
```

**Done when:** it exits 0 and prints `"freeze_guard_passed": true`, and `blocks` names `leak_flags` beside `withdrawals`. In the file, `leak_flags.grantee` holds the turns and, for every flag kind and outcome, the turns with it (0 when there is none), or `null` when the counted turns come from only one or two friends; `unknown_flags` is 0 (otherwise the deployed service wrote a flag this code does not know: find out which before publishing). Exit 1 means the report was written and the freeze guard failed: stop (it names the files with a hit), and record a deviation before any table is published. Exit 2 wrote nothing and says which input it refused.

```bash
python -m splinter.eval.results_tables --data-counts "$PRIV/data_counts.json" --rating "$PRIV/rating_score.json" --h2a "$PRIV/h2a_holm.json" --h2b "$PRIV/h2b.json" --mqa "$PRIV/mqa_score.json" --mqa-kappa "$PRIV/mqa_kappa.json" --abstain-kappa "$PRIV/abstain_kappa.json" --probes "$PRIV/probes_score.json" --decisions "$PRIV/decisions_score.json" --decisions-b "$PRIV/decisions_b_score.json" --audit "$PRIV/audit/seed0/report.json" --w1-audit "$PRIV/w1_audit/report.json" --mixed-model "$PRIV/mixed_model.json" --freeze-counts "$PRIV/freeze_counts.json" --dev-counts "$PRIV/dev_counts.json" --qa-counts "$PRIV/qa_counts.json" --abstain-manifest "$PRIV/abstain_manifest.json" --opinion-counts "$PRIV/opinion_counts.json" --h2a-a3o "$PRIV/h2a_a3o.json" --h2a-validation "$PRIV/h2a_validation.json" --h2a-missed "$PRIV/h2a_missed.json" --decisions-sensitivity "$PRIV/decisions_sensitivity.json" --leak-audit "$PRIV/leak_audit.json" --real-decisions "$PRIV/real_score.json" --habit-probe "$PRIV/habit_score.json" --out "$PRIV/results_tables.md"
```

The last seven reports are optional (A3o's H2a and the missed facts in step 18, the instrument's validation in step 17c; the sensitivity run, the leak audit, the real Decisions and the habit probe in step 26): a path with no file is printed as "not run". So is `--counterpart`, step 24b's report of the second sample, which is left off the line above so that no command there names both samples' files; add it if you made it.

It refuses a sensitivity run given as a main decision report or made without the ids the leak audit flagged, an `--h2a` report made by another route than the validation report names (after a failed gate it must be `h2a_human_holm.json`), a report whose numeric field holds text, and an existing `--out`. The file holds aggregates and each input's sha256, so it may be copied to the public repository; read it first.

**Done when:** it exits 0, `reports_missing` names only reports that were not made (with the reason known to you), and every hypothesis in the tables has a verdict or "not run".

## What this runbook cannot rehearse

`test_freeze_rehearsal.py` runs this runbook's own command lines in order, on one synthetic dataset, from step 10's opinion prompts to step 27's scores (steps 3 to 13 run through the same CLIs with smaller sizes); models, APIs and every step a person does are stand-ins.

- W1's adapter (arms W1 and W2, H10a): step 25's commands export, train and audit it, and the rehearsal runs them with a fake trainer and a fake text model. The real 4B model has trained and generated with both adapters on a Modal A10 capped at 12 GiB, on invented text (`scripts/modal_verify_claims.py --checks w1_beside_a3`, 2026-12-21): peak 8.97 GiB allocated, 9.53 reserved. The laptop itself has not been tested.
- Real Records: the strata counts, whether T qualifies, the relationship-class map's coverage, the size of `unclassified` and `no_query`.
- Real models: download sizes and times, the winner, whether it ties.
- The question-drafting model's output on real Records: cost against the cap, how many drafts overlap their Record, how many the Owner edits or rejects, and the Owner's review time (steps 7 to 9; the rehearsal used a fake client and filled the review file by script).
- The Anthropic API: replay cost and wall-clock time, rate limits, the step-down level, the H2a instrument's output on real replies.
- Postgres at scale: re-embed time against the hosted database over the Owner's connection.
- The topic-drafting model's output on the Owner's real writing, and how the live Twin's style pool, which holds chat messages only (documents and posts never enter a pool), shapes its replies to a `style_topic` prompt.
- The Owner's labels: the rehearsal writes the grading sheets, then fills them by script with synthetic labels to run `mqa_score`; how long about 1,600 real labels take (320 answerable items by A3 and A2, 320 must-abstain items by A3, A1 and A1o, before the H10a probes and the relabel sample; about 13 hours at 30 seconds each, a guess) and how the Owner's second pass agrees with the first are not rehearsed. The evaluation index's build time and memory on the real corpus (it embeds every blocked unit on the laptop when the memory-QA run starts) are not measured.
- H10a's probes (step 25): the probe-drafting model's output on real Records, and whether the Owner can really verify an absence from one Record and their memory. The elicitation arms (steps 25 and 26) are rehearsed on synthetic Records with a fake text backend (`test_freeze_rehearsal.py`): what a real adapter writes, how often it breaks the A or B format, E3's real added-token count, whether the passive pool is large enough for Clen's filler (a run reports `short` per item when it is not), and how long all the arms take on the laptop or on Modal are not.
- Arm A2's replay on real data: its speed (it generates the memory-QA items a second time) and whether the base model without the adapter follows the prompt template at all are not rehearsed beyond a fake backend.
- The must-abstain items (H3a): the Owner's own historical-state and pre-knowledge questions (the rehearsal has none), and how many to write. Arm A1 is built, runs on A3's model and adapter and carries the Self-model brief (steps 11 and 17), and A1o is the same prompt with Claude (Amendment 2e).

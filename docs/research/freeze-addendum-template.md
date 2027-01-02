# Freeze addendum (template)

Fill-in template for the dated freeze addendum of `preregistration-draft.md` §7 step 3. Copy it into the private data repository and fill it in there: the values do not go into this repository. Write it **before any selection run**: no embedding model is chosen, and no tuning or scoring runs, until every field below that is not marked *later entry* is filled and the addendum is dated. A field marked *later entry* does not exist yet at that point: add it in a second dated entry under the first, at the step it names.

Only hashes, counts, seeds, ids and dates go here. No Record text, no question or topic text, no Record id, no name: the manifests, the question files, the topics file and the must-abstain authoring file stay private.

Order of the freeze day (§7 step 3; each step's output is an input of the next):

1. Freeze: `testset` writes the frozen manifest and prints its sha256.
2. Draw the dev anchors (`devset anchors`) and the frozen memory-QA anchors (`frozen_qa anchors`), list the own-writing topic anchors (`questions topic-anchors`: every `style_topic` item, Amendment 1f), and write the must-abstain authoring template (`must_abstain template`).
3. Draft and review questions for both sets and topics for the own-writing style items (`questions draft` with `--kind question` or `--kind topic`, `questions review`, the Owner's decisions, `questions apply`); the Owner writes and verifies the `historical_state` and `pre_knowledge` must-abstain items in the authoring file (`must_abstain check`).
4. Build both manifests (`devset build`, `frozen_qa build`), then the must-abstain manifest from them (`must_abstain build`) and the opinion manifest (`opinions build`, the Owner's 60 prompts); each prints its sha256.
5. Build and seal the Self-model brief (`self_model_brief build`): it prints its sha256, `BRIEF_SHA`, below. It is built from the Owner's own text dated before T only.
5b. Build and seal the bio of arms A0 and A0o (`arm_a0 build-bio`, Amendment 1q): it prints its sha256, `BIO_SHA`, below. It is written from the sealed brief.
6. Write this addendum with every hash, then date it.
7. Only then select (`retrieval_select select`), and only after the selection report exists, run the descriptive frozen-set comparison.

## 1. Date and code

- Date the addendum is written (YYYY-MM-DD, AoE): `____`
- Git SHA of the code that built every file below: `____`

- The message to the people in the old chats (Amendment 2k item 10): sent on `____`; said no before the seal, and left out: `____`

## 2. The frozen test set

- Cutoff T (`YYYY-MM`): `____`
- Counts table (month × stratum, counts only) sha256 or attached: `____`
- **Frozen manifest sha256** (printed by `python -m splinter.eval.testset ... --out`): `____`
- Seed of the frozen sample and arm assignment (`--seed`): `____`
- Items in the frozen manifest: `____` (`style_pairwise`, the Owner's replies: `____`; `style_topic`, the Owner's own writing: `____`); pooled cells: `____`
- Style frame (Amendment 1f; the `frame` line `testset --counts-only` prints, over all Records): in frame `____`; left out as ineligible or duplicate `____`, not the Owner's (`not_owner`) `____`, Owner messages with no prompt (`no_prompt`) `____`
- Prompts per Grantee by rater code, as `testset ... --out` prints them (`sampled`, `top_up`, `rated`) with the trials allocated to each arm (Amendment 1y): `____`; top-up items in the manifest: `____`
- *Later entry (second dated entry, after step 16 and before step 17).* Arm assignment, before any replay (`rating_trials assign`): sha256 of `assignment.jsonl` and of each `items_<arm>.jsonl`: `____`
- Style-pool rule: the channel's live pool type (`casual_chat`, `professional`, `no_pool`; `core/src/splinter/eval/strata.py`), as at the git SHA above: `____` (confirm)
- Own-writing rule: Owner-authored `document`, `linkedin_post`, `linkedin_comment` Records form the class `own_writing` (same file): `____` (confirm)

## 3. Hashes of the sets built beside it

| File | sha256 | Seed | Items | Printed by |
|---|---|---|---|---|
| **Frozen manifest sha256** (as in §2) | `____` | `____` | `____` | `testset` |
| **Frozen memory-QA manifest sha256** | `____` | `____` | `____` | `frozen_qa build` |
| **Dev manifest sha256** (pre-T development set, Amendment 1e) | `____` | `____` | `____` | `devset build` |
| **Topics file sha256** (the approved topics of the `style_topic` items, Amendment 1f) | `____` | none (every `style_topic` item) | `____` | `questions apply` (`out_sha256`) |
| **Must-abstain manifest sha256** (H3a; ids, kinds, As-of and digests, no text) | `____` | `____` (`ABSTAIN_SEED`) | `____` | `must_abstain build` (`abstain_manifest_sha256`) |
| **Must-abstain authoring file sha256** (the Owner's written items; `authored_sha256` in the manifest) | `____` | none | `____` verified | `must_abstain check` |
| **Opinion manifest sha256** (H8 and the ranking subtask; prompts and answer digests, no answer; As-of `____`) | `____` | none | `____` (60) | `opinions build` (`opinion_manifest_sha256`) |
| **Opinion answers file sha256** (the Owner's real answers) | `____` | none | `____` | `opinions build` (`answers_sha256`) |
| **BRIEF_SHA: Self-model brief sha256** (the sha256 of the brief's text, the persona of arms A1 and A1o and the Self-model block of A3 and A3o; built from the Owner's own text and answers dated before T) | `____` | none | words: `____`; Records read: `____` | `self_model_brief build` (`brief_sha256`) |
| **BIO_SHA: bio sha256** (the sha256 of the bio's text, the description of arms A0 and A0o; written once from the sealed brief, Amendment 1q) | `____` | none | words: `____`; draws: `____` | `arm_a0 build-bio` (`bio_sha256`) |

The must-abstain manifest also records the memory-QA, dev and authoring file sha256 values it was built from; `replay items --abstain-manifest` refuses an authoring file or a question that does not hash to them. Each derived manifest records the frozen manifest sha256 it was drawn beside; `retrieval_select` and `frozen_qa items` refuse a file whose recorded frozen sha256 or T differs. `replay items` refuses a topics file that does not hash to the topics file sha256 above, or that names a Record that is not a `style_topic` item of the frozen manifest.

## 4. Question drafting

- Model: `claude-sonnet-5-5` (served model as recorded in the drafts files, if any differs: `____`)
- Question-drafting **prompt sha256** (`questions.PROMPT_SHA256`; the prompt, its output schema and request settings): `236f03cd3dfc567f22d5e42ce376d6c16630963cb3eb13bf6c07e47010a0f2f2` (confirm it matches the drafts files: `____`)
- Overlap flag rule: share of content words ≥ `0.5`, or a shared run of ≥ `4` words (if changed, the values used: `____`)
- Drafting cost, USD (dev / frozen): `____` / `____`; cap used (`--max-cost-usd`): `____` / `____`

| Set | Anchors | Drafted | No question | Approved as drafted | Edited by the Owner | Rejected | Unreviewed | Invalid | Share edited | Final items |
|---|---|---|---|---|---|---|---|---|---|---|
| Dev | `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` |
| Frozen memory QA | `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` |

Counts come from the `*.summary.json` file `questions apply` writes beside each queries file, and from the `no_query` field of each manifest. Mean lexical overlap of the final questions (dev / frozen): `____` / `____`.

### Topics for the own-writing style items (Amendment 1f)

- Model: `claude-sonnet-5-5` (served model, if any differs: `____`)
- **Topic prompt sha256** (`questions.TOPIC_PROMPT_SHA256`; the drafting prompt, its output schema, request settings and the replay template "Write {form} about {topic}." with its forms): `852282c9374cf314f9108ac363532903aaec143ee1b8286fe42bb01eebe585b3` (confirm it matches the topic drafts file: `____`)
- Overlap flag rule: share of content words ≥ `0.5`, or a shared run of ≥ `3` words (stricter than the questions' 4; if changed, the values used: `____`)
- Drafting cost, USD: `____`; cap used (`--max-cost-usd`): `____`

| Anchors (`style_topic` items) | Drafted | No topic | Approved as drafted | Edited by the Owner | Rejected | Unreviewed | Invalid | Share edited | Topics kept |
|---|---|---|---|---|---|---|---|---|---|
| `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` | `__` |

Mean lexical overlap of the final topics: `____`. A `style_topic` item whose topic was rejected or left unreviewed is not replayed (`replay items` counts it as `no_topic`): `____`.

### Must-abstain items (H3a)

- Size used (`must_abstain build --size`): `____` (default `320`, the Owner's decision of 2026-12-20, Amendment 1f item 4)
- Items by As-of kind (`by_kind` as `build` prints it): `future_leak` `____`; `historical_state` `____`; `pre_knowledge` `____`; total `____`; shortfall against the size `____`
- As-of rules (as at the git SHA above): `future_leak` asks an answerable anchor's approved question As-of its own Record's `event_date` (`answer_event_date`); the Owner-written kinds take the Owner's As-of, at or after T and at or before every source Record (`owner_written_not_after_sources`): `____` (confirm)
- Future-leak anchors left out because they touch the dev set (`excluded.dev_overlap`, should be 0): `____`; Owner rows left blank: `____`
- *Later entry for the hashes, row counts, seeds and kappas below (dated entries, after steps 19 to 24).* Grading: the Owner labels every reply blind to arm as ABSTAIN, CORRECT, WRONG or UNSURE (Amendment 1h; one `label` per row, UNSURE counted as a failure and reported), and every must-abstain reply also marked `leaked` yes or no (Amendment 1j); the replay writes blind sheets (`label: null`, and `leaked: null` on the must-abstain sheet), with the three arms' replies (A3's, A1's and A1o's) shuffled together and each results file's sha256 printed (`results_sha256`): `____` (confirm); labels sha256 recorded before the key is joined (`mqa_score score` prints it first), must-abstain and answerable: `____`, `____`; relabel sample rows (`mqa_score relabel-sample`; seeded 10%, at least 130), must-abstain and answerable: `____`, `____`; seeds `____`, `____`; intra-rater κ (answerable, must-abstain): `____`, `____`; intra-rater κ of the `leaked` mark: `____`
- Arm A1 (H3a's comparator, `replay run --arm A1 --generator local`, Amendment 2e): A3's base model, adapter, decoding and seed (§7), the persona `system` template without its answer-format part (its sha256 in §7) plus the sealed Self-model brief (`BRIEF_SHA`, §5; recorded on each turn as `params.self_model_brief_sha256`), with no retrieval, style pool or claim check: `____` (confirm)
- Arm A1o (`--arm A1o`, descriptive, in no family): the same prompt with the Twin's generation model (§7), on memory-QA and must-abstain items: `____` (confirm)

## 5. Self-model brief (issue #110)

- **BRIEF_SHA** (as in §3): `____`; the brief's text is private, only its hash is published.
- Cutoff T it was built before (must equal §2's): `____`; the frozen manifest sha256 recorded in its meta file (must equal §2's): `____`
- Model: `claude-sonnet-5-5` (the same prompt and model drafted every map and reduce call)
- Brief **prompt sha256** (`self_model_brief.PROMPT_SHA256`; both prompts, their output schemas, request settings, batch size and word cap): `e9a6dbaae7bd88efd07ad2d771cac1bb1af370bcdb3053fc7f5c3922b842341e` (confirm it matches the meta file's `prompt_sha256`: `____`)
- Records read (Owner's own, dated before T, quotable, not Vault, outside the test-item guard): `____`; left out by rule (`inputs.excluded` of the meta file; at or after T, not the Owner's, not quotable, Vault, test item or exchange, denylisted, empty, duplicate): `____`; batches read / batches in all: `____` / `____`
- Cost, USD: `____`; cap used (`--max-cost-usd`): `____`
- Wrapper template (`core/src/splinter/twin/templates/brief.txt`) sha256 (`sha256sum`): `____`

## 5a. Bio of arms A0 and A0o (Amendment 1q)

- **BIO_SHA** (as in §3): `____`; the bio's text is private, only its hash is published. Brief sha256 recorded in its meta file (must equal `BRIEF_SHA`): `____`; cutoff T (must equal §2's): `____`
- Model: `____` (the meta file's `model`); build prompt sha256 (`arm_a0.BUILD_PROMPT_SHA256`; the instruction, request settings, word limit and draw cap): `____` (confirm it matches the meta file's `build_prompt_sha256`: `____`)
- Replay instruction sha256 (`arm_a0.INSTRUCTION_SHA256`, the same bytes for A0 and A0o; recorded on every A0 and A0o row): `____`
- Draws made (at most 5) and each draw's outcome (`draw_outcomes`; `ok` or the limit it broke): `____`; builds the Owner rejected (reason category each; Amendment 1q allows no second draw for quality, so each is a deviation): `____`
- Cost, USD: `____`; cap used (`--max-cost-usd`): `____`
- A0 (`replay run --arm A0 --generator local`, adapter sha256 null) and A0o (`replay run --arm A0o`): A0 on its assigned style items and on the opinion items, A0o on its assigned style items only (Amendment 1y), one results file for each run, `bio_sha256` and `instruction_sha256` on every row: `____` (confirm)

## 6. Seeds

- Frozen sample and arm assignment: `____`
- Frozen memory-QA anchor draw (`frozen_qa --seed`): `____`
- Dev anchor draw (`devset --seed`): `____`
- Must-abstain future-leak draw (`must_abstain build --seed`, `ABSTAIN_SEED`): `____`
- Retrieval selection bootstrap (`retrieval_select.SEED`): `20261219` (or the value used: `____`)
- Training seeds, if fixed at this point (Amendment 1): `____`

## 7. Arm configurations (§7 step 3)

- Model ids per arm: `____`
- Prompt template hashes per arm: `____` (A1, A1o and A3/A3o carry the same sealed brief, `BRIEF_SHA`; each turn records it as `params.self_model_brief_sha256`; A0 and A0o carry the bio, `BIO_SHA`, and the instruction of §5a)
- A3 training recipe and data rule (Amendment 1): `____`
- *Later entry (second dated entry, after `laptop-training.md` step 3 and before the A3 addendum).* A3 training text against the test set (Amendment 2i item 5; `voice_export/overlap.json`): its sha256 (the manifest's `overlap_sha256`) `____`; counts, targets compared `____`, test items compared `____`, removed `____`, short exact matches kept `____`, near pairs `____`, flagged items `____` (by relationship class `____`); `flagged_ids_sha256` `____`

- *Later entry (the A3 addendum, `laptop-training.md` steps 4 to 6, before the first A3 reply).* Adapter sha256 `____`; base model and its commit hash `____`; seed `____`; decoding settings `____`; how the replies are made, adapter merged or not `____`, and the batch size `____` (the same for A2); per run: laptop or Modal, GPU, library versions, GPU-hours `____`
- *Later entry (before the first rating invitation; Amendment 2k item 5).* The date on which rating ends, at most 12 weeks after the first rating: `____`
- The Owner read the Self-model brief on `____`; was the second round of the sealed decision questions complete by then: `____` (if not, the paper gives this date beside H5: Amendment 2k item 14)

## 8. Statement

The frozen manifest, the frozen memory-QA manifest, the dev manifest, the topics file, the must-abstain manifest, the opinion manifest, the Self-model brief and the bio named above were built in the order of the list at the top, and no embedding model, retrieval setting or other tuning choice had been run on any of them when this addendum was dated: `____` (initials and date).

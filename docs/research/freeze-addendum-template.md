# Freeze addendum (template)

Fill-in template for the dated freeze addendum of `preregistration-draft.md` §7 step 3. Copy it into the registration's addendum (not into this repository with values: the values are written where the registration is posted). Write it **before any selection run**: no embedding model is chosen, and no tuning or scoring runs, until every field below is filled and the addendum is dated.

Only hashes, counts, seeds, ids and dates go here. No Record text, no question text, no Record id, no name: the manifests and the question files stay private.

Order of the freeze day (§7 step 3; each step's output is an input of the next):

1. Freeze: `testset` writes the frozen manifest and prints its sha256.
2. Draw the dev anchors (`devset anchors`) and the frozen memory-QA anchors (`frozen_qa anchors`).
3. Draft and review questions for both sets (`questions draft`, `questions review`, the Owner's decisions, `questions apply`).
4. Build both manifests (`devset build`, `frozen_qa build`); each prints its sha256.
5. Write this addendum with every hash, then date it.
6. Only then select (`retrieval_select select`), and only after the selection report exists, run the descriptive frozen-set comparison.

## 1. Date and code

- Date the addendum is written (YYYY-MM-DD, AoE): `____`
- Git SHA of the code that built every file below: `____`

## 2. The frozen test set

- Cutoff T (`YYYY-MM`): `____`
- Counts table (month × stratum, counts only) sha256 or attached: `____`
- **Frozen manifest sha256** (printed by `python -m splinter.eval.testset ... --out`): `____`
- Seed of the frozen sample and arm assignment (`--seed`): `____`
- Items in the frozen manifest: `____`; pooled cells: `____`

## 3. Hashes of the sets built beside it

| File | sha256 | Seed | Items | Printed by |
|---|---|---|---|---|
| **Frozen manifest sha256** (as in §2) | `____` | `____` | `____` | `testset` |
| **Frozen memory-QA manifest sha256** | `____` | `____` | `____` | `frozen_qa build` |
| **Dev manifest sha256** (pre-T development set, Amendment 1e) | `____` | `____` | `____` | `devset build` |

Each derived manifest records the frozen manifest sha256 it was drawn beside; `retrieval_select` and `frozen_qa items` refuse a file whose recorded frozen sha256 or T differs.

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

## 5. Seeds

- Frozen sample and arm assignment: `____`
- Frozen memory-QA anchor draw (`frozen_qa --seed`): `____`
- Dev anchor draw (`devset --seed`): `____`
- Retrieval selection bootstrap (`retrieval_select.SEED`): `20261219` (or the value used: `____`)
- Training seeds, if fixed at this point (Amendment 1): `____`

## 6. Arm configurations (§7 step 3)

- Model ids per arm: `____`
- Prompt template hashes per arm: `____`
- A3 training recipe and data rule (Amendment 1): `____`

## 7. Statement

The frozen manifest, the frozen memory-QA manifest and the dev manifest named above were built in the order of the list at the top, and no embedding model, retrieval setting or other tuning choice had been run on any of them when this addendum was dated: `____` (initials and date).

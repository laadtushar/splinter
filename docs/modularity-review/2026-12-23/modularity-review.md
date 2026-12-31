# Modularity Review

**Scope**: the whole of Splinter at commit `9d44589`: the Python packages under `core/src/splinter`, the database migrations, the web app, the scripts, and the import script kept in the private data repository
**Date**: 2026-12-23
**Since then (same day)**: issue 3 is closed (the web app's tests read the service's own replies), and of issue 1 the import now refuses a conversation already stored under another name; the rest is open in [issue 126](https://github.com/laadtushar/splinter/issues/126). The text below describes the commit above.

## Executive Summary

Splinter builds a Twin that answers as one real person at a given date, and runs a pre-registered study of how well it does so. Its [modularity](https://coupling.dev/posts/core-concepts/modularity/) needs attention in three places; the live core itself is in good shape. The most important finding is that two separate programs do the same import job and give the same message different ids, so mixing them stores every message twice. The live service also depends on the study's code and on the study's test set, and the web app copies the service's reply format by hand with nothing checking the copy. Only the import finding is urgent, because the December exports are about to be imported and freeze day fixes the message ids for good.

**How to read the claims.** `[Certain]` means a check was run for this review and its result read. `[Likely]` and `[Guessing]` mean what they say. The tests used invented messages.

## Coupling Overview

| Integration | [Strength](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | [Distance](https://coupling.dev/posts/dimensions-of-coupling/distance/) | [Volatility](https://coupling.dev/posts/dimensions-of-coupling/volatility/) | [Balanced?](https://coupling.dev/posts/core-concepts/balance/) |
| --- | --- | --- | --- | --- |
| Private import script -> Ingestion and Privacy | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), written twice | High: two repositories, no shared test | High until the December imports are done, then again with each new Owner | **No** (issue 1) |
| Live Twin core -> Evaluation | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) and [Model](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Low today; grows when the study closes and the product goes on | High | **Not for long** (issue 2) |
| Web app -> Twin core | [Contract](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), but copied by hand | High: another language, another deployment | High | **No** (issue 3) |
| Ingestion, Voice and Evaluation -> shared file helpers | [Contract](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Low | Low | Tolerable (issue 4) |
| Twin conversation <-> Record store | [Model](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Low | High | Yes |
| Database rules <-> Record store | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Medium | High | Yes, held by tests on a real database |
| Evaluation -> Twin conversation | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Low | High until the analysis is done | Yes |
| Voice <-> Evaluation | [Model](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Low | High until the analysis is done | Yes |
| Results tables -> scorers | [Contract](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) (JSON reports) | Low | High until the analysis is done | Yes |

Volatility is judged from what the business is likely to need, not from commit counts. Twin conversation, the Record store, Access and the learners are the [core subdomain](https://coupling.dev/posts/dimensions-of-coupling/volatility/): the part that makes Splinter different, so it keeps changing. Import and privacy are [supporting](https://coupling.dev/posts/dimensions-of-coupling/volatility/): needed, but not what sets Splinter apart. Supporting parts usually change little. These do change, because FR-1.1 promises more sources and each new Owner brings their own.

## Issue 1: Two programs import messages, and they disagree

**Integration**: private import script -> Ingestion and Privacy
**Severity**: Critical

### Knowledge Leakage

The public command (`python -m splinter.ingestion`) and the private script share the parsers, the name search and the sensitivity judges. Each then has its own version of the steps around them: grouping messages for the judge, naming each conversation, applying consent, writing the rows and counting coverage. This is [functional coupling](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) through duplicated rules, and it is implicit: neither program mentions the other's rules.

Three rules already differ `[Certain]`:

| Rule | Public command | Private script |
| --- | --- | --- |
| Name of a conversation | a Pseudonym (`ingestion/cli.py:375`) | the source's code and a number |
| Whose names are hidden | people in this import, plus any lists passed with `--names` | everyone known from every source |
| Fresh export of a chat already imported | has no access to the stored labels; reuses a saved judge reply only for an identical request | keeps the stored labels and judges only new messages |

The conversation name is part of the message id (`privacy/process.py:131`), so the first difference changes every id.

### Complexity Impact

A person importing a chat has to know which program made the stored copy. Nothing says so when they choose wrongly, which makes the outcome [unpredictable](https://coupling.dev/posts/core-concepts/complexity/). Checks run for this review:

- One invented chat of 5 messages through both programs: the same text and the same authors, and **0 of 5 ids in common** `[Certain]`.
- The same 5 invented messages loaded under the two kinds of conversation name: the database held **10**. Loading one version twice added nothing, as FR-1.3 requires `[Certain]`. No conversation is doubled in the real store today: all of it came from the private script (research log, 2026-12-23).
- A person known only from another chat, mentioned twice: the private script hid the name both times. The public command, run without `--names`, left it in both times `[Certain]`.

### Cascading Changes

- A change to how conversations are named, how consent is applied or how the judges are called has to be made twice, in two repositories. The [distance](https://coupling.dev/posts/dimensions-of-coupling/distance/) is the largest in the project: no test covers both programs.
- Issue #48 describes the December imports with the public command's `--coverage` option, while the private notes describe the private script. Following the issue for a chat that is already stored would store it twice.
- After freeze day the test set holds message ids, so the way conversations are named can never change again for this Owner.

### Recommended Improvement

Do this in two steps, because the freeze is close.

1. **Before the next import: one route and a guard.** Say in issue #48 and the runbook that the private script is the only route for this Owner until the freeze. Make `splinter.store.load` refuse a file when most of a conversation's messages are already stored under another conversation name. It should look at whole conversations, because a short reply such as "ok" can honestly appear in two chats in the same minute. *Done on 2026-12-23* (`freeze_input.refuse_doubled`).
2. **Before a second Owner: one program.** Move the missing rules (names from all sources, label reuse, the Owner's name answers, conversation naming) into the public package behind one entry point. The private repository then keeps only settings and lists. The conversation name must stay a setting, so stored ids do not change. Done when importing every stored source again adds 0 messages. *Label reuse done on 2026-12-31, by another way than the private script's: the public command saves every label (`--judge-labels`). The rest is open.*

**Trade-off.** Two programs live side by side for longer. In return, no newly moved import code touches data the study can collect only once. Merging them now would be cleaner but riskier.

## Issue 2: The live service depends on the study

**Integration**: live Twin core -> Evaluation
**Severity**: Significant

### Knowledge Leakage

Two kinds of study knowledge sit inside the live service.

- **A study rule decides what the product may do.** Friend chat (`twin/ask.py:192`) and the review queue (`twin/review.py:78`) open only when a frozen test set is loaded. The learning export (`feedback/build.py:73`) and voice training (`voice/export.py:213`) also need that set to hold items. This is [functional coupling](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), and for the study it is right: friends must not chat before the freeze.
- **The live search is written in the study's package.** `store/postgres.py` and `store/retrieval.py` take the code that cuts conversations into searchable pieces and merges search results from `eval/retrieval_bench.py`. Sharing one copy is right, because the study must measure the search people really use. The arrow points the wrong way: the product should own that code and the study should borrow it.

In all, eight files of the live side import the study's `FrozenTestSet` `[Certain]`.

### Complexity Impact

One condition, "is a test set loaded?", carries three meanings: the study is protected, friends may chat, and learning may run. Someone who changes one must hold all three in mind. An empty test set shows the confusion: **friend chat opens, but the learning export and voice training both refuse** `[Certain]`. An Owner who is not in a study could chat with friends but could never teach the Twin.

### Cascading Changes

- A second Owner with no study needs a made-up test set, or changes in four places.
- Improving the live search means editing a file named as a benchmark, which the test-set builder also uses. A change made for the product would move the study's test set too.
- Today the [distance](https://coupling.dev/posts/dimensions-of-coupling/distance/) is low: one package, one developer, one deployment. It grows once the paper is done, because the study should then stay still while the product goes on changing. The [volatility](https://coupling.dev/posts/dimensions-of-coupling/volatility/) of the live side stays high throughout.

### Recommended Improvement

1. **Now, with no change in behaviour:** add a test that lists today's imports from live packages into `eval` and `voice`, and fails when a new one appears. The dependency can then only shrink. *Done on 2026-12-23* (`core/tests/test_live_imports.py`).
2. **After the analysis is recorded, or before the first Owner without a study:**
   - Move the cutting and merging code into the Record store, and let the benchmark import it. There is still one copy, so the study still measures the real search.
   - Give the live side a small [contract](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) of its own, "may this message be used?", which the study's test set fulfils.
   - Replace "is a test set loaded?" with a plain setting for whether friend chat is open. A study keeps today's strict rule by also setting "a test set is required".

**Trade-off.** Step 2 edits the live path, so it should not happen between the freeze and the last replay, when every arm must run on the same code. Until then the cost is a confusing dependency, not a wrong result.

## Issue 3: The web app copies the service's reply format by hand

**Integration**: web app -> Twin core
**Severity**: Significant

### Knowledge Leakage

The web app reaches the service only through versioned HTTP routes, which is the [contract coupling](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) ADR 0004 asks for. The contract is not written down once, though. Python builds each reply by hand, and `web/lib/twin-api.ts` describes the same replies again by hand. Some rules are repeated as well: the 4,000-character limit is in `twin/app.py:151` and `Chat.tsx:187`, and the three reasons for a thumbs-down are in the service, the web app and the database. Knowledge that must match but is not linked is implicit, which makes this contract stronger coupling than it looks.

### Complexity Impact

The two test suites share nothing `[Certain]`. The web tests use invented replies typed into the test files. If the service renames a field, its own tests are updated, the web tests still pass, and the page fails only for a real user. The web app also accepts replies without checking them: `data as RatingState` (`twin-api.ts:208`) checks one field and trusts the rest.

No mismatch exists today: every field name the web app uses is one the service writes `[Certain: compared by name, not by type]`.

### Cascading Changes

- 8 of the 10 commits that changed the web app also changed the Twin core `[Certain]`. The two really do move together.
- The [distance](https://coupling.dev/posts/dimensions-of-coupling/distance/) is high: another language, and a separate deployment (Vercel and Cloud Run) that can be out of step for a while.
- The rating page carries the most risk. Friends and strangers rate each item once, so a silent mismatch there loses study data that cannot be collected again.

### Recommended Improvement

Make the contract one shared file. The Python tests already produce real replies for each route: let them save one example per reply shape to a JSON file, and fail when the file is out of date. The web tests then read those examples instead of invented ones. Do this before any rater is invited. Closed on 2026-12-23, by `web/__tests__/service-replies.json`.

**Trade-off.** One generated file to keep in the repository. A full API description with generated TypeScript types would also check types, but needs a new tool and a rewrite of the routes, which four small pages do not justify yet.

## Issue 4: General file helpers live in unrelated packages

**Integration**: Ingestion, Voice and Evaluation -> `feedback/export.py` and `eval/questions.py`
**Severity**: Minor

### Knowledge Leakage

The check that stops private files being written into the public repository lives in the preference-learning export (`feedback/export.py:123`) and appears in 28 files. The helper that writes private files lives in the question builder (`eval/questions.py:282`) and appears in 23. Neither has anything to do with its package. This is [low cohesion](https://coupling.dev/posts/core-concepts/balance/): unrelated things kept together.

### Complexity Impact

To check a path, the import command loads the preference-learning code. A reader reasonably asks why, and finds no reason.

These helpers also add to a loop. Seven of the eight packages (all but `learners`) depend on each other in a circle `[Certain]`. The helpers are not the main cause, though. Moving six groups of shared code, these helpers included, was simulated for this review, and five packages still formed a loop `[Certain]`. Most of that loop is the deliberate closeness of the Twin, the store and the study.

### Cascading Changes

Few. Both helpers are small and their rules are settled, so their [volatility](https://coupling.dev/posts/dimensions-of-coupling/volatility/) is low and the imbalance is tolerable.

### Recommended Improvement

Move both into one small module, for example `splinter/private_files.py`, the next time either needs a change. **Trade-off**: about fifty import lines change for tidiness alone, so it is not worth a change of its own before the freeze. *Done on 2026-12-23* (`splinter/private_files.py`): three faults in these helpers gave the reason.

## Checked and left alone

- **Twin conversation and the Record store** import each other and often change together. That is [high cohesion](https://coupling.dev/posts/core-concepts/balance/): strong coupling at a short distance, chosen in ADR 0004. Splitting them would make things worse.
- **Database rules and the Record store** repeat some rules in SQL and in Python. The database tests apply the real migrations to a real Postgres, so the two are tested together.
- **Evaluation and the Twin** are closely tied on purpose: the study has to run the same path people use.
- **Results tables** read other tools' reports by field name, which looks fragile. Their tests run the real scorers and read what those write, so a renamed field fails a test.
- **The Claude models** are named in seven files. The provider is a [generic subdomain](https://coupling.dev/posts/dimensions-of-coupling/volatility/) whose models change often. The study pins its models on purpose, so gather the names only when a second Owner needs other ones.

## Suggested order

| When | What |
| --- | --- |
| Before the next import | Issue 1, step 1: one route, and the guard against storing a chat twice |
| Before any rater is invited | Issue 3: shared example replies |
| Any quiet moment | Issue 2, step 1: the test that stops new imports from the study |
| After the analysis is recorded, or before a second Owner | Issue 1, step 2 and issue 2, step 2 |
| When next touched | Issue 4 |

---

_This analysis was performed using the [Balanced Coupling](https://coupling.dev) model by [Vlad Khononov](https://vladikk.com)._

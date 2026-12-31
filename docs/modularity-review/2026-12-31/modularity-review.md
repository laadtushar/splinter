# Modularity Review

**Scope**: the whole of Splinter at commit `2975f4c`: the Python packages under `core/src/splinter`, the database migrations, the web app, and the import script kept in the private data repository
**Date**: 2026-12-31
**Follows**: the [review of 2026-12-23](../2026-12-23/modularity-review.md). This one checks what became of its four issues and looks for new ones.

## Executive Summary

Splinter builds a Twin that answers as one real person at a given date, and runs a study of how well it does so. Its [modularity](https://coupling.dev/posts/core-concepts/modularity/) is better than eight days ago: two of the four earlier issues are closed and the other two are contained. The live core is in good shape. The most important finding is new: a message's id is made from its cleaned text, so improving the cleaning, or hiding one more name, gives the message a new id, and the sealed test set then no longer recognises it. Nothing is wrong today, because no test set is sealed yet, but one check is needed before freeze day.

**How to read the claims.** `[Certain]` means a check was run, or the code was read, for this review. `[Likely]` and `[Guessing]` mean what they say. The tests used invented messages.

## What became of the earlier issues

| Issue of 2026-12-23 | State |
| --- | --- |
| 1. Two programs import messages, and they disagree | Contained: storing one chat under two names is refused. The two programs remain (issue 2 below) |
| 2. The live service depends on the study | Contained: a test stops new imports, and there are as many as before, 18 lines (issue 3 below) `[Certain]` |
| 3. The web app copies the reply format by hand | Closed: both test suites read the same example replies |
| 4. File helpers live in unrelated packages | Closed: `splinter/private_files.py` |

## Coupling Overview

| Integration | [Strength](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | [Distance](https://coupling.dev/posts/dimensions-of-coupling/distance/) | [Volatility](https://coupling.dev/posts/dimensions-of-coupling/volatility/) | [Balanced?](https://coupling.dev/posts/core-concepts/balance/) |
| --- | --- | --- | --- | --- |
| Message cleaning -> everything that remembers a message id | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), implicit | High: sealed files, the database and trained models, made at different times | High | **No** (issue 1) |
| Private import script -> Ingestion and Privacy | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), partly written twice | High: two repositories, no automatic shared test | High until the December imports are done, then again with each new Owner | **No** (issue 2) |
| Live Twin core -> Evaluation | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) and [Model](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Low today; grows when the study closes | High | **Not for long** (issue 3) |
| One Owner's settings -> the separate commands | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), implicit | Medium: a file and several command lines | Low now, high with a second Owner | Tolerable for one Owner (issue 4) |
| Twin conversation <-> Record store | [Model](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Low | High | Yes |
| Evaluation -> Twin conversation | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Low | High until the analysis is done | Yes |
| Database rules <-> Record store | [Functional](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) | Medium | High | Yes, held by tests on a real database |
| Web app -> Twin core | [Contract](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), checked by shared examples | High: another language, another deployment | High | Yes |

Volatility is judged from what the project is likely to need, not from commit counts. Twin conversation, the Record store, Access and the learners are the [core subdomain](https://coupling.dev/posts/dimensions-of-coupling/volatility/): the part that makes Splinter different, so it keeps changing. Import and privacy are [supporting](https://coupling.dev/posts/dimensions-of-coupling/volatility/): needed, but not what sets Splinter apart. Supporting parts usually change little. These do change, because each export brings lines nobody had seen before and FR-1.1 promises more sources.

**Assumptions.** One developer and one Owner until the paper is done; a second Owner later. If a second Owner comes before the paper, issues 3 and 4 move up.

## Issue 1: Cleaning a message changes who it is

**Integration**: message cleaning (parsers, name lists, address rules) -> the sealed test set, the live database and trained models
**Severity**: Critical

### Knowledge Leakage

A Record's id is a hash of its source, conversation name, author, time and **cleaned text** (`privacy/process.py`, `new_hash`). So the id quietly depends on every cleaning rule and on every name on the Owner's lists. The sealed test set knows its items only by that id (`eval/testset.py`, `FrozenTestSet.blocks`). This is [functional coupling](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), and it is implicit: nothing in the cleaning code says that a sealed file depends on its exact output.

### Complexity Impact

Two rules that are each right break each other: "clean the text better" and "never show a test item". The person changing a parser has no reason to think of the test set, so the outcome is [unpredictable](https://coupling.dev/posts/core-concepts/complexity/).

A check on invented messages with a real Postgres, where the only change was one more name on the list to hide `[Certain]`:

| Step | Test item blocked? | Found by the Twin's search? |
| --- | --- | --- |
| Test set sealed on the first import | Yes | No |
| Imported again with one more name, loaded, old copy removed (`store.load`, then the removal `store.prune` uses) | **No** | **Yes**, when it stands alone in its exchange |

When a neighbour in the same exchange kept its id, search still left the exchange out, but reading the message by its id gave it back `[Certain]`. The check used the word search only; the search by meaning relies on the same id check `[Certain: code read]`.

### Cascading Changes

- **It happens often.** Most rewrites of the stored messages since the last review gave some of them new ids. The counts are in the research log, entry of 2026-12-31.
- **After freeze day it can still happen.** A person who takes their consent back after the freeze means a new import (`docs/runbooks/withdrawal.md`, section 9). With `--keep-labels` alone the private script stops if stored messages went missing. With `--renamed`, the route after a name change, new ids are expected and accepted `[Certain: code read]`.
- **What is already safe.** Voice training refuses to run when a sealed writing-style item is missing from the messages (`voice/export.py`, `style_test_items`). Drawing the memory questions has a similar check. The live service, the loader, `prune` and the embedding job have none `[Certain: code read]`.
- **What would go wrong.** The Twin could find the real answer to a test question while being tested on it, or a friend could be shown a sealed message. The study's numbers would look better than they are, with no error. How many items one change would touch is not known; most changes touch few messages `[Likely]`.

### Recommended Improvement

1. **Before freeze day: one shared check.** Move the "is every sealed item still here?" test that Voice already has to a place every program can use, covering all kinds of item. Then make the loader, `prune`, the embedding job and the live service refuse to go on when a sealed item or neighbour is missing. Messages of a person who withdrew are the one allowed reason, named on the command line and counted (this fits [issue 251](https://github.com/laadtushar/splinter/issues/251)).
2. **Also before freeze day: write the rule down.** After the freeze, the messages are written again only with the import code of freeze day. The runbook should note that commit.
3. **Before a second Owner: an id that does not depend on cleaning.** Make it from the raw message with the Owner's secret key, so that cleaning can improve freely. The key matters: a plain hash of a short raw message could be guessed.

**Trade-off.** The check can stop a legitimate import after the freeze, and someone must then look. That is the point of it. Changing the ids themselves (step 3) is cleaner, but for this Owner it would give every stored message a new id just before the freeze, for a risk the check already covers.

## Issue 2: Two programs still import messages

**Integration**: private import script -> Ingestion and Privacy
**Severity**: Significant (was Critical; the worst outcome is now refused)

### Knowledge Leakage

The parsers, the name search, the judges and the coverage report are shared. The steps around them are still written twice, which is [functional coupling](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) through repeated rules. Both programs have grown since the last review `[Certain]`. What only the private script knows now includes:

- how a person's withdrawal is applied to an import;
- stopping when a chat holds a new name with no consent recorded;
- which names count when two people share one;
- reading a newer export without paying to judge old messages again (the public command gained its own way later the same day, in [#266](https://github.com/laadtushar/splinter/pull/266)).

It also copies details of the public code: the marks that replace a phone number, email or address, and how many messages around each one the judge is shown.

### Complexity Impact

The first two rules protect people, and they are missing from the program that a second Owner would be given. Someone reading only the public command would believe that it is the whole import. The private import scripts' 43 tests pass against today's public code `[Certain]`, but only because someone ran them by hand: neither repository runs them automatically.

### Cascading Changes

- The [distance](https://coupling.dev/posts/dimensions-of-coupling/distance/) is the largest in the project. When the public parser learned to drop lines that WhatsApp and LinkedIn write themselves (#262, #264), the private script needed a matching change the same day to keep its privacy labels `[Certain]`.
- A renamed function or a new marker in the public code passes every check there and breaks the next real import.
- The next real imports are the December exports ([issue 48](https://github.com/laadtushar/splinter/issues/48)), which are the study's test period.

### Recommended Improvement

1. **Before the December imports:** run the private script's tests automatically in the private repository, against the public repository's main branch, once a day and on each change there. They took about ten seconds here and need no real data and no key.
2. **Before a second Owner:** move the four rules above into the public package behind one entry point, starting with the two that protect people. The private repository keeps settings and lists. The conversation name stays a setting, so stored ids do not change. Done when importing every stored source again adds 0 messages.

**Trade-off.** Step 1 finds a break but does not prevent it. Merging now would be cleaner, but it would put newly moved code between the study and data it can collect only once.

## Issue 3: One switch still means five things

**Integration**: live Twin core -> Evaluation
**Severity**: Significant

### Knowledge Leakage

The live service asks one question, "is a test set loaded?", and takes five decisions from it `[Certain: code read]`:

1. friends may chat (`twin/ask.py`);
2. the review page is open (`twin/review.py`);
3. the index that protects the Vault is required (`twin/serve.py`);
4. the alert mails are required (`twin/serve.py`);
5. feedback may be exported for learning (`feedback/build.py`, which also wants the set to hold items).

This is [functional coupling](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/) to a study rule. The live search also still takes its cutting and merging code from the study's benchmark file, `eval/retrieval_bench.py`.

### Complexity Impact

Two of the five are safety rules for friends. They hang on a file that exists only because there is a study. Anyone who opens friend chat another way for an Owner with no study must know to turn both on by hand.

### Cascading Changes

- An Owner without a study needs a made-up test set, or changes in each of these places.
- Improving the live search means editing a study file that also builds the test set.
- The [distance](https://coupling.dev/posts/dimensions-of-coupling/distance/) is low today: one package, one developer. It grows when the paper is done, because the study should then stay still while the product, whose [volatility](https://coupling.dev/posts/dimensions-of-coupling/volatility/) is high, goes on changing.

### Recommended Improvement

Unchanged from the last review: wait. After the analysis is recorded, or before the first Owner without a study:

- add a plain setting, "friend chat is open", that carries the two safety rules with it; a study also sets "a test set is required";
- move the cutting and merging code into the Record store and let the benchmark import it;
- give the live side its own small [contract](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/), "may this message be used?", which the test set fulfils.

**Trade-off.** All of this edits the path every arm of the study must share, so doing it between the freeze and the last replay would cost more than it saves. The test in `core/tests/test_live_imports.py` keeps the problem from growing until then.

## Issue 4: One Owner's settings have to be repeated by hand

**Integration**: the Owner's configuration file -> import, training and export commands
**Severity**: Minor

### Knowledge Leakage

A person's language now lives in a private folder that the live service reads from their configuration file. Three commands do not read that file (`splinter.ingestion`, `splinter.voice.elicitation_export`, `splinter.feedback.export`) and must be told the same folder again. Without it they use the English and romanised Hindi word lists **with no warning** (`docs/REPLICATE.md` says so). The countries whose phone numbers are hidden are not in the configuration file at all, only on the command line. The private import script states neither and relies on the defaults, which are right for this Owner. This is implicit [functional coupling](https://coupling.dev/posts/dimensions-of-coupling/integration-strength/): one fact, several places, nothing comparing them.

### Complexity Impact

Someone running an import must remember what the configuration file already knows. If they forget, a message with a password in another language can be stored, and nothing says so.

### Cascading Changes

None for this Owner, whose languages and countries are the defaults, so the [volatility](https://coupling.dev/posts/dimensions-of-coupling/volatility/) is low today. A second Owner who writes another language meets it on the first command.

### Recommended Improvement

Before a second Owner: put the countries in the configuration file next to the language folder, and let the three commands take the Owner's id and read both from there. A flag that disagrees with the file is refused.

**Trade-off.** The commands stop working without a configuration file. That is a small cost for real data; the invented-data example in the guide needs a sample file.

## Checked and left alone

- **Twin conversation and the Record store** import each other. That is [high cohesion](https://coupling.dev/posts/core-concepts/balance/): strong coupling at a short distance, chosen in ADR 0004.
- **Evaluation and the Twin** are the most connected pair in the code, on purpose: the study has to run the path people use.
- **Evaluation's own files** borrow a few private helpers from each other and list the study's arms in several places. They sit in one package, the lists differ because the plan gives each measure its own arms, and the package stops changing when the paper is done.
- **The web app and the service** are tested on the same example replies since the last review. The 4,000-character limit and the three reasons for a thumbs-down are still typed on both sides; neither has a reason to change soon.

## Suggested order

| When | What |
| --- | --- |
| Before the December imports | Issue 2, step 1: run the private script's tests automatically |
| Before freeze day | Issue 1, steps 1 and 2: the shared check and the written rule |
| After the analysis is recorded, or before a second Owner | Issue 1, step 3; issue 2, step 2; issue 3; issue 4 |

---

_This analysis was performed using the [Balanced Coupling](https://coupling.dev) model by [Vlad Khononov](https://vladikk.com)._

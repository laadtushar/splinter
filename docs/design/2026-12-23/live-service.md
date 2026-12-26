# The live service: load, failure and growth

Written 2026-12-23, against `main` at `5d6b3be`. It covers what the other design documents leave out: how much work the live Twin must do, what happens when a part of it fails, how it is recovered, and what changes when there is more than one Owner. Requirements, data model and routes stay where they are: [requirements](../../REQUIREMENTS.md), [architecture](../2026-12-05/architecture.md), and the Twin conversation spec ([issue 65](https://github.com/laadtushar/splinter/issues/65)). Nothing here is deployed yet ([issue 104](https://github.com/laadtushar/splinter/issues/104)).

Tags: **[Certain]** checked by running it or by reading the code or the vendor's page on 2026-12-23; **[Likely]** inferred; **[Guessing]** not checked.

## In short

- The design has far more capacity than the study needs. No queue, cache or second region is worth adding.
- It is weak when something goes wrong. It had six gaps, and the first one would have stopped the service from starting at all. They were tracked in [issue 213](https://github.com/laadtushar/splinter/issues/213).
- All six gaps were closed in code on 2026-12-23. The daily backup (gap 5) starts once the live database exists and the Owner has set its two secrets. All three candidate search models fit the 8 GiB instance.

## What it must do

| Need | Value | Where it is set |
|---|---|---|
| Callers | One Owner and a few invited Grantees and raters | spec 65, sections 1 and 12 |
| Expected load | About 50 turns a day | spec 65, section 9 (an estimate) |
| Most it accepts | 40 turns a day per Grantee, 200 per Owner, 60 requests a minute per address | spec 65, section 12; `twin/ratelimit.py` |
| Spend | USD 75 a month, cheaper model at 80%, Grantees paused at 100% | spec 65, section 9 |
| Longest wait | 180 seconds, start-up included, then the platform closes the connection | `scripts/deploy_owner.sh` |
| Being offline | Accepted: the free database pauses when idle and is restored by hand | spec 65, section 12, item 1 |

## One reply, and what it waits for

```
Browser
  | POST /v1/ask                                          limit: 180 s, start-up included
  v
Twin core (Cloud Run: 2 vCPU, 8 GiB, 4 turns each, at most 2 instances)
  |-- Postgres: Grant, consent, spend so far              limit: 10 s to connect, 15 s a statement
  |-- Claude Haiku: search words                          limit: 100 s for all Claude calls together
  |-- own CPU: embed the question, one at a time          0.25 to 0.37 s measured
  |-- Postgres: retrieve Records                          limit: 15 s a statement
  |-- Claude Opus: write the reply      \
  |-- Claude Haiku: check each claim     }  at most twice   limit: what is left of the 100 s
  |-- Claude Haiku: find untagged claims/  (if switched on)
  |-- Claude Haiku: sensitive detail?   /  (a friend's or rater's reply only)
  |-- Postgres: write the turn and its cost               a failed turn's cost gets a row of its own
  v
Reply
```

**Capacity.** Two instances of four turns are 8 turns at once. If all 200 permitted turns came in one hour and each took 30 seconds [Guessing], 1.7 would run at once on average. Each running turn holds one database connection, so the service needs at most 8 of the 60 the free database allows.

## Six gaps

Each was found by running the code or by comparing it with the vendor's documentation.

| # | What was found | Evidence | Rule that closes it |
|---|---|---|---|
| 1 | **The service cannot start with its default search model.** It downloads the model at every start. On Cloud Run, files a container writes [use its memory](https://docs.cloud.google.com/run/docs/container-contract#filesystem). | [Certain on a stand-in] The same download and load, capped at 4 GiB with the library versions the image installs, was killed for lack of memory with `bge-m3`. The other two candidates loaded but used 3.8 of the 4 GiB before the web server. With newer libraries and 8 GiB, `bge-m3` peaked at 5.3 GiB. One further run failed because the download itself did. | The model is built into the image at its pinned revision, and the instance has 8 GiB. **Closed in code, 2026-12-23.** CI starts the image with no network and a tiny model. Measured in the real image with the web server running and one text embedded: 2.8 GiB that must stay in memory for `multilingual-e5-large-instruct` and `Qwen3-Embedding-0.6B` (peak with files 4.3 GiB), 0.7 GiB plus up to 2.1 GiB of weights used straight from their file for `bge-m3`. |
| 2 | **None of the service's own log lines are written.** Turn times, costs, pauses and failed alerts all go through `log_event`, and no code switches that logger on. | [Certain] Started the way the image starts it, a test service handled a request and wrote 0 event lines. | Events go to standard output, which Cloud Run [collects](https://docs.cloud.google.com/run/docs/logging). **Closed in code, 2026-12-23.** One JSON line per event. Nobody has read one in Cloud Logging yet. |
| 3 | **Money spent on a failed turn is not counted.** The cost is written only with a finished turn, so the monthly ceiling does not see it. The study's three reply runners (replay, decisions, probes) have the same gap: a failed item's cost is left out of `--max-cost-usd`. | [Certain] Five turns whose paid reply could not be used made 5 paid calls and added USD 0.00 to the record. The runners were read, not run. | A cost is recorded when it is spent, whether or not the turn finishes. **Closed in code, 2026-12-23** (`twin/paid.py`, `twin.failed_turn`). |
| 4 | **The parts wait longer than the whole.** One call to Claude may wait 600 seconds with 2 retries, and connecting to the database has no limit, inside a request that is closed at 120. Cloud Run then [leaves the work running](https://docs.cloud.google.com/run/docs/configuring/request-timeout), so a friend who asks again pays twice. | [Certain] The library's defaults, `twin/serve.py` and `store/database.py`. | A turn has its own deadline, shorter than the platform's, and every call gets only the time that is left. **Closed in code, 2026-12-23**: 100 seconds for the Claude calls of one turn, 15 for a database statement, 10 to connect. |
| 5 | **Up to a week of ratings can be lost, and the backup is public.** The backup runs weekly. Its encrypted file is stored on the public repository, where [anyone signed in to GitHub can download it](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts). A copy taken that way never expires, so a Grantee who withdraws cannot be told when the last copy is gone. The spec asked for private storage. | [Certain] `.github/workflows/db-dump.yml`; spec 65, section 12, item 1. | The backup runs daily, and is kept in the private repository. **Closed 2026-12-23:** the job refuses a repository that is not private, and leaves out the search vectors so that 30 daily copies fit its free storage. |
| 6 | **Nobody is told when it breaks.** `/healthz` says "ok" without looking at the database, and no alert exists for errors. The page that should wake the service while a friend signs in (spec 65, section 12, item 4) was not built. | [Certain] `twin/app.py`; no wake-up call anywhere in `web/`. | One e-mail alert on server errors, and the sign-in page wakes the service. **Closed in code, 2026-12-23.** `scripts/alert_on_errors.sh` has to be run once for each deployment, and has not run against a real project. Every sign-in form wakes the service. `/healthz` still does not look at the database. |

**A second stop for spending.** The ceiling lives in the service's own code. A monthly [spend limit on the Claude workspace](https://platform.claude.com/docs/en/manage-claude/workspaces#setting-workspace-limits) that holds this Owner's key stops the spending even when the code is wrong. It costs nothing, and only the Owner can set it.

## Getting it back

| Lost | Comes back from | Work lost |
|---|---|---|
| Twin core or web app | The same image and settings, redeployed | None |
| Records and embeddings | The private repository, loaded and embedded again; Records added in the live app come back from the last backup | None from the repository; up to 1 day of Records added in the app |
| Transcripts, Grants, consent, ratings | The last backup (`docs/runbooks/restore.md`) | Up to 1 day |

Ratings matter most: they decide the main hypothesis, and a friend's first reaction to a reply cannot be collected twice.

## Growing past one Owner

Each Owner has their own database, service and web project, from one Dockerfile and one set of migrations (ADR 0004). The image holds the search model, so Owners with different models get different images.

| Owners | What gives first | Change | Added cost a month |
|---|---|---|---|
| 1 or 2 | Nothing: the free database plan allows [2 active projects](https://supabase.com/pricing) | None | USD 0 plus Claude |
| 3, or the first paying customer | The free plans: a third database, and Vercel's free plan is for non-commercial use | Supabase Pro and a paid web plan | USD 25, plus about [USD 10](https://supabase.com/docs/guides/platform/compute-and-disk) for each further database, plus the web plan |
| About 10 [Guessing] | The Owner's time: `deploy/README.md` has 15 steps done by hand for each one | Script the deployment | Work, not money |
| Many more | One database each | Several Owners in one database. Every table already has `owner_id` with row-level security, and the tests run two Owners side by side | Less than one each |

Claude is likely to be the largest cost per customer: the spec estimates about USD 25 a month for one Owner.

## Choices, and when to look again

| Choice | Why | Look again when |
|---|---|---|
| No queue: a reply is written while the browser waits | One reply at a time per person; a queue adds a second service and a way to lose work | Replies regularly need more than the deadline |
| No cache beyond Claude's own | Two people rarely ask the same thing, and a cached reply could cross a Grant | Never for replies |
| Sleeps when idle | Free, and the wait is about 8 to 18 seconds plus Cloud Run's own | Friends complain, or a customer pays |
| One region, no standby | The Owner accepted outages | A customer is promised uptime |
| One stack per Owner | The strongest separation between people's private data | The third Owner |

## Not checked

- Nothing has run on the real Cloud Run, Supabase or Vercel. Start-up time, reply time and memory there are unmeasured.
- Memory while several people chat at once, and how Cloud Run counts files that are part of the image. The workflow "Measure image memory" measured each candidate search model with one text, on a GitHub machine.
- How long a whole reply takes. The 30 seconds above is a guess used only to show the spare capacity.

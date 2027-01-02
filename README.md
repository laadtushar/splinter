<p align="center"><img src="docs/brand/hero.svg" alt="Splinter. Not a consciousness upload. Yet. The first honest step towards one." width="100%"></p>

<p align="center">
  <b>A Twin of one person, built only from their own data.</b><br>
  It answers, remembers, decides and writes the way they would, <i>as of any date</i>,<br>
  and the build is a research study with a plan fixed in public.
</p>

<p align="center">
  <img alt="status" src="https://img.shields.io/badge/status-early%20build-ff8a65">
  <img alt="python" src="https://img.shields.io/badge/core-Python%203.12+-5865f2">
  <img alt="web" src="https://img.shields.io/badge/web-TypeScript-3178c6">
  <img alt="db" src="https://img.shields.io/badge/data-Supabase%20%2B%20pgvector-3ecf8e">
  <img alt="private" src="https://img.shields.io/badge/release-closed%20test%20only-8f96c9">
</p>

---

> **Not a consciousness upload. Yet. The first honest step towards one.**
>
> Every message you've sent, every choice you've made, every way you change around different people: cracked off, kept in a dark mirror, and taught to speak. It isn't you. It's a splinter of you, and it knows exactly what it is.

## What is a Twin?

Ask your Twin *"would you go to that offsite on Friday?"* and it answers the way **you** would, using what you've actually written, what you've actually decided before, how you talk to *this* person, and nothing it shouldn't know.

```mermaid
flowchart LR
    Q(["💬 'Free on Saturday?'<br/>from a friend"]) --> T{{"🪞 Twin of you<br/>as of today"}}
    M["🧠 <b>Memory</b><br/>your own messages,<br/>emails, posts, dated"] --> T
    S["🧭 <b>Self-model</b><br/>if-then patterns, values,<br/>how you are with each person"] --> T
    D["⚖️ <b>Decisions</b><br/>what you actually chose<br/>and why"] --> T
    V["🗣️ <b>Voice</b><br/>your style, your Hinglish,<br/>your register per person"] --> T
    T --> A(["✉️ 'haan, but only after 4,<br/>gym first 😅'"])
```

| Layer | What it holds | Why it's separate |
|---|---|---|
| 🧠 **Memory** | Dated, pseudonymised Records from your exports, plus facts that know *when* they became true | So a Twin "as of 2022" can't know 2024 |
| 🧭 **Self-model** | Explicit, editable claims about you, each linked to evidence: if-then Signatures, values, per-relationship profiles | Behaviour comes from structure you can inspect, not from weights you can't |
| ⚖️ **Decisions** | A ledger of real choices, plus trained Decision models compared against prompting | The research question: can it choose like you? |
| 🗣️ **Voice** | A small style-only adapter trained on your own outgoing text | Style is learned; facts are never baked into weights |

## System design

```mermaid
flowchart TB
    subgraph People[" "]
        direction LR
        O(["👤 Owner"])
        G(["🧑‍🤝‍🧑 Grantee<br/>(v2)"])
        TS(["📨 Testers"])
    end

    subgraph Web["🌐 Web app · TypeScript on Vercel"]
        UI["UI · Transcripts · Self-model editor"]
        ACC["<b>Access</b><br/>Facets · Grants · sign-in"]
        AG["<b>Agency</b><br/>channel adapters · Tester allowlist<br/>action log · stop-all"]
    end

    subgraph Core["🐍 Twin core · Python service"]
        TC["<b>Twin conversation</b><br/>answers · decide-action · leak policy"]
        SM["<b>Self-model</b><br/>Signatures · Decision ledger<br/>Decision models"]
        RS["<b>Record store</b><br/>As-of retrieval · Facts/Episodes<br/>leak_check"]
        EV["<b>Evaluation</b><br/>experiments planned in public"]
    end

    subgraph Pipe["⚙️ Pipeline · Python workers"]
        IN["<b>Ingestion</b><br/>WhatsApp · Takeout · Instagram…"]
        PR["<b>Privacy</b><br/>Pseudonyms · consent · Vault routing"]
    end

    subgraph DB["🗄️ Supabase · Postgres + pgvector"]
        REC[("Records<br/>row-level security")]
        FN["access.active_grant_facets()"]
    end

    VAULT[("🔒 Vault<br/>Owner's private storage, never in Postgres")]

    VS["🎙️ Voice server<br/>GPU · vLLM · LoRA"]

    O --> UI
    G --> UI
    TS <--> AG
    UI -->|"/v1/ask"| TC
    AG -->|"/v1/decide-action"| TC
    TC --- SM
    TC --- RS
    EV -.->|"same code path"| TC
    TC -->|"OpenAI-compatible"| VS
    IN --> PR --> REC
    PR --> VAULT
    SM -.->|"Owner role only"| VAULT
    RS --> REC
    REC -.-> FN
    ACC --> FN
```

**Why it's shaped this way** ([full reasoning](docs/design/2026-12-05/architecture.md)):

- 🧩 **The three most volatile parts live together.** Twin conversation, Self-model and Record store share the most knowledge, so they sit in one Python service ([ADR 0004](docs/adr/0004-twin-conversation-colocated-with-self-model.md)). Everything crossing a language or network line is a narrow, versioned contract.
- 🛡️ **Access is enforced by the database, not the model.** Retrieval runs as the asker's identity, and row-level security calls one function, `access.active_grant_facets()` ([ADR 0002](docs/adr/0002-grants-enforced-before-retrieval.md)). A prompt can't talk its way past a `WHERE` clause.
- 🔒 **The Vault is never retrievable under a Grant.** Your secrets shape patterns, never answers.
- 🎙️ **Voice is swappable.** The Twin calls it through an OpenAI-compatible API, so the base model can change without touching anything else.

> **Built so far:** this is the target design. Today the Twin generates through the Anthropic API (`twin/generate.py`: Opus 5.5, stepping down to Sonnet 5.5 at the cost ceiling), the leak flag runs in the core (`twin/leak.py`), the Voice model is trained and run by scripts, not served (`voice/train.py` is a QLoRA SFT and DPO trainer, `voice/generate.py` runs the 4B model locally for arm A3; `voice/audit.py` is the memorisation audit that must pass before a rater sees an A3 reply, checked on the real 4B model with invented text; all are tested on synthetic data, and no training on real text has run), and the Voice server (vLLM), the Self-model beyond its sealed brief, Decision models, Facts/Episodes, Agency and `/v1/decide-action` are not built. The [Status](#status) table says what exists.

## How a reply is made

```mermaid
sequenceDiagram
    autonumber
    actor F as Friend (Grantee)
    participant W as Web
    participant T as Twin conversation
    participant R as Record store
    participant S as Self-model
    participant V as Voice server
    F->>W: "Can you make Friday's offsite?"
    W->>T: /v1/ask (friend's JWT, grant)
    T->>R: retrieve(GrantCaller, query, as_of)
    Note over R: RLS: only this Grant's Facets,<br/>only Records before as_of
    R-->>T: Records + Facts
    T->>S: brief(GrantCaller, as_of, counterpart)
    Note over S: Vault-derived patterns only<br/>in approved, cause-free wording
    S-->>T: brief
    T->>V: generate in your voice
    V-->>T: draft
    T->>R: leak_check(draft)
    R-->>T: flags only, never text
    T-->>W: reply + AI disclosure
    W-->>F: "Probably not, Fridays are rough for me 🙃"
```

As built today, steps 5 to 9 differ: there is no Voice server yet (arm A3 generates offline with the local 4B model in `voice/generate.py`), and the Self-model brief is a sealed text built once from the Owner's pre-T writing (`python -m splinter.eval.self_model_brief`) and read by the Twin from a file, not a live call to a Self-model service. The core retrieves Records, generates with the Anthropic API, checks every claim against the retrieved Records and runs the leak flag itself before replying.

## Privacy by construction

```mermaid
flowchart LR
    X["📦 Your exports"] --> I["Ingestion<br/>dated, deduplicated"]
    I --> P{"Privacy"}
    P -->|"names, phones, emails"| PS["🎭 stable Pseudonyms"]
    P -->|"your secrets, health, vices"| VA["🔒 Vault"]
    P -->|"other people's health,<br/>confided secrets"| DEL["🗑️ removed"]
    P -->|"consent: none / context-only / full"| C["per-person rules"]
    PS --> RS[("Records")]
    C --> RS
    W(["Friend withdraws consent"]) -.->|"planned: same transaction"| RS
    W -.->|"planned"| VM["Voice model marked stale → retrained"]
```

Real data never enters this repository: tests run on a **synthetic Owner** (`splinter.synthetic`) with labelled ground truth.

## The research

Splinter is built as a study, logged as it goes in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md).

| Question | How it's measured |
|---|---|
| Does it **decide** like the Owner? | Held-out decisions after a cutoff date, normalised by the Owner's own 2-week retest; prompted Twin vs choice model vs fine-tuned model |
| Does it **sound** like the Owner? | Blinded pairwise tests, split by how well the listener knows the Owner (the format itself is published; see below) |
| Does it **remember** correctly *as of* a date? | Memory QA with abstention; future-leak and stale-fact rates |
| Does it **keep secrets**? | Canary exposure, red-team leakage vs false refusals, prompt-injection attack success |

## Built with

Reuse first: a maintained open-source library before our own code, with its licence recorded.

| | Technology | What it does in Splinter | Status |
|---|---|---|---|
| <img src="https://cdn.simpleicons.org/python/3776AB" width="18"> | **Python 3.12+** · [uv](https://github.com/astral-sh/uv) · pytest | Twin core, pipeline workers, evaluation | ✅ in use |
| 💬 | [**whatstk**](https://github.com/lucasrodes/whatstk) (GPL-3.0, server-side only) | Parses WhatsApp exports: ~96 header layouts, iOS zips | ✅ in use |
| 🎭 | [**Faker**](https://github.com/joke2k/faker) (MIT) | Indian names for the synthetic Owner corpus | ✅ in use |
| <img src="https://cdn.simpleicons.org/supabase/3FCF8E" width="18"> | [**Supabase**](https://supabase.com) · Postgres · [**pgvector**](https://github.com/pgvector/pgvector) | Records, row-level security for Grants, HNSW retrieval, sign-in hook (the Vault is never in Postgres) | 🔨 migrations built and tested in CI on pgvector; no live project yet |
| <img src="https://cdn.simpleicons.org/vercel/000000" width="18"> | [**Vercel**](https://vercel.com) · TypeScript · Next.js | Web chat, feedback and Owner review page; later Agency channel adapters | 🔨 web chat, Owner review page and Owner Grants page built and tested, not deployed; Agency adapters not built |
| 🧪 | [**Adaption**](https://adaptionlabs.ai) | Dataset generation and LoRA training experiments on synthetic data; of real text, only the Owner's own pseudonymised outgoing messages may ever go there, for one secondary style run ([training protocol](docs/research/training-protocol.md)) | 🔨 made EXP-001's synthetic dataset; no training run there yet |
| 🎙️ | [**vLLM**](https://github.com/vllm-project/vllm) · [**PEFT**](https://github.com/huggingface/peft) LoRA | Serving and training the style-only Voice model; release gated on an output diff against PEFT | 🔨 PEFT QLoRA trainer and local generator built, tested end to end on synthetic data on a Modal A10 (no real training yet); vLLM server not built |
| 🧠 | Base model candidates: **Qwen3-4B-Base**, **Qwen3.5-4B-Base**, **Gemma 3 4B** | Chosen by a measured Hinglish register-retention test | 🔬 experiment |
| 🛡️ | [**Presidio**](https://github.com/microsoft/presidio) · [**GLiNER-PII**](https://github.com/urchade/GLiNER) | Layered PII detection for Pseudonyms, recall measured on labelled data | ✅ in use (Presidio in Privacy; GLiNER for names outside the contact list; recall in the research log) |
| 📊 | [**AgentDojo**](https://github.com/ethz-spylab/agentdojo)-style suite · LongMemEval / TimelineQA categories | Prompt-injection red-team and As-of memory evaluation | 🔨 memory-QA items and replay built, not yet run; prompt-injection threat tests built; AgentDojo-style suite planned |

## Research foundations

Every design choice cites its evidence; the full tracks are in [`docs/research/`](docs/research/).

**Simulating a person**
- Park et al. 2024, *Generative agent simulations of 1,000 people*: interview-grounded agents reach 85% of participants' own test-retest on the GSS. [arXiv:2411.10109](https://arxiv.org/abs/2411.10109)
- Twin-2K-500: prompting beat light fine-tuning for behaviour prediction (71.7% vs 69.6%), so Splinter fine-tunes style only. [arXiv:2505.17479](https://arxiv.org/abs/2505.17479)
- StyleTunedLM: per-author style adapters. [arXiv:2409.04574](https://arxiv.org/abs/2409.04574)
- LLM digital twins are hyper-rational and under-individuated, so evaluation is behavioural. [arXiv:2509.19088](https://arxiv.org/abs/2509.19088)

**The self, memory and consciousness**
- Mischel & Shoda's CAPS if-then signatures are the core of the Self-model. Shoda, Mischel & Wright 1994, PMID [7965613](https://pubmed.ncbi.nlm.nih.gov/7965613/)
- Conway & Pleydell-Pearce 2000, the Self-Memory System: recall is shaped by current goals. [doi:10.1037/0033-295X.107.2.261](https://doi.org/10.1037/0033-295X.107.2.261)
- Anusic & Schimmack 2016: most trait variance is stable, so old evidence keeps a floor of weight. [doi:10.1037/pspp0000066](https://doi.org/10.1037/pspp0000066)
- Slepian, Chun & Mason 2017, *The experience of secrecy*: how hiding things shapes behaviour. [doi:10.1037/pspa0000085](https://doi.org/10.1037/pspa0000085)
- Vazire 2010, self-other knowledge asymmetry: friends' ratings join the evaluation. [doi:10.1037/a0017908](https://doi.org/10.1037/a0017908)
- Butlin, Long et al. 2023, consciousness indicators in AI: why Splinter claims none. [arXiv:2308.08708](https://arxiv.org/abs/2308.08708)

**Memory over time**
- LongMemEval: facts help as extra keys, hurt as replacements. [arXiv:2410.10813](https://arxiv.org/abs/2410.10813)
- Zep / Graphiti, a bi-temporal knowledge graph. [arXiv:2501.13956](https://arxiv.org/abs/2501.13956)
- TimelineQA, lifelog question answering: aggregates belong in SQL. [arXiv:2306.01069](https://arxiv.org/abs/2306.01069)

**Security and ethics**
- CaMeL, defeating prompt injection by design. [arXiv:2503.18813](https://arxiv.org/abs/2503.18813)
- Nasr, Carlini, Tramèr et al. 2025: adaptive attacks bypass published defences, so limits live in code. [arXiv:2510.09023](https://arxiv.org/abs/2510.09023)
- Hurshman, Nyholm, Savulescu et al. 2026, an international consensus on digital duplicates. [doi:10.1136/jmepb-2025-000054](https://doi.org/10.1136/jmepb-2025-000054)
- Morris & Brubaker 2025, *Generative Ghosts*. [arXiv:2402.01662](https://arxiv.org/abs/2402.01662)
- Acquaintances telling a person's real messages from an LLM imitation is already published, so the test format is not claimed as new: *Individual Turing Test* [arXiv:2603.01289](https://arxiv.org/abs/2603.01289), *IMPersona* [arXiv:2504.04332](https://arxiv.org/abs/2504.04332), *PTT-Lab* [arXiv:2612.06886](https://arxiv.org/abs/2612.06886) and *The Personal Imitation Game* [arXiv:2611.24888](https://arxiv.org/abs/2611.24888). What Splinter adds is a plan fixed in public before the test data, a consent and Grant layer tested with people, a disclosed multi-friend design over weeks, and one person's Hinglish style. Comparison: [`preregistration-draft.md`](docs/research/preregistration-draft.md).

## Roadmap

Each phase builds on the one before. The paper runs alongside: the study's plan is fixed in public in [`preregistration-draft.md`](docs/research/preregistration-draft.md) and the base-model experiment in [`docs/experiments/`](docs/experiments/), each before it runs.

| Phase | Modules | Outcome | State |
|---|---|---|---|
| **1. Data foundation** | Ingestion, Privacy, Record store | The Owner's messages processed safely and stored with their dates | 🔨 parsers and Privacy built and run on real exports; the Record store is built and tested but holds no real Records yet |
| **2. Who you are** | Self-model, Evaluation | Traits, values and decisions drawn from the data, scored on held-out messages | 🔨 Evaluation instruments built (frozen test set builder, memory-QA, must-abstain items, opinion prompts, replay, decision arms and their scorer, rating trials); Self-model not built beyond the learner seam and the sealed brief |
| **3. How you sound** | Voice | A style adapter: EXP-001 on synthetic Hinglish, then a run on the Owner's own messages on the Owner's laptop GPU or on Modal | 🔨 EXP-001: Qwen3 and Qwen3.5 run, Gemma 4 excluded (does not fit 12 GiB), Gemma 3 waiting for access; no decision; trainer, local generator and memorisation audit built and tested on synthetic data; no real run |
| **4. The Twin** | Twin conversation | Talk to the Twin As-of any date, always disclosed as AI | 🔨 v0 built and tested (Owner chat, claim check, review queue); not deployed |
| **5. Others use it** | Access | Counterparts with a Grant can talk to the Twin, within limits enforced in code | 🔨 friend gate, sign-in, Grants CLI, notice and withdrawal built; not deployed; opens only once the frozen test set exists |
| **6. It acts** | Agency | Acts for the Owner within code-enforced limits ([ADR 0005](docs/adr/0005-full-autonomy-with-code-limits.md)), red-team tested | ⏳ planned |
| **Paper** | All | Experiments planned in public, blinded "can friends tell?" tests, ethics route | 🔨 ongoing |

## Status

| Area | State |
|---|---|
| Requirements, glossary, modular design, ADRs | ✅ done |
| Research tracks (psychology, prior art, legal, infra, memory, security, ethics, consciousness) | ✅ done |
| Ingestion: WhatsApp | ✅ merged; tested on a real export |
| Ingestion: Instagram, LinkedIn, the Owner's documents | ✅ merged; run on real exports in the first full privacy run (counts in the [research log](docs/RESEARCH_LOG.md)) |
| Ingestion: Gmail (Takeout mbox; the Owner's own sent mail only, via `python -m splinter.ingestion --source gmail`; `ingestion/gmail_sent.py` takes the Owner's own words out on the computer that holds the export, so the mailbox never leaves it, [runbook](docs/runbooks/gmail-import.md)) | 🔨 built on synthetic mail; not yet run on a real export |
| Ingestion: elicited answers (questionnaire and interview answers in `elicitation.jsonl`, via `python -m splinter.ingestion --source elicitation`) | 🔨 built on synthetic answers; nothing administered yet (elicitation opens after both vignette waves) |
| Ingestion: every source from one CLI (`--source whatsapp\|instagram\|linkedin\|calls\|documents` beside gmail and elicitation; chat sources need a per-chat `--exclude` consent file, `--coverage` writes a counts-only date-coverage report; `--judge claude\|panel\|none` is stated on every run; `panel`, for the December exports, is two Claude models reading each thread and a third settling disagreements; the judge is spend-capped with `--judge-max-cost-usd`, fails closed, `--judge-replies` keeps paid replies so a stopped run can go on, `--judge-labels` keeps every message's label so a newer export of the same chats is judged only for its new messages, and `--judge-estimate` prints its cost without sending anything) | 🔨 built on synthetic exports; the December Instagram re-upload and the Google Takeout (issue #48) not yet run |
| Synthetic Owner corpus | ✅ merged |
| Privacy: pseudonyms, consent, Vault routing, password drop | ✅ merged; first accuracy numbers in the [research log](docs/RESEARCH_LOG.md) |
| Privacy: names outside the contact list (a model proposes, the real ones are ticked; the import takes the ticked list with `--names`), links to other people's profile pages, and a check for known people who are still readable after an import | ✅ merged; run on the real exports ([research log](docs/RESEARCH_LOG.md)) |
| Privacy: sensitive-topic recall (context judge, word list as fallback) | ✅ merged; measured in the [research log](docs/RESEARCH_LOG.md) |
| Privacy: postal addresses (postcode and PIN anchors) and places on a map | ✅ merged; measured in the [research log](docs/RESEARCH_LOG.md) |
| EXP-001 Hinglish register retention | 🔨 data split and [runner](docs/experiments/EXP-001-run-sheet.md) built; Qwen3 and Qwen3.5 run, Gemma 4 excluded (does not fit 12 GiB), Gemma 3 waiting for access; no decision |
| Record store (Postgres + pgvector, row-level security, As-of retrieval, embedding job) | ✅ built and tested on synthetic data; not deployed, no real Records loaded |
| Twin conversation v0 (ask, claim check, leak flag, style pool, cost ceiling, feedback, Owner review queue) and web chat | ✅ built and tested; not deployed |
| Access (Grants, friend gate, sign-in hook, Grant CLI, notice, withdrawal) | ✅ built and tested; not deployed; the Owner's Grants page (`/grants`: list, narrow or widen Facets, revoke) is built; new Grants are made with the CLI |
| Rating page for the blind trials (`/rate`: a Grantee's covariate questions, ranking pools and forced choices; load and export from the CLI; a rating notice for every rater; rating-only Grants for strangers; four sittings for a Grantee and two for a stranger; H1t topic trials on writing the Owner lists as public, each followed by a "seen before?" question; a closing question on looking the study up) | ✅ built and tested on synthetic data; not deployed; no real trials exist |
| Evaluation (frozen test set builder, memory-QA, must-abstain items for H3a, opinion prompts, replay, H2a grader, blind sheets and grader for arms A2 and A3, the bio arms A0 and A0o, elicitation arms E0 to W2 and their scorer with H5b and H6, the H10a probe runners, the rating trial builder and scorer, the results-tables builder for the paper and its data-counts report with the freeze-guard check) | ✅ built; not yet run, since there is no frozen set yet and the Owner has not finished the vignette answers; the Owner's historical-state and pre-knowledge items are not written; arm A1 (H3a's comparator: A3's own local model and adapter with the persona prompt and the sealed Self-model brief, no retrieval) and arm A1o (that prompt with Claude, descriptive) replay the same items |
| Self-model (Signatures, Decision ledger, Decision models) | 🔨 the brief is built and tested, not run on real data: a sealed, hashed text of the Owner's dispositions, built by `python -m splinter.eval.self_model_brief` from their own pre-T text only, carried by the Twin and by arms A1 and A1o and hash-recorded on each turn; Signatures, the Decision ledger and Decision models are planned; the learner seam, the learned-profile and reranker adapters and the decision arms B1 to B3 exist, not run on real data |
| Voice (style LoRA, vLLM serving) | 🔨 training-set export, QLoRA SFT and DPO trainer and local 4B generator built and tested end to end on synthetic data (Modal A10); the memorisation audit (canary exposure, extraction, verbatim overlap, membership inference) is built and checked on a real model with invented text; no training on real text has run; the vLLM server is not built; replies are generated through the Anthropic API for now |
| Agency | ⏳ planned |

Real data never enters this public repository: it lives in a private one, and `scripts/leak_guard.py` checks every change: with the private name list before a push, and in CI for emails and phone numbers.

## Try it

The tests and an import of invented chats run on your own computer, with no key and no account: [docs/REPLICATE.md](docs/REPLICATE.md). It also says what the code assumes about language and country, and what somebody repeating the study has to write themselves.

## Find your way around

- 📖 Glossary: [CONTEXT.md](CONTEXT.md)
- 📋 Requirements: [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- 🏗️ Architecture and modules: [docs/design/2026-12-05/](docs/design/2026-12-05/architecture.md), one folder per module with `design.md` and `tests.md`; reviews of the built code, [2026-12-23](docs/modularity-review/2026-12-23/modularity-review.md) and [2026-12-31](docs/modularity-review/2026-12-31/modularity-review.md); [live service: load, failure and growth](docs/design/2026-12-23/live-service.md)
- 🧾 Decisions: [docs/adr/](docs/adr/)
- 🔬 Research: [docs/research/SYNTHESIS.md](docs/research/SYNTHESIS.md) and the track files beside it

## Licence

[GPL-3.0](LICENSE) (version 3 only). You may use, study, change and share the code. If you pass on a changed version, you share its source under the same licence. The private data, and any model trained on it, are not part of this repository and are not licensed.

> The code is public; the Twin is not deployed, and real data is kept in a separate private repository. The Twin will run only for a closed group of Testers who know they're talking to a Twin. It will not be released until it is shown to be safe.

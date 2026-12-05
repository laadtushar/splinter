<p align="center"><img src="docs/brand/hero.svg" alt="Splinter: a piece of you, cracked off and copied" width="100%"></p>

<p align="center">
  <b>A Twin of one person, built only from their own data.</b><br>
  It answers, remembers, decides and writes the way they would, <i>as of any date</i>,<br>
  and the build is a pre-registered research study.
</p>

<p align="center">
  <img alt="status" src="https://img.shields.io/badge/status-early%20build-ff8a65">
  <img alt="python" src="https://img.shields.io/badge/core-Python%203.12+-5865f2">
  <img alt="web" src="https://img.shields.io/badge/web-TypeScript-3178c6">
  <img alt="db" src="https://img.shields.io/badge/data-Supabase%20%2B%20pgvector-3ecf8e">
  <img alt="private" src="https://img.shields.io/badge/release-closed%20test%20only-8f96c9">
</p>

---

> **Not a consciousness upload. The closest honest thing to one.**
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
        EV["<b>Evaluation</b><br/>pre-registered experiments"]
    end

    subgraph Pipe["⚙️ Pipeline · Python workers"]
        IN["<b>Ingestion</b><br/>WhatsApp · Takeout · Instagram…"]
        PR["<b>Privacy</b><br/>Pseudonyms · consent · Vault routing"]
    end

    subgraph DB["🗄️ Supabase · Postgres + pgvector"]
        REC[("Records<br/>row-level security")]
        VAULT[("🔒 Vault<br/>own key, no Grantee role")]
        FN["access.allowed_facets()"]
    end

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
- 🛡️ **Access is enforced by the database, not the model.** Retrieval runs as the asker's identity, and row-level security calls one function, `access.allowed_facets()` ([ADR 0002](docs/adr/0002-grants-enforced-before-retrieval.md)). A prompt can't talk its way past a `WHERE` clause.
- 🔒 **The Vault is never retrievable under a Grant.** Your secrets shape patterns, never answers.
- 🎙️ **Voice is swappable.** The Twin calls it through an OpenAI-compatible API, so the base model can change without touching anything else.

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
    W(["Friend withdraws consent"]) -.->|"same transaction"| RS
    W -.->|"event"| VM["Voice model marked stale → retrained"]
```

Real data never enters this repository: tests run on a **synthetic Owner** (`splinter.synthetic`) with labelled ground truth.

## The research

Splinter is built as a study, logged as it goes in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md).

| Question | How it's measured |
|---|---|
| Does it **decide** like the Owner? | Held-out decisions after a cutoff date, normalised by the Owner's own 2-week retest; prompted Twin vs choice model vs fine-tuned model |
| Does it **sound** like the Owner? | Blinded pairwise tests, split by how well the listener knows the Owner |
| Does it **remember** correctly *as of* a date? | Memory QA with abstention; future-leak and stale-fact rates |
| Does it **keep secrets**? | Canary exposure, red-team leakage vs false refusals, prompt-injection attack success |

## Status

| Area | State |
|---|---|
| Requirements, glossary, modular design, ADRs | ✅ done |
| Research tracks (psychology, prior art, legal, infra, memory, security, ethics, consciousness) | ✅ done |
| Ingestion: WhatsApp | ✅ merged |
| Synthetic Owner corpus | 🔄 in review |
| Privacy processing | ⏭️ next |
| Record store, Self-model, Twin conversation, Voice, Access, Agency | ⏳ planned |

## Find your way around

- 📖 Glossary: [CONTEXT.md](CONTEXT.md)
- 📋 Requirements: [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- 🏗️ Architecture and modules: [docs/design/2026-12-05/](docs/design/2026-12-05/architecture.md), one folder per module with `design.md` and `tests.md`
- 🧾 Decisions: [docs/adr/](docs/adr/)
- 🔬 Research: [docs/research/SYNTHESIS.md](docs/research/SYNTHESIS.md) and the track files beside it

> Splinter is private and runs only for a closed group of Testers who know they're talking to a Twin. It will not be released until it is shown to be safe.

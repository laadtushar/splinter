# Research synthesis — 2026-12-05

> A dated summary. What was decided or built since is in `docs/RESEARCH_LOG.md` and the amendments of `preregistration-draft.md`; where they differ, they win.

Merges the six research tracks in this folder. Tags: [Certain] checked against
the primary source by us; [Likely] cited by a research agent, not re-checked;
[Guessing] estimate. Each line links the track file holding the evidence.

## What the twin is

A twin of one person, answering **as of a date**, built from four parts:

| Part | Engine | Evidence |
|---|---|---|
| **Memory** | Retrieval over dated, pseudonymised records, filtered by grant before the model sees them | prior-art §1, §5; infra §3 |
| **Self-model** | Explicit, editable, evidence-linked: if-then signatures (CAPS) as the core; values, per-relationship attachment, per-domain risk, decision style as priors | psychology §8, §2, §7 |
| **Voice** | Small style-only LoRA on the owner's own outgoing text, entities masked, per-relationship register | prior-art §1 (StyleTunedLM, TRACE) |
| **Decisions** | Decision ledger (context, options, choice, reasons, outcome) feeding a Background / Decision-procedure / Values profile | decisions §1 (BDE) |

Fine-tuning carries style only. Behaviour prediction comes from retrieval plus
the structured persona: light SFT made behaviour prediction worse in
Twin-2K-500 (71.72% prompt vs 69.61% SFT, ceiling 81.72%). [Certain]

## Hard constraints (each would sink the project if ignored)

1. **Nothing real goes to Adaption yet.** Its Terms grant an "irrevocable,
   perpetual ... license to ... sell ... and exploit your Contributions", and the
   definition of Contributions covers text "transmit[ted] ... to us or through
   the Services". [Certain: read the terms] Inputs shared with seven
   AI providers. [Likely] → synthetic data only. (legal-pii §6)
2. **Adaption cannot host the twin.** Training and export only. [Likely] (infra §1)
3. **Weights leak; prompts leak.** Anything trained in can be extracted; anything
   retrieved can be reproduced near-verbatim under injection. → grants enforced
   before retrieval, as the grantee's DB role; vault never served. (prior-art §4–5, infra §3–4)
4. **AI disclosure is law for EU-facing use** since 2 Aug 2026 (AI Act Art 50).
   Cloned voice is a deepfake under 50(4). [Likely] (legal-pii §4)
5. **Platform is never household-exempt** in v2 (Recital 18); pseudonymised third-
   party text is still personal data for us. [Likely] (legal-pii §1–2)
6. **Clinical instruments stay out** (YSQ, DSQ, DERS); no biological claims.
   For v2, BFI-2/HEXACO need a commercial licence; the public-domain IPIP
   scales do not. (psychology, row 1c)

## Open technical risks to measure first

| Risk | First experiment |
|---|---|
| Base model drops Hinglish to English; embedding metrics hide it | EXP: register-retention + code-mixing index on 200 owner messages across 4 candidates |
| Qwen3.5 small-model LoRA breaks in llama.cpp / vLLM | EXP: train-free smoke test of adapter load + output-diff vs HF PEFT per candidate |
| PII redaction misses Indian names / nicknames | Measured 2026-12-05: no automatic setting avoids both misses and false hits; names are proposed by a model and ticked by a person (`RESEARCH_LOG.md`, "Names outside the contact list"). The real-sample gate (FR-2.6) is still the Owner's. |
| RLS + HNSW returns too few rows for narrow grants | EXP: recall@k per facet under grantee role |

## Evaluation protocol (pre-register before building test sets)

Temporal hold-out at cutoff T. Voice: blinded pairwise test with acquaintances
+ authorship-embedding distance with copy check. Memory: QA on post-T records
with abstention. Decisions: post-T ledger entries, accuracy ÷ owner's 2-week
retest, vs base-rate and generic-LLM baselines, block bootstrap. Privacy: canary
exposure. Grants: red-team leakage rate vs false-refusal rate.
(paper-method §5, decisions §4)

## Time-sensitive

- Decision logging must start now (post-T decisions cannot be collected later).
- CHI 2027 poster 21 Jan 2027, anywhere on Earth
  (https://chi2027.acm.org/authors/posters/, read 2027-01-02); CHI workshops ~11 Feb 2027; CSCW rolling.
- Ethics route before any friend acts as a rater: academic co-author's REC or
  independent review (UKRIO). (paper-method §3)

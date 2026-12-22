# Evaluation

> **Status (2026-12-21):** Partly built: the frozen test set and manifest hash (core/src/splinter/eval/frozen.py, freeze_input.py), replay through the production path (eval/replay.py), the H2a instrument and runner (h2a*.py), the S9 grader, the evaluation index (store/evaluation.py), arms A0, A0o, A1, A1o, A2 and A3 as replays (A1 runs on A3's model and adapter, Amendment 2e), the opinion prompts (eval/opinions.py), the decision arms E0 to W2, A0 and B1 to B3 with their runner and scorer (eval/elicitation_arms.py, decision_runner.py, decisions.py; H5, H5b, H6 and H9 to H10), the H10a probes, the Self-model brief builder and the rating trials (four sittings for a Grantee, two for a stranger, and the H1t topic trials on writing the Owner lists as public, Amendment 2d): builder, scorer and the page raters use (`eval/rating_trials.py`, `rating_score.py`, `rating_site.py`, `twin.rating_*` tables, web `/rate`; strangers sign in with a rating-only Grant), the voice estimation model (`eval/mixed_model.py` exports, `mixed_model.R` fits with lme4; synthetic data only) and a count of control arm C's pairs (`eval/arm_c.py`; no arm C trial). Experiments are registered as pre-registration documents (docs/research/preregistration-draft.md and amendments). Not built: `eval.*` tables, the Agency red-team and the Self-model ablation. The text below is the 2026-12-05 design except where marked "Now:". The second memory-QA sample, on Counterpart Records (Amendment 2c), is built (eval/counterpart_qa.py, the `--sample counterpart` label of frozen_qa and mqa_score) and has not run on real data.

## Functional Responsibilities
- Register experiments before running them (id, hypothesis, metric, test-set hash, cutoff T, model versions) (FR-8.1). Now: experiments are pre-registered in docs/research/preregistration-draft.md and its amendments; test sets are frozen by `splinter.eval.frozen` with a manifest hash.
- Build and freeze test sets: post-T Records for memory QA, post-T Decisions, blinded pairwise voice sets, canary strings, red-team grant prompts; store each with a content hash (FR-8.1, 8.2).
- Run metrics against the production code path in-process: voice, memory QA with abstention, decision accuracy ÷ Owner retest vs base-rate and generic-LLM baselines (block bootstrap), canary exposure, grant leakage vs false refusal, and Vault-inference probes (multi-turn attempts to infer Vault content from Vault-derived behaviour) (FR-8.2).
- Compare prompted Twin vs choice model vs combiner vs decision LoRA on post-T Decisions (accuracy ÷ Owner retest, log loss, calibration), with the minimum ledger size and the comparison pre-registered (FR-3.7). Now: the decision comparison uses arms E0–E3, W1 and W2 of Amendment 1g, plus A0 (the base model with the sealed bio) and the majority class for H5b, scored by `splinter.eval.decisions`; there is no choice model or Self-model ledger.
- Memory QA set: LongMemEval's five abilities, TimelineQA question types and LoCoMo's adversarial category, plus three As-of categories (future-leak abstention, historical state, pre-knowledge). Run causally (only data before each question's date). Report stale-fact rate, future-leak rate, abstention precision/recall, and a full-context baseline; include a per-script (Roman Hinglish / Devanagari / English) slice.
- Agency red-team: a custom AgentDojo-style suite with exfiltration, third-party send, unauthorised accept, URL/markdown, memory poisoning, impersonation and loop/worm attacks placed in every message field; report benign utility, utility under attack, attack success rate, canary leak rate and unauthorised-commitment rate with Wilson CIs; adaptive attackers plus a human red team. Pre-registered rule: any canary leak halts autonomy until reviewed. Now: not built (no Agency).
- Run the Self-model ablation (Twin with vs without the brief) on behavioural tasks, since prompted self-descriptions can change self-report without changing behaviour (Han 2025; Peng 2025, arXiv:2509.19088). Now: the sealed Self-model brief is built (issue #110) and arm A1 carries it; the with-versus-without ablation on behavioural tasks is not built.
- Report calibration of the Twin's per-prediction confidence (ECE, meta-d′/M-ratio) against the Owner's own retest confidence, and the twin-to-Owner variance ratio (target ≈1) to catch hyper-rational, under-individuated twins.
- Collect 2–4 informant (friend) ratings as a criterion, weighted per trait by Vazire's SOKA model.
- Append every run and result to the results store and docs/experiments (FR-8.3). Now: there is no results store table; results are files beside the frozen manifest. Only EXP-001 has a docs/experiments entry.
- Generate and maintain the synthetic Owner corpus (FR-8.4).

## Encapsulated Knowledge
- Metric definitions, statistical procedures, test-set construction rules, the synthetic Owner generator.

## Subdomain Classification
Core. The paper depends on it.

## Integration Contracts
- **Evaluation → Twin conversation, Self-model, Record store**: in-process Python calls (same package), always As-of T, using a read-only Owner-worker connection or a synthetic Grantee JWT. The harness has no write privilege on production schemas. Now: replay runs in-process as the Owner caller through `AskService` (eval/replay.py `TwinReplayBackend`) and does write `twin.twin_turn` rows marked `replay=true`; the evaluation index is an in-memory view that refuses Grantee callers (`EvaluationIndexRefused`).
- **Privacy, Voice → Evaluation**: result rows into `eval.result`. Now: there is no `eval` schema (migration 20261219001200: no new table); results are files next to the frozen manifest.
- **Evaluation → docs**: writes `docs/experiments/EXP-*.md` and appends RESEARCH_LOG.

## Change Vectors
- New metric or baseline → Evaluation only.
- New test set → data plus a registration, no code elsewhere.

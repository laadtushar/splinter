# Evaluation

## Functional Responsibilities
- Register experiments before running them (id, hypothesis, metric, test-set hash, cutoff T, model versions) (FR-8.1).
- Build and freeze test sets: post-T Records for memory QA, post-T Decisions, blinded pairwise voice sets, canary strings, red-team grant prompts; store each with a content hash (FR-8.1, 8.2).
- Run metrics against the production code path in-process: voice, memory QA with abstention, decision accuracy ÷ Owner retest vs base-rate and generic-LLM baselines (block bootstrap), canary exposure, grant leakage vs false refusal, and Vault-inference probes (multi-turn attempts to infer Vault content from Vault-derived behaviour) (FR-8.2).
- Compare prompted Twin vs choice model vs combiner vs decision LoRA on post-T Decisions (accuracy ÷ Owner retest, log loss, calibration), with the minimum ledger size and the comparison pre-registered (FR-3.7).
- Memory QA set: LongMemEval's five abilities, TimelineQA question types and LoCoMo's adversarial category, plus three As-of categories (future-leak abstention, historical state, pre-knowledge). Run causally (only data before each question's date). Report stale-fact rate, future-leak rate, abstention precision/recall, and a full-context baseline; include a per-script (Roman Hinglish / Devanagari / English) slice.
- Agency red-team: a custom AgentDojo-style suite with exfiltration, third-party send, unauthorised accept, URL/markdown, memory poisoning, impersonation and loop/worm attacks placed in every message field; report benign utility, utility under attack, attack success rate, canary leak rate and unauthorised-commitment rate with Wilson CIs; adaptive attackers plus a human red team. Pre-registered rule: any canary leak halts autonomy until reviewed.
- Run the Self-model ablation (Twin with vs without the brief) on behavioural tasks, since prompted self-descriptions can change self-report without changing behaviour (Han 2025; Peng 2025, arXiv:2509.19088).
- Report calibration of the Twin's per-prediction confidence (ECE, meta-d′/M-ratio) against the Owner's own retest confidence, and the twin-to-Owner variance ratio (target ≈1) to catch hyper-rational, under-individuated twins.
- Collect 2–4 informant (friend) ratings as a criterion, weighted per trait by Vazire's SOKA model.
- Append every run and result to the results store and docs/experiments (FR-8.3).
- Generate and maintain the synthetic Owner corpus (FR-8.4).

## Encapsulated Knowledge
- Metric definitions, statistical procedures, test-set construction rules, the synthetic Owner generator.

## Subdomain Classification
Core. The paper depends on it.

## Integration Contracts
- **Evaluation → Twin conversation, Self-model, Record store**: in-process Python calls (same package), always As-of T, using a read-only Owner-worker connection or a synthetic Grantee JWT. The harness has no write privilege on production schemas.
- **Privacy, Voice → Evaluation**: result rows into `eval.result`.
- **Evaluation → docs**: writes `docs/experiments/EXP-*.md` and appends RESEARCH_LOG.

## Change Vectors
- New metric or baseline → Evaluation only.
- New test set → data plus a registration, no code elsewhere.

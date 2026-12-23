# Self-model

> **Status (2026-12-23):** Not built as designed. There is no Self-model module in core/src/splinter: no claims, Signatures, Decision ledger, `predict_decision`, `/v1/decisions` or choice model. The nearest built parts: behaviour guidance is the learner seam (ADR 0006, core/src/splinter/learners/seam.py: `guidance(owner, as_of, grant, context)` with the learned-profile and reranker adapters), the Owner review queue and decision pairs (twin/review.py, `twin.candidate`) and the preference export (feedback/export.py). Weight-level preference training (DPO/KTO) uses that export and runs on the Owner's own GPU or on Modal (Amendment 1l; docs/research/training-protocol.md). One part is built in a simpler form than designed: the Self-model brief (issue #110) is a single sealed text of the Owner's dispositions, built once by `python -m splinter.eval.self_model_brief build` from the Owner's own pre-T, non-Vault, quotable Records, carried by the Twin and arm A1 through `twin/brief.py` and hash-recorded on each turn; it has no claims, Facets or per-Counterpart sections. The text below is the 2026-12-05 design.

## Functional Responsibilities
- Hold the Owner's explicit, editable Self-model: Signatures (if-then), values, Relationship profiles (per Pseudonym: role, closeness, ECR-RS-style attachment, dynamics, how the Owner behaves), per-domain risk (DOSPERT domains), decision style (GDMS), each with confidence and evidence links (FR-3.1, 3.6).
- Extract candidate claims and candidate Decisions from Record store and the Vault with an LLM pipeline; Owner confirms, edits or rejects (FR-3.3).
- Accept questionnaire results (non-clinical instruments only) and interview transcripts as evidence (FR-3.2).
- Accept new Decisions logged by the Owner (phone form) and override Decisions from Agency (FR-3.4, 7.4).
- Materialise the Self-model As-of any date, weighting evidence with floor-plus-decay kernels `w = (1−c) + c·s^Δt` per construct (c≈0.2 broad traits, ≈0.4–0.6 mood/well-being; s fitted on the Owner's data) and resetting at Owner-marked life-event change points. A pure exponential decay is rejected: ~83% of reliable trait variance is stable (Anusic & Schimmack 2016, doi:10.1037/pspp0000066; see research/consciousness.md) (FR-3.5).
- Keep stated risk propensity (DOSPERT) and observed risk behaviour (from the Decision ledger) as separate claims; they agree at r ≤ .1, so neither stands in for the other.
- Label evidence in briefs as current / historical / transition (conflict accuracy 0.425 → 0.725 in A-TMA); when a Fact a claim cites is superseded, re-weight the claim.
- Hold a concealment policy per relationship (topic × audience → disclose / deflect / conceal) and Secret claims whose content stays in the Vault; Secrets act as a cost on options that risk exposure (Slepian; Bianchi 2025 — situational and target-presence effects outweigh traits).
- Every Owner edit to a claim is kept only if held-out decision accuracy does not drop (Evaluation runs the check).
- Train and serve Decision models (FR-3.7): a choice model (hierarchical logit over option features such as risk, money, time, relationship affected, exposure of a Secret) with a stacking combiner over {choice model, prompted Twin}, and a decision LoRA trained on the Voice server's training path. Now: no Voice server; a weight-trained adapter serves only the Owner and is trained on the Owner's laptop GPU or on Modal (ADR 0006, Amendment 1l). `predict_decision(caller, situation, options, as_of) -> {probabilities, drivers, model_versions}`; Twin conversation uses it in `decide_action` when a ready model exists.
- Relationship profiles describe non-consenting Counterparts too (persona and dynamics, never their words), as the Owner decided; the profile marks each claim as about-the-Owner or about-the-Counterpart so a later policy change can drop the latter in one step.
- Render a prompt brief for Twin conversation: `brief(as_of, facets, counterpart?)`.

## Encapsulated Knowledge
- Claim schema, the psychological constructs used and their scoring, extraction prompts, confidence calibration, recency kernels.
- Which claims draw on Vault evidence. Rule (Owner decision 2026-12-05, "pattern yes, detail no"): a brief rendered for a Grant may include a Vault-derived Signature only in its behavioural form (situation → response), with the Vault-specific cause stripped and the claim's evidence ids withheld; Vault text itself never appears. Each Vault-derived claim stores a `grant_safe_text` written at extraction and approved by the Owner.
- Decision ledger schema (context, options, choice, stated_reasons, revealed_drivers, concealment_motive?, appraisal and state at the time, confidence, outcome, source: extracted|logged|override). Stated and revealed reasons are separate because introspective reports are unreliable (Nisbett & Wilson 1977; Vazire 2010).

## Subdomain Classification
Core. The research contribution; highest essential volatility.

## Integration Contracts
- **Self-model → Record store** (in-process, model): `retrieve(...)` under the Owner-worker connection.
- **Self-model → Vault** (contract, read): `vault.read(owner_id, as_of, kinds)` only from the Owner-worker role.
- **Privacy → Self-model**: `relationship_fact` rows; `consent_changed` events (a Counterpart at `none` keeps facts, loses any quoted evidence).
- **Twin conversation → Self-model** (in-process, model; co-located on purpose, ADR 0004): `brief(caller: Caller, as_of, counterpart: Pseudonym|None) -> Brief{sections: list[str], claim_ids: list[uuid]}`. The Facets and the Owner/Grant audience (and so the Vault rule) are derived from `caller` inside the Self-model; a caller cannot ask for the wrong audience.
- **Agency / Web → Self-model** (HTTP contract via Twin core; not built, no `/v1/decisions` route): `POST /decisions {owner_id, occurred_at, context, options[], choice, reasons, outcome?, source}` → `{decision_id}`; `GET /self-model?as_of=` for the Owner's editor; `PATCH /claims/{id}` for edits.
- **Evaluation → Self-model** (in-process): `materialise(owner_id, as_of) -> SelfModelSnapshot` and `decisions(after=T)`.

## Change Vectors
- Add or drop a psychological construct → Self-model only (brief() output stays text).
- Change extraction prompts or the extraction model → Self-model only.
- Change recency kernels → Self-model only.

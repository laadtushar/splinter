# Twin conversation

> **Status (2026-12-21):** Built: `POST /v1/ask`, `/v1/feedback`, `/v1/withdraw`, `/v1/review/*`, `/v1/grants/*`, `/v1/rating/*`, `/healthz` (core/src/splinter/twin/app.py), retrieval as the caller, disclosure, the leak scan (twin/leak.py), claim check, budget, friend gate, style pool, the learner seam and the sealed Self-model brief (twin/brief.py). Generation is Claude Opus 5.5 (twin/generate.py), query expansion Haiku 5.5. Not built: Voice server, `/v1/decide-action`, Agency staging. The text below is the 2026-12-05 design except where marked "Now:".

## Functional Responsibilities
- Answer one message as the Owner As-of a date: retrieve permitted Records, get the Self-model brief, choose the relationship register, generate with the Voice model (FR-4.1, 4.2). Now: get learner-seam guidance (a no-op until an adapter is selected), take the register from the style pool's relationship class (twin/stylepool.py), and generate with `claude-opus-5-5` (stepping down to `claude-sonnet-5-5` at the budget ceiling) through the Anthropic API.
- Disclose that it is an AI at the first turn of every conversation (FR-4.3).
- Write every turn, with the evidence ids used, to a Transcript (FR-4.4).
- Run the outbound leak check on every reply to a Grantee by calling Record store `leak_check(caller, draft)` (FR-6.5) (Now: the scan is in-process in twin/leak.py, not a Record store call); Twin conversation owns the policy but never reads out-of-scope Records itself. The policy is per flag (spec #65 §7, ticket #53), not one rule: a Vault flag is dodged at once, a Pseudonym that cannot be swapped for a role regenerates once and then is refused, a sensitive detail about another person (word lists first, then a Haiku check that reads any script; if that check fails, no reply is sent) regenerates once and then is dodged, words copied from a Record that is not quotable regenerate once and then are dodged, another friend's quotable words are allowed and logged without text, and the claim check shares the same single regeneration per turn (`splinter/twin/ask.py`). The same content rules apply to an eval replay that somebody other than the Owner will read (`ask(..., replay=True, reader=)`, never set from HTTP): the checks above, no guidance, and only `general`-Facet Records, a limit the core applies itself because the caller is the Owner and row-level security does not narrow it.
- Decide actions for Agency in stages (Now: not built; the staged extractor/decider/writer stays as the plan), so untrusted text never reaches a component that can choose data or recipients: (1) a tool-less extractor turns the incoming message into fixed structured fields (intent, proposed time, ask type); (2) a decider picks the action from those fields plus the Self-model and Decision models, with retrieval scoped by the verified sender's Pseudonym; (3) a constrained writer produces the plain-text reply. The message text is quarantined data throughout. Prompt-level defences reduce risk only (adaptive attacks bypassed 12 defences at >90%, arXiv 2510.09023), so `leak_check` is a tripwire, not the boundary.

## Encapsulated Knowledge
- Prompt assembly, model routing (planner LLM vs Voice model), register selection, disclosure wording, leak policy (which flags block, regeneration, refusal wording).
- Transcript schema (Now: `twin.conversation` and `twin.twin_turn`).

## Subdomain Classification
Core. Prompting and routing churn with every evaluation.

## Integration Contracts
- **Web → Twin core**: HTTP, versioned (`/v1`). `POST /v1/ask {conversation_id|null, message, as_of?, agree?}` with the caller's Supabase JWT (the Grant comes from its `grant_id` claim) → `{conversation_id, reply, disclosure_shown: bool, evidence_ids: hex[], blocked: bool}`, or the notice with `reply: null` until the Grantee agrees (shape in `splinter/twin/app.py`); `POST /v1/withdraw` is the Grantee's one withdrawal action. Now: the ask reply also carries `turn_id`; `POST /v1/feedback {turn_id, thumb, reason?}` records a thumb and `POST /v1/review/*` serves the Owner's review page and `POST /v1/grants/list|revoke|facets` the Owner's Grant page (Owner-only; a Grantee's token is 403; no email hash or Pseudonym in any response; creating a Grant is the laptop CLI's). The JWT is forwarded to the database; the service never uses the service role on this path.
- **Agency → Twin core** (not built): `POST /v1/decide-action {channel, counterpart_pseudonym, incoming, as_of?}` → `{action: 'reply'|'accept'|'decline'|'ignore', payload, reasons, evidence_ids, confidence}`.
- **Twin conversation → Record store, Self-model**: in-process (see those modules).
- **Twin conversation → Voice server**: OpenAI-compatible `POST /v1/chat/completions` with `model = <voice_model_id>`; Twin conversation never knows the base model or adapter format. Now: no Voice server; generation is the Anthropic Messages API through an injected client.
- **Web → Transcripts**: Web reads `conversation.transcript` through RLS (Owner always; Grantee only while the Grant is active, via `access.grant_active(grant_id)`). Accepted model coupling (minor imbalance, see architecture risks). Now: the Transcript is `twin.conversation` + `twin.twin_turn`, read by the Twin core as the caller under RLS (Owner all; Grantee own turns, policy `grantee_reads_own`, while the Grant is active); the web never reads them directly and `access.grant_active` does not exist.

## Change Vectors
- New prompting strategy, planner model or routing → this module only.
- Stricter leak scan → this module only.
- New action types for Agency → this module and Agency's channel adapters.

# Twin conversation

## Functional Responsibilities
- Answer one message as the Owner As-of a date: retrieve permitted Records, get the Self-model brief, choose the relationship register, generate with the Voice model (FR-4.1, 4.2).
- Disclose that it is an AI at the first turn of every conversation (FR-4.3).
- Write every turn, with the evidence ids used, to a Transcript (FR-4.4).
- Run the outbound leak check on every reply to a Grantee by calling Record store `leak_check(caller, draft)` (FR-6.5); Twin conversation owns the policy (block and regenerate once, else refuse) but never reads out-of-scope Records itself.
- Decide actions for Agency in stages, so untrusted text never reaches a component that can choose data or recipients: (1) a tool-less extractor turns the incoming message into fixed structured fields (intent, proposed time, ask type); (2) a decider picks the action from those fields plus the Self-model and Decision models, with retrieval scoped by the verified sender's Pseudonym; (3) a constrained writer produces the plain-text reply. The message text is quarantined data throughout. Prompt-level defences reduce risk only (adaptive attacks bypassed 12 defences at >90%, arXiv 2510.09023), so `leak_check` is a tripwire, not the boundary.

## Encapsulated Knowledge
- Prompt assembly, model routing (planner LLM vs Voice model), register selection, disclosure wording, leak policy (which flags block, regeneration, refusal wording).
- Transcript schema.

## Subdomain Classification
Core. Prompting and routing churn with every evaluation.

## Integration Contracts
- **Web → Twin core**: HTTP, versioned (`/v1`). `POST /v1/ask {grant_id|null, conversation_id|null, message, as_of?}` with the caller's Supabase JWT → `{conversation_id, reply, disclosure_shown: bool, evidence_ids: uuid[], blocked: bool}`. The JWT is forwarded to the database; the service never uses the service role on this path.
- **Agency → Twin core**: `POST /v1/decide-action {channel, counterpart_pseudonym, incoming, as_of?}` → `{action: 'reply'|'accept'|'decline'|'ignore', payload, reasons, evidence_ids, confidence}`.
- **Twin conversation → Record store, Self-model**: in-process (see those modules).
- **Twin conversation → Voice server**: OpenAI-compatible `POST /v1/chat/completions` with `model = <voice_model_id>`; Twin conversation never knows the base model or adapter format.
- **Web → Transcripts**: Web reads `conversation.transcript` through RLS (Owner always; Grantee only while the Grant is active, via `access.grant_active(grant_id)`). Accepted model coupling (minor imbalance, see architecture risks).

## Change Vectors
- New prompting strategy, planner model or routing → this module only.
- Stricter leak scan → this module only.
- New action types for Agency → this module and Agency's channel adapters.

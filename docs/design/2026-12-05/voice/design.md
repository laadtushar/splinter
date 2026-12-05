# Voice

## Functional Responsibilities
- Build a style training set from the Owner's own outgoing Records (`trainable=true`, entities masked, loss on Owner turns only) and record its manifest: data version, Record ids hash, Pseudonyms whose context appears (FR-5.1, 5.2).
- Train a LoRA on our GPU or on Adaption (FR-5.3: real data allowed under the Owner's private agreement, minimised to the Owner's own pseudonymised outgoing text); evaluate; publish a Voice model id.
- Serve Voice models from a vLLM host with an OpenAI-compatible API; gate each release on an output-diff check against HF PEFT proving the adapter changes outputs (FR-5.4).
- Mark Voice models stale when `consent_withdrawn` names a Pseudonym in their manifest; retrain without them (FR-2.5).
- Run the base-model selection experiment (Hinglish register retention) with Evaluation (FR-5.5).

## Encapsulated Knowledge
- Base model, adapter format, training hyperparameters, serving stack and its bugs, masking rules for training.

## Subdomain Classification
Generic (standard LoRA pipeline) with high implementation volatility, so it sits behind the narrowest contract in the system.

## Integration Contracts
- **Twin conversation → Voice server**: OpenAI-compatible chat completions; `model` is an opaque Voice model id.
- **Voice ← Record store**: training export via `records.export_training_set(owner_id, as_of, trainable_only=true)` → JSONL + manifest.
- **Voice ← Privacy events**: `consent_withdrawn`; stale = `manifest.pseudonyms ∩ {pseudonym} ≠ ∅`.
- **Voice → Evaluation**: model registry row `voice.model(id, base, manifest_hash, status: training|ready|stale|retired, metrics jsonb)`.

## Change Vectors
- Switch base model (Qwen3-4B-Base ↔ Gemma 3 4B) or serving stack → Voice only.
- Move training on/off Adaption → Voice only, subject to ADR 0003.

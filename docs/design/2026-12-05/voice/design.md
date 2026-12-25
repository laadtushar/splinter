# Voice

> **Status (2026-12-25):** Partly built. Built: the training-set export (`python -m splinter.voice.export`, `voice/export.py`: A3's data scope, JSONL with loss on the target Owner turn only, the registered time-window validation split, manifest with data version, Record ids hash and Pseudonyms, and the comparison of the training targets with the frozen test set, `voice/overlap.py`, pre-registration Amendment 2i item 5, without whose report the trainer refuses the set) and the QLoRA SFT and DPO trainers with their run JSON (`python -m splinter.voice.train`, `voice/train.py`; run and measured on a Modal A10 with synthetic text, RESEARCH_LOG 2026-12-21), the offline generator (`voice/generate.py`) the memorisation audit (`voice/audit.py`), and W1's second adapter beside A3's (`voice/elicitation_export.py`, `voice/stack.py`, `train w1`; built on synthetic data, never run with a real model, Amendment 1z). No adapter has been trained on real text. Not built: the `voice` schema, Voice server, model registry, `records.export_training_set` as a database function (the export is a Python command over the Record store), serving and the automatic stale-on-withdrawal flow (until then the Owner follows `docs/runbooks/withdrawal.md`, step 5, for a Grantee's Twin chats). Training runs on the Owner's laptop or on Modal (pre-registration Amendment 1l; before it, "nothing goes to a cloud GPU", RESEARCH_LOG 2026-12-18); Adaption stays limited to the Owner's synthetic EXP-001 and one Owner-only secondary SFT. The live service still generates with Claude. The only Voice experiment is docs/experiments/EXP-001-hinglish-register-retention.md. The text below is the 2026-12-05 design except where marked "Now:".

## Functional Responsibilities
- Build a style training set from the Owner's own outgoing Records (`trainable=true`, entities masked, loss on Owner turns only) and record its manifest: data version, Record ids hash, Pseudonyms whose context appears (FR-5.1, 5.2).
- Train a LoRA on our GPU or on Adaption (Now: the Owner's own laptop or Modal (Amendment 1l); Adaption is limited to the Owner's synthetic EXP-001 and one Owner-only secondary SFT, Amendment 1 DECISION) (FR-5.3: real data allowed on terms the Owner holds privately, minimised to the Owner's own pseudonymised outgoing text); evaluate; publish a Voice model id.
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

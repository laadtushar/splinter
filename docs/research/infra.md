# Digital-twin infra research brief (2026-12-05)

Sources were checked today. **[UV]** marks claims I could not confirm against a primary source.

## 1. Adaption Inference Stacks with your own AutoScientist checkpoint

- **Marketing says yes, the API says no.** Adaption's own article says the `.tgz` can be deployed "via Adaption (Inference Stacks / Deploy a Self-Improving Model)" (https://adaptionlabs.ai/info/fine-tune-a-custom-ai-model-without-an-ml-research-team). The API reference contradicts it. `POST /api/v1/stacks` takes `model`, which must be "a hosted model `id` from `GET /models?type=hosted`" (https://docs.adaptionlabs.ai/api/resources/stacks/methods/create).
  - A live `list_stack_models` call today returned only 9 stock models: gemma-4-26b/31b, glm-5.2, glm-5.3-flash, qwen3.5-397b, qwen3.8-27b, two SEA-LION models and deepseek-v4-flash.
  - Qwen3.5-4B/9B and customer adapters are not in that list. I found no documented upload path.
- **Cost:** credits per 1M tokens, for example qwen3.8-27b at 0.039 in / 1.25 out (https://docs.adaptionlabs.ai/inference-stacks/models/).
- **What "self-improvement" does is not documented.** It is a per-stack or per-request boolean, accepted only by stack models. The one stated effect is a `tool_retriever` that finds hosted MCP tools (https://docs.adaptionlabs.ai/api/resources/responses/methods/create).
  - Nothing documents it retraining weights on your traffic. **[UV]** whether it logs prompts for later training.
- **What is retained:**
  - Responses are kept only if `store=true`, for 30 days.
  - Agentic memory keeps per-user, per-stack memories built from turns. You can view and delete them in the app, and zero-data-retention teams cannot enable it (https://docs.adaptionlabs.ai/inference-stacks/key-concepts/).
  - `file_search` runs over indexed Adaption datasets, which means the private corpus would live at Adaption.
- **Recommendation:** use Adaption only for training plus export. Do not plan v1 serving on Stacks. Ask Adaption support whether custom-checkpoint stacks exist, since the marketing says they do. Under no circumstances turn on agentic memory or self-improvement for third-party grantee traffic: memories would mix grantee conversations into the twin.

## 2. Serving a Qwen3.5 LoRA elsewhere

Qwen3.5 small models are hybrid Gated-DeltaNet and vision-language (`Qwen3_5ForConditionalGeneration`). Most of the LoRA tooling breaks on that.

**(a) Local**

- **llama.cpp:** `convert_lora_to_gguf.py` failed on a Qwen3.5-9B adapter with `NotImplementedError` in `_reorder_v_heads` (https://github.com/ggml-org/llama.cpp/issues/21125). A fix commit is referenced, but **[UV]** whether it is merged.
  - A community Qwen3.5-9B GGUF LoRA does exist and runs in llama.cpp (https://github.com/ryonsherman/qwen35-9b-humanlike-lora), so it works on some builds.
  - A separate bug (#31879) means `use_rslora` is ignored. Avoid rsLoRA.
- **Ollama:** a third-party post says `ADAPTER` lines are rejected from 0.34.1 onward ("LoRA adapters are no longer supported"), with 0.34.0 (5 Sep 2026) the last version that applied one (https://khadim.tech/blog/ollama-lora-adapters). **[UV]** against Ollama's own release notes.
  - Workaround: merge the adapter into the base, convert to GGUF, then use `FROM`. That is one full model per user, fine for the owner's own device.

**(b) Hosted multi-LoRA**

| Option | Qwen3.5-4B/9B adapters | Per-request adapter | Price |
|---|---|---|---|
| vLLM (self-host) | `Qwen3_5ForConditionalGeneration` supports LoRA. Bugs: #49354 (LoRA had no effect on output, fix in progress), #47639 (partial GDN targets crash), #48934 (no embed/lm_head LoRA) | Yes, `model=<lora-name>`, dynamic loading, LRU | GPU-hour only. An L4/A10-class GPU fits a 4B/9B base plus many adapters **[UV]** sizing |
| Together AI | Upload from HF or S3 to dedicated endpoints; multi-LoRA on supported bases (https://docs.together.ai/docs/dedicated-endpoints/adapter, https://docs.together.ai/docs/post-training/multi-lora-deployment). Whether Qwen3.5-9B is a multi-LoRA base: **[UV]** (the table renders client-side) | Yes, `model` = `base:adapter-id` | Dedicated GPU-hours. Qwen3.5-9B serverless base is $0.17 in / $0.25 out per 1M tokens (https://www.together.ai/models/qwen3-5-9b) |
| Fireworks | Upload works (`firectl model create --base-model`). Serverless LoRA only on listed bases (GLM 5.3 Flash cited), 3 adapters per base per account; others need an on-demand multi-LoRA deployment (https://docs.fireworks.ai/serverless/specialized-model-inference/overview, https://docs.fireworks.ai/fine-tuning/deploying-loras). Qwen3.5 small bases **[UV]** | Yes | Per-token (serverless, preview) or GPU-hour |
| Cloudflare Workers AI | **No.** `adapter_config.model_type` must be mistral, gemma or llama; rank ≤32; <300MB; 100 per account (https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/) | Yes (`lora:` param) | Free beta |

**Recommendation:**
- Self-host vLLM behind your API, pinned to a version where #49354 is fixed.
- Build a release gate that compares each adapter's output against HF PEFT on golden prompts. Without it, a silent no-op LoRA would ship.
- Train adapters on attention and MLP modules only (`q,k,v,o,gate,up,down`), not on GDN `in_proj_*` and not on embeddings. AutoScientist's warm-start rules (r ≤64, alpha r or 2r) are compatible.
- Fall back to Together dedicated multi-LoRA once Qwen3.5 is confirmed as a base.

## 3. Per-grant scope at retrieval (Supabase)

- **RLS applies to vector queries.** Supabase: "semantic search over these sections … will continue to respect these RLS policies" (https://supabase.com/docs/guides/ai/rag-with-permissions). That holds only when the query runs as the grantee's role (JWT), not through `service_role` or a `security definer` function, which both bypass RLS.
- **Caveat: recall loss.** With HNSW or IVFFlat, filters (and RLS predicates are filters) apply after the index scan, so a narrow grant can return fewer than k results, or none.
  - pgvector ≥0.8 adds `hnsw.iterative_scan = relaxed_order|strict_order` with `hnsw.max_scan_tuples` (https://github.com/pgvector/pgvector#iterative-index-scans).
  - Iterative scan only helps when the predicate reaches the index-scan filter. Subquery predicates, which is the typical `IN (select …)` RLS shape, cannot get there (https://github.com/pgvector/pgvector/issues/776).
  - Supabase warns that RLS is latency-sensitive.
- **Recommendation:**
  - Denormalise `owner_id` and `facet` columns onto each chunk.
  - Write policies as simple column predicates, for example `facet = any(current_grant_facets())` with a STABLE function reading JWT claims.
  - Use a partial HNSW index per facet, or list-partition the chunks table by facet (a handful of facets per owner). Each search then hits a small index with no post-filter.
  - Turn on `relaxed_order` iterative scans.
  - Add a regression test that issues queries under a grantee JWT and asserts no out-of-scope rows come back.

## 4. Encrypting the private vault from the operator

- **pgsodium:** "pending deprecation", and Supabase "DOES NOT RECOMMEND any new usage" (https://supabase.com/docs/guides/database/extensions/pgsodium).
- **Supabase Vault:** still supported (its implementation moves off pgsodium) but `public alpha` (https://supabase.com/docs/guides/getting-started/features). Supabase manages its root key, so it protects against disk and backup theft, **not** against the operator.
- **Client-side envelope encryption** with a per-user DEK, wrapped by a user-held key (passkey/WebAuthn PRF or passphrase) or a per-user KMS key, keeps the operator out. The cost: embeddings either stay plaintext (and leak semantics) or server-side search becomes impossible.
- **The core tension:** the model must see plaintext. Realistic architectures:
  1. **Confidential GPUs.** H100/Blackwell CC mode with remote attestation; measured LLM throughput penalty is about 4–8% on H100 (https://htor.ethz.ch/publications/img/chrapek-confidential.pdf). Keys are released to the attested enclave only. This is the only route that serves third parties without exposing plaintext to the operator, but it means real ops work (CC VMs on Azure or GCP **[UV]** current SKUs).
  2. **On-device inference for the owner only.** Merged GGUF, decrypting the vault locally. This lets the owner use the private vault while grantees never touch it.
  3. **Policy tiering.** The vault stays client-encrypted and is never used for grantee inference. Only grant-published facets are decrypted server-side.
- **Recommendation:** v1 uses 3 plus 2. Make an honest product claim ("the operator cannot read the vault; grantee chats use only what you publish"). Add 1 later.
- **Training risk:** the LoRA itself memorises the vault. If the adapter trains on private text, grantees can extract it. Train only on publishable text, or treat the adapter as being at the vault's sensitivity level.

## 5. Output-side leak filter

- **Presidio:** mature and MIT-licensed NER-based PII detection. It catches names and identifiers but not paraphrased secrets, and its scores miss real PII at default thresholds. It is integrated in LiteLLM (output parsing) and in NeMo Guardrails (`detect sensitive data on output`, in both the LLMRails and IORails engines) (https://docs.nvidia.com/nemo/guardrails/configure-guardrails/guardrail-catalog/third-party/presidio).
- **NeMo Guardrails:** active NVIDIA project; it adds GLiNER PII on retrieval.
- **LLM Guard (Protect AI):** output scanners (Sensitive, BanSubstrings, Regex). **[UV]** maintenance cadence after Palo Alto's acquisition of Protect AI.
- **None of these detect verbatim quotes.** For that, build your own check: n-gram or MinHash overlap between each reply and the out-of-scope (vault) corpus, plus a deny-list of third-party names from the owner's contacts.
- **Recommendation:**
  - Run Presidio (plus a GLiNER model) on each reply, with a custom recognizer seeded from names in out-of-scope chunks.
  - Add an n-gram overlap check against non-granted chunks (block at ≥8-gram matches; built in S4a as a keyed hash index of Vault word 5-grams, `twin/leak.py`, so the 8-gram figure was the research suggestion).
  - Log blocks for the owner to review.
  - Treat the filter as defence in depth. It is not the boundary; the boundary is items 3 and 4.

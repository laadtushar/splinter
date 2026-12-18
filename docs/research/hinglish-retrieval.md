# Hinglish retrieval on Supabase pgvector: embedding model, hybrid search, retrieval unit

Question: which embedding model, and which hybrid of pgvector similarity, Postgres full-text and model-written query expansion, best retrieves short WhatsApp/Instagram-style Hinglish messages (romanised Hindi mixed with English) inside Supabase? And should the retrieval unit be one message or a ~256-token exchange?
Constraints: runs inside Supabase (pgvector index types and dimension limits); cost to embed ~35k short messages; the embedding provider would receive pseudonymised text, so prefer self-hosting or a provider with clear no-training terms.
Researched 2026-12-18. Confidence tags: [Certain] = read in the primary source; [Likely] = strong inference from sources; [Guessing] = our judgement, to be tested.
Already learned in this project (aggregate only): keyword BM25 alone missed paraphrased questions, and adding LLM-written English/Hinglish search words fixed the misses we tried.

## TL;DR

1. **No public benchmark measures our exact case**: romanised-Hinglish queries against a romanised-Hinglish chat corpus. The nearest evidence comes from two sources. One is a romanised Indic → native-script study, where BGE-M3 was the best of three open encoders. The other is a code-switching benchmark (Chinese/Japanese–English), where Qwen3-Embedding had the best absolute scores. So the ranking below is a shortlist to measure on our frozen set, not a verdict [Certain on the gap; Likely on the shortlist].
2. **Shortlist, in test order:** (1) **Qwen3-Embedding-0.6B** (Apache-2.0, self-hostable, Matryoshka output from 32 to 1024 dims, instruction-aware); (2) **BGE-M3** (MIT, self-hostable, 1024 dims); (3) **multilingual-e5-large-instruct** (MIT, a cheap baseline); (4) an API control, used only if a self-hosted model loses clearly: **gemini-embedding-001 on the paid tier** (best MMTEB retrieval score in the table we have; the paid tier is "not used to improve our products") or **OpenAI text-embedding-3-small** ($0.02 per 1M tokens; no training on API data by default). Do not use Supabase's built-in `gte-small`, which is English-only.
3. **Cost does not decide anything.** 35k short messages come to roughly 0.5–3M tokens, depending on the unit and on overlap. That is under $0.10 on text-embedding-3-small and under $0.50 on gemini-embedding-001; self-hosting costs only CPU time [Likely: arithmetic from the list prices]. Privacy and quality decide.
4. **Hybrid search:** use three ranked lists fused by RRF (k≈60). They are (a) Postgres full-text search with the `simple` config over the message text **plus the LLM-written expansion terms**, (b) `pg_trgm` similarity for spelling variants (kya/kyaa, nahi/nhi), and (c) pgvector cosine over the exchange embedding. Unlike the published romanised-Indic failures, our corpus and queries share a script, so the lexical channel works and should be kept [Likely]. Query rewriting toward **English** helps; rewriting toward **Devanagari** hurts badly [Certain, in the cited study's setting].
5. **Retrieval unit:** keep one Record per message, but embed and return a **~256-token exchange** of consecutive messages. Match the lexical lists at message level and collapse each hit to its parent exchange. On LoCoMo, 256-token chunks were the best chunk-RAG setting at both k=1 and k=2 [Certain]. Single messages are often too short ("haan", "ok bhai") to embed meaningfully [Guessing]. Test message, exchange and message-lexical+exchange-dense units on the frozen post-T set before committing.
6. **pgvector fit:** 1024 dims sits well under the 2,000-dim HNSW limit for `vector` (4,000 for `halfvec`). Use `halfvec(1024)` with HNSW. Our As-of and Facet filters need iterative index scans (pgvector ≥ 0.8). At 35k rows an exact scan is also viable [Certain on the limits; Likely on the rest].

---

## 1. What the benchmarks say, and how far they transfer

### 1.1 Romanised Indic queries (closest evidence) — arXiv 2612.23682 (Dec 2026)
- The setup: 421 queries in Hindi, Tamil and Telugu, romanised with human validation, run against a **native-script** corpus. Retrievers: BM25, mE5-base, mE5-large, BGE-M3 [Certain].
- Results in nDCG@10 (native / romanised / English queries): BM25 0.320 / 0.007 / 0.001; mE5-large 0.655 / 0.390 / 0.548; **BGE-M3 0.665 / 0.427 / 0.570**. BGE-M3 was best in every query form [Certain]. In the paper's words, "romanizing a query costs more than asking it in a different language altogether" [Certain].
- What helped: "rank fusion over a query, its rule-based transliteration and an LLM rewrite closes 34.4%" of the gap. The best single fix was a 3B LLM rewrite into English (0.4755 vs 0.4271 for doing nothing). "Asked to rewrite into native script, the same model ... reaches 0.2018—less than half of doing nothing". Blanket transliteration reached 0.0895, because "41% of tokens [are] genuine English words" [Certain].
- **How far it transfers:** BM25 failed there only because a romanised query "shares essentially no characters with a native-script corpus". Our records are romanised too, so that failure does not apply to us. The two findings that do carry over are about direction: an English rewrite helps, and a native-script rewrite or transliteration hurts [Likely].
- Source: https://arxiv.org/abs/2612.23682

### 1.2 Code-switched queries, other language pairs — CSR-L / CS-MTEB, arXiv 2604.17632 (Apr 2026)
- Queries were human-rewritten into **Chinese–English and Japanese–English** code-switching, so Hindi is not covered. CS-MTEB adds 9 more languages mixed with English, none of them Indic [Certain].
- CSR-L-Chinese average nDCG@10 (original → code-switched): BM25 37.59 → 31.03; mE5-large 49.66 → 42.76; **bge-m3 42.03 → 39.65 (smallest drop, −2.38)**; **Qwen3-Embedding-0.6B 65.11 → 60.37 (−4.74)**; Qwen3-Embedding-8B 69.88 → 66.20 [Certain].
- Its conclusions: "code-switching is a persistent performance bottleneck, degrading even strong multilingual models", and "Multilingual models generally exhibit a smaller relative decline than their English-only counterparts". Cross-encoder rerankers "do not exhibit superior resistance" [Certain].
- **How far it transfers:** this shows multilingual training matters and that Qwen3-0.6B has the highest absolute scores at its size. It cannot rank models on romanised Hindi [Likely].
- Source: https://arxiv.org/abs/2604.17632

### 1.3 Representation evidence — arXiv 2603.19771, 2606.13537
- In multilingual encoders, Hindi–English code-mixed text sits "loosely connected to either language", and "models process code-mixed text through an English-dominant semantic subspace" (2603.19771) [Certain].
- In BGE-M3 dense retrieval, "English acts as the strongest mixing partner for every non-English document language" (2606.13537) [Certain].
- Both support the existing design choice of an **English-gloss key per chunk**, and support writing query expansions in English plus Hinglish rather than in Devanagari [Likely].

### 1.4 General multilingual quality (MMTEB) — Qwen3-Embedding model card
- MMTEB retrieval column, copied from the MTEB leaderboard on 2025-05-24 per the card: Gemini Embedding 67.71; **Qwen3-Embedding-0.6B 64.64**; text-embedding-3-large 59.27; Cohere-embed-multilingual-v3.0 59.16; multilingual-e5-large-instruct 57.12; **BGE-M3 54.60** [Certain: the table is the vendor's copy of the leaderboard].
- MMTEB has no romanised-Hinglish chat task, so these numbers rank general multilingual ability only [Likely].
- Source: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B

## 2. Ranked shortlist

| # | Model | Licence / where it runs | Dims for pgvector | Evidence for Hinglish | Provider sees text? |
|---|---|---|---|---|---|
| 1 | Qwen3-Embedding-0.6B | Apache-2.0, self-host | MRL "32 to 1024" → `halfvec(1024)` (or 512) | Best absolute CSR-L scores at its size; MMTEB retrieval 64.64; instruction-aware, so the query side can carry "retrieve Hinglish chat messages that answer…" | No |
| 2 | BGE-M3 | MIT, self-host | 1024 | Best of the 3 encoders on romanised Indic (2612.23682); smallest code-switch drop on CSR-L | No |
| 3 | multilingual-e5-large-instruct | MIT, self-host, 512-token limit | 1024 | Baseline; mE5-large trails BGE-M3 in both studies | No |
| 4a | gemini-embedding-001 (paid tier) | API, $0.15/1M | 3072 by default; must truncate to ≤ 2000 (`vector`) or ≤ 4000 (`halfvec`) | Top MMTEB retrieval (67.71); no code-mix study found | Yes; paid tier "not used to improve our products", free tier "Yes" |
| 4b | text-embedding-3-small | API, $0.02/1M | 1536 (`dimensions` parameter can shorten it) | Used by the Mem0 LoCoMo study; no code-mix study found | Yes; "We do not train our models on your data by default" |
| ✗ | Supabase `gte-small` (built into Edge Functions) | MIT | 384 | "This model exclusively caters to English texts" | — |

Sources: BGE-M3 card https://huggingface.co/BAAI/bge-m3 ("more than 100 working languages", licence MIT, 8192-token sequence length) [Certain]; Qwen3 card above (licence apache-2.0; "Embedding Dimension: Up to 1024, supports user-defined output dimensions ranging from 32 to 1024"; 32K sequence length) [Certain]; mE5-instruct card https://huggingface.co/intfloat/multilingual-e5-large-instruct ("low-resource languages may see performance degradation"; `max_length=512`) [Certain]; gte-small https://huggingface.co/Supabase/gte-small [Certain]; Gemini pricing https://ai.google.dev/gemini-api/docs/pricing (gemini-embedding-001 "Paid Tier ... $0.15", "Used to improve our products | Yes [free] | No [paid]"; gemini-embedding-2 $0.20) [Certain, read 2026-12-18]; OpenAI model page https://developers.openai.com/api/docs/models/text-embedding-3-small ("$0.02" per 1M tokens) and https://openai.com/enterprise-privacy/ (updated January 8, 2026: "We do not train our models on your data by default") [Certain].

**Why Qwen3-0.6B goes ahead of BGE-M3 despite 1.1** [Guessing; this is exactly what the frozen-set test decides]: BGE-M3 won the only romanised-Indic study, but that study did not include Qwen3. Qwen3-0.6B beat BGE-M3 by ~20 nDCG points in absolute terms on the code-switching benchmark and by ~10 points on MMTEB retrieval. Its instruction prefix is a cheap lever for informal chat. If the frozen set shows BGE-M3 ahead, swap the order; only a re-embed job changes (design "Change vectors").

**Not evaluated here:** Cohere embed v4, Voyage, Jina v3/v4, EmbeddingGemma, and Indic-specific encoders such as InDIM (arXiv 2612.23664, which is not a retrieval embedder). None of them appeared in the code-mix retrieval studies we found. Add them only if the top three all fail.

## 3. Hybrid search design in Supabase

- **Supabase's recipe:** `tsvector` plus GIN, pgvector with HNSW, and RRF in a SQL function with `full_text_weight`, `semantic_weight`, `rrf_k` (default 50) (https://supabase.com/docs/guides/ai/hybrid-search) [Certain]. Its example uses the `'english'` config, which stems words and drops stop words. That would wrongly stem Hinglish tokens, so use `'simple'` [Likely]. Postgres' `simple` dictionary lowercases each token and checks it against a stop-word file (https://www.postgresql.org/docs/current/textsearch-dictionaries.html) [Certain].
- **Spelling variants:** romanised Hindi has no standard spelling (2612.23682: "the genuinely Indic tokens are informally romanized and conform to no transliteration scheme") [Certain]. Add a `pg_trgm` list using a GIN `gin_trgm_ops` index and `%` / `word_similarity`, which matches kya/kyaa and nahi/nhi without a transliterator (https://www.postgresql.org/docs/current/pgtrgm.html) [Likely].
- **Query expansion:** keep the LLM-written English plus Hinglish search words that already fixed our paraphrase misses. Feed them into the FTS and trigram lists, and embed the original question as the dense query. **Never** rewrite or transliterate into Devanagari (§1.1) [Likely].
- **Fusion:** RRF with k=60, as in Cormack et al. 2009 and as used in 2612.23682, or Supabase's 50. The difference is small and can be tuned on the frozen set [Guessing]. Three lists: FTS(text + gloss + expansion), trigram(text), dense(exchange).
- **pgvector limits:** HNSW and IVFFlat index `vector` up to 2,000 dims, `halfvec` up to 4,000, `bit` up to 64,000. HNSW "has better query performance than IVFFlat (in terms of speed-recall tradeoff), but has slower build times and uses more memory", and needs no training step (https://github.com/pgvector/pgvector, README at v1.0.0) [Certain]. All shortlisted self-hosted models fit in `vector(1024)`. `halfvec` halves storage at "2 * dimensions + 8" bytes [Certain].
- **Filters:** As-of, Facet and RLS filters can cut HNSW result counts. pgvector's README says "Before 1.0, enable iterative index scans" (`SET hnsw.iterative_scan = strict_order`), so on a 0.8.x install this setting is needed [Certain on the text]. Check which version Supabase ships: `select extversion from pg_extension where extname = 'vector';` [open question]. At 35k rows, an exact (unindexed) scan under filters is also an option. Its latency is unmeasured [Guessing].
- **Reranker:** optional and later. CSR-L found cross-encoders no more robust to code-switching [Certain], so a reranker is not the first lever.

## 4. Retrieval unit: single message vs ~256-token exchange

Evidence:
- On LoCoMo (multi-session chat), Mem0's chunk-RAG sweep with text-embedding-3-small found that **256-token chunks were best at both k=1 (50.15 J) and k=2 (60.97 J)**. 128 tokens scored 47.77 / 59.56 and 1024 scored 40.74 / 50.68 (arXiv 2504.19413, Table 2) [Certain].
- LongMemEval: "round is the more optimal granularity", where a round is one user turn plus the reply. Adding extracted facts as extra keys raised recall@k by 9.4% (arXiv 2410.10813; see temporal-memory.md) [Certain].
- WhatsApp messages are often a few tokens long, and a lone "haan" or "ok" carries no retrievable meaning [Guessing; to be measured as a share of messages under N tokens].

Recommendation [Likely]: keep **one Record per message** for storage, deletion and quoting. Build a **retrieval unit of ~256 tokens of consecutive messages**, cut at gaps of more than X minutes, with speaker labels and the English-gloss key. Embed that unit. Run the lexical lists at message level and map each hit to its parent unit. Return units in time order (as the design already says).

Test on the frozen post-T set: A) message-only (dense + lexical), B) exchange-only, C) message-lexical + exchange-dense with collapse to the unit. Cross these with the top three models, giving 9 cells. Measure recall@5/10 and MRR on the frozen questions, report a paired bootstrap CI for each cell, and pick a winner only if its CI clears the others.

## 5. Open questions that could change the recommendation

1. Is any romanised-Hinglish retrieval benchmark (query and corpus both romanised) published? We found none. Our frozen set is therefore the only evidence for the model choice.
2. Which pgvector version runs on our Supabase project? This decides whether iterative scans exist and need setting.
3. How do Qwen3-0.6B and BGE-M3 compare on CPU latency and memory for embedding queries at request time, and where do they run (a Supabase Edge Function cannot host a 0.6B model; a small Python service can)? [Guessing] Queries and documents must be embedded by the same model, so an API model cannot serve queries alone; if self-hosting at request time is impractical, the whole choice moves to an API model.
4. Gemini or OpenAI could win on quality. If one does, confirm that the paid-tier / API no-training terms cover pseudonymised friend messages under the project's consent model (docs/research/legal-pii.md) before sending any Record text.

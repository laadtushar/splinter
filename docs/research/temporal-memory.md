# Temporal / long-term memory prior art for Splinter

Question: does LLM-agent memory research suggest a better Record store or Self-model design for a Twin that answers As-of a date?
Scope: MemGPT/Letta, Zep/Graphiti, A-Mem, Mem0, Generative Agents, HippoRAG 2, LongMemEval, LoCoMo, TimelineQA, LSC/lifelog, and 2025–2026 temporal-memory work. Confidence tags: [Certain] = read in the primary source; [Likely] = strong inference from sources; [Guessing] = our design judgement.

## TL;DR

1. Keep raw Records as the thing retrieved and quoted. Every paper that compared fact or summary memory with raw text against equal budgets found the raw text as good or better for single-fact recall. Extracted facts help when used as **extra index keys** and for multi-session and temporal questions [Certain: LongMemEval §5.2–5.3; LifeDialBench 2604.11182].
2. Add an **append-only, bi-temporal Fact/Episode layer** between Records and the Self-model. Our version differs from Graphiti in one way: the "transaction" axis has to be the *Record's event_date* (when the person knew or said it), not the time we ingested it. Otherwise an As-of query sees supersessions that happened after the As-of date [Likely].
3. Never overwrite or delete on update (Mem0-style). Overwriting destroys the history an As-of query needs, and offline evaluation hides the damage [Certain: 2604.11182].
4. Evaluate with LongMemEval's five abilities plus TimelineQA's query types, add three As-of-specific categories (future-leak abstention, historical-state, pre-knowledge), and run the evaluation **online** (strictly causal).

---

## 1. Systems

### MemGPT / Letta (arXiv 2310.08560)
- **Stores:** a tiered "OS" memory. Main context = system prompt, a *working context* that the agent edits itself, and a FIFO message queue. External context = *recall storage* (the full message log) and *archival storage* (arbitrary text in "PostgreSQL ... with vector search enabled via the pgvector extension ... HNSW index"). The LLM moves data between tiers with function calls; when memory is under pressure, a recursive summary is written over evicted messages [Certain].
- **Time/updates:** none explicit. Updates happen when the agent rewrites the working context, which is destructive [Certain].
- **Numbers:** 93.4% on DMR with gpt-4-turbo. Zep showed that a full-context baseline gets 94.4% on DMR, so DMR does not tell these systems apart [Certain: 2501.13956 §4.2].
- **Reusable:** its archival store is already our substrate (pgvector + HNSW). A "core memory block" is the same idea as injecting a compact Self-model snapshot into the prompt. **Not reusable:** self-directed edits, because they make As-of answers depend on the order of past interactions and cannot be reproduced.

### Zep / Graphiti (arXiv 2501.13956)
- **Stores:** a three-tier graph. Episodic nodes are the raw messages. A semantic entity/edge subgraph holds facts, and every edge points back to its episodes. Community summaries come from label propagation. Retrieval is cosine + BM25 + graph BFS, then a reranker.
- **Time:** explicitly bi-temporal: "the system tracks four timestamps: t′created and t′expired ∈ T′ monitor when facts are created or invalidated in the system, while t_valid and t_invalid ∈ T track the temporal range during which facts held true." Relative dates ("two weeks ago") are resolved against the episode's reference timestamp. When a new edge contradicts an old one, "it invalidates the affected edges by setting their t_invalid to the t_valid of the invalidating edge"; nothing is deleted [Certain].
- **Numbers (vendor-run):** LongMemEval_S, gpt-4o: 71.2% vs 60.2% full-context. Temporal-reasoning 62.4 vs 45.1. Knowledge-update 83.3 vs 78.2. But single-session-assistant drops 94.6 → 80.4, and with gpt-4o-mini knowledge-update also drops (76.9 → 74.4) [Certain]. The Mem0 paper's re-run puts Zep at 65.99 J overall on LoCoMo [Certain: 2504.19413 Table 2]. Results depend heavily on the harness. A 2026 paper complains that systems appear "at wildly different scores across sources" (Engram, 2606.09900 abstract) [Certain].
- **Reusable:** the four-timestamp edge schema, invalidate-don't-delete, relative-date resolution prompts, and episode provenance on every fact. A 2026 overlay study found that Graphiti's temporal-KG evidence gets "0.812 evidence support but only 0.425 conflict accuracy". Exposing explicit state roles to the reader raised conflict accuracy to 0.725 (A-TMA, 2607.01935) [Certain]. **Lesson:** timestamps in the store are not enough; the reader needs labelled current/historical/transition evidence.

### A-Mem (arXiv 2502.12110)
- **Stores:** Zettelkasten notes m = {content, timestamp, keywords, tags, LLM context description, embedding, links}. New notes link to their nearest neighbours, and "memory evolution" rewrites the neighbours' context, keywords and tags [Certain].
- **Time/updates:** only a timestamp field. Evolution mutates old notes in place, so a note's description can come to contain knowledge from after its own date [Certain on the mechanism; Likely on the implication].
- **Numbers:** in the Mem0 paper's harness, A-Mem scores 48.38 J overall and 49.91 J on temporal questions on LoCoMo [Certain]. On the 2026 LifeDialBench, A-Mem roughly ties plain RAG [Certain].
- **Reusable:** LLM-generated keywords and context as *additional keys*. **Hazard for As-of:** in-place evolution leaks the future into the past.

### Mem0 / Mem0g (arXiv 2504.19413)
- **Stores:** atomic natural-language facts extracted per message pair, with a rolling summary and the last 10 messages as context. Mem0g adds an entity–relation graph [Certain].
- **Updates:** an LLM tool call chooses "ADD ... UPDATE ... DELETE for removal of memories contradicted by new information; and NOOP" [Certain]. Mem0g marks graph relations invalid rather than removing them [Likely, from the paper's description of conflict resolution].
- **Numbers (LoCoMo, LLM-judge J):** Mem0 66.88, Mem0g 68.44, full-context 72.90, best chunk-RAG ≈61 (k=2, 256-token chunks). Temporal J: Mem0 55.51, Mem0g 58.13, OpenAI memory 21.71, "primarily due to missing timestamps in most generated memories" [Certain]. So structured memory still lost to full context and won mainly on tokens and latency.
- **Independent result:** on the year-long, online-evaluated LifeMem, Mem0 scores 9.4–15.2 open-ended accuracy vs RAG's 36–40. When restricted to memories created before the query, it recovered only 34.9% of the answers it lost: "the required information was likely overwritten during the offline memory construction" (2604.11182) [Certain].
- **Reusable:** the extraction prompt shape and the ADD/UPDATE/NOOP classification, but only as an *append + supersede* operation, never DELETE.

### Generative Agents (Park et al., arXiv 2304.03442)
- **Stores:** a memory stream of observations plus *reflections*. Reflections are LLM-generated higher-level insights that "cite the particular records that served as evidence", and they are retrievable like any memory [Certain].
- **Retrieval:** score = recency + importance + relevance, each min-max scaled with α = 1. Recency is an exponential decay with factor 0.995 per game-hour *since last access*. Importance is a 1–10 LLM rating fixed at creation. Reflection runs when the sum of importance exceeds 150, which happens about 2–3 times a day [Certain].
- **Reusable:** the Self-model already is a reflection layer with evidence links, which validates the design. Two changes: (i) decay must be computed from **As-of minus event_date**, never from last access (access time is non-causal for a Twin) [Likely]; (ii) an importance/salience score at Record ingest is a cheap retrieval prior [Guessing that it helps for real personal data].

### HippoRAG 2 (arXiv 2502.14802)
- **Stores:** an open KG of LLM-extracted triples with synonym edges, plus **passage nodes** that link phrases back to their source passages. Retrieval runs Personalized PageRank seeded by query–triple and query–passage similarity, with an LLM "recognition memory" filter on the triples [Certain].
- **Time:** none [Certain].
- **Numbers:** "7% improvement in associative memory tasks over the state-of-the-art embedding model" (NV-Embed-v2). The paper also notes that GraphRAG/LightRAG-style structures do worse than plain RAG on factual memory, because summarisation adds "LLM-generated noise" [Certain].
- **Reusable:** the principle that the *graph should route to passages, not replace them*. PPR is a possible later add-on for multi-hop "who introduced me to X" questions. It is not a priority.

## 2. Benchmarks: what they test and what wins

### LongMemEval (arXiv 2410.10813, ICLR 2025)
- 500 questions covering five abilities: information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and **abstention**. The abstention set is 30 questions "modif[ied] into 'false premise' questions". Six reported types: single-session-user/assistant/preference, multi-session, knowledge-update, temporal-reasoning [Certain].
- **What wins** (their ablations, which matter most to us):
  - *Value granularity:* "round is the more optimal granularity". Replacing values with facts or summaries "negatively impacts QA ... due to information loss", **except** for multi-session questions, where facts help [Certain].
  - *Key expansion:* indexing key = value + extracted user facts gives "9.4% higher recall@k ... 5.4% higher accuracy". Fact-only keys are worse than value-only keys. Merging at index time beats merging ranks at query time [Certain].
  - *Time-aware query expansion:* an LLM infers a date range from the question and filters values indexed by the dates *of events they mention*. This adds +6.8–11.3% temporal recall, but only with a strong LLM: "Llama 8B ... struggles ... often hallucinating" [Certain].
  - *Reading:* Chain-of-Note + JSON-structured memories, sorted by timestamp, give "as much as 10 absolute points" [Certain].
- Judge: GPT-4o with type-specific prompts, ≥90% agreement with experts. Abstention agreement is 0.97/0.90, among the lowest [Certain].

### LoCoMo (arXiv 2402.17753)
- About 300-turn, multi-session person–person dialogues. QA categories: single-hop, multi-hop, temporal, open-domain/commonsense, **adversarial** (unanswerable). Humans score 87.9 F1 overall; gpt-4-turbo scores 32.1 [Certain].
- Findings: long-context models collapse on adversarial questions (gpt-3.5-16K: 2.1%) and are "prone to misassigning dialogs or events to the wrong speaker". RAG over *observations* (extracted speaker facts with turn pointers) beats RAG over raw dialog at top-5 (41.4 vs 31.7 F1; temporal 41.9 vs 21.3). Session summaries do not help despite high recall [Certain].
- Note the tension with LongMemEval: LoCoMo used gpt-3.5 readers and small k. LongMemEval with stronger readers found raw rounds plus fact *keys* best. Both agree that facts help temporal and multi-session questions [Likely].

### TimelineQA (arXiv 2306.01069)
- Lifelogs are modelled as **episodes** with start/end time and location, which may be nested. Query classes: **atomic** (one episode), **multi-hop**, **aggregate** (count/sum/avg/argmax/list), and **temporal** (durations, ordering, "last time") [Certain].
- Results: with an oracle retriever, a fine-tuned Tapex table-QA reader reaches 59.0 on multi-hop. The breakdown is **average 11.1%**, count 75.9, argmax 47.2. Accuracy falls to 4.3% when the evidence set has more than 1000 episodes [Certain]. Atomic QA depends on retrieval: zero-shot RAG EM is 8.4, fine-tuned 40.3 [Certain].
- **Reusable:** an aggregate question ("how many times did I go to Goa before 2020?") should be answered by **SQL over a structured episode table**, not by an LLM reading retrieved text. Postgres fits this well.

### Lifelog Search Challenge and lifelog QA
- LSC 2022–24 review (2506.06743): the field moved to CLIP/BLIP embeddings plus LLM conversational retrieval. Tasks are known-item, QA and ad-hoc. Evaluation is interactive with a human in the loop, which matters less to us [Certain].
- **LifeDialBench (2604.11182, 2026)** matters most here. It is a year-long synthetic lifelog with an **Online Evaluation protocol** that "strictly adheres to temporal causality". Offline construction leaks the future: whether future memories were retrieved predicts correctness with AUROC 0.64–0.68. And "simple raw-text retrieval (RAG) consistently outperforms structured memory paradigms" because of "lossy compression". Temporal retrieval is "a universal bottleneck" [Certain]. This is essentially our As-of setting.

## 3. 2025–2026 temporal-memory work (selected)

| Paper | Idea | Relevance |
|---|---|---|
| TSM, *Beyond Dialogue Time* (2601.07468) | Index memories on a **semantic timeline** (when the event happened), not dialogue time. Consolidate runs of related episodes into **durative memories** (persistent states). Up to +12.2 abs accuracy on LongMemEval/LoCoMo [Certain] | Our Records carry record time, but a message on 28 May about a trip on 29 May needs event time. Durative memories ≈ Self-model "states" |
| MemStrata (2606.26511) | Deterministic (subject, relation) supersession in a bi-temporal ledger. "Cosine AUROC for separating contradictions from duplicates is 0.59". RAG serves superseded values 15–40% of the time when forced to answer; supersession brings that to ~0% [Certain] | Similarity alone cannot detect updates; a structured key is needed. Introduces a **stale-fact-error rate** metric |
| A-TMA (2607.01935) | "Ghost memory": old, current and transition facts mixed at read time. Fix: label evidence *current / historical / transition* and infer the state view the query asks for [Certain] | Directly applicable to how As-of evidence is serialised |
| TEM (2610.21900), PACMI (2610.05732) | Versioned facts linked to sources; provenance-aware *cascading* invalidation of dependent memories [Certain from abstracts] | Cascading invalidation is how Self-model claims should react when a supporting fact is superseded |
| ScrubJay-MEM (2608.04746) | Per-memory, type-conditioned decay coefficients [Certain from abstract] | Supports our floor-plus-decay idea, with decay rates set per Facet type |
| LongMemEval §5.4; RL-guided temporal localization (2610.23598) | Apply temporal constraints **at the retrieval stage** so temporally wrong but semantically similar items do not crowd out the right ones [Certain from abstract] | We already filter by event_date < as_of. We also need a filter on the question's *target* time window |

## 4. Answers

### (a) Add an extracted fact/episode layer? **Yes, but additive and bi-temporal (strictly, tri-temporal).** [Likely]
Evidence: facts as keys improve recall and accuracy (LongMemEval). Facts and observations help temporal and multi-session questions (LongMemEval, LoCoMo, Mem0g). Lossy replacement hurts (LongMemEval, LifeDialBench). Overwriting breaks causality (LifeDialBench on Mem0). Similarity alone cannot detect supersession (MemStrata).

Proposed `fact` / `episode` rows (Postgres, under the same RLS as Records):
- `subject, predicate, object` (normalised), `text`, `facet`, `source_record_ids[]` (non-empty, the evidence link)
- **valid time:** `valid_from`, `valid_to` (nullable, with granularity: day/month/year; extracted like Graphiti, resolved against the Record's event_date)
- **knowledge time:** `known_from` = min(event_date of supporting Records); `superseded_at` = event_date of the superseding Record; `superseded_by`
- **system time:** `extracted_at`, `extractor_version` (audit and reproducibility only)
- `state_role` derived at query time: current / historical / transition

As-of predicate: `known_from < :as_of AND (superseded_at IS NULL OR superseded_at >= :as_of)`. Graphiti's `t′expired` is ingestion time, which is wrong for us: a supersession learned from a 2024 Record must not apply to an As-of-2022 query, even though it was ingested before the query ran [Likely]. Extraction must see only Records ≤ the Record being processed (process in event_date order). Otherwise LLM context resolution leaks the future, the way A-Mem's evolution does [Likely].

Episodes (TimelineQA-style, with start/end/location/participants and nesting) are the right unit for aggregates and durations. Count/sum/"last time" questions should be routed to SQL [Likely]. The Self-model should cite fact/episode ids, and through them Records. When a fact is superseded, the claims that cite it should be re-weighted (PACMI-style cascade) [Guessing on benefit size].

### (b) Evaluation with abstention [Likely]
Adopt a combined taxonomy, so reviewers recognise each category:
- From **LongMemEval:** information extraction, multi-session, temporal reasoning, knowledge update, abstention (false premise). Reuse its GPT-4o judge prompts, including the knowledge-update rule ("contains some previous information along with an updated answer ... correct").
- From **TimelineQA:** atomic / multi-hop / **aggregate** / temporal (duration, ordering, last-time).
- From **LoCoMo:** adversarial (speaker misattribution), which matters for a Twin answering *as* the person.
- **New, As-of-specific:** (i) *future-leak abstention*: the answer exists only in Records after As-of, so the Twin must say it does not know yet; (ii) *historical-state*: the value that held at As-of differs from today's; (iii) *pre-knowledge*: the event happened before As-of but the person learned of it later.
- Protocol: **online/causal**, as in LifeDialBench: build the store incrementally, query at each As-of, and never use a store built on the full history.
- Metrics: accuracy per category; abstention precision/recall (false-abstention vs hallucination, reported separately); **stale-fact-error rate** and **future-leak rate** (MemStrata-style, forced-answer and abstain-allowed); retrieval recall@k against gold Record ids. Also report a full-context baseline wherever the corpus fits, because the systems above often lose to it (Mem0 Table 2).
- Validate the judge on 30 items per category against the human owner, as LongMemEval did. Abstention and preference were the weakest judge categories [Certain].

### (c) Chunking chat threads [Likely]
- Store each message as a Record (that is the value). Index a **round/exchange** unit (a message plus the replies around it in a short time window) as the primary retrieval chunk. LongMemEval found rounds beat sessions for strong readers. Mem0's RAG sweep peaked at 256 tokens (60.97 J at k=2) and fell for 1k–4k chunks [Certain].
- Add **topic segments** (SeCom 2502.05589: turn-level is "fragmentary", session-level "too much irrelevant information", summaries lose information; segment-level beats all three on LoCoMo) as a second granularity, split by topic and by inactivity gaps [Certain for SeCom's claim; Guessing on the gap heuristic].
- Expand keys, not values: key = chunk text + extracted facts + event dates (LongMemEval Table 3). Return chunks to the reader sorted by time and as JSON, with the speaker made explicit. LoCoMo found speaker misattribution to be a main failure [Certain].
- Index the person's own lines separately from the other party's. LongMemEval kept "only the user-side utterances" for keys [Certain]. For a Twin, the person's own messages are the main evidence of voice and stance [Guessing].

### (d) Hinglish / code-mixed retrieval [evidence is indirect]
- No memory benchmark is code-mixed [Likely; none found].
- Script gap: BGE-M3 loses 97% (Chinese) and 49% (Russian) MRR@10 on romanised queries. Fine-tuning on a 50/50 native/romanised mix largely closes the gap (2505.08411) [Certain; Hindi not tested].
- Multilingual encoders process romanised Hindi-English "through an English-dominant semantic subspace" and code-mixed inputs stay "loosely connected to either language" (2603.19771) [Certain].
- **Romanised questions retrieve worse than English ones.** Over 421 human-checked romanised Hindi, Tamil and Telugu queries against native-script documents, English queries beat the romanised ones by 0.1426 nDCG@10 for the strongest retriever; searching with the query, its transliteration and a rewrite together closes 34.4% of the gap ([2612.23682](https://arxiv.org/abs/2612.23682), abstract re-read 2027-01-02) [Certain]. In the full text BGE-M3 is the best of three models, at 0.665 for native script, 0.427 for romanised and 0.570 for English; an English rewrite of the romanised query helps (0.4755) and a native-script rewrite hurts (0.2018) (read 2026-12-18) [Certain]. So a Hinglish question is not rewritten into Devanagari [Likely].
- Switching languages inside one sentence lowers every retriever tested, by up to 27%, for Chinese and Japanese mixed with English: Qwen3-Embedding-0.6B from 65.11 to 60.37, bge-m3 from 42.03 to 39.65 ([2604.17632](https://arxiv.org/abs/2604.17632), read 2026-12-18) [Certain; Hindi not tested].
- We found no benchmark with both the questions and the documents in romanised Hinglish (searched 2026-12-18). The study's own dev set therefore decides: `splinter.eval.retrieval_select` compares bge-m3, multilingual-e5-large-instruct and Qwen3-Embedding-0.6B on it.
- Implications [Guessing]: (1) keep the lexical path, but use Postgres `simple` text search config (no English stemming) plus `pg_trgm` for spelling variants (nahi/nahin/nhi); (2) add an LLM-normalised English gloss of each chunk as an extra *key* (the same key-expansion pattern); (3) include Hinglish, Devanagari and mixed queries as an evaluation slice and report recall per script; (4) test a code-mixed-capable embedder against the default before fine-tuning.

## Recommended changes (ranked)

1. **Record store: make all derived memory append-only with supersession.** No UPDATE/DELETE of facts, notes or claims; set `superseded_at`/`superseded_by`. (Mem0 overwrite failure, LifeDialBench.) [Likely high impact]
2. **Record store (new Fact/Episode sub-layer): bi-temporal facts keyed to Records.** Use valid time plus *knowledge time = source event_date*, extract in event order, and use the As-of predicate in §4a. Ingestion time is for audit only. [Likely]
3. **Evaluation: build the online/causal As-of benchmark.** LongMemEval + TimelineQA + LoCoMo-adversarial categories, plus the three As-of categories; stale-fact and future-leak rates; abstention P/R; a full-context baseline. [Likely]
4. **Record store: key expansion and time-aware query expansion.** Index chunk + facts + event dates. An LLM extracts the question's target time window, which filters on *event time*, combined with the existing `event_date < as_of`. Use a strong model for the range extraction. [Certain that it helps on LongMemEval]
5. **Self-model: state-role labelling at read time.** Serialise evidence as current / historical / transition relative to As-of, and have the reader resolve which state the question asks for (A-TMA). [Likely]
6. **Self-model: evidence-cascade re-weighting.** When a cited fact is superseded, recompute the claim's weight. Compute decay from (As-of − event_date) with per-Facet rates, never from access time. [Guessing on effect size]
7. **Record store: episode table + SQL routing for aggregate and duration questions** (TimelineQA). [Likely]
8. **Record store: chunking.** Message = value; round = primary key; topic segment = secondary; speaker-explicit JSON reading with Chain-of-Note. [Likely] (Built: exchange unit; not built: topic segments.)
9. **Record store: Hinglish robustness.** `simple` FTS config + trigram + English-gloss key; per-script evaluation slice. [Guessing] (Built: `simple` FTS, `pg_trgm`; not built: English-gloss key.)

## Not worth adopting

- **Agentic self-editing memory (MemGPT working-context edits, A-Mem memory evolution).** It mutates the past with later knowledge and is not reproducible As-of.
- **Mem0's DELETE/overwrite update policy** (keep its extraction prompts only).
- **Replacing Records with facts or summaries as the retrieved unit.** This causes information loss in LongMemEval, LoCoMo (summaries) and LifeDialBench.
- **GraphRAG/LightRAG-style community summaries and Zep community nodes, for now.** HippoRAG 2 reports that they degrade factual QA. Revisit PPR over a fact graph only if multi-hop evaluation shows a gap.
- **Similarity-threshold contradiction detection** (AUROC 0.59). Use structured (subject, predicate) keys plus an LLM check instead.
- **Recency computed from last access** (Generative Agents). It is non-causal for As-of.
- **DMR as an evaluation**: full context already solves it.
- **Vendor-reported head-to-head numbers** (Zep vs Mem0) as design evidence. Harnesses disagree.

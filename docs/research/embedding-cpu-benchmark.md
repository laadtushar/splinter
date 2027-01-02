# Embedding models on CPU: measured latency, memory and cold start (Cloud Run 2 vCPU / 4 GiB)

Measured 2026-12-18. Tags: **[Certain]** measured here, **[Likely]** inferred from measurements or sources, **[Guessing]** not verified. It replaces the "10–30 s cold start [Guessing]" and "100–400 ms [Guessing]" lines in an earlier hosting note, which was replaced by `deploy/README.md` and is not in this repository, with measurements, and states what is still unmeasured. Synthetic data only; no real Records were read.

## What this answers
Can the three shortlisted embedders (ticket #36) run live-query embedding in-process on Cloud Run CPU, how much of the free tier does a query use, and is `min-instances 1` needed? **It does not say which model retrieves best:** retrieval quality is chosen on the pre-T development set (pre-registration Amendment 1e), and the frozen-set comparison is reported only, as descriptive; nothing here measures it.

## Models
| Model | Params / dims | Weights file (HF API) | Note |
|---|---|---|---|
| `Qwen/Qwen3-Embedding-0.6B` | 0.6B / 1024 | `model.safetensors` 1136 MiB (BF16) | query instruction prefix |
| `BAAI/bge-m3` | 568M / 1024 | `pytorch_model.bin` 2166 MiB (no safetensors) | no prefixes |
| `intfloat/multilingual-e5-large-instruct` | 560M / 1024 | `model.safetensors` 1068 MiB | instruction prefix on queries only |

**e5 variant: `-instruct`.** Ticket #36 names it as the baseline and the hosting note's vendor MTEB figure (63.22) is for it. It needs no `passage:` prefix, and the plain `multilingual-e5-large` is the same XLM-R-large architecture, so its cost should match [Likely]; it was not run. The harness knows both prefix sets.

## Method (what was run)
- Scripts: `scripts/embedding_cpu_bench/` (`make_inputs.py`, `worker.py`, `run_model.sh`, `variants.sh`, `aggregate.py`). Models loaded through `sentence_transformers.SentenceTransformer(device="cpu")` with the same query/passage prefixes the harness uses (`MODEL_PREFIXES`); `max_seq_length=512`; fp32 unless marked bf16.
- **One model at a time**; its HF cache (`HF_HOME` private to the run) was deleted afterwards.
- **Cold start** = a fresh `python worker.py` process, from a timestamp taken in the shell just before spawning to the return of the first `encode()`. It spans interpreter start, `import torch`/`sentence_transformers`, model load and one embedding. It excludes anything Cloud Run adds (VM and container start, image pull). Per model and thread count: the first process after download plus 3 repeat processes; the table gives the median and range of the 3 repeats (OS page cache warm). The first-after-download process hit a colder page cache and is reported separately.
- **Warm query latency**: 100 distinct synthetic messages (Hinglish/English, mean 7.3 words, from `splinter.synthetic.generate`, seeds 0–7), embedded one at a time (batch 1) after 6 warm-up calls, timed with `perf_counter`; p50/p95 and max from the 100 samples. Qwen and e5-instruct queries carry the instruction prefix, so they are ~31 tokens against ~13 for bge-m3 (mean over the 100, model tokenizers).
- **Batch throughput**: 32 passages of exactly 256 model tokens (ids cut from shuffled synthetic messages), `batch_size=8`, one timed pass after an 8-passage warm-up.
- **Threads**: `torch.set_num_threads(2)` (mimics 2 vCPU) and 4 (the whole VM). This caps torch's intra-op threads but does not pin the process to 2 cores [Certain: not pinned].
- **RSS**: `resource.getrusage(RUSAGE_SELF).ru_maxrss` at the end of the run (includes the load transient).
- **bf16**: `model_kwargs={"dtype": torch.bfloat16}`, 2 threads, one full run per model. Fidelity: cosine of the 100 bf16 query embeddings against the fp32 ones (renormalised).

## Environment [Certain]
Intel Xeon @ 2.10 GHz, 4 vCPU (1 thread/core), 15.7 GiB RAM, a shared cloud VM; flags include `avx512`, `avx512_vnni`, `avx512_bf16`, `amx_int8` (`lscpu`). Python 3.12.3, torch 2.16.0+cpu, sentence-transformers 5.7.0, transformers 4.57.6, numpy 2.5.5, onnxruntime 1.32.0, optimum 2.1.0. CPU steal during runs was 14–360 jiffies (0.14–3.6 s) per process, about 3% or less of a run's wall time.

## Results [Certain, one VM, one process per cell except cold start]
| Model | Variant | Threads | Query p50 / p95 / max (ms) | 256-tok passages/s (tok/s) | RSS peak (MiB) | Cold start median (range of 3), s |
|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | fp32 | 2 | 370 / 432 / 466 | 0.72 (185) | 3817 | 8.4 (7.9–8.8) |
| Qwen3-Embedding-0.6B | fp32 | 4 | 283 / 341 / 372 | 1.23 (314) | 3817 | 8.4 (8.1–8.5) |
| Qwen3-Embedding-0.6B | bf16 | 2 | 177 / 205 / 233 | 2.42 (620) | 1886 | 8.8 (1 run) |
| bge-m3 | fp32 | 2 | 253 / 351 / 369 | 1.11 (283) | 2464 | 8.4 (7.8–8.6) |
| bge-m3 | fp32 | 4 | 141 / 184 / 1461 | 1.78 (456) | 2392 | 8.3 (8.1–8.8) |
| bge-m3 | bf16 | 2 | 92 / 104 / 108 | 5.31 (1361) | 3657 | 8.4 (1 run) |
| multilingual-e5-large-instruct | fp32 | 2 | 234 / 272 / 283 | 1.03 (265) | 3628 | 9.8 (9.3–10.0) |
| multilingual-e5-large-instruct | fp32 | 4 | 204 / 267 / 301 | 1.72 (440) | 3611 | 9.3 (9.1–9.5) |
| multilingual-e5-large-instruct | bf16 | 2 | 107 / 124 / 143 | 4.20 (1076) | 2543 | 9.6 (1 run) |

| Model | HF cache after runs (GiB) | First cold start after download, 2 threads (s) | …of which model load (s) | bf16 vs fp32 query cosine (mean / min) |
|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 1.12 | 9.3 | 3.4 | 0.99987 / 0.99980 |
| bge-m3 | 4.25 | 18.0 | 12.0 | 0.99993 / 0.99987 |
| multilingual-e5-large-instruct | 1.06 | 14.7 | 9.7 | 0.99996 / 0.99992 |

Notes on the numbers:
- Download size is the HF cache after loading. bge-m3's 4.25 GiB is about twice its 2.12 GiB `pytorch_model.bin`; the extra ~2.1 GiB matches `onnx/model.onnx_data` (2162 MiB) in the repo [Likely, the cache was deleted before I listed it]. The weights a torch deployment needs are the "Weights file" column above.
- bge-m3's bf16 RSS peak (3657) is higher than its fp32 peak because its weights are a pickled fp32 `.bin` that is loaded whole and then cast [Likely]; converting once to bf16 safetensors in the image should remove it (not tested).
- The bge-m3 4-thread p95 is fine but one query took 1461 ms (max); it is an outlier in one process [Certain it occurred, cause unknown].
- The first-after-download cold starts (9–18 s) are the closest thing here to a cold disk cache; the 3 repeats read weights from the page cache. Cloud Run's real image/file path was not measured.
- Query p50 at 2 threads is 1.15–1.8× the 4-thread value, so threads matter but less than proportionally.

### Attempted and not reported
- **Discarded first Qwen run** (default threads, 64 passages, batch sizes 8 and 32): query p95 3.5 s (mean 555 ms), 1.35 passages/s at batch 8 and 0.80 at batch 32, RSS peak 5.4 GiB at batch 32. It was a protocol test; later runs used a smaller batch, which is why the RSS is lower. The p95 outliers did not recur in 8 later processes.
- **torch dynamic int8** (`quantize_dynamic` on `nn.Linear`, Qwen, 2 threads): p50 389 ms (no faster than fp32's 370) and embeddings numerically identical to fp32 (cosine 1.00000), so I do not believe the quantisation took effect; inconclusive, not used. Peak RSS 6.4 GiB.
- **ONNX int8 via `sentence-transformers` backend="onnx"**: the fp32 export of Qwen worked (35 s) but `export_dynamic_quantized_onnx_model(..., "avx512_vnni")` was killed for memory in this session. ONNX/int8 numbers are therefore **absent**, not "slow".

## Harness
`core/src/splinter/eval/retrieval_bench.py` (tests: `core/tests/test_retrieval_bench.py`, run without the `bench` extra). Records plus (query, relevant record ids) items, a model name and a unit (`message`, `exchange`, `window`); dense and BM25 (stdlib Okapi, k1 1.5, b 0.75) indexes; RRF k=60 (depth 100); Recall@1/5/10, MRR@10, nDCG@10 for each system (dense, bm25, rrf). `load_manifest()` reads a frozen set manifest (`{"records": [...], "items": [{"query", "relevant": [ids]}]}`); no real items exist in the repo. Recall@k is over Records (share of relevant Records covered by the top-k units), MRR and nDCG over units; see the module docstring.

Smoke run, to show the wiring only: `python -m splinter.eval.retrieval_bench --smoke --smoke-messages 30 --models intfloat/multilingual-e5-large-instruct --threads 4` ran in 49 s on a 210-message synthetic corpus with 38 template paraphrase queries (message 210 units, exchange 11, window 11). The corpus repeats ~14 templates, so its scores (e.g. RRF Recall@5 0.52 message / 0.91 exchange) say nothing about quality or about the unit choice. Do not cite them.

## What this means for Cloud Run
Billing rules read on the [pricing page](https://cloud.google.com/run/pricing) 2026-12-18 [Certain]: with request-based billing, CPU and memory are billed while an instance starts, shuts down, or handles a request; the free tier is 180,000 vCPU-s, 360,000 GiB-s and 2M requests a month (us-central1 basis; the page lists other regions); usage rounds up to 100 ms.

**Per query** (2 vCPU / 4 GiB, billed wall time rounded up to 100 ms, fp32, 2 threads, p50): Qwen 0.4 s → 0.8 vCPU-s and 1.6 GiB-s; bge-m3 0.3 s → 0.6 and 1.2; e5-instruct 0.3 s → 0.6 and 1.2. With bf16: 0.2 s (Qwen) or 0.1 s (bge-m3, e5) → 0.4 / 0.2 vCPU-s [Likely: p50 of this VM, not Cloud Run's CPU]. At 0.8 vCPU-s the free tier covers about 225,000 queries a month on vCPU-seconds and the same on GiB-seconds. At the stated load (tens of conversations a day) the queries are a rounding error [Likely].

**Per cold start**: the measured part is ~8–10 s warm-cache and ~15–18 s with a colder page cache, at 2 vCPU × 4 GiB ≈ 17–36 vCPU-s and 34–72 GiB-s (startup is billed). If every one of 50 conversations a day paid one, that is ~1,500 cold starts a month, ~30,000 vCPU-s, 17% of the free vCPU allowance [Likely]. Free-tier cost is not the constraint; waiting is.

**Is `min-instances 1` needed?** Not for the free tier and, I think, not for a closed study [Likely]: the first request after idle waits roughly 9–18 s here plus Cloud Run's container start and image pull, which I did not measure [Guessing: a few seconds to ~10 s for a multi-GiB image with weights baked in]. So the 10–30 s guess stands as plausible; it is now a measured 8–18 s plus an unmeasured platform part. Cheaper than paying for an always-on instance (about $32 to 39 a month at Cloud Run's list price, read 2026-12-18): have the web app send a `/healthz` ping when a friend opens the chat page, so the instance is up while they type, and set `min-instances 1` only for scheduled sessions if that is not enough.

**Memory is the real risk.** fp32 Qwen and e5-instruct peak at 3.6–3.8 GiB (93% of a 4 GiB instance) before the web server, tokenizer threads or a second request. Use bf16 (1.9 GiB Qwen, 2.5 GiB e5; bge-m3 needs the one-off conversion above) or an 8 GiB instance. bf16 is only fast where the CPU has AMX or `avx512_bf16`, as here [Likely]; Cloud Run's CPU flags are unverified, so run `lscpu` in a Cloud Run job before relying on bf16. Without those flags bf16 may be slower than fp32 [Likely].

**Bulk embedding is not a Cloud Run job.** At 2 threads fp32, 1 M tokens of 256-token exchanges is 1 M / 185–283 tok/s = 59–90 min; at bf16 on this CPU 12–27 min. Run ingestion as an offline batch.

## Recommendation
1. **Infrastructure does not eliminate any of the three.** All answer a live query at 2 threads in fp32 with p95 ≤ 432 ms, within a 4 s end-to-end budget by an order of magnitude. Choose among them on retrieval quality from the pre-T development set (Amendment 1e), not on latency.
2. If quality ties, **bge-m3** is the cheapest to serve (fastest at both precisions, 568M parameters), at the price of the largest download and a `.bin` that needs conversion. Qwen3-0.6B is the slowest (about 1.5× bge-m3 in fp32) but is the smallest download. [Likely]
3. Run in bf16 with weights baked into the image if Cloud Run's CPU supports it (verify first); otherwise fp32 on an 8 GiB instance. Keep `min-instances 0` with a page-open warm-up ping; revisit only if measured first-reply latency from Cloud Run exceeds the agreed budget.
4. Still to measure before the paper states a serving claim: the same worker inside a Cloud Run container (cold start, CPU flags, 2 vCPU enforced), bf16 retrieval quality against fp32 on the development set, ONNX/int8 (the memory failure above), and `multilingual-e5-large` without the instruct variant if it is kept.

## Limits of this measurement
One VM, noisy neighbours possible; 100 queries per cell from a single process (no confidence interval across restarts, except the 3 cold-start repeats); queries are synthetic statements of ~7 words, not real questions; batch figure is a single timed pass; 2 threads is a cap, not 2 pinned cores; the page-cache state is controlled only by order (the container does not permit verified cache drops).

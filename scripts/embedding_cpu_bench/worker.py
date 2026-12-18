"""CPU embedding benchmark worker (see docs/research/embedding-cpu-benchmark.md). One fresh process = one cold start. Phases: import, load, first embedding, 100 warm queries, batch throughput."""
import argparse, json, os, resource, statistics, sys, tempfile, time
T0 = time.time()
STEAL0 = int(open('/proc/stat').readline().split()[8])  # process start proxy; parent also records its own spawn time
ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--backend", default="torch"); ap.add_argument("--model-kwargs", default="{}")
ap.add_argument("--spawn-ts", type=float, default=T0); ap.add_argument("--cold-only", action="store_true")
ap.add_argument("--tag", default=""); ap.add_argument("--prefix-model", default=None); ap.add_argument("--int8", action="store_true"); ap.add_argument("--quant-file", default=None)
a = ap.parse_args()
res = {"model": a.model, "threads": a.threads or "default(4)", "backend": a.backend, "tag": a.tag}
t = time.time()
import torch, numpy as np
from splinter.eval.retrieval_bench import SentenceTransformerEmbedder, MODEL_PREFIXES
if a.threads: torch.set_num_threads(a.threads)
res["torch_threads"] = torch.get_num_threads()
res["t_import_s"] = time.time() - t
from sentence_transformers import SentenceTransformer
t = time.time()
kw = json.loads(a.model_kwargs)
if 'dtype' in kw: kw['dtype'] = getattr(torch, kw['dtype'])
if a.backend == "onnx":
    m = SentenceTransformer(a.model, backend="onnx", device="cpu", model_kwargs=kw or None)
else:
    m = SentenceTransformer(a.model, device="cpu", model_kwargs=kw or None)
if a.int8:
    m[0].auto_model = torch.ao.quantization.quantize_dynamic(m[0].auto_model, {torch.nn.Linear}, dtype=torch.qint8)
m.max_seq_length = 512
qp, pp = MODEL_PREFIXES.get(a.prefix_model or a.model, ("", ""))
res["t_load_s"] = time.time() - t  # includes int8 quantisation when --int8
def enc(texts, q, bs=16):
    return m.encode([(qp if q else pp) + x for x in texts], batch_size=bs, normalize_embeddings=True, convert_to_numpy=True)
qs = json.load(open(os.path.join(os.path.dirname(__file__), "queries.json")))
t = time.time(); first = enc([qs[0]], True); res["t_first_embed_s"] = time.time() - t
res["cold_start_s"] = time.time() - a.spawn_ts   # parent spawn -> first embedding returned
res["rss_after_first_embed_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
if not a.cold_only:
    enc(qs[1:6], True)  # extra warm-up
    lat = []
    for q in qs[:100]:
        t = time.perf_counter(); enc([q], True); lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    res["query_ms"] = {"p50": statistics.median(lat), "p95": lat[int(0.95 * len(lat)) - 1], "max": lat[-1], "min": lat[0], "mean": statistics.mean(lat), "n": len(lat)}
    res["query_tokens_mean"] = float(np.mean([len(m.tokenizer(qp + q)["input_ids"]) for q in qs[:100]]))
    np.save(os.path.join(os.path.dirname(__file__), "out", f"qemb_{a.tag}.npy"), enc(qs[:100], True))
    # 256-token passages built from synthetic text, cut to exactly 256 model tokens (no special tokens)
    corpus = open(os.path.join(os.path.dirname(__file__), "corpus.txt")).read()
    ids = m.tokenizer(corpus, add_special_tokens=False)["input_ids"]
    passages = [m.tokenizer.decode(ids[s:s + 256]) for s in range(0, 32 * 251, 251)]
    res["passage_tokens"] = float(np.mean([len(m.tokenizer(p, add_special_tokens=False)["input_ids"]) for p in passages]))
    res["passage_tokens_note"] = "ids cut at 256, decode->re-encode may differ by a few tokens"
    enc(passages[:8], False)  # warm-up
    for bs in (8,):
        reps = []
        for _ in range(1):
            t = time.perf_counter(); enc(passages, False, bs); reps.append(time.perf_counter() - t)
        best = min(reps)
        res[f"batch_bs{bs}"] = {"passages_per_s": len(passages) / best, "tokens_per_s": len(passages) * res["passage_tokens"] / best, "runs_s": reps}
res["steal_jiffies"] = int(open("/proc/stat").readline().split()[8]) - STEAL0
res["rss_peak_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
res["versions"] = {"torch": torch.__version__}
print("RESULT " + json.dumps(res))

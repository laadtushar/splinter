import json, statistics, glob, os, numpy as np
import sys; O=sys.argv[1].rstrip("/") + "/"  # the out/ directory
def rd(f):
    p=O+f
    return [json.loads(l[7:]) for l in open(p) if l.startswith("RESULT")] if os.path.exists(p) else []
for s in ["qwen","bge","e5i"]:
    kb=open(O+f"{s}_cachekb.txt").read().strip() if os.path.exists(O+f"{s}_cachekb.txt") else "?"
    print(f"== {s}  HF cache after runs: {int(kb)/2**20:.2f} GiB")
    full=rd(f"{s}.jsonl")+rd(f"{s}_variants.jsonl")
    for r in full:
        q=r["query_ms"]; b=r["batch_bs8"]
        print(f"  {r['tag']:14s} thr={r['torch_threads']} q p50={q['p50']:.0f} p95={q['p95']:.0f} max={q['max']:.0f} ms | batch {b['passages_per_s']:.2f} p/s {b['tokens_per_s']:.0f} tok/s | RSS peak {r['rss_peak_mb']:.0f} MB | cold {r['cold_start_s']:.1f}s load {r['t_load_s']:.1f}s first {r['t_first_embed_s']:.2f}s steal {r['steal_jiffies']}")
    cold=rd(f"{s}_cold.jsonl")
    for th in (2,4):
        c=[r for r in cold if r["torch_threads"]==th]
        if c: print(f"  cold-only thr={th}: n={len(c)+1} cold_start_s {[round(r['cold_start_s'],1) for r in c]} median={statistics.median(r['cold_start_s'] for r in c):.1f} rss {max(r['rss_peak_mb'] for r in c):.0f}")
    # fidelity vs fp32 2-thread embeddings
    base=O+f"qemb_{s}_t2.npy"
    for f in sorted(glob.glob(O+f"qemb_{s}_*.npy")):
        if f!=base and "first" not in f and "_t4" not in f and os.path.exists(base):
            a,b=np.load(base),np.load(f); a=a/np.linalg.norm(a,axis=1,keepdims=True); b=b/np.linalg.norm(b,axis=1,keepdims=True); cos=(a*b).sum(1)
            print(f"  fidelity {os.path.basename(f)} vs fp32: cos mean={cos.mean():.5f} min={cos.min():.5f}")

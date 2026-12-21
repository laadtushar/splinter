"""QLoRA throughput and memory smoke test for the A3 base model, on Modal.

Measures SFT tokens/s and peak GPU memory (rank 16 and 64), a DPO-shaped step
(chosen+rejected batch plus an adapter-off reference pass), and batched
generation speed, for Qwen3-4B-Base with a 4-bit NF4 base and LoRA on all
linear layers, 512-token packed sequences, batch 4, gradient checkpointing
(training-protocol.md section 4).

Data: only the public synthetic EXP-001 file (data/exp-001/train.jsonl). Never
point this at real Records; real-data runs follow Amendments 1l and 1m.

Cost: one GPU container, 15-minute timeout. On an A10 (about USD 1.44/h with
4 cores and 32 GiB) a full run is about USD 0.20 to 0.35 (2026-12-21).

Run on Modal: modal run scripts/modal_smoke.py
Run on a local GPU: python scripts/modal_smoke.py
Both print one JSON line with the same fields.
"""
import json

import modal

app = modal.App("splinter-smoke")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.57.6", "peft==0.22.0", "bitsandbytes==0.51.0",
                 "accelerate==1.16.0", "hf_transfer", "huggingface_hub")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .run_commands("python -c \"from huggingface_hub import snapshot_download; "
                  "snapshot_download('Qwen/Qwen3-4B-Base', local_dir='/model')\"")
)


def measure(model_path="/model"):
    import os
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import json, time, random, urllib.request, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "cuda": torch.version.cuda}
    url = "https://raw.githubusercontent.com/laadtushar/splinter/main/data/exp-001/train.jsonl"
    rows = [json.loads(l) for l in urllib.request.urlopen(url).read().decode().splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.pad_token = tok.pad_token or tok.eos_token
    texts = [f"{r['prompt']}\n{r['completion']}{tok.eos_token}" for r in rows]
    # pack into 512-token sequences, as planned in training-protocol.md section 4
    ids = []
    for t in texts:
        ids.extend(tok(t)["input_ids"])
    L = 512
    seqs = [ids[i:i + L] for i in range(0, len(ids) - L, L)]
    out["synthetic_tokens"] = len(ids)
    out["packed_seqs_512"] = len(seqs)

    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    out["compute_dtype"] = str(dt)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=bnb,
                                                dtype=dt, device_map={"": 0})
    out["load_s"] = round(time.time() - t0, 1)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})

    def run(rank, steps=25, bs=4):
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                         target_modules="all-linear", task_type="CAUSAL_LM")
        m = get_peft_model(base, cfg)
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4)
        torch.cuda.reset_peak_memory_stats()
        random.seed(0)
        tokens, t_start = 0, None
        for s in range(steps + 3):
            batch = torch.tensor(random.sample(seqs, bs), device="cuda")
            if s == 3:
                torch.cuda.synchronize(); t_start = time.time(); tokens = 0
            loss = m(input_ids=batch, labels=batch).loss
            loss.backward(); opt.step(); opt.zero_grad()
            tokens += batch.numel()
        torch.cuda.synchronize()
        el = time.time() - t_start
        res = {"tok_per_s": round(tokens / el), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "final_loss": round(loss.item(), 3)}
        # DPO-shaped step: chosen+rejected (2x batch) with adapter on, plus a no-grad pass with adapter off
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t = time.time()
        try:
          for _ in range(3):
            b2 = torch.tensor(random.sample(seqs, 2 * bs), device="cuda")
            with torch.no_grad(), m.disable_adapter():
                m(input_ids=b2)
            m(input_ids=b2, labels=b2).loss.backward(); opt.step(); opt.zero_grad()
          torch.cuda.synchronize()
          res["dpo_step_s"] = round((time.time() - t) / 3, 2)
        except torch.OutOfMemoryError:
          res["dpo_oom"] = True; opt.zero_grad(); torch.cuda.empty_cache()
        res["dpo_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        return m, res

    def stage(name, fn):
        try:
            return fn()
        except torch.OutOfMemoryError:
            out[name] = {"oom": True, "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            torch.cuda.empty_cache()
            return None

    r = stage("sft_r16", lambda: run(16))
    if r:
        m, out["sft_r16"] = r
        base = m.unload()
    torch.cuda.empty_cache()
    r = stage("sft_r64", lambda: run(64))
    if not r:
        return out
    m, out["sft_r64"] = r

    # generation throughput: 32 prompts x 64 new tokens, greedy, batched
    m.eval(); tok.padding_side = "left"
    prompts = [r["prompt"] for r in rows[:32]]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        g = m.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    new = (g.shape[1] - enc["input_ids"].shape[1]) * g.shape[0]
    el = time.time() - t
    out["gen_32x64_s"] = round(el, 1)
    out["gen_tok_per_s"] = round(new / el)
    return out



@app.function(image=image, gpu=["L4", "T4", "A10"], timeout=900, cpu=4, memory=32768,
              max_containers=1, scaledown_window=2, restrict_modal_access=True)
def smoke():
    return measure("/model")


@app.local_entrypoint()
def main():
    print(json.dumps(smoke.remote()))


if __name__ == "__main__":
    # On the Owner's laptop: python scripts/modal_smoke.py  (downloads the base model from Hugging Face)
    print(json.dumps(measure("Qwen/Qwen3-4B-Base")))

"""The fine-tuned 4B open model as arm A3's generator (preregistration Amendment 1 item 4; offline generation, Amendment 1l).

`LocalGenerator` implements `twin.generate.Generator`, so A3 is the full Twin pipeline (retrieval, As-of filter, Self-model
brief, style pool, claim checker) with only the generating model swapped: `AskService(generator=LocalGenerator(...))`.

**No claim tags.** A 4B model trained on plain replies tags no claims, so every reply is returned as
`ReplyContract(reply_text=<text>, claims=(), commitments=())`. H2a counts claims with the blinded extractor (Amendment
1c, 1d), never from generator tags, so nothing registered needs them.

**The prompt is a fixed plain template** (`render_prompt`), because Qwen3-4B-Base is a base model and no chat template is
guaranteed: ChatML-style turn markers, which the Qwen3 vocabulary has as tokens, but written out by this file and not read
from the tokenizer. `system` blocks become one system turn, each message one turn of its role, then an open assistant turn the
model completes. The template's exact bytes are described by `TEMPLATE_SPEC`; its sha256 (`TEMPLATE_SHA256`) is recorded in
`Generation.params`. The training export must render its examples with this same template, or the adapter is prompted in a
format it was not trained on (a change to the template changes the sha256 on purpose).

**Decoding** is fixed and registered, never chosen per call: `DEFAULT_DECODING` (temperature, top_p, max_new_tokens, seed;
placeholders until the A3 addendum fixes them), overridable once per run (`decoding=`), every value recorded in `params`. The
seed is applied before every generation, so the same inputs, adapter and seed give the same reply on the same machine.
Output stops at the first end-of-turn marker (`STOP_MARKERS`); an empty reply is a failed generation (`UpstreamError`, as
`ClaudeGenerator`'s invalid-output path raises), never an empty answer shown to a rater.

`params` also carries what the A3 addendum (§7 step 4b) must record: the adapter's sha256, the base model's revision, the
seed and the decoding settings. `usage` holds the token counts and costs nothing (`pricing.LOCAL_MODEL_PREFIX`). The `model`
argument of `generate` (the budget's Claude model for this turn) is ignored: the generating model is the local one.

**Speed options (opt-in; the default path is unchanged).** `merge_adapter=True` folds the LoRA into the bf16 base weights at load
(`peft` `merge_and_unload()`; refused with `load_in_4bit`), and `batch_size > 1` lets `generate_batch` decode several prompts per call
(left padding, the same decoding settings). `params` then also carries `merged_adapter: true` and `batch_size: N`; a row without
those keys was produced by the default path (unmerged, one sequence at a time). One seed is set per batched call, so a sampled reply
can differ from the same prompt decoded alone. A sampled reply therefore depends on which prompts share its batch, so a caller that
runs several turns at once forms its batches from item order, never from arrival time: `ordered_batch(n)` (`OrderedBatch`, used by
`eval.replay --batch-size`).

Heavy imports (torch, transformers, peft) are lazy and live in `HFBackend` only; the backend is a seam (`TextBackend`) so the
tests, and anything without a GPU, inject a fake. Errors never carry prompt or reply text.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..twin.contract import ReplyContract
from ..twin.errors import UpstreamError
from ..twin.generate import Generation
from ..twin.pricing import LOCAL_MODEL_PREFIX, Usage

TEMPLATE_VERSION = "plain-chatml-v1"
TEMPLATE_SPEC = {
    "version": TEMPLATE_VERSION,
    "turn_open": "<|im_start|>{role}\n",
    "turn_close": "<|im_end|>\n",
    "system_join": "\n\n",  # the text of every system block, in order, one system turn
    "assistant_open": "<|im_start|>assistant\n",  # the prompt ends here; the model writes the reply
}
TEMPLATE_SHA256 = hashlib.sha256(json.dumps(TEMPLATE_SPEC, sort_keys=True).encode()).hexdigest()
STOP_MARKERS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")  # the reply ends at the first one found

DEFAULT_DECODING = {"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 512, "seed": 20261221}  # placeholders: the A3 addendum registers them
UNPINNED = "unpinned"


def _text(content: Any) -> str:
    """The text of a message or system block: a string, or Messages-API content blocks (`{"type": "text", "text": ...}`)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, Sequence) and all(isinstance(b, dict) and isinstance(b.get("text"), str) for b in content):
        return "\n".join(b["text"] for b in content)
    raise UpstreamError("the prompt holds a block with no text")


def render_prompt(system: Sequence[Any], messages: Sequence[dict]) -> str:
    """The model's prompt: one system turn, one turn per message, then the open assistant turn (see the module docstring)."""
    t = TEMPLATE_SPEC
    out = []
    sys_text = t["system_join"].join(_text(b) for b in system)
    if sys_text:
        out.append(t["turn_open"].format(role="system") + sys_text + t["turn_close"])
    for m in messages:
        out.append(t["turn_open"].format(role=m["role"]) + _text(m["content"]) + t["turn_close"])
    return "".join(out) + t["assistant_open"]


def cut_reply(raw: str) -> str:
    """The reply: `raw` up to the first end-of-turn marker, stripped."""
    end = min((i for i in (raw.find(m) for m in STOP_MARKERS) if i >= 0), default=len(raw))
    return raw[:end].strip()


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ADAPTER_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def adapter_sha256(adapter: str | os.PathLike) -> str:
    """The adapter's sha256: its weights file (`adapter_model.safetensors`, else `adapter_model.bin`) when `adapter` is a
    directory, or the file itself."""
    p = Path(adapter)
    if p.is_dir():
        for name in ADAPTER_FILES:
            if (p / name).is_file():
                return file_sha256(p / name)
        raise ValueError(f"the adapter directory holds none of {ADAPTER_FILES}")
    if not p.is_file():
        raise ValueError("the adapter path is not a file or directory")
    return file_sha256(p)


_COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def _download_metadata_commit(model_dir: Path) -> str | None:
    """The commit hash `huggingface_hub` records for a `local_dir` download: the first line of
    `<local_dir>/.cache/huggingface/download/config.json.metadata` (then the etag and a timestamp). None when the file is missing
    or its first line is not 40 lowercase hex characters."""
    meta = model_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        first = meta.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, UnicodeDecodeError, IndexError):
        return None
    return first if _COMMIT_RE.fullmatch(first) else None


def base_revision(base_model: str | os.PathLike) -> str:
    """The base model's revision, whenever one is knowable from disk: the commit hash of a Hugging Face cache snapshot directory
    (`.../snapshots/<hash>`), else the one `huggingface_hub` wrote beside a `local_dir` download (`config.json.metadata`), else the
    `_commit_hash` its `config.json` carries, else "unpinned"."""
    p = Path(base_model)
    if p.parent.name == "snapshots" and len(p.name) >= 40:
        return p.name
    h = _download_metadata_commit(p)
    if h:
        return h
    cfg = p / "config.json"
    if cfg.is_file():
        try:
            h = json.loads(cfg.read_text(encoding="utf-8")).get("_commit_hash")
        except ValueError:
            h = None
        if isinstance(h, str) and h:
            return h
    return UNPINNED


def checked_decoding(decoding: dict | None) -> dict:
    """`DEFAULT_DECODING` with `decoding` laid over it; an unknown key or a value of the wrong kind is refused."""
    out = dict(DEFAULT_DECODING) | dict(decoding or {})
    extra = sorted(set(out) - set(DEFAULT_DECODING))
    if extra:
        raise ValueError(f"unknown decoding settings {extra}; known: {sorted(DEFAULT_DECODING)}")
    for k in ("temperature", "top_p"):
        if isinstance(out[k], bool) or not isinstance(out[k], (int, float)):
            raise ValueError(f"decoding {k} must be a number")
    for k in ("max_new_tokens", "seed"):
        if isinstance(out[k], bool) or not isinstance(out[k], int):
            raise ValueError(f"decoding {k} must be an integer")
    if out["temperature"] < 0 or not 0 < out["top_p"] <= 1 or out["max_new_tokens"] < 1:
        raise ValueError("decoding needs temperature >= 0, 0 < top_p <= 1 and max_new_tokens >= 1")
    return out


@dataclass(frozen=True)
class Completion:
    text: str  # as decoded, end-of-turn marker included when the model wrote one
    input_tokens: int
    output_tokens: int


class TextBackend(Protocol):
    def complete(self, prompt: str, *, max_new_tokens: int, temperature: float, top_p: float, seed: int,
                 stop: Sequence[str]) -> Completion: ...

    # optional: `next_token_probs(prompt, tokens) -> list[float]`, the probability of each single-token string as the reply's first token
    # optional: `complete_batch(prompts, *, max_new_tokens, temperature, top_p, seed, stop) -> list[Completion]` (`HFBackend` has it)


class OrderedBatch:
    """`n` turns run at once, one thread each, whose `generate` calls reach the backend in batches fixed by turn order (#132).

    Each thread runs its whole turn inside `with batch.slot(i)`. A `generate` call there waits until every turn still running has
    also called `generate`; the waiting prompts then go out as one batch, in slot order. A turn that ends (or fails) without calling
    the generator leaves the batch when its slot closes, so it stalls nobody, and there is no timeout. The claim check's regenerations
    form the next batch the same way. So which prompts share a batch, and their order, depend only on the turns, not on thread timing:
    the same turns give the same batches, and on one machine the same sampled replies. `calls` lists the slots of every backend call, in order.

    All `n` slots must be entered, or the others wait for ever: give the pool at least `n` threads."""

    def __init__(self, generator: LocalGenerator, n: int):
        if not 1 <= n <= generator.batch_size:
            raise ValueError("an ordered batch holds 1 to batch_size turns")
        self.calls: list[tuple[int, ...]] = []
        self._generator, self._running = generator, set(range(n))
        self._waiting: dict[int, tuple[list, list]] = {}
        self._done: dict[int, Any] = {}
        self._cond = threading.Condition()

    @contextmanager
    def slot(self, i: int) -> Iterator[None]:
        current = self._generator._slot
        if getattr(current, "value", None) is not None or i not in self._running:
            raise ValueError("a slot is entered once, by one thread")
        current.value = (self, i)
        try:
            yield
        finally:
            current.value = None
            with self._cond:
                self._running.discard(i)
                self._run_if_complete()

    def _generate(self, i: int, system: list, messages: list) -> Generation:
        with self._cond:
            self._waiting[i] = (system, messages)
            self._run_if_complete()
            self._cond.wait_for(lambda: i in self._done)
            result = self._done.pop(i)
        if isinstance(result, UpstreamError):
            raise UpstreamError(str(result))  # its own exception per thread: one failed batch reaches every turn in it
        if isinstance(result, BaseException):
            raise result
        return result

    def _run_if_complete(self) -> None:
        """Lock held. Every turn still running waits here, so holding the lock through the backend call blocks nobody."""
        if not self._waiting or self._waiting.keys() != self._running:
            return
        slots = sorted(self._waiting)
        requests = [self._waiting[i] for i in slots]
        self._waiting = {}
        self.calls.append(tuple(slots))
        try:
            results = self._generator.generate_batch(requests, return_exceptions=True)
        except BaseException as e:  # noqa: BLE001 - whatever it is, the waiting threads must wake
            results = [e] * len(slots)
        self._done.update(zip(slots, results))
        self._cond.notify_all()


class LocalGenerator:
    """`twin.generate.Generator` over a local base model and an optional LoRA adapter (module docstring). `backend` is the
    seam: omitted, a `HFBackend` loads `base_model` (and `adapter`) on first use; the tests pass a fake."""

    def __init__(self, base_model: str, adapter: str | None = None, *, backend: TextBackend | None = None, decoding: dict | None = None,
                 load_in_4bit: bool = False, merge_adapter: bool = False, batch_size: int = 1):
        self.decoding = checked_decoding(decoding)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be an integer of at least 1")
        if merge_adapter and not adapter:
            raise ValueError("merge_adapter needs an adapter")
        if merge_adapter and load_in_4bit:
            raise ValueError("merge_adapter cannot be combined with load_in_4bit (a merge into 4-bit weights is lossy)")
        self.merge_adapter, self.batch_size = bool(merge_adapter), batch_size
        self.adapter_sha256 = adapter_sha256(adapter) if adapter else None
        self.base_model_name = Path(str(base_model).rstrip("/\\")).name
        self.model = f"{LOCAL_MODEL_PREFIX}{self.base_model_name}" + (f"+lora-{self.adapter_sha256[:12]}" if self.adapter_sha256 else "")
        self.params = {"generator": "local", "base_model": self.base_model_name, "base_model_revision": base_revision(base_model),
                       "adapter_sha256": self.adapter_sha256, "load_in_4bit": bool(load_in_4bit), "template": TEMPLATE_VERSION,
                       "template_sha256": TEMPLATE_SHA256, "stop_markers": list(STOP_MARKERS)} | self.decoding
        # how a reply was produced, recorded only when it differs from the default path (unmerged adapter, one sequence at a
        # time): a replay row without these keys was produced by the default path, and a results file of that path still resumes
        if self.merge_adapter:
            self.params["merged_adapter"] = True
        if self.batch_size > 1:
            self.params["batch_size"] = self.batch_size
        self._backend = backend
        self._slot = threading.local()  # `.value`: the `OrderedBatch` and slot the current thread is in
        self._recorded = threading.local()  # `.prompts`: where the current thread's `recorded_prompts` block collects
        self._load = (base_model, adapter, load_in_4bit, self.merge_adapter)

    @property
    def backend(self) -> TextBackend:
        if self._backend is None:
            self._backend = HFBackend(*self._load)
        return self._backend

    def provenance(self) -> dict:
        """What a results row records of the generator: its model id and every `params` entry (adapter sha256, base revision, seed ...)."""
        return {"model_id": self.model} | self.params

    def generate(self, system: Sequence[dict], messages: Sequence[dict], *, model: str | None = None) -> Generation:
        """One reply. Inside an `OrderedBatch` slot the call joins that batch; anywhere else the prompt is decoded alone."""
        system, messages = list(system), list(messages)
        prompts = getattr(self._recorded, "prompts", None)
        if prompts is not None:
            prompts.append((system, messages))
        slot = getattr(self._slot, "value", None)
        if slot is not None:
            return slot[0]._generate(slot[1], system, messages)
        return self._to_generation(self._complete(render_prompt(system, messages)), system, messages)

    @contextmanager
    def recorded_prompts(self) -> Iterator[list[tuple[list, list]]]:
        """The `(system, messages)` of every `generate` call the current thread makes in the block, in order: the exact prompt a Twin turn
        built, for scoring it again (`first_token_probs`, `sample_starts`)."""
        self._recorded.prompts = prompts = []
        try:
            yield prompts
        finally:
            self._recorded.prompts = None

    def first_token_probs(self, system: Sequence[Any], messages: Sequence[dict], tokens: Sequence[str]) -> list[float]:
        """The model's probability of each of `tokens` (single-token strings) as the first token of its reply. No decoding setting applies:
        these are the probabilities at temperature 1, before top-p. Nothing is generated."""
        prompt = render_prompt(list(system), list(messages))
        try:
            return [float(p) for p in self.backend.next_token_probs(prompt, list(tokens))]
        except UpstreamError:
            raise
        except Exception as e:  # noqa: BLE001 - as `_complete`
            raise UpstreamError(f"scoring failed: {type(e).__name__}") from None

    def sample_starts(self, system: Sequence[Any], messages: Sequence[dict], *, n: int, seed: int, max_new_tokens: int) -> list[str]:
        """The first `max_new_tokens` tokens of `n` sampled replies to one prompt, at the registered temperature and top-p. Drawn one at a
        time from `seed`, `seed + 1`, ...: each sample repeats on its own, and memory does not grow with `n` (five 4,000-token prompts in
        one batch run out of a 12 GiB card). A reply that is empty comes back as an empty string: it is a sample, not a failure."""
        prompt = render_prompt(list(system), list(messages))
        d = self.decoding
        try:
            done = [self.backend.complete(prompt, max_new_tokens=max_new_tokens, temperature=d["temperature"], top_p=d["top_p"],
                                          seed=seed + i, stop=STOP_MARKERS) for i in range(n)]
        except UpstreamError:
            raise
        except Exception as e:  # noqa: BLE001 - as `_complete`
            raise UpstreamError(f"sampling failed: {type(e).__name__}") from None
        return [cut_reply(x.text) for x in done]

    def ordered_batch(self, n: int) -> OrderedBatch:
        """`n` turns run at once with their generate calls batched in turn order (`OrderedBatch`); `n` is at most `batch_size`."""
        return OrderedBatch(self, n)

    def generate_batch(self, requests: Sequence[tuple[Sequence[Any], Sequence[dict]]], *, return_exceptions: bool = False) -> list:
        """One `Generation` per `(system, messages)` request, in order, same structure and params as `generate`. Requests go to the
        backend `batch_size` at a time (`complete_batch`, left-padded); with `batch_size` 1, or a backend without `complete_batch`,
        one at a time exactly as `generate` does. The seed is set once per batch call, so a sampled reply can differ from the
        one-at-a-time reply of the same prompt (greedy decoding agrees up to padding numerics). `return_exceptions` puts the
        `UpstreamError` of a failed or empty reply in its slot instead of raising."""
        reqs = [(list(s), list(m)) for s, m in requests]
        batched = self.batch_size > 1 and hasattr(self.backend, "complete_batch")
        out: list = []
        for lo in range(0, len(reqs), self.batch_size if batched else 1):
            chunk = reqs[lo:lo + (self.batch_size if batched else 1)]
            try:
                if not batched:
                    dones = [self._complete(render_prompt(*chunk[0]))]
                else:
                    dones = self._complete_batch([render_prompt(s, m) for s, m in chunk])
            except UpstreamError as e:
                if not return_exceptions:
                    raise
                out.extend([e] * len(chunk))
                continue
            for (system, messages), done in zip(chunk, dones):
                try:
                    out.append(self._to_generation(done, system, messages))
                except UpstreamError as e:
                    if not return_exceptions:
                        raise
                    out.append(e)
        return out

    def _complete(self, prompt: str) -> Completion:
        d = self.decoding
        try:
            return self.backend.complete(prompt, max_new_tokens=d["max_new_tokens"], temperature=d["temperature"], top_p=d["top_p"],
                                         seed=d["seed"], stop=STOP_MARKERS)
        except UpstreamError:
            raise
        except Exception as e:  # noqa: BLE001 - a model failure is a failed generation, whatever the library raised
            raise UpstreamError(f"generation failed: {type(e).__name__}") from None

    def _complete_batch(self, prompts: list[str]) -> list[Completion]:
        d = self.decoding
        try:
            done = list(self.backend.complete_batch(prompts, max_new_tokens=d["max_new_tokens"], temperature=d["temperature"],
                                                    top_p=d["top_p"], seed=d["seed"], stop=STOP_MARKERS))
        except UpstreamError:
            raise
        except Exception as e:  # noqa: BLE001
            raise UpstreamError(f"generation failed: {type(e).__name__}") from None
        if len(done) != len(prompts):
            raise UpstreamError("generation failed: batch size mismatch")
        return done

    def _to_generation(self, done: Completion, system: list, messages: list) -> Generation:
        reply = cut_reply(done.text)
        if not reply:
            raise UpstreamError("generation returned no usable answer (empty reply)")
        usage = Usage(input_tokens=int(done.input_tokens), output_tokens=int(done.output_tokens))
        return Generation(ReplyContract(reply_text=reply, claims=(), commitments=()), usage, self.model, dict(self.params),
                          {"system": system, "messages": messages})


def stop_kwargs(tok: Any, stop: Sequence[str]) -> dict[str, Any]:
    """`generate`'s stop settings: the markers' token ids when each is one token of the vocabulary (all three are in Qwen3's), else
    `stop_strings`. Both end a reply at the same token; the ids skip transformers' stop-string table, which it rebuilds over the whole
    vocabulary on every call (seconds per reply; RESEARCH_LOG 2026-12-21). A marker the model spells out in several ordinary tokens does
    not stop on ids, but `cut_reply` still cuts there."""
    ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stop]
    if stop and all(len(i) == 1 for i in ids):
        return {"eos_token_id": [i[0] for i in ids]}
    return {"stop_strings": list(stop), "tokenizer": tok}


class HFBackend:
    """Hugging Face transformers (+ peft for the adapter), loaded on construction; torch and friends import here only.
    Greedy when temperature is 0. The seed is set before each call (`torch.manual_seed` also seeds CUDA)."""

    def __init__(self, base_model: str, adapter: str | None = None, load_in_4bit: bool = False, merge_adapter: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kw: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoModelForCausalLM.from_pretrained(base_model, **kw)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
            if merge_adapter:
                self.model = self.model.merge_and_unload()  # the LoRA delta folded into the bf16 weights: no adapter matmuls per token
        self.model.eval()

    def complete(self, prompt: str, *, max_new_tokens: int, temperature: float, top_p: float, seed: int, stop: Sequence[str]) -> Completion:
        torch, tok = self._torch, self.tokenizer
        torch.manual_seed(seed)
        enc = tok(prompt, return_tensors="pt").to(self.model.device)
        sample = temperature > 0
        kw: dict[str, Any] = {"do_sample": sample, "max_new_tokens": max_new_tokens, **stop_kwargs(tok, stop),
                              "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
        if sample:
            kw |= {"temperature": temperature, "top_p": top_p}
        with torch.no_grad():
            out = self.model.generate(**enc, **kw)
        new = out[0, enc["input_ids"].shape[1]:]
        return Completion(tok.decode(new, skip_special_tokens=False), int(enc["input_ids"].shape[1]), int(new.shape[0]))

    def next_token_probs(self, prompt: str, tokens: Sequence[str]) -> list[float]:
        """One forward pass, no generation: the softmax over the whole vocabulary at the prompt's last position, read at each token."""
        torch, tok = self._torch, self.tokenizer
        ids = [tok(t, add_special_tokens=False)["input_ids"] for t in tokens]
        if any(len(i) != 1 for i in ids):
            raise ValueError("next_token_probs takes strings of exactly one token")
        enc = tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            logits = self.model(**enc, logits_to_keep=1).logits[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        return [float(probs[i[0]]) for i in ids]

    def complete_batch(self, prompts: Sequence[str], *, max_new_tokens: int, temperature: float, top_p: float, seed: int,
                       stop: Sequence[str]) -> list[Completion]:
        """Several prompts in one `generate` call: left padding (restored afterwards), the pad token set to the end-of-text token when
        the tokenizer has none, the same decoding settings and one seed set before the call. Each reply is cut of its trailing pad
        tokens, so `output_tokens` counts what the model wrote (an end-of-text token that doubles as the pad token is not counted)."""
        torch, tok = self._torch, self.tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        torch.manual_seed(seed)
        saved_side = tok.padding_side
        tok.padding_side = "left"
        try:
            enc = tok(list(prompts), return_tensors="pt", padding=True).to(self.model.device)
        finally:
            tok.padding_side = saved_side
        sample = temperature > 0
        kw: dict[str, Any] = {"do_sample": sample, "max_new_tokens": max_new_tokens, **stop_kwargs(tok, stop),
                              "pad_token_id": pad_id}
        if sample:
            kw |= {"temperature": temperature, "top_p": top_p}
        with torch.no_grad():
            out = self.model.generate(**enc, **kw)
        width = enc["input_ids"].shape[1]
        done = []
        for i in range(len(prompts)):
            new = out[i, width:]
            n = int(new.shape[0])
            while n > 0 and int(new[n - 1]) == pad_id:
                n -= 1
            done.append(Completion(tok.decode(new[:n], skip_special_tokens=False), int(enc["attention_mask"][i].sum()), n))
        return done

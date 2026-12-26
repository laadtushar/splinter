"""QLoRA trainers for the Voice style adapter: SFT on the training set `splinter.voice.export` writes, then DPO on the preference
export `splinter.feedback.export` writes (`docs/research/training-protocol.md` sections 2 to 5; preregistration Amendment 1l).

  python -m splinter.voice.train sft --config cfg.json --data <export dir> --out <new dir> --where laptop|modal [--seed N] [--check]
  python -m splinter.voice.train dpo --config cfg.json --data <preference export dir> --adapter <SFT adapter dir> --out <new dir> \
      --where laptop|modal [--seed N] [--check]
  python -m splinter.voice.train w1 --config cfg.json --data <elicitation export dir> --a3-adapter <A3 adapter dir> --out <new dir> \
      --where laptop|modal [--seed N] [--check]

Runs on the Owner's laptop or on Modal (`--where`, recorded, never inferred), on private data only: `--out` is refused inside the
public repo and must not exist. `--check` validates the config and the data and prints the plan; it imports no heavy library.

**Recipe** (training-protocol section 2; every number is a config field with the default shown in `SftConfig`):
4-bit NF4 base with double quantisation and bf16 compute, LoRA on all linear layers, alpha = 2 x rank, dropout 0.05, AdamW, linear
warm-up then a cosine schedule to zero, gradient checkpointing with `use_reentrant=False`, bf16 autocast. The loss is the token mean
over the Owner's target turn only (`loss_turns`); context turns and role headers are masked (`render.py`, the `plain-turns-v3`
template the local generator prompts with; its sha256 is in the export manifest, checked here, and in the run JSON). Seeds: `seed`
sets the LoRA initialisation, dropout and data order; the validation split does not depend on it, so seeds are compared on one
validation set (section 3: "the best pre-T validation seed").
**Splits** are the export's (`train` and `validation` per example: the last W weeks before T, whole sessions; `voice/export.py`); the
trainer only reads them. **Early stopping** (section 3: "Early-stop on validation loss (patience 3)"): the validation loss is evaluated
once per epoch; training stops after `patience` (default 3) consecutive epochs without a new best; the adapter kept is the best one
(saved whenever the loss improves). Every evaluation is in the run JSON's `epochs`, and `early_stopping` names the best epoch
and the kept one.

**DPO** starts from the SFT adapter loaded as trainable; the reference is that adapter before the first update, so its log-probabilities
are computed once, before training, with no second model in memory (section 4, "precomputed reference log-probabilities"). The loss is the
sigmoid DPO loss, `-log sigmoid(beta * ((pc - rc) - (pr - rr)))`, a small loop here instead of TRL (no new dependency; the loss is a
pure function tested without torch). The adapter's dropout is off, as in its reference (`voice.stack`). The run JSON records the mean
log-probability of the chosen and the rejected completions, for the reference (`counts.reference_logp`) and per epoch (`train_logp`): the
loss falls as well when both drop and the rejected one drops faster, and then the chosen reply has become less likely (arXiv 2410.08847).
A pair of decision letters is scored on the letter alone (`letter_only`). Validation is the export's own validation split (it is cut by
date, as the protocol asks); it picks the epoch only where it can judge what is trained (`validation_picks`).
KTO is not built here.

**W1** (Amendment 1g item 8, Amendment 1z) is the SFT loop with a second adapter beside A3's (`voice.stack`): A3's is loaded frozen, only the
new one trains and is saved, the run JSON has stage `w1` and A3's sha256 as `init_adapter_sha256`, and the run fails if A3's file changed.

**The run JSON** (`<out>/run.json`, mode 600; Amendment 1l item 3 and training-protocol section 5): the resolved config and its sha256, `seed`,
the data manifest sha256, train and validation id hashes, the sha256 and counts of the export's comparison with the test set (SFT), `template_sha256`, `where`, GPU name and count, library versions
(torch, transformers, peft, bitsandbytes, accelerate; read from package metadata), the code version, wall time, GPU-hours (wall time x
GPUs), train and validation loss per epoch, the base model id and revision, and the adapter's sha256. A run that fails writes the same
file with `status: "failed"` and the error's class name only. Heavy imports (torch, transformers, peft) happen inside `TorchBackend`, so
this module imports without them; tests inject a fake `Backend`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from ..eval.testset import canonical_bytes, manifest_hash
from ..feedback.exemplars import is_choice
from ..feedback.export import code_version_now, sha256_file
from ..private_files import PublicRepoError, read_rows, refuse_public_repo, write_private
from . import stack
from .export import ELICITATION_SOURCE, ExportError, load_overlap_report, load_training_dir
from .generate import UNPINNED, base_revision
from .render import IGNORE, TEMPLATE_SHA256, RenderError, drop_oldest_context, render_example, token_labels

RUN_FORMAT = "voice_run/1"
WHERE = ("laptop", "modal")
STAGES = ("sft", "dpo", "w1")
W1_MAX_RANK, W1_MAX_EPOCHS = 16, 3  # Amendment 1g item 8
LIBRARIES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
ADAPTER_FILE = "adapter_model.safetensors"
PREFERENCE_FORMAT_VERSION = 1



def letter_only(ids: Sequence[int], labels: Sequence[int]) -> list[int]:
    """`labels` with the loss on the completion's first token alone. For a decision row ("A." against "B.", `feedback.exemplars.is_choice`)
    that token is the letter, the only thing arms are scored on (`eval.decision_runner`, `p_a`). With the full stop and the end token
    in the loss, the pair is also "won" by making those two unlikely after the wrong letter, which changes no choice."""
    first = next(n for n, t in enumerate(labels) if t != IGNORE)
    return [t if n == first else IGNORE for n, t in enumerate(labels)]


def completion_is_whole(ids: Sequence[int], labels: Sequence[int], max_len: int) -> bool:
    """True unless the target was cut at `max_len`. The template ends a target with `<|endoftext|>` and a newline that carries no
    loss, so a whole completion ends on an IGNORE label; a cut one fills `max_len` and ends on a target token."""
    return not (len(ids) >= max_len and labels and labels[-1] != IGNORE)

class TrainError(ValueError):
    """A config, data set or run the trainer refuses; names a key, a row number or a count, never text."""


# --- configuration ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SftConfig:
    base_model: str = "Qwen/Qwen3-4B-Base"
    base_revision: str | None = None
    seed: int = 0
    max_seq_len: int = 512
    batch_size: int = 16  # with grad_accum 1 and the cap below: 16 examples per optimiser step (Amendment 1o; 4 x 4 before it)
    grad_accum: int = 1
    max_batch_tokens: int = 2048  # `micro_batches` also caps one micro-batch's padded tokens; 0: exactly `batch_size` examples
    epochs: int = 3
    patience: int = 3  # evaluations (epochs) without a new best validation loss before training stops
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_rank: int = 16
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = True

    @property
    def lora_alpha(self) -> int:
        return 2 * self.lora_rank  # the registered rule: alpha = 2 x rank

    def validate(self) -> None:
        _check(self.base_model.strip() != "", "base_model", "is empty")
        _check(self.max_seq_len >= 16, "max_seq_len", "must be at least 16")
        for k in ("batch_size", "grad_accum", "epochs", "patience", "lora_rank"):
            _check(getattr(self, k) >= 1, k, "must be at least 1")
        _check(self.max_batch_tokens == 0 or self.max_batch_tokens >= self.max_seq_len, "max_batch_tokens", "must be 0 or at least max_seq_len")
        _check(self.learning_rate > 0, "learning_rate", "must be positive")
        _check(0 <= self.warmup_ratio < 1, "warmup_ratio", "must be in [0, 1)")
        _check(self.weight_decay >= 0 and self.max_grad_norm > 0, "weight_decay/max_grad_norm", "out of range")
        _check(0 <= self.lora_dropout < 1, "lora_dropout", "must be in [0, 1)")


@dataclass(frozen=True)
class W1Config(SftConfig):
    """W1's recipe (Amendment 1g item 8, Amendment 1z): A3's, except that an interview answer is long, so 2,048 tokens, not 512."""

    max_seq_len: int = 2048

    def validate(self) -> None:
        super().validate()
        _check(self.lora_rank <= W1_MAX_RANK, "lora_rank", f"must be at most {W1_MAX_RANK} (Amendment 1g item 8)")
        _check(self.epochs <= W1_MAX_EPOCHS, "epochs", f"must be at most {W1_MAX_EPOCHS} (Amendment 1g item 8)")


@dataclass(frozen=True)
class DpoConfig:
    base_model: str = "Qwen/Qwen3-4B-Base"
    base_revision: str | None = None
    seed: int = 0
    max_seq_len: int = 512
    batch_size: int = 2
    grad_accum: int = 8
    epochs: int = 8
    patience: int = 3  # counts only where the validation loss picks the epoch (`validation_picks`)
    learning_rate: float = 2e-5  # Amendment 2k item 8: chosen, with `epochs`, on invented people
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    beta: float = 0.1
    gradient_checkpointing: bool = True

    def validate(self) -> None:
        _check(self.base_model.strip() != "", "base_model", "is empty")
        _check(self.max_seq_len >= 16, "max_seq_len", "must be at least 16")
        for k in ("batch_size", "grad_accum", "epochs", "patience"):
            _check(getattr(self, k) >= 1, k, "must be at least 1")
        _check(self.learning_rate > 0 and self.beta > 0, "learning_rate/beta", "must be positive")
        _check(0 <= self.warmup_ratio < 1, "warmup_ratio", "must be in [0, 1)")
        _check(self.weight_decay >= 0 and self.max_grad_norm > 0, "weight_decay/max_grad_norm", "out of range")


def _check(ok: bool, key: str, why: str) -> None:
    if not ok:
        raise TrainError(f"config: {key} {why}")


def load_config(stage: str, raw: Mapping[str, Any]) -> SftConfig | DpoConfig:
    """The config for `stage` from a JSON object: unknown keys, wrong types and out-of-range values are refused, naming the key. For
    SFT a `lora_alpha` is accepted only when it equals 2 x `lora_rank`."""
    cls = {"sft": SftConfig, "dpo": DpoConfig, "w1": W1Config}.get(stage)
    if cls is None:
        raise TrainError(f"stage must be one of {', '.join(STAGES)}")
    if not isinstance(raw, Mapping):
        raise TrainError("config: not a JSON object")
    values = dict(raw)
    if stage != "dpo" and "lora_alpha" in values:
        if values["lora_alpha"] != 2 * values.get("lora_rank", SftConfig.lora_rank):
            raise TrainError("config: lora_alpha must equal 2 x lora_rank")
        del values["lora_alpha"]
    known = {f.name: f for f in fields(cls)}
    for k in values:
        if k not in known:
            raise TrainError(f"config: unknown key {k!r}")
    for k, v in values.items():
        want = known[k].type
        base = {"str": str, "int": int, "float": (int, float), "bool": bool, "str | None": (str, type(None))}[want]
        if isinstance(v, bool) != (want == "bool") or not isinstance(v, base):
            raise TrainError(f"config: {k} has the wrong type")
    cfg = cls(**{k: (float(v) if known[k].type == "float" else v) for k, v in values.items()})
    cfg.validate()
    return cfg


def config_dict(cfg: SftConfig | DpoConfig) -> dict:
    d = asdict(cfg)
    if isinstance(cfg, SftConfig):
        d["lora_alpha"] = cfg.lora_alpha
    return d


def config_hash(cfg: SftConfig | DpoConfig) -> str:
    return hashlib.sha256(canonical_bytes(config_dict(cfg))).hexdigest()


# --- pure pieces ------------------------------------------------------------------------------------------------------

def partition(examples: Sequence[Mapping]) -> tuple[list[dict], list[dict]]:
    """(train, validation) by each example's `split` field, as the export cut them. Both must be non-empty."""
    train = [dict(e) for e in examples if e["split"] == "train"]
    val = [dict(e) for e in examples if e["split"] == "validation"]
    if not train or not val:
        raise TrainError(f"{len(train)} train and {len(val)} validation example(s): both splits need examples")
    return train, val


class EarlyStopper:
    """Patience on a validation loss that should fall: `update(loss)` returns (improved, stop). A new best resets the count; `stop` is
    True after `patience` consecutive evaluations without one."""

    def __init__(self, patience: int):
        self.patience, self.best, self.bad = patience, math.inf, 0

    def update(self, loss: float) -> tuple[bool, bool]:
        if loss < self.best:
            self.best, self.bad = loss, 0
            return True, False
        self.bad += 1
        return False, self.bad >= self.patience


def validation_picks(train_rows: Sequence[Mapping], val_rows: Sequence[Mapping]) -> bool:
    """Whether the validation loss picks the epoch that is kept. Not when training holds decisions and validation holds none, which is
    how arm B3 is trained: that loss reads rewrites only, so it could stop the run before any decision is learned. Then every epoch
    runs, the last one is kept, and the validation loss is only reported."""
    return bool(val_rows) and (any(map(is_choice, val_rows)) or not any(map(is_choice, train_rows)))


def early_stop_summary(epochs: Sequence[Mapping], patience: int, max_epochs: int) -> dict:
    """What the run JSON records of early stopping: one evaluation per epoch, the best one, the one
    whose adapter was kept, and whether training stopped before `max_epochs`."""
    scored = [e for e in epochs if e.get("val_loss") is not None]
    best = min(scored, key=lambda e: e["val_loss"], default=None)
    return {"patience": patience, "evaluated_every": "epoch", "n_evaluations": len(scored),
            "best_epoch": None if best is None else best["epoch"], "best_val_loss": None if best is None else best["val_loss"],
            "kept_epoch": max((e["epoch"] for e in epochs if e.get("improved")), default=None), "stopped_early": len(epochs) < max_epochs}


def ids_hash(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def micro_batches(idx: Sequence[int], lengths: Sequence[int], size: int, max_tokens: int = 0) -> list[list[int]]:
    """`idx` (one optimiser step's examples) cut into micro-batches of at most `size`. With `max_tokens`, longest first, each also holds at
    most that many tokens after padding to its longest example, so memory is bounded by the cap and not by the longest example times
    `size`. The step's loss is a sum over its examples divided by the step's tokens, so the cut changes no gradient term, only the
    padding, the dropout draws and the order of the floating-point sums."""
    if not max_tokens:
        return [list(idx[m:m + size]) for m in range(0, len(idx), size)]
    out: list[list[int]] = []
    for i in sorted(idx, key=lambda i: -lengths[i]):  # stable: equal lengths keep the data order
        if out and len(out[-1]) < size and lengths[out[-1][0]] * (len(out[-1]) + 1) <= max_tokens:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def cosine_lr(step: int, total: int, warmup: int) -> float:
    """The learning-rate multiplier at optimiser step `step`: linear from 0 over `warmup` steps, then a half cosine from 1 to 0."""
    if warmup > 0 and step < warmup:
        return step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def dpo_loss(chosen: float, rejected: float, ref_chosen: float, ref_rejected: float, beta: float) -> float:
    """Sigmoid DPO loss for one pair, from the summed log-probabilities of the chosen and rejected completions under the policy and the
    reference: -log sigmoid(beta x ((chosen - ref_chosen) - (rejected - ref_rejected)))."""
    z = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
    return max(-z, 0.0) + math.log1p(math.exp(-abs(z)))


def library_versions() -> dict[str, str | None]:
    """Installed versions from package metadata (no import, so it works before and without torch)."""
    out: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


# --- preference data --------------------------------------------------------------------------------------------------

def check_preference_row(row: object, no: int, what: str) -> None:
    ok = isinstance(row, Mapping) and set(row) == {"prompt", "chosen", "rejected"} and isinstance(row["prompt"], list) and bool(row["prompt"])
    if ok:
        ok = all(isinstance(m, Mapping) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip()
                 for m in row["prompt"])
        for k in ("chosen", "rejected"):
            c = row[k]
            ok = ok and isinstance(c, list) and len(c) == 1 and isinstance(c[0], Mapping) and c[0].get("role") == "assistant" \
                and isinstance(c[0].get("content"), str) and bool(c[0]["content"].strip())
    if not ok:
        raise TrainError(f"{what} row {no}: not a TRL preference row (prompt messages, one assistant message each for chosen and rejected)")


def load_preference_dir(path: Path) -> tuple[dict, list[dict], list[dict], str]:
    """(manifest, train rows, validation rows, the manifest's sha256) of a `splinter.feedback.export` directory. Each file must hash to
    the sha256 the manifest recorded for it."""
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise TrainError(f"the preference export cannot be read ({type(e).__name__})") from None
    if not isinstance(manifest, dict) or manifest.get("format_version") != PREFERENCE_FORMAT_VERSION or not isinstance(manifest.get("files"), dict):
        raise TrainError("manifest.json is not a preference export manifest (format_version 1 with files)")
    out = []
    for split in ("train", "validation"):
        name = f"dpo.{split}.jsonl"
        f = path / name
        data = f.read_bytes() if f.is_file() else None
        if data is None or manifest["files"].get(name) != hashlib.sha256(data).hexdigest():
            raise TrainError(f"{name} is missing or does not hash to the manifest: refusing to train on it")
        rows = []
        for no, row in read_rows(data, name, TrainError):
            rows.append(row)
            check_preference_row(row, no, name)
        out.append(rows)
    if not out[0]:
        raise TrainError("dpo.train.jsonl has no rows")
    return manifest, out[0], out[1], manifest_hash(manifest)


# --- the backend seam and the run -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Environment:
    gpu_name: str
    n_gpus: int
    versions: Mapping[str, str | None]


@dataclass(frozen=True)
class Job:
    stage: str
    config: SftConfig | DpoConfig
    train_rows: list[dict]
    val_rows: list[dict]
    out_dir: Path
    init_adapter: Path | None = None


@dataclass(frozen=True)
class Outcome:
    epochs: list[dict]  # {"epoch": 1, "train_loss": x, "val_loss": y, ...}
    adapter_file: Path
    base_revision: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)  # counts and peak memory, aggregates only


class Backend(Protocol):
    def environment(self) -> Environment: ...

    def train(self, job: Job) -> Outcome: ...


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def local_base_revision(base_model: str) -> str | None:
    """The commit hash the base model's directory records on disk (`generate.base_revision`), when `base_model` is a local path and
    one is knowable; None for a Hub id (the backend reads the loaded model's commit) or a directory that records none."""
    if not Path(base_model).is_dir():
        return None
    rev = base_revision(base_model)
    return None if rev == UNPINNED else rev


def run_job(stage: str, cfg: SftConfig | DpoConfig, *, train_rows: list[dict], val_rows: list[dict], data: Mapping[str, Any], where: str,
            out_dir: Path, backend: Backend, init_adapter: Path | None = None, clock=time.monotonic) -> dict:
    """Train through `backend` and write `<out_dir>/run.json`; returns the run dict. `data` is what the run records about the input
    (manifest sha256 and counts). A failure writes the same file with status "failed" and the exception's class name, then re-raises."""
    if where not in WHERE:
        raise TrainError(f"--where must be one of {', '.join(WHERE)}")
    refuse_public_repo(out_dir)
    if out_dir.exists():
        raise TrainError("the output directory exists: choose a new one (nothing is overwritten)")
    out_dir.mkdir(parents=True, mode=0o700)
    started, t0 = _now(), clock()
    run: dict[str, Any] = {"format": RUN_FORMAT, "stage": stage, "status": "failed", "config": config_dict(cfg), "config_hash": config_hash(cfg),
                           "seed": cfg.seed, "data": dict(data), "where": where,
                           "template_sha256": TEMPLATE_SHA256, "base_model": cfg.base_model, "code_version": code_version_now(),
                           "started_at": started}
    a3_before = None if init_adapter is None else sha256_file(init_adapter / ADAPTER_FILE)
    try:
        env = backend.environment()
        run.update(gpu_name=env.gpu_name, n_gpus=env.n_gpus, versions=dict(env.versions))
        outcome = backend.train(Job(stage, cfg, train_rows, val_rows, out_dir, init_adapter))
        wall = clock() - t0
        run.update(status="completed", base_revision=outcome.base_revision or cfg.base_revision or local_base_revision(cfg.base_model), epochs=outcome.epochs,
                   early_stopping=early_stop_summary(outcome.epochs, cfg.patience, cfg.epochs),
                   adapter_file=outcome.adapter_file.name, adapter_sha256=sha256_file(outcome.adapter_file), wall_time_s=round(wall, 3),
                   gpu_hours=round(wall * env.n_gpus / 3600, 6), counts=dict(outcome.extra))
        if init_adapter is not None:
            if sha256_file(init_adapter / ADAPTER_FILE) != a3_before:
                run.update(status="failed")
                raise TrainError("the adapter this stage started from changed while it trained: refusing the run")
            run["init_adapter_sha256"] = a3_before
    except BaseException as e:
        run.update(error=type(e).__name__, wall_time_s=round(clock() - t0, 3))
        raise
    finally:
        run["finished_at"] = _now()
        write_private(out_dir / "run.json", (json.dumps(run, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return run


def plan_sft(cfg: SftConfig, data_dir: Path) -> tuple[list[dict], list[dict], dict]:
    manifest, examples, sha = load_training_dir(data_dir)
    if manifest.get("source") == ELICITATION_SOURCE:
        raise TrainError("this is W1's elicitation export: A3 is not trained on elicited answers (use the w1 stage)")
    train, val, data = _plan_examples("sft", manifest, examples, sha)
    if "canary_audit" not in manifest:
        data |= {"overlap_sha256": manifest["overlap_sha256"], "overlap": load_overlap_report(data_dir, manifest)["counts"]}
    return train, val, data


def plan_w1(data_dir: Path, adapter: Path) -> tuple[list[dict], list[dict], dict]:
    """W1's input: the elicitation export, and A3's adapter, which the second adapter trains beside."""
    manifest, examples, sha = load_training_dir(data_dir)
    if manifest.get("source") != ELICITATION_SOURCE:
        raise TrainError("--data is not an elicitation export (`python -m splinter.voice.elicitation_export`)")
    if not (adapter / ADAPTER_FILE).is_file() or not (adapter / "adapter_config.json").is_file():
        raise TrainError(f"--a3-adapter must hold {ADAPTER_FILE} and adapter_config.json")
    train, val, data = _plan_examples("w1", manifest, examples, sha)
    data |= {k: manifest.get(k) for k in ("elicited_records_sha256", "exemplar_set_sha256", "examples_sha256")}
    if "canary_audit" in manifest:  # an audit model: marked, so that no arm can answer with it
        data["canary_audit"] = manifest["canary_audit"]
    return train, val, data


def _plan_examples(kind: str, manifest: dict, examples: list[dict], sha: str) -> tuple[list[dict], list[dict], dict]:
    if manifest.get("template_sha256") != TEMPLATE_SHA256:
        raise TrainError("the export was rendered for a different prompt template than this trainer's: re-export it")
    train, val = partition(examples)
    data = {"kind": kind, "manifest_sha256": sha, "data_version": manifest.get("data_version"), "n_examples": len(examples),
            "n_train": len(train), "n_val": len(val), "train_ids_sha256": ids_hash([e["id"] for e in train]),
            "val_ids_sha256": ids_hash([e["id"] for e in val]), "frozen_manifest_sha256": manifest.get("frozen_manifest_sha256"), "validation": manifest.get("validation")}
    return train, val, data


def plan_dpo(data_dir: Path, adapter: Path) -> tuple[list[dict], list[dict], dict]:
    manifest, train, val, sha = load_preference_dir(data_dir)
    if not (adapter / ADAPTER_FILE).is_file() or not (adapter / "adapter_config.json").is_file():
        raise TrainError(f"--adapter must hold {ADAPTER_FILE} and adapter_config.json (the SFT adapter)")
    data = {"kind": "dpo", "manifest_sha256": sha, "n_train": len(train), "n_val": len(val),
            "frozen_manifest_sha256": manifest.get("frozen_manifest_sha256"), "rows_by_source": manifest.get("rows_by_source"),
            "exemplars": manifest.get("exemplars")}
    return train, val, data


# --- the torch backend ------------------------------------------------------------------------------------------------

def _need(name: str):
    try:
        import importlib

        return importlib.import_module(name)
    except ImportError:
        raise TrainError(f"{name} is not installed: pip install -e '.[train]' and, for torch, a CUDA 12.8+ wheel from the cu128 index "
                         "(see the `train` extra in core/pyproject.toml)") from None


class TorchBackend:
    """QLoRA SFT and DPO with torch, transformers, peft and bitsandbytes (all imported here, when a job runs). Needs a CUDA GPU.
    Written against transformers 4.57.6, peft 0.22.0, bitsandbytes 0.51.0, accelerate 1.16.0. CI has no GPU: it runs the loops on
    a tiny model without the 4-bit loading (`tests/test_voice_loops.py`, job `voice`); `_load` runs on a GPU only."""

    def environment(self) -> Environment:
        torch = _need("torch")
        if not torch.cuda.is_available():
            raise TrainError("no CUDA GPU is visible: QLoRA needs one")
        return Environment(torch.cuda.get_device_name(0), torch.cuda.device_count(), library_versions())

    # -- shared
    def _load(self, cfg, init_adapter: Path | None):
        torch = _need("torch")
        tf, peft = _need("transformers"), _need("peft")
        tf.set_seed(cfg.seed)  # python, numpy and torch (LoRA initialisation, dropout)
        bnb = tf.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                    bnb_4bit_compute_dtype=torch.bfloat16)
        tok = tf.AutoTokenizer.from_pretrained(cfg.base_model, revision=cfg.base_revision)
        model = tf.AutoModelForCausalLM.from_pretrained(cfg.base_model, revision=cfg.base_revision, quantization_config=bnb,
                                                        torch_dtype=torch.bfloat16, device_map={"": 0})
        revision = getattr(model.config, "_commit_hash", None)
        model.config.use_cache = False
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing,
                                                     gradient_checkpointing_kwargs={"use_reentrant": False})
        if cfg.__class__ is W1Config:
            if init_adapter is None:
                raise TrainError("the w1 stage needs A3's adapter")
            model = stack.training_model(peft, model, init_adapter, rank=cfg.lora_rank, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
        elif init_adapter is None:
            lora = peft.LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, target_modules="all-linear",
                                   bias="none", task_type="CAUSAL_LM")
            model = peft.get_peft_model(model, lora)
        else:
            model = stack.preference_model(peft, model, init_adapter)
        return torch, tok, model, revision

    @staticmethod
    def _encode(tok, messages, loss_turns, max_len: int) -> tuple[list[int], list[int], int] | None:
        """(ids, labels, messages dropped) with the oldest context dropped until it fits; the target is cut at `max_len` as a last resort.
        None when no loss token remains."""
        msgs, loss, dropped = list(messages), list(loss_turns), 0
        while True:
            text, spans = render_example(msgs, loss)
            enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
            ids, offs = enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]
            if len(ids) <= max_len:
                break
            nxt = drop_oldest_context(msgs, loss)
            if nxt is None:
                ids, offs = ids[:max_len], offs[:max_len]
                break
            msgs, loss = nxt
            dropped += 1
        labels = token_labels(ids, offs, spans)
        return (ids, labels, dropped) if any(t != IGNORE for t in labels) else None

    @staticmethod
    def _batch(torch, rows: Sequence[tuple[list[int], list[int]]], pad_id: int):
        n = max(len(i) for i, _ in rows)
        ids = torch.full((len(rows), n), pad_id, dtype=torch.long)
        lab = torch.full((len(rows), n), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for r, (i, l) in enumerate(rows):
            ids[r, :len(i)], lab[r, :len(l)], mask[r, :len(i)] = torch.tensor(i), torch.tensor(l), 1
        return ids.cuda(), lab.cuda(), mask.cuda()

    @staticmethod
    def _token_nll(torch, model, ids, lab, mask):
        """Per-token negative log-likelihood [B, L-1] of the labelled tokens (0 where the label is IGNORE)."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1, :]
        return torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), lab[:, 1:], ignore_index=IGNORE, reduction="none")

    def _schedule(self, torch, params, cfg, n_rows: int):
        steps = math.ceil(n_rows / (cfg.batch_size * cfg.grad_accum)) * cfg.epochs
        warm = int(steps * cfg.warmup_ratio)
        opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, steps, warm))

    def train(self, job: Job) -> Outcome:
        return self._dpo(job) if job.stage == "dpo" else self._sft(job)

    # -- SFT
    def _sft(self, job: Job) -> Outcome:
        cfg = job.config
        torch, tok, model, revision = self._load(cfg, job.init_adapter)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0

        def encode(rows):
            out, dropped, short = [], 0, 0
            for ex in rows:
                e = self._encode(tok, ex["messages"], ex["loss_turns"], cfg.max_seq_len)
                if e is None:
                    short += 1
                    continue
                out.append((e[0], e[1]))
                dropped += e[2]
            return out, dropped, short

        train, dropped, no_loss = encode(job.train_rows)
        val, _, _ = encode(job.val_rows)
        if not train or not val:
            raise TrainError("no trainable example or no validation example after tokenisation")
        params = [p for p in model.parameters() if p.requires_grad]
        opt, sched = self._schedule(torch, params, cfg, len(train))
        gen = torch.Generator().manual_seed(cfg.seed)  # data order
        epochs, stopper = [], EarlyStopper(cfg.patience)
        adapter_dir = job.out_dir / "adapter"
        lengths = [len(ids) for ids, _ in train]
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            order = torch.randperm(len(train), generator=gen).tolist()
            nll_sum, tok_sum = 0.0, 0
            for g in range(0, len(order), cfg.batch_size * cfg.grad_accum):
                group = order[g:g + cfg.batch_size * cfg.grad_accum]
                group_tokens = sum(sum(t != IGNORE for t in train[i][1][1:]) for i in group)
                for part in micro_batches(group, lengths, cfg.batch_size, cfg.max_batch_tokens):
                    ids, lab, mask = self._batch(torch, [train[i] for i in part], pad)
                    nll = self._token_nll(torch, model, ids, lab, mask).sum()
                    (nll / group_tokens).backward()
                    nll_sum += nll.item()
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                tok_sum += group_tokens
            val_loss = self._val_loss(torch, model, val, cfg, pad)
            improved, stop = stopper.update(val_loss)
            epochs.append({"epoch": epoch, "train_loss": nll_sum / tok_sum, "val_loss": val_loss, "improved": improved})
            if improved:
                if job.stage == "w1":  # the best adapter so far replaces the last
                    stack.save_second(model, adapter_dir)
                else:
                    model.save_pretrained(str(adapter_dir))
            if stop:
                break
        return Outcome(epochs, adapter_dir / ADAPTER_FILE, revision,
                       {"n_train_tokenised": len(train), "n_val_tokenised": len(val), "n_no_loss_token": no_loss,
                        "n_context_messages_dropped": dropped, "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)})

    def _val_loss(self, torch, model, val, cfg, pad) -> float:
        model.eval()
        nll_sum, tok_sum = 0.0, 0
        with torch.no_grad():
            for part in micro_batches(range(len(val)), [len(ids) for ids, _ in val], cfg.batch_size, cfg.max_batch_tokens):
                ids, lab, mask = self._batch(torch, [val[i] for i in part], pad)
                nll_sum += self._token_nll(torch, model, ids, lab, mask).sum().item()
                tok_sum += int((lab[:, 1:] != IGNORE).sum().item())
        return nll_sum / tok_sum

    # -- DPO
    def _dpo(self, job: Job) -> Outcome:
        cfg = job.config
        torch, tok, model, revision = self._load(cfg, job.init_adapter)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0

        def encode(rows):
            out, skipped = [], 0
            for r in rows:
                pair = []
                for key in ("chosen", "rejected"):
                    e = self._encode(tok, [*r["prompt"], r[key][0]], [len(r["prompt"])], cfg.max_seq_len)
                    if e is None or not completion_is_whole(e[0], e[1], cfg.max_seq_len):  # a completion cut short is not a completion
                        break
                    pair.append((e[0], letter_only(e[0], e[1]) if is_choice(r) else e[1]))
                if len(pair) == 2:
                    out.append(pair)
                else:
                    skipped += 1
            return out, skipped

        train, skipped = encode(job.train_rows)
        val, _ = encode(job.val_rows)
        if not train:
            raise TrainError("no preference row survives tokenisation")

        def logps(pairs):  # [B, 2] summed log-probabilities (chosen, rejected)
            ids, lab, mask = self._batch(torch, [s for p in pairs for s in p], pad)
            return (-self._token_nll(torch, model, ids, lab, mask).sum(dim=1)).view(len(pairs), 2)

        def reference(pairs):
            model.eval()
            out = []
            with torch.no_grad():
                for m in range(0, len(pairs), cfg.batch_size):
                    out += logps(pairs[m:m + cfg.batch_size]).cpu().tolist()
            return out

        by_validation = validation_picks(job.train_rows, job.val_rows)
        ref_train, ref_val = reference(train), reference(val)  # the SFT adapter before any update
        params = [p for p in model.parameters() if p.requires_grad]
        opt, sched = self._schedule(torch, params, cfg, len(train))
        gen = torch.Generator().manual_seed(cfg.seed)
        F = torch.nn.functional

        def margin_loss(pairs, refs):
            lp = logps(pairs)
            ref = torch.tensor(refs, device=lp.device)
            z = cfg.beta * ((lp[:, 0] - ref[:, 0]) - (lp[:, 1] - ref[:, 1]))
            return -F.logsigmoid(z), z, lp.detach().sum(dim=0).tolist()

        def mean_logp(sums, n):
            return {"chosen": sums[0] / n, "rejected": sums[1] / n}

        epochs, stopper = [], EarlyStopper(cfg.patience)
        adapter_dir = job.out_dir / "adapter"
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            order = torch.randperm(len(train), generator=gen).tolist()
            loss_sum, correct, logp_sum = 0.0, 0, [0.0, 0.0]
            for g in range(0, len(order), cfg.batch_size * cfg.grad_accum):
                group = order[g:g + cfg.batch_size * cfg.grad_accum]
                for m in range(0, len(group), cfg.batch_size):
                    idx = group[m:m + cfg.batch_size]
                    loss, z, lp = margin_loss([train[i] for i in idx], [ref_train[i] for i in idx])
                    logp_sum = [a + b for a, b in zip(logp_sum, lp, strict=True)]
                    (loss.sum() / len(group)).backward()
                    loss_sum += loss.sum().item()
                    correct += int((z > 0).sum().item())
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            entry = {"epoch": epoch, "train_loss": loss_sum / len(train), "train_reward_accuracy": correct / len(train),
                     "train_logp": mean_logp(logp_sum, len(train)), "val_loss": None}
            if val:
                model.eval()
                v_loss, v_ok = 0.0, 0
                with torch.no_grad():
                    for m in range(0, len(val), cfg.batch_size):
                        loss, z, _ = margin_loss(val[m:m + cfg.batch_size], ref_val[m:m + cfg.batch_size])
                        v_loss += loss.sum().item()
                        v_ok += int((z > 0).sum().item())
                entry.update(val_loss=v_loss / len(val), val_reward_accuracy=v_ok / len(val))
            improved, stop = stopper.update(entry["val_loss"]) if val and by_validation else (True, False)  # else: keep the last epoch
            entry["improved"] = improved
            epochs.append(entry)
            if improved:
                model.save_pretrained(str(adapter_dir))
            if stop:
                break
        return Outcome(epochs, adapter_dir / ADAPTER_FILE, revision,
                       {"n_train_pairs": len(train), "n_val_pairs": len(val), "n_skipped_too_long": skipped,
                        "reference_logp": mean_logp([sum(r[k] for r in ref_train) for k in (0, 1)], len(ref_train)),
                        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)})


# --- CLI --------------------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None, *, backend: Backend | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.voice.train", description="QLoRA SFT and DPO for the Voice style adapter (private data only)")
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in STAGES:
        p = sub.add_parser(stage, help={"sft": "supervised style fine-tuning on the training export",
                                        "dpo": "DPO on the preference export, starting from the SFT adapter",
                                        "w1": "W1's second adapter, beside A3's, on the elicitation export"}[stage])
        p.add_argument("--config", type=Path, required=True, help="a JSON object of the stage's config fields")
        p.add_argument("--data", type=Path, required=True,
                       help={"sft": "the training export directory (train.jsonl, manifest.json)",
                             "dpo": "the preference export directory (dpo.train.jsonl, dpo.validation.jsonl, manifest.json)",
                             "w1": "the elicitation export directory (`voice.elicitation_export`)"}[stage])
        p.add_argument("--out", type=Path, required=True, help="a new directory, outside the public repo: the adapter and run.json go here")
        p.add_argument("--where", choices=WHERE, required=True, help="where this run executes, recorded in the run JSON")
        p.add_argument("--seed", type=int, help="overrides the config's seed (a sweep over seeds)")
        p.add_argument("--check", action="store_true", help="validate the config and data, print the plan, import no heavy library")
        if stage == "dpo":
            p.add_argument("--adapter", type=Path, required=True, help="the SFT adapter directory the DPO stage starts from")
        if stage == "w1":
            p.add_argument("--a3-adapter", type=Path, required=True, help="A3's adapter directory: read, never written")
    a = ap.parse_args(argv)
    try:
        try:
            raw = json.loads(a.config.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise TrainError(f"the config cannot be read ({type(e).__name__})") from None
        if a.seed is not None and isinstance(raw, dict):
            raw = {**raw, "seed": a.seed}
        cfg = load_config(a.stage, raw)
        init = getattr(a, "a3_adapter" if a.stage == "w1" else "adapter", None)
        train, val, data = (plan_sft(cfg, a.data) if a.stage == "sft" else plan_w1(a.data, init) if a.stage == "w1"
                            else plan_dpo(a.data, init))
        if a.check:
            print(json.dumps({"stage": a.stage, "config_hash": config_hash(cfg), "data": data, "where": a.where}, sort_keys=True))
            return 0
        run = run_job(a.stage, cfg, train_rows=train, val_rows=val, data=data, where=a.where, out_dir=a.out,
                      backend=backend or TorchBackend(), init_adapter=init)
    except (TrainError, ExportError, RenderError, PublicRepoError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"out": str(a.out), "adapter_sha256": run["adapter_sha256"], "gpu_hours": run["gpu_hours"],
                      "epochs": run["epochs"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

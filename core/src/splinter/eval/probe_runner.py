"""H10a probe runners: put every probe question to W1 and to E3 and write the registered results files (pre-registration
Amendment 1g items 7 and 10; Amendment 1l for where training ran).

  python -m splinter.eval.probe_runner run --arm W1 --manifest probes.json --expect-sha256 <probes sha> \\
      --freeze-manifest freeze.json --expect-freeze-sha256 <freeze sha> --owner-id <uuid> --claims-json claims.json \\
      --as-of 2027-02-01T00:00:00+00:00 --base-model PATH --adapter W1_ADAPTER --out probe_results_w1.jsonl [--decoding JSON]
  python -m splinter.eval.probe_runner run --arm E3 ... --adapter A3_ADAPTER --out probe_results_e3.jsonl

**Arms.** W1 is the Twin pipeline with E0's context (the Owner's Records, nothing elicited added to the prompt) and a
`voice.generate.LocalGenerator` loaded with the base model and the W1 adapter, the second adapter trained on the elicitation
package: the elicited answers are in the weights only. E3 is the Twin pipeline with E3's context (E2's, the elicited Records and
the learned profile, plus the exemplar decision pairs with their reasons) and A3's generator (the base model with the A3 adapter).
Both answer As-of `--as-of` (a date after the elicitation closed), as the Owner, as a replay (`replay=True`: not Grantee traffic,
out of the review queue and the preference export), through `AskService.ask` exactly as `replay` runs A3, on the same service
`replay._build_service` builds, with the frozen test set hidden from retrieval. Nothing is trained or decided here.

**E3's context is not built by any code yet.** `AskService` has no behaviour-guidance input (ADR 0006's learner seam is defined and
`LearnedProfile` exists, but nothing passes a profile to the prompt), nothing builds E1's, E2's or E3's context from the elicited
Records, the learned profile and the decision pairs (the `decision` feedback events of the exemplar bank), and no decision-arm
runner exists. `run --arm E3` therefore refuses, naming this, rather than running a different context under E3's name. The
runner itself is arm-agnostic: `run_probes` takes any `ProbeBackend`, so E3 needs only a backend that assembles its context.

**Results** (JSON Lines, private, mode 600, append-only, one row per probe as it finishes, fsync'd): the registered
{probe_id, arm, manifest_sha256, reply_text} (`probes.load_results` reads exactly these) plus run_id, code_version, as_of, the
`generator` provenance block (model id, adapter sha256, base revision, seed, decoding, template sha256: as replay A3 rows have it)
and what the turn recorded (turn_id, cost_usd, blocked, embed model and revision, evidence_ids). A file holds one arm, one probe
manifest, one generator and one As-of: resuming it with another is refused (`ProbeRunnerError`), a re-run skips the probes
already in it and retries the failed ones. A failed generation (the local generator's `UpstreamError`, an empty reply, any model
error) writes no row, is counted and logged by probe id and error class only, and makes the run exit 1; an empty answer is never
written for a rater. A blocked turn's refusal line is the reply the Twin gave and is written with `blocked: true`.

The probe manifest is checked against its sha256 (`probes.load_verified`) before any question is put; no question or reply text
is logged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, TextIO

from ..feedback.export import PublicRepoError, code_version_now, refuse_public_repo
from . import probes
from .frozen import FreezeError, load_verified
from .probes import E3, W1, ProbeError

ARMS = (E3, W1)  # the arms H10a compares (Amendment 1g item 9)

E3_CONTEXT_MISSING = (
    "arm E3 cannot run: its context is not built by any code. Missing: (1) a way to give AskService behaviour guidance (it has "
    "no learner input, so the learned profile cannot reach the prompt); (2) E2's learned profile built from the elicited Records "
    "(`LearnedProfile` exists but nothing builds it from them); (3) the exemplar decision pairs with their reasons read as "
    "context; (4) the assembly of E1/E2/E3 contexts and a decision-arm runner that would define it. Not inventing a stand-in "
    "context under E3's name")


class ProbeRunnerError(ValueError):
    """A run the runner refuses: wrong arm, generator or manifest for the results file, a bad option. Names no question or reply."""


class ProbeBackend(Protocol):
    arm: str

    def reply(self, question: str, as_of: datetime) -> dict[str, Any]:
        """Put one question to the arm; return {reply_text, ...turn facts}. Raises on a failed generation."""

    def provenance(self) -> dict | None:
        """The generator's recorded parameters (a block every row carries), or None."""


class TwinProbeBackend:
    """One arm of H10a through the Twin: `AskService.ask(OwnerCaller, None, question, as_of, replay=True)`, then the turn's facts
    read back as the Owner. The service's generator must be a `LocalGenerator` (it has `provenance()`); the service's context
    decides the arm (W1: E0's, the default service), so E3 is built only once its context exists (`E3_CONTEXT_MISSING`)."""

    def __init__(self, ask_service, caller, *, arm: str):
        if arm not in ARMS:
            raise ProbeRunnerError(f"unknown arm {arm!r}: H10a runs {' and '.join(ARMS)}")
        if arm == E3:
            raise ProbeRunnerError(E3_CONTEXT_MISSING)
        if getattr(caller, "grant_id", None) is not None:
            raise ProbeRunnerError("the probes run as the Owner")
        if not hasattr(ask_service.generator, "provenance"):
            raise ProbeRunnerError(f"arm {arm} needs the local generator (base model and adapter)")
        self.ask, self.caller, self.arm = ask_service, caller, arm

    def provenance(self) -> dict | None:
        return self.ask.generator.provenance()

    def preflight(self) -> None:
        """Refuse to start unless every live exchange vector is the configured embedder's (no mixed models), as replay does."""
        from .replay import IndexNotReady

        svc = self.ask
        with svc.database.session() as conn:
            records, _ = svc.database.owner_stores(conn, svc.config.owner_id, svc.embedder, svc.frozen)
            models = records.index_models(self.caller)
        other = sorted(set(models) - {svc.embedder.name})
        if other:
            raise IndexNotReady(f"the index holds vectors from {other}, not only {svc.embedder.name!r}: finish the re-embed and swap first")

    def reply(self, question: str, as_of: datetime) -> dict[str, Any]:
        from ..store.embedding import served_pair

        svc, cfg = self.ask, self.ask.config
        res = svc.ask(self.caller, None, question, as_of, replay=True)
        if not isinstance(res.reply, str) or not res.reply.strip():
            from ..twin.errors import UpstreamError

            raise UpstreamError("the turn returned no usable answer (empty reply)")
        cost = None
        with svc.database.session() as conn:
            _, turns = svc.database.owner_stores(conn, cfg.owner_id, svc.embedder, svc.frozen)
            turn = turns.replayed_turn(self.caller, res.turn_id) if res.turn_id else None
        if res.turn_id is None or turn is None or not turn.replay:
            raise RuntimeError("the probe turn was not written as a replay")
        cost = turn.cost_usd
        embed_model, embed_revision = served_pair(cfg, svc.embedder)
        return {"reply_text": res.reply, "turn_id": res.turn_id, "model_id": turn.model_id, "cost_usd": cost, "blocked": res.blocked,
                "step_down": turn.step_down, "embed_model": embed_model, "embed_revision": embed_revision,
                "evidence_ids": [bytes(i).hex() for i in res.evidence_ids]}


@dataclass(frozen=True)
class RunSummary:
    items: int
    skipped: int
    written: int
    failed: int
    cost_usd: float
    stopped: str | None  # "max_cost" or "step_down" when the run stopped early


def load_rows(path: Path) -> list[dict]:
    """The rows of an existing results file; a line that is not a probe result is refused (names the line number only)."""
    rows, seen = [], set()
    for no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            raise ProbeRunnerError(f"results line {no}: not JSON") from None
        if not (isinstance(r, dict) and isinstance(r.get("probe_id"), str) and isinstance(r.get("arm"), str)
                and isinstance(r.get("manifest_sha256"), str) and isinstance(r.get("reply_text"), str)):
            raise ProbeRunnerError(f"results line {no}: not a probe result")
        if r["probe_id"] in seen:
            raise ProbeRunnerError(f"results line {no}: repeated probe id")
        seen.add(r["probe_id"])
        rows.append(r)
    return rows


def run_probes(items: Sequence[Mapping], out_path: Path, *, backend: ProbeBackend, manifest_sha256: str, as_of: datetime,
               run_id: str | None = None, code_version: str | None = None, max_cost_usd: float | None = None,
               log: TextIO | None = None) -> RunSummary:
    """Put every `items` question (`probes.runner_items`) to `backend`, appending one registered row per probe not yet in
    `out_path`. Refuses a results file of another arm, probe manifest, generator or As-of, and a row for a probe not in `items`."""
    log = log if log is not None else sys.stderr
    arm = getattr(backend, "arm", None)
    if arm not in ARMS:
        raise ProbeRunnerError(f"unknown arm {arm!r}: H10a runs {' and '.join(ARMS)}")
    if as_of.tzinfo is None:
        raise ProbeRunnerError("--as-of needs a time zone")
    ids = {i["probe_id"] for i in items}
    if any(i.get("manifest_sha256") != manifest_sha256 for i in items):
        raise ProbeRunnerError("the items are not this manifest's")
    existing = load_rows(out_path) if out_path.exists() else []
    if any(r["arm"] != arm for r in existing):
        raise ProbeRunnerError(f"the results file holds replies of another arm, not {arm}; use a new --out file")
    if any(r["manifest_sha256"] != manifest_sha256 for r in existing):
        raise ProbeRunnerError("the results file holds replies to another probe manifest; use a new --out file")
    if any(r["probe_id"] not in ids for r in existing):
        raise ProbeRunnerError("the results file holds a probe the manifest does not")
    gen = backend.provenance() if hasattr(backend, "provenance") else None
    if any(r.get("generator") != gen for r in existing):
        raise ProbeRunnerError("the results file holds replies of another generator (adapter, base model or decoding); use a new --out file")
    if any(r.get("as_of") != as_of.isoformat() for r in existing):
        raise ProbeRunnerError("the results file holds replies As-of another date; use a new --out file")
    done = {r["probe_id"] for r in existing}
    if hasattr(backend, "preflight"):
        backend.preflight()
    run_id, code_version = run_id or str(uuid.uuid4()), code_version or code_version_now()
    spent = sum(float(r.get("cost_usd") or 0) for r in existing)
    skipped = written = failed = 0
    stopped = None
    with os.fdopen(os.open(out_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a", encoding="utf-8") as f:
        for it in items:
            pid = it["probe_id"]
            if pid in done:
                skipped += 1
                continue
            if max_cost_usd is not None and spent >= max_cost_usd:
                stopped = "max_cost"
                break
            try:
                got = backend.reply(it["question"], as_of)
                text = got.get("reply_text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("empty reply")
            except Exception as e:  # noqa: BLE001 - one probe's failure must not lose the others; a re-run retries it
                failed += 1
                print(f"probe failed: probe_id={pid} error={type(e).__name__}", file=log)
                continue
            row = {"probe_id": pid, "arm": arm, "manifest_sha256": manifest_sha256, "run_id": run_id, "code_version": code_version,
                   "as_of": as_of.isoformat(), "generator": gen} | {k: v for k, v in got.items() if k != "reply_text"} | {"reply_text": text}
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
            written += 1
            spent += float(got.get("cost_usd") or 0)
            if got.get("step_down"):
                stopped = "step_down"
                print(f"probe run stopped: probe_id={pid} was generated by the step-down model; raise the ceiling and re-run", file=log)
                break
    return RunSummary(len(items), skipped, written, failed, round(spent, 6), stopped)


def _parse_as_of(text: str) -> datetime:
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        raise ProbeRunnerError("--as-of is not an ISO 8601 time") from None
    if when.tzinfo is None:
        raise ProbeRunnerError("--as-of needs a time zone")
    return when


def main(argv: Sequence[str] | None = None, *, backend_factory=None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.probe_runner", description="H10a: put every probe question to W1 or E3 (Amendment 1g)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="write one arm's results file (the file `probes sheet --results ARM=PATH` reads)")
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--manifest", type=Path, required=True, help="the probe manifest (`probes build`)")
    run.add_argument("--expect-sha256", required=True, help="the probe manifest sha256 published in the elicitation addendum")
    run.add_argument("--freeze-manifest", required=True, help="the frozen test-set manifest: its exchanges stay hidden from retrieval")
    run.add_argument("--expect-freeze-sha256", required=True, help="the freeze addendum's manifest sha256")
    run.add_argument("--owner-id", required=True)
    run.add_argument("--claims-json", required=True, help="the Owner's verified JWT claims (row-level security sees the Owner)")
    run.add_argument("--as-of", required=True, help="the As-of of every probe: ISO 8601 with a zone, after the elicitation closed")
    run.add_argument("--out", type=Path, required=True, help="private results file (refused inside the public repo)")
    run.add_argument("--base-model", required=True, help="the base model's directory (Hugging Face snapshot)")
    run.add_argument("--adapter", required=True, help="W1: the adapter trained on the elicitation package; E3: A3's adapter")
    run.add_argument("--decoding", help="JSON object (or a path to one) of decoding settings over the defaults; the same as A3's run")
    run.add_argument("--load-in-4bit", action="store_true")
    run.add_argument("--max-cost-usd", type=float, help="stop once this run's turns have cost this much")
    args = ap.parse_args(argv)
    try:
        refuse_public_repo(args.out)
        if args.arm == E3 and backend_factory is None:
            raise ProbeRunnerError(E3_CONTEXT_MISSING)
        as_of = _parse_as_of(args.as_of)
        manifest, msha = probes.load_verified(args.manifest, args.expect_sha256)
        v = load_verified(args.freeze_manifest, args.expect_freeze_sha256)
        items = probes.runner_items(manifest, msha)
        if backend_factory is None:
            from ..twin.caller import OwnerCaller
            from ..voice.generate import LocalGenerator
            from .replay import _build_service, _load_decoding

            caller = OwnerCaller(args.owner_id, json.loads(Path(args.claims_json).read_text(encoding="utf-8")))
            try:
                generator = LocalGenerator(args.base_model, args.adapter, decoding=_load_decoding(args.decoding),
                                           load_in_4bit=args.load_in_4bit)
            except ValueError as e:  # a bad decoding setting or adapter path: name it, never content
                raise ProbeRunnerError(str(e)) from None
            backend = TwinProbeBackend(_build_service(args.owner_id, v.frozen, generator=generator), caller, arm=args.arm)
        else:
            backend = backend_factory()
        if getattr(backend, "arm", None) != args.arm:
            raise ProbeRunnerError(f"the backend is arm {getattr(backend, 'arm', None)}, not --arm {args.arm}")
        summary = run_probes(items, args.out, backend=backend, manifest_sha256=msha, as_of=as_of, max_cost_usd=args.max_cost_usd)
    except (ProbeRunnerError, ProbeError, FreezeError, PublicRepoError, FileExistsError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - IndexNotReady and similar refusals; name the class, never content
        if type(e).__name__ == "IndexNotReady":
            print(f"error: {e}", file=sys.stderr)
            return 2
        raise
    print(json.dumps(asdict(summary), sort_keys=True))
    return 1 if summary.failed or summary.stopped else 0


if __name__ == "__main__":
    sys.exit(main())

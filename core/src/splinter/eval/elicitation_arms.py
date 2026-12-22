"""Context assembly for the decision arms: E0 to E3 and their controls (pre-registration Amendment 1g, items 7 and 8), A0 (H5b) and the
ADR 0006 adapter arms B1 to B3 (§2 arm table, H6a and H6b).

A0 (H5b) is the odd one out: the untrained base model with no adapter, no retrieval, no brief and no style pool. It reads its sealed bio
(`eval.arm_a0`, Amendment 1q) and the As-of date, and the same decision message as every arm.

Every other arm but Cø answers through the same Twin pipeline, As-of the replay date, with A3's decoding; they differ only in what they may read:

  | Arm  | Generator | May read (besides what every arm reads: the Owner's Records, retrieval, the sealed brief, the style pool) |
  | E0   | A3        | the Owner's Records **without** the elicited ones: the interview and battery Records are hidden from retrieval |
  | E1   | A3        | E0 plus the elicited Records (the interview and battery answers), retrieved as raw item-and-answer text |
  | E2   | A3        | E1 plus the learned profile built from the elicited Records (`learners.LearnedProfile`, the learner seam) |
  | E3   | A3        | E2 plus the exemplar decision pairs with their reasons, from the exemplar bank only |
  | Cø   | A3        | nothing: the generator alone, no system prompt, no brief, no Records |
  | Clen | A3        | E0 plus passive text equal in tokens to what E3 adds: a seeded draw of pre-E Records E0 did not retrieve for the item |
  | W1   | W1        | E0's context; the elicited answers are in the adapter's weights only |
  | W2   | W1        | E3's context |
  | B1   | A3        | E0 plus the learned profile built from the exemplar decision pairs only (`build-exemplar-profile`) |
  | B2   | A3        | E0's context; a reranker fitted on the exemplar decision pairs picks between candidates (`learners.reranker`) |
  | B3   | B3        | E0's context; the DPO adapter trained on top of A3's (`voice.train dpo`), checked to be so and not A3's own |

The B arms read no elicited Record, as E0 does ("they read no interview or battery answer", Amendment 1g item 7). B1's profile and
B2's pairs are the exemplar bank's decision pairs; B3's DPO data must hold them too (its run.json is checked, not its rows).

**Hiding is by Record id.** "E0 reads no elicited answer" is enforced where the frozen test set is: the arm's service is given an
`ArmFrozen`, the frozen set plus the elicited Records' ids, so retrieval, the claim check's Record loading and the style pool never
return one (`PostgresRecordStore._hidden`). E1, E2, E3 and W2 are given the frozen set unchanged.

**The learned profile** is built once, by `build-profile`, from the elicited Records only, through `LearnedProfile`'s `observe`
(a model call per batch of 40 Records), and written to a file whose sha256 goes in the elicitation addendum. The arms load that file
(`load_profile`), so E2, E3 and W2 read the identical profile and no model call is made when an arm runs. Loading replays the file's
statements through `LearnedProfile` itself, so the profile reaches the prompt through the same seam as any learner.

**What E3 adds, in tokens (Clen's target).** For one item, `approx_tokens` (the benchmark's token count) of E3's guidance block plus
the text of every elicited Record E3's turn retrieved. Clen reads that number for the same item from E3's results file and adds
Records of `--passive-records` (pre-E, not elicited, not frozen, dated before the item's As-of, not retrieved by E0 for it) in a
seeded order until the number is met, the last one cut at a word. They join the evidence, in time order.

**Not recorded here:** no Record text and no reply text is logged; rows carry hashes and counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..feedback.export import PublicRepoError, refuse_public_repo
from ..learners import Evidence, LearnedProfile, PreferenceReranker, Scope
from ..learners import profile as profile_mod
from ..store.retrieval import Line, RetrievedUnit, is_empty_media
from ..twin.brief import BriefError
from ..twin.guidance import ExemplarSet, GuidanceInput
from ..twin.vignettes import HeldOutSet, VignetteBank
from ..voice.generate import adapter_sha256
from .arm_a0 import DECISION_INSTRUCTION_SHA256, Bio, load_bio
from .decisions import ARMS
from .freeze_input import RecordsError, load_ingested
from .retrieval_bench import approx_tokens
from .testset import _hex

ELICITATION = "elicitation"  # the source kind of the elicited Records (`ingestion.parsers.elicitation`)
PROFILE_FORMAT = "elicited_profile/1"
EXEMPLAR_PROFILE_FORMAT = "exemplar_profile/1"  # B1's
B2_CANDIDATES = ("samples", "options")  # what B2 picks between (`decision_runner`); registered: `samples` (Amendment 1t)
CLEN_SEED = 20261221
MIN_FILLER_TOKENS = 3  # a last Record is cut only to fit at least this many tokens; less is left out


class ArmError(ValueError):
    """An arm that cannot be built or a file it refuses. Names a file, an arm or a count, never Record or reply text."""


@dataclass(frozen=True)
class ArmSpec:
    arm: str
    generator: str  # "A3", "W1" or "B3": whose adapter generates; "base": none (A0)
    elicited: bool = False  # may retrieve the elicited Records (E1 and up; W2 reads E3's context)
    profile: bool = False  # the learned profile block (E2 and up)
    exemplars: bool = False  # the exemplar decision pairs (E3 and up)
    filler: bool = False  # Clen's passive text
    bare: bool = False  # Cø: the generator alone
    exemplar_profile: bool = False  # B1: a learned profile of the exemplar decision pairs
    reranker: bool = False  # B2
    bio: bool = False  # A0: the sealed bio and nothing else


SPECS: dict[str, ArmSpec] = {s.arm: s for s in (
    ArmSpec("E0", "A3"),
    ArmSpec("E1", "A3", elicited=True),
    ArmSpec("E2", "A3", elicited=True, profile=True),
    ArmSpec("E3", "A3", elicited=True, profile=True, exemplars=True),
    ArmSpec("Cø", "A3", bare=True),
    ArmSpec("Clen", "A3", filler=True),
    ArmSpec("W1", "W1"),
    ArmSpec("W2", "W1", elicited=True, profile=True, exemplars=True),
    ArmSpec("B1", "A3", exemplar_profile=True),
    ArmSpec("B2", "A3", reranker=True),
    ArmSpec("B3", "B3"),
    ArmSpec("A0", "base", bare=True, bio=True),
)}
assert tuple(SPECS) == ARMS, "the arm table must name exactly the arms the decision scorer scores"


# --- the elicited Records --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ElicitedRecords:
    rows: tuple[dict, ...]  # ingestion lines (`RecordOut` fields), source_kind elicitation, the Owner's own
    sha256: str  # of the export file: the second elicitation-addendum entry (Amendment 1g item 12)
    closed: datetime  # E

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(r["content_hash"] for r in self.rows)

    def evidence(self) -> list[Evidence]:
        return [Evidence(r["content_hash"], datetime.fromisoformat(r["event_date"]), "record", r["text"], Scope()) for r in self.rows]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _need_sha(path: Path, expect: str, what: str) -> str:
    got = file_sha256(path)
    if got != expect:
        raise ArmError(f"{what} hashes to {got[:12]}..., not the published {str(expect)[:12]}...: refusing to run")
    return got


def load_elicited(path: Path, expect_sha256: str, closed: datetime) -> ElicitedRecords:
    """The elicited Records' export (`python -m splinter.ingestion --source elicitation ...`), checked against its published sha256:
    every line an Owner-authored `elicitation` Record dated at or before E (`closed`), none dated after it."""
    if closed.tzinfo is None:
        raise ArmError("--elicitation-closed needs a time zone")
    sha = _need_sha(path, expect_sha256, "the elicited Records' export")
    try:
        rows = load_ingested(Path(path))
    except RecordsError as e:
        raise ArmError(str(e)) from None
    if not rows:
        raise ArmError("the elicited Records' export is empty")
    for n, r in enumerate(rows, start=1):
        if r["source_kind"] != ELICITATION or r["author"] != "owner":
            raise ArmError(f"elicited Records line {n}: not an Owner-authored {ELICITATION} Record")
        if datetime.fromisoformat(r["event_date"]) > closed:
            raise ArmError(f"elicited Records line {n}: dated after E ({closed.isoformat()}): the elicitation had not closed")
    return ElicitedRecords(tuple(rows), sha, closed)


def load_passive(path: Path, elicited: ElicitedRecords) -> list[tuple[Line, str]]:
    """Clen's pool: the ingestion output's Records that are not elicited, dated before E, with something to say, as (Line, thread)."""
    try:
        rows = load_ingested(Path(path))
    except RecordsError as e:
        raise ArmError(str(e)) from None
    pool = []
    for r in rows:
        when = datetime.fromisoformat(r["event_date"])
        if r["source_kind"] == ELICITATION or r["content_hash"] in elicited.ids or when >= elicited.closed or is_empty_media(r["text"]):
            continue
        pool.append((Line(bytes.fromhex(r["content_hash"]), when, r["author"], r["text"]), r["thread"]))
    pool.sort(key=lambda p: (p[0].event_date, p[0].record_id))
    if not pool:
        raise ArmError("--passive-records holds no pre-E Record Clen may draw")
    return pool


# --- the learned profile ---------------------------------------------------------------------------------------------------

class _ReplayLLM:
    """A profile model that answers every batch with the stored statements: `LearnedProfile` then ends on exactly them."""

    def __init__(self, statements: list[dict]):
        self._text = json.dumps({"statements": statements})

    def __call__(self, system: str, user: str) -> str:
        return self._text


def _profile_data(evidence: list[Evidence], as_of: datetime, llm, *, model: str, owner_id: str, source: dict) -> dict:
    learner = LearnedProfile(llm)
    learner.observe(owner_id, evidence)
    stmts = learner.statements(owner_id, as_of, None)
    if not stmts:
        raise ArmError("the profile model returned no statement with a valid citation: nothing to write")
    return source | {"sections": list(profile_mod.SECTIONS), "prompt_sha256": hashlib.sha256(profile_mod.SYSTEM.encode("utf-8")).hexdigest(),
                     "model": model, "statements": [{"section": s.section, "text": s.text, "cites": list(s.cites)} for s in stmts]}


def build_profile(elicited: ElicitedRecords, llm, *, model: str, owner_id: str = "owner") -> dict:
    """The profile file's content: `LearnedProfile.observe` over the elicited Records (a call of `llm` per batch of 40), then its
    statements as of E. `llm` is `learners.claude_llm(client)` or a fake; `model` only names it in the file."""
    return _profile_data(elicited.evidence(), elicited.closed, llm, model=model, owner_id=owner_id,
                         source={"format": PROFILE_FORMAT, "elicited_records_sha256": elicited.sha256, "elicited_records": len(elicited.rows)})


def build_exemplar_profile(exemplars: ExemplarSet, llm, *, model: str, owner_id: str = "owner") -> dict:
    """B1's profile file: the same learner over the exemplar bank's decision pairs, and nothing elicited."""
    if not exemplars.items:
        raise ArmError("no exemplar decision to build a profile from")
    return _profile_data([e.evidence() for e in exemplars.items], exemplars.items[-1].ts, llm, model=model, owner_id=owner_id,
                         source={"format": EXEMPLAR_PROFILE_FORMAT, "exemplar_set_sha256": exemplars.sha256, "exemplar_pairs": len(exemplars.items)})


def _replay_profile(path: Path, expect_sha256: str, fmt: str, source_key: str, source_sha: str, source: str, evidence: list[Evidence],
                    as_of: datetime, owner_id: str) -> tuple[LearnedProfile, str]:
    sha = _need_sha(path, expect_sha256, "the profile file")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        raise ArmError("the profile file is not JSON") from None
    if not (isinstance(data, dict) and data.get("format") == fmt and isinstance(data.get("statements"), list)):
        raise ArmError(f"the profile file is not a {fmt} file")
    if data.get(source_key) != source_sha:
        raise ArmError(f"the profile was built from another {source} than this run's")
    if data.get("sections") != list(profile_mod.SECTIONS):
        raise ArmError("the profile's section list is not the learner's current one: rebuild it (the addendum fixes the list)")
    learner = LearnedProfile(_ReplayLLM(data["statements"]))
    learner.observe(owner_id, evidence)
    got = learner.statements(owner_id, as_of, None)
    if len(got) != len(data["statements"]) or not got:
        raise ArmError(f"the profile file holds a statement the {source} and section list do not support (an unknown citation or section)")
    return learner, sha


def load_profile(path: Path, expect_sha256: str, elicited: ElicitedRecords, owner_id: str) -> tuple[LearnedProfile, str]:
    """A `LearnedProfile` holding exactly the statements of the profile file (checked against its published sha256, the elicited
    export it was built from, and the current section list), and the file's sha256."""
    return _replay_profile(path, expect_sha256, PROFILE_FORMAT, "elicited_records_sha256", elicited.sha256, "elicited export", elicited.evidence(),
                           elicited.closed, owner_id)


def load_exemplar_profile(path: Path, expect_sha256: str, exemplars: ExemplarSet, owner_id: str) -> tuple[LearnedProfile, str]:
    """B1's `load_profile`: checked against the exemplar set it was built from."""
    if not exemplars.items:
        raise ArmError("no exemplar decision: there is no profile to load")
    return _replay_profile(path, expect_sha256, EXEMPLAR_PROFILE_FORMAT, "exemplar_set_sha256", exemplars.sha256, "exemplar set",
                           [e.evidence() for e in exemplars.items], exemplars.items[-1].ts, owner_id)


# --- B3's adapter ----------------------------------------------------------------------------------------------------------

def check_b3_adapter(adapter: str | Path, a3_adapter: str | Path) -> dict:
    """B3's provenance, or ArmError. The adapter must not be A3's, and the `run.json` `voice.train dpo` wrote beside it must say it
    is a completed DPO run that produced these weights starting from A3's, on data holding the exemplar decision pairs. Returns the hashes every row records."""
    try:
        own, a3 = adapter_sha256(adapter), adapter_sha256(a3_adapter)
    except (ValueError, OSError) as e:
        raise ArmError(f"arm B3: an adapter cannot be read ({e})") from None
    if own == a3:
        raise ArmError("arm B3: --adapter is A3's own adapter: that run would be E0 under B3's name")
    here = Path(adapter) if Path(adapter).is_dir() else Path(adapter).parent
    # `voice.train` writes `<out>/run.json` beside the folder `<out>/adapter/` it saves the weights in
    path = here / "run.json" if (here / "run.json").is_file() else here.parent / "run.json"
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise ArmError("arm B3: no readable run.json beside --adapter (the record `voice.train dpo` writes)") from None
    want = {"stage": "dpo", "status": "completed", "adapter_sha256": own, "init_adapter_sha256": a3}
    wrong = [k for k, v in want.items() if not isinstance(run, dict) or run.get(k) != v]
    if wrong:
        raise ArmError(f"arm B3: the adapter's run.json does not show a DPO stage on A3's adapter (differs in: {', '.join(wrong)})")
    data = run.get("data")
    exemplars = data.get("exemplars") if isinstance(data, dict) else None
    if not (isinstance(exemplars, dict) and exemplars.get("pairs") and exemplars.get("exemplar_set_sha256")):
        raise ArmError("arm B3: its DPO data held no exemplar decision pair (export it with --exemplar-bank, --exemplar-answers and --heldout-manifest)")
    return {"b3_exemplar_set_sha256": exemplars["exemplar_set_sha256"], "b3_exemplar_pairs": exemplars["pairs"], "b3_rows_by_source": data.get("rows_by_source"),
            "b3_adapter_sha256": own, "a3_adapter_sha256": a3, "b3_run_sha256": file_sha256(path)}


def check_w1_adapter(adapter: str | Path, a3_adapter: str | Path) -> dict:
    """W1's and W2's provenance, or ArmError. The adapter must not be A3's, and the `run.json` `voice.train w1` wrote beside it must say it
    is a completed `w1` run that produced these weights beside this A3 adapter, not an audit model. Returns the hashes every row records."""
    try:
        own, a3 = adapter_sha256(adapter), adapter_sha256(a3_adapter)
    except (ValueError, OSError) as e:
        raise ArmError(f"arm W1: an adapter cannot be read ({e})") from None
    if own == a3:
        raise ArmError("arm W1: --adapter is A3's own adapter: that run would be E0 under W1's name")
    here = Path(adapter) if Path(adapter).is_dir() else Path(adapter).parent
    path = here / "run.json" if (here / "run.json").is_file() else here.parent / "run.json"
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise ArmError("arm W1: no readable run.json beside --adapter (the record `voice.train w1` writes)") from None
    want = {"stage": "w1", "status": "completed", "adapter_sha256": own, "init_adapter_sha256": a3}
    wrong = [k for k, v in want.items() if not isinstance(run, dict) or run.get(k) != v]
    if wrong:
        raise ArmError(f"arm W1: the adapter's run.json does not show a w1 stage beside A3's adapter (differs in: {', '.join(wrong)})")
    data = run.get("data")
    if not isinstance(data, dict) or not data.get("elicited_records_sha256") or not data.get("manifest_sha256"):
        raise ArmError("arm W1: its run.json names no elicitation export")
    if "canary_audit" in data:
        raise ArmError("arm W1: that is the memorisation audit's model (it was trained on canaries), not W1's adapter")
    return {"w1_adapter_sha256": own, "a3_adapter_sha256": a3, "w1_data_manifest_sha256": data["manifest_sha256"],
            "w1_elicited_records_sha256": data["elicited_records_sha256"], "w1_run_sha256": file_sha256(path)}


# --- hiding and filling ----------------------------------------------------------------------------------------------------

class ArmFrozen:
    """The frozen test set, plus the Records an arm may not read. Duck-typed like `FrozenTestSet`: anything with `blocks`."""

    def __init__(self, base, hidden: frozenset[str]):
        self.base, self.hidden = base, frozenset(hidden)

    def blocks(self, record_id) -> bool:
        return _hex(record_id) in self.hidden or (self.base is not None and self.base.blocks(record_id))

    def __getattr__(self, name):  # ids, context_ids, sha256, contains ...: the frozen set's own
        if name in ("base", "hidden") or self.base is None:
            raise AttributeError(name)
        return getattr(self.base, name)


def fit_tokens(text: str, tokens: int) -> str:
    """The longest word prefix of `text` that `approx_tokens` counts as at most `tokens` (empty when not even one word fits)."""
    words = text.split()
    n = len(words)
    while n and approx_tokens(" ".join(words[:n])) > tokens:
        n -= 1
    return " ".join(words[:n])


class FillerPlan:
    """Clen's passive text for one item at a time: `begin(item, target_tokens)`, then the service's retrieval calls `extend`."""

    def __init__(self, pool: Sequence[tuple[Line, str]], *, seed: int = CLEN_SEED, frozen=None):
        self.pool, self.seed, self.frozen = list(pool), seed, frozen
        self.item: str | None = None
        self.target = 0
        self.stats: dict[str, Any] = {}

    def begin(self, item_id: str, target_tokens: int) -> None:
        self.item, self.target, self.stats = item_id, int(target_tokens), {}

    def extend(self, units: list[RetrievedUnit], as_of: datetime) -> list[RetrievedUnit]:
        if self.item is None:
            raise ArmError("Clen's filler was asked for with no item begun")
        retrieved = {ln.record_id for u in units for ln in u.lines}
        eligible = [(ln, th) for ln, th in self.pool
                    if ln.event_date < as_of and ln.record_id not in retrieved and not (self.frozen is not None and self.frozen.blocks(ln.record_id))]
        random.Random(f"{self.seed}|{self.item}").shuffle(eligible)
        added, picked = 0, []
        for ln, th in eligible:
            n = approx_tokens(ln.text)
            if added + n <= self.target:
                picked.append((ln, th))
                added += n
                continue
            room = self.target - added
            if room >= MIN_FILLER_TOKENS:
                cut = fit_tokens(ln.text, room)
                if cut:
                    picked.append((Line(ln.record_id, ln.event_date, ln.author, cut), th))
                    added += approx_tokens(cut)
            break
        self.stats = {"target_tokens": self.target, "added_tokens": added, "records": len(picked), "short": self.target - added > 1}  # a word steps the count by 1 or 2: one token under is a fit
        extra = [RetrievedUnit(hashlib.sha256(ln.record_id).digest(), ln.event_date, th, 0.0, (ln,)) for ln, th in picked]
        return sorted([*units, *extra], key=lambda u: (u.start_date, u.unit_id))


class FillerRecords:
    """A record store whose retrieval also returns Clen's filler; every other method is the wrapped store's."""

    def __init__(self, inner, plan: FillerPlan):
        self._inner, self._plan = inner, plan

    def retrieve(self, caller, query: str, as_of: datetime, k: int):
        return self._plan.extend(self._inner.retrieve(caller, query, as_of, k), as_of)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class ArmDatabase:
    """The service's database, its Record store wrapped in `FillerRecords`; every other call is the wrapped database's."""

    def __init__(self, inner, plan: FillerPlan):
        self._inner, self._plan = inner, plan

    def owner_stores(self, conn, owner_id, embedder, frozen=None):
        records, turns = self._inner.owner_stores(conn, owner_id, embedder, frozen)
        return FillerRecords(records, self._plan), turns

    def __getattr__(self, name):
        return getattr(self._inner, name)


# --- one arm ---------------------------------------------------------------------------------------------------------------

@dataclass
class ArmContext:
    """One arm's service and what its rows record about the context."""

    arm: str
    spec: ArmSpec
    service: Any  # the AskService (for Cø, the base service: only its generator is used)
    elicited_ids: frozenset[str] = frozenset()
    plan: FillerPlan | None = None
    facts: dict = field(default_factory=dict)  # recorded on every row: hashes and counts
    reranker: PreferenceReranker | None = None  # B2
    b2_candidates: str | None = None
    bio: Bio | None = None  # A0

    @property
    def generator(self):
        return self.service.generator


def build_arm(arm: str, base, *, elicited: ElicitedRecords | None = None, profile: tuple[LearnedProfile, str] | None = None,
              exemplars: ExemplarSet | None = None, passive: Sequence[tuple[Line, str]] | None = None, clen_seed: int = CLEN_SEED,
              b2_candidates: str | None = None, b3: dict | None = None, bio: Bio | None = None, w1: dict | None = None) -> ArmContext:
    """`base`: an AskService built as replay builds A3's (its generator is the arm's: A3's adapter, W1's for W1 and W2, B3's for B3). Returns the
    arm's service (`AskService.derived`) and the facts its rows record. ArmError when an input the arm reads is missing."""
    if arm not in SPECS:
        raise ArmError(f"unknown arm {arm!r}: the arms are {', '.join(SPECS)}")
    spec = SPECS[arm]
    facts: dict[str, Any] = {"arm": arm, "generator": spec.generator, "elicited_visible": spec.elicited, "profile": spec.profile or spec.exemplar_profile,
                             "exemplars": len(exemplars.items) if spec.exemplars and exemplars else 0}
    if spec.bio:
        if bio is None:
            raise ArmError(f"arm {arm} needs the sealed bio (--bio and --expect-bio-sha256)")
        facts |= {"bio_sha256": bio.sha256, "instruction_sha256": DECISION_INSTRUCTION_SHA256}
    if spec.bare:
        return ArmContext(arm, spec, base, facts=facts, bio=bio if spec.bio else None)
    if elicited is None:
        raise ArmError(f"arm {arm} needs the elicited Records' export (it reads them, or must not)")
    ids = elicited.ids
    facts["elicited_records_sha256"] = elicited.sha256
    frozen = base.frozen if spec.elicited else ArmFrozen(base.frozen, ids)
    guidance = database = plan = None
    has_profile = spec.profile or spec.exemplar_profile
    if has_profile:
        if profile is None:
            raise ArmError(f"arm {arm} needs the learned profile (`build-profile` or, for B1, `build-exemplar-profile`, then --profile)")
        facts["profile_sha256"] = profile[1]
    if spec.exemplar_profile or spec.reranker:
        if exemplars is None:
            raise ArmError(f"arm {arm} needs the exemplar decision pairs (--exemplar-bank and --exemplar-answers)")
        facts["exemplar_set_sha256"] = exemplars.sha256
    reranker = None
    if spec.reranker:
        if b2_candidates not in B2_CANDIDATES:
            raise ArmError(f"arm B2 needs --b2-candidates ({' or '.join(B2_CANDIDATES)}): what the reranker picks between")
        embedder = base.embedder
        reranker = PreferenceReranker(lambda texts: embedder.embed(texts, query=False))
        reranker.observe(base.config.owner_id, [e.evidence() for e in exemplars.items])
        facts["b2_candidates"] = b2_candidates
        facts["b2_embed_model"] = getattr(embedder, "name", None)
        facts["b2_pair_accuracy"] = reranker.pair_accuracy(base.config.owner_id, max(e.ts for e in exemplars.items)) if exemplars.items else {"n": 0}
    if spec.generator == "B3":
        if b3 is None:
            raise ArmError("arm B3 needs --a3-adapter, to check that --adapter is a DPO stage on A3's")
        facts |= b3
    if spec.generator == "W1":
        if w1 is None:
            raise ArmError(f"arm {arm} needs --a3-adapter, to check that --adapter was trained beside A3's")
        if w1.get("w1_elicited_records_sha256") != elicited.sha256:
            raise ArmError(f"arm {arm}: the adapter was trained on another elicited export than this run reads")
        facts |= w1
    if spec.exemplars:
        if exemplars is None:
            raise ArmError(f"arm {arm} needs the exemplar decision pairs (--exemplar-bank and --exemplar-answers)")
        facts["exemplar_set_sha256"] = exemplars.sha256
    if has_profile or spec.exemplars:
        guidance = GuidanceInput(learner=profile[0] if has_profile else None, exemplars=exemplars if spec.exemplars else None)
    if spec.filler:
        if passive is None:
            raise ArmError("arm Clen needs --passive-records")
        plan = FillerPlan(passive, seed=clen_seed, frozen=frozen)
        database = ArmDatabase(base.database, plan)
        facts["clen_seed"] = clen_seed
    changes = {"frozen": frozen, "guidance": guidance}
    if database is not None:
        changes["database"] = database
    return ArmContext(arm, spec, base.derived(**changes), ids, plan, facts, reranker, b2_candidates if reranker else None)


def preflight_elicited_stored(ctx: ArmContext, caller, as_of: datetime) -> None:
    """An arm that reads the elicited Records needs them in the store: refuse a run whose store lacks one (not loaded, or dated at
    or after the As-of date), rather than run E1 as E0 under E1's name."""
    if not ctx.spec.elicited or not ctx.elicited_ids:
        return
    svc = ctx.service
    with svc.database.session() as conn:
        records, _ = svc.database.owner_stores(conn, svc.config.owner_id, svc.embedder, svc.frozen)
        found = records.load_records(caller, [bytes.fromhex(i) for i in sorted(ctx.elicited_ids)], as_of)
    missing = len(ctx.elicited_ids) - len({ln.record_id.hex() for ln in found})
    if missing:
        raise ArmError(f"arm {ctx.arm}: {missing} of {len(ctx.elicited_ids)} elicited Records are not readable As-of {as_of.isoformat()} "
                       "(load them with `python -m splinter.store.load`, then run `python -m splinter.store.embedding`)")


def check_index_ready(svc, caller) -> None:
    """Refuse to start unless every live exchange vector is the configured embedder's (no mixed models), as replay does."""
    from .replay import IndexNotReady

    with svc.database.session() as conn:
        records, _ = svc.database.owner_stores(conn, svc.config.owner_id, svc.embedder, svc.frozen)
        models = records.index_models(caller)
    other = sorted(set(models) - {svc.embedder.name})
    if other:
        raise IndexNotReady(f"the index holds vectors from {other}, not only {svc.embedder.name!r}: finish the re-embed and swap first")


def check_as_of(inputs: ArmInputs, as_of: datetime) -> None:
    """An arm that reads, or must not read, the elicited Records is asked As-of a date after the elicitation closed; A0 As-of a date
    its bio covers."""
    if inputs.bio is not None and not inputs.bio.applies_to(as_of):
        raise ArmError(f"--as-of ({as_of.isoformat()}) is before the bio's cutoff T = {inputs.bio.t}: the bio was written from later text")
    if inputs.elicited is not None and as_of <= inputs.elicited.closed:
        raise ArmError(f"--as-of ({as_of.isoformat()}) is not after E ({inputs.elicited.closed.isoformat()}): the elicited answers would not exist yet")


def ask_as_owner(svc, caller, message: str, as_of: datetime, *, ctx: ArmContext | None = None) -> dict[str, Any]:
    """One question through `svc` as the Owner, as a replay (`replay=True`), and the turn's facts read back: the reply, the turn, cost,
    embed model, evidence ids and, with `ctx` (the arm's context), the arm's facts and the guidance block's hashes; for E3, the tokens
    it adds (Clen's target) and for Clen, what it added."""
    from ..store.embedding import served_pair
    from ..twin.errors import UpstreamError

    cfg = svc.config
    res = svc.ask(caller, None, message, as_of, replay=True)
    if not isinstance(res.reply, str) or not res.reply.strip():
        raise UpstreamError("the turn returned no usable answer (empty reply)")
    added = None
    with svc.database.session() as conn:
        records, turns = svc.database.owner_stores(conn, cfg.owner_id, svc.embedder, svc.frozen)
        turn = turns.replayed_turn(caller, res.turn_id) if res.turn_id else None
        if ctx is not None and ctx.arm == "E3":
            ev = [bytes(i) for i in res.evidence_ids if bytes(i).hex() in ctx.elicited_ids]
            lines = records.load_records(caller, ev, as_of) if ev else []
            added = sum(approx_tokens(ln.text) for ln in lines)
    if res.turn_id is None or turn is None or not turn.replay:
        raise RuntimeError("the turn was not written as a replay")
    embed_model, embed_revision = served_pair(cfg, svc.embedder)
    out = {"reply_text": res.reply, "turn_id": res.turn_id, "model_id": turn.model_id, "cost_usd": turn.cost_usd, "blocked": res.blocked,
           "step_down": turn.step_down, "embed_model": embed_model, "embed_revision": embed_revision,
           "evidence_ids": [bytes(i).hex() for i in res.evidence_ids]}
    if ctx is not None:
        out["context"] = dict(ctx.facts) | {"guidance": getattr(res, "guidance", None)}
        if added is not None:
            block = svc.guidance.render(cfg.owner_id, as_of, message, svc.templates.get(cfg.owner_id, "guidance"), cfg.display_name)
            out["context"]["e3_added_tokens"] = added + (approx_tokens(block.text) if block else 0)  # the block, rebuilt from the same fixed inputs
        if ctx.plan is not None:
            out["context"]["clen"] = dict(ctx.plan.stats)
    return out


# --- the command line ------------------------------------------------------------------------------------------------------

def parse_closed(text: str) -> datetime:
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        raise ArmError("--elicitation-closed is not an ISO 8601 time") from None
    if when.tzinfo is None:
        raise ArmError("--elicitation-closed needs a time zone")
    return when


def add_arm_arguments(ap: argparse.ArgumentParser) -> None:
    """The flags that say what an arm may read; shared by `probe_runner run` (W1, E3) and `decision_runner run` (every arm)."""
    g = ap.add_argument_group("arm context (Amendment 1g item 7); which flags an arm needs is in `eval.elicitation_arms`")
    g.add_argument("--bio", type=Path, help="A0: the sealed bio (`arm_a0 build-bio`)")
    g.add_argument("--expect-bio-sha256", help="its sha256, BIO_SHA of the freeze addendum")
    g.add_argument("--elicited-records", type=Path, help="the elicited Records' export (every arm but Cø and A0: E0, Clen and W1 must not read them, E1 up must)")
    g.add_argument("--expect-elicited-sha256", help="its sha256, from the elicitation addendum's second entry")
    g.add_argument("--elicitation-closed", help="E, the date the elicitation closed (ISO 8601 with a zone); no elicited Record may be later")
    g.add_argument("--profile", type=Path, help="E2, E3, W2: the learned-profile file `build-profile` wrote; B1: the one `build-exemplar-profile` wrote")
    g.add_argument("--expect-profile-sha256", help="its sha256, from the elicitation addendum")
    g.add_argument("--exemplar-bank", type=Path, help="E3, W2, B1, B2: the exemplar vignette bank (the bank the review queue served)")
    g.add_argument("--exemplar-answers", type=Path, help="E3, W2, B1, B2: the Owner's `decision` feedback events as JSON Lines "
                   "({decision_prompt_id, decision_answer}), unrevoked")
    g.add_argument("--heldout-manifest", type=Path, help="E3, W2, B1, B2: the held-out manifest (`python -m splinter.twin.vignettes heldout`): "
                   "the exemplar bank is refused if it holds a held-out item")
    g.add_argument("--passive-records", type=Path, help="Clen: the ingestion output whose pre-E Records it may draw")
    g.add_argument("--clen-seed", type=int, default=CLEN_SEED, help="Clen's draw seed (recorded in every row)")
    g.add_argument("--b2-candidates", choices=B2_CANDIDATES, help="B2 (required, no default): `samples` picks between A3's reply and its five "
                   "samples; `options` always ranks both options")
    g.add_argument("--a3-adapter", help="B3, W1, W2 (required): A3's adapter, which --adapter must be a DPO stage on (B3) or was trained beside (W1, W2) and must not equal")


@dataclass
class ArmInputs:
    elicited: ElicitedRecords | None = None
    profile: tuple[LearnedProfile, str] | None = None
    exemplars: ExemplarSet | None = None
    passive: list[tuple[Line, str]] | None = None
    clen_seed: int = CLEN_SEED
    b2_candidates: str | None = None
    b3: dict | None = None
    bio: Bio | None = None
    w1: dict | None = None


def _need(args, flag: str, arm: str):
    value = getattr(args, flag)
    if value in (None, ""):
        raise ArmError(f"arm {arm} needs --{flag.replace('_', '-')}")
    return value


def load_events(path: Path) -> list[dict]:
    rows = []
    for no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise ArmError(f"--exemplar-answers line {no}: not JSON") from None
    return rows


def load_arm_inputs(args, arm: str, owner_id: str) -> ArmInputs:
    """Load and check what `arm` reads, from the flags of `add_arm_arguments`. ArmError (or VignetteError) names a flag or a count."""
    spec = SPECS[arm]
    out = ArmInputs(clen_seed=args.clen_seed)
    if spec.bio:
        try:
            out.bio = load_bio(_need(args, "bio", arm), _need(args, "expect_bio_sha256", arm))
        except BriefError as e:
            raise ArmError(f"arm {arm}: {e}") from None
    if spec.bare:
        return out
    out.elicited = load_elicited(_need(args, "elicited_records", arm), _need(args, "expect_elicited_sha256", arm),
                                 parse_closed(_need(args, "elicitation_closed", arm)))
    if spec.reranker:
        out.b2_candidates = _need(args, "b2_candidates", arm)
    if spec.generator == "B3":
        out.b3 = check_b3_adapter(_need(args, "adapter", arm), _need(args, "a3_adapter", arm))
    if spec.profile:
        out.profile = load_profile(_need(args, "profile", arm), _need(args, "expect_profile_sha256", arm), out.elicited, owner_id)
    if spec.exemplars or spec.exemplar_profile or spec.reranker:
        heldout = HeldOutSet.load(_need(args, "heldout_manifest", arm))
        bank = VignetteBank.load(_need(args, "exemplar_bank", arm))
        out.exemplars = ExemplarSet.build(bank, load_events(_need(args, "exemplar_answers", arm)), heldout=heldout)
    if spec.exemplar_profile:
        out.profile = load_exemplar_profile(_need(args, "profile", arm), _need(args, "expect_profile_sha256", arm), out.exemplars, owner_id)
    if spec.filler:
        out.passive = load_passive(_need(args, "passive_records", arm), out.elicited)
    if spec.generator == "W1":
        out.w1 = check_w1_adapter(_need(args, "adapter", arm), _need(args, "a3_adapter", arm))
    return out


def main(argv: Sequence[str] | None = None, *, llm_factory=None) -> int:
    """`build-exemplar-profile` writes B1's; `build-profile`: write E2's learned profile from the elicited Records (a model call per batch of 40; the Owner's choice to send
    these already-pseudonymised texts to Anthropic, as for every learner). Prints the file's sha256 and counts."""
    ap = argparse.ArgumentParser(prog="python -m splinter.eval.elicitation_arms", description="The learned profiles of E2 (Amendment 1g item 7) and B1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-profile", help="build the learned profile from the elicited Records and write it (private, mode 600)")
    b.add_argument("--elicited-records", type=Path, required=True)
    b.add_argument("--expect-elicited-sha256", required=True)
    b.add_argument("--elicitation-closed", required=True)
    b.add_argument("--model", default="claude-haiku-5-5", help="the profile model (`learners.llm.DEFAULT_MODEL`); recorded in the file")
    b.add_argument("--out", type=Path, required=True, help="the profile file (new; refused inside the public repo)")
    x = sub.add_parser("build-exemplar-profile", help="B1: build the learned profile from the exemplar decision pairs and write it")
    x.add_argument("--exemplar-bank", type=Path, required=True)
    x.add_argument("--exemplar-answers", type=Path, required=True)
    x.add_argument("--heldout-manifest", type=Path, required=True, help="the exemplar bank is refused if it holds a held-out item")
    x.add_argument("--model", default="claude-haiku-5-5")
    x.add_argument("--out", type=Path, required=True, help="the profile file (new; refused inside the public repo)")
    args = ap.parse_args(argv)
    try:
        refuse_public_repo(args.out)
        if args.cmd == "build-profile":
            elicited = load_elicited(args.elicited_records, args.expect_elicited_sha256, parse_closed(args.elicitation_closed))
        else:
            exemplars = ExemplarSet.build(VignetteBank.load(args.exemplar_bank), load_events(args.exemplar_answers),
                                          heldout=HeldOutSet.load(args.heldout_manifest))
        if llm_factory is None:
            import anthropic

            from ..learners import claude_llm

            llm = claude_llm(anthropic.Anthropic(), model=args.model)  # ANTHROPIC_API_KEY from the environment, SDK default
        else:
            llm = llm_factory()
        data = (build_profile(elicited, llm, model=args.model) if args.cmd == "build-profile"
                else build_exemplar_profile(exemplars, llm, model=args.model))
        from .questions import write_private

        raw = (json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")
        write_private(args.out, raw)
    except (ArmError, PublicRepoError, FileExistsError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"profile_sha256": hashlib.sha256(raw).hexdigest(), "statements": len(data["statements"]), "sections": data["sections"]}
                     | {k: data[k] for k in ("elicited_records", "exemplar_pairs") if k in data}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

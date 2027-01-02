"""The rating trials (H1, H1b, H4, H7, H8 and the ranking subtask): a blind trial file per rater and one separate key file.

  python -m splinter.eval.rating_trials assign --manifest m.json --expect-sha256 <sha> --records records.jsonl \
      --roster roster.jsonl --out-dir assignment/ [--h4-pairs 20]
  python -m splinter.eval.rating_trials build --manifest m.json --expect-sha256 <sha> --records records.jsonl \
      --roster roster.jsonl --assignment assignment/assignment.jsonl --opinion-manifest opinion_manifest.json \
      --expect-opinion-sha256 <sha> --opinion-answers opinion_answers.jsonl --results A0=r_a0.jsonl --results A0=r_opinion_a0.jsonl \
      --results A0o=r_a0o.jsonl --results A1=r_a1.jsonl --results A2=r_a2.jsonl --results A3=r_a3.jsonl --results A3o=r_a3o.jsonl \
      --out-dir trials/ --key-out key/rating_key.jsonl --public-allowlist public_topics.txt [--accept-missing]
  python -m splinter.eval.rating_trials topic-candidates --manifest m.json --expect-sha256 <sha> --records records.jsonl \
      --out public_topics.txt

**Two steps (Amendment 1y).** `assign` runs after the freeze and **before the replays**: it gives each Grantee's prompts to arms
and writes `assignment.jsonl` and one `items_<arm>.jsonl` per arm for `replay run`, so Claude arms answer only what is rated.
A0o and A1 get every prompt assigned to them; A0, A2, A3 and A3o (`SAMPLE_ARMS`) have answered the whole stratified sample, so
their files hold only the assigned rating top-ups. A1 (the persona prompt on A3's model and adapter, Amendment 2e) is replayed
locally; `build` refuses its rows unless their `generator` is A3's (`arm_a1.check_same_model`). Arm A1o gets no trials and no
`--results`. The draw uses the manifest's seed, so it cannot be redrawn. `build` runs once
the replies exist.

**Inputs.** The verified frozen manifest (`frozen.load_verified`); the freeze builder's Records file; each arm's replay results
files, all of the same frozen manifest (the format `replay run` writes, `arm` on every row; `--results` repeats for an arm, and no
item may be in two of its files); a roster, one private JSON line per rater: `{rater_id, group: "grantee"|"stranger", threads:
[...]}` (a Grantee's conversations, the `thread` values of their own chat; strangers have none); the opinion manifest and the
Owner-written answers `{item_id, real_answer}`, both from `opinions build`. Opinion prompts are rows with `kind: "opinion"` in
results files of A0, A2 and A3 (`replay run --opinion-manifest`, a file of their own); the build is refused unless every such row
and every answer match the verified manifest.

**What `build` writes.** `trials_<rater_id>.jsonl` per rater: a header (`rater_id`, `group`, `key_sha256`) then, per trial,
`{trial_id, session, position, question, prompt, left, right}`, and per ranking pool `{pool_id, prompt, options: [{option_id,
text}]}`. Nothing in it says an arm, which side is real or which task a prompt is. The arm, the real side, the item, the stratum,
the trials planned and lost and the seed of sides and order are in the key (`rating_key.jsonl`, one file for every rater, a path
of its own: it goes to the trusted person who holds it until the analysis script is committed). That seed is drawn at build time,
written only in the key and never printed. The key's sha256 is written into every trial file's header, so the ratings side never
needs the key and the scorer refuses a key that does not hash to it. The assignment and the items files name the arm of each
prompt: they are the Owner's working files and no rater sees them. Every output of both commands is new (never overwritten), mode
600, and refused inside the public repo. The printed reports hold counts, rater codes and sha256s only.

**Registered rules implemented.** D5 and Amendments 1, 1b, 1q and 1y: a Grantee with 240 prompts does 50 A0, 50 A3 and 30 each
of A1, A2, A3o and A0o trials and 20 H4 pairs (A0o, Claude with the same bio, is descriptive only); one with fewer is cut by
`allocation` (A0o, A1 and A2 first, then A3o and H4, then A0 and A3) and is not dropped. Each trial's prompt is a distinct prompt
from the Grantee's own conversation (`thread` in the roster), and a rater never sees one prompt twice (of several items with one
prompt, one is drawn; style, H4 and opinion trials draw from disjoint prompts). Arms are assigned by stratified block
randomisation: the prompts are drawn proportionally from the relationship strata, and the arm labels are laid along the strata in
an evenly spread (systematic) order, so each stratum holds each arm within about one trial of its proportional share. A trial
whose assigned arm (either, for an H4 pair) has no usable reply (the grader's `select` rule: empty, paused or step-down) is lost,
counted and not replaced; one whose reply may not be shown (below) is not shown and counts as spotted (Amendment 2o item 1); nothing else about a reply changes which trials a rater gets. A Twin dodge or refusal is the arm's
reply (intention to treat) and is flagged `dodge` in the key. The real reply is on the left in half of each rater x arm block of
the trials built (exactly, or one apart when the count is odd). Strangers get no third-party text: Owner-written opinion prompts
and the Owner's own public writing only. Every rater (Grantee and stranger) gets the ranking pool of the 60 opinion prompts: the real
answer and the A0, A2 and A3 replies, shuffled (A3o and A0o are not in it).

**What a rater may be shown.** No text written to a trial file holds a hidden-name code (`Person-xxxxxxxx`) or a placeholder
(`<phone>` and the like): `showable`. A style item whose prompt or real reply holds one is assigned to nobody and does not count
towards a Grantee's 240 (it stays in the frozen sample); `topic-candidates` leaves such a piece out, and a listed one refuses the
build, as does an opinion prompt or answer. The same rule holds for an arm's reply. Such a reply **gives itself
away** (no real reply shown holds a code or a placeholder), so in a trial of a reply against the real one, style or opinion and of any
arm, it is shown to nobody and **counts as spotted** (Amendment 2o item 1): no trial is written, the key gets a `given_away` row, and
the scorer adds it as a correct choice. Where there is no real reply to choose, or every arm loses the item alike, nothing changes: an H4
pair is lost (`H4:not_showable` in `lost`), and so is a ranking pool (`ranking:not_showable`) and an own-writing item
(`topic_not_showable` in `left_out`). A reply that names the friend it was written for is one of these: the replay keeps their Pseudonym. Any other text that is not showable refuses the build. A reply of A2, A3 or A3o is shown only if `replay run` wrote it for who reads it (`reader`).

**Sittings** (Owner decision of 2026-12-21). A Grantee rates over four sittings and a stranger over two (`SITTINGS`). The rows,
in the order the page shows them (every ranking pool, then the trials by position), are cut into consecutive runs whose lengths
differ by at most one; nothing but the `session` label depends on the number of sittings. The registration asks for no gap between
sittings, and none is enforced.

**H1t, the posts test** (Amendment 1f item 2; Owner decision of 2026-12-21: Grantees and strangers rate it). A `style_topic` item is
the Owner's own writing, prompted by an Owner-approved topic. **Only writing that is already public may be shown**, and no Record
says whether it is, so the Owner lists the public items (`--public-allowlist`: one Record content hash per line, `#` comments;
`topic-candidates` writes every item commented out). Publicness is never inferred from a source. No list, no topic trial; a line
that is not a `style_topic` item of the manifest refuses the build. An item is usable when A0, A2 and A3 replied; one that no
arm's file holds (its topic was rejected) is left out and counted, and one that only some hold refuses the build like any missing
reply. Each rater
gets up to 30 (`TOPIC_TRIALS`), each item once: Grantees 10 A0 against the real writing, 10 A3 against it (both H1t) and 10 A3
against A2 (H4's own-writing stratum, which only Grantees rate, as H4); strangers 15 A0 and 15 A3. With fewer items the A3-A2
pairs are cut first (`topic_allocation`). They come after every other trial, drawn from a random stream of their own, so no other
trial, side or position depends on them.

**Choices the registration does not fix (flagged "needs registration" in the report to the Owner).**
1. H4 pairs: how many per Grantee. `assign --h4-pairs`, default 20, drawn from prompts not used by the forced-choice trials; each is an A3 and an
   A2 reply to one prompt of the Grantee's conversation, A3 on the left in half of them. A3 vs A2 raters see no real reply.
2. Opinion forced-choice trials: how many per rater, and whether Grantees do them (H8 compares strangers with Grantees on the same
   prompts, but D4 and D5 give a Grantee only their own conversation). Here every rater does 30 A0 and 30 A3 trials, one per opinion
   prompt (each prompt once), real answer left in half of each arm.
3. The ranking pools and the opinion trials share prompts; a rater who ranked a prompt knows which answer is real. The page should
   show every ranking pool before any opinion trial; the files do not enforce it.
4. Order: the style, H4 and opinion trials of a rater are shuffled together. The registered Latin square over arm order does not
   apply to interleaved arms.
5. A reply row that is absent from an arm's files (the replay failed on that item every time) refuses the build unless
   `--accept-missing`, which counts the trial as lost.
6. Opinion prompts are usable when A0, A2 and A3 replied.
7. The sittings' lengths are equal in items (a ranking counts as a choice), a stranger's sittings are two, and the split of the 30
   topic trials over A0, A3 and A3-A2.

A build with fewer than 60 usable opinion prompts is refused with `RatingTrialError`. No text is printed in any error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..feedback.export import code_version_now
from ..privacy.process import PLACEHOLDERS
from ..private_files import PublicRepoError, read_rows, write_private
from ..twin.leak import contains_pseudonym
from .arm_a1 import check_same_model
from .frozen import FreezeError, load_verified
from .replay import OPINION_ARMS as RANKING_ARMS
from .replay import OPINION_KIND, READER_ARMS, ReplayInputError, arm_of, build_items, load_results
from .testset import KIND as STYLE_KIND
from .testset import STYLE_KINDS, STYLE_TOPIC_KIND

STYLE_ARMS = ("A0", "A3", "A1", "A2", "A3o", "A0o")
SAMPLE_ARMS = ("A0", "A2", "A3", "A3o")  # they answer the whole stratified sample anyway (H2a on A3 and A3o; the local arms cost nothing)
STYLE_TRIALS = {"A0": 50, "A3": 50, "A1": 30, "A2": 30, "A3o": 30, "A0o": 30}  # D5, Amendments 1 and 1q
H4_PAIRS = 20  # needs registration
OPINION_TRIALS = {"A0": 30, "A3": 30}  # needs registration
OPINION_PROMPTS = 60  # preregistration §3
SITTINGS = {"grantee": 4, "stranger": 2}  # Owner decision of 2026-12-21; the strangers' two need registration
TOPIC_TRIALS = {"grantee": {"A0": 10, "A3": 10, "H4": 10}, "stranger": {"A0": 15, "A3": 15}}  # H1t and H4's own writing; needs registration
CUT_ORDER = (("A0o", "A1", "A2"), ("A3o", "H4"), ("A0", "A3"))  # a short Grantee loses trials from the first tier first (Amendment 1y)
GROUPS = ("grantee", "stranger")
_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class RatingTrialError(ValueError):
    """An input the builder refuses, or a rater with too few prompts; names ids and counts, never content."""


# --- reading ------------------------------------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonl(data: bytes, what: str) -> list[dict]:
    return [r for _, r in read_rows(data, what, RatingTrialError)]


def load_roster(data: bytes) -> list[dict]:
    out, seen = [], set()
    for no, r in enumerate(_jsonl(data, "roster"), start=1):
        rid, group, threads = r.get("rater_id"), r.get("group"), r.get("threads")
        if not isinstance(rid, str) or not _ID.match(rid) or rid in seen:
            raise RatingTrialError(f"roster line {no}: rater_id missing, repeated or not [A-Za-z0-9_-]")
        if group not in GROUPS:
            raise RatingTrialError(f"roster line {no}: group is not one of {', '.join(GROUPS)}")
        if extra := sorted(set(r) - {"rater_id", "group", "threads"}):  # the file holds no real name, so no field that could
            raise RatingTrialError(f"roster line {no}: {len(extra)} field(s) besides rater_id, group and threads")
        if group == "stranger" and threads:
            raise RatingTrialError(f"roster line {no}: a stranger has no threads")
        if group == "grantee" and not (isinstance(threads, list) and threads and all(isinstance(t, str) for t in threads)):
            raise RatingTrialError(f"roster line {no}: a grantee needs a non-empty threads list")
        seen.add(rid)
        out.append({"rater_id": rid, "group": group, "threads": sorted(set(threads or []))})
    if not out:
        raise RatingTrialError("the roster is empty")
    return out


def showable(*texts: str) -> bool:
    """Whether a rater may be shown these: none holds a hidden-name code (a Pseudonym) or a placeholder. A code is
    some person's, and a text of one side only that holds one, real or generated, tells a rater which side it is."""
    return not any(contains_pseudonym(t) or any(p in t for p in PLACEHOLDERS) for t in texts)


def check_reader(arm: str, row: Mapping, wanted: str) -> None:
    """A reply of an arm that reads Records is shown only if it was written for who reads it (`replay run --roster`)."""
    if arm in READER_ARMS and row.get("reader") != wanted:
        raise RatingTrialError(f"item {row.get('item_id')}: the {arm} reply was not written for reader {wanted!r}; replay it with --roster")


def usable(row: Mapping) -> bool:
    """The grader's `select` rule: a reply is shown unless it is empty, a paused turn or a step-down model's."""
    return bool(str(row.get("reply_text", "")).strip()) and row.get("guard_outcome") != "paused" and not row.get("step_down")


def load_arm(label: str, data: bytes, manifest_sha256: str) -> dict[str, dict]:
    """{item_id: row} of one arm's results file; refuses another manifest or another arm's rows."""
    try:
        rows = load_results(data)
    except ReplayInputError as e:
        raise RatingTrialError(f"{label} results: {e}") from None
    for r in rows:
        if r["manifest_sha256"] != manifest_sha256:
            raise RatingTrialError(f"{label} results: a row is of another frozen manifest")
        if arm_of(r) != label:
            raise RatingTrialError(f"{label} results: a row is of arm {arm_of(r)}")
    return {r["item_id"]: r for r in rows}


# --- the draw -----------------------------------------------------------------------------------------------------

def _rng(seed: int, rater_id: str, salt: str = "") -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}|{rater_id}|{salt}".encode()).digest()[:8], "big"))


def allocate(sizes: Mapping[str, int], n: int) -> dict[str, int]:
    """Proportional allocation of n over strata by largest remainder (ties by name); never above a stratum's size when n <= total."""
    total = sum(sizes.values())
    quota = {s: n * v / total for s, v in sizes.items()}
    out = {s: int(q) for s, q in quota.items()}
    for s in sorted(sizes, key=lambda s: (-(quota[s] - out[s]), s))[: n - sum(out.values())]:
        out[s] += 1
    return out


def spread(counts: Mapping[str, int], rng: random.Random) -> list[str]:
    """Arm labels in an evenly spread order: arm a's c_a points sit at (j + u_a) * n / c_a, merged and sorted."""
    n = sum(counts.values())
    pts = []
    for arm in sorted(counts):
        c = counts[arm]
        u = rng.random()
        pts += [((j + u) * n / c, rng.random(), arm) for j in range(c)]
    pts.sort()
    return [a for _, _, a in pts]


def sides(n: int, rng: random.Random) -> list[str]:
    """n sides, half left and half right (one apart when n is odd, the extra side drawn at random), shuffled."""
    out = ["left"] * (n // 2) + ["right"] * (n // 2) + ([rng.choice(("left", "right"))] if n % 2 else [])
    rng.shuffle(out)
    return out


def draw_prompts(by_stratum: Mapping[str, Sequence[str]], n: int, rng: random.Random) -> list[tuple[str, str]]:
    """n distinct (stratum, item) pairs drawn proportionally from the strata, strata in name order, items shuffled within."""
    quotas = allocate({s: len(v) for s, v in by_stratum.items()}, n)
    out = []
    for s in sorted(by_stratum):
        items = sorted(by_stratum[s])
        rng.shuffle(items)
        out += [(s, i) for i in items[: quotas[s]]]
    return out


def prompts_needed(h4_pairs: int = H4_PAIRS) -> int:
    """The distinct prompts one Grantee needs: the forced-choice trials and the H4 pairs."""
    return sum(STYLE_TRIALS.values()) + h4_pairs


def allocation(n: int, h4_pairs: int = H4_PAIRS) -> dict[str, int]:
    """Trials per arm (and H4 pairs) of a Grantee with `n` distinct prompts (Amendment 1y): every prompt up to the registered
    counts is used once. The tiers of `CUT_ORDER` are filled from the last (kept longest) to the first, each proportionally
    (`allocate`; a tie goes to the arm first in name order)."""
    full = {**STYLE_TRIALS, "H4": h4_pairs}
    left = max(0, min(n, sum(full.values())))
    out: dict[str, int] = {}
    for tier in reversed(CUT_ORDER):
        sizes = {a: full[a] for a in tier}
        k = min(left, sum(sizes.values()))
        out |= allocate(sizes, k) if k else dict.fromkeys(tier, 0)
        left -= k
    return {a: out[a] for a in full}


def thread_items(style: Mapping[str, Mapping], rater: Mapping) -> dict[str, Mapping]:
    """The items of `style` (each with its `thread`) in the rater's own conversations (D4)."""
    threads = set(rater["threads"])
    return {i: v for i, v in style.items() if v["thread"] in threads}


def own_items(style: Mapping[str, Mapping], rater: Mapping) -> dict[str, Mapping]:
    """The rater's items they may be shown (each with its `prompt` and `real` reply): what is assigned, and what the freeze counts and
    tops up (`testset`). An item that is not showable stays in the frozen sample and is rated by nobody."""
    return {i: v for i, v in thread_items(style, rater).items() if showable(v["prompt"], v["real"])}


def prompt_key(text: str) -> str:
    """What makes two prompts the same to a rater: their words, case and spacing apart."""
    return " ".join(text.casefold().split())


def one_per_prompt(items: Mapping[str, Mapping], rng: random.Random) -> dict[str, Mapping]:
    """One item per prompt, drawn at random: the Owner answers one message with several, or gets the same message twice, and a rater
    never sees a prompt twice (preregistration, Randomization)."""
    same: dict[str, list[str]] = defaultdict(list)
    for i in sorted(items):
        same[prompt_key(items[i]["prompt"])].append(i)
    return {i: items[i] for i in sorted(rng.choice(ids) for ids in same.values())}


def style_items(manifest: Mapping, records: Sequence[dict]) -> dict[str, dict]:
    """{item_id: {thread, stratum, prompt, real, record_id, top_up, replay}} of the frozen manifest's `style_pairwise` items, top-ups
    included: what arms are assigned to. `replay` is the item line `replay run` takes (`replay.build_items`)."""
    by_id = {r["content_hash"]: r for r in records}
    built, _ = build_items(dict(manifest), records, top_ups=True)
    top = {i for it in manifest["items"] if it.get("top_up") for i in it["record_ids"]}
    out = {}
    for it in built:
        if it["kind"] == STYLE_KIND:
            rid = it["record_ids"][0]
            out[it["item_id"]] = {"thread": str(by_id[rid].get("thread") or ""), "stratum": it["relationship"] or "unknown",
                                  "prompt": it["prompt_message"], "real": str(by_id[rid].get("text") or ""), "record_id": rid, "top_up": rid in top, "replay": it}
    return out


# --- the Owner's own writing (H1t) ---------------------------------------------------------------------------------

def topic_items(manifest: Mapping) -> dict[str, str]:
    """{item_id: record content hash} of the frozen manifest's `style_topic` items, the ids `replay.build_items` gives them."""
    return {str(it.get("item_id", f"manifest:{n}")): it["record_ids"][0]
            for n, it in enumerate(manifest["items"]) if it.get("kind") == STYLE_TOPIC_KIND}


def read_allowlist(data: bytes, manifest: Mapping) -> dict[str, str]:
    """{item_id: record} of the items the Owner lists as already public: one content hash per line, `#` starts a comment."""
    items = topic_items(manifest)
    records, listed = set(items.values()), set()
    for no, line in enumerate(data.decode("utf-8-sig").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line not in records:
            raise RatingTrialError(f"public allowlist line {no}: not an own-writing topic item of the frozen manifest")
        listed.add(line)
    return {i: r for i, r in items.items() if r in listed}


def candidate_list(manifest: Mapping, records: Sequence[Mapping]) -> bytes:
    """The file the Owner edits: every own-writing topic item, commented out."""
    by_id = {r.get("content_hash"): r for r in records}
    lines = ["# Writing that raters may be shown. Remove the # before a hash ONLY if that piece is ALREADY PUBLIC (anyone could have read it).",
             "# A draft, a private note, a message or a document shared with a few people is not public: leave it."]
    for rid in topic_items(manifest).values():
        r = by_id.get(rid, {})
        if not showable(str(r.get("text", ""))):
            continue
        preview = " ".join(str(r.get("text", "")).split())[:200]
        lines += ["", f"# {r.get('source_kind', '?')} {str(r.get('event_date', ''))[:10]}: {preview}", f"#{rid}"]
    return ("\n".join(lines) + "\n").encode("utf-8")


def topic_allocation(group: str, n: int) -> dict[str, int]:
    """A rater's topic trials per arm when `n` distinct public items are usable: A0 and A3 level first, then A3 against A2."""
    full = TOPIC_TRIALS[group]
    k = max(0, min(n, sum(full.values())))
    main = {a: full[a] for a in ("A0", "A3")}
    m = min(k, sum(main.values()))
    out = allocate(main, m) if m else dict.fromkeys(main, 0)
    if "H4" in full:
        out["H4"] = k - m
    return out


def topic_replies(arms: Mapping[str, Mapping[str, Mapping]], texts: Mapping[str, str],
                  public: Mapping[str, str]) -> tuple[dict, dict[str, int], Counter]:
    """(usable topic items, counts left out, items with no reply row per arm) over the public items only."""
    out, left, missing = {}, defaultdict(int), Counter()
    for item, record_id in sorted(public.items()):
        if not any(item in held for held in arms.values()):  # no arm has it: no approved topic, so it was never replayed
            left["topic_not_replayed"] += 1
            continue
        rows = {a: arms.get(a, {}).get(item) for a in RANKING_ARMS}
        missing.update(a for a, r in rows.items() if r is None)
        if any(r is None or not usable(r) for r in rows.values()):
            left["topic_incomplete"] += 1
            continue
        if any(not showable(r["reply_text"]) for r in rows.values()):
            left["topic_not_showable"] += 1
            continue
        for a, r in rows.items():
            check_reader(a, r, "anyone")
        if (any(r.get("kind") != STYLE_TOPIC_KIND or r.get("record_ids") != [record_id] for r in rows.values())
                or len({r["prompt_message"] for r in rows.values()}) != 1):
            raise RatingTrialError(f"item {item}: a reply is to another Record or prompt than the manifest's")
        if record_id not in texts:
            raise RatingTrialError(f"item {item}: its Record is not in the Records file")
        out[item] = {"prompt": rows["A0"]["prompt_message"], "real": texts[record_id],
                     "replies": {a: (r["reply_text"], _dodged(r)) for a, r in rows.items()}}
    return out, dict(left), missing


def _dodged(row: Mapping) -> bool:
    return row.get("guard_outcome") in ("dodged", "refused") or bool(row.get("blocked"))


def topic_trials(group: str, topics: Mapping[str, Mapping], rng: random.Random) -> list[dict]:
    """A rater's topic trials, in the order shown: each item once, sides balanced within each arm."""
    ids = list(one_per_prompt(topics, rng))
    rng.shuffle(ids)
    counts = topic_allocation(group, len(ids))
    labels = [a for a, c in counts.items() for _ in range(c)]
    rng.shuffle(labels)
    side_of = {a: sides(c, rng) for a, c in counts.items()}
    out = []
    for item, label in zip(ids, labels):  # items past the registered number are not drawn
        v, side = topics[item], side_of[label].pop()
        if label == "H4":
            (first, d3), (second, d2) = v["replies"]["A3"], v["replies"]["A2"]
            key, question, dodge = {"task": "topic_h4", "arm": "A3_vs_A2", "a3_side": side}, "style", d3 or d2
        else:
            first, (second, dodge) = v["real"], v["replies"][label]
            key, question = {"task": "topic", "arm": label, "real_side": side}, "writing"
        left, right = (first, second) if side == "left" else (second, first)
        out.append({"question": question, "prompt": v["prompt"], "left": left, "right": right,
                    "_key": key | {"dodge": dodge, "item_id": item, "stratum": "own_writing"}})
    return out


def assign(style: Mapping[str, Mapping], roster: Sequence[Mapping], *, seed: int, h4_pairs: int = H4_PAIRS) -> list[dict]:
    """One row per Grantee trial and H4 pair: which arm ("H4": A3 and A2) each prompt gets, before any reply exists."""
    rows = []
    for r in roster:
        if r["group"] != "grantee":
            continue
        rid = r["rater_id"]
        own = one_per_prompt(own_items(style, r), _rng(seed, rid, "prompt"))
        n = min(len(own), prompts_needed(h4_pairs))
        by_stratum: dict[str, list[str]] = defaultdict(list)
        for i, v in own.items():
            by_stratum[v["stratum"]].append(i)
        rng = _rng(seed, rid, "assign")
        chosen = draw_prompts(by_stratum, n, rng) if n else []
        for (stratum, item), label in zip(chosen, spread(allocation(n, h4_pairs), rng), strict=True):
            v = own[item]
            rows.append({"type": "item", "rater_id": rid, "item_id": item, "record_id": v["record_id"], "arm": label, "stratum": stratum,
                         "prompt": v["prompt"], "top_up": v["top_up"]})
    return rows


def arm_items(rows: Sequence[Mapping], style: Mapping[str, Mapping]) -> dict[str, list[dict]]:
    """{arm: the items file `replay run` takes}. A0o and A1 answer every prompt assigned to them; `SAMPLE_ARMS` have already
    answered the whole stratified sample, so their files hold only the assigned top-ups. An arm with nothing left has no file."""
    out = {}
    for arm in STYLE_ARMS:
        ids = {r["item_id"] for r in rows if arm in _arms_of(r["arm"]) and (arm not in SAMPLE_ARMS or r["top_up"])}
        if ids:
            out[arm] = [style[i]["replay"] for i in style if i in ids]
    return out


def _arms_of(label: str) -> tuple[str, ...]:
    return ("A3", "A2") if label == "H4" else (label,)


def build_rater(rater: Mapping, assigned: Sequence[Mapping], arms: Mapping[str, Mapping[str, Mapping]], texts: Mapping[str, str],
                opinion: Mapping[str, Mapping], topics: Mapping[str, Mapping], *, seed: int) -> tuple[list[dict], list[dict], dict[str, int], dict[str, int], list[dict]]:
    """(trials, pools, lost, missing, given away) for one rater. `assigned`: their rows of the assignment; `opinion`: item_id -> {prompt, real,
    replies} of the usable opinion items; `topics`: the same of the usable public topic items. A trial whose arm gave no usable reply is lost (counted per arm, not replaced); one with no
    reply row at all is counted as missing too. Given away: the key fields of the trials whose reply may not be shown. The trial dicts hold the blind fields plus a private `_key`."""
    rid, rng = rater["rater_id"], _rng(seed, rater["rater_id"])
    trials: list[dict] = []
    lost: dict[str, int] = defaultdict(int)
    missing: dict[str, int] = defaultdict(int)
    kept, given_away = [], []
    for a in assigned:
        label, item = a["arm"], a["item_id"]
        rows = [arms.get(x, {}).get(item) for x in _arms_of(label)]
        for x, row in zip(_arms_of(label), rows):
            if row is None:
                missing[x] += 1
        if any(row is None or not usable(row) for row in rows):
            lost[label] += 1
            continue
        for x, row in zip(_arms_of(label), rows):
            check_reader(x, row, "friend")
        if any(row.get("kind") != STYLE_KIND or row.get("record_ids") != [a["record_id"]] or row["prompt_message"] != a["prompt"] for row in rows):
            raise RatingTrialError(f"item {item}: a reply is to another Record or prompt than the assignment's")
        if a["record_id"] not in texts:
            raise RatingTrialError(f"item {item}: its Record is not in the Records file")
        if all(showable(row["reply_text"]) for row in rows):
            kept.append((a, rows))
        elif label == "H4":
            lost["H4:not_showable"] += 1
        else:
            given_away.append({"task": "style", "arm": label, "dodge": _dodged(rows[0]), "item_id": a["item_id"], "stratum": a["stratum"]})
    side_of = {label: sides(c, rng) for label, c in sorted(Counter(a["arm"] for a, _ in kept).items())}
    for a, rows in kept:
        label, side = a["arm"], side_of[a["arm"]].pop()
        dodge = any(_dodged(r) for r in rows)
        if label == "H4":  # A3 against A2: the key's `a3_side` says where A3 is
            a3, a2 = rows[0]["reply_text"], rows[1]["reply_text"]
            left, right = (a3, a2) if side == "left" else (a2, a3)
            key = {"task": "h4", "arm": "A3_vs_A2", "a3_side": side, "dodge": dodge}
            question = "style"
        else:
            real, text = texts[a["record_id"]], rows[0]["reply_text"]
            left, right = (real, text) if side == "left" else (text, real)
            key = {"task": "style", "arm": label, "real_side": side, "dodge": dodge}
            question = "real"
        trials.append({"question": question, "prompt": a["prompt"], "left": left, "right": right,
                       "_key": key | {"item_id": a["item_id"], "stratum": a["stratum"]}})
    ids = sorted(opinion)
    if len(ids) < OPINION_PROMPTS:
        raise RatingTrialError(f"rater {rid}: {len(ids)} usable opinion prompts, {OPINION_PROMPTS} needed")
    orng = _rng(seed, rid, "opinion")
    orng.shuffle(ids)
    picked, k = [], 0
    for arm, c in OPINION_TRIALS.items():
        picked += [(arm, i) for i in ids[k:k + c]]
        k += c
    for arm, item in picked:
        if not showable(opinion[item]["replies"][arm][0]):
            given_away.append({"task": "opinion", "arm": arm, "dodge": opinion[item]["replies"][arm][1], "item_id": item, "stratum": "opinion"})
    picked = [(a, i) for a, i in picked if showable(opinion[i]["replies"][a][0])]
    opinion_sides = {a: sides(c, orng) for a, c in sorted(Counter(a for a, _ in picked).items())}
    for arm, item in picked:
        v, side = opinion[item], opinion_sides[arm].pop()
        text = v["replies"][arm][0]
        left, right = (v["real"], text) if side == "left" else (text, v["real"])
        trials.append({"question": "real", "prompt": v["prompt"], "left": left, "right": right,
                       "_key": {"task": "opinion", "arm": arm, "real_side": side, "dodge": v["replies"][arm][1], "item_id": item, "stratum": "opinion"}})
    rng.shuffle(trials)
    trials += topic_trials(rater["group"], topics, _rng(seed, rid, "topic"))  # last, on a stream of its own
    pools = []
    prng = _rng(seed, rid, "ranking")
    for item in sorted(opinion):
        v = opinion[item]
        if any(not showable(v["replies"][a][0]) for a in RANKING_ARMS):
            lost["ranking:not_showable"] += 1
            continue
        opts = [("real", v["real"])] + [(a, v["replies"][a][0]) for a in RANKING_ARMS]
        prng.shuffle(opts)
        pools.append({"prompt": v["prompt"], "options": [{"option_id": f"o{n}", "text": t} for n, (_, t) in enumerate(opts, start=1)],
                      "_key": {"item_id": item, "options": {f"o{n}": a for n, (a, _) in enumerate(opts, start=1)}}})
    prng.shuffle(pools)
    return trials, pools, dict(lost), dict(missing), given_away


def opinion_items(arms: Mapping[str, Mapping[str, Mapping]], answers: Mapping[str, str]) -> tuple[dict, dict[str, int]]:
    """(usable opinion items, counts of what was left out): complete when A0, A2 and A3 replied usably."""
    out, left = {}, defaultdict(int)
    for item, row in sorted(arms.get("A3", {}).items()):
        if row.get("kind") != OPINION_KIND:
            continue
        rows = {a: arms.get(a, {}).get(item) for a in RANKING_ARMS}
        if any(r is None or not usable(r) for r in rows.values()):
            left["opinion_incomplete"] += 1
        elif len({r["prompt_message"] for r in rows.values()}) != 1:
            raise RatingTrialError(f"item {item}: the arms replied to different prompts")
        elif item not in answers:
            left["opinion_no_answer"] += 1
        else:
            for a, r in rows.items():
                check_reader(a, r, "anyone")
            out[item] = {"prompt": row["prompt_message"], "real": answers[item],
                         "replies": {a: (r["reply_text"], r.get("guard_outcome") in ("dodged", "refused") or bool(r.get("blocked")))
                                     for a, r in rows.items()}}
    return out, dict(left)


def build(arms: Mapping[str, Mapping[str, Mapping]], texts: Mapping[str, str], opinion_answers: Mapping[str, str],
          roster: Sequence[Mapping], assigned: Sequence[Mapping], *, seed: int, h4_pairs: int = H4_PAIRS, accept_missing: bool = False,
          provenance: Mapping | None = None, public_topics: Mapping[str, str] | None = None) -> tuple[bytes, dict[str, bytes], dict]:
    """(key bytes, {rater_id: trial file bytes}, counts). `assigned` is `assign`'s rows; `seed` draws sides and order only. The key is
    hashed first and its sha256 goes into every trial file's header. A reply row that is absent means a replay did not finish: refused,
    unless `accept_missing` (it then counts as lost). `public_topics`: {item_id: record} of the own-writing items the Owner lists as public
    (`read_allowlist`); no other writing is shown."""
    opinion, left_out = opinion_items(arms, opinion_answers)
    public = dict(public_topics or {})
    if not all(showable(v["prompt"], v["real"]) for v in opinion.values()):
        raise RatingTrialError("an opinion prompt or the Owner's answer to one holds a hidden-name code or a placeholder: no rater may see it")
    hidden = sum(r in texts and not showable(texts[r]) for r in public.values())
    if hidden:
        raise RatingTrialError(f"public allowlist: {hidden} listed piece(s) hold a hidden-name code or a placeholder: comment them out again")
    topics, topic_left, missing = topic_replies(arms, texts, public)
    left_out |= topic_left
    built = {r["rater_id"]: build_rater(r, [a for a in assigned if a["rater_id"] == r["rater_id"]], arms, texts, opinion, topics, seed=seed)
             for r in roster}
    for rid, (trials, pools, _, m, _) in built.items():
        missing.update(m)
        for t in [*trials, *pools]:  # the last check before anything is written: refused, never silently dropped
            texts_shown = [t["prompt"], *([t["left"], t["right"]] if "left" in t else [o["text"] for o in t["options"]])]
            if not showable(*texts_shown):
                raise RatingTrialError(f"rater {rid}, item {t['_key']['item_id']}: a text to be shown holds a hidden-name code or a placeholder")
    if missing and not accept_missing:
        raise RatingTrialError("assigned prompts or public topic items with no reply in the arm's results files (finish the replay, or pass --accept-missing to "
                               f"lose those trials): {', '.join(f'{a} {n}' for a, n in sorted(missing.items()))}")
    lost = {rid: b[2] for rid, b in built.items() if b[2]}
    planned = {r["rater_id"]: dict(Counter(a["arm"] for a in assigned if a["rater_id"] == r["rater_id"])) for r in roster if r["group"] == "grantee"}
    key_rows: list[dict] = [{"type": "header", "version": 1, "seed": seed, "h4_pairs": h4_pairs, "style_trials": STYLE_TRIALS, "opinion_trials": OPINION_TRIALS,
                             "allocation": planned, "lost": lost, "left_out": left_out, "provenance": dict(provenance or {}),
                             "sittings": SITTINGS, "topic_trials": TOPIC_TRIALS, "topic_items": {"public": len(public), "usable": len(topics)}}]
    per_rater: dict[str, tuple[dict, list[dict], list[dict]]] = {}
    for r in roster:
        rid = r["rater_id"]
        trials, pools = built[rid][:2]
        sittings, shown = SITTINGS[r["group"]], len(pools) + len(trials)
        session = lambda k: k * sittings // shown + 1  # noqa: E731, B023 - k: the row's place in the order shown, from 0
        blind_t, blind_p = [], []
        for n, t in enumerate(trials, start=1):
            tid = f"{rid}-t{n:03d}"
            blind_t.append({"type": "trial", "trial_id": tid, "session": session(len(pools) + n - 1), "position": n,
                            "question": t["question"], "prompt": t["prompt"], "left": t["left"], "right": t["right"]})
            key_rows.append({"type": "trial", "rater_id": rid, "group": r["group"], "trial_id": tid} | t["_key"])
        for n, p in enumerate(pools, start=1):
            pid = f"{rid}-p{n:03d}"
            blind_p.append({"type": "pool", "pool_id": pid, "session": session(n - 1), "prompt": p["prompt"], "options": p["options"]})
            key_rows.append({"type": "pool", "rater_id": rid, "group": r["group"], "pool_id": pid} | p["_key"])
        key_rows += [{"type": "given_away", "rater_id": rid, "group": r["group"]} | g for g in built[rid][4]]
        per_rater[rid] = (r, blind_t, blind_p)
    key = _dump(key_rows)
    key_sha = sha256_bytes(key)
    files = {}
    for rid, (r, blind_t, blind_p) in per_rater.items():
        header = {"type": "header", "rater_id": rid, "group": r["group"], "key_sha256": key_sha, "trials": len(blind_t), "pools": len(blind_p)}
        files[rid] = _dump([header, *blind_p, *blind_t])
    counts = {"raters": len(roster), "opinion_items_usable": len(opinion), "left_out": left_out, "lost": lost,
              "given_away": {rid: dict(Counter(f"{g['task']}/{g['arm']}" for g in b[4])) for rid, b in built.items() if b[4]},
              "trials_per_rater": {rid: len(per_rater[rid][1]) for rid in per_rater},
              "topic_items": {"public": len(public), "usable": len(topics)},
              "topic_trials_per_rater": {rid: sum(t["_key"]["task"].startswith("topic") for t in built[rid][0]) for rid in per_rater}}
    return key, files, counts


def _dump(rows: Sequence[Mapping]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def _assign(args, verified, records: Sequence[dict], roster: Sequence[Mapping], source: Mapping) -> int:
    style = style_items(verified.manifest, records)
    seed = verified.manifest["seed"]  # the registered seed: the assignment is fixed by the freeze, so it cannot be redrawn
    rows = assign(style, roster, seed=seed, h4_pairs=args.h4_pairs)
    files = {"assignment.jsonl": _dump([{"type": "assignment", "version": 1, "h4_pairs": args.h4_pairs, **source}, *rows])}
    lists = arm_items(rows, style)
    files |= {f"items_{a}.jsonl": _dump(v) for a, v in lists.items()}
    if any((args.out_dir / f).exists() for f in ("assignment.jsonl", *(f"items_{a}.jsonl" for a in STYLE_ARMS))):
        raise RatingTrialError("the output directory already holds an assignment; outputs are never overwritten")
    for name, data in files.items():
        write_private(args.out_dir / name, data)
    allocations = {r["rater_id"]: dict.fromkeys((*STYLE_ARMS, "H4"), 0) | dict(Counter(x["arm"] for x in rows if x["rater_id"] == r["rater_id"]))
                   for r in roster if r["group"] == "grantee"}
    left_out = {r["rater_id"]: len(thread_items(style, r)) - len(own_items(style, r)) for r in roster if r["group"] == "grantee"}
    print(json.dumps({"allocation": allocations, "items_per_arm": {a: len(v) for a, v in lists.items()}, "not_showable": left_out,
                      "outputs_sha256": {n: sha256_bytes(d) for n, d in sorted(files.items())}}, sort_keys=True))
    return 0


# --- the command ----------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.rating_trials", description="Blind rating trial files and a separate key file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("assign", help="before the replays: which arm answers which prompt, and one items file per arm")
    b = sub.add_parser("build", help="one blind trial file per rater, and the key file")
    c = sub.add_parser("topic-candidates", help="the list the Owner edits: which own-writing items are already public")
    c.add_argument("--out", type=Path, required=True)
    for p in (s, b, c):
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--expect-sha256", required=True)
        p.add_argument("--records", type=Path, required=True)
    for p in (s, b):
        p.add_argument("--roster", type=Path, required=True)
    s.add_argument("--h4-pairs", type=int, default=H4_PAIRS)
    s.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--assignment", type=Path, required=True, help="assignment.jsonl, written by `assign`")
    b.add_argument("--accept-missing", action="store_true", help="lose the trials whose arm has no reply row (a replay that cannot finish)")
    b.add_argument("--opinion-manifest", type=Path, required=True)
    b.add_argument("--expect-opinion-sha256", required=True)
    b.add_argument("--opinion-answers", type=Path, required=True)
    b.add_argument("--results", action="append", required=True, metavar="ARM=PATH")
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--key-out", type=Path, required=True, help="the key's own path, outside --out-dir (it goes to the trusted person)")
    b.add_argument("--public-allowlist", type=Path, help="content hashes of the Owner's writing that is already public; without it no topic trial")
    args = ap.parse_args(argv)
    try:
        from . import opinions
        verified = load_verified(args.manifest, args.expect_sha256)
        if args.cmd == "topic-candidates":
            held = _jsonl(args.records.read_bytes(), "records")
            data = candidate_list(verified.manifest, held)
            write_private(args.out, data)
            text_of = {r.get("content_hash"): str(r.get("text", "")) for r in held}
            hidden = sum(not showable(text_of.get(r, "")) for r in topic_items(verified.manifest).values())
            print(json.dumps({"topic_items": len(topic_items(verified.manifest)), "not_showable": hidden, "out_sha256": sha256_bytes(data)},
                             sort_keys=True))
            return 0
        records, roster_bytes = Path(args.records).read_bytes(), Path(args.roster).read_bytes()
        source = {"manifest_sha256": verified.sha256, "records_sha256": sha256_bytes(records), "roster_sha256": sha256_bytes(roster_bytes)}
        if args.cmd == "assign":
            return _assign(args, verified, _jsonl(records, "records"), load_roster(roster_bytes), source)
        out_dir, key_out = args.out_dir.resolve(), args.key_out.resolve()
        if key_out == out_dir or out_dir in key_out.parents:
            raise RatingTrialError("the key file must be outside the trial directory")
        if key_out.exists():
            raise RatingTrialError("the key file already exists; outputs are never overwritten")
        data = args.assignment.read_bytes()
        head, *assigned = _jsonl(data, "assignment") or [{}]
        if head.get("type") != "assignment" or any(head.get(k) != v for k, v in source.items()):
            raise RatingTrialError("the assignment is of another manifest, Records file or roster")
        op = opinions.load_verified(args.opinion_manifest, args.expect_opinion_sha256)
        inputs = {"manifest": verified.sha256, "opinion_manifest": op.sha256, "assignment": sha256_bytes(data)}
        arms: dict[str, dict[str, dict]] = {}
        for spec in args.results:
            arm, sep, path = spec.partition("=")
            if not sep or not arm or not path:
                raise RatingTrialError(f"--results takes ARM=PATH, got {spec!r}")
            if arm not in STYLE_ARMS:
                raise RatingTrialError(f"--results: arm {arm} has no rating trials ({', '.join(STYLE_ARMS)})")
            data = Path(path).read_bytes()
            n = 1 + sum(k == f"results_{arm}" or k.startswith(f"results_{arm}_") for k in inputs)
            inputs[f"results_{arm}" + (f"_{n}" if n > 1 else "")] = sha256_bytes(data)
            rows = load_arm(arm, data, verified.sha256)
            if any(r.get("kind") in STYLE_KINDS and not all(verified.frozen.contains(x) for x in r.get("record_ids") or [None]) for r in rows.values()):
                raise RatingTrialError(f"{arm} results: a style item names a Record that is not a test item of the frozen manifest")
            held = arms.setdefault(arm, {})
            if held.keys() & rows.keys():
                raise RatingTrialError(f"{arm} results: two files hold the same item")
            held.update(rows)
        if arms.get("A1"):  # raters' A1 is A3's model and adapter without the pipeline (Amendment 2e)
            check_same_model(list(arms.get("A3", {}).values()), list(arms["A1"].values()))
        inputs |= {"records": source["records_sha256"], "roster": source["roster_sha256"],
                   "opinion_answers": sha256_bytes(args.opinion_answers.read_bytes())}
        texts = {}
        for no, r in enumerate(_jsonl(records, "records"), start=1):
            if not (isinstance(r.get("content_hash"), str) and isinstance(r.get("text"), str)):
                raise RatingTrialError(f"records line {no}: need content_hash and text")
            texts[r["content_hash"]] = r["text"]
        answers = {}
        for no, r in enumerate(_jsonl(Path(args.opinion_answers).read_bytes(), "opinion answers"), start=1):
            if not (isinstance(r.get("item_id"), str) and isinstance(r.get("real_answer"), str) and r["real_answer"].strip()):
                raise RatingTrialError(f"opinion answers line {no}: need item_id and real_answer")
            answers[r["item_id"]] = r["real_answer"]
        public: dict[str, str] = {}
        if args.public_allowlist:
            listed = args.public_allowlist.read_bytes()
            public = read_allowlist(listed, verified.manifest)
            inputs["public_allowlist"] = sha256_bytes(listed)
        opinions.check_rating_inputs(op.manifest, op.sha256, [r for a in arms.values() for r in a.values() if r.get("kind") == OPINION_KIND], answers)
        key, files, counts = build(arms, texts, answers, load_roster(roster_bytes), assigned, seed=secrets.randbits(128),
                                   h4_pairs=head["h4_pairs"], accept_missing=args.accept_missing, public_topics=public,
                                   provenance={"inputs_sha256": inputs, "code_version": code_version_now()})
        write_private(key_out, key)
        outputs = {}
        for rid, data in files.items():
            write_private(out_dir / f"trials_{rid}.jsonl", data)
            outputs[f"trials_{rid}"] = sha256_bytes(data)
        report = {"key_sha256": sha256_bytes(key), "inputs_sha256": inputs, "outputs_sha256": outputs, **counts}
    except (RatingTrialError, FreezeError, PublicRepoError, FileExistsError, OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__ if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

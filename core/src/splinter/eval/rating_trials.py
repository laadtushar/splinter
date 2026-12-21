"""The rating trials (H1, H1b, H4, H7, H8 and the ranking subtask): a blind trial file per rater and one separate key file.

  python -m splinter.eval.rating_trials build --manifest m.json --expect-sha256 <sha> --records records.jsonl \
      --roster roster.jsonl --opinion-manifest opinion_manifest.json --expect-opinion-sha256 <sha> \
      --opinion-answers opinion_answers.jsonl --results A0=r_a0.jsonl --results A0=r_opinion_a0.jsonl --results A0o=r_a0o.jsonl \
      --results A1=r_a1.jsonl --results A2=r_a2.jsonl --results A3=r_a3.jsonl --results A3o=r_a3o.jsonl \
      --out-dir trials/ --key-out key/rating_key.jsonl [--h4-pairs 20]

**Inputs.** The verified frozen manifest (`frozen.load_verified`); the freeze builder's Records file (`content_hash`, `text`, `thread`;
the real reply of an item is its Record's text); each arm's replay results files, all of the same frozen manifest (A0, A0o, A1, A2,
A3, A3o; the format `replay run` writes, `arm` on every row; `--results` repeats for an arm, and no item may be in two of its
files); a roster,
one private JSON line per rater: `{rater_id, group: "grantee"|"stranger", threads: [...]}` (a Grantee's conversations, the `thread`
values of their own chat; strangers have none); the opinion manifest and the Owner-written answers `{item_id, real_answer}`, both
from `opinions build`. Opinion prompts are rows with `kind: "opinion"` in results files of A0, A2 and A3 (`replay run
--opinion-manifest`, a file of their own); the build is refused unless every such row and every answer match the verified manifest.

**What it writes.** `trials_<rater_id>.jsonl` per rater: a header (`rater_id`, `group`, `key_sha256`) then, per trial, `{trial_id,
session, position, question, prompt, left, right}`, and per ranking pool `{pool_id, prompt, options: [{option_id, text}]}`. Nothing in it
says an arm, which side is real or which task a prompt is. The arm, the real side, the item, the stratum and the seed are only in the
key (`rating_key.jsonl`, one file for every rater, a path of its own: it goes to the trusted person who holds it until the analysis
script is committed). The key's sha256 is written into every trial file's header, so the ratings side never needs the key and the
scorer refuses a key that does not hash to it. Every output is new (never overwritten), mode 600, and refused inside the public repo.
The printed report holds the sha256 of every input and every output.

**Registered rules implemented.** D5 and Amendments 1, 1b and 1q: a Grantee does 50 A0, 50 A3 and 30 each of A1, A2, A3o and A0o trials
(A0o, Claude with the same bio, is descriptive only); each trial's prompt is a distinct prompt from the Grantee's own conversation
(`thread` in the roster), and a rater never sees one prompt twice (of several items with one prompt, one is drawn at random; style, H4 and opinion trials draw from disjoint prompts).
Arms are assigned to prompts by stratified block randomisation: the prompts are drawn proportionally from the relationship
strata, and the arm labels are laid along the strata in an evenly spread (systematic) order, so each stratum holds each arm
within about one trial of its proportional share; the real reply is on the left in half of each rater x arm block
(exactly, or one apart when the count is odd). Seeded per rater from one random seed that is
drawn at build time, written only in the key file and never printed: with the seed and the results files anyone could rebuild the key.
`style_topic` items are not used (Amendment 1f: reported separately, no trial enters H1 or H4 until the Owner confirms). Strangers get
Owner-written opinion prompts only. Every rater (Grantee and stranger) gets the ranking pool of the 60 opinion prompts: the real answer
and the A0, A2 and A3 replies, shuffled (A3o and A0o are not in it).

**Choices the registration does not fix (flagged "needs registration" in the report to the Owner).**
1. H4 pairs: how many per Grantee. `--h4-pairs`, default 20, drawn from prompts not used by the forced-choice trials; each is an A3 and an
   A2 reply to one prompt of the Grantee's conversation, A3 on the left in half of them. A3 vs A2 raters see no real reply.
2. Opinion forced-choice trials: how many per rater, and whether Grantees do them (H8 compares strangers with Grantees on the same
   prompts, but D4 and D5 give a Grantee only their own conversation). Here every rater does 30 A0 and 30 A3 trials, one per opinion
   prompt (each prompt once), real answer left in half of each arm.
3. The ranking pools and the opinion trials share prompts; a rater who ranked a prompt knows which answer is real. The page should
   show every ranking pool before any opinion trial; the files do not enforce it.
4. Session and order: the trials of a rater are shuffled together and the first half is session 1. The registered Latin square over
   arm order does not apply to interleaved arms.
5. An item is usable when every arm it is needed in has a non-empty, non-paused, non-step-down reply (the grader's `select` rule); a
   style prompt needs all six arms. A Twin dodge or refusal is the arm's reply (intention to treat) and is flagged `dodge` in the key.
6. Opinion prompts are usable when A0, A2 and A3 replied.

A rater with fewer usable prompts than the registered counts needs is refused with `RatingTrialError`, naming the rater and the counts.
No text is printed in any error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..feedback.export import PublicRepoError, code_version_now
from .frozen import FreezeError, load_verified
from .replay import OPINION_ARMS as RANKING_ARMS
from .replay import OPINION_KIND, ReplayInputError, arm_of, load_results
from .testset import KIND as STYLE_KIND
from .testset import STYLE_TOPIC_KIND

STYLE_ARMS = ("A0", "A3", "A1", "A2", "A3o", "A0o")
STYLE_TRIALS = {"A0": 50, "A3": 50, "A1": 30, "A2": 30, "A3o": 30, "A0o": 30}  # D5, Amendments 1 and 1q
H4_PAIRS = 20  # needs registration
OPINION_TRIALS = {"A0": 30, "A3": 30}  # needs registration
OPINION_PROMPTS = 60  # preregistration §3
GROUPS = ("grantee", "stranger")
_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class RatingTrialError(ValueError):
    """An input the builder refuses, or a rater with too few prompts; names ids and counts, never content."""


# --- reading ------------------------------------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonl(data: bytes, what: str) -> list[dict]:
    rows = []
    for no, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            raise RatingTrialError(f"{what} line {no}: not JSON") from None
        if not isinstance(r, dict):
            raise RatingTrialError(f"{what} line {no}: not an object")
        rows.append(r)
    return rows


def load_roster(data: bytes) -> list[dict]:
    out, seen = [], set()
    for no, r in enumerate(_jsonl(data, "roster"), start=1):
        rid, group, threads = r.get("rater_id"), r.get("group"), r.get("threads")
        if not isinstance(rid, str) or not _ID.match(rid) or rid in seen:
            raise RatingTrialError(f"roster line {no}: rater_id missing, repeated or not [A-Za-z0-9_-]")
        if group not in GROUPS:
            raise RatingTrialError(f"roster line {no}: group is not one of {', '.join(GROUPS)}")
        if group == "grantee" and not (isinstance(threads, list) and threads and all(isinstance(t, str) for t in threads)):
            raise RatingTrialError(f"roster line {no}: a grantee needs a non-empty threads list")
        seen.add(rid)
        out.append({"rater_id": rid, "group": group, "threads": sorted(set(threads or []))})
    if not out:
        raise RatingTrialError("the roster is empty")
    return out


def usable(row: Mapping) -> bool:
    """The grader's `select` rule: a reply is shown unless it is empty, a paused turn or a step-down model's."""
    return bool(str(row.get("reply_text", "")).strip()) and row.get("guard_outcome") != "paused" and not row.get("step_down")


def load_arm(label: str, data: bytes, manifest_sha256: str) -> dict[str, dict]:
    """{item_id: row} of one arm's results file; refuses another manifest or another arm's rows."""
    try:
        rows = load_results(data.decode("utf-8").splitlines())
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


def own_items(style: Mapping[str, Mapping], rater: Mapping) -> dict[str, Mapping]:
    """The items of `style` (each with its `thread`) in the rater's own conversations (D4)."""
    threads = set(rater["threads"])
    return {i: v for i, v in style.items() if v["thread"] in threads}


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


def build_rater(rater: Mapping, style: Mapping[str, Mapping], opinion: Mapping[str, Mapping], *, seed: int, h4_pairs: int) -> tuple[list[dict], list[dict]]:
    """(trials, pools) for one rater. `style`: item_id -> {thread, stratum, prompt, real, replies: {arm: (text, dodge)}} of the
    usable style items; `opinion`: item_id -> {prompt, real, replies}. The trial dicts hold the blind fields plus a private `_key`."""
    rid, rng = rater["rater_id"], _rng(seed, rater["rater_id"])
    trials: list[dict] = []
    if rater["group"] == "grantee":
        own = one_per_prompt(own_items(style, rater), _rng(seed, rid, "prompt"))
        need = prompts_needed(h4_pairs)
        if len(own) < need:
            raise RatingTrialError(f"rater {rid}: {len(own)} usable distinct prompts in their own conversation, {need} needed "
                                   f"({', '.join(f'{a} {c}' for a, c in STYLE_TRIALS.items())}, H4 pairs {h4_pairs})")
        by_stratum: dict[str, list[str]] = defaultdict(list)
        for i, v in own.items():
            by_stratum[v["stratum"]].append(i)
        chosen = draw_prompts(by_stratum, need, rng)
        labels = spread({**STYLE_TRIALS, **({"H4": h4_pairs} if h4_pairs else {})}, rng)
        side_of = {a: sides(c, rng) for a, c in {**STYLE_TRIALS, "H4": h4_pairs}.items()}
        for (stratum, item), label in zip(chosen, labels, strict=True):
            v, side = own[item], side_of[label].pop()
            if label == "H4":  # A3 against A2: the key's `a3_side` says where A3 is
                a3, a2 = v["replies"]["A3"][0], v["replies"]["A2"][0]
                left, right = (a3, a2) if side == "left" else (a2, a3)
                key = {"task": "h4", "arm": "A3_vs_A2", "a3_side": side, "dodge": v["replies"]["A3"][1] or v["replies"]["A2"][1]}
                question = "style"
            else:
                text, dodge = v["replies"][label]
                left, right = (v["real"], text) if side == "left" else (text, v["real"])
                key = {"task": "style", "arm": label, "real_side": side, "dodge": dodge}
                question = "real"
            trials.append({"question": question, "prompt": v["prompt"], "left": left, "right": right,
                           "_key": key | {"item_id": item, "stratum": stratum}})
    ids = sorted(opinion)
    if len(ids) < OPINION_PROMPTS:
        raise RatingTrialError(f"rater {rid}: {len(ids)} usable opinion prompts, {OPINION_PROMPTS} needed")
    orng = _rng(seed, rid, "opinion")
    orng.shuffle(ids)
    picked, k = [], 0
    for arm, c in OPINION_TRIALS.items():
        picked += [(arm, i) for i in ids[k:k + c]]
        k += c
    opinion_sides = {a: sides(c, orng) for a, c in OPINION_TRIALS.items()}
    for arm, item in picked:
        v, side = opinion[item], opinion_sides[arm].pop()
        text = v["replies"][arm][0]
        left, right = (v["real"], text) if side == "left" else (text, v["real"])
        trials.append({"question": "real", "prompt": v["prompt"], "left": left, "right": right,
                       "_key": {"task": "opinion", "arm": arm, "real_side": side, "dodge": v["replies"][arm][1], "item_id": item, "stratum": "opinion"}})
    rng.shuffle(trials)
    pools = []
    prng = _rng(seed, rid, "ranking")
    for item in sorted(opinion):
        v = opinion[item]
        opts = [("real", v["real"])] + [(a, v["replies"][a][0]) for a in RANKING_ARMS]
        prng.shuffle(opts)
        pools.append({"prompt": v["prompt"], "options": [{"option_id": f"o{n}", "text": t} for n, (_, t) in enumerate(opts, start=1)],
                      "_key": {"item_id": item, "options": {f"o{n}": a for n, (a, _) in enumerate(opts, start=1)}}})
    prng.shuffle(pools)
    return trials, pools


def usable_items(arms: Mapping[str, Mapping[str, Mapping]], texts: Mapping[str, str], threads: Mapping[str, str],
                 opinion_answers: Mapping[str, str]) -> tuple[dict, dict, dict]:
    """(style items, opinion items, counts of what was left out). Items are complete when every arm they are needed in replied."""
    left = defaultdict(int)

    def replies(item: str, needed: Sequence[str]):
        rows = {a: arms[a].get(item) for a in needed}
        if any(r is None or not usable(r) for r in rows.values()):
            return None
        prompts = {r["prompt_message"] for r in rows.values()}
        if len(prompts) != 1:
            raise RatingTrialError(f"item {item}: the arms replied to different prompts")
        return {a: (r["reply_text"], r.get("guard_outcome") in ("dodged", "refused") or bool(r.get("blocked"))) for a, r in rows.items()}, prompts.pop()

    style, opinion = {}, {}
    ref = arms["A3"]
    for item, row in sorted(ref.items()):
        kind = row.get("kind")
        if kind == STYLE_TOPIC_KIND:
            left["style_topic"] += 1
        elif kind == STYLE_KIND:
            got = replies(item, STYLE_ARMS)
            rec = (row.get("record_ids") or [None])[0]
            if got is None:
                left["style_incomplete"] += 1
            elif rec not in texts or rec not in threads or not threads[rec]:
                left["style_no_record_or_thread"] += 1
            else:
                style[item] = {"thread": threads[rec], "stratum": row.get("relationship") or "unknown", "prompt": got[1], "real": texts[rec], "replies": got[0]}
        elif kind == OPINION_KIND:
            got = replies(item, RANKING_ARMS)
            if got is None:
                left["opinion_incomplete"] += 1
            elif item not in opinion_answers:
                left["opinion_no_answer"] += 1
            else:
                opinion[item] = {"prompt": got[1], "real": opinion_answers[item], "replies": got[0]}
    return style, opinion, dict(left)


def build(arms: Mapping[str, Mapping[str, Mapping]], texts: Mapping[str, str], threads: Mapping[str, str], opinion_answers: Mapping[str, str],
          roster: Sequence[Mapping], *, seed: int, h4_pairs: int = H4_PAIRS, provenance: Mapping | None = None) -> tuple[bytes, dict[str, bytes], dict]:
    """(key bytes, {rater_id: trial file bytes}, counts). The key is hashed first and its sha256 goes into every trial file's header."""
    missing = sorted(set(STYLE_ARMS) - set(arms))
    if missing:
        raise RatingTrialError(f"no results file for arm {', '.join(missing)}")
    style, opinion, left_out = usable_items(arms, texts, threads, opinion_answers)
    built = {r["rater_id"]: build_rater(r, style, opinion, seed=seed, h4_pairs=h4_pairs) for r in roster}
    key_rows: list[dict] = [{"type": "header", "version": 1, "seed": seed, "h4_pairs": h4_pairs, "style_trials": STYLE_TRIALS, "opinion_trials": OPINION_TRIALS,
                             "left_out": left_out, "provenance": dict(provenance or {})}]
    per_rater: dict[str, tuple[dict, list[dict], list[dict]]] = {}
    for r in roster:
        rid = r["rater_id"]
        trials, pools = built[rid]
        blind_t, blind_p = [], []
        for n, t in enumerate(trials, start=1):
            tid = f"{rid}-t{n:03d}"
            blind_t.append({"type": "trial", "trial_id": tid, "session": 1 if n <= (len(trials) + 1) // 2 else 2, "position": n,
                            "question": t["question"], "prompt": t["prompt"], "left": t["left"], "right": t["right"]})
            key_rows.append({"type": "trial", "rater_id": rid, "group": r["group"], "trial_id": tid} | t["_key"])
        for n, p in enumerate(pools, start=1):
            pid = f"{rid}-p{n:03d}"
            blind_p.append({"type": "pool", "pool_id": pid, "prompt": p["prompt"], "options": p["options"]})
            key_rows.append({"type": "pool", "rater_id": rid, "group": r["group"], "pool_id": pid} | p["_key"])
        per_rater[rid] = (r, blind_t, blind_p)
    key = _dump(key_rows)
    key_sha = sha256_bytes(key)
    files = {}
    for rid, (r, blind_t, blind_p) in per_rater.items():
        header = {"type": "header", "rater_id": rid, "group": r["group"], "key_sha256": key_sha, "trials": len(blind_t), "pools": len(blind_p)}
        files[rid] = _dump([header, *blind_p, *blind_t])
    counts = {"raters": len(roster), "style_items_usable": len(style), "opinion_items_usable": len(opinion), "left_out": left_out,
              "trials_per_rater": {rid: len(per_rater[rid][1]) for rid in per_rater}}
    return key, files, counts


def _dump(rows: Sequence[Mapping]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


# --- the command ----------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.rating_trials", description="Blind rating trial files and a separate key file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="one blind trial file per rater, and the key file")
    b.add_argument("--manifest", type=Path, required=True)
    b.add_argument("--expect-sha256", required=True)
    b.add_argument("--records", type=Path, required=True)
    b.add_argument("--roster", type=Path, required=True)
    b.add_argument("--opinion-manifest", type=Path, required=True)
    b.add_argument("--expect-opinion-sha256", required=True)
    b.add_argument("--opinion-answers", type=Path, required=True)
    b.add_argument("--results", action="append", required=True, metavar="ARM=PATH")
    b.add_argument("--h4-pairs", type=int, default=H4_PAIRS)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--key-out", type=Path, required=True, help="the key's own path, outside --out-dir (it goes to the trusted person)")
    args = ap.parse_args(argv)
    try:
        from . import opinions
        from .questions import write_private

        out_dir, key_out = args.out_dir.resolve(), args.key_out.resolve()
        if key_out == out_dir or out_dir in key_out.parents:
            raise RatingTrialError("the key file must be outside the trial directory")
        if key_out.exists():
            raise RatingTrialError("the key file already exists; outputs are never overwritten")
        verified = load_verified(args.manifest, args.expect_sha256)
        op = opinions.load_verified(args.opinion_manifest, args.expect_opinion_sha256)
        inputs = {"manifest": verified.sha256, "opinion_manifest": op.sha256}
        arms: dict[str, dict[str, dict]] = {}
        for spec in args.results:
            arm, sep, path = spec.partition("=")
            if not sep or not arm or not path:
                raise RatingTrialError(f"--results takes ARM=PATH, got {spec!r}")
            data = Path(path).read_bytes()
            n = 1 + sum(k == f"results_{arm}" or k.startswith(f"results_{arm}_") for k in inputs)
            inputs[f"results_{arm}" + (f"_{n}" if n > 1 else "")] = sha256_bytes(data)
            rows = load_arm(arm, data, verified.sha256)
            if any(r.get("kind") == STYLE_KIND and not all(verified.frozen.contains(x) for x in r.get("record_ids") or [None]) for r in rows.values()):
                raise RatingTrialError(f"{arm} results: a style item names a Record that is not a test item of the frozen manifest")
            held = arms.setdefault(arm, {})
            if held.keys() & rows.keys():
                raise RatingTrialError(f"{arm} results: two files hold the same item")
            held.update(rows)
        for name, path in (("records", args.records), ("roster", args.roster), ("opinion_answers", args.opinion_answers)):
            inputs[name] = sha256_bytes(Path(path).read_bytes())
        texts, threads = {}, {}
        for no, r in enumerate(_jsonl(Path(args.records).read_bytes(), "records"), start=1):
            if not (isinstance(r.get("content_hash"), str) and isinstance(r.get("text"), str)):
                raise RatingTrialError(f"records line {no}: need content_hash and text")
            texts[r["content_hash"]], threads[r["content_hash"]] = r["text"], str(r.get("thread") or "")
        answers = {}
        for no, r in enumerate(_jsonl(Path(args.opinion_answers).read_bytes(), "opinion answers"), start=1):
            if not (isinstance(r.get("item_id"), str) and isinstance(r.get("real_answer"), str) and r["real_answer"].strip()):
                raise RatingTrialError(f"opinion answers line {no}: need item_id and real_answer")
            answers[r["item_id"]] = r["real_answer"]
        opinions.check_rating_inputs(op.manifest, op.sha256, [r for a in arms.values() for r in a.values() if r.get("kind") == OPINION_KIND], answers)
        roster = load_roster(Path(args.roster).read_bytes())
        key, files, counts = build(arms, texts, threads, answers, roster, seed=secrets.randbits(128), h4_pairs=args.h4_pairs,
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

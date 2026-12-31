"""W1's training set: the Owner's elicitation package as `sft_chat_jsonl/1` (pre-registration Amendment 1g items 6 and 8, Amendment 1z).

  python -m splinter.voice.elicitation_export --elicited-records elicited.jsonl --expect-elicited-sha256 SHA --elicitation-closed E \\
      --vault elicited_vault.jsonl --exemplar-bank bank.json --exemplar-answers answers.jsonl --heldout-manifest heldout.json \\
      --names names.txt --region IN [--region GB] [--language-pack DIR] [--seed N] --out <new private dir>

Writes `train.jsonl` and `manifest.json` (mode 600, never overwritten, refused inside the public repo) and prints counts and sha256 only.

**Inputs.** The elicited Records' export (`eval.elicitation_arms.load_elicited`: published sha256, Owner-authored elicitation Records dated
at or before E) and the exemplar bank with the Owner's `decision` events (`twin.guidance.ExemplarSet`: a held-out id or scenario refuses the
whole export). Nothing else is read.

**An example** is a question as the Owner was asked it, as one `user` turn, and the Owner's answer as the `assistant` turn; the loss is on
the answer only (`render.py`, the template A3 trains on and every local reply is prompted with).

* interview: the interviewer's question; the typed answer.
* rating: `How well does "<item>" describe you?` or `How much is "<item>" like you?`; `<label> (<n> of <points>)`.
* choice: the prompt and its two options; the chosen option's text.
* exemplar vignette: the decision arms' own message (`twin/templates/decision.txt` or the Owner's language pack's, both option orders, as B3's data); `A. <reason>` or
  `B. <reason>`, the letter alone when no reason was given.

**What these prompts cannot match.** At evaluation W1 is asked through the Twin: a system prompt and retrieved passive Records stand before
the same message. No training example has them: that context is chat text outside W1's registered training input (Amendment 1m).

**Refused** (nothing is written): a Record that is not one of the four body forms or the five instruments, one that is also in the Vault
file, a question that is a held-out scenario, and any text that looks like a credential. **Left out and counted:** an example whose text the
Vault word list flags, or that holds a name of `--names`, an email address, or a phone number or postal address of a `--region` (item 6: an answer that names
a person is that person's Counterpart data).

**Validation** is a tenth of the items (at least one), drawn from `--seed`; both option orders of a vignette stay on one side.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import timezone
from pathlib import Path

from ..eval.elicitation_arms import ArmError, load_elicited, load_events, parse_closed
from ..eval.freeze_input import RecordsError, load_ingested
from ..privacy.detect import Contact, Detector, region_code
from ..privacy.sensitive import classify, looks_like_credential
from ..private_files import PublicRepoError, read_rows, refuse_public_repo, write_private
from ..twin.guidance import ExemplarSet
from ..twin.prompts import BundledPromptTemplates, LanguagePack
from ..twin.seams import PromptTemplates
from ..twin.vignettes import HeldOutSet, VignetteBank, VignetteError, scenario_digest
from .export import FORMAT, MANIFEST_FILE, TRAIN_FILE, ExportError, train_bytes
from .render import TEMPLATE_SHA256, TEMPLATE_VERSION
from .train import ELICITATION_SOURCE

INSTRUMENTS = ("interview", "ipip-neo-120", "pvq-rr", "mfq-2", "everyday-attitudes-v1")
VALIDATION_FRACTION = 0.1
SEED = 20261221
_RATING = {"describes": re.compile(r'Asked how well "(.*)" describes me, I answered: (.*) \((\d+) of (\d+)\)\.', re.DOTALL),
           "like": re.compile(r'Asked how much "(.*)" is like me, I answered: (.*) \((\d+) of (\d+)\)\.', re.DOTALL)}
_ASKS = {"describes": 'How well does "{p}" describe you?', "like": 'How much is "{p}" like you?'}
_CHOICE = re.compile(r'Asked "(.*)", between "(.*)" and "(.*)", I chose: "(.*)"\.', re.DOTALL)
_INTERVIEW = re.compile(r'Asked "(.*?)", I answered:\n(.+)', re.DOTALL)


def question_and_answer(body: str) -> tuple[str, str, str, str] | None:
    """(kind, question, answer, the item's own prompt) of an elicited Record's body (`ingestion.parsers.elicitation.body_of`), or None."""
    for frame, pattern in _RATING.items():
        if m := pattern.fullmatch(body):
            p, a, n, k = m.groups()
            return "rating", _ASKS[frame].format(p=p), f"{a} ({n} of {k})", p
    if m := _CHOICE.fullmatch(body):
        p, a, b, chosen = m.groups()
        return ("choice", f"{p}\n\nOption: {a}\nOption: {b}", chosen, p) if chosen in (a, b) else None
    if m := _INTERVIEW.fullmatch(body):
        return "interview", m.group(1), m.group(2), m.group(1)
    return None


def load_names(path: Path) -> list[str]:
    names = [n.strip() for n in Path(path).read_text(encoding="utf-8").splitlines() if n.strip()]
    if not names:
        raise ExportError("--names is empty: list the people the Owner may have named, one per line")
    return names


def build(records: Sequence[dict], vault_ids: frozenset[str], exemplars: ExemplarSet, heldout: HeldOutSet, names: Sequence[str],
          *, regions: Sequence[str], seed: int = SEED, templates: PromptTemplates | None = None) -> tuple[list[dict], Counter, Counter]:
    """(examples with their split, counts by kind, counts left out by reason). ExportError on anything that refuses the whole export."""
    from ..eval.decision_runner import TEMPLATE_NAME, HeldOutItem, render_decision

    templates = templates or BundledPromptTemplates()
    detector = Detector([Contact(n) for n in names], phone_regions=tuple(regions))
    left: Counter = Counter()
    groups: list[tuple[str, str, list[tuple[str, str, str, str]]]] = []  # (item, kind, [(id, date, user, assistant)])

    def keep(text: str, checked_for_names: str) -> bool:
        if looks_like_credential(text, templates.words):
            raise ExportError("an answer looks like it holds a credential: nothing written")
        if classify(checked_for_names, templates.words):
            left["vault_word_list"] += 1
        elif detector.find(checked_for_names):
            left["names_a_person_or_contact_detail"] += 1
        else:
            return True
        return False

    for n, r in enumerate(records, start=1):
        rid, parsed = r["content_hash"], question_and_answer(r["text"])
        if r["thread"] not in INSTRUMENTS or parsed is None:
            raise ExportError(f"elicited Records line {n}: not an answer of the elicitation package")
        if rid in vault_ids:
            raise ExportError(f"elicited Records line {n}: also in the Vault file")
        kind, question, answer, prompt = parsed
        if scenario_digest(prompt) in heldout.digests:
            raise ExportError(f"elicited Records line {n}: its question is a held-out vignette")
        if keep(r["text"], r["text"]):
            groups.append((rid, kind, [(rid, r["event_date"], question, answer)]))
    template = templates.get("owner", TEMPLATE_NAME).text
    for e in exemplars.items:
        if not keep(f"{e.scenario} {e.chosen} {e.rejected} {e.reason}", e.reason):
            continue
        rows = []
        for letter, options in (("A", {"a": e.chosen, "b": e.rejected}), ("B", {"a": e.rejected, "b": e.chosen})):
            reply = f"{letter}. {e.reason}" if e.reason else f"{letter}."
            rows.append((f"{e.id}:{letter}", e.ts.astimezone(timezone.utc).isoformat(),
                         render_decision(template, HeldOutItem(e.id, e.scenario, options)), reply))
        groups.append((f"vignette:{e.id}", "exemplar", rows))
    if len(groups) < 2:
        raise ExportError(f"{len(groups)} item(s) can be trained on: too few for a training and a validation split")
    groups.sort(key=lambda g: g[0])
    held = set(random.Random(seed).sample([g[0] for g in groups], max(1, round(VALIDATION_FRACTION * len(groups)))))
    examples = [{"id": i, "context_ids": [], "date": date, "split": "validation" if item in held else "train", "loss_turns": [1],
                 "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
                for item, _, rows in groups for i, date, q, a in rows]
    return examples, Counter(kind for _, kind, _ in groups), left


def build_manifest(examples: Sequence[dict], kinds: Counter, left: Counter, *, elicited_sha256: str, exemplar_sha256: str,
                   closed: str, seed: int, language_pack_sha256: str | None = None) -> dict:
    data_sha = hashlib.sha256(train_bytes(examples)).hexdigest()
    return {"format": FORMAT, "source": ELICITATION_SOURCE, "data_version": f"w1-{data_sha[:12]}", "n_examples": len(examples),
            "examples_sha256": data_sha, "elicited_records_sha256": elicited_sha256, "exemplar_set_sha256": exemplar_sha256,
            "cutoff_T": closed, "frozen_manifest_sha256": None, "pseudonyms": [], "template": TEMPLATE_VERSION,
            "template_sha256": TEMPLATE_SHA256, "items_by_kind": dict(sorted(kinds.items())), "left_out": dict(sorted(left.items())),
            "validation": {"fraction": VALIDATION_FRACTION, "seed": seed, "n_train": sum(e["split"] == "train" for e in examples),
                           "n_validation": sum(e["split"] == "validation" for e in examples)}
            } | ({"language_pack_sha256": language_pack_sha256} if language_pack_sha256 else {})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m splinter.voice.elicitation_export", description="W1's training set from the elicitation package")
    ap.add_argument("--elicited-records", type=Path, required=True)
    ap.add_argument("--expect-elicited-sha256", required=True)
    ap.add_argument("--elicitation-closed", required=True, help="E, ISO 8601 with a zone")
    ap.add_argument("--vault", type=Path, required=True, help="the Vault file the same ingestion wrote (--vault-out)")
    ap.add_argument("--exemplar-bank", type=Path, required=True)
    ap.add_argument("--exemplar-answers", type=Path, required=True)
    ap.add_argument("--heldout-manifest", type=Path, required=True)
    ap.add_argument("--names", type=Path, required=True, help="the people the Owner may have named, one per line (private)")
    ap.add_argument("--region", action="append", required=True, dest="regions", type=region_code, metavar="CC",
                    help="ISO country code whose local phone numbers and street addresses count, as in the import; repeatable")
    ap.add_argument("--language-pack", type=Path, metavar="DIR", help="the language pack the Owner's config names; without it the shipped English and "
                    "romanised Hindi word lists and decision prompt are used")
    ap.add_argument("--seed", type=int, default=SEED, help="draws the validation tenth")
    ap.add_argument("--out", type=Path, required=True, help="a new directory, outside the public repo")
    a = ap.parse_args(argv)
    try:
        refuse_public_repo(a.out)
        if a.out.exists():
            raise ExportError("the output directory exists: choose a new one (nothing is overwritten)")
        closed = parse_closed(a.elicitation_closed)
        elicited = load_elicited(a.elicited_records, a.expect_elicited_sha256, closed)
        vault = frozenset(r["content_hash"] for _, r in read_rows(a.vault, "--vault", ExportError))
        heldout = HeldOutSet.load(a.heldout_manifest)
        exemplars = ExemplarSet.build(VignetteBank.load(a.exemplar_bank), load_events(a.exemplar_answers), heldout=heldout)
        templates = LanguagePack(a.language_pack) if a.language_pack else BundledPromptTemplates()
        examples, kinds, left = build(elicited.rows, vault, exemplars, heldout, load_names(a.names), regions=a.regions, seed=a.seed, templates=templates)
        manifest = build_manifest(examples, kinds, left, elicited_sha256=elicited.sha256, exemplar_sha256=exemplars.sha256,
                                  closed=closed.isoformat(), seed=a.seed, language_pack_sha256=templates.pack_sha256)
        write_private(a.out / TRAIN_FILE, train_bytes(examples))
        write_private(a.out / MANIFEST_FILE, (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    except (ArmError, ExportError, RecordsError, VignetteError, PublicRepoError, OSError, ValueError, KeyError) as e:
        print(f"error: {e}" if not isinstance(e, KeyError) else "error: a Vault file line has no content_hash", file=sys.stderr)
        return 2
    print(json.dumps({k: manifest[k] for k in ("data_version", "n_examples", "examples_sha256", "items_by_kind", "left_out", "validation")},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

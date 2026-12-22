"""Arms A0 and A0o (preregistration Amendment 1q): the same few facts as a prompt, with no retrieval, no brief and no style.

  python -m splinter.eval.arm_a0 build-bio --brief $PRIV/self_model_brief.txt --expect-brief-sha256 $BRIEF_SHA --max-cost-usd 1 \
      --out $PRIV/bio.txt [--max-draws 5] [--names-denylist names.txt]
  python -m splinter.eval.arm_a0 verify-bio --bio $PRIV/bio.txt --expect-sha256 $BIO_SHA
  python -m splinter.eval.replay run --arm A0  --generator local --base-model DIR [--decoding JSON] --bio $PRIV/bio.txt \
      --expect-bio-sha256 $BIO_SHA --manifest ... --items style_items.jsonl --owner-id <uuid> --claims-json c.json --out a0.jsonl
  python -m splinter.eval.replay run --arm A0o --bio $PRIV/bio.txt --expect-bio-sha256 $BIO_SHA --manifest ... (same items) --out a0o.jsonl

**The bio.** Claude writes it once from the sealed Self-model brief (`twin.brief.load_brief`: the file must hash to the published
sha256, mode 600) with one fixed instruction (`BUILD_SYSTEM`, `BUILD_TEMPLATE`, hashed into `BUILD_PROMPT_SHA256`): at most
`BIO_MAX_WORDS` (120) words, facts stated in the brief only. The same request is sent each draw; there is no edit and no draw for
quality. A draw fails, and is drawn again, only when it breaks a limit: it is empty, over the word limit, holds a Pseudonym, an email,
a link or a phone number, a name from the optional denylist, or a name the brief does not hold (a capitalised word that does not start
a sentence and is not a word of the brief). Every draw is counted and its outcome kept in the meta file (`draw_outcomes`); after
`MAX_DRAWS` (5) failed draws the build fails and writes nothing, as it does when a call fails or the spend cap would be passed (the
worst case of the next call, as `self_model_brief` counts it). The bio goes to `--out` (mode 600, refused inside the public repo, never
overwritten) and its sha256 is the seal, `BIO_SHA`; beside it `<out>.meta.json` holds the hashes of the bio, the brief, the build
prompt and the replay instruction, the model, the cutoff T (the brief's), the draw count, the words, the spend and the code version,
no text. The Owner accepts or rejects the bio whole, as with the brief (freeze-day runbook, step 11b).

**The prompt** (`system_text`, `messages`): one system block, `INSTRUCTION`, the As-of date and the bio; then one user message that holds the
message to answer, as it is. Nothing else: no evidence, brief, style example, persona template or claim check. `INSTRUCTION_SHA256` is
the instruction's sha256, and the bytes are the same for A0 and A0o; every row records it and `bio_sha256`. The bio has the brief's
cutoff T: an item As-of before T is refused (`check_items` stops the run before any reply; `replay` refuses it again).

**The arms.** A0: the untrained base model through `voice.generate.LocalGenerator` (no adapter; it must be built without one) on
`--generator local`. A0o: the Twin's own Claude generator, the model the Owner's budget picks this turn. `A0ReplayBackend` is
`arm_a1.PersonaReplayBackend` with this prompt: one generation call, the same name swap and last Pseudonym check, one `twin_turn`
written as an eval replay (style pool `ARM_A0_POOL`), the same budget and step-down stop, the same row fields. A0's rows add the
`generator` block (adapter sha256 null, base model revision, seed, decoding, prompt template sha256), as A2's do. Claude's reply is
asked for through the Twin's reply schema, which the API enforces; the system text does not mention it, so both arms see the same text.

**Decisions (H5b).** `eval.decision_runner run --arm A0` puts the held-out vignettes to the same model and bio. The system block is
`system_text` with `DECISION_INSTRUCTION` in place of the chat-reply `INSTRUCTION`; the user message is the decision template every arm gets.

Standard library only apart from the Anthropic client, which is imported only for a real build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..feedback.export import PublicRepoError, code_version_now, refuse_public_repo
from ..privacy.pseudonyms import PSEUDONYM
from ..twin.brief import FORMAT, BriefError, SelfModelBrief, is_sha256, load_brief, meta_path, t_instant, text_sha256
from ..twin.errors import UpstreamError
from ..twin.leak import contains_pseudonym
from ..twin.pricing import PRICES_USD_PER_MTOK, Usage, cost_usd
from ..twin.structured import create_structured, json_format
from .arm_a1 import PersonaReplayBackend
from .questions import MODEL, CostCapReached, holds_name, load_names, write_private
from .replay import ARM_A0, ARM_A0O, ReplayInputError, ReplayItem
from .self_model_brief import _CONTACT, worst_case

BIO_MAX_WORDS = 120
MAX_DRAWS = 5
BUILD_MAX_TOKENS = 2048  # headroom for adaptive thinking, which counts toward the cap
BUILD_EFFORT = "low"
ARM_A0_POOL = "arm_a0:none"  # the style pool id of an A0 or A0o turn: no pool, no examples (twin_turn needs one)

INSTRUCTION = (
    "You write replies for one person, who is described below. You are given a message that someone sent them. Write the reply "
    "they would send: in the first person, as a short chat message, in their own voice and language. You know only what the "
    "description and the message tell you, and nothing that happened after the As-of date. If the reply would need a fact about "
    "their life that you were not told, say you are not sure instead of making one up. Write the reply itself and nothing else."
)
INSTRUCTION_SHA256 = text_sha256(INSTRUCTION)

# H5b: A0 on the held-out vignettes (`eval.decision_runner`), where the chat-reply instruction does not fit.
DECISION_INSTRUCTION = (
    "You answer for one person, who is described below. You are given a situation with two options. Answer as they would choose, "
    "in the first person. You know only what the description and the message tell you, and nothing that happened after the As-of date."
)
DECISION_INSTRUCTION_SHA256 = text_sha256(DECISION_INSTRUCTION)

BUILD_SYSTEM = (
    "You write a short bio of one person, for an assistant that must reply as them. You are given a longer description of their "
    "dispositions; it is all you know. Never add anything it does not say."
)
BUILD_TEMPLATE = (
    "Here is the description of the person:\n\n<brief>\n{brief}\n</brief>\n\n"
    "Write their bio: at most {words} words, in the third person (\"they\"), plain prose. State only facts the description states. "
    "Name no person, place, company or date, give no number and quote nothing. If the description says too little to write a bio, "
    "return an empty bio.\nAnswer with the JSON object only."
)
BUILD_SCHEMA = {"type": "object", "properties": {"bio": {"type": "string"}}, "required": ["bio"], "additionalProperties": False}
BUILD_PARAMS = {"max_tokens": BUILD_MAX_TOKENS, "output_config": {**json_format(BUILD_SCHEMA), "effort": BUILD_EFFORT}}
BUILD_PROMPT_SHA256 = hashlib.sha256(json.dumps(
    {"system": BUILD_SYSTEM, "template": BUILD_TEMPLATE, "params": BUILD_PARAMS, "max_words": BIO_MAX_WORDS, "max_draws": MAX_DRAWS},
    sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
_WORD = re.compile(r"[^\W\d_][\w'’-]*")


class BioError(BriefError, ReplayInputError):
    """A bio that cannot be used or built: unsealed, altered, unreadable, malformed, or an item it may not answer. Never carries text."""


# --- the bio ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Bio(SelfModelBrief):
    """The sealed bio: `text`, its `sha256`, the cutoff `t` (the brief's) and the `brief_sha256` it was written from."""

    brief_sha256: str = ""


def load_bio(path: str | os.PathLike, expect_sha256: str) -> Bio:
    """The sealed bio at `path`, which must hash to `expect_sha256` (the freeze addendum's). Refused when the file or its meta file is
    missing or readable by anyone but its owner, the hash differs, the meta file disagrees, or the meta file was written for another
    replay instruction (the bytes of `INSTRUCTION` are part of the registration)."""
    path = Path(path)
    if not is_sha256(expect_sha256):
        raise BioError("the published bio sha256 (64 lower-case hex characters, from the freeze addendum) is required")
    try:
        if os.name == "posix" and stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise BioError("the bio file is readable by others: it must be mode 600")
        text = path.read_text(encoding="utf-8")
        meta = json.loads(meta_path(path).read_text(encoding="utf-8"))
    except BioError:
        raise
    except (OSError, ValueError) as e:
        raise BioError(f"the bio or its meta file cannot be read ({type(e).__name__})") from None
    got = text_sha256(text)
    if got != expect_sha256:
        raise BioError("the bio does not hash to the published sha256: it was changed, or is another bio")
    if not isinstance(meta, Mapping) or meta.get("format") != FORMAT or meta.get("bio_sha256") != got or not is_sha256(meta.get("brief_sha256")):
        raise BioError("the bio's meta file does not describe this text")
    if meta.get("instruction_sha256") != INSTRUCTION_SHA256:
        raise BioError("the bio was sealed for another replay instruction than this code's")
    try:
        t_instant(meta.get("t"))  # a malformed cutoff is refused here, not at the first turn
    except BriefError:
        raise BioError("the bio's meta file holds no valid cutoff") from None
    if not text.strip():
        raise BioError("the bio is empty")
    return Bio(text, got, meta["t"], meta["brief_sha256"])


def check_items(items: Sequence[ReplayItem], bio: Bio) -> None:
    """Refuse the run, naming ids only, if any item is As-of before the bio's cutoff T (it would be answered from text written after it)."""
    early = sorted(i.item_id for i in items if not bio.applies_to(i.as_of))
    if early:
        raise BioError(f"{len(early)} item(s) are As-of before the bio's cutoff T = {bio.t}: {early[:3]}")


# --- the prompt ---------------------------------------------------------------------------------------------------

def system_text(bio: Bio, as_of: datetime, instruction: str = INSTRUCTION) -> str:
    """The one system block's text: the instruction, the As-of date and the bio. The same bytes for A0 and A0o."""
    return f"{instruction}\n\nAs-of date: {as_of:%Y-%m-%d}\n\nDescription:\n{bio.text}"


def prompt(bio: Bio, item: ReplayItem) -> tuple[list[dict], list[dict]]:
    """(system blocks, messages) of one item: one system block, one user message holding the message to answer, unchanged."""
    return [{"type": "text", "text": system_text(bio, item.as_of)}], [{"role": "user", "content": item.prompt_message}]


class A0ReplayBackend(PersonaReplayBackend):
    """`replay.ReplayBackend` for A0 (a `LocalGenerator` with no adapter) or A0o (the Claude generator) over an Owner's `AskService`:
    `PersonaReplayBackend.replay` with the bio prompt."""

    pool = ARM_A0_POOL

    def __init__(self, ask_service, caller, bio: Bio, *, arm: str):
        super().__init__(ask_service, caller)
        local = hasattr(ask_service.generator, "provenance")
        if arm not in (ARM_A0, ARM_A0O) or (arm == ARM_A0) != local:
            raise ValueError(f"arm {arm} needs {'a local generator' if arm == ARM_A0 else 'the Claude generator'}")
        if arm == ARM_A0 and getattr(ask_service.generator, "adapter_sha256", None) is not None:
            raise ValueError("arm A0 is the untrained base model: it takes no adapter")
        self.arm, self.bio, self.local = arm, bio, local
        self.fixed_fields = {"bio_sha256": bio.sha256, "instruction_sha256": INSTRUCTION_SHA256}  # on every row; `replay_all` checks a resumed file

    @property
    def batch_size(self) -> int:
        return self.ask.generator.batch_size if self.local else 1

    def ordered_batch(self, n: int):
        return self.ask.generator.ordered_batch(n)

    def provenance(self) -> dict | None:
        """The local generator's recorded parameters (A0), None for Claude (A0o)."""
        return self.ask.generator.provenance() if self.local else None

    def prompt(self, item: ReplayItem):
        if not self.bio.applies_to(item.as_of):
            raise BioError(f"item {item.item_id} is As-of before the bio's cutoff T = {self.bio.t}")
        system, messages = prompt(self.bio, item)
        return SimpleNamespace(sha256=INSTRUCTION_SHA256), system, messages, None

    def turn_params(self, gen, used_brief) -> dict:
        return dict(gen.params) | {"bio_sha256": self.bio.sha256}

    def extra_fields(self) -> dict[str, Any]:
        gen = self.provenance()
        return {"generator": gen} if gen is not None else {}


# --- building -----------------------------------------------------------------------------------------------------

@dataclass
class Drawn:
    text: str = ""
    outcomes: list[str] = field(default_factory=list)  # one per draw, in order: "ok" or the limit the draw broke
    usage: Usage = field(default_factory=Usage)
    spent_usd: float = 0.0


def foreign_names(bio: str, brief: str) -> list[str]:
    """Capitalised words of `bio` that neither start a sentence, heading or list item nor occur (in any case) in `brief`."""
    known = {w.casefold() for w in _WORD.findall(brief)}
    out = []
    for m in _WORD.finditer(bio):
        w = m.group(0)
        before = bio[:m.start()].rstrip(" \t")
        starts = not before or before[-1] in ".!?:\n-*#\"“("
        if w[0].isupper() and not starts and w != "I" and not w.startswith(("I'", "I’")) and w.casefold() not in known:
            out.append(w)
    return out


def check_bio(text: str, brief: str, names: Sequence[str] = ()) -> str | None:
    """Which limit this draw breaks (None when it breaks none)."""
    if not text.strip():
        return "empty"
    if len(text.split()) > BIO_MAX_WORDS:
        return "over_limit"
    if PSEUDONYM.search(text) or contains_pseudonym(text):
        return "pseudonym"
    if _CONTACT.search(text):
        return "contact"
    if names and holds_name(text, names):
        return "denylisted"
    if foreign_names(text, brief):
        return "name_not_in_brief"
    return None


def draw_bio(client: Any, brief: SelfModelBrief, *, max_cost_usd: float, model: str = MODEL, max_draws: int = MAX_DRAWS,
             names: Sequence[str] = ()) -> Drawn:
    """Draw the bio: the same request each time, again only after a draw that breaks a limit, at most `max_draws` draws. Raises
    `BioError` when every draw failed or a call failed, `CostCapReached` before a call that could take spend past `max_cost_usd`."""
    if model not in PRICES_USD_PER_MTOK:
        raise BioError(f"no price for model {model}: its spend cannot be capped")
    if not (isinstance(max_cost_usd, (int, float)) and max_cost_usd > 0) or not (isinstance(max_draws, int) and 1 <= max_draws <= MAX_DRAWS):
        raise BioError(f"--max-cost-usd must be positive and --max-draws from 1 to {MAX_DRAWS}")
    prompt_text = BUILD_TEMPLATE.format(brief=brief.text, words=BIO_MAX_WORDS)
    done = Drawn()
    for _ in range(max_draws):
        if done.spent_usd + worst_case(BUILD_SYSTEM, prompt_text, BUILD_MAX_TOKENS, model) > max_cost_usd:
            raise CostCapReached(f"spent ${done.spent_usd:.4f} of ${max_cost_usd:.2f}; the next draw could pass the cap: stopped "
                                 f"before it ({len(done.outcomes)} draws made, nothing written)")
        try:
            obj, usage = create_structured(client, model=model, system=BUILD_SYSTEM, messages=[{"role": "user", "content": prompt_text}],
                                           params=BUILD_PARAMS, what="bio")
        except UpstreamError as e:
            raise BioError(str(e)) from None
        done.usage = Usage(done.usage.input_tokens + usage.input_tokens, done.usage.cache_read_tokens + usage.cache_read_tokens,
                           done.usage.cache_creation_tokens + usage.cache_creation_tokens, done.usage.output_tokens + usage.output_tokens)
        done.spent_usd = round(done.spent_usd + cost_usd(model, usage), 8)
        text = obj.get("bio")
        why = "malformed" if not isinstance(text, str) else check_bio(text, brief.text, names)
        done.outcomes.append(why or "ok")
        if why is None:
            done.text = text.strip()
            return done
    raise BioError(f"all {len(done.outcomes)} draws broke a limit ({', '.join(done.outcomes)}): no bio, nothing written")


def seal(out: Path, drawn: Drawn, brief: SelfModelBrief, *, model: str, max_cost_usd: float, now: datetime | None = None,
         code_version: str | None = None) -> dict:
    """Write the bio (`out`, mode 600) and its meta file; return the meta, whose `bio_sha256` is the seal."""
    now = now or datetime.now(timezone.utc)
    meta = {"format": FORMAT, "bio_sha256": text_sha256(drawn.text), "brief_sha256": brief.sha256, "t": brief.t,
            "instruction_sha256": INSTRUCTION_SHA256, "build_prompt_sha256": BUILD_PROMPT_SHA256, "model": model,
            "built_on": f"{now:%Y-%m-%d}", "code_version": code_version or code_version_now(), "words": len(drawn.text.split()),
            "max_words": BIO_MAX_WORDS, "draws": len(drawn.outcomes), "draw_outcomes": drawn.outcomes, "max_draws": MAX_DRAWS,
            "usage": {"input_tokens": drawn.usage.input_tokens, "output_tokens": drawn.usage.output_tokens},
            "cost_usd": drawn.spent_usd, "max_cost_usd": max_cost_usd}
    write_private(out, drawn.text.encode("utf-8"))
    write_private(meta_path(out), (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return meta


# --- CLI ----------------------------------------------------------------------------------------------------------

def _client():
    import anthropic  # the `serve` extra; imported only for a real run

    return anthropic.Anthropic()


def main(argv: Sequence[str] | None = None, *, client: Any = None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.arm_a0", description="Build and verify the sealed bio of arms A0 and A0o (Amendment 1q).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-bio", help="draw the bio from the sealed brief (costs money; capped)")
    b.add_argument("--brief", type=Path, required=True, help="the sealed Self-model brief (`self_model_brief build`)")
    b.add_argument("--expect-brief-sha256", required=True, help="BRIEF_SHA from the freeze addendum")
    b.add_argument("--max-cost-usd", type=float, required=True, help="total spend cap; fails closed, writes nothing past it")
    b.add_argument("--max-draws", type=int, default=MAX_DRAWS, help=f"at most this many draws, 1 to {MAX_DRAWS} (default {MAX_DRAWS})")
    b.add_argument("--names-denylist", type=Path, help="private file of real names; a draw holding one is drawn again")
    b.add_argument("--out", type=Path, required=True, help="the bio's text, outside the public repo, mode 600, never overwritten")
    v = sub.add_parser("verify-bio", help="check that a bio hashes to the published sha256 and print its meta (no text)")
    v.add_argument("--bio", type=Path, required=True)
    v.add_argument("--expect-sha256", required=True, help="BIO_SHA from the freeze addendum")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "verify-bio":
            bio = load_bio(args.bio, args.expect_sha256)
            meta = json.loads(meta_path(args.bio).read_text(encoding="utf-8"))
            print(json.dumps({"bio_sha256": bio.sha256, "brief_sha256": bio.brief_sha256, "t": bio.t, "words": len(bio.text.split()),
                              "instruction_sha256": INSTRUCTION_SHA256, "draws": meta.get("draws"), "model": meta.get("model")}, sort_keys=True))
            return 0
        refuse_public_repo(args.out.parent)  # before the brief is read
        if args.out.exists() or meta_path(args.out).exists():
            raise FileExistsError(f"{args.out} (or its meta file) exists: the bio is never overwritten")
        brief = load_brief(args.brief, args.expect_brief_sha256)
        try:
            drawn = draw_bio(client if client is not None else _client(), brief, max_cost_usd=args.max_cost_usd, max_draws=args.max_draws,
                             names=load_names(args.names_denylist))
        except CostCapReached as e:
            print(f"error: cost cap: {e}", file=sys.stderr)
            return 3
        meta = seal(args.out, drawn, brief, model=MODEL, max_cost_usd=args.max_cost_usd, now=now)
    except (BriefError, PublicRepoError, FileExistsError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"bio_sha256": meta["bio_sha256"], "brief_sha256": meta["brief_sha256"], "t": meta["t"], "words": meta["words"],
                      "draws": meta["draws"], "draw_outcomes": meta["draw_outcomes"], "instruction_sha256": INSTRUCTION_SHA256,
                      "cost_usd": meta["cost_usd"], "max_cost_usd": args.max_cost_usd, "model": MODEL, "out": str(args.out),
                      "meta": str(meta_path(args.out))}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

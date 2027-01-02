"""Prompt templates and the rendering of one turn (spec §3.1 `PromptTemplates`, §6 step 7).

The system prompt is the stable prefix: identical across turns of an Owner, so it carries the
cache breakpoint. Everything that changes per turn (the As-of date, the evidence, the conversation
so far, the question) comes after it, in the messages. `template_sha` is the sha256 of the template
text and is stored on every twin_turn.

The shipped texts and word lists are English and romanised Hindi. An Owner who writes something else gets a
language pack: a private folder that replaces them behind the same `PromptTemplates` interface
(`LanguagePack`, named by `[prompts] pack` in the Owner's config; docs/REPLICATE.md says how to write one).
`OwnerConfig.prompt_sha256` is the sha256 of that pack and is checked against it; without a pack it is
not checked against the bundled text, which no private config has been written for.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from pathlib import Path

from ..privacy.sensitive import SHIPPED, WordLists
from ..store.retrieval import Line, RetrievedUnit
from .config import OwnerConfig, OwnerConfigError
from .seams import PromptTemplate


ANSWER_FORMAT = "\n\nAnswer format:"  # where the persona template's last part starts: the JSON contract `ClaudeGenerator` parses
_TEMPLATES = resources.files("splinter.twin").joinpath("templates")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class BundledPromptTemplates:
    """`PromptTemplates` over the files shipped in `splinter/twin/templates`, with the word lists shipped beside them."""

    words: WordLists = SHIPPED
    pack_sha256: str | None = None

    def get(self, owner_id: str, name: str) -> PromptTemplate:
        text = _TEMPLATES.joinpath(f"{name}.txt").read_text(encoding="utf-8")
        return PromptTemplate(name, text, _sha256(text))


PACK_FILE = "pack.toml"
_MARKS = re.compile(r"\{[a-z_]+\}|\[\[/?[a-z]+\]\]")  # what the code fills in or cuts out of a template
_MUST_SAY = {"system.txt": (ANSWER_FORMAT, "reply_text", "factual_claims", "commitments")}  # the contract `ClaudeGenerator` parses


def _pack_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise OwnerConfigError(f"language pack {path.parent}: no {path.name}") from None
    except (OSError, UnicodeDecodeError) as e:
        raise OwnerConfigError(f"language pack {path.parent}: cannot read {path.name} as UTF-8 text ({type(e).__name__})") from None


class LanguagePack(BundledPromptTemplates):
    """One person's language, as a folder or a zip file of its files (one file is what a deployed service can mount): `<name>.txt` replaces the shipped template of that name and `pack.toml` states the language and
    the word lists (`WordLists.of_pack`). A template the folder leaves out is the shipped one.

    The files are read once, here, so the text sent and the sha256 recorded for it cannot part. What would otherwise fall back or break
    unnoticed is refused with an `OwnerConfigError`: missing word lists, a file name that replaces nothing, a text without the marks the code
    fills in, and a pack whose sha256 is not `expect_sha256` (`pack_sha256`: over every file's own sha256 and name, sorted by name)."""

    def __init__(self, folder: str | Path, expect_sha256: str | None = None):
        folder = Path(folder)
        if folder.is_file():
            try:
                folder = zipfile.Path(folder)
            except (OSError, zipfile.BadZipFile) as e:
                raise OwnerConfigError(f"language pack {folder}: neither a folder nor a zip file ({type(e).__name__})") from None
        files = {PACK_FILE: _pack_text(folder / PACK_FILE)}
        files |= {p.name: _pack_text(p) for p in folder.iterdir() if p.suffix.lower() == ".txt" and not p.name.startswith(".")}
        try:
            stated = tomllib.loads(files[PACK_FILE])
        except tomllib.TOMLDecodeError as e:
            raise OwnerConfigError(f"language pack {folder}: {PACK_FILE} is not valid TOML: {e}") from None
        problems = [f"{PACK_FILE}: unknown setting {k!r} (known: language, add, replace)" for k in stated if k not in ("language", "add", "replace")]
        self.language, add, replace = stated.get("language"), stated.get("add", {}), stated.get("replace", {})
        if not isinstance(self.language, str) or not re.fullmatch(r"[A-Za-z]{2,8}(-[A-Za-z0-9]{1,8})*", self.language):
            problems.append(f'{PACK_FILE}: language must be a language tag, such as "es"')
        elif not isinstance(add, dict) or not isinstance(replace, dict):
            problems.append(f"{PACK_FILE}: [add] and [replace] must be tables of word lists")
        else:
            try:
                self.words = WordLists.of_pack(self.language, add, replace)
            except ValueError as e:
                problems.append(f"{PACK_FILE}: {e}")
        shipped = {f.name: f.read_text(encoding="utf-8") for f in _TEMPLATES.iterdir() if f.name.endswith(".txt")}
        for name in sorted(files.keys() - {PACK_FILE}):
            text = files[name]
            if name not in shipped:
                problems.append(f"{name} replaces no shipped template (known: {', '.join(sorted(shipped))})")
                continue
            if not text.strip():
                problems.append(f"{name} is empty")
            here, there = set(_MARKS.findall(text)), set(_MARKS.findall(shipped[name]))
            if lost := [*sorted(there - here - {"{owner_name}"}), *(s.strip() for s in _MUST_SAY.get(name, ()) if s not in text)]:
                problems.append(f"{name} lacks {', '.join(lost)}, which the code needs")
            if extra := sorted(here - there):
                problems.append(f"{name} has {', '.join(extra)}, which the code does not fill in there")
        if problems:
            raise OwnerConfigError(f"language pack {folder}: " + "; ".join(problems))
        self._texts = {name.removesuffix(".txt"): text for name, text in files.items() if name != PACK_FILE}
        self.pack_sha256 = _sha256("".join(f"{_sha256(text)}  {name}\n" for name, text in sorted(files.items())))
        if expect_sha256 is not None and expect_sha256 != self.pack_sha256:
            raise OwnerConfigError(f"language pack {folder}: its sha256 is {self.pack_sha256}, not the {expect_sha256} the config states "
                                   "under [prompts] sha256: put the right one there once you have checked the files")

    def get(self, owner_id: str, name: str) -> PromptTemplate:
        if name not in self._texts:
            return super().get(owner_id, name)
        return PromptTemplate(name, self._texts[name], _sha256(self._texts[name]), self.language)


def templates_for(config: OwnerConfig) -> BundledPromptTemplates:
    """The texts and word lists of this Owner: their language pack, checked against the config's sha256, or the shipped ones."""
    return LanguagePack(config.language_pack, config.prompt_sha256) if config.language_pack else BundledPromptTemplates()


def without_answer_format(template: PromptTemplate) -> PromptTemplate:
    """The persona template for a generator that returns plain text (`reply_format == "text"`): the same text without its last part, under
    its own name and sha256. Refused when the template has no such part: a plain-text generator must not be asked for JSON unnoticed."""
    head, sep, _ = template.text.partition(ANSWER_FORMAT)
    if not sep:
        raise ValueError(f"the {template.name} template has no 'Answer format:' part to leave out")
    return PromptTemplate(f"{template.name}_text", head, _sha256(head), template.language)


def speaker_label(author: str, config: OwnerConfig) -> str:
    """'owner' stays 'Owner'; a Pseudonym becomes its relationship class from the Owner's config
    (a role, never a real name: spec #40), else the Pseudonym itself."""
    if author == "owner":
        return "Owner"
    role = config.relationship_classes.get(author)
    return f"{author} ({role})" if role else author


@dataclass(frozen=True)
class RenderedEvidence:
    text: str
    labels: Mapping[str, bytes]  # R1, R2, ... -> Record id, for this turn only


def render_evidence(units: Sequence[RetrievedUnit], config: OwnerConfig) -> RenderedEvidence:
    """Each Record line carries a short label (`[R3]`) that the reply's claims cite; the labels map
    back to Record ids here, so a citation of a label the model was never shown is detectable."""
    labels: dict[bytes, str] = {}
    blocks = []
    for u in units:
        rows = []
        for ln in u.lines:
            tag = labels.setdefault(ln.record_id, f"R{len(labels) + 1}")
            rows.append(f"[{tag}] {ln.event_date:%Y-%m-%d} {speaker_label(ln.author, config)}: {ln.text}")
        blocks.append("\n".join(rows))
    text = "\n---\n".join(blocks) if blocks else "(no matching messages)"
    return RenderedEvidence(text, {tag: rid for rid, tag in labels.items()})


def render_record_line(line: Line, config: OwnerConfig) -> str:
    """One Record as the claim checker sees it (no label: the checker is told which claim cites it)."""
    return f"{line.event_date:%Y-%m-%d} {speaker_label(line.author, config)}: {line.text}"


def fill(template: PromptTemplate, config: OwnerConfig, **values: str) -> str:
    """A template's text with {owner_name} and any named placeholder filled in."""
    text = template.text.replace("{owner_name}", config.display_name)
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text.strip()


def render_style(choice, style: PromptTemplate, language: PromptTemplate, config: OwnerConfig) -> str:
    """The style block: the pool's examples (text only, one per line, no labels) and, for a thin or
    new friend, the one language-following line."""
    examples = "\n".join("- " + " ".join(ln.text.split()) for ln in choice.examples) or "(none)"
    text = fill(style, config, examples=examples)
    return text + "\n\n" + fill(language, config) if choice.follow_language else text


def render_brief(brief, template: PromptTemplate, config: OwnerConfig) -> str:
    """The Self-model brief block: the `brief` template around the sealed text (`twin.brief.SelfModelBrief`), its cutoff
    month filled in. The text itself is inserted verbatim, so the block's text is a function of the sealed hash."""
    text = template.text.replace("{owner_name}", config.display_name).replace("{cutoff}", brief.t)
    return text.replace("{brief}", brief.text).strip()


def system_blocks(template: PromptTemplate, config: OwnerConfig, style_text: str | None = None,
                  brief_text: str | None = None, guidance_text: str | None = None) -> list[dict]:
    """The system prompt: the Owner's stable template, the Self-model brief (when there is one), the behaviour guidance (when there
    is one: `twin.guidance`, arms E2 and E3), then the style block. Each carries its own cache breakpoint: the first three cache
    across the conversations of one Owner and As-of date, the last across the turns of one conversation (its pool is fixed by
    the conversation's As-of date)."""
    cached = {"cache_control": {"type": "ephemeral"}}
    blocks = [{"type": "text", "text": fill(template, config), **cached}]
    if brief_text:
        blocks.append({"type": "text", "text": brief_text, **cached})
    if guidance_text:
        blocks.append({"type": "text", "text": guidance_text, **cached})
    if style_text:
        blocks.append({"type": "text", "text": style_text, **cached})
    return blocks


def user_block(message: str, evidence: str, as_of: datetime) -> str:
    return f"As-of date: {as_of:%Y-%m-%d}\n\nEvidence:\n{evidence}\n\nMessage:\n{message}"

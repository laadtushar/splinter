"""Prompt templates and the rendering of one turn (spec §3.1 `PromptTemplates`, §6 step 7).

The system prompt is the stable prefix: identical across turns of an Owner, so it carries the
cache breakpoint. Everything that changes per turn (the As-of date, the evidence, the conversation
so far, the question) comes after it, in the messages. `template_sha` is the sha256 of the template
text and is stored on every twin_turn.

S1 ships one generic bundled template; S2 adds the in-character dodge and deferral lines and the
retry note, all behind the same seam. An Owner's private template set arrives behind the same
`PromptTemplates` interface (spec S3/S4); `OwnerConfig.prompt_sha256` is not checked against the
bundled text, which no private config has been written for.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib import resources

from ..store.retrieval import Line, RetrievedUnit
from .config import OwnerConfig
from .seams import PromptTemplate


class BundledPromptTemplates:
    """`PromptTemplates` over the files shipped in `splinter/twin/templates`."""

    def get(self, owner_id: str, name: str) -> PromptTemplate:
        text = resources.files("splinter.twin").joinpath("templates", f"{name}.txt").read_text(encoding="utf-8")
        return PromptTemplate(name, text, hashlib.sha256(text.encode("utf-8")).hexdigest())


ANSWER_FORMAT = "\n\nAnswer format:"  # where the persona template's last part starts: the JSON contract `ClaudeGenerator` parses


def without_answer_format(template: PromptTemplate) -> PromptTemplate:
    """The persona template for a generator that returns plain text (`reply_format == "text"`): the same text without its last part, under
    its own name and sha256. Refused when the template has no such part: a plain-text generator must not be asked for JSON unnoticed."""
    head, sep, _ = template.text.partition(ANSWER_FORMAT)
    if not sep:
        raise ValueError(f"the {template.name} template has no 'Answer format:' part to leave out")
    return PromptTemplate(f"{template.name}_text", head, hashlib.sha256(head.encode("utf-8")).hexdigest())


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

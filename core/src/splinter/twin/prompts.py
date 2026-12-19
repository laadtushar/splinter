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


def system_blocks(template: PromptTemplate, config: OwnerConfig) -> list[dict]:
    return [{"type": "text", "text": fill(template, config), "cache_control": {"type": "ephemeral"}}]


def user_block(message: str, evidence: str, as_of: datetime) -> str:
    return f"As-of date: {as_of:%Y-%m-%d}\n\nEvidence:\n{evidence}\n\nMessage:\n{message}"

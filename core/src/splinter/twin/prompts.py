"""Prompt templates and the rendering of one turn (spec §3.1 `PromptTemplates`, §6 step 7).

The system prompt is the stable prefix: identical across turns of an Owner, so it carries the
cache breakpoint. Everything that changes per turn (the As-of date, the evidence, the conversation
so far, the question) comes after it, in the messages. `template_sha` is the sha256 of the template
text and is stored on every twin_turn.

S1 ships one generic bundled template. An Owner's private template set arrives behind the same
`PromptTemplates` interface (spec S3/S4); `OwnerConfig.prompt_sha256` is not checked against the
bundled text, which no private config has been written for.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from importlib import resources

from ..store.retrieval import RetrievedUnit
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


def render_evidence(units: Sequence[RetrievedUnit], config: OwnerConfig) -> str:
    blocks = []
    for u in units:
        blocks.append("\n".join(f"{ln.event_date:%Y-%m-%d} {speaker_label(ln.author, config)}: {ln.text}" for ln in u.lines))
    return "\n---\n".join(blocks) if blocks else "(no matching messages)"


def system_blocks(template: PromptTemplate, config: OwnerConfig) -> list[dict]:
    text = template.text.replace("{owner_name}", config.display_name)
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def user_block(message: str, evidence: str, as_of: datetime) -> str:
    return f"As-of date: {as_of:%Y-%m-%d}\n\nEvidence:\n{evidence}\n\nMessage:\n{message}"

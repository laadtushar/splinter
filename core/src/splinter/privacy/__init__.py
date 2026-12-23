"""Privacy processing, first slice: detect Counterpart identifiers, replace them with
stable Pseudonyms, apply Consent status, route the Owner's sensitive content to the Vault
and drop Counterparts' (design: docs/design/2026-12-05/privacy)."""

from .detect import Contact, Detector, Span
from .judge import Judge, claude_judge
from .names import NameCandidate, propose_names, read_review, readable_names, with_ticked, write_review
from .process import PrivacyReport, RecordOut, VaultItem, process
from .pseudonyms import Pseudonymiser

__all__ = [
    "Contact", "Detector", "Judge", "NameCandidate", "PrivacyReport", "Pseudonymiser", "RecordOut", "Span", "VaultItem",
    "claude_judge", "process", "propose_names", "read_review", "readable_names", "with_ticked", "write_review",
]

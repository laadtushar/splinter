"""Privacy processing, first slice: detect Counterpart identifiers, replace them with
stable Pseudonyms, apply Consent status, route the Owner's sensitive content to the Vault
and drop Counterparts' (design: docs/design/2026-12-05/privacy)."""

from .detect import Contact, Detector, Span
from .names import NameCandidate, propose_names, read_review, write_review
from .process import PrivacyReport, RecordOut, VaultItem, process
from .pseudonyms import Pseudonymiser

__all__ = [
    "Contact", "Detector", "NameCandidate", "PrivacyReport", "Pseudonymiser", "RecordOut", "Span", "VaultItem",
    "process", "propose_names", "read_review", "write_review",
]

"""Privacy processing, first slice: detect Counterpart identifiers, replace them with
stable Pseudonyms, apply Consent status, route the Owner's sensitive content to the Vault
and drop Counterparts' (design: docs/design/2026-12-05/privacy)."""

from .detect import Contact, Detector, Span
from .process import PrivacyReport, RecordOut, VaultItem, process
from .pseudonyms import Pseudonymiser

__all__ = ["Contact", "Detector", "PrivacyReport", "Pseudonymiser", "RecordOut", "Span", "VaultItem", "process"]

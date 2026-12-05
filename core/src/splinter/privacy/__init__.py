"""Privacy processing, first slice: detect Counterpart identifiers, replace them with
stable Pseudonyms, apply Consent status (design: docs/design/2026-12-05/privacy).

Vault routing and special-category removal come in a later slice."""

from .detect import Contact, Detector, Span
from .process import PrivacyReport, RecordOut, process
from .pseudonyms import Pseudonymiser

__all__ = ["Contact", "Detector", "PrivacyReport", "Pseudonymiser", "RecordOut", "Span", "process"]

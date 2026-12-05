"""Ingestion: parse Source exports into dated RawRecords (design: docs/design/2026-12-05/ingestion)."""

from .ingest import ImportReport, ingest
from .model import RawRecord

__all__ = ["ImportReport", "RawRecord", "ingest"]

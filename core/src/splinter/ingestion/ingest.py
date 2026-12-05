from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import tzinfo
from pathlib import Path

from .model import RawRecord
from .parsers import ParseError, Parser, registry


@dataclass
class ImportReport:
    source_kind: str | None = None
    parsed: int = 0
    duplicate: int = 0
    excluded: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)


class UnknownFormat(Exception):
    pass


def ingest(
    path: Path,
    *,
    owner_handles: Iterable[str],
    tz: tzinfo,
    seen_hashes: set[bytes],
    write: Callable[[RawRecord], None],
    is_excluded: Callable[[RawRecord], bool] = lambda r: False,
    parsers: list[Parser] | None = None,
) -> ImportReport:
    """Parse one export. Excluded Records (employer data, FR-1.4) are dropped before `write`;
    a hash already in `seen_hashes` is skipped, so re-importing is a no-op (FR-1.3)."""
    parser = next((p for p in (parsers or registry()) if p.detect(path)), None)
    if parser is None:
        raise UnknownFormat(f"no parser recognises {path.name}")
    report = ImportReport(source_kind=parser.source_kind)
    for item in parser.parse(path, frozenset(owner_handles), tz):
        if isinstance(item, ParseError):
            report.failed += 1
            report.errors.append(str(item))
        elif is_excluded(item):
            report.excluded += 1
        elif item.content_hash in seen_hashes:
            report.duplicate += 1
        else:
            seen_hashes.add(item.content_hash)
            write(item)
            report.parsed += 1
    return report

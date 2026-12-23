"""Structured logging for the Twin core (S1 acceptance 6).

One JSON object per event on the `splinter.twin` logger. Fields are numbers and ids only: never
the message, the reply, retrieved text or a query, because those are personal data. The same
fields ride on the record as `record.fields`, for tests and log processors.

`configure_logging` (called by the service at start) writes each event to standard output as one JSON line with a
`severity` field, which Cloud Run reads (https://docs.cloud.google.com/run/docs/logging).
"""

from __future__ import annotations

import json
import logging
import sys

logger = logging.getLogger("splinter.twin")


class _JsonLine(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "fields", None)
        body = {"message": record.getMessage()} if fields is None else {"event": record.event, **fields}
        return json.dumps({**body, "severity": record.levelname}, default=str, sort_keys=True)


def configure_logging() -> None:
    """Send this logger's events to standard output, once however often it is called. They do not also go to the root
    logger, so no other logging setup writes them a second time."""
    if any(isinstance(h.formatter, _JsonLine) for h in logger.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonLine())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_event(event: str, **fields) -> None:
    logger.info(json.dumps({"event": event, **fields}, default=str, sort_keys=True), extra={"event": event, "fields": fields})

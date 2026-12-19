"""Structured logging for the Twin core (S1 acceptance 6).

One JSON object per event on the `splinter.twin` logger. Fields are numbers and ids only: never
the message, the reply, retrieved text or a query, because those are personal data. The same
fields ride on the record as `record.fields`, for tests and log processors.
"""

from __future__ import annotations

import json
import logging

logger = logging.getLogger("splinter.twin")


def log_event(event: str, **fields) -> None:
    logger.info(json.dumps({"event": event, **fields}, default=str, sort_keys=True), extra={"event": event, "fields": fields})

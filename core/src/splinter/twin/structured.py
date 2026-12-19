"""One structured-output call to the Messages API, shared by the generator, the claim checker and
the claim extractor (spec S2).

Shape used, from the Claude API skill's `python/claude-api/tool-use.md`, section "Structured Outputs
> Raw Schema": `client.messages.create(..., output_config={"format": {"type": "json_schema",
"schema": {...}}})`, then read the first text block and `json.loads` it. A forced `tool_choice`
is not used: the same file's "Tool Choice" section says it returns a 400 on Opus 5.5 and Sonnet 5.5.
Schemas set `additionalProperties: false` and only use plain types, as that file's examples do.

The model's output is still validated by the caller before use. Anything wrong here (an API error,
a refusal, a truncated or non-JSON answer) is an `UpstreamError`, which the HTTP layer answers with
502; it never carries request or response text.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .errors import UpstreamError
from .pricing import Usage


def json_format(schema: dict) -> dict:
    """The `output_config` value for a JSON-schema answer."""
    return {"format": {"type": "json_schema", "schema": schema}}


def create_structured(client: Any, *, model: str, system: Any, messages: Sequence[dict], params: dict,
                      what: str) -> tuple[dict, Usage]:
    """Send one request and return (parsed JSON object, usage). `params` carries `max_tokens` and
    `output_config`; `what` names the call in error messages."""
    try:
        r = client.messages.create(model=model, system=system, messages=list(messages), **params)
    except Exception as e:  # SDK errors can echo request details; keep only the type
        raise UpstreamError(f"{what} failed: {type(e).__name__}") from None
    stop = getattr(r, "stop_reason", None)
    if stop in ("max_tokens", "refusal"):
        raise UpstreamError(f"{what} returned no usable answer (stop_reason={stop})")
    text = next((b.text for b in r.content if getattr(b, "type", "") == "text"), "")
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        raise UpstreamError(f"{what} returned invalid structured output") from None
    if not isinstance(obj, dict):
        raise UpstreamError(f"{what} returned invalid structured output")
    return obj, Usage.from_api(r.usage)

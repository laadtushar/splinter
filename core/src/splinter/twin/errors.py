from __future__ import annotations


class UpstreamError(RuntimeError):
    """A model call failed (network, quota, API error). Carries no request or response text."""


class ConversationNotFound(LookupError):
    """Unknown conversation id, or one that belongs to another Owner: the same 404."""

from __future__ import annotations


class UpstreamError(RuntimeError):
    """A model call failed (network, quota, API error). Carries no request or response text."""


class ConversationNotFound(LookupError):
    """Unknown conversation id, or one that belongs to another Owner: the same 404."""


class GrantInactive(PermissionError):
    """The caller's Grant is revoked, expired or missing: HTTP 403, and no Record is read (spec §6 step 1)."""


class FriendChatClosed(PermissionError):
    """A Grantee turn with no frozen test set loaded: friend chat fails closed (spec §12 item 3)."""


class TurnNotFound(LookupError):
    """A thumb on an unknown turn, another caller's turn or an erased one: the same 404."""


class TurnNotRatable(ValueError):
    """A thumb on a paused turn (the in-character pause line, no model reply): HTTP 422."""

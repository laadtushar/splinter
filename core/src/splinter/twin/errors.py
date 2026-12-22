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


class OwnerOnly(PermissionError):
    """A review-queue call by a Grantee: HTTP 403, and nothing is read or written."""


class ReviewClosed(PermissionError):
    """The review queue is locked until a frozen test set is loaded (spec §12 item 3): HTTP 403 `review_closed`."""


class ReviewConflict(Exception):
    """The request is well formed but the queue's state refuses it: HTTP 409 with `code`
    (`budget_paused`, `pair_pending`, `pair_unavailable`, `pair_not_ready`, `already_reviewed`)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class ReviewInvalid(ValueError):
    """The request is well formed but cannot be a review of this turn: HTTP 422 with `code`
    (`not_sampled`, `no_change`, `contains_name`, `unknown_vignette`)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class VignettesUnavailable(LookupError):
    """No vignette bank is configured (SPLINTER_VIGNETTE_BANK, the exemplar bank): HTTP 404 `vignettes_unavailable`."""


class GrantNotFound(LookupError):
    """An Owner Grant call on an unknown Grant id or another Owner's: the same 404 `grant_not_found`."""


class GrantAdminInvalid(ValueError):
    """A narrowing the Owner's Facets cannot satisfy: HTTP 422 with `code` (`empty_facets`, `vault_facet`, `unknown_facet`,
    `rating_only`)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class GrantAdminConflict(Exception):
    """The Grant's state refuses the call: HTTP 409 with `code` (`grant_revoked`: narrowing a revoked Grant; `already_revoked`)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class GranteeOnly(PermissionError):
    """A rating route called with the Owner's token: HTTP 403 `forbidden`."""


class RatingRefused(Exception):
    """A rating the database did not record: `status` with `code` (`not_assigned`, `not_found`, `already_rated`,
    `already_answered`, `covariates_first`, `notice_first`, `out_of_order`, `seen_first`, `invalid`)."""

    def __init__(self, code: str, status: int):
        super().__init__(code)
        self.code, self.status = code, status

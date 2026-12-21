"""The Owner's Grant page (spec #65 S4): list, revoke and narrow the Facets of a Grant.

Owner-only: a Grantee's token is `OwnerOnly` (HTTP 403 `forbidden`) before anything is read. CREATING a Grant is not
here and never will be: it needs the Pseudonym key and the Supabase admin key, which the served app must not
hold (`twin/grants.py` is the Owner's laptop CLI). Everything here runs as the Owner's own JWT (`store/owner_grants.py`).

Revoke is the CLI's revoke: status `revoked`, `revoked_at` set; the Grantee's next `/v1/ask` is 403 `grant_inactive`.
It does NOT erase the Grantee's Transcripts or feedback: erasure is the Grantee's own withdrawal (`/v1/withdraw`, spec
§8), and the Owner revoking is not the Grantee asking to be forgotten, so the turns stay for the study until the
Grantee withdraws or the study ends. Narrowing replaces the Grant's Facet ids (the Owner may widen back); the Vault is
never grantable. Output is ids, display names (the Owner typed them), statuses, dates and Facet ids: never an email hash
or a Pseudonym.
"""

from __future__ import annotations

import uuid

from ..store.database import Database
from .caller import Caller, OwnerCaller
from .errors import GrantAdminConflict, GrantAdminInvalid, GrantNotFound, OwnerOnly
from .telemetry import log_event

MAX_FACETS = 100
MAX_FACET_CHARS = 80
_INVALID = {"empty": "empty_facets", "vault": "vault_facet", "unknown_facet": "unknown_facet", "rating_only": "rating_only"}


class GrantAdminService:
    def __init__(self, database: Database, owner_id: str):
        self.database, self.owner_id = database, owner_id

    def _owner(self, caller: Caller) -> None:
        if not isinstance(caller, OwnerCaller):
            raise OwnerOnly("Grant administration is the Owner's")

    def list(self, caller: Caller) -> dict:
        """{"grants": [{grant_id, display_name, status, created_at, revoked_at, facet_ids}], "available_facets": [id]}."""
        self._owner(caller)
        with self.database.session() as conn:
            grants, facets = self.database.owner_grants(conn, self.owner_id).list(caller)
        return {"grants": [{"grant_id": g.id, "display_name": g.display_name, "status": g.status, "created_at": g.created_at.isoformat(),
                            "revoked_at": g.revoked_at.isoformat() if g.revoked_at else None, "facet_ids": list(g.facet_ids)} for g in grants],
                "available_facets": facets}

    def revoke(self, caller: Caller, grant_id: str) -> dict:
        """`GrantNotFound`; an already revoked Grant is `GrantAdminConflict('already_revoked')`."""
        self._owner(caller)
        with self.database.session() as conn:
            code = self.database.owner_grants(conn, self.owner_id).revoke(caller, grant_id)
        if code == "not_found":
            raise GrantNotFound(grant_id)
        if code == "already_revoked":
            raise GrantAdminConflict("already_revoked")
        log_event("grant_revoked", grant_id=grant_id)
        return {"revoked": True, "grant_id": grant_id}

    def set_facets(self, caller: Caller, grant_id: str, facet_ids: list[str]) -> dict:
        """Replace the Grant's Facets. `GrantNotFound`, `GrantAdminConflict('grant_revoked')`, `GrantAdminInvalid`
        (`empty_facets`, `vault_facet`, `unknown_facet`, `rating_only`); nothing changes unless it returns."""
        self._owner(caller)
        if len(facet_ids) > MAX_FACETS or any(len(f) > MAX_FACET_CHARS for f in facet_ids):
            raise GrantAdminInvalid("unknown_facet")
        with self.database.session() as conn:
            code = self.database.owner_grants(conn, self.owner_id).set_facets(caller, grant_id, facet_ids)
        if code == "not_found":
            raise GrantNotFound(grant_id)
        if code == "revoked":
            raise GrantAdminConflict("grant_revoked")
        if code != "ok":
            raise GrantAdminInvalid(_INVALID.get(code, "unknown_facet"))
        log_event("grant_facets_set", grant_id=grant_id, facets=len(set(facet_ids)))
        return {"grant_id": grant_id, "facet_ids": list(dict.fromkeys(facet_ids))}


def parse_grant_id(body: dict) -> str:
    value = body.get("grant_id")
    if not isinstance(value, str):
        raise ValueError("grant_id")
    return str(uuid.UUID(value))

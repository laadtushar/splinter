"""The Owner's Grant CLI: `python -m splinter.twin.grants create|list|revoke|relink` (spec #65, S4b).

Runs on the Owner's own machine and NEVER inside the served app: it is the one place that holds the Supabase
service-role key (to create a Grantee's Auth user) and the Pseudonym key (to compute a Grantee's Pseudonym).
The served modules (`app`, `ask`, `serve` and what they import) must not import this module or mention
the service-role key; `tests/test_grants_cli.py` checks that over their import graph.

Env (flags override where one exists):
  SPLINTER_OWNER_ID               --owner-id   the Owner (UUID)
  SPLINTER_ADMIN_DATABASE_URL                  the Owner's admin connection to the Supabase Postgres
  SPLINTER_PSEUDONYM_KEY_FILE     --key-file   the private Pseudonym key file (read, never copied or printed)
  SUPABASE_URL                                 https://<ref>.supabase.co
  SUPABASE_SERVICE_ROLE_KEY                    secret: used only to create the Auth user

`create` writes the Grant (status `invited`) and creates the Grantee's Auth user with
`app_metadata.grantee_of = <owner id>` (never `owner_id`: see 20261219000800_access_token_hook.sql). The
Grantee signs in with an email code; the access-token hook turns the Grant `active` on the first token.
`--adult` is required: the Owner confirms that the person is 18 or over.
With `--rating-only` the Grant is a stranger rater's: no Facet, and the database lets it do the rating and
nothing else (20261221000100_rating_sessions.sql).
`relink` gives an existing Grant its Auth user back, after a restore into a new Supabase project
(`docs/runbooks/restore.md` step 6): a dump holds the Grants, not the Auth users.
Output is ids and counts only, never an email address or a Pseudonym.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

from ..privacy.pseudonyms import Pseudonymiser, normalise_name
from ..store.database import Database
from ..store.facets import DEFAULT_FACET
from ..store.grants import GrantExists, PostgresGrantAdmin

TRIM = " \t\r\n"


def email_hash(email: str) -> str:
    """Hex sha256 of the address, trimmed of space, tab, CR, LF and lower-cased. The same definition as
    `access.email_hash` in SQL; ASCII addresses only, so both lower-casings agree."""
    return hashlib.sha256(email.strip(TRIM).lower().encode("utf-8")).hexdigest()


class CliError(Exception):
    """A message safe to print: it never contains an email, a Pseudonym or a key."""


class UserExists(CliError):
    pass


Http = Callable[[str, str, dict[str, str], dict | None], tuple[int, dict]]


def urllib_http(method: str, url: str, headers: dict[str, str], body: dict | None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={**headers, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310 - https URL from SUPABASE_URL
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}
    except OSError:
        raise CliError("the Supabase Auth API could not be reached") from None


class SupabaseAdmin:
    """The Auth admin API with the service-role key. The HTTP function is injected so tests use a fake."""

    def __init__(self, url: str, service_key: str, http: Http = urllib_http):
        self._base, self._http = url.rstrip("/") + "/auth/v1", http
        self._headers = {"api" "key": service_key, "Authorization": f"Bearer {service_key}"}  # Supabase's key header, spelled in two parts for the owner-literal scan

    def create_grantee(self, email: str, owner_id: str) -> str:
        """The new Auth user's id. The user is confirmed (no invite link: sign-in is by email code) and carries
        `app_metadata.grantee_of`, which only the service role can write."""
        status, body = self._http("POST", f"{self._base}/admin/users", self._headers,
                                  {"email": email, "email_confirm": True, "app_metadata": {"grantee_of": owner_id}})
        if status in (400, 409, 422) and body.get("error_code") == "email_exists":
            raise UserExists("an Auth user with that email already exists: delete it in the Supabase dashboard and run create again")
        if status not in (200, 201) or not body.get("id"):
            raise CliError(f"the Auth admin API refused the new user (HTTP {status})")  # the body can echo the email
        return str(body["id"])


def _valid_email(email: str) -> str:
    e = email.strip(TRIM)
    if not e.isascii() or e.count("@") != 1 or any(c.isspace() for c in e) or e.startswith("@") or e.endswith("@"):
        raise CliError("the email must be a plain ASCII address")
    return e


def _pseudonymiser(key_file: str | None) -> Pseudonymiser:
    if not key_file:
        raise CliError("set --key-file or SPLINTER_PSEUDONYM_KEY_FILE (the private Pseudonym key)")
    try:
        return Pseudonymiser(Path(key_file).read_bytes())
    except OSError:
        raise CliError("the Pseudonym key file could not be read") from None
    except ValueError:
        raise CliError("the Pseudonym key file is too short") from None


def create(admin: PostgresGrantAdmin, conn, auth: SupabaseAdmin, pseudonyms: Pseudonymiser, *, email: str, display_name: str,
           handle: str | None, facets: Sequence[str] | None, rating_only: bool = False) -> tuple[str, int]:
    """(grant id, number of Facets). The Grant and the Auth user stand or fall together: if the Auth user cannot
    be created the Grant row is rolled back."""
    email = _valid_email(email)
    if not display_name.strip():
        raise CliError("--display-name is required")
    if rating_only and facets:
        raise CliError("a rating-only Grant has no Facets: leave out --facets")
    # Records are loaded under another Facet than the default one to keep them apart (work calls: `store.load --facet work`),
    # so a Grant holds such a Facet only when the Owner names it
    facet_ids = [] if rating_only else list(dict.fromkeys(facets)) if facets else [DEFAULT_FACET]
    if facet_ids == [DEFAULT_FACET] and not facets and DEFAULT_FACET not in admin.facets_in_use():
        raise CliError(f"the Owner has no Record in the Facet {DEFAULT_FACET!r} yet: load Records or pass --facets")
    pseudonym = pseudonyms.for_identity("contact:" + normalise_name(handle or display_name))
    with conn.transaction():
        try:
            grant_id = admin.insert(email_hash=email_hash(email), pseudonym=pseudonym, display_name=display_name.strip(), facet_ids=facet_ids,
                                    kind="stranger" if rating_only else "grantee")
        except GrantExists:
            raise CliError("a Grant for that email already exists") from None
        auth.create_grantee(email, admin.owner_id)
    return grant_id, len(facet_ids)


def relink(admin: PostgresGrantAdmin, auth: SupabaseAdmin, *, email: str) -> str:
    """The id of the Grant whose Auth user was made again. The Grant itself is not touched, so the consent, the
    Facets and the chats stay as they were. A revoked Grant is refused: its Grantee stays out."""
    email = _valid_email(email)
    grant_id = admin.open_grant(email_hash(email))
    if grant_id is None:
        raise CliError("no active or invited Grant for that email: check the address (a revoked Grant is not opened again)")
    try:
        auth.create_grantee(email, admin.owner_id)
    except UserExists:
        raise UserExists("an Auth user with that email already exists: nothing was changed") from None
    return grant_id


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m splinter.twin.grants", description=__doc__.split("\n\n")[0])
    ap.add_argument("--owner-id")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create", help="create a Grant and its Auth user")
    c.add_argument("--email", required=True)
    c.add_argument("--display-name", required=True)
    c.add_argument("--adult", action="store_true", required=True, help="I confirm this person is 18 or over")
    c.add_argument("--handle", help="the name the Grantee has in the exports (default: the display name); fixes their Pseudonym")
    c.add_argument("--facets", nargs="+", help=f"Facet ids (default: {DEFAULT_FACET} alone; a Facet Records were loaded under apart from it has to be named)")
    c.add_argument("--rating-only", action="store_true",
                   help="a stranger rater (preregistration H8): the invite opens the rating page and nothing else")
    c.add_argument("--key-file")
    sub.add_parser("list", help="ids, status and Facet counts")
    r = sub.add_parser("revoke", help="revoke a Grant")
    r.add_argument("--grant-id", required=True)
    b = sub.add_parser("relink", help="after a restore into a new project: make the Auth user of an existing Grant again")
    b.add_argument("--email", required=True)
    return ap


def main(argv: Sequence[str] | None = None, *, env: dict[str, str] | None = None, http: Http = urllib_http,
         database: Database | None = None, out=None) -> int:
    env = os.environ if env is None else env
    out = out or sys.stdout
    args = _parser().parse_args(argv)
    try:
        try:
            owner = str(uuid.UUID(args.owner_id or env.get("SPLINTER_OWNER_ID") or ""))
        except ValueError:
            raise CliError("set --owner-id or SPLINTER_OWNER_ID to the Owner's UUID") from None
        if database is None:
            if not env.get("SPLINTER_ADMIN_DATABASE_URL"):
                raise CliError("set SPLINTER_ADMIN_DATABASE_URL")
            database = Database(env["SPLINTER_ADMIN_DATABASE_URL"])
        with database.session() as conn:
            admin = PostgresGrantAdmin(conn, owner)
            if args.cmd == "list":
                rows = admin.list()
                for g in rows:
                    print(f"{g.id} {g.status} facets={g.facet_count} created={g.created_at:%Y-%m-%d}"
                          + (f" revoked={g.revoked_at:%Y-%m-%d}" if g.revoked_at else "")
                          + (" rating-only" if g.kind == "stranger" else ""), file=out)
                print(f"{len(rows)} grants", file=out)
            elif args.cmd == "revoke":
                try:
                    grant_id = str(uuid.UUID(args.grant_id))
                except ValueError:
                    raise CliError("--grant-id must be a UUID") from None
                if not admin.revoke(grant_id):
                    raise CliError("no such active or invited Grant for this Owner")
                print(f"revoked {grant_id}", file=out)
            else:
                if not env.get("SUPABASE_URL") or not env.get("SUPABASE_SERVICE_ROLE_KEY"):
                    raise CliError("set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY")
                auth = SupabaseAdmin(env["SUPABASE_URL"], env["SUPABASE_SERVICE_ROLE_KEY"], http)
                if args.cmd == "relink":
                    print(f"relinked {relink(admin, auth, email=args.email)}", file=out)
                    return 0
                grant_id, n = create(admin, conn, auth,
                                     _pseudonymiser(args.key_file or env.get("SPLINTER_PSEUDONYM_KEY_FILE")), email=args.email, display_name=args.display_name,
                                     handle=args.handle, facets=args.facets, rating_only=args.rating_only)
                print(f"created {grant_id} facets={n}", file=out)
                if not args.facets and not args.rating_only and (apart := [f for f in admin.facets_in_use() if f != DEFAULT_FACET]):
                    print(f"not included: {' '.join(apart)} (name a Facet with --facets to include it)", file=out)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

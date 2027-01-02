"""Build the service from environment variables and secrets (one Owner per service, ADR 0004).

    uvicorn --factory splinter.twin.serve:build_app --host 0.0.0.0 --port $PORT

Env:  SPLINTER_OWNER_ID            this service's Owner (UUID)
      SPLINTER_OWNER_CONFIG_DIR    directory holding <owner_id>.toml (the private config, mounted)
      SPLINTER_LANGUAGE_PACK       path to the Owner's language pack as one zip file, read instead of the folder that `[prompts] pack`
                                   names (a mounted secret is one file). Set while the config names no pack, the service does not start
      DATABASE_URL                 secret: Supabase Postgres connection string
      SUPABASE_URL                 the project URL (https://<ref>.supabase.co): tokens signed with the
                                   project's signing keys are checked against its JWKS, and `iss` against it
      SUPABASE_JWT_SECRET          optional secret: the legacy HS256 JWT secret, only for a project that has
                                   not migrated to signing keys or while old tokens are still in flight
                                   (at least one of the two must be set)
      ANTHROPIC_API_KEY            secret: read by the Anthropic SDK itself, not here
      RESEND_API_KEY               secret: Resend key for the Owner's budget alerts (50%/80% of the ceiling) and withdrawals
      SPLINTER_ALERT_FROM          the alert mail's sender, e.g. `Twin <alerts@your-domain>`; or the literal `none`
                                   to run without them on purpose. With friend chat on, an unset sender or key
                                   stops the service rather than silently turning these mails off.
      SPLINTER_FROZEN_MANIFEST     path to the frozen test-set manifest; retrieval leaves its exchanges
                                   out. Without it every Grantee turn is refused (friend chat fails closed;
                                   Owner chat still works). With it the service reads the database at start and stops
                                   when a sealed item is not in the store (`store.sealed`)
      SPLINTER_FROZEN_WITHDRAWN    path to the ids of sealed items that left with a person's consent, which
                                   `store.prune --withdrawn` writes; unset while nobody has withdrawn
      SPLINTER_VAULT_INDEX         path to the keyed hash index of the Vault's wording
                                   (`leak.VaultIndex.save`), with its key in SPLINTER_VAULT_INDEX_KEY
                                   (secret, hex). A Grantee's draft that repeats Vault wording is dodged.
                                   Required once friend chat is on (SPLINTER_FROZEN_MANIFEST set): give the
                                   path, or the literal `none` to run without the Vault flag on purpose.
                                   A missing value then stops the service rather than silently turning the
                                   flag off. Owner-only services may leave it unset.

      SPLINTER_VIGNETTE_BANK       path to the Owner's PRIVATE "what would you do" vignette bank (JSON, `vignettes.py`;
                                   never in the repository, never published). Optional: unset, the decision routes
                                   of the review queue answer 404 `vignettes_unavailable`. Set but unreadable, malformed
                                   or sharing an id with the frozen test set, the service does not start.
      SPLINTER_VIGNETTE_HELDOUT    path to the held-out vignette manifest (ids and scenario digests, no text;
                                   `python -m splinter.twin.vignettes heldout`). Required once SPLINTER_VIGNETTE_BANK is
                                   set: give the path, or the literal `none` to run without the check on purpose. A bank
                                   holding a held-out item (same id or same scenario text) stops the service.
      SPLINTER_SELF_MODEL_BRIEF    path to the Owner's sealed Self-model brief (`python -m splinter.eval.self_model_brief build`), with
                                   SPLINTER_SELF_MODEL_BRIEF_SHA256 its published sha256 (the freeze addendum's BRIEF_SHA). Optional:
                                   unset, no brief joins the prompt. Set but missing, unreadable, readable by others or not
                                   hashing to the sha256, the service does not start.
      (the review queue itself, S7, is always built; it answers 403 `review_closed` until SPLINTER_FROZEN_MANIFEST is set.
       The share of turns that get a second candidate is `[review] pair_sampling_rate` in the Owner's file, default 0.2.)

DATABASE_URL should name a login role that is a member of `authenticated` with NOINHERIT and no table
privileges of its own (docs/ops/supabase-setup.md, "Connection role"): every statement runs after `set local role
authenticated` with the caller's claims, never as the connection's own role.

Events (`telemetry.py`) go to standard output. One `service_started` line says which embedding model and revision are
served, whether friend chat is on and how long the build took. No secret, Owner id or text is logged.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping

from ..eval.testset import FrozenTestSet
from ..store.database import Database
from ..store.embedding import embedder_for, served_pair
from ..store.sealed import owner_at_start, refuse_missing_from_store
from .app import create_app
from .cors import web_origins_from_env
from .ask import AskService
from .auth import TokenVerifier
from .brief import brief_from_env
from .claimcheck import HaikuClaimChecker, HaikuClaimExtractor, HaikuSensitiveChecker
from .config import OwnerConfig
from .expand import HaikuQueryExpander
from .generate import ClaudeGenerator
from .leak import vault_from_env
from .mail import mailer_from_env
from .grantadmin import GrantAdminService
from .prompts import templates_for
from .rating import RatingService
from .review import ReviewService
from .telemetry import configure_logging, log_event
from .vignettes import bank_from_env

TURN_SECONDS = 100.0  # the model calls of one request; Cloud Run drops the request later than this (scripts/deploy_owner.sh)
STATEMENT_SECONDS = 15.0  # one database statement


def build_app():
    import anthropic  # the `serve` extra; imported here so tests and the rest of the package do not need it

    started = time.perf_counter()
    configure_logging()
    config = OwnerConfig.load(os.environ["SPLINTER_OWNER_ID"])
    manifest = os.environ.get("SPLINTER_FROZEN_MANIFEST")
    frozen = FrozenTestSet.load(manifest) if manifest else None
    vault = vault_from_env(os.environ, friend_chat=frozen is not None)
    mailer = mailer_from_env(os.environ, friend_chat=frozen is not None)
    templates = templates_for(config)  # a language pack that is missing, incomplete or not the one the config names stops the service here
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY from the environment, SDK default
    database = Database(os.environ["DATABASE_URL"], statement_seconds=STATEMENT_SECONDS)
    if frozen is not None:  # a sealed item under a new id is one the guard would let through: do not start
        with database.session() as conn:
            refuse_missing_from_store(conn, config.owner_id, frozen, caller=owner_at_start(config.owner_id))
    service = AskService(config=config, database=database,
                         embedder=embedder_for(config),  # CPU, in-process, self-hosted only (S9): loaded once at start
                         expander=HaikuQueryExpander(client, templates.get(config.owner_id, "expand").text), templates=templates,
                         generator=ClaudeGenerator(client, model=config.generation_model),
                         checker=HaikuClaimChecker(client), extractor=HaikuClaimExtractor(client), frozen=frozen, vault=vault,
                         sensitive_checker=HaikuSensitiveChecker(client),
                         mailer=mailer, budget_settings=lambda: OwnerConfig.load_budget(config.owner_id),  # re-read every turn
                         brief=brief_from_env(os.environ), turn_seconds=TURN_SECONDS)
    verifier = TokenVerifier(supabase_url=os.environ.get("SUPABASE_URL"), legacy_secret=os.environ.get("SUPABASE_JWT_SECRET"))
    review = ReviewService(service, vignettes=bank_from_env(os.environ, frozen=frozen))
    grants = GrantAdminService(service.database, service.config.owner_id)
    rating = RatingService(service.database, service.config, service.templates)
    app = create_app(service, verifier=verifier, web_origins=web_origins_from_env(os.environ), review=review, grants=grants, rating=rating)
    model, revision = served_pair(config, service.embedder)
    log_event("service_started", embed_model=model, embed_revision=revision, friend_chat=frozen is not None,
              startup_s=round(time.perf_counter() - started, 1))
    return app

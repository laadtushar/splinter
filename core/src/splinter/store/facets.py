"""Facet names every layer may read. No database access and no imports, so the served app, the Owner's CLI and the
training export can all load it without the served app reaching the Owner's Grant administration (`store/grants.py`)."""

from __future__ import annotations

RESERVED_VAULT_FACET = "vault"
"""The Vault is no Facet (ADR 0002); a Records Facet that carries this name is treated as Vault-like and never granted by default."""

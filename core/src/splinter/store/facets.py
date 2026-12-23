"""Facet names every layer may read. No database access and no imports, so the served app, the Owner's CLI and the
training export can all load it without the served app reaching the Owner's Grant administration (`store/grants.py`)."""

from __future__ import annotations

RESERVED_VAULT_FACET = "vault"
"""The Vault is no Facet (ADR 0002); a Records Facet that carries this name is treated as Vault-like and never granted by default."""

DEFAULT_FACET = "general"
"""The Facet a Record gets when none is given, a new Grant holds when none is named, and Voice trains on when no Grant is counted.
Records loaded under any other Facet were put apart on purpose, so they reach a friend or a model only when the Owner names it."""

KEPT_APART = frozenset({"call"})
"""Source kinds that never join the default Facet: a work call holds what colleagues said (Amendment 2i, item 2). The loader
refuses them there, and the Self-model brief, which every friend's chat carries, does not read them."""

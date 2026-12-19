"""Per-Owner configuration: `OwnerConfig.load(owner_id)` (spec §3.1).

The public repo holds this schema and two synthetic examples (core/config/owners/). A real
Owner's file is private and mounted on that Owner's service: it is read from the directory in
`SPLINTER_OWNER_CONFIG_DIR` (or the `config_dir` argument), one `<owner_id>.toml` per Owner.
"""

from __future__ import annotations

import os
import tomllib
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

ENV_DIR = "SPLINTER_OWNER_CONFIG_DIR"
DEFAULT_EMBED_MODEL = "BAAI/bge-m3"  # spec §12 item 5, until S9 decides on measured quality
EMBED_DIM = 1024  # the live columns are halfvec(1024)


class OwnerConfigError(ValueError):
    pass


@dataclass(frozen=True)
class OwnerConfig:
    owner_id: str
    display_name: str
    contact_email: str
    name_list: tuple[str, ...]
    relationship_classes: Mapping[str, str]  # Pseudonym -> relationship class
    # Twin conversation spend (spec §9)
    monthly_ceiling_usd: float
    alert_levels: tuple[float, ...]
    step_down_at: float
    generation_model: str
    step_down_model: str
    # Abuse limits (spec §12 item 10)
    grantee_daily_turns: int
    owner_daily_turns: int
    # Notice and consent text
    notice_version: str
    notice_template: str
    consent_scope_version: str
    # Prompts: version label and the sha of the template set recorded on each twin_turn
    prompt_version: str
    prompt_sha256: str
    # Embeddings: the model id is data, so changing it is a config change (spec S0 item 7)
    embed_model: str = DEFAULT_EMBED_MODEL
    embed_targets: tuple[str, ...] = ("unit",)  # spec §12 item 2: exchange units only at first
    # Untagged-fact switch (spec S2, off by default): one extra independent claim-extraction call per
    # reply. Turn it on when the eval grader's rate on its sample exceeds the registered threshold.
    extract_untagged_claims: bool = False
    # Per-IP request limit at the edge (spec §12 item 10), in memory per instance: tokens refill at
    # `ip_requests_per_minute`, a client may burst `ip_burst`; `ip_trusted_hops` counts the proxies in
    # front of the service that append to X-Forwarded-For (core/src/splinter/twin/ratelimit.py).
    ip_requests_per_minute: int = 60
    ip_burst: int = 30
    ip_trusted_hops: int = 1

    @classmethod
    def load(cls, owner_id: str, *, config_dir: str | os.PathLike | None = None) -> OwnerConfig:
        try:
            oid = str(uuid.UUID(owner_id))
        except (ValueError, AttributeError, TypeError):
            raise OwnerConfigError("owner_id must be a UUID") from None
        directory = config_dir if config_dir is not None else os.environ.get(ENV_DIR)
        if not directory:
            raise OwnerConfigError(f"no config directory: pass config_dir or set {ENV_DIR}")
        path = Path(directory) / f"{oid}.toml"
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise OwnerConfigError(f"no config for owner {oid} in {directory}") from None
        except tomllib.TOMLDecodeError as e:
            raise OwnerConfigError(f"{path.name} is not valid TOML: {e}") from None
        return cls._from_dict(oid, raw, path.name)

    @classmethod
    def _from_dict(cls, owner_id: str, raw: Mapping, source: str) -> OwnerConfig:
        def need(section: str, key: str):
            try:
                return raw[section][key]
            except (KeyError, TypeError):
                raise OwnerConfigError(f"{source}: missing [{section}] {key}") from None

        if raw.get("owner_id") != owner_id:
            raise OwnerConfigError(f"{source}: owner_id inside the file does not match its name")
        budget, limits = raw.get("budget", {}), raw.get("limits", {})
        embed = raw.get("embedding", {})
        cfg = cls(
            owner_id=owner_id,
            display_name=need("identity", "display_name"),
            contact_email=need("identity", "contact_email"),
            name_list=tuple(need("identity", "names")),
            relationship_classes=MappingProxyType(dict(raw.get("relationship_classes", {}))),
            monthly_ceiling_usd=float(need("budget", "monthly_ceiling_usd")),
            alert_levels=tuple(float(x) for x in budget.get("alert_levels", (0.5, 0.8))),
            step_down_at=float(budget.get("step_down_at", 0.8)),
            generation_model=need("budget", "generation_model"),
            step_down_model=need("budget", "step_down_model"),
            grantee_daily_turns=int(limits.get("grantee_daily_turns", 40)),
            owner_daily_turns=int(limits.get("owner_daily_turns", 200)),
            notice_version=need("notice", "version"),
            notice_template=need("notice", "template"),
            consent_scope_version=need("notice", "consent_scope_version"),
            prompt_version=need("prompts", "version"),
            prompt_sha256=need("prompts", "sha256"),
            embed_model=embed.get("model", DEFAULT_EMBED_MODEL),
            embed_targets=tuple(embed.get("targets", ("unit",))),
            extract_untagged_claims=raw.get("guard", {}).get("extract_untagged_claims", False),
            ip_requests_per_minute=int(limits.get("ip_requests_per_minute", 60)),
            ip_burst=int(limits.get("ip_burst", 30)),
            ip_trusted_hops=int(limits.get("ip_trusted_hops", 1)),
        )
        cfg.validate(source)
        return cfg

    def validate(self, source: str = "config") -> None:
        problems = []
        if self.monthly_ceiling_usd <= 0:
            problems.append("monthly_ceiling_usd must be positive")
        if not 0 < self.step_down_at <= 1 or any(not 0 < a <= 1 for a in self.alert_levels):
            problems.append("alert levels and step_down_at must be fractions in (0, 1]")
        if self.grantee_daily_turns < 1 or self.owner_daily_turns < 1:
            problems.append("daily turn limits must be at least 1")
        if not set(self.embed_targets) <= {"record", "unit"} or not self.embed_targets:
            problems.append("embedding.targets must be a non-empty subset of record, unit")
        if len(self.prompt_sha256) != 64 or set(self.prompt_sha256) - set("0123456789abcdef"):
            problems.append("prompts.sha256 must be 64 hex characters")
        if "{contact}" not in self.notice_template:
            problems.append("notice.template must contain {contact}: the notice names the Owner's contact")
        if self.ip_requests_per_minute < 1 or self.ip_burst < 1 or self.ip_trusted_hops < 1:
            problems.append("limits.ip_requests_per_minute, ip_burst and ip_trusted_hops must be at least 1")
        if not isinstance(self.extract_untagged_claims, bool):
            problems.append("guard.extract_untagged_claims must be true or false")
        if not self.embed_model:
            problems.append("embedding.model is empty")
        if problems:
            raise OwnerConfigError(f"{source}: " + "; ".join(problems))

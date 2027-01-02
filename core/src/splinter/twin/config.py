"""Per-Owner configuration: `OwnerConfig.load(owner_id)` (spec §3.1).

The public repo holds this schema and two synthetic examples (core/config/owners/). A real
Owner's file is private and mounted on that Owner's service: it is read from the directory in
`SPLINTER_OWNER_CONFIG_DIR` (or the `config_dir` argument), one `<owner_id>.toml` per Owner.
"""

from __future__ import annotations

import os
import tomllib
import uuid
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

ENV_DIR = "SPLINTER_OWNER_CONFIG_DIR"
ENV_PACK = "SPLINTER_LANGUAGE_PACK"  # the pack as one mounted file, read instead of the folder the config names
DEFAULT_EMBED_MODEL = "BAAI/bge-m3"  # spec §12 item 5, until S9 decides on measured quality
EMBED_DIM = 1024  # the live columns are halfvec(1024)
EMBED_HOSTINGS = ("self_hosted", "api")  # S9 acceptance 4: "api" is refused unless both conditions below are on file


DEFAULT_CONVERSATION_CEILING_USD = 3.0  # S5: ten times a typical 10-turn conversation (about $0.15 to $0.30, spec §9), 4% of the $75 month


DEFAULT_PAIR_SAMPLING_RATE = 0.2


class OwnerConfigError(ValueError):
    pass


_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def long_date(iso: str) -> str:
    """"2028-12-31" as "31 December 2028", with our own month names so that the machine's locale does not change a notice."""
    day = date.fromisoformat(iso)
    return f"{day.day} {_MONTHS[day.month - 1]} {day.year}"


def _is_iso_date(value: object) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class BudgetSettings:
    """The part of an Owner's config that is read again on every turn (S5 acceptance 4): raising the ceiling
    in the mounted file lifts a pause on the next turn without a deploy or a restart."""

    monthly_ceiling_usd: float
    alert_levels: tuple[float, ...]
    step_down_at: float
    generation_model: str
    step_down_model: str
    conversation_ceiling_usd: float
    alert_email: str  # where the 50% and 80% mails go; the notice contact when the config names none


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
    study_ends: str  # ISO date: the study's last day, which the rating notice states
    # Prompts: version label and the sha256 of the language pack (`language_pack` below), which must match it; not checked without a pack
    prompt_version: str
    prompt_sha256: str
    # Embeddings: the model id is data, so changing it is a config change (spec S0 item 7)
    embed_model: str = DEFAULT_EMBED_MODEL
    embed_targets: tuple[str, ...] = ("unit",)  # spec §12 item 2: exchange units only at first
    # `[embedding] revision`: the Hugging Face commit the selection report pinned for `embed_model`. '' = unpinned, which a
    # strict service (`SPLINTER_REQUIRE_EMBEDDING_PIN=1`, set by the Cloud Run deploy) refuses (`store.embedding.embedder_for`).
    embed_revision: str = ""
    # Untagged-fact switch (spec S2, off by default): one extra independent claim-extraction call per
    # reply. Turn it on when the eval grader's rate on its sample exceeds the registered threshold.
    extract_untagged_claims: bool = False
    # S5 (added at the end): the most one conversation may spend, and the Owner's alert address ('' = contact_email)
    conversation_ceiling_usd: float = DEFAULT_CONVERSATION_CEILING_USD
    alert_email: str = ""

    # Per-IP request limit at the edge (spec §12 item 10), in memory per instance: tokens refill at
    # `ip_requests_per_minute`, a client may burst `ip_burst`; `ip_trusted_hops` counts the proxies in
    # front of the service that append to X-Forwarded-For (core/src/splinter/twin/ratelimit.py).
    ip_requests_per_minute: int = 60
    ip_burst: int = 30
    ip_trusted_hops: int = 1

    # S9 (added at the end), acceptance 4 and Open question 7: API-hosted embeddings are used only if every self-hosted
    # model lost the S9 selection AND the API's terms question is settled. `embed_hosting = "api"` is refused at load
    # unless `api_terms_settled` names the dated decision that settled the terms and `api_selection_report_sha256` is
    # the sha256 of the S9 selection report in which the self-hosted models lost. No API embedding client exists in
    # v0, so even then `store.embedding.embedder_for` refuses to build one.
    embed_hosting: str = "self_hosted"
    api_terms_settled: str = ""
    api_selection_report_sha256: str = ""

    # S7 (added at the end): the share of reviewable turns that get a second candidate for the Owner's pick-one-of-two
    # (spec §12 item 9: the Owner chose 20%). Logged with each pair as its sampling probability.
    pair_sampling_rate: float = DEFAULT_PAIR_SAMPLING_RATE

    # `[prompts] pack`: the folder of the Owner's language pack (`prompts.LanguagePack`), relative to this file's own folder or absolute.
    # '' = the shipped English and romanised Hindi texts and word lists. `[notice] language`: what `notice_template` is written in.
    language_pack: str = ""
    notice_language: str = "en"

    @property
    def budget(self) -> BudgetSettings:
        return BudgetSettings(self.monthly_ceiling_usd, self.alert_levels, self.step_down_at, self.generation_model,
                              self.step_down_model, self.conversation_ceiling_usd, self.alert_email or self.contact_email)

    @classmethod
    def load_budget(cls, owner_id: str, *, config_dir: str | os.PathLike | None = None) -> BudgetSettings:
        """The Owner's budget settings from the file as it is now (the whole file is parsed and validated, so a
        half-edited file is an `OwnerConfigError`, never a half-applied ceiling)."""
        return cls.load(owner_id, config_dir=config_dir).budget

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
        cfg = cls._from_dict(oid, raw, path.name)
        mounted = os.environ.get(ENV_PACK)
        if mounted and not cfg.language_pack:
            raise OwnerConfigError(f"{path.name}: {ENV_PACK} is set but [prompts] pack names no language pack, so it would be ignored unnoticed")
        return replace(cfg, language_pack=mounted or str(path.parent / cfg.language_pack)) if cfg.language_pack else cfg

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
            study_ends=need("notice", "study_ends"),
            prompt_version=need("prompts", "version"),
            prompt_sha256=need("prompts", "sha256"),
            embed_model=embed.get("model", DEFAULT_EMBED_MODEL),
            embed_targets=tuple(embed.get("targets", ("unit",))),
            embed_revision=str(embed.get("revision", "")),
            extract_untagged_claims=raw.get("guard", {}).get("extract_untagged_claims", False),
            conversation_ceiling_usd=float(budget.get("conversation_ceiling_usd", DEFAULT_CONVERSATION_CEILING_USD)),
            alert_email=str(budget.get("alert_email", "")),
            ip_requests_per_minute=int(limits.get("ip_requests_per_minute", 60)),
            ip_burst=int(limits.get("ip_burst", 30)),
            ip_trusted_hops=int(limits.get("ip_trusted_hops", 1)),
            pair_sampling_rate=float(raw.get("review", {}).get("pair_sampling_rate", DEFAULT_PAIR_SAMPLING_RATE)),
            embed_hosting=str(embed.get("hosting", "self_hosted")),
            api_terms_settled=str(embed.get("api_terms_settled", "")),
            api_selection_report_sha256=str(embed.get("api_selection_report_sha256", "")),
            language_pack=str(raw["prompts"].get("pack", "")),
            notice_language=str(raw["notice"].get("language", "en")),
        )
        cfg.validate(source)
        return cfg

    def validate(self, source: str = "config") -> None:
        problems = []
        if self.monthly_ceiling_usd <= 0:
            problems.append("monthly_ceiling_usd must be positive")
        if not 0 < self.step_down_at <= 1 or any(not 0 < a <= 1 for a in self.alert_levels):
            problems.append("alert levels and step_down_at must be fractions in (0, 1]")
        percents = [round(a * 100) for a in self.alert_levels]
        if len(set(percents)) != len(percents) or any(abs(a * 100 - p) > 1e-6 for a, p in zip(self.alert_levels, percents)):
            problems.append("alert levels must be distinct whole percents")
        if self.conversation_ceiling_usd <= 0:
            problems.append("conversation_ceiling_usd must be positive")
        if self.alert_email and "@" not in self.alert_email:
            problems.append("budget.alert_email must be an email address")
        from .pricing import PRICES_USD_PER_MTOK  # a model without a price cannot be metered: refuse it at load

        for key, model in (("generation_model", self.generation_model), ("step_down_model", self.step_down_model)):
            if model not in PRICES_USD_PER_MTOK:
                problems.append(f"budget.{key} {model!r} has no entry in the price table (pricing.py)")
        if self.grantee_daily_turns < 1 or self.owner_daily_turns < 1:
            problems.append("daily turn limits must be at least 1")
        if not set(self.embed_targets) <= {"record", "unit"} or not self.embed_targets:
            problems.append("embedding.targets must be a non-empty subset of record, unit")
        if len(self.prompt_sha256) != 64 or set(self.prompt_sha256) - set("0123456789abcdef"):
            problems.append("prompts.sha256 must be 64 hex characters")
        if "{contact}" not in self.notice_template:
            problems.append("notice.template must contain {contact}: the notice names the Owner's contact")
        if not _is_iso_date(self.study_ends):
            problems.append("notice.study_ends must be a quoted ISO date, such as \"2028-12-31\"")
        if self.ip_requests_per_minute < 1 or self.ip_burst < 1 or self.ip_trusted_hops < 1:
            problems.append("limits.ip_requests_per_minute, ip_burst and ip_trusted_hops must be at least 1")
        if not 0.0 <= self.pair_sampling_rate <= 1.0:
            problems.append("review.pair_sampling_rate must be a probability between 0 and 1")
        if not isinstance(self.extract_untagged_claims, bool):
            problems.append("guard.extract_untagged_claims must be true or false")
        if not self.embed_model:
            problems.append("embedding.model is empty")
        if self.embed_revision and (len(self.embed_revision) != 40 or set(self.embed_revision) - set("0123456789abcdef")):
            problems.append("embedding.revision must be a 40-character lowercase hex Hub commit (the selection report's revision), not a branch or tag")
        if self.embed_hosting not in EMBED_HOSTINGS:
            problems.append(f"embedding.hosting must be one of {', '.join(EMBED_HOSTINGS)}")
        elif self.embed_hosting == "api":
            sha = self.api_selection_report_sha256
            if not self.api_terms_settled.strip():
                problems.append("embedding.hosting = \"api\" needs embedding.api_terms_settled: the dated decision that settled "
                                "the API's terms (spec Open question 7)")
            if len(sha) != 64 or set(sha) - set("0123456789abcdef"):
                problems.append("embedding.hosting = \"api\" needs embedding.api_selection_report_sha256: the sha256 of the S9 "
                                "selection report in which every self-hosted model lost (spec S9 acceptance 4)")
        if problems:
            raise OwnerConfigError(f"{source}: " + "; ".join(problems))

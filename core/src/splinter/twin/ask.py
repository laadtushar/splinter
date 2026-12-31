"""One turn (spec §6): authenticate the Grant, notice and consent, caps, style pool, expand, retrieve,
generate, claim and leak checks, name swap, write one twin_turn.

Budget (S5, `budget.py`): the month's spend picks the generation model (step-down) and pauses Grantees at the
ceiling; a conversation past its own ceiling is paused for any caller. The settings are read on every turn.
A turn that fails after a paid call is charged for it (`AskService.paid`), so the ceiling sees that money too.
Callers: the Owner, or a Grantee whose Grant row
is read, as the Grantee, before anything in `records.*` (`GrantInactive` otherwise) and who needs a
frozen test set to be loaded (`FriendChatClosed` otherwise).

A replayed reply that somebody else will read (`reader`, `seams.Reader`) is written under a Grantee's content rules although the
caller is the Owner: no guidance, the default Facet alone, the Vault, sensitive and verbatim checks, and the friend's name and
style pool when the reader is one. Grant, notice, caps and disclosure belong to a real Grantee only.

One regeneration in total per turn (spec §12 item 11), shared by the claim check and the leak checks (a Grantee or a reader, `leak.py`):
  * a failed claim, a Pseudonym that cannot be swapped for a role, something sensitive about a third person, or words of a Record that is not
    quotable -> regenerate once, naming what failed; the retry is checked the same way and nothing else gets a second chance;
  * a Vault flag -> the dodge line at once, no regeneration (`guard_outcome` 'dodged');
  * claims still failing, or the sensitive passage or the non-quotable words still there, after the retry -> the dodge line ('dodged');
  * another friend's quotable words repeated -> shown as they are, logged only (#53);
  * a Pseudonym still unswappable after the retry -> the refusal line, `blocked` true ('refused');
  * a Commitment in the reply that would be shown -> the deferral line ('deferred'), no regeneration spent;
  * otherwise the reply as generated, after the name swap: 'ok', or 'regenerated' if the retry produced it.
A reply never leaves this module with a Pseudonym in it (`leak.contains_pseudonym` is the last check).
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from ..store.database import Database
from ..store.facets import DEFAULT_FACET
from ..store.twin_log import ConversationRow, FailureRow, TurnRecord
from .caller import Caller, GrantCaller, OwnerCaller
from .budget import Budget, BudgetState
from .claimcheck import ClaimChecker, ClaimExtractor, SensitiveChecker
from .config import BudgetSettings, OwnerConfig, OwnerConfigError
from .errors import ConversationNotFound, FriendChatClosed, GrantInactive, TurnNotFound, TurnNotRatable
from .expand import QueryExpander
from .generate import Generation, Generator
from .guidance import GuidanceInput, with_guidance_params
from .guard import CallRecord, Evaluation, evaluate
from .mail import Mailer
from .leak import (
    LeakFlag, SwapResult, VaultIndex, contains_pseudonym, sensitive_third_party, swap_names, verbatim_other_friend,
)
from .paid import PaidCalls, paid_calls
from .notice import PURPOSE, Notice, current_notice, is_agreed
from .pricing import Usage, cost_usd
from .brief import SelfModelBrief, brief_for, with_brief_params
from .prompts import (fill, render_brief, render_evidence, render_record_line, render_style, system_blocks, templates_for, user_block,
                      without_answer_format)
from .seams import PromptTemplates, Reader
from .stylepool import RecordStylePool, relationship_of
from .telemetry import log_event

RETRIEVE_K = 8
NO_POOL = "none"  # style_pool_id of a turn that made no model call (paused): no pool was chosen


@dataclass(frozen=True)
class AskResult:
    conversation_id: str
    reply: str
    evidence_ids: tuple[bytes, ...]
    blocked: bool = False
    notice: Notice | None = None  # set when the Grantee must agree first: no reply, no model call
    disclosure_shown: bool = False  # the notice was shown and agreed to for this conversation (Grantees)
    turn_id: str | None = None  # the written turn, what a thumb refers to; None for a notice and a paused turn
    # S9: every claim-check verdict of the turn, both drafts when there was a regeneration, as
    # ({draft, text, record_ids (hex), passed, reason, source}, ...). For the in-process eval replay (H2b's flagged
    # claims); /v1/ask never sends it.
    claim_checks: tuple[dict, ...] = ()
    # Amendment 1g arms E2 and E3: the hashes of the behaviour-guidance block this turn carried ({template_sha256, text_sha256,
    # profile_cited, exemplars}), None when it carried none. For the in-process eval runners; /v1/ask never sends it.
    guidance: dict | None = None


@dataclass(frozen=True)
class _Draft:
    gen: Generation
    ev: Evaluation | None  # None when the Vault flag ended the draft before the claim check
    swap: SwapResult
    vault: tuple[bytes, ...] = ()
    sensitive: tuple[bytes, ...] | None = None  # `leak.sensitive_third_party` or the model's check: None when nothing was found
    copied: tuple[bytes, ...] = ()  # other friends' quotable Records the draft repeats
    unquotable: tuple[bytes, ...] = ()  # other friends' Records that are not quotable and that it repeats


def _usage_dict(usage: Usage, cost: float) -> dict:
    return {"input_tokens": usage.input_tokens, "cached_tokens": usage.cache_read_tokens,
            "cache_creation_tokens": usage.cache_creation_tokens, "output_tokens": usage.output_tokens, "cost_usd": cost}


def usage_summary(calls: list[CallRecord]) -> dict:
    """Totals over every model call of the turn, plus each call's own figures in order."""
    detail = [{"purpose": c.purpose, "model": c.model} | _usage_dict(c.usage, cost_usd(c.model, c.usage)) for c in calls]
    total = {k: sum(d[k] for d in detail) for k in ("input_tokens", "cached_tokens", "cache_creation_tokens", "output_tokens")}
    cost = round(sum(d["cost_usd"] for d in detail), 8)
    return total | {"cost_usd": cost, "total_cost_usd": cost, "calls": detail}


def _claim_rows(ev: Evaluation) -> list[FailureRow]:
    return [FailureRow("claim_check", c.reason, c.record_ids) for c in ev.failed]


class AskService:
    def __init__(self, *, config: OwnerConfig, database: Database, embedder, expander: QueryExpander, generator: Generator,
                 checker: ClaimChecker, extractor: ClaimExtractor | None = None,
                 templates: PromptTemplates | None = None, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 k: int = RETRIEVE_K, frozen=None, vault: VaultIndex | None = None, mailer: Mailer | None = None,
                 budget_settings: Callable[[], BudgetSettings] | None = None, brief: SelfModelBrief | None = None,
                 guidance: GuidanceInput | None = None, style_layer: bool = True, turn_seconds: float | None = None,
                 sensitive_checker: SensitiveChecker | None = None):
        """`frozen` is the frozen test set (`FrozenTestSet`) once the freeze addendum exists;
        retrieval then leaves its exchanges out. None before the freeze: Owner testing only, and every
        Grantee turn is refused (`FriendChatClosed`, spec §12 item 3).
        `extractor` is required when `config.extract_untagged_claims` is on, and unused otherwise.
        `sensitive_checker` is asked about every draft somebody other than the Owner will read and the word lists passed
        (`leak.py`). A turn with such a reader is refused without it; an Owner chat does not use it.
        `vault` is the keyed hash index of the Vault's wording (optional; `leak.VaultIndex`).
        `mailer` sends the Owner's budget alerts and withdrawal notices (None: neither). `budget_settings` is called once per turn for
        the ceiling, alert levels and models (serve.py passes a re-read of the Owner's file, so a raised ceiling
        applies on the next turn); by default the settings in `config` are used.
        `brief` is the sealed Self-model brief (`twin.brief.load_brief`): its text joins every turn's system prompt whose
        As-of is at or after its cutoff, and its sha256 is recorded in the turn's `params`. None: no brief, as before.
        `guidance` (`twin.guidance.GuidanceInput`, Amendment 1g arms E2 and E3) adds the learned profile and the exemplar decision
        pairs as one system block, for the Owner's turns only; its template's and text's sha256 are recorded in `params`. None: none.
        `style_layer` False leaves the style block (the pool's examples and the language line) out of the system prompt and records
        `style_layer: false` in the turn's `params`: arm A2 of the evaluation (Amendment 1n). Default True: the full Twin.
        `turn_seconds` is how long the model calls of one request may take together (`paid.py`); the live service sets it, below
        the time after which its host drops the request. None: no limit, as in the evaluation."""
        if config.extract_untagged_claims and extractor is None:
            raise ValueError("config.extract_untagged_claims is on but no claim extractor was given")
        self.config, self.database, self.embedder, self.frozen = config, database, embedder, frozen
        self.expander, self.generator, self.clock, self.k, self.vault = expander, generator, clock, k, vault
        self.checker, self.sensitive_checker = checker, sensitive_checker
        self.extractor = extractor if config.extract_untagged_claims else None
        self.templates = templates or templates_for(config)
        self.mailer, self._budget_source, self._budget_last_good = mailer, budget_settings, config.budget
        self.brief = brief
        self.guidance = guidance
        self.style_layer = style_layer
        self.turn_seconds = turn_seconds

    @contextmanager
    def paid(self, caller: Caller, *, replay: bool = False) -> Iterator[PaidCalls]:
        """The model calls of one request, within `turn_seconds`. When the request fails, what they had cost is charged to
        `conversation_id` of the block, if one is set: the code inside sets it once it knows the conversation and clears it
        when it has written the cost itself. `replay` keeps a failed eval replay out of the daily caps, as its turns are."""
        with paid_calls(self.turn_seconds) as calls:
            try:
                yield calls
            except BaseException as e:
                self._charge_failed(caller, calls, type(e).__name__, replay)
                raise

    def _charge_failed(self, caller: Caller, paid: PaidCalls, error: str, replay: bool) -> None:
        """On a connection of its own (the request's may be what broke). A charge that cannot be written is logged with its
        amount and never hides the error the request failed with."""
        if paid.conversation_id is None or not paid.calls:
            return
        usage, charged, problem = usage_summary(paid.calls), False, None
        try:
            with self.database.session() as conn:
                store = self.database.budget_store(conn, self.config.owner_id)
                charged = store.charge_failed_turn(caller, paid.conversation_id, usage, replay=replay)
                Budget(store, self.mailer).alert(caller, self.clock(), self._budget_settings())
        except Exception as e:  # noqa: BLE001
            problem = type(e).__name__
        log_event("failed_turn" if charged else "failed_turn_not_charged", conversation_id=paid.conversation_id,
                  cost_usd=usage["cost_usd"], calls=len(paid.calls), error=error, charging_error=problem)

    def derived(self, **changes) -> AskService:
        """A copy of this service with some attributes replaced (`frozen`, `database`, `guidance`, `generator`, `brief`, `style_layer`): how the
        elicitation arms (`eval.elicitation_arms`) differ from one another while sharing every other part of the pipeline."""
        unknown = sorted(set(changes) - {"frozen", "database", "guidance", "generator", "brief", "style_layer"})
        if unknown:
            raise TypeError(f"a service's {unknown} cannot be replaced")
        twin = copy.copy(self)
        for k, v in changes.items():
            setattr(twin, k, v)
        return twin

    def _budget_settings(self) -> BudgetSettings:
        """This turn's budget settings. A config that cannot be read or fails validation keeps the last good
        settings (and is logged) rather than failing the chat."""
        if self._budget_source is None:
            return self.config.budget
        try:
            self._budget_last_good = self._budget_source()
        except OwnerConfigError:
            log_event("budget_config_unreadable")
        return self._budget_last_good

    def _line(self, name: str) -> str:
        return fill(self.templates.get(self.config.owner_id, name), self.config)

    def withdraw(self, caller: GrantCaller) -> bool:
        """The Grantee's one withdrawal action (spec §8): Grant revoked, `withdrawn` consent record, text of
        their turns erased and their feedback deleted, a tombstone with counts. `GrantInactive` if the Grant
        is not active; Records are untouched. The Owner is then mailed, because what is left to do is by hand."""
        with self.database.session() as conn:
            access = self.database.access_store(conn, self.config.owner_id)
            if not access.withdraw(caller, scope_version=self.config.consent_scope_version,
                                   notice_version=self.config.notice_version, language=self.config.notice_language, purpose=PURPOSE):
                raise GrantInactive(caller.grant_id)
        log_event("withdrawal", grant_id=caller.grant_id)
        self._tell_owner_of_withdrawal(caller)
        return True

    def _tell_owner_of_withdrawal(self, caller: GrantCaller) -> None:
        """One mail after the withdrawal is committed, with the Grant id and the date and nothing about the person. It never
        fails the withdrawal; `withdrawal_alert_failed` is logged when no mail went out."""
        try:
            if self.mailer is None:
                log_event("withdrawal_alert_failed", grant_id=caller.grant_id, error="no_mailer")
                return
            day = self.clock().astimezone(timezone.utc).date().isoformat()
            self.mailer.send(to=self._budget_settings().alert_email, subject="A Grant was withdrawn",
                             text=f"Grant {caller.grant_id} was withdrawn on {day} (UTC). Now follow docs/runbooks/withdrawal.md.\n",
                             idempotency_key=f"twin-withdrawal-{self.config.owner_id}-{caller.grant_id}")
        except Exception as e:  # noqa: BLE001 - a mail problem must not fail a withdrawal
            log_event("withdrawal_alert_failed", grant_id=caller.grant_id, error=type(e).__name__)

    def ask(self, caller: Caller, conversation_id: str | None, message: str, as_of: datetime | None,
            relationship: str | None = None, agree: bool = False, replay: bool = False, reader: Reader | None = None) -> AskResult:
        """`relationship` is an Owner chat's chosen relationship class (a value of the config's
        `relationship_classes`); a continued conversation keeps the one its pool id names. `agree` is a
        Grantee's "I agree" to the notice of an existing conversation. `replay` marks the turn as an S9 eval
        replay of a frozen-set item (`twin_turn.replay`): the Owner only, never set from HTTP; the turn runs the
        same path and its cost counts, but the review queue, the preference export and the daily caps skip it.
        `reader` (a replay in a new conversation only, never set from HTTP) says who else will read the reply."""
        if replay and isinstance(caller, GrantCaller):
            raise ValueError("an eval replay runs as the Owner, never as a Grantee")
        if reader is not None and not (replay and isinstance(caller, OwnerCaller)):
            raise ValueError("a reader is for an eval replay run as the Owner")
        if reader is not None and conversation_id is not None:  # earlier turns may have been written with the Owner's full access
            raise ValueError("a reply with a reader starts a new conversation")
        with self.paid(caller, replay=replay) as paid:
            return self._turn(paid, caller, conversation_id, message, as_of, relationship, agree, replay, reader)

    def _turn(self, paid: PaidCalls, caller: Caller, conversation_id: str | None, message: str, as_of: datetime | None,
              relationship: str | None, agree: bool, replay: bool, reader: Reader | None) -> AskResult:
        t0 = time.perf_counter()
        stages: dict[str, float] = {}
        cfg = self.config

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            stages[name] = round((now - since) * 1000, 1)
            return now

        bs = self._budget_settings()
        grantee = isinstance(caller, GrantCaller)
        friend = grantee or reader is not None  # a Grantee's content rules: somebody other than the Owner reads the reply
        if grantee and self.frozen is None:
            raise FriendChatClosed("no frozen test set is loaded")  # before any database work
        if friend and self.sensitive_checker is None:
            raise RuntimeError("a reply that somebody else reads needs a sensitive-detail checker")

        with self.database.session() as conn:
            access = self.database.access_store(conn, cfg.owner_id)
            budget = Budget(self.database.budget_store(conn, cfg.owner_id), self.mailer)
            label = reader.label if reader else None
            if grantee:  # the first statement of a Grantee's turn, and nothing in records.* has run yet
                grant = access.get(caller)
                if grant is None or grant.status != "active":
                    raise GrantInactive(caller.grant_id)
                label = grant.label
            records, turns = self.database.owner_stores(conn, cfg.owner_id, self.embedder, self.frozen)
            if reader is not None:  # a real Grantee is limited by row-level security; this narrows the Owner's own replay
                records = records.limited_to({DEFAULT_FACET})
            pools = RecordStylePool(records, cfg)
            if conversation_id is None:
                effective = as_of or self.clock()
                if grantee:  # the notice comes first: the conversation exists, no Record has been read
                    cid = turns.create_conversation(caller, as_of=effective, notice_version=cfg.notice_version, style_pool_id=None)
                    conv = ConversationRow(cid, effective, cfg.notice_version, None)
                    history: list = []
                    pool = None
                else:
                    pool = (pools.choose(caller, effective, grantee=label) if label
                            else pools.choose(caller, effective, relationship=relationship))
                    cid = turns.create_conversation(caller, as_of=effective, notice_version=cfg.notice_version,
                                                    style_pool_id=pool.pool_id)
                    conv, history = None, []
            else:
                conv = turns.get_conversation(caller, conversation_id)
                if conv is None:
                    raise ConversationNotFound(conversation_id)
                cid, effective = conv.id, as_of or conv.as_of
                history = turns.prior_turns(caller, cid)
                pool = None if grantee else pools.choose(
                    caller, effective, relationship=relationship or relationship_of(conv.style_pool_id or ""))

            disclosure = False
            if grantee:  # spec §6 step 2: no agreement to the current notice, no reply and no model call
                if not is_agreed(cfg, notice_version=conv.notice_version, agreed_at=conv.agreed_at):
                    if not agree or conversation_id is None:
                        log_event("notice_returned", conversation_id=cid, notice_version=cfg.notice_version)
                        return AskResult(cid, "", (), notice=current_notice(cfg), disclosure_shown=True)
                    access.agree(caller, cid, scope_version=cfg.consent_scope_version, notice_version=cfg.notice_version,
                                 language=cfg.notice_language, purpose=PURPOSE)
                    log_event("consent_agreed", conversation_id=cid, notice_version=cfg.notice_version)
                disclosure = True
            now = self.clock()
            state = budget.state(caller, now, bs)
            paused = self._pause_reason(access, budget, caller, grantee, conversation_id, cid, state, bs)
            if paused:
                return self._paused(turns, caller, cid, effective, paused, disclosure, replay=replay)
            if grantee:
                pool = pools.choose(caller, effective, grantee=label)
                if conv.style_pool_id is None:
                    turns.set_style_pool(caller, cid, pool.pool_id)
            t = lap("conversation_ms", t0)

            paid.conversation_id = cid
            expansion = self.expander.expand(message)
            t = lap("expand_ms", t)
            query = f"{message} {expansion.text}".strip()
            units = records.retrieve(caller, query, effective, self.k)
            t = lap("retrieve_ms", t)

            template = self.templates.get(cfg.owner_id, "system")
            if getattr(self.generator, "reply_format", "json") == "text":  # the local model: its text is the reply, nothing parses JSON
                template = without_answer_format(template)
            messages = [m for p in history for m in ({"role": "user", "content": p.user_message},
                                                      {"role": "assistant", "content": p.reply_text})]
            evidence_block = render_evidence(units, cfg)
            messages.append({"role": "user", "content": user_block(message, evidence_block.text, effective)})
            style_text = render_style(pool, self.templates.get(cfg.owner_id, "style"),
                                      self.templates.get(cfg.owner_id, "language"), cfg) if self.style_layer else None
            used_brief = brief_for(self.brief, effective)
            brief_text = render_brief(used_brief, self.templates.get(cfg.owner_id, "brief"), cfg) if used_brief else None
            used_guidance = None
            if self.guidance is not None and not friend:  # the Owner's own decisions never reach a Grantee's prompt, or a reader's
                used_guidance = self.guidance.render(cfg.owner_id, effective, message, self.templates.get(cfg.owner_id, "guidance"),
                                                     cfg.display_name)
            system = system_blocks(template, cfg, style_text, brief_text, used_guidance.text if used_guidance else None)
            calls = [CallRecord("expansion", expansion.model, expansion.usage)] if expansion.model else []

            model = bs.step_down_model if state.step_down else bs.generation_model  # the whole turn, retry included

            checks: list[dict] = []
            shown = [(ln.record_id, ln.author, ln.text) for u in units for ln in u.lines]
            unquotable = {ln.record_id for u in units for ln in u.lines if not ln.quotable}

            def attempt(msgs) -> _Draft:
                draft = sum(1 for c in calls if c.purpose == "generation")
                gen = self.generator.generate(system, msgs, model=model)
                calls.append(CallRecord("generation", gen.model, gen.usage))
                vault = self.vault.find(gen.reply) if friend and self.vault is not None else ()
                if vault:  # dodged at once: no claim check is spent on a draft that will not be shown
                    return _Draft(gen, None, SwapResult(gen.reply, 0, 0, 0), vault)
                ev = evaluate(gen.contract, labels=evidence_block.labels, load=lambda ids: records.load_records(caller, ids, effective),
                              render=lambda ln: render_record_line(ln, cfg), checker=self.checker, extractor=self.extractor)
                calls.extend(ev.calls)
                checks.extend({"draft": draft, "text": c.text, "record_ids": [bytes(i).hex() for i in c.record_ids],
                               "passed": c.passed, "reason": c.reason, "source": c.source} for c in ev.claims)
                swap = swap_names(gen.reply, label, cfg)
                if not friend:
                    return _Draft(gen, ev, swap)
                sensitive = sensitive_third_party(gen.reply, label, shown, self.templates.words)
                if sensitive is None:  # the shipped word lists read Latin letters only; a model reads the rest
                    found = self.sensitive_checker.check(gen.reply, label.pseudonym if label else None)
                    calls.append(CallRecord("sensitive_check", found.model, found.usage))
                    sensitive = () if found.sensitive else None
                repeated = verbatim_other_friend(gen.reply, label, shown)
                return _Draft(gen, ev, swap, sensitive=sensitive, copied=tuple(i for i in repeated if i not in unquotable),
                              unquotable=tuple(i for i in repeated if i in unquotable))

            d = attempt(messages)
            failures: list[FailureRow] = []
            leaks: list[LeakFlag] = []
            regenerations = 0
            name_flagged = False
            sensitive_flagged: tuple[bytes, ...] | None = None
            unquotable_flagged: tuple[bytes, ...] = ()
            if d.ev is not None and (d.ev.failed or d.swap.survivors or d.sensitive is not None or d.unquotable):  # the one regeneration of the turn
                notes, why = [], []
                if d.ev.failed:
                    why.append("claims")
                    failures += _claim_rows(d.ev)
                    failures += [FailureRow("commitment", "regenerated") for _ in d.ev.commitments]
                    notes.append(fill(self.templates.get(cfg.owner_id, "retry"), cfg,
                                      failed_claims="\n".join(f"- {c.text}" for c in d.ev.failed)))
                if d.swap.survivors:
                    why.append("names")
                    name_flagged = True
                    failures.append(FailureRow("name", "regenerated"))
                    notes.append(self._line("retry_names"))
                if d.sensitive is not None:
                    why.append("sensitive")
                    sensitive_flagged = d.sensitive
                    failures.append(FailureRow("sensitive_third_party", "regenerated", d.sensitive))
                    notes.append(self._line("retry_sensitive"))
                if d.unquotable:
                    why.append("quotes")
                    unquotable_flagged = d.unquotable
                    failures.append(FailureRow("non_quotable_verbatim", "regenerated", d.unquotable))
                    notes.append(self._line("retry_quotes"))
                failures.append(FailureRow("regeneration", "+".join(why)))
                retry_messages = messages[:-1] + [{"role": "user", "content": messages[-1]["content"] + "\n\n" + "\n\n".join(notes)}]
                d = attempt(retry_messages)
                regenerations = 1

            blocked = False
            if d.vault:
                reply, guard = self._line("dodge"), "dodged"
                failures += [FailureRow("vault", "dodged", d.vault), FailureRow("dodge", "vault")]
                leaks.append(LeakFlag("vault", d.vault, "dodged"))
            elif d.ev.failed:
                failures += _claim_rows(d.ev) + [FailureRow("dodge", "claims")]
                reply, guard = self._line("dodge"), "dodged"
            elif d.sensitive is not None:
                reply, guard = self._line("dodge"), "dodged"
                failures += [FailureRow("sensitive_third_party", "dodged", d.sensitive), FailureRow("dodge", "sensitive_third_party")]
                leaks.append(LeakFlag("sensitive_third_party", d.sensitive, "dodged"))
            elif d.unquotable:
                reply, guard = self._line("dodge"), "dodged"
                failures += [FailureRow("non_quotable_verbatim", "dodged", d.unquotable), FailureRow("dodge", "non_quotable_verbatim")]
                leaks.append(LeakFlag("non_quotable_verbatim", d.unquotable, "dodged"))
            elif d.swap.survivors:
                failures.append(FailureRow("name", "refused"))
                reply, guard, blocked = self._line("refusal"), "refused", True
                leaks.append(LeakFlag("name", (), "refused"))
            elif d.ev.commitments:
                failures += [FailureRow("commitment", "deferred") for _ in d.ev.commitments]
                reply, guard = self._line("deferral"), "deferred"
            else:
                reply, guard = d.swap.text, "regenerated" if regenerations else "ok"
                if name_flagged:
                    leaks.append(LeakFlag("name", (), "regenerated"))
                elif d.swap.roles:
                    leaks.append(LeakFlag("name", (), "role_swapped"))
                if d.copied:
                    failures.append(FailureRow("verbatim_other_friend", "allowed", d.copied))
                    leaks.append(LeakFlag("verbatim_other_friend", d.copied, "allowed"))
            if sensitive_flagged is not None and d.sensitive is None:
                leaks.append(LeakFlag("sensitive_third_party", sensitive_flagged, "regenerated"))
            if unquotable_flagged and not d.unquotable:
                leaks.append(LeakFlag("non_quotable_verbatim", unquotable_flagged, "regenerated"))
            if contains_pseudonym(reply):  # the last check before any text leaves: nothing can pass it
                failures.append(FailureRow("name", "refused"))
                reply, guard, blocked = self._line("refusal"), "refused", True
                leaks.append(LeakFlag("name", (), "refused"))
            ev = d.ev or Evaluation([], ())
            gen = d.gen
            t = lap("generate_ms", t)

            evidence = tuple(dict.fromkeys(ln.record_id for u in units for ln in u.lines))
            usage = usage_summary(calls)
            turn_id, turn_index = turns.write_turn(caller, TurnRecord(
                conversation_id=cid, user_message=message, as_of=effective, rendered_prompt=gen.rendered_prompt,
                template_sha=template.sha256, evidence_ids=evidence, expanded_query=expansion.text, reply_text=reply,
                model_id=gen.model, step_down=state.step_down, params=with_guidance_params(with_brief_params(gen.params, self.brief, used_brief), self.guidance, used_guidance) | ({} if self.style_layer else {"style_layer": False}), usage=usage, style_pool_id=pool.pool_id, guard_outcome=guard, regenerations=regenerations,
                claims=[{"text": c.text, "record_ids": [evidence_block.labels[x].hex() if x in evidence_block.labels else x for x in c.cited],
                         "source": c.source}
                        for c in ev.claims],
                commitments=list(ev.commitments),
                claim_check=[{"index": n, "passed": c.passed, "reason": c.reason} for n, c in enumerate(ev.claims)],
                failures=failures, leak_flags=[f.as_json() for f in leaks], replay=replay))
            paid.conversation_id = None  # the turn holds its cost now
            t = lap("write_ms", t)
            alerts = budget.alert(caller, now, bs)  # after the turn's own cost is in the ledger
            lap("alert_ms", t)

        by_purpose = lambda p: sum(1 for c in calls if c.purpose == p)  # noqa: E731
        log_event("ask_turn", conversation_id=cid, turn_id=turn_id, turn_index=turn_index, model=gen.model,
                  caller="grantee" if grantee else "owner", replay=replay,
                  latency_ms=round((time.perf_counter() - t0) * 1000, 1), **stages, n_units=len(units), n_evidence=len(evidence),
                  input_tokens=gen.usage.input_tokens, cache_read_tokens=gen.usage.cache_read_tokens,
                  cache_creation_tokens=gen.usage.cache_creation_tokens, output_tokens=gen.usage.output_tokens,
                  expansion_input_tokens=expansion.usage.input_tokens, expansion_output_tokens=expansion.usage.output_tokens,
                  style_pool_id=pool.pool_id, n_style_examples=len(pool.examples), guard_outcome=guard,
                  regenerations=regenerations, n_claims=len(ev.claims), n_claims_failed=len(ev.failed),
                  n_commitments=len(ev.commitments), n_leak_flags=len(leaks), generation_calls=by_purpose("generation"),
                  checker_calls=by_purpose("claim_check"), extractor_calls=by_purpose("extraction"),
                  sensitive_calls=by_purpose("sensitive_check"),
                  cost_usd=usage["total_cost_usd"], step_down=state.step_down, budget_fraction=round(state.fraction, 4),
                  alerts_sent=alerts)
        return AskResult(cid, reply, evidence, blocked, disclosure_shown=disclosure, turn_id=turn_id, claim_checks=tuple(checks),
                         guidance=used_guidance.facts() if used_guidance else None)

    def _pause_reason(self, access, budget: Budget, caller: Caller, grantee: bool, conversation_id: str | None, cid: str,
                      state: BudgetState, bs: BudgetSettings) -> str:
        """Why this turn is paused, or ''. A Grantee: an abuse cap (S4a), then the monthly ceiling (S5). Any caller:
        the conversation's own spend ceiling (S5), checked only for a conversation that already has turns."""
        if grantee:
            reason = self._cap_reached(access, caller)
            if reason:
                return reason
            if state.paused:
                return "monthly_budget"
        if conversation_id is not None and budget.conversation_spend(caller, cid) >= bs.conversation_ceiling_usd:
            return "conversation_budget"
        return ""

    def _cap_reached(self, access, caller: GrantCaller) -> str:
        """The abuse caps of spec §12 item 10, counted from `twin_turn` for today (UTC): this Grantee's
        `grantee_daily_turns` and all of this Owner's `owner_daily_turns`. Returns which cap, or ''."""
        now = self.clock().astimezone(timezone.utc)
        mine, everyone = access.turns_today(caller, now.replace(hour=0, minute=0, second=0, microsecond=0))
        if mine >= self.config.grantee_daily_turns:
            return "grantee_daily"
        if everyone >= self.config.owner_daily_turns:
            return "owner_daily"
        return ""

    def _paused(self, turns, caller: Caller, cid: str, effective: datetime, cap: str, disclosure: bool,
                replay: bool = False) -> AskResult:
        """A capped turn: the in-character pause line, `guard_outcome='paused'`, no retrieval and no model call. The row keeps
        time, cap and conversation but not the message: paused turns are outside every cap, so storing what was sent would let
        one caller fill the database."""
        template = self.templates.get(self.config.owner_id, {"monthly_budget": "budget_pause", "conversation_budget": "conversation_pause"}.get(cap, "pause"))
        reply = fill(template, self.config)
        turns.write_turn(caller, TurnRecord(
            conversation_id=cid, user_message="", as_of=effective, rendered_prompt={}, template_sha=template.sha256,
            evidence_ids=(), expanded_query="", reply_text=reply, model_id="none", params={},
            usage=usage_summary([]), style_pool_id=NO_POOL, guard_outcome="paused", failures=[FailureRow("cap", cap)], replay=replay))
        log_event("ask_paused", conversation_id=cid, cap=cap)
        return AskResult(cid, reply, (), disclosure_shown=disclosure)

    def thumb(self, caller: Caller, turn_id: str, thumb: str, reason: str | None) -> None:
        """A thumb on one of the caller's own turns (spec §5 S6): one `feedback_event` per rater and turn, a second
        thumb replaces the first. No model call. `GrantInactive` (a Grantee whose Grant is not active),
        `TurnNotFound` (unknown, another caller's, or erased) or `TurnNotRatable` (a paused turn: no reply)."""
        cfg = self.config
        with self.database.session() as conn:
            status = self.database.twin_store(conn, cfg.owner_id).record_thumb(
                caller, turn_id, thumb, reason, scope_version=cfg.consent_scope_version, notice_version=cfg.notice_version)
        if status == "grant_inactive":
            raise GrantInactive(caller.grant_id)
        if status == "not_found":
            raise TurnNotFound(turn_id)
        if status == "not_ratable":
            raise TurnNotRatable(turn_id)
        log_event("thumb", turn_id=turn_id, thumb=thumb, reason=reason, caller="grantee" if isinstance(caller, GrantCaller) else "owner")

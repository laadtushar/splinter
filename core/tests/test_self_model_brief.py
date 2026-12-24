"""The Self-model brief's builder (`eval.self_model_brief`): inputs, the post-T refusal, the cap, the seal and the CLI.
Synthetic Records only; the Anthropic client is a fake and no test calls the API."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from splinter.eval import self_model_brief as smb
from splinter.eval.questions import CostCapReached
from splinter.eval.testset import Candidate, FrozenTestSet, manifest_hash
from splinter.twin.brief import BriefError, load_brief, meta_path, text_sha256
from file_modes import owner_only

REPO = Path(__file__).resolve().parents[2]
T = "2026-05"
CANARY = "post-cutoff-canary-zebra"
BRIEF = ("Values: they care about being straightforward and usually put people before plans.\n"
         "How they decide: they sleep on big choices and sometimes ask one trusted person.\n"
         "If-then patterns: when asked for a favour they cannot do, they say so and offer something smaller.\n"
         "Manner: short, dry, mixes two languages.")
NOW = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)


def cand(n: int, month: str = "2026-03", *, text: str | None = None, author: str = "owner", quotable: bool = True,
         vault: tuple = (), channel: str = "whatsapp") -> Candidate:
    day = 1 + n % 27
    return Candidate(f"{n:064x}", datetime.fromisoformat(f"{month}-{day:02d}T10:00:00+00:00"), channel, "friend", "casual_chat", quotable,
                     vault, text if text is not None else f"synthetic owner line number {n} about tea", f"th{n // 5}", n, author)


class FakeBrief:
    """`client.messages.create(**kw)` for the brief's two prompts (told apart by their schemas); records every call."""

    def __init__(self, *, points=("they usually answer plainly", "they sometimes joke when tense"), brief=BRIEF, usage=(2000, 300)):
        self.calls, self.points, self.brief, self.usage = [], list(points), brief, usage
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        props = kw["output_config"]["format"]["schema"]["properties"]
        body = {"points": self.points} if "points" in props else {"brief": self.brief}
        text = body if isinstance(body, str) else json.dumps(body)
        u = SimpleNamespace(input_tokens=self.usage[0], cache_read_input_tokens=0, cache_creation_input_tokens=0, output_tokens=self.usage[1])
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", usage=u, model=kw["model"])

    def prompts(self) -> str:
        return "\n".join(c["messages"][0]["content"] for c in self.calls)


def write_world(tmp: Path, cands: list[Candidate], *, test_item: Candidate | None = None, neighbour: Candidate | None = None):
    """records.jsonl in the freeze builder's shape and a frozen manifest that names a test item and its neighbour."""
    rec = tmp / "records.jsonl"
    rec.write_text("".join(json.dumps({
        "content_hash": c.content_hash, "event_date": c.event_date.isoformat(), "channel": c.channel, "relationship_class": c.relationship_class,
        "style_pool": c.style_pool, "quotable": c.quotable, "vault_kinds": list(c.vault_kinds), "text": c.text, "thread": c.thread,
        "order": c.order, "author": c.author}) + "\n" for c in cands), encoding="utf-8")
    item = {"kind": "style_pairwise", "record_ids": [(test_item or cands[-1]).content_hash],
            "context_ids": [neighbour.content_hash] if neighbour else []}
    manifest = {"t": T, "items": [item]}
    path = tmp / "frozen.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return rec, path, manifest_hash(manifest)


def run(argv, client=None):
    import contextlib
    import io

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = smb.main([str(a) for a in argv], client=client, now=NOW)
    return rc, out.getvalue(), err.getvalue()


@pytest.fixture()
def world(tmp_path):
    pre = [cand(i, "2026-02") for i in range(1, 7)] + [cand(i, "2026-04") for i in range(7, 12)]
    post = [cand(20, "2026-05", text=f"{CANARY} owner line"), cand(21, "2026-09", text=f"{CANARY} later owner line")]
    other = cand(30, "2026-03", text="counterpart words the owner never wrote", author="Person-aaaaaaaa")
    vault = cand(31, "2026-03", text="vault only line", vault=("health",))
    private = cand(32, "2026-03", text="context only line", quotable=False)
    test_item, neighbour = cand(40, "2026-03", text="would-be test item line"), cand(41, "2026-03", text="its exchange neighbour line")
    cands = pre + post + [other, vault, private, test_item, neighbour]
    rec, manifest, sha = write_world(tmp_path, cands, test_item=test_item, neighbour=neighbour)
    return SimpleNamespace(tmp=tmp_path, cands=cands, pre=pre, post=post, records=rec, manifest=manifest, sha=sha,
                           out=tmp_path / "priv" / "brief.txt")


def build_args(w, *extra, cap=5):
    return ["build", "--records", w.records, "--manifest", w.manifest, "--expect-sha256", w.sha, "--max-cost-usd", cap, "--out", w.out, *extra]


# --- the inputs -------------------------------------------------------------------------------------------------

def test_selection_keeps_only_the_owners_own_quotable_non_vault_pre_t_text_outside_the_guard(world):
    frozen = FrozenTestSet([cand(40).content_hash], context_ids=[cand(41).content_hash])
    sel = smb.select_inputs(world.cands, t=T, frozen=frozen)
    assert {c.content_hash for c in sel.records} == {c.content_hash for c in world.pre}
    assert sel.excluded == {"not_owner": 1, "not_quotable": 1, "vault": 1, "kept_apart": 0, "at_or_after_t": 2, "frozen_test_item_or_exchange": 2,
                            "denylisted": 0, "empty": 0, "duplicate": 0}
    assert sel.total == len(world.cands) and [c.event_date for c in sel.records] == sorted(c.event_date for c in sel.records)


def test_selection_drops_empty_duplicate_and_denylisted_records():
    a, dup = cand(1, text="plain line"), cand(1, text="plain line")
    sel = smb.select_inputs([a, dup, cand(2, text="   "), cand(3, text="lunch with Kavita on friday")], t=T, names=["kavita"])
    assert [c.content_hash for c in sel.records] == [a.content_hash]
    assert (sel.excluded["duplicate"], sel.excluded["empty"], sel.excluded["denylisted"]) == (1, 1, 1)


def test_the_brief_reads_no_work_call(world):
    """Every friend's chat carries the brief, and no friend's Grant holds the work calls (Amendment 2i, item 2)."""
    call = cand(5, text="spoken at work", channel="call")
    sel = smb.select_inputs([cand(1), call], t=T)
    assert [c.content_hash for c in sel.records] == [cand(1).content_hash] and sel.excluded["kept_apart"] == 1
    with pytest.raises(smb.BriefBuildError):
        smb.build_brief(None, [call], t=T, max_cost_usd=1)


def test_batches_are_dated_by_month_only_ordered_capped_and_sampled_evenly():
    cs = [cand(i, "2026-01", text="x" * 100) for i in range(1, 9)]
    chunks = smb.chunk(cs, chunk_chars=300)
    assert len(chunks) > 1 and all(len(c) <= 300 for c in chunks) and all(re.fullmatch(r"\[2026-01\] x{100}", ln) for c in chunks for ln in c.splitlines())
    assert smb.chunk([cand(1, text="y" * 9000)], max_record_chars=50)[0] == "[2026-03] " + "y" * 50
    assert smb.pick_chunks(list("abcdefghij"), 4) == ["a", "d", "g", "j"] and smb.pick_chunks(list("abc"), 4) == ["a", "b", "c"]


# --- no post-T Record --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("month", [T, "2026-06", "2027-01"])
def test_a_post_t_record_is_refused_with_an_error_and_nothing_is_sent(world, month):
    client = FakeBrief()
    with pytest.raises(smb.PostTRecord, match="at or after T"):
        smb.build_brief(client, [*world.pre, cand(99, month, text=CANARY)], t=T, max_cost_usd=5)
    assert client.calls == []  # refused before the first call: the canary never left the process


def test_the_builder_also_refuses_a_counterpart_vault_and_context_only_record(world):
    for bad in (cand(50, author="Person-aaaaaaaa"), cand(51, vault=("secret",)), cand(52, quotable=False)):
        client = FakeBrief()
        with pytest.raises(smb.BriefBuildError, match="may not read") as e:
            smb.build_brief(client, [*world.pre, bad], t=T, max_cost_usd=5)
        assert not isinstance(e.value, smb.PostTRecord) and client.calls == []
    with pytest.raises(smb.BriefBuildError, match="no Record"):
        smb.build_brief(FakeBrief(), [], t=T, max_cost_usd=5)


def test_the_cli_selects_pre_t_text_so_no_post_t_or_guarded_text_reaches_the_model(world):
    client = FakeBrief()
    rc, out, err = run(build_args(world), client)
    assert rc == 0, err
    sent = client.prompts() + "".join(c["system"] for c in client.calls)
    assert CANARY not in sent and "counterpart words" not in sent and "vault only" not in sent and "context only" not in sent
    assert "would-be test item" not in sent and "exchange neighbour" not in sent
    assert "synthetic owner line number 3 about tea" in sent and "[2026-02]" in sent and "[2026-05]" not in sent
    assert not re.search(r"\[\d{4}-\d{2}-\d{2}\]", sent)  # a month, never a day
    summary = json.loads(out)
    assert summary["records"] == len(world.pre) and summary["t"] == T


# --- the model call, the cap and the text -----------------------------------------------------------------------

def test_one_map_call_per_batch_then_one_reduce_through_the_twins_client_and_price_table(world):
    client = FakeBrief(usage=(10_000, 1000))
    built = smb.build_brief(client, smb.select_inputs(world.pre, t=T).records, t=T, max_cost_usd=5)
    assert built.text == BRIEF and built.calls == 2 == built.chunks_read + 1
    first, last = client.calls[0], client.calls[-1]
    assert first["model"] == last["model"] == "claude-sonnet-5-5" and first["output_config"]["format"]["type"] == "json_schema"
    assert "they usually answer plainly" in last["messages"][0]["content"] and "owner line" not in last["messages"][0]["content"]
    assert built.spent_usd == pytest.approx(2 * (10_000 * 2.0 + 1000 * 10.0) / 1e6)  # pricing.py's Sonnet 5.5 row


def test_the_run_stops_before_a_call_that_could_pass_the_cap_and_writes_nothing(world):
    client = FakeBrief()
    with pytest.raises(CostCapReached):
        smb.build_brief(client, world.pre, t=T, max_cost_usd=0.0001)
    assert client.calls == []
    rc, _, err = run(build_args(world, cap=0.0001), client)
    assert rc == 3 and "cost cap" in err and not world.out.exists() and not meta_path(world.out).exists()
    rc, _, err = run(build_args(world, cap=-1), client)
    assert rc == 2 and "positive" in err


@pytest.mark.parametrize("bad", ["Ask Person-abcdefgh about it", "write to a.b@example.com", "see https://example.org", "call +44 7700 900123", "", "w " * 2000])
def test_a_brief_that_names_a_person_or_a_contact_or_is_empty_or_long_is_refused(world, bad):
    with pytest.raises(smb.BriefBuildError):
        smb.build_brief(FakeBrief(brief=bad), world.pre, t=T, max_cost_usd=5)


def test_a_denylisted_name_in_the_text_is_refused(world):
    with pytest.raises(smb.BriefBuildError, match="denylist"):
        smb.build_brief(FakeBrief(brief="They are close to Kavita."), world.pre, t=T, max_cost_usd=5, names=["kavita"])


def test_a_failed_or_refused_call_or_thin_inputs_write_nothing(world):
    class Boom(FakeBrief):
        def _create(self, **kw):
            raise RuntimeError("upstream echoed " + kw["messages"][0]["content"][:30])

    rc, _, err = run(build_args(world), Boom())
    assert rc == 2 and "RuntimeError" in err and "echoed" not in err and not world.out.exists()
    with pytest.raises(smb.BriefBuildError, match="too thin"):
        smb.build_brief(FakeBrief(points=[]), world.pre, t=T, max_cost_usd=5)


# --- the seal ----------------------------------------------------------------------------------------------------

def test_the_brief_is_written_mode_600_sealed_by_sha256_and_described_by_counts_only(world):
    rc, out, err = run(build_args(world), FakeBrief())
    assert rc == 0, err
    assert owner_only(world.out) and owner_only(meta_path(world.out))
    sha = json.loads(out)["brief_sha256"]
    assert sha == text_sha256(BRIEF) == __import__("hashlib").sha256(world.out.read_bytes()).hexdigest()
    meta = json.loads(meta_path(world.out).read_text())
    assert meta["brief_sha256"] == sha and meta["t"] == T and meta["frozen_manifest_sha256"] == world.sha and meta["built_on"] == "2026-12-20"
    assert meta["prompt_sha256"] == smb.PROMPT_SHA256 and meta["inputs"]["records"] == len(world.pre) and meta["inputs"]["excluded"]["at_or_after_t"] == 2
    assert BRIEF not in json.dumps(meta) and all(c.content_hash not in json.dumps(meta) for c in world.cands)  # counts and hashes, no ids
    brief = load_brief(world.out, sha)
    assert (brief.text, brief.t) == (BRIEF, T)
    rc, out, _ = run(["verify", "--brief", world.out, "--expect-sha256", sha])
    assert rc == 0 and json.loads(out)["brief_sha256"] == sha and BRIEF not in out


def test_verify_and_load_refuse_a_wrong_hash_an_edited_file_loose_permissions_and_a_stranger_meta(world):
    run(build_args(world), FakeBrief())
    sha = text_sha256(BRIEF)
    assert run(["verify", "--brief", world.out, "--expect-sha256", "0" * 64])[0] == 2
    assert run(["verify", "--brief", world.out, "--expect-sha256", "not-a-sha"])[0] == 2
    if os.name == "posix":  # Windows files have no mode
        os.chmod(world.out, 0o644)
        with pytest.raises(BriefError, match="mode 600"):
            load_brief(world.out, sha)
    os.chmod(world.out, 0o600)
    meta = json.loads(meta_path(world.out).read_text())
    meta_path(world.out).write_text(json.dumps({**meta, "brief_sha256": "1" * 64}))
    with pytest.raises(BriefError, match="meta"):
        load_brief(world.out, sha)
    meta_path(world.out).write_text(json.dumps({**meta, "t": "2026-13"}))
    with pytest.raises(BriefError, match="YYYY-MM"):
        load_brief(world.out, sha)
    meta_path(world.out).write_text(json.dumps(meta))
    world.out.write_text(BRIEF + " edited", encoding="utf-8")
    os.chmod(world.out, 0o600)
    with pytest.raises(BriefError, match="does not hash"):
        load_brief(world.out, sha)


def test_the_cli_refuses_the_public_repo_an_existing_output_a_wrong_manifest_sha_and_a_dry_run_writes_nothing(world):
    inside = REPO / "core" / "brief-must-not-exist"
    client = FakeBrief()
    rc, _, err = run([*build_args(world)[:-1], inside / "brief.txt"], client)
    assert rc == 2 and "public repo" in err and not inside.exists() and client.calls == []
    rc, out, _ = run(build_args(world, "--dry-run"), client)
    plan = json.loads(out)
    assert rc == 0 and plan["dry_run"] and plan["calls"] == plan["chunks_read"] + 1 and plan["worst_case_usd"] > 0 and not world.out.exists() and client.calls == []
    assert run(build_args(world), client)[0] == 0
    n = len(client.calls)
    rc, _, err = run(build_args(world), client)
    assert rc == 2 and "never overwritten" in err and len(client.calls) == n
    rc, _, err = run(["build", "--records", world.records, "--manifest", world.manifest, "--expect-sha256", "0" * 64, "--max-cost-usd", 5,
                      "--out", world.tmp / "elsewhere.txt"], client)
    assert rc == 2 and "published" in err and not (world.tmp / "elsewhere.txt").exists()


def test_the_key_is_never_read_and_no_test_reaches_the_real_api():
    src = Path(smb.__file__).read_text(encoding="utf-8")
    assert "os.environ" not in src and "getenv" not in src and "api_key" not in src and src.count("import anthropic") == 1


def test_the_addendum_template_and_the_runbook_carry_the_current_prompt_sha_and_the_brief_step():
    template = (REPO / "docs" / "research" / "freeze-addendum-template.md").read_text(encoding="utf-8")
    runbook = (REPO / "docs" / "runbooks" / "freeze-day.md").read_text(encoding="utf-8")
    assert smb.PROMPT_SHA256 in template and "BRIEF_SHA" in template  # change a prompt and this fails until the template is updated
    assert "self_model_brief build" in runbook and "--max-cost-usd" in runbook and "ANTHROPIC_API_KEY" in runbook
    assert (REPO / "core" / "src" / "splinter" / "twin" / "templates" / "brief.txt").is_file()

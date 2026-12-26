"""Frozen test-set builder: T rule on counts, stratified sample, manifest hash, guard.

Records come from `splinter.synthetic` (invented people); dates are spread over months here."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from splinter.eval.testset import (
    Candidate,
    FrozenTestSet,
    build_manifest,
    canonical_bytes,
    choose_t,
    count_table,
    eligible,
    exchange_context,
    load_candidates,
    main,
    manifest_hash,
    sample,
    stratum_of,
)
from splinter.ingestion.model import content_hash
from splinter.synthetic import generate


def months(first: str, n: int) -> list[str]:
    y, m = map(int, first.split("-"))
    out = []
    for i in range(n):
        out.append(f"{y + (m - 1 + i) // 12:04d}-{(m - 1 + i) % 12 + 1:02d}")
    return out


def flat_counts(first: str, n: int, per_month: int, strata=("a|w|x", "b|w|x")) -> dict:
    return {m: {s: per_month for s in strata} for m in months(first, n)}


# --- D7: T from counts only -------------------------------------------------------------

def test_t_is_latest_boundary_meeting_floor_with_three_full_months_after():
    # 12 months of 10 per stratum, floor 20: the last two months give 20 -> T = month 11
    counts = flat_counts("2025-01", 12, 10)
    r = choose_t(counts, floor=20, min_months_after=3, last_month_complete=True)
    # T must leave >= 3 months: boundary 2025-10 leaves Oct, Nov, Dec = 3 months, 30 per stratum
    assert r.t == "2025-10"
    assert r.reason is None


def test_t_moves_earlier_when_floor_needs_more_records():
    counts = flat_counts("2025-01", 12, 10)
    r = choose_t(counts, floor=60, min_months_after=3, last_month_complete=True)
    assert r.t == "2025-07"  # Jul..Dec = 6 months x 10 = 60


def test_latest_month_is_treated_as_partial_unless_declared_complete():
    counts = flat_counts("2025-01", 12, 10)
    assert choose_t(counts, floor=20, min_months_after=3).t == "2025-09"  # Sep, Oct, Nov full; Dec partial
    assert choose_t(counts, floor=20, min_months_after=3, last_month_complete=True).t == "2025-10"


def test_every_non_empty_stratum_must_meet_the_floor():
    counts = flat_counts("2025-01", 12, 10)
    counts["2025-12"]["rare|w|x"] = 5  # a whole relationship class with only 5 records
    r = choose_t(counts, floor=20, min_months_after=3, last_month_complete=True)
    assert r.t is None
    assert "rare" in r.reason


def test_no_boundary_qualifies_when_data_are_too_short():
    r = choose_t(flat_counts("2025-01", 3, 100), floor=20, min_months_after=3, last_month_complete=True)
    assert r.t is None and "3 months" in r.reason


def test_three_month_tail_is_a_hard_limit_even_if_floor_is_trivial():
    counts = flat_counts("2025-01", 12, 1000)
    r = choose_t(counts, floor=1, min_months_after=3, last_month_complete=True)
    assert r.t == "2025-10"
    r = choose_t(counts, floor=1, min_months_after=5, last_month_complete=True)
    assert r.t == "2025-08"


def test_t_needs_data_before_it():
    # all data after the boundary would leave nothing to train on
    r = choose_t(flat_counts("2025-01", 4, 100), floor=1, min_months_after=3, last_month_complete=True)
    assert r.t == "2025-02"


def test_stratum_that_exists_only_before_t_does_not_block_t():
    counts = flat_counts("2025-01", 12, 10)
    counts["2025-01"]["old|w|x"] = 100  # all of its Records predate any candidate T
    counts["2025-02"]["old|w|x"] = 100
    r = choose_t(counts, floor=20, min_months_after=3, last_month_complete=True)
    assert r.t == "2025-10"


def test_rare_channel_is_pooled_and_does_not_block_t():
    counts = flat_counts("2025-01", 12, 10)
    for m in months("2025-01", 12):
        counts[m]["a|rare-channel|x"] = 1  # 3 after T at best: below the floor, pooled into class a
    r = choose_t(counts, floor=20, min_months_after=3, last_month_complete=True)
    assert r.t == "2025-10"


def test_pooled_group_must_still_reach_the_floor():
    counts = flat_counts("2025-01", 12, 10, strata=("a|w|x",))
    for m in months("2025-01", 12):
        counts[m]["a|w|y"] = 1
        counts[m]["a|w|z"] = 1  # y + z pool to (a, w, *): 2 a month, so 6 after T < 20 -> pooled into (a,w,x)
    assert choose_t(counts, floor=20, min_months_after=3, last_month_complete=True).t == "2025-10"
    # a class too small even after pooling everything still blocks T
    r = choose_t(flat_counts("2025-01", 12, 1, strata=("a|w|x",)), floor=20, min_months_after=3, last_month_complete=True)
    assert r.t is None and "a|*|*" in r.reason


def test_required_class_absent_after_late_t_pushes_t_earlier():
    counts = flat_counts("2025-01", 12, 10)
    for m in months("2025-01", 6):
        counts[m]["friend|chat|own"] = 10  # the chats stop in June
    # without the requirement, a late T simply drops the friend class
    assert choose_t(counts, floor=20, min_months_after=3, last_month_complete=True).t == "2025-10"
    r = choose_t(counts, floor=20, min_months_after=3, last_month_complete=True, required=["friend"])
    assert r.t == "2025-05"  # May + June: 20 friend Records after T


def test_required_class_that_never_reaches_the_floor_names_itself():
    counts = flat_counts("2025-01", 12, 10)
    r = choose_t(counts, floor=20, min_months_after=3, last_month_complete=True, required=["missing"])
    assert r.t is None and "missing (required)" in r.reason


def test_choose_t_rejects_text():
    with pytest.raises(TypeError):
        choose_t({"2025-01": {"a|w|x": "hello"}}, floor=1)  # type: ignore[dict-item]


# --- sample ---------------------------------------------------------------------------------

def synth_candidates(seed=0, spread_months=8) -> list[Candidate]:
    """Candidates built from the synthetic corpus: role -> relationship class, consent -> quotable,
    label -> Vault. Dates cycle over `spread_months` months from 2025-01."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        truth = generate(Path(tmp), seed=seed, counterparts=6, messages_per_chat=160)
    people = {p["handle"]: p for p in truth["counterparts"]}
    out = []
    base = datetime(2025, 1, 1, 12, tzinfo=timezone.utc)
    for n, m in enumerate(truth["messages"]):
        owner = m["author"] == truth["owner"]["handle"]
        cp = people.get(m["author"])
        chat_person = next(p for h, p in people.items() if m["chat"].startswith(f"WhatsApp Chat - {h}"))
        when = base + timedelta(days=(n * 7) % (30 * spread_months), minutes=n)
        channel = "whatsapp-work" if m["employer"] else "whatsapp"
        chash = content_hash("whatsapp", m["chat"], m["author"], when, m["text"], n).hex()
        out.append(Candidate(
            content_hash=chash, event_date=when, channel=channel,
            relationship_class=chat_person["role"],
            style_pool="grantee-own" if n % 2 == 0 else "casual-chat",
            quotable=(owner or cp["consent"] == "full"),
            vault_kinds=(m["label"],) if m["label"] and owner else (),
            text=m["text"] + f" #{n}", thread=m["chat"], order=m["index"], author="owner" if owner else m["author"],
        ))
    return out


def test_vault_and_non_consented_records_are_never_eligible():
    cands = synth_candidates()
    ok = eligible(cands, min_tokens=1)
    assert ok and len(ok) < len(cands)
    assert all(c.quotable and not c.vault_kinds for c in ok)
    assert any(c.vault_kinds for c in cands) and any(not c.quotable for c in cands)


def test_short_and_empty_replies_are_excluded():
    c = synth_candidates()[0]
    short = Candidate(**{**c.__dict__, "text": "ok", "quotable": True, "vault_kinds": ()})
    empty = Candidate(**{**c.__dict__, "text": "  ", "quotable": True, "vault_kinds": ()})
    assert eligible([short, empty], min_tokens=3) == []


def cell(rel, ch="whatsapp", pool="casual-chat"):
    return (rel, ch, pool)


def fake_cands(spec: dict[tuple, int]) -> list[Candidate]:
    out, n = [], 0
    for (rel, ch, pool), k in spec.items():
        for _ in range(k):
            n += 1
            out.append(Candidate(f"{n:064x}", datetime(2025, 6, 1, tzinfo=timezone.utc), ch, rel, pool, True, (),
                                 f"one two three {n}", author="owner"))
    return out


def test_floor_of_20_for_small_proportional_cells():
    pool = fake_cands({cell("friend"): 900, cell("family"): 60, cell("colleague"): 40})
    s = sample(pool, total=100, floor=20, seed=1)
    got = {k: len(v) for k, v in s.picked.items()}
    assert got[("colleague", "whatsapp", "casual-chat")] == 20  # 4 proportional, lifted to the floor
    assert got[("family", "whatsapp", "casual-chat")] == 20
    assert got[("friend", "whatsapp", "casual-chat")] >= 90 * 0.9 - 1
    assert s.pooled == []


def test_cell_below_floor_is_pooled_upward_and_reported():
    pool = fake_cands({
        cell("friend", pool="grantee-own"): 300,
        cell("friend", pool="casual-chat"): 8,   # < 20: pooled to (friend, whatsapp, *)
        cell("friend", pool="channel-top-up"): 9,  # < 20: pooled with the one above -> 17, still < 20
        cell("friend", ch="telegram", pool="grantee-own"): 30,
    })
    s = sample(pool, total=200, floor=20, seed=1)
    # 8 + 9 = 17 < 20 at (friend, whatsapp, *) and still short at the class level, so both go
    # into the class's largest group; the 300-cell and the 30-cell are real cells of their own.
    big = ["friend", "whatsapp", "grantee-own"]
    assert [p["from"] for p in s.pooled] == [
        ["friend", "whatsapp", "casual-chat"], ["friend", "whatsapp", "channel-top-up"]
    ]
    assert all(p["to"] == big for p in s.pooled)
    assert set(s.picked) == {tuple(big), ("friend", "telegram", "grantee-own")}
    assert len(s.picked[tuple(big)]) >= 20


def test_pooled_cell_that_reaches_floor_stops_there():
    pool = fake_cands({
        cell("friend", pool="grantee-own"): 300,
        cell("friend", pool="casual-chat"): 12,
        cell("friend", pool="channel-top-up"): 12,
    })
    s = sample(pool, total=100, floor=20, seed=1)
    assert ("friend", "whatsapp", "*") in s.picked
    assert len(s.picked[("friend", "whatsapp", "*")]) >= 20


def test_sample_is_deterministic_and_seed_sensitive_and_order_independent():
    cands = eligible(synth_candidates(), min_tokens=1)
    a = sample(cands, total=60, floor=5, seed=7)
    b = sample(list(reversed(cands)), total=60, floor=5, seed=7)
    c = sample(cands, total=60, floor=5, seed=8)
    assert a.picked == b.picked
    assert a.picked != c.picked


# --- manifest and hash -----------------------------------------------------------------------

def test_manifest_hash_is_deterministic_and_canonical():
    cands = eligible(synth_candidates(), min_tokens=1)
    r1 = build_manifest(cands, seed=3, floor=5, total=50, min_tokens=1, last_month_complete=True)
    r2 = build_manifest(list(reversed(cands)), seed=3, floor=5, total=50, min_tokens=1, last_month_complete=True)
    assert r1.manifest == r2.manifest
    assert r1.sha256 == r2.sha256 == manifest_hash(r1.manifest)
    r3 = build_manifest(cands, seed=4, floor=5, total=50, min_tokens=1, last_month_complete=True)
    assert r3.sha256 != r1.sha256


def test_manifest_items_have_kind_strata_ids_and_seed_and_no_text():
    cands = synth_candidates()
    r = build_manifest(cands, seed=3, floor=5, total=50, min_tokens=1, last_month_complete=True)
    m = r.manifest
    assert m["items"]
    for it in m["items"]:
        assert set(it) == {"kind", "strata", "record_ids", "context_ids", "arm_seed"}
        assert it["kind"] == "style_pairwise" and it["arm_seed"] == 3
        assert all(len(i) == 64 for i in it["record_ids"])
    texts = {c.text for c in cands}
    assert not any(t in json.dumps(m) for t in list(texts)[:50])
    # canonical: sorted keys, UTF-8, no whitespace
    canon = json.dumps(m, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    import hashlib
    assert hashlib.sha256(canon).hexdigest() == r.sha256


def test_manifest_holds_only_post_t_eligible_records():
    cands = synth_candidates()
    r = build_manifest(cands, seed=3, floor=5, total=50, min_tokens=1, last_month_complete=True)
    t = r.manifest["t"]
    by_id = {c.content_hash: c for c in cands}
    ids = [i for it in r.manifest["items"] for i in it["record_ids"]]
    assert ids
    for i in ids:
        c = by_id[i]
        assert c.event_date.strftime("%Y-%m") >= t
        assert c.quotable and not c.vault_kinds


def test_build_manifest_without_a_valid_t_raises():
    cands = fake_cands({cell("friend"): 5})
    with pytest.raises(ValueError, match="no T"):
        build_manifest(cands, seed=1, floor=20, total=10, min_tokens=1)


# --- guard ---------------------------------------------------------------------------------------

def test_guard_flags_manifest_ids_only(tmp_path):
    cands = synth_candidates()
    r = build_manifest(cands, seed=3, floor=5, total=50, min_tokens=1, last_month_complete=True)
    path = tmp_path / "m.json"
    path.write_text(json.dumps(r.manifest, sort_keys=True), encoding="utf-8")
    g = FrozenTestSet.load(path)
    assert g.sha256 == r.sha256
    inside = r.manifest["items"][0]["record_ids"][0]
    assert inside in g and g.contains(inside)
    assert "0" * 64 not in g
    kept = g.exclude(cands)
    assert all(c.content_hash not in g for c in kept) and len(kept) < len(cands)


def test_guard_accepts_bytes_ids(tmp_path):
    g = FrozenTestSet({"ab" * 32})
    assert bytes.fromhex("ab" * 32) in g


# --- CLI ------------------------------------------------------------------------------------------

def write_jsonl(path, cands):
    with path.open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps({**c.__dict__, "event_date": c.event_date.isoformat(), "vault_kinds": list(c.vault_kinds)}) + "\n")


def test_cli_counts_only_prints_table_and_t_without_text(tmp_path, capsys):
    cands = synth_candidates()
    src = tmp_path / "records.jsonl"
    write_jsonl(src, cands)
    assert len(load_candidates(src)) == len(cands)
    main(["--records", str(src), "--counts-only", "--floor", "5", "--min-tokens", "1", "--last-month-complete"])
    out = capsys.readouterr().out
    assert "T =" in out and "2025-" in out
    assert not any(c.text in out for c in cands[:100])
    assert not (tmp_path / "manifest.json").exists()


def test_cli_writes_manifest_and_prints_hash(tmp_path, capsys):
    cands = synth_candidates()
    src, dst = tmp_path / "records.jsonl", tmp_path / "manifest.json"
    write_jsonl(src, cands)
    roster = tmp_path / "roster.jsonl"
    roster.write_text('{"rater_id": "s1", "group": "stranger"}\n')  # no Grantee: no prompt count to meet
    args = ["--records", str(src), "--out", str(dst), "--seed", "9", "--floor", "5", "--total", "50",
            "--min-tokens", "1", "--last-month-complete", "--roster", str(roster)]
    main(args)
    h1 = json.loads(dst.read_text(encoding="utf-8"))
    out = capsys.readouterr().out
    assert FrozenTestSet.load(dst).sha256 in out
    again = tmp_path / "again.json"
    main([str(again) if a == str(dst) else a for a in args])
    assert json.loads(again.read_text(encoding="utf-8")) == h1


@pytest.mark.parametrize("existing", ["manifest.json", "counts.json"])
def test_cli_never_replaces_an_earlier_manifest_or_counts_file(tmp_path, capsys, existing):
    src, roster = tmp_path / "records.jsonl", tmp_path / "roster.jsonl"
    write_jsonl(src, synth_candidates())
    roster.write_text('{"rater_id": "s1", "group": "stranger"}\n')
    (tmp_path / existing).write_bytes(b"an earlier output\n")
    with pytest.raises(SystemExit) as e:
        main(["--records", str(src), "--out", str(tmp_path / "manifest.json"), "--counts-out", str(tmp_path / "counts.json"),
              "--seed", "9", "--floor", "5", "--total", "50", "--min-tokens", "1", "--last-month-complete", "--roster", str(roster)])
    assert e.value.code == 2
    got = capsys.readouterr()
    assert f"error: {existing} already exists; outputs are never overwritten" in got.err and not got.out  # refused before any work
    assert (tmp_path / existing).read_bytes() == b"an earlier output\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([existing, "records.jsonl", "roster.jsonl"])


def test_cli_refuses_one_file_for_the_manifest_and_its_counts(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["--records", str(tmp_path / "r.jsonl"), "--out", str(tmp_path / "m.json"), "--counts-out", str(tmp_path / "m.json")])
    assert e.value.code == 2 and "two files" in capsys.readouterr().err and not (tmp_path / "m.json").exists()


def test_count_table_and_stratum_label():
    cands = fake_cands({cell("friend"): 3, cell("family", pool="grantee-own"): 2})
    t = count_table(cands)
    assert t == {"2025-06": {"family|whatsapp|grantee-own": 2, "friend|whatsapp|casual-chat": 3}}
    assert stratum_of(cands[0]) == "friend|whatsapp|casual-chat"


# --- exchange exclusion ---------------------------------------------------------------------------

def test_guard_also_blocks_the_exchange_around_each_item(tmp_path):
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    cands = [Candidate(f"{n:064x}", base + timedelta(hours=2 * n), "whatsapp", "friend", "casual-chat", True, (),
                       f"five words in this message {n}", thread="t1", order=n, author="owner" if n % 2 else "Person-ffffffff")
             for n in range(2900)]
    r = build_manifest(cands, seed=3, floor=5, total=50, min_tokens=1, last_month_complete=True)
    item = next(it for it in r.manifest["items"] if it["context_ids"])
    path = tmp_path / "m.json"
    path.write_bytes(canonical_bytes(r.manifest))
    g = FrozenTestSet.load(path)
    neighbour = item["context_ids"][0]
    assert neighbour not in g  # not a test item itself ...
    assert g.blocks(neighbour)  # ... but blocked from retrieval, pools and exports
    kept = g.exclude(cands)
    assert neighbour not in {c.content_hash for c in kept}
    ids = {i for it in r.manifest["items"] for i in it["record_ids"]}
    assert all(c.content_hash not in ids for c in kept)


def test_exchange_context_comes_from_the_retrieval_exchange_unit():
    base = datetime(2025, 6, 1, tzinfo=timezone.utc)
    rows = [Candidate(f"{n:064x}", base + timedelta(minutes=n), "whatsapp", "friend", "casual-chat", True, (),
                      "word " * 80, thread="t1", order=n) for n in range(6)]
    # ~104 tokens each: two per 256-token exchange -> pairs (0,1) (2,3) (4,5)
    ctx = exchange_context(rows)
    assert ctx[rows[0].content_hash] == [rows[1].content_hash]
    assert ctx[rows[3].content_hash] == [rows[2].content_hash]


def test_t_is_one_instant_in_utc_for_the_freeze_the_training_export_the_brief_and_the_bio():
    """Counted in the message's own zone, the first hours after T were test period to the freeze and training text to the export."""
    from datetime import timedelta, timezone

    from splinter.eval.strata import utc_month
    from splinter.twin.brief import t_instant

    start = t_instant("2026-04")
    for hours in (1, 5.5, -8):
        zone = timezone(timedelta(hours=hours))
        for d in (start, start - timedelta(seconds=1)):
            local = d.astimezone(zone)
            assert (utc_month(local) >= "2026-04") == (local >= start)

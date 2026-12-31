"""Date coverage of one import, as aggregates only: per source_kind, counts and the months they fall in.

Nothing here carries text, a name, a handle, a thread name or an exclusion reason; a report that is safe to paste
into an issue. `write_report` refuses a path inside the public repo and writes the file mode 600.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ..private_files import refuse_public_repo, write_private


class Coverage:
    def __init__(self, source: str) -> None:
        self.source = source
        self.chats = 0
        self.chats_excluded = 0
        self.records_excluded = 0
        self._months: dict[str, Counter[str]] = defaultdict(Counter)
        self._outcome: dict[str, Counter[str]] = defaultdict(Counter)
        # The sensitive-topic judge of the run, as counts only: "none" (the word list routes), "claude" or "panel".
        self.judge: dict = {"mode": "none"}

    def judged(self, kind: str, *, flagged: bool) -> None:
        """One message with a judge's label, made in this run or kept from the last import (`flagged`: it named a sensitive kind)."""
        self._outcome[kind]["judged"] += 1
        self._outcome[kind]["judge_flagged"] += flagged

    def parsed(self, kind: str, when: datetime) -> None:
        self._months[kind][when.strftime("%Y-%m")] += 1

    def outcome(self, kind: str, *, written: int, vault: int, consent: int, rule: int) -> None:
        o = self._outcome[kind]
        o["written"] += written
        o["vault"] += vault
        o["dropped_by_consent"] += consent
        o["dropped_by_rule"] += rule

    def as_dict(self) -> dict:
        kinds = {}
        for kind in sorted(self._months):
            months = dict(sorted(self._months[kind].items()))
            o = self._outcome[kind]
            kinds[kind] = {"parsed": sum(months.values()), "first_month": next(iter(months)), "last_month": list(months)[-1],
                           "months": months, "written": o["written"], "vault": o["vault"],
                           "dropped_by_consent": o["dropped_by_consent"], "dropped_by_rule": o["dropped_by_rule"],
                           "judged": o["judged"], "judge_flagged": o["judge_flagged"]}
        return {"source": self.source, "chats": self.chats, "chats_excluded": self.chats_excluded,
                "records_excluded": self.records_excluded, "judge": dict(self.judge), "source_kinds": kinds}

    def lines(self) -> list[str]:
        d = self.as_dict()
        out = [f"coverage {d['source']}: chats {d['chats']}, chats excluded {d['chats_excluded']}, "
               f"records excluded {d['records_excluded']}"]
        j = d["judge"]
        if j["mode"] != "none":
            panel = j["mode"] == "panel"
            models = ", ".join(j["models"]) if panel else j["model"]
            out.append(f"  judge {j['mode']} ({models}): {j['messages_judged']} messages in {j['threads_judged']} threads, "
                       f"{j['messages_flagged']} flagged; {j['calls']} requests, ${j['spent_usd']:.4f} of ${j['max_cost_usd']:.2f}"
                       + (f", {j['replies_reused']} saved replies reused" if "replies_reused" in j else "")
                       + (f", {j['labels_kept']} labels kept from the last import" if "labels_kept" in j else "")
                       + (f"; {j['disputed']} disputed, {j['undecided']} undecided; prompt sha256 {j['prompt_sha256']}"
                          if panel else ""))
        for kind, k in d["source_kinds"].items():
            out.append(f"  {kind}: parsed {k['parsed']} from {k['first_month']} to {k['last_month']} over {len(k['months'])} months; "
                       f"written {k['written']}, vault {k['vault']}, dropped {k['dropped_by_consent'] + k['dropped_by_rule']}"
                       + (f"; judged {k['judged']}, flagged {k['judge_flagged']}" if j["mode"] != "none" else ""))
        return out


def check_path(path: Path) -> None:
    """Raises PublicRepoError for a path inside the public repo; call before any parsing."""
    refuse_public_repo(path.parent)


def write_report(path: Path, coverage: Coverage) -> None:
    write_private(path, (json.dumps(coverage.as_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8"), replace=True)

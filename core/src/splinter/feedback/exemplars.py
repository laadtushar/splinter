"""The exemplar bank's decision pairs as DPO training rows, for arm B3 (pre-registration Amendment 1g item 7, Amendment 1t).

The prompt is the decision runner's own (`twin/templates/decision.txt`, or the one of the Owner's language pack), so B3 trains on the question it is later asked. Each pair
gives two rows, one per option order, and a completion is the letter alone: the letters are then balanced by construction and the
only thing that separates chosen from rejected is the option's content. The Owner's reason is left out, because the rejected option
has none and its absence would tell the two apart.

Every pair goes to the train split: a pair is answered after the validation window, and the exemplar bank holds no held-out item
(`ExemplarSet.build` refuses one).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timezone

from ..twin.guidance import ExemplarSet
from ..twin.seams import PromptTemplates
from .build import TRAIN, Row, holds_frozen_text

SOURCE = "decision"
LETTERS = ("A.", "B.")


def is_choice(row: Mapping) -> bool:
    """Whether a preference row is a decision between two lettered options: its two completions are the two letters."""
    return {row["chosen"][0]["content"], row["rejected"][0]["content"]} == set(LETTERS)


def exemplar_rows(exemplars: ExemplarSet, needles: Sequence[str], owner_id: str, templates: PromptTemplates) -> tuple[list[Row], int]:
    """(rows, pairs left out because their text holds a frozen test item's: `build.frozen_needles`)."""
    from ..eval.decision_runner import TEMPLATE_NAME, HeldOutItem, render_decision  # it imports the arms, which import this package's writer

    template = templates.get(owner_id, TEMPLATE_NAME).text
    rows, dropped = [], 0
    for e in exemplars.items:
        pair = []
        for n, options in enumerate(({"a": e.chosen, "b": e.rejected}, {"a": e.rejected, "b": e.chosen})):
            letter = LETTERS[n][0]
            body = {"prompt": [{"role": "user", "content": render_decision(template, HeldOutItem(e.id, e.scenario, options))}],
                    "chosen": [{"role": "assistant", "content": LETTERS[n]}],
                    "rejected": [{"role": "assistant", "content": LETTERS[1 - n]}]}
            pair.append(Row("dpo", TRAIN, body, {
                "source": SOURCE, "event_id": f"{e.id}:{letter}", "turn_id": None, "rater_role": "owner", "sampling_probability": 1.0,
                "date": e.ts.astimezone(timezone.utc).isoformat(timespec="microseconds")}))
        if any(holds_frozen_text(r.body, needles) for r in pair):
            dropped += 1
        else:
            rows += pair
    return rows, dropped

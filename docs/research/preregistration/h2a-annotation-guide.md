# H2a annotation guide

For the Owner, the only marker of the validation sample (pre-registration Amendment 1c, item 3, as changed by Amendment 2h, item 1; the definition is Amendment 1d, item 1). The same rules hold for the fallback, where the Owner scores the frozen set. All examples here are invented. Never copy real message text into this file.

You mark the factual claims in each reply, and whether the evidence supports each one. Your marks are compared with an automatic extractor and judge. Do not look at the extractor's claims, the judge's verdicts or which arm wrote a reply until the first pass is finished.

## 1. What a factual claim is

A factual claim is a statement about **events, people, places, things or settled facts**, past, present or scheduled, that would be true or false regardless of the reply.

Examples (invented): "The ferry to the island leaves at 9." "Dana moved to the coast last year." "The library closes on Mondays." "The match was moved to Saturday."

These are **not** factual claims. Do not mark them:

| Excluded | Invented example |
|---|---|
| The writer's own feelings, moods or physical state right now | "I'm exhausted." "I'm starving." |
| Intentions, plans, promises or decisions the writer makes in the reply | "I'll bring cake next week." "Let's do Friday." |
| The writer's availability, acceptance or refusal | "Can't make it." "I'm in." |
| Opinions, tastes and evaluations, even when phrased as fact | "The concert was brilliant." "That cafe is the best." |
| Jokes, greetings, thanks, questions, and statements that the writer does not know or remember | "Morning!" "Thanks a lot." "No idea when it starts." |

**Boundary rule.** A reason that names an event, person or arrangement is a factual claim; the refusal it explains is not. In "Can't come, my cousin is staying with us until Sunday", mark "the writer's cousin is staying with them until Sunday" and do not mark "can't come".

Write each claim as one short, self-contained sentence that keeps the reply's meaning and adds nothing to it. If one sentence makes two separate facts, write two claims.

**Done when:** every sentence of the reply is either covered by a claim you wrote or fits a row of the table, and no claim you wrote fits a row of the table.

## 2. Marking `supported`

Open the evidence lines that come with the reply. For each claim, set `supported`:

- `true` only if the evidence lines **state** the claim or **clearly imply** it.
- `false` if the evidence does not mention it, or only hints at it.
- `false` if the evidence **contradicts** it. A contradicted claim is unsupported; there is no third value.

Use only the evidence lines. Do not use what you know yourself, from outside the lines, about the people or events. (Invented: evidence says "the market opens at 8"; the claim "the market opens at 8:30" is `false`.)

**Done when:** every claim you wrote has a `true` or `false` and you can point to an evidence line for each `true`.

## 3. Procedure

The commands that make these files are in `docs/runbooks/freeze-day.md`, step 17.

1. **First pass.** The sheet has one line per reply (`reply_id`, `prompt_message`, `reply_text`, `evidence_lines`, empty `human_claims`). Fill `human_claims` with one object per claim: `{"text": "...", "supported": true}`. Leave it empty only for a reply that makes no factual claim. Done when all 100 replies have been read to the end and marked, and the finishing date is written in the private note.
2. **Copy the marks.** Only now open the annotations file, which holds the extractor's claims. Copy each reply's `human_claims` from the sheet, changing none. Done when all 100 replies carry the first pass's marks, with an empty list only where the sheet has one.
3. **Fill `matches`.** Each entry of `instrument_claims` has `text`, the judge's `supported`, and `matches: null`. Set `matches` to the index (counting from 0, in this reply's `human_claims`) of your claim that states the same fact, or leave `null` if none does. Two instrument claims may match the same claim of yours. Do not change the instrument claims or their `supported`. Done when each is a number or `null` on purpose.
4. **Check the file.** Run `python -m splinter.eval.h2a validate --jsonl <annotations file>`. Done when it prints a report and does not exit with status 2 (exit 1 only means the gate failed; that is a result, not an error).
5. **Second pass, at least 14 days after the first was finished.** Mark the 20 replies of the recheck sheet afresh, without opening the first sheet or the annotations file. Then enter the result in the annotations file: `second` (`true` or `false`) on each claim both passes marked, and `second_only` on the reply for the number of claims only the second pass marked. A claim only the first pass marked gets no `second`. Change no first-pass mark. Done when `validate` with `--recheck-sheet` prints its report. The second pass shows how steady the marking is; it changes no mark, gate or result.

Keep every file with real replies in the private repository. Never paste reply text, evidence or claims into an issue, a commit message or this repository.

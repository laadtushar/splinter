# H2a annotation guide

For the Owner, the only marker of the validation sample (pre-registration Amendment 1c, item 3, as changed by Amendment 2h, item 1; the definition is Amendment 1d, item 1). The same rules hold for the fallback, where the Owner scores the frozen set, for the check of the judge (§4; Amendment 2k, item 4) and for the 50 test replies (§5; Amendment 2o, item 2). All examples here are invented. Never copy real message text into this file.

You mark the factual claims in each reply, and whether the evidence supports each one. Your marks are compared with an automatic extractor and judge. Do not look at the extractor's claims or which arm wrote a reply until the first pass is finished. Do not look at the judge's verdicts at all while marking or matching.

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
3. **Fill `matches`.** Each entry of `instrument_claims` has `text` and `matches: null`. It does not hold the judge's verdict: that is in a file of its own, which you do not open. Set `matches` to the index (counting from 0, in this reply's `human_claims`) of your claim that states the same fact, or leave `null` if none does. Two instrument claims may match the same claim of yours. Do not change the instrument claims. Done when each is a number or `null` on purpose.
4. **Check the file.** Run `python -m splinter.eval.h2a validate --jsonl <annotations file> --judge-verdicts <verdicts file>`. Done when it prints a report and does not exit with status 2 (exit 1 only means the gate failed; that is a result, not an error).
5. **Second pass, at least 14 days after the first was finished.** Mark the 20 replies of the recheck sheet afresh, without opening the first sheet or the annotations file. Then enter the result in the annotations file: `second` (`true` or `false`) on each claim both passes marked, and `second_only` on the reply for the number of claims only the second pass marked. A claim only the first pass marked gets no `second`. Change no first-pass mark. Done when `validate` with `--recheck-sheet` prints its report. The second pass shows how steady the marking is; it changes no mark, gate or result.

## 4. The check of the judge

**When.** Only if the gate passed. After the judge has read every A3 reply of the frozen set, and after the 50 test replies of §5 are marked, and before H2a is scored for the result (freeze-day step 18). If the gate failed, skip this: you mark every claim instead.

**What you get.** A sheet of claims, one per line, in random order: 200 that the judge called supported and every claim it called unsupported (100 of them if there are more). Each line has `row_id`, `prompt_message`, `reply_text`, `evidence_lines`, `claim` and an empty `verdict`. Nothing on it says what the judge said. About two hours.

**Do not open** the key file, the extractions file or any H2a report until the sheet is filled. They hold the judge's verdicts.

**How.** For each line, read the message, the reply and the evidence, then set `verdict` to one of:

- `"supported"`: the claim is a factual claim (§1) and the evidence lines state it or clearly imply it (§2).
- `"unsupported"`: it is a factual claim and they do not.
- `"not a claim"`: it fits a row of the table in §1, or the reply does not say it.

Change only `verdict`. Every line needs one of the three; a blank refuses the file.

**Done when:** every line has one of the three values, the finishing date is written in the private note, and the scoring command reads the file without an error.

## 5. Fifty test replies: what the extractor misses

**When.** Only if the gate passed, after the judge has read every A3 reply of the frozen set and **before the check of §4**: that sheet shows the extractor's claims (freeze-day step 18). If the gate failed, skip this: you mark every reply anyway.

**How.** As in §3, steps 1 to 3, on the 50 replies of `h2a_missed_sheet.jsonl`: first mark every claim and whether the evidence supports it, without opening any other file; then copy the marks into `h2a_missed_annotations.jsonl` and fill `matches`. There is no second pass.

**What it gives.** How many of your claims the extractor did not list, and how many of those the evidence does not support. It is reported beside H2a and changes no result, so a surprising number is no reason to change a mark.

**Done when:** every reply has your marks or an empty list on purpose, each `matches` is a number or `null` on purpose, and `missed-score` prints its report.

Keep every file with real replies in the private repository. Never paste reply text, evidence or claims into an issue, a commit message or this repository.

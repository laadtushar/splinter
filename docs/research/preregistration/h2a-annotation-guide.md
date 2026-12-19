# H2a annotation guide

For the two annotators of the validation sample (pre-registration Amendment 1c, item 3; the definition is Amendment 1d, item 1). All examples here are invented. Never copy real message text into this file.

You mark the factual claims in each reply, and whether the evidence supports each one. Your marks are compared with an automatic extractor and judge. You never see the extractor's claims or the judge's verdicts until adjudication is over.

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

1. **Blind sheets.** You receive a sheet per reply (`reply_id`, `prompt_message`, `reply_text`, `evidence_lines`, empty `human_claims`). Fill `human_claims` with one object per claim: `{"text": "...", "supported": true}`. Done when no reply on your sheet has an empty `human_claims` without you having read it to the end and decided it makes no factual claim.
2. **Independent marking.** The Owner and the second annotator mark the same replies without talking about them or seeing each other's sheets. Done when both have returned a complete sheet.
3. **Owner-only items.** A reply whose evidence includes third-party text goes to the Owner only; the second annotator never sees it. Done when the second annotator's sheet holds none of those reply_ids. If fewer than 20 such items exist, the report states the double-coded count as a limitation.
4. **Adjudication.** The Owner and the second annotator go through the replies together and agree one list of claims per reply and one verdict per claim. Each adjudicated claim is written to `human_claims` in the adjudication file as `{"text": "...", "supported": <agreed>, "owner": <Owner's verdict>, "second": <second's verdict>}`. Leave `second` out on Owner-only items. Take `owner` and `second` from the independent sheets, before the discussion. If one annotator did not mark that claim at all, leave their key out: human α is computed only over claims both annotators marked, and the report counts them. Done when every reply has its final `human_claims` and every claim on a double-coded reply has `owner` and `second` wherever that annotator marked it.
5. **Fill `matches`.** Only now open the adjudication file's `instrument_claims` (each has `text`, the judge's `supported`, and `matches: null`). For each instrument claim, set `matches` to the index (counting from 0, in this reply's `human_claims`) of the adjudicated claim that states the same fact, or leave `null` if it states none. Two instrument claims may match the same human claim. Do not change the instrument claims or their `supported`. Done when no instrument claim is left on a guess: each is a number or `null` on purpose.
6. **Check the file.** Run `python -m splinter.eval.h2a validate --jsonl <adjudication file>`. Done when it prints a report and does not exit with status 2 (exit 1 only means the gate failed; that is a result, not an error).

Keep every file with real replies in the private repository. Never paste reply text, evidence or claims into an issue, a commit message or this repository.

# Guess first: a method for learning one person's choices

Written 2026-12-30. **Not part of the registered study.** It would run after the second round of the sealed decisions and the elicitation package, under a second public plan, written before any of its answers exist. No real answer has been used. Tags: [V] the passage was read, [Certain] measured on invented people, [Likely], [Guessing].

## The problem
After the registered questions, the Owner can give a few more hours. Two facts shape what to do with them.
- Most of what a model gets right about a person is what it would get right about anybody. "LLM predictions explain little of the deviations" from the average answer, and richer personas and fine-tuning left most of it unrecovered [V, [2608.29455](https://arxiv.org/abs/2608.29455)]. On purchases, ignoring the person already scored 86% of the retest level, and the best twin 92% [V, [2612.03130](https://arxiv.org/abs/2612.03130)].
- Past answers teach more than descriptions of the person: 28% of the retest level against 7 to 12%, 845 adults [V, [2610.03998](https://arxiv.org/abs/2610.03998)].

So the model should start from what most people would do and spend every question on how this person differs.

## The method
1. **Start from the typical person.** The untouched base model, told nothing about the Owner, says what most people would choose. A small Bayesian model outside the weights (ADR 0001) starts there and learns two things: how much this person follows the typical choice, and how far their weight on each value differs.
2. **Seal a guess.** Before each block of 48 new decisions, the Twin writes down how likely each option is. The file's sha256 goes into the public log before the block opens.
3. **Ask cold.** The Owner picks an option and says how sure they are. "Slightly" and "very" teach different amounts, so the sureness is part of what the model learns from. The response time is kept, unused.
4. **Score, and show nothing.** Every answer first tests a sealed guess and then teaches, so the running score is a fair test that needs no data set aside. The Owner sees no guess and no miss until the last block is done: with two options, a list of the misses would give away every guess.
5. **Look at the misses at the end.** Then the Owner reads all the misses and writes a sentence on each. That is for the paper's discussion and for their own Twin, not for the score.

48 decisions are asked again at least 14 days later, for the Owner's own repeat rate. Steps 1 and 3 need no new answers: they can be tried on the registered decisions, as an exploratory analysis.

**What each part takes from other fields**

| Part | From | Source |
|---|---|---|
| Sealed predictions about one person, scored later | N-of-1 science with a registry: each claim "must issue a probabilistic prediction about a future session before it occurs" (one athlete's physiology) | [V, [2610.40370](https://arxiv.org/abs/2610.40370)] |
| Predict, compare, update | Twins of social-media users: "compares predicted behavior with observed behavior, analyzes discrepancies, and generates targeted profile edits" | [V, [2612.16747](https://arxiv.org/abs/2612.16747)] |
| No reasons before the choice | Psychology: thinking about reasons "reliably increased sensitivity to moral norms", three experiments | [V, [10.1177/01461672231180760](https://doi.org/10.1177/01461672231180760)] |
| A prior that the person's data can overrule | Medical trials: "under prior-data conflict, a too optimistic use of historical data may be inappropriate" | [V, [10.1111/biom.12242](https://doi.org/10.1111/biom.12242)] |
| Scoring against the person's own repeat rate | Health choices repeat 70.6 to 80.2% after 4 to 6 weeks (605 people) and 72.5% after 2 weeks (226) | [V, [10.1016/j.jval.2017.11.012](https://doi.org/10.1016/j.jval.2017.11.012), [10.1016/j.jval.2018.02.003](https://doi.org/10.1016/j.jval.2018.02.003)] |

**What is new.** Every part exists. A search on 2026-12-30 (Lacuna, Firecrawl's paper index, PubMed, the web) found no work that joins them for one real person's everyday decisions: a start from the typical person, sealed guesses, and a running score against that person's own repeat rate. That is not proof: conjoint analysis in marketing was hardly searched. The paper says "we found no prior work", never "the first".

## What invented people show
`simulate.py`, 120 invented people, right answers on 400 new questions after 300 answers [Certain for these people; they are a model, not data]. The second number in each pair is for people whose choices rest more on lasting values. Standard errors are 0.1 to 0.3 points.

| Way of asking | Right | Against plain choices |
|---|---|---|
| Choices only | 66.2 / 72.2% | |
| **Guess first: the typical guess and how sure** | **69.8 / 74.5%** | **+3.6 / +2.3 points** |
| The same, with a weak typical guess | 67.9 / 73.6% | +1.7 / +1.4 |
| The same, with a useless typical guess | 67.0 / 73.1% | +0.8 / +0.9 |
| How sure, alone | 67.1 / 73.0% | +0.8 / +0.8 |

120 answers with guess first are worth about 300 plain ones (67.6 against 66.2%; 71.9 against 72.2%). It costs the Owner one tap that the form already has.

The gain rests on one guess that only real data can check: that the base model's idea of the typical choice agrees with the part of a choice that people share (r .7 here, .4 for "weak", 0 for "useless").

**What was tried and dropped**
- **A sentence on every miss.** This was the first design. An independent review found that it depends on what the sentence says. If it states the person's lasting reason, +1.8 / +1.5 points. If it says what decided this one case, −0.2 / +0.4. If it is an excuse for the answer, −2.0 / −1.6, because misses are where chance decided. People do defend answers they did not give (choice blindness). Whether reasons help this Owner is testable on the 60 registered decisions with reasons, before anybody writes another.
- **A tap, "that's me" or "just this case".** Our own idea, after attribution research: +0.3 / +0.4 on top of guess first if the tap is right three times in four. Too little for one more tap on every question.
- **Amounts** ("how late before you would skip it?"): +1.0 / +1.3 if people were as steady with amounts as with choices, −2.2 / −3.6 with twice the noise, a quarter of "never" and slightly different weights. A handful stays useful for the profile's words.
- **Asking twice to learn more:** 1.0 to 1.1 points worse than new questions. Repeats are for the ceiling.
- **Starting from a crowd's average weights:** +2.2 to +2.7 points at 60 answers, +0.3 to +0.5 at 300; a wrong crowd costs about 5 points at 60. No open dataset was found with everyday dilemmas answered by many people under one id each.

## What it can and cannot show
`power.py`, 200 invented people:

| Question | Shown by counting right answers | Shown by the log score |
|---|---|---|
| Does guess first beat plain choices, over 240 sealed answers? | 32 / 27% of people | 60 / 52% |
| Are the 240 extra answers worth it: 300 answers against the first 60, on 200 other questions? | 43 / 54% | 74 / 83% |

So the **log score** of the sealed guesses is the measure, the second question is the main one, and the first is an estimate with an interval. One person cannot settle which way of asking is best; that needs more Owners.

Computed from the same answers, at no cost to the Owner: the model without the typical guess, without the sureness, and fed the Owner's answers shuffled between questions, which must fall back to the typical guess.

## The human score to beat
In medicine, relatives and chosen representatives predicted a patient's treatment choices with 68% accuracy: 16 studies, 2,595 pairs [V, [10.1001/archinte.166.5.493](https://doi.org/10.1001/archinte.166.5.493)]. Nobody has that number for this Owner. Three friends who answer 60 of the decisions "as they think the Owner would" would give it. It needs their own consent first, and it has had no ethics review.

## Before it runs
1. The registered study's questions are finished: both rounds, the habit probe, the interview, the questionnaires, the 60 decisions with reasons.
2. A second public plan describes it, with these outputs attached, before the first of the 240 answers.
3. The typical guess is measured on the 60 decisions with reasons: does the base model's guess for "most people" predict anything? If not, step 1 is dropped.

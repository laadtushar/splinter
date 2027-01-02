# Freeze day: what the Owner does

On freeze day the cutoff date is fixed and the test messages are sealed. The commands are in [`freeze-day.md`](freeze-day.md). This page lists only what needs the Owner, in order. The file names are in the private working folder (`$PRIV`) unless the line says otherwise, and the private note is the Owner's own record of the day.

**Times:** a time marked * is a guess, and nobody has measured it. "Calc" means a count times a guessed time for each item. Most of the work can be done in parts, over several days.

## Before the day

| | What | When | Time | Where | Done when |
|---|---|---|---|---|---|
| 1 | Confirm, or correct, what is written about the files read on 6 and 18 December | now | 5 min* | [`docs/deviations.md`](../deviations.md), entry 2 | You have said it is right, or what is wrong |
| 2 | Tell the people whose old messages are kept, and take out everybody who says no | at least 2 weeks before | 1 to 2 h* | the draft in the private repository's `consent/` | The date sent and the number of refusals are in the private note, and the refusals are in `consent/withdrawn.txt` |
| 3 | Get the December exports and import them. The mail file stays on your computer | before the day | not known | [`gmail-import.md`](gmail-import.md); step 3 | Step 3's checks pass |
| 4 | Say which kind of relationship each conversation is: friend, professional or work | before step 3 | 30 min* | your settings file, `config/owners` in the private repository. It does not exist yet | Step 3 prints no conversation as `unclassified` that you can name |
| 5 | Choose the raters: friends who will chat with the Twin, and 6 to 12 strangers. Write one line for each | before step 4 | 15 min* | `roster.jsonl`; example in step 4 | Step 4 prints a count for every friend's code |

## On the day, and the days after it

| | What | When | Time | Where | Done when |
|---|---|---|---|---|---|
| 6 | Look at the counts. The rule chooses the cutoff month, not you | step 4 | 15 min* | the screen | It prints `T =` and a month, and you copied the table to the private note. If it prints `T = none`, or fewer than 5 friends have 40 usable messages, stop and decide first |
| 7 | Check about 640 drafted questions and up to 100 drafted topics. Approve, edit or reject each; reword a question marked as too close to the message | step 8 | 6 h (calc, 30 s each*) | `dev_review.csv`, `frozen_review.csv`, `topic_review.csv` | Every row has a decision |
| 8 | Write 200 questions whose true answer you did not know at the date given: 100 where things changed later, 100 where you learned of it later | step 8 | 10 h (calc, 3 min each*) | `abstain_authored.json` | Each row you keep says `owner_verified: true` |
| 9 | Write down the time, then write 60 questions that ask for your opinion, with your real answers | step 8 | 3 h (calc, 3 min each*) | `opinion_authored.jsonl` | It has 60 lines, and the time was noted before the first answer |
| 10 | Read the description of you that the Twin made from your messages. Accept or reject it; never edit it. At most two new tries | step 11 | 20 min* | `self_model_brief.txt` | Your verdict and the date you read it are in the private note |
| 11 | Read the short version of it, and accept or reject it in the same way | step 11b | 5 min* | `bio.txt` | The same |
| 12 | Fill in, initial and date the sheet of numbers that fixes the test | step 12, before any model is chosen | 1 h* | a copy of [the template](../research/freeze-addendum-template.md), in the private repository | It is committed, with your initials and the date in section 8 |

## After the day: marking

| | What | When | Time | Where | Done when |
|---|---|---|---|---|---|
| 13 | Write down how the trained model's replies will be made (the path and the batch size) | before its first reply | 5 min* | the A3 entry in section 7 of the template; [`laptop-training.md`](laptop-training.md), step 6 | Both are in the committed sheet |
| 14 | Mark every factual claim in 100 replies. Mark 20 of them again | step 17c; the 20 at least 14 days later | several hours (runbook, a guess) | `h2a_sheet.jsonl`, then `h2a_validation_recheck.jsonl`. Never open `h2a_judge_verdicts.jsonl` | Step 17c's check runs and prints pass or fail |
| 14a | Mark every factual claim in 50 of the real test replies, without seeing the list a program made. Only if step 17c's check passed | step 18, before line 15 | about half of line 14 (a guess) | `h2a_missed_sheet.jsonl`, then `h2a_missed_annotations.jsonl`. Never open `h2a_missed_judge.jsonl` | `missed-score` runs without an error |
| 15 | Mark up to 300 claims, to check the automatic judge | step 18 | 2 h (runbook, a guess) | `h2a_check_sheet.jsonl` | No row is empty |
| 16 | Label about 1,600 answers. Label a sample again | steps 19 and 22; the sample at least 7 days later | 13 h (runbook, 30 s each*) | the sheets of steps 19 and 22 | The scoring in step 24 accepts the files |
| 17 | Write 150 questions on what friends told you, then label about 300 answers | step 24b | 5 h (runbook, a guess) | `cqa_review.csv`, then its sheets | Step 24b's score runs |

## Friends and strangers rate

| | What | When | Time | Where | Done when |
|---|---|---|---|---|---|
| 18 | Say which of your own posts and texts anybody could already read. Only those are shown to raters | step 27, before the rating pages are built | 30 min* | `public_topics.txt` | You decided on every line. If none is public, that one test is not run |
| 19 | Set the date on which rating ends, at most 12 weeks after the first rating | before the first invitation | 5 min* | section 7 of the template | The date is in the committed sheet |
| 20 | Read the notice that raters agree to, then invite them | step 27 | 1 h* | `core/src/splinter/twin/templates/rating_notice.txt` | Every rater has an invitation |
| 21 | Give the answer key to a person you trust. Then delete your copy | step 27, when the pages are built | 15 min* | `rating_key/rating_key.jsonl` | Their number for the file (`sha256sum`) equals the one printed, and your copy is gone |

## Beside all this: the questions about decisions

These do not wait for freeze day. They have an order of their own, and the order matters.

| | What | When | Time | Done when |
|---|---|---|---|---|
| 22 | Before you go on with the sealed questions: the fingerprints (sha256) of both question banks are written down and dated | now | 5 min* | Both are in the elicitation addendum |
| 23 | Answer the 200 sealed decision questions, twice | any time; the second round at least 14 days after the last answer of the first | 1 to 2 h each round (calc, 20 to 30 s each*) | Each round has 200 answers |
| 24 | The rest of that addendum is written and committed | before the interview opens | 30 min* | It has the fingerprint of every file you will be asked from |
| 25 | The interview (52 answers), the questionnaires (273 items) and 60 decisions with a one-line reason each, answered once | only after both rounds of 23 | 90, 45 and 45 min (planned) | All three are saved |
| 26 | Answer 51 of those items again | at least 14 days after each first answer | 12 min (planned) | All 51 are saved |
| 27 | Write down the moment the questions closed. The plan calls it E, and nobody can set it earlier | when 25 is finished | 1 min* | The time, with its time zone, is in the addendum |
| 28 | Write down real decisions as you make them. One made before E does not count | from E on | 2 min each* | One line each in `real_decisions_log.jsonl` (step 26) |
| 29 | Answer the 40 questions on habits, before you read any reply to them | before step 26 scores them | 20 min* | 40 lines in `habit_answers.jsonl` |
| 30 | List everybody you may have named in your answers, then check up to 120 drafted questions about them | step 25 | 2 h* | Every row has a decision |

**If the description in line 10 is read before both rounds of line 23 are finished,** write that date in section 7 of the template. Reading it may change an answer, so the paper must give the date.

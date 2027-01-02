# Departures from the plan

Every departure from the study's plan is written here before the results it could affect are opened. The plan asks for this in its section 5, "Deviations policy" ([`preregistration-draft.md`](research/preregistration-draft.md)). Last updated: 2027-01-02.

**This study is not called pre-registered.** The plan was never filed with a registry. It is public in this repository, and GitHub records when each change to it was merged. That is weaker than a registry, because the owner of a repository can rewrite its history or delete it ([Amendment 2l](research/preregistration-draft.md)). In the plan and the code, "registered" means fixed in the public plan before the test set was made.

**Where the study stood when these were written.** There was no sealed test set, no reply from any version of the Twin on real data, no score and no rating. So no departure below was made after seeing a result. Three of them (7, 8 and 9) were made after seeing counts of messages, and each says so.

**How to read it.** Each entry says what was planned, what was done, why, what it changes, and where it is recorded. The amendments and the research log are the source; if a line here differs from them, they are right and this file must be corrected. Nothing here names a person or quotes a message.

## A. What was done differently from what was written

### 1. The plan was not filed before the December exports were opened to the study (2026-12-31)

- **Planned:** file the plan with the Open Science Framework (OSF) before any December export is opened, counted or imported (section 7, step 1; Amendment 2i, item 1).
- **Done:** the Owner decided not to file for now. Since Amendment 2l was merged, the exports may be opened.
- **Why:** it was the Owner's decision, taken after being told what it costs. The record gives no further reason.
- **What it changes:** the study cannot say that a registry held its plan when the test data became readable, and the paper does not call it pre-registered. The rule that chooses the cutoff month, the sealing of the test set and the consent rules stay as they were.
- **Recorded in:** Amendment 2l; research log, 2026-12-31, "the December exports are opened without filing the plan".

### 2. Some exported files and some sent email were read earlier (2026-12-06 and 2026-12-18, found on 2026-12-24)

- **Planned:** no export is opened before the plan is posted. An export opened earlier is reported as a departure, with the date and what was seen (Amendment 2i, item 1, which was written after these readings).
- **Done:** the coding agent searched eight daily Instagram exports, those of 1 to 5 and 15 to 17 December. Almost all their chat folders were empty. It copied three small message files and one list of viewed stories to its private working folder. Two of the message files came from chats whose partners had given no consent. The names of the chat folders, the numbers of messages and their dates were seen, the last time on 2026-12-23. On 2026-12-06, with the Owner's approval, it also counted the Owner's sent email threads by recipient and period, and copied part of the email sent up to 2022.
- **Why:** the record gives no reason for the reading. The first text of Amendment 2i said that only file names, sizes and dates had been seen. That was wrong, because it was written from the state of the files and not from the history of what had been read.
- **What it changes:** none of it was imported, labelled, or used for the cutoff, a sample size or any other choice. The agent's copies were deleted on 2026-12-24.
- **Recorded in:** Amendment 2i, item 1; research log, 2026-12-24, the entries on Amendments 2i and 2j.
- **Confirmed:** the Owner read this record and confirmed it on 2027-01-02.

### 3. One model, not three, had decided which messages are private (2026-12-06 to 2026-12-22, corrected on 2026-12-24)

- **Written in the plan:** two models labelled every source, a third settled their differences, and the Owner decided where all three differed (Amendment 2e, item 13).
- **Done:** one model had sorted every stored message. The labels of the other models existed and were never applied. The Owner decided none of the 30 messages on which all three differed.
- **Why:** the record gives no reason. It was found when the plan was compared with the history of what had been run.
- **What was done about it:** all 35,322 messages were read again on 2026-12-24 by the three-model rule. 90 of the Owner's messages moved into the private part and 83 moved out. A dry run on counts gave the same cutoff month before and after.
- **What it changes:** no friend had access and no model had been trained, so no wrongly sorted message had been used. The labels are still a model's, and no person has checked one.
- **Recorded in:** Amendment 2j, item 1; research log, 2026-12-24, "the plan checked against the record of what was done".

### 4. Who ticked the names to hide, and where private data is kept (corrected on 2026-12-24)

- **Written before:** the paper's draft said that a person ticked the names to hide, and that the key for the hidden names, the private messages and the sealed questions never leave the Owner's machines. Amendment 2i, item 3 said that the index of private messages "never goes to a cloud".
- **Done:** the coding agent ticked the names, at the Owner's request, and no second person checked them. The key, the private messages and the sealed questions are also in the Owner's private online repository, and the agent works on copies in a private cloud session.
- **Why:** the sentences had not been compared with what was done.
- **What it changes:** the statements, not the data. The rule is now written as it is: these things never go to Modal (the rented graphics processors) and never to the public repository.
- **Recorded in:** Amendment 2j, items 2 and 3; research log, 2026-12-24, the same entry.

### 5. Real messages may be used for training away from the Owner's laptop (2026-12-19 to 2026-12-22)

- **Planned:** real text trains only on the Owner's own laptop (decision of 2026-12-18, `training-protocol.md`).
- **Done:** three changes were allowed. On 2026-12-19, one exploratory run on Adaption AutoScientist, on the Owner's own words only and outside the main test (Amendment 1, item 7). On 2026-12-20 and 2026-12-21, training and reply generation on Modal (Amendments 1l and 1m). On 2026-12-22, the finished test prompts may go to Modal too, with the messages found for them (Amendment 2e, item 7).
- **Why:** each was the Owner's decision. The record gives no further reason.
- **What it changes:** where training may run, not what is tested. No model had been trained on real text by 2026-12-31. Amendment 2i, item 3 later narrowed this: a reply that a rater will read is made on the Owner's machine.
- **Recorded in:** the amendments named above; research log, 2026-12-19 (which calls it a deviation, by the Owner).

### 6. The base-model comparison gained two models and newer software (2026-12-22)

This experiment, EXP-001, has a plan of its own and uses invented messages only.

- **Planned:** compare two models, Qwen3-4B-Base and Gemma 3 4B.
- **Done:** Qwen3.5-4B-Base and Gemma 4 E4B were added, all on one newer set of software. Points the plan left silent were fixed, such as five repeated runs and when a model is left out. Gemma 4 was then left out because it ran out of memory on a 12 GiB limit. Gemma 3 has not run, because access to it is missing.
- **Why:** the training protocol of 2026-12-18 named the newer models, and they do not load in the older software.
- **What it changes:** the choice of base model is now among more candidates. The decision to add them was made before any output existed, and no score has been read.
- **Recorded in:** [EXP-001](experiments/EXP-001-hinglish-register-retention.md), "Deviations"; research log, 2026-12-22.

### 7. Group chats no longer limit the cutoff month (2026-12-22, after seeing counts)

- **Planned:** five kinds of conversation must each have enough test messages after the cutoff (decision D7, 2026-12-18).
- **Done:** four kinds must: one-to-one chats with friends, professional messages, work, and the Owner's own writing. Group chats are still sampled and reported if there are any after the cutoff.
- **Why:** a dry run on counts showed 79 usable group-chat messages, the last from July 2024. That kind alone would have set the cutoff years earlier.
- **What it changes:** the cutoff can be later, and the study may say little or nothing about group chats. The Owner decided it knowing the counts, but no message content or result was used.
- **Recorded in:** Amendment 2f, item 3.

### 8. Work calls are read with every speaker's lines (2026-12-22, after seeing counts)

- **Planned:** only the Owner's own lines of a call are kept, as a document.
- **Done:** the calls are imported as conversations with every speaker. Every speaker had consented.
- **Why:** with the Owner's lines alone, the kind "work" stayed empty and no cutoff month qualified.
- **What it changes:** the Owner's spoken replies can become test messages. They are transcripts of speech, so results are reported by kind.
- **Recorded in:** Amendment 2f, item 4.

### 9. Removing repeated texts from the training messages was lost, then restored (2026-12-23 to 2026-12-31, after counting)

- **Planned:** the training protocol of 2026-12-18 asked for repeated texts to be removed from the training messages.
- **Done:** Amendment 2i, item 5 (2026-12-23) replaced that point by a comparison with the test set, and the removal was never built. Amendment 2n (2026-12-31) restored it: of a text of five words or more that the Owner sent several times, only the earliest copy is trained on.
- **Why:** it was found by counting. 313 of the 14,592 texts that may be trained on repeat an earlier one.
- **What it changes:** the training messages. Nothing had been trained on real text.
- **Recorded in:** Amendment 2n; research log, 2026-12-31, "the stored messages were written again".

### 10. The Owner alone checks the instrument that counts unsupported claims (2026-12-22)

- **Planned:** the Owner and a second person each mark 100 replies (Amendment 1c, item 3).
- **Done:** the Owner marks all 100, and marks 20 of them again at least 14 days later.
- **Why:** every one of these replies answers another person's message, which only the Owner may read.
- **What it changes:** the check shows how steady one person's marking is, not whether two people agree. The pass marks stay the same.
- **Recorded in:** Amendment 2h, item 1 (it replaces Amendment 2g, item 2).

### 11. No ethics opinion is sought (2027-01-02)

- **Planned:** an independent opinion, sought while the first friends chat (section 6; Amendment 2l, item 5).
- **Done:** none is sought. Complaints go to the Owner, and no second person is named.
- **Why:** it was the Owner's decision. The record gives no further reason.
- **What it changes:** nobody independent has judged the safeguards, and the paper says so. Some journals may refuse the paper for it. No test changes.
- **Recorded in:** Amendment 2o, item 4; research log, 2027-01-02.

## B. Rules that an amendment replaced before there was a test set

The plan was changed openly, by dated amendments, before any test set existed. These are the changes that replaced an earlier rule on what is compared, asked or counted. The amendment holds the reason and the exact words. Amendments that only filled a gap or corrected a sentence are not listed.

| Date | Earlier rule | Rule now | Amendment |
|---|---|---|---|
| 2026-12-19 | The full Twin (A3) writes with Claude | It writes with the fine-tuned 4B model; the Claude version is kept as A3o | 1, item 4; 1b, items 1 and 2 |
| 2026-12-19 | 40 trials per friend for each of A0 and A3 | 50 trials each | 1, item 6 |
| 2026-12-21 | The order of the compared versions follows a Latin square | All versions are shuffled together | 1r, item 4 |
| 2026-12-21 | A rating prompt is used only if every version gave a usable reply | Each prompt is given to a version before replies exist; an unusable reply is a lost trial | 1y, item 3 |
| 2026-12-22 | A friend rates in two sittings | Four sittings | 2d, item 1 |
| 2026-12-22 | The persona-prompt version (A1) runs on Claude | It runs on the Twin's own model | 2e, item 1 |
| 2026-12-22 | The interval for H3b comes from a percentile bootstrap | It comes from a studentised bootstrap | 2e, item 3 |
| 2026-12-22 | The Owner decides where all three models differ on whether a message is private | Such a message is treated as private | 2g, item 5 |
| 2026-12-22 | A probe in the style of VIBE-Bench | A probe of 40 habit questions, with no test | 2h, item 2 |
| 2026-12-23 | Every reply is written with the Owner's full access | A reply that a rater will read is written under a friend's rules | 2i, item 3 |
| 2026-12-26 | H3a, H3b and H5 each pass on one condition | Each needs a further condition, which makes a claim harder to reach | 2k, items 1 to 3 |
| 2027-01-02 | A trial whose generated reply gives itself away is dropped and counted | It counts as one in which the friend spotted the reply, in every arm | 2o, item 1 |
| 2027-01-02 | Nine friends rate | Eight friends rate: one of the nine accounts was a second account of the Owner's own | 2p, item 1 |

## C. What is not in this file

- **Departures from the product specification** (how the app works, not how the study is done). There are four, in the research log under 2026-12-20.
- **Outcomes the plan already provides for**, such as the Owner scoring the claims when the automatic check fails its own test. The plan says that taking that route is not a departure.

## D. What must be added if it happens

The plan, the runbooks or the log already say that each of these is a departure:

- the Owner rejects all three builds of the self-description (the "Self-model brief"), so none is used (research log, 2026-12-20);
- the trained model fails the memorisation check, so it makes no replies for the raters (`laptop-training.md`, step 5a);
- one of the compared versions is never run (`freeze-day.md`, steps 26 and 26b);
- what friends may see is narrowed after the test set is sealed (research log, 2026-12-21).

A change to a primary outcome, to the 5% or 0.75 limits, to a margin, to the sealed test set or to the compared versions, made after any result is seen, is more than an entry here. The plan then asks for a new registration, and the original results are still reported.

**To add an entry:** copy the form of part A, give the date, and commit it before the results it could affect are opened.

# Re-notice plan: every Grantee, before 13 May 2027

**Task, dated:** re-notice every Grantee so that each has seen and agreed to the new notice **before 13 May 2027**. Send by **1 Mar 2027**; hard deadline **12 Apr 2027** (31 days before the date). Owner: the Owner. Status: drafted 2026-12-25, not reviewed, not sent.

This is an operations plan, not legal advice. Whether the Indian Act reaches this project at all is a legal question for the ethics reviewer; the plan assumes it might, because one wrong guess costs a re-notice and the other costs a breach of the Act.

## Why 13 May 2027

The Indian Digital Personal Data Protection Act 2023 is switched on in steps. G.S.R. 843(E), published 13 Nov 2025, says sections 3 to 5, most of section 6, sections 7 to 10 and others come into force "eighteen months from the date of publication of this gazette" (https://www.meity.gov.in/static/uploads/2025/11/c56ceae6c383460ca69577428d36828b.pdf). Rule 1(4) of the DPDP Rules 2025 gives the same 18 months to rules 3, 5 to 16, 22 and 23 (https://www.meity.gov.in/static/uploads/2025/11/53450e6e5dc0bfa85ebd78686cadad39.pdf). 13 Nov 2025 plus 18 months is 13 May 2027. [Certain: both texts read 2026-12-19]

This matches the date in `docs/research/paper-method.md` and `docs/research/legal-pii.md`. The sourced date is the same. One thing to watch: those notes mention a proposed shorter timeline and a 5 Oct 2026 Removal of Difficulties Order that reworded ss.9 and 10. Neither moved the 18-month date in the gazette text read here. [Likely: the order was not read in the Gazette] The government named 13 May 2027 again on 14 Nov 2026 (https://www.pib.gov.in/PressReleasePage.aspx?PRID=2336151, read 2027-01-02). [Certain] Re-check the Gazette in Feb 2027 and again on 1 Apr 2027. Done when both checks are logged in `docs/RESEARCH_LOG.md`.

## What the re-notice must contain

The Act's notice duty (s.5) and the Rules' notice rule (Rule 3) both start on the same date (S1, S2, S3). What they say, in the text read:

- Act s.5(1): the notice goes with or before the request for consent and tells the person "the personal data and the purpose for which the same is proposed to be processed"; "the manner in which she may exercise her rights under sub-section (4) of section 6 and section 13"; and "the manner in which the Data Principal may make a complaint to the Board".
- Act s.5(2): for consent given before the Act starts, the notice is due "as soon as it is reasonably practicable", and processing may continue until the person withdraws. This is why the plan gives a date before 13 May 2027, not after.
- Act s.5(3): "the option to access the contents of the notice ... in English or any language specified in the Eighth Schedule to the Constitution." Act s.6(3) says the same for the consent request and adds contact details of "any other person authorised by the Data Fiduciary to respond to any communication from the Data Principal".
- Rule 3: the notice must stand on its own ("understandable independently of any other information"); be in "clear and plain language"; give "an itemised description" of the personal data; give "the specified purpose or purposes of, and specific description of the goods or services to be provided or uses to be enabled"; give the link to the website or app and describe other means to "withdraw her consent, with the ease of doing so being comparable to that with which such consent was given", to exercise her rights, and to "make a complaint to the Board".

So the new notice (version `<next>`) lists:
1. Each kind of personal data, itemised: chat messages to the Twin (Transcripts), feedback, the sign-in email address, display name, and messages the Grantee sent the Owner that sit in the Owner's Records (a separate consent, `docs/research/paper-method.md`). It also says that the Owner can read the chats. Done when the list matches what the tables hold (check `supabase/migrations/`).
2. The purposes: the Twin chat, and the research study with its end date, 31 Dec 2028. A Grantee's message can be the prompt of a preference example when the Owner rewrites or picks a reply (`feedback/build.py`), so the notice names training too. It also says that their words to the Twin are quoted in the paper only after they saw the exact words and agreed (Owner, 2026-12-25). Such examples train on the Owner's machine only: Amendment 1l's list for Modal does not hold them. Transcripts and feedback are kept until the Grantee withdraws or that date, when they are deleted with every name and sign-in email (`docs/runbooks/study-end.md`). Taking part is for people who are 18 or over, and the notice says so. The Records and the trained versions are kept after it, for the Owner's private Twin (Owner, 2026-12-25), so the notice names that purpose: the ICO's exception for research covers data kept for research only ("This must be your only purpose", S6).
3. That the Twin is an AI (existing rule).
4. How to withdraw: the withdraw button in the chat ends the Grant and erases Transcripts and feedback; the same ease as agreeing. The name and sign-in email are then deleted by hand within 7 days; counts, times and the record of agreeing and leaving are kept. Plus a second route (email the Owner) for a Grantee who cannot open the chat. The notice also promises that a version of the model trained on a preference example with their message in it is taken out of use and trained again without it (Owner, 2026-12-25; `docs/runbooks/withdrawal.md`, step 5).
5. How to exercise rights (see the existing notice for access and erasure), and how to complain to the Data Protection Board of India. Also, for UK Grantees, to the ICO. On 2 Jan 2027 the Board had a portal, https://dpbi.gov.in, and no published way to complain that could be found (`docs/runbooks/breach.md`, step 7.3). Done when both are named with the current official address, checked in the week of sending.
6. The contact for questions: the Owner's contact as in the current notice. Placeholder here: `<Owner contact>`.
7. Who else processes the text and where it is kept: the kinds of companies (hosting, email, language models), that names are replaced first where they are, and the countries. The current notice does not say this (found 2026-12-24). What a Grantee types in the chat reaches the language model as typed: the service holds no Pseudonym key. The vendor's public page says API text is deleted "within 30 days of receipt or generation", with exceptions, and is not used for training "by default" (S4, S5).
8. How a breach would be told: by email to the address they sign in with (`docs/runbooks/breach.md`).

Each item is checked against the text above by the ethics reviewer before sending. Done when the reviewer has signed the draft in the private note.

## Language choice, revisited

v0 is English only. This was an accepted risk: Indian participants may prefer an Eighth Schedule language, which s.5(3) favours (`docs/research/ethics-review-routes.md`, `docs/research/paper-method.md`).

Revisit it now:
1. Ask each Grantee, in the message that tells them a new notice is coming, which language they would like the notice in. Done when every Grantee has been asked.
2. Offer every language a Grantee asks for, if it is in the Eighth Schedule or English. If a language is requested, have the translation checked by a second person who reads it. Done when each translation has a named checker in the private note.
3. Decide: either the notice is offered in each requested language, or the Owner records in `docs/RESEARCH_LOG.md` why not. Done when the log entry exists.
4. The app stores the language on each agreement already (`access.consent_record.language`). Today it can only store `en` (`twin/notice.py`), so a notice in another language first needs that changed; until then the choice is kept in the private note. Done when a Grantee's chosen language is that value on their new row.

## How agreement is recorded

Built in Twin v0: the server side in S4a, the web screens (notice, agree, chat, withdraw) in S4b (`web/`). Not yet deployed. The rating page's own notice (Amendment 1w, consent records of kind `rating`) works the same way: its version is the hash of its text, so a changed text is agreed to again.

- The table `access.consent_record` has `notice_version`, `scope_version`, `language`, `purpose`, `event` (`agreed` or `withdrawn`) and `at`. It is append-only; a Grantee can insert only an `agreed` row for its own active Grant.
- When the notice version in the Owner's config changes, the next request in any conversation returns the notice and no reply, and the Grantee cannot chat until they agree; agreeing writes a new `agreed` row with the new `notice_version` and their `language` (tests `test_changing_the_notice_version_forces_a_new_agreement` and `test_no_reply_before_agreement_and_the_agreement_is_recorded` in `core/tests/test_friend_gate.py`). [Certain: tests]
- Not planned: ticking on the Grantee's behalf, or treating silence as agreement.
- Proposed, not decided: for a Grantee who does not come back before the deadline: the Owner writes to them once more. If they still have not agreed by 13 May 2027, the Owner pauses their Grant. A pause is not erasure; the Owner decides about erasure with the ethics reviewer. Done when the pause or erasure is logged for each.
- Count only; the list of who agreed stays in the private data repo, not here.

## Dates

| Date | Step | Done when |
|---|---|---|
| 15 Jan 2027 | Draft the new notice and the language question (written 2026-12-25; the Owner has not read it yet) | Draft in the private note |
| 1 Feb 2027 | Ethics reviewer reads the draft; re-check the Gazette for date changes | Reviewer sign-off and a log line |
| 15 Feb 2027 | Web screens and server side deployed (both built and tested: S4a, S4b) | A Grantee on the deployed app sees the new notice and their agreement writes a row |
| 1 Mar 2027 | **Send the re-notice to every Grantee** | Count sent equals count of Grantees |
| 29 Mar 2027 | Chase anyone who has not agreed | Count agreed is logged |
| 12 Apr 2027 | **Hard deadline**: every Grantee has agreed, or the Owner has paused their Grant | Count agreed plus paused equals count of Grantees |
| 13 May 2027 | DPDP duties start | Breach runbook step 7 applies |

The margin is 31 days between the hard deadline and 13 May 2027. Done when the table is all ticked in the private note.

## People who wrote old messages and are not Grantees

The notice above never reaches them. The Owner keeps the Records after the study (item 2), so each of them gets a short message of their own (Owner, 2026-12-25): what the study is, that their messages stay after it for a private Twin, who processes them, and that one word is enough to have them removed. The Owner sends it by hand; no program does.

- It goes out before the freeze if possible. Somebody who says no then leaves the data before any test item is drawn.
- Whoever says no is removed with the private data repository's procedure for one person.
- Done when each person is ticked as told or not reached, and every no has been carried out. Counts only are recorded.

## Sources

- S1 G.S.R. 843(E), 13 Nov 2025: https://www.meity.gov.in/static/uploads/2025/11/c56ceae6c383460ca69577428d36828b.pdf [Certain]
- S2 DPDP Rules 2025 (G.S.R. 846(E)), Rules 1 and 3: https://www.meity.gov.in/static/uploads/2025/11/53450e6e5dc0bfa85ebd78686cadad39.pdf [Certain]
- S3 DPDP Act 2023, ss.5 and 6: https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf [Certain]
- S4 Anthropic Privacy Center, "How long do you store my organization's data?": https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data, read 2026-12-25 [Certain]
- S5 Anthropic Privacy Center, "Is my data used for model training?": https://privacy.claude.com/en/articles/7996868-is-my-data-used-for-model-training, read 2026-12-25 [Certain]
- S6 ICO, "Principle (e): Storage limitation": https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/data-protection-principles/a-guide-to-the-data-protection-principles/storage-limitation/, read 2026-12-25 (the page says it is under review) [Certain]

# Breach runbook

Follow this when you think personal data held by the Twin has been exposed, or a vendor tells you it was. Work top to bottom. Each step ends with a "done when" you can check. Do not wait to be sure before step 1.

This is an operations checklist, not legal advice. Where it says what a law requires, it quotes the source in the Sources section. The Owner takes every decision here: the study has no ethics reviewer (Amendment 2o item 4). When a legal question decides the matter, ask the regulator's helpline or a lawyer first.

Terms (Owner, Grantee, Grant, Record, Vault, Transcript) are in `CONTEXT.md`. Re-notice of Grantees before the Indian duties start is a separate task: `docs/ethics/re-notice-plan.md`.

## 0. What counts as a breach here

A breach is any unauthorised access, disclosure, alteration, loss or destruction of personal data that the Twin holds, or a loss of access to it. The Indian Act's wording is "any unauthorised processing of personal data or accidental disclosure, acquisition, sharing, use, alteration, destruction or loss of access to personal data, that compromises the confidentiality, integrity or availability of personal data" (DPDP Act s.2(u), source S4). Treat the UK and Indian meanings as the same for this runbook.

The data stores in scope:

| Store | What it holds | Where the notice comes from |
|---|---|---|
| Supabase Postgres (one project per Owner) | pseudonymised Records, Grants, consent records, Transcripts, feedback | Supabase email (step 3) |
| Cloud Run service and its secrets | the database address with the `twin_core` password, the Anthropic key and the Owner config; if set, the JWT secret, the Resend key, the frozen manifest, the Vault index with its key (these two files may be in a private Cloud Storage bucket of the same project instead), and the vignette files. The Supabase service-role key and the pseudonym key are never mounted | Google Cloud email (step 3) |
| Private data repo | real Records, the Vault, labels, consent records, held-out vignettes, the pseudonym key. **The key sits beside the Records: if somebody else has read this repo, treat every hidden name as known** | GitHub (step 3), or you notice it |
| The Owner's Drive | raw exports, with real names and other people's messages | Google account email, or you notice it |
| The coding agent's cloud session | working copies of the raw exports, the private data repo and the key | the account at claude.ai, or you notice it |
| Private pages on claude.ai | vignette and habit questions with the Owner's answers, the paper draft | the account at claude.ai, or you notice it |
| The Owner's laptop | the Gmail mailbox; after training, adapters, replies and results | you notice it: loss, theft, malware |
| Modal, from the first real training run | pseudonymised training examples and test prompts, for the length of a run (Amendments 1l, 1m, 2e) | Modal email (step 3) |
| Artifact `splinter-db-dump` of the private data repo | encrypted daily dump, 30 days, of the `records`, `access` and `twin` schemas (`docs/ops/db-restore.md`) | GitHub, or you notice it |
| Anthropic API | prompts and replies in transit and in the vendor's retention | Anthropic email (step 3) |
| Resend (sign-in email) | Grantee email addresses, sign-in messages | Resend email (step 3) |
| Vercel (the web pages) | the pages and visitors' connection data; no message and no sign-in token: the session stays in the browser's localStorage, and the browser talks to the service and to Supabase directly | Vercel email or a notice on its site (step 3) |

Also a breach: a reply that quotes another person's words or a Vault detail to a Grantee. Log it as in `docs/incidents.md` and handle it with step 6; it only becomes a notifiable breach if you decide so in step 4.

Not a breach: a failed sign-in, a rejected request, an outage with no loss of data.

## 1. First hour: contain

Write down the time you became aware (UTC) before anything else. The clocks in steps 5 and 6 start there.

1. **Note the time.** Done when you have a line "aware at <UTC time>" in a private note (not in this repo).
2. **Pause the service.** Set the Cloud Run service to zero traffic or delete its public access. Done when a request to the Twin URL from outside returns an error, not a reply.
3. **Revoke keys.** Rotate, in this order: the Supabase service role key and JWT signing keys, the Cloud Run secrets, the Anthropic API key, the Resend API key, the `DUMP_PASSPHRASE` and `SUPABASE_DB_URL` secrets of the private data repository. Revoke any Grantee session you suspect. If the private data repo, Drive, the laptop or the cloud session is affected: sign every device out of the Owner's GitHub, Google and Claude accounts, change their passwords, and revoke GitHub tokens, app installations and the Modal token. Done when each old key fails a test call and the new keys are stored only in the secret manager.
4. **Preserve logs.** Export Supabase, Cloud Run and GitHub Actions logs for the 30 days before the time of awareness. Store them in the private data repo, never in this repo. Done when the export exists and its file hashes are noted.
5. **Do not delete evidence.** Do not drop tables, rewrite history or delete the artifact until the review in step 7. Done when nothing in the affected stores has been deleted since you noted the time.

## 2. Find out what happened

1. List which stores in section 0 are affected, and which Grantees' Transcripts, feedback or sign-in emails are in them. Use Grant ids and display names from the private data, never from this repo. Done when you have a private list of affected Grantees, possibly "unknown yet".
2. Write down: what happened, when it began, when it ended (or "ongoing"), what kinds of data. Done when each of the four has an answer or the word "unknown".
3. Decide the risk level (see step 4 for the tests). Done when the decision and its reason are in the private note.

## 3. Incoming notices (a vendor tells you)

| Vendor | What it commits to | How it arrives |
|---|---|---|
| Supabase | Written notice "without undue delay, and where feasible, within forty-eight (48) hours" after it becomes aware of a Security Incident (source S1) | Written, "to the contact details for Customer associated with its Supabase account". The terms do not name the address: check which email the Supabase account uses and that you read it. |
| Anthropic | Written notice "without undue delay, but in any event within 48 hours" (source S7) | "to the address provided to Anthropic", or through its console or website (source S13). Check the account email. |
| Google Cloud (Cloud Run) | Notice "promptly and without undue delay" of a Data Incident, no fixed hours (source S2) | To the "Notification Email Address", which the customer must keep "current and valid" (source S2). Google's page on Essential Contacts puts "Data breach incidents and privacy notifications" in the category Security and sends them to the Organization Administrator when nobody is named (source S14). A project made with a personal account has no organisation [Likely], so name a Security contact on the project. |
| Resend | Inform "without undue delay" of a Personal Data Breach (source S3) | Neither the data terms nor the terms of service say how (sources S3, S17). Check the account email. |
| GitHub | "If GitHub becomes aware of a Security Incident, GitHub will without undue delay" notify, investigate and limit the damage (source S11). No fixed hours. | By "Any means of notifying Your administrator(s), including email, that GitHub selects" (source S11, section 14.B). Those terms are for a legal entity with a signed agreement, so they may not cover a personal account [Likely]; the ordinary terms of service promise messages by the account email or on the site, and no breach notice (source S15). |
| Modal | "without undue delay and in any event within 48 hours after becoming aware of a Personal Data Breach affecting Customer Personal Data" (source S16) | The data terms do not name an address. The agreement allows notices by electronic mail. Check the account email. |
| Vercel | "without undue delay", but the data terms apply to the Enterprise and Pro plans only (source S18). The study uses the free Hobby plan (`web/README.md`), so no breach notice is promised | Under the terms of service, the account email or a notice posted on the site. |
| Google Drive, a personal account | Nothing found: no page that promises to tell the holder of a personal account about a breach | Account email, if at all. Look at the account's security page yourself. |

When a notice arrives:

1. **Treat the arrival time as the time you became aware**, even if the vendor says the event was earlier. Done when "aware at" is noted (step 1.1).
2. **Ask the vendor** for the facts in step 2.2 and for its own incident reference. Done when you have sent the questions, and logged the date.
3. **Run step 1** for every store the notice touches. Done when step 1 is complete.
4. **A suspected event is not yet a vendor incident**: Supabase's published terms say an event you suspect is not a Security Incident until Supabase determines it is (source S1). Still contain it yourself. Done when you have not waited for the vendor to confirm.

Keep the vendor's notice in the private data repo. Never paste it into this repo.

## 4. Do we have to notify?

Two sets of rules might apply. Neither applies automatically to a small personal research project. That is a legal question: not legal advice: ask the regulator's helpline or a lawyer if it decides the matter, and decide on the facts of the incident.

**UK (the Owner lives in London; some Grantees may be in the UK)**
- UK GDPR Art 33(1): the controller must notify the ICO "without undue delay and, where feasible, not later than 72 hours after having become aware of it, unless the personal data breach is unlikely to result in a risk to the rights and freedoms of natural persons." A late notice needs "reasons for the delay" (S5).
- Art 34(1): tell the affected people "without undue delay" when the breach "is likely to result in a high risk" to them (S5).
- Art 2(2)(a): the Regulation "does not apply to the processing of personal data by an individual in the course of a purely personal or household activity" (S6). Whether this covers a Twin that friends chat with and that is studied for a paper is not settled by the text. Earlier project notes treat the exemption as arguable for v1 only (`docs/research/legal-pii.md`).
- ICO guidance: report within 72 hours "even if we do not have all the details yet" (S8).

**India (Digital Personal Data Protection Act 2023 and Rules 2025)**
- The breach duty (Act s.8(6) and Rule 7) is not in force yet. It starts 18 months after 13 Nov 2025, which is 13 May 2027 (S9, S10). The Indian government gave the same date on 14 Nov 2026 (S12). Before that date, step 6 is not required by this law; step 5 may still be.
- Act s.3(c)(i): the Act does not apply to "personal data processed by an individual for any personal or domestic purpose" (S4). Act s.17(2)(b) and Rule 16 exempt research that is "not to be used to take any decision specific to a Data Principal" and meets the Second Schedule standards (S4, S10). Whether either fits this project is a legal question. Project notes call the research exemption "doubtful for a per-friend Twin" (`docs/research/paper-method.md`).
- Act s.3(b): the Act reaches processing outside India connected with offering goods or services to people in India (S4). Whether Grantees in India bring the project in is open.

Proposed default, open to the Owner: **notify affected Grantees whenever their Transcripts, feedback, sign-in emails or Records about them were or may have been exposed, whatever the law says.** They agreed to chat on trust. Report to the ICO if the breach is likely to result in any risk to people; when unsure, report.

Done when: the decision "notify ICO: yes/no, notify Grantees: yes/no, notify Board: yes/no/not yet in force" and its reason are in the private note, with the date.

## 5. Outgoing notice to the ICO

Deadline: 72 hours after you became aware, where feasible (S5).

1. Open the ICO's [online form](https://ico.org.uk/for-organisations/report-a-breach/personal-data-breach/report-a-data-breach-online-form) (S19). It takes about 30 minutes, "you can't save the form and return at a later date", and it must not hold the personal data itself, "such as the names of data subjects affected". Write the answers in the private note first. To speak to somebody, call the ICO's helpline, 0303 123 1113, Monday to Friday, 9am to 5pm. Done when you have the form open.
2. Give what Art 33(3) asks for: what happened, with the kinds and approximate number of people and records; the contact point; the likely consequences; what you have done and will do (S5). You may send it in phases (Art 33(4)). Done when the ICO shows a reference number. Write the reference in the private note.
3. If you are past 72 hours, say why (S5). Done when the reason is in the report.
4. Document the breach whether or not you report it: facts, effects, remedial action (Art 33(5), S5). Done when step 8 is complete.

## 6. Outgoing notice to affected Grantees

Send it as soon as you know enough to be useful. Do not wait for the full picture; send a second message later. Send it from the Owner's own account to the address the Grantee signed in with, in the language the Grantee chose when they agreed to the notice.

Template (placeholders only; fill them in the private note, never in this repo):

> Subject: A data incident in the Twin study
>
> Hi <Grantee display name>,
>
> I am telling you about a data incident that may involve your messages in the Twin study.
>
> **What happened.** <one or two plain sentences: what, when it began, when it ended or "it is still being checked">.
> **What it involves.** <which of: your chats with the Twin, your feedback, your sign-in email address, messages you sent me that are in my Records>. It does not involve <what is not affected>.
> **What this could mean for you.** <likely consequences, plainly, or "I do not know yet">.
> **What I have done.** <contained it, changed keys, paused the Twin, told the regulator if relevant>.
> **What you can do.** <for example: be careful with emails that look like sign-in links; tell me if you get anything odd; you can withdraw with the withdraw button in the chat or by writing to me>.
> **Who to ask.** <Owner contact, the same one as in the study notice>. I will send another update by <date>.

Checks against the sources:
- It must describe the breach, its likely consequences, what you have done, what the person can do, and a contact. Those are the five items in DPDP Rule 7(1), and they cover UK GDPR Art 34(2) (S10, S5).
- Send it by the person's account or the contact they registered (Rule 7(1)): for Grantees that is the email they sign in with (S10).
- Use clear and plain language (Art 34(2), Rule 7(1)).

Done when each affected Grantee has the message (or you have recorded why one could not be sent) and you have logged the send time for each in the private note.

## 7. Outgoing notice to the Data Protection Board of India (from 13 May 2027 only)

Applies only on or after 13 May 2027, and only if step 4 says the Indian rules reach the project.

1. **Without delay** after you become aware: tell the Board "a description of the breach, including its nature, extent, timing and location of occurrence and the likely impact" (Rule 7(2)(a), S10).
2. **Within 72 hours** of becoming aware, or a longer period the Board allows on a written request: updated and detailed information; the broad facts and reasons; measures taken or proposed; any findings about the person who caused it; steps to stop it happening again; and "a report regarding the intimations given to affected Data Principals" (Rule 7(2)(b), S10). Keep the step 6 send log; it is that report.
3. How to send it: no channel was found (looked up 2027-01-02). The Rules do not name one in the text read. The Board's portal, https://dpbi.gov.in, opened in November 2026 for companies that want to be Consent Managers; the government's notice of it gives an address for queries, secretary[at]dpbi[dot]gov[dot]in, and no way to report a breach (S12). The portal itself could not be opened by the reading tool, so look there first. Look again in April 2027. Done when this line names the channel and the date it was checked.

Done when the Board has both parts and you have the acknowledgement in the private note, or step 4 recorded that the duty does not apply.

## 8. Record it without personal data

Add an entry to `docs/incidents.md`: date, which store, what kind of data (categories, not values), number of people as a count, what was done, whether the ICO or Board was told (yes/no and date), what changed. No names, no emails, no Grantee ids, no Transcript text. Done when `LEAK_DENYLIST="$(cat "$NAMES")" python3 scripts/leak_guard.py` (`NAMES`: the path of your private name list, one name per line, kept outside this repo) passes on the entry and the entry has none of those.

Put the real details (who, what, when, vendor notice, ICO reference, send log) in the private data repo, in a file named for the incident date.

## 9. Review

Within 14 days of containment:

1. Review the incident in writing. Cover: cause, what worked, what did not, whether Grantees need a new notice or a new consent version, whether the paper's limitations section must change. Done when the review and its date are in the private note.
2. Fix the cause and add a test or a checklist item where one is missing. Done when a PR or issue exists for each fix.
3. Update this runbook if a step was wrong. Done when the PR is merged or there is nothing to change.
4. If a Grantee withdrew because of the incident, apply the withdrawal rules (erase their Transcripts and feedback). Done when the erasure is logged.

## Open items

- Breach notices from Supabase, Anthropic, GitHub, Modal, Resend and Vercel go to the account's email (step 3). Check each account's email today and that someone reads it. On the Google Cloud project, add a Security contact (Essential Contacts). Done when the list is in the private note.
- No channel for breach reports to the Board was found (step 7.3). Look again in April 2027.
- Only the start and the first of the six parts of the ICO's form were read; nothing was sent.

## Sources

Read on 2026-12-19, except where a line gives another date. [Certain] = the primary text was read that day.

- **S1** Supabase published breach-notice terms, https://supabase.com/legal/dpa. Section 10.1: "Supabase shall notify Customer in writing without undue delay, and where feasible, within forty-eight (48) hours, after becoming aware of any Security Incident to the contact details for Customer associated with its Supabase account." Section 10.2 on suspected events. Read again on 2027-01-02, unchanged, now at https://supabase.com/legal/customer-resources/data-processing-addendum. [Certain]
- **S2** Google Cloud published terms, https://cloud.google.com/terms/data-processing-addendum. 7.2.1: "Google will notify Customer promptly and without undue delay after becoming aware of a Data Incident". Section 13: "Notices under this Addendum (including notifications of any Data Incidents) will be delivered to the Notification Email Address." Read again on 2027-01-02 (last modified 15 Dec 2026): "Customer is responsible for using the Admin Console, or otherwise notifying Google, to ensure that its Notification Email Address remains current and valid". [Certain]
- **S3** Resend published terms, https://resend.com/legal/dpa. 8.6: "In the event of a Personal Data Breach, Company shall, without undue delay, inform Customer of the Personal Data Breach". No channel named. [Certain]
- **S4** Digital Personal Data Protection Act 2023, MeitY copy, https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf. s.2(u) breach definition; s.3(c)(i) "personal data processed by an individual for any personal or domestic purpose"; s.8(6) "the Data Fiduciary shall give the Board and each affected Data Principal, intimation of such breach in such form and manner as may be prescribed"; s.17(2)(b) research exemption. [Certain]
- **S5** UK GDPR Arts 33 and 34, https://www.legislation.gov.uk/eur/2016/679/article/33 and https://www.legislation.gov.uk/eur/2016/679/article/34. Quotes as in section 4. [Certain]
- **S6** UK GDPR Art 2(2)(a), https://www.legislation.gov.uk/eur/2016/679/article/2. [Certain]
- **S7** Anthropic published breach-notice terms, https://www.anthropic.com/legal/data-processing-addendum, section G.1: "Anthropic will notify Customer in writing without undue delay, but in any event within 48 hours, after becoming aware of any Security Breach". [Certain]
- **S8** ICO, Personal data breaches: a guide, https://ico.org.uk/for-organisations/report-a-breach/personal-data-breach/personal-data-breaches-a-guide. "You must do this within 72 hours of becoming aware of the breach, where feasible." [Certain]
- **S9** G.S.R. 843(E), 13 Nov 2025, https://www.meity.gov.in/static/uploads/2025/11/c56ceae6c383460ca69577428d36828b.pdf. "eighteen months from the date of publication of this gazette, on which the provision of sections 3 to 5, sub-sections (1) to (8) and (10) of section 6, sections 7 to 10 ... shall come into force". 13 Nov 2025 plus 18 months is 13 May 2027. [Certain]
- **S10** Digital Personal Data Protection Rules 2025 (G.S.R. 846(E)), https://www.meity.gov.in/static/uploads/2025/11/53450e6e5dc0bfa85ebd78686cadad39.pdf. Rule 1(4): rules 3, 5 to 16, 22 and 23 "eighteen months after the date of publication". Rule 7(1) and 7(2) as quoted above. Rule 16 and the Second Schedule for research. [Certain]
- **S11** GitHub published terms, https://github.com/customer-terms/github-data-protection-agreement, section 6.A, as quoted in step 3. Read on 2026-12-24; section 14.B, and "It is Your obligation to maintain accurate contact information", read on 2027-01-02. [Certain]

Read on 2027-01-02:

- **S12** Press Information Bureau, Government of India, 14 Nov 2026, https://www.pib.gov.in/PressReleasePage.aspx?PRID=2336151. "Other key provisions concerning the rights of Data Principals, the obligations of Data Fiduciaries, and the Board's inquiry and penalty processes are scheduled to come into effect on 13 May 2027." [Certain]
- **S13** Anthropic Commercial Terms, section M.1, https://www.anthropic.com/legal/commercial-terms: notices "may be delivered electronically to the address provided to Anthropic if to Customer". [Certain]
- **S14** Google Cloud, Essential Contacts, fallback contacts, https://docs.cloud.google.com/resource-manager/docs/essential-contacts-fallback-contacts. [Certain]
- **S15** GitHub Terms of Service, section N.1, https://docs.github.com/en/site-policy/github-terms/github-terms-of-service: "via the email address you have submitted or via the Service". [Certain]
- **S16** Modal data processing terms, section 7.1, https://modal.com/legal/dpa, and agreement, section 8.4, https://modal.com/legal/terms. [Certain]
- **S17** Resend Terms of Service, https://resend.com/legal/terms-of-service. No channel for breach notices named. [Certain]
- **S18** Vercel data processing terms, section 8.3, https://vercel.com/legal/dpa: they apply "for Customers who are on Enterprise and Pro plans". Notices: section 22 of the terms of service, https://vercel.com/legal/terms. [Certain]
- **S19** ICO, the start page of the form (linked in section 5), its first part, and opening hours, https://ico.org.uk/global/contact-us/. [Certain]

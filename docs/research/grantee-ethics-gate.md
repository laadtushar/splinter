# Does letting friends chat with the Twin need ethics approval or an independent monitor first?

*Research note, 18 Dec 2026. Not legal advice: external sources are summarised, not applied to facts as a lawyer would. Tags: [Certain] quoted or read directly; [Likely] strong inference; [Guessing] judgement.*

## Answer

- **By the letter of the repo, no.** FR-8.5's gate names Testers only, and the glossary keeps Tester and Grantee apart. A Grantee who only chats is not a Tester. [Certain]
- **By the repo's purpose and its own research notes, the gate should be read to cover them.** The build "doubles as a research study". The notes say friends make it human-subjects research, and that extending Grants is a protocol amendment needing fresh consent. Friends' Transcripts and ratings will feed the evaluation and the planned preference (RLHF) data. That makes them study participants, whatever the glossary calls them. [Likely]
- **What must exist before the first friend chats (the minimum safe reading):**
  1. A written protocol that names Grantees as participants.
  2. Informed opt-in from each friend, collected by a third party.
  3. A DPIA and the UK GDPR research safeguards.
  4. A named independent monitor with power to pause.
  5. Ethics review: a favourable opinion before any chat whose data is used for the paper. [Likely]
- **The one narrower route:** if friends' chats are kept entirely out of the study, the letter of FR-8.5 does not require approval. That means no Transcript analysis, no ratings, no thumbs or rewrites used, and nothing reported. The repo would then need to say so explicitly. This conflicts with the decision to log RLHF signals from day one. [Likely]

## 1. What the repo says

### The rule

- `docs/REQUIREMENTS.md:133-138` (FR-8.5): "ethics approval and an independent monitor with power to pause before any Tester is recruited." [Certain]
- `docs/REQUIREMENTS.md:10-12`: "The build doubles as a research study, so every step must leave a measurable, reproducible trail." [Certain]

### Tester and Grantee are different roles

- `CONTEXT.md:17-18` defines a Grantee as "A person the Owner has given access to talk to their Twin." [Certain]
- `CONTEXT.md:25-27` defines a Tester as "A Counterpart who knows the Twin exists and whom the Owner allows to receive the Twin's Actions before it is released; independent of any Grant". It also lists *Grantee* under "_Avoid_" ("a Tester need not hold a Grant"). [Certain]
- `CONTEXT.md:77-78` limits an Action to something the Twin does "towards a Tester". [Certain]
- `docs/design/2026-12-05/architecture.md:54` says "Testers separate from Grantees." [Certain]
- So a chat-only Grantee receives no Actions and is not a Tester. FR-8.5's gate does not name them. [Certain]

### Grants are a v2 feature, with their own rules

- `docs/REQUIREMENTS.md:9` says "v1 serves the Owner only". [Certain]
- FR-6 is headed "Access (v2; designed now)" (`docs/REQUIREMENTS.md:80`). [Certain]
- `docs/design/2026-12-05/access/design.md:8` says the v1 UI is Owner-only. [Certain]
- Letting friends chat in v0 therefore brings a v2 feature forward. No requirement yet says what study protocol governs it. **This is the ambiguity.** [Certain]
- The only Grantee-specific safeguard is FR-7.8: "Grants (v2) require the Grantee's explicit opt-in" (`docs/REQUIREMENTS.md:121-122`). FR-4.3 (AI disclosure) and FR-6.5 (leak scan on replies to a Grantee) also apply. [Certain]

### The research notes treat chatting friends as participants

- `docs/research/paper-method.md:47-50`: "Third parties (friends' messages) are the real issue … Rater studies are human-subjects research: friends and external raters need informed consent and ethics review." [Certain]
- `docs/RESEARCH_LOG.md:103-105` says friends as raters "make it human-subjects research". The best UK route is to co-author with an academic and use their REC. [Certain]
- `docs/research/ethics-human-response.md:26` maps the "service interactant" role (Hollanek & Nowaczyk-Basińska) onto "Testers or Grantees" together. [Certain]
- `docs/research/ethics-human-response.md:150-155` lists what a committee will add [Guessing in source]:
  - "Testers are friends: address coercion, use a third party to obtain consent";
  - "Researcher = subject = system owner: an independent monitor with authority to pause the study";
  - "Grant expansion as a protocol amendment, not a silent change."
- `docs/research/ethics-human-response.md:238-241` says to "Get REC approval *before* Tester recruitment", with "Process consent at each phase, and new consent before Grants" and "Name an independent monitor with authority to pause." [Certain]
- `docs/research/ethics-human-response.md:121-122`: pseudonymisation does not protect a Counterpart from someone who knows them. A Grantee chatting about mutual friends is exactly that risk, and it does not depend on Actions. [Certain that the note says it; Likely that it applies to Grantees]
- `docs/RESEARCH_LOG.md:215` warns that a committee may refuse parts of the design, and says this "would block Tester recruitment, not the build". [Certain]
- `docs/ethics/README.md:3` reserves a folder for the "DPIA, ethics review application and approval … rater consent forms". **None of these exist yet.** [Certain]

### Reading

- FR-8.5 was written when Grants were v2 and only Testers would meet the Twin in v1. Its scope follows that plan. [Likely]
- Its rationale is about the Owner being researcher, subject and operator, and about friends being coerced and harmed. That rationale applies equally to friends who only chat. [Likely]
- The minimum safe reading is that the FR-8.5 gate applies to **any non-Owner person who talks to the Twin while the study runs**. The defining test is participation in the study, not whether the person receives Actions. [Likely]

## 2. External guidance, only as far as needed

### UK data protection (UK GDPR as amended by the Data (Use and Access) Act 2025)

Research ("RAS purposes") processing must meet Articles 84B and 84C. These have been in force since 19 Jun 2025, and this text has been current since 30 Sep 2026, per legislation.gov.uk.

- **Art 84B(2)**, https://www.legislation.gov.uk/eur/2016/679/article/84B: "Processing of personal data for RAS purposes must be carried out subject to appropriate safeguards for the rights and freedoms of the data subject." [Certain]
- **Art 84C(2)-(4)**, https://www.legislation.gov.uk/eur/2016/679/article/84C. The safeguard requirement:
  - "is not satisfied if the processing is likely to cause substantial damage or substantial distress to a data subject";
  - is not satisfied if processing is "for the purposes of measures or decisions with respect to a particular data subject";
  - "is only satisfied if the safeguards include technical and organisational measures for … data minimisation … such as, for example, pseudonymisation." [Certain]

These rules apply both to friends' own chat messages and to Counterparts' data surfaced to them. [Likely]

**Does the household exemption still apply?** The repo already notes it "probably stops applying once data is processed for research or publication" (`docs/research/paper-method.md:48`; `docs/research/legal-pii.md:5-10`). [Likely, per those notes]

**UK GDPR has no ethics-committee requirement for non-medical research.** In Art 84C, REC approval matters only for "approved medical research". [Certain]

### UK research-ethics expectations (UKRI / ESRC Framework for Research Ethics, page updated 3 Feb 2026)

Source: https://www.ukri.org/councils/esrc/guidance-for-applicants/research-ethics-guidance/ethics-reviews/our-expectations-of-ethics-review/

- "All data collection and analysis involving human participants or personal data should receive light-touch or full ethics review before the research commences." [Certain]
- "Freelance researchers, or ROs without their own procedures for independent review, must arrange for ESRC-funded research to be submitted to an ethics review procedure … This could be the REC of the grant-holding RO or an independent expert or advisory group." [Certain]
- Review may be needed "prior to a pilot study so that participants' interests are protected". [Certain]
- **Scope:** strictly, this binds ESRC-funded work. For an unfunded independent researcher it is the norm a journal, a co-author's university REC or a venue will apply, not a legal duty. [Likely]
- **What it means here:** a friends-chat pilot whose data feeds the paper would be expected to come after review. A light-touch review is acceptable if justified. [Likely]

### India (ICMR National Ethical Guidelines 2017)

Source: https://www.indiascienceandtechnology.gov.in/sites/default/files/file-uploads/guidelineregulations/1527507675_ICMR_Ethical_Guidelines_2017.pdf (Introduction, "Scope").

- The guidelines "are applicable to all biomedical, social and behavioural science research **for health** conducted in India involving human participants, their biological material and data." [Certain]
- A chat-based digital-twin study is not health research. It is also run from the UK. So ICMR's EC-review requirement probably does **not** formally apply. [Likely]
- Its general principles are still the recognised Indian benchmark, and an Indian co-author's institution may use them. [Likely] They include essentiality "vetted by an ethics committee (EC) independent of the proposed research" (§1.1.1) and voluntariness with the right "to withdraw from research at any time" (§1.1.2). [Certain]
- **India's DPDP Act:** its substantive duties are not in force until about May 2027, per the repo's prior note (`docs/research/legal-pii.md:36-40`). It is not re-checked here. [Likely, per that note]

## 3. What the evidence cannot settle

- **Whether a venue or journal will accept the paper without prior REC review.** The repo notes that conferences often ask only for an ethics statement (`docs/research/paper-method.md:45`, tagged [U] there). Committees and editors generally do not approve research after it has already been done. [Guessing]
- **Whether friend chats count as "research" if they are only logged and never analysed.** Logging RLHF signals "from day one" (the coordinator's decision, outside this repo) is collection for a research purpose. In the UKRI wording, collection is enough to trigger review. [Likely]
- **No REC route is chosen yet:** university co-author, commercial REC, or independent review via UKRIO (`docs/research/paper-method.md:52-55`). Timelines depend on the route. ESRC expects decisions "within a month" and at most 60 days. [Certain for ESRC's stated target]

## 4. Recommendation: the minimum before the first friend chats

1. **Amend FR-8.5** to say "before any Tester or Grantee is recruited". Add a glossary note that a Grantee during the study is a participant. Record the change as an ADR. (Owner decision.)
2. **Put the protocol in `docs/ethics/`.** It covers:
   - purpose, and the data collected from friends (Transcripts, thumbs, rewrites, pairwise picks);
   - retention, and withdrawal that deletes the friend's data;
   - who sees the raw data;
   - the frequency and duration limits already proposed (`ethics-human-response.md:201-203`).
3. **Consent:** an information sheet and explicit opt-in per friend, collected by someone other than the Owner. This is FR-7.8 combined with FR-8.5's third-party collector.
4. **A DPIA** covering friends as data subjects and Counterparts surfaced in replies. It applies the Art 84C safeguards: no substantial damage or distress, no decisions about individuals, and minimisation and pseudonymisation.
5. **A named independent monitor** with written power to pause. They need access to the stop switch or to a pause request the Owner must honour.
6. **A favourable ethics opinion** (light-touch at least) before any friend's data is used for the paper. If friends chat before that opinion, their data must be excluded from the study and say so in the consent form. That is the only defensible pre-approval pilot, and it is weaker than waiting. [Likely]

# Datasheet: the Owner's Record corpus

Draft of 2027-01-02. A statement without a source comment comes from `../paper-draft.md`. Sections and questions follow Gebru et al., *Datasheets for Datasets* (arXiv 1803.09010), sections 3.1 to 3.7.

**Read this first.** The data is private and is not released. <!-- docs/research/paper-method.md section 4 --> It is not final: later exports are still to be imported, and no test set is sealed. <!-- docs/RESEARCH_LOG.md 2026-12-31, second modularity review --> No adapter has been trained on it. No ethics committee has approved the study. <!-- docs/research/preregistration-draft.md Amendment 2l --> Language models sorted the sensitive messages, and no person has checked a label. <!-- docs/research/preregistration-draft.md Amendment 2j --> The Owner is the only person who labels the Twin's replies for facts and memory, and is also the subject.

Terms: the Owner is the person the data is about. A Counterpart is a person who wrote to or with the Owner. A Record is one dated item, such as a message. The Vault holds the Owner's sensitive items, apart from the Records. <!-- CONTEXT.md -->

## 1. Motivation

- **Why was it made?** To build a Twin of one person from their own data and to test how well it imitates them. <!-- README.md -->
- **Who made it, and for whom?** The Owner, an independent researcher with no university affiliation. <!-- docs/research/ethics-review-routes.md --> A language-model coding agent writes the code. <!-- docs/research/preregistration-draft.md Amendment 2i --> The Owner is also the subject and a possible commercial beneficiary. <!-- docs/research/paper-method.md section 2 -->
- **Who paid?** The Owner. No outside funding is recorded. <!-- docs/research/ethics-review-routes.md -->

## 2. Composition

- **What is an instance?** One Record: a chat message, a post, a comment, a paragraph of a document or a line of a call. Each has a date, a source and an author.
- **How many are there?** The latest total is 33,374 Records. <!-- docs/RESEARCH_LOG.md 2026-12-31 --> The last public table by source is older and sums to 33,762: <!-- docs/RESEARCH_LOG.md 2026-12-23 -->

| Source | Records | Vault items | First month | Last month |
|---|---|---|---|---|
| WhatsApp | 15,056 | 209 | 2018-06 | 2026-02 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> |
| Instagram | 11,934 | 555 | 2021-02 | 2026-01 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> |
| Documents | 2,656 | 25 | 2017-05 | 2026-09 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> |
| Work calls | 2,372 | 16 | 2026-03 | 2026-03 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> |
| LinkedIn messages | 1,598 | 14 | 2021-02 | 2026-03 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> |
| LinkedIn comments | 122 | 0 | 2021-04 | 2026-03 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> |
| LinkedIn posts | 24 | 0 | 2022-04 | 2026-03 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> |

  [PLACEHOLDER: final counts by source after the later exports are imported; freeze-day step 3]
- **Is it a sample?** It is not a representative sample of the Owner's life. Chats without consent are left out. The Owner's other exports were not imported at the last log entry. <!-- docs/RESEARCH_LOG.md 2026-12-31 -->
- **What does an instance hold?** Pseudonymised text. Attached pictures, sound and files are left out. <!-- docs/RESEARCH_LOG.md 2026-12-05, First real-data run -->
- **Is there a label?** Each Record carries its source and author. A model's label decided whether an item went to the Vault. <!-- docs/research/preregistration-draft.md Amendment 2j --> The study's own labels do not exist yet. [PLACEHOLDER: counts of Owner labels for grounding and memory; freeze-day steps 17c and 22]
- **Is anything missing?** Yes: attachments, chats without consent, Vault items, and lines the apps wrote. <!-- docs/RESEARCH_LOG.md 2026-12-05, First real-data run --> <!-- docs/RESEARCH_LOG.md 2026-12-31 -->
- **Are links between instances explicit?** Messages keep their thread and order.
- **Are there splits?** Planned: training, then a validation window, then the cut-off T, then test items. <!-- docs/research/training-protocol.md section 3 --> [PLACEHOLDER: T, split sizes and manifest sha256; freeze-day steps 4 and 5]
- **Errors, noise and repeats.**
  - Two people with the same first name can share or swap a Pseudonym. Of 64 shared names, the Owner settled 25. <!-- docs/RESEARCH_LOG.md 2026-12-23 -->
  - The time of a line in a work call is an estimate. <!-- docs/RESEARCH_LOG.md 2026-12-22 -->
  - Of 14,592 messages and paragraphs that could be used for training, 313 of five words or more repeat an earlier one or nearly so. <!-- docs/RESEARCH_LOG.md 2026-12-31 -->
  - Record ids can change when the cleaning changes. <!-- docs/RESEARCH_LOG.md 2026-12-31, second modularity review -->
- **Is it self-contained?** [PLACEHOLDER: confirm that no Record depends on an outside page; freeze-day step 3]
- **Is it confidential?** Yes. It holds private chats and work calls. Employer chats are held back. <!-- docs/provenance/sources.yaml -->
- **Could it offend or distress?** Possibly. It is private talk over years. No review for this is recorded. [PLACEHOLDER: whether a review is wanted; the Owner's decision]
- **Does it identify groups?** The public files do not say. [PLACEHOLDER: ranges, or a statement that they are withheld; the Owner's decision]
- **Can people be identified?** Yes, this is possible. Names, numbers and addresses are replaced with stable codes, but what people say can still point to them. The Owner's identity is not protected by the codes, because the corpus is about them and the project is public. <!-- README.md -->
- **Is it sensitive?** Yes. On the sources read by 24 December, models read 35,322 messages. Two models differed on 484, and a third settled them. <!-- docs/RESEARCH_LOG.md 2026-12-24 --> One of the first two models flagged 170 messages and was outvoted. They stay readable to friends by the Owner's decision: 88 were written by the Owner and 82 by other people. <!-- docs/RESEARCH_LOG.md 2026-12-31 --> No person has checked any label. <!-- docs/research/preregistration-draft.md Amendment 2j --> An earlier reading in short slices called about 1,590 messages sensitive. Of these, 228 remain in the ordinary Records. <!-- docs/RESEARCH_LOG.md 2026-12-24 -->

## 3. Collection process

- **How was it obtained?** From the Owner's own exports of chat apps, LinkedIn, documents and call transcripts. The text was observed, not asked for. Answers that the Owner gives to study questions are planned, and no interview, questionnaire or exemplar answer exists yet. [PLACEHOLDER: number of elicited answers; the elicitation addendum, before freeze day]
- **Was it validated?** [PLACEHOLDER: checks run on each source; the coverage reports read in freeze-day step 28] A chat export does not prove who wrote a line. <!-- docs/RESEARCH_LOG.md 2026-12-05 -->
- **Mechanism.** The platforms' export functions, then open-source parsers and the study's own code.
- **Sampling.** None for the corpus: every item from a consented source that passes the rules is kept. Style test items will be a stratified sample.
- **Who collected it, and were they paid?** The Owner made the exports. The coding agent ran the import. <!-- docs/research/preregistration-draft.md Amendment 2i --> Raters will be unpaid volunteers.
- **Period.** The items date from May 2017 to September 2026. <!-- docs/RESEARCH_LOG.md 2026-12-23 --> The study's import began in December 2026. <!-- docs/RESEARCH_LOG.md 2026-12-05 -->
- **Ethical review.** None has approved the study. <!-- docs/research/preregistration-draft.md Amendment 2l --> No application is planned at present. Amendment 2l of the plan still says that one is to be sought alongside the first friend chats; the Owner has not yet changed that line.
- **Directly or through others?** Counterparts' words came through the Owner's exports, not from the Counterparts.
- **Were people told?** The Owner reports that the people who wrote on LinkedIn were asked and agreed. <!-- docs/RESEARCH_LOG.md 2026-12-24 --> A message that tells people their old messages are kept is drafted. It had not been sent at the last log entry on it. <!-- docs/RESEARCH_LOG.md 2026-12-25 --> [PLACEHOLDER: date the message was sent; the Owner's step]
- **Did they consent?** Consent is recorded for each Counterpart as none, context only, or full, as the Owner reports it. Every speaker on the five work calls agreed, as the Owner reports it. <!-- docs/provenance/sources.yaml --> [PLACEHOLDER: wording people agreed to; the Owner must supply it]
- **Can they withdraw?** Yes. The Owner follows a written procedure that removes their messages and deals with trained versions. <!-- docs/runbooks/withdrawal.md section 9 --> It had not been used for a real person at the last log entry on it. <!-- docs/RESEARCH_LOG.md 2026-12-24 -->
- **Was the impact assessed?** A data protection impact assessment is drafted and not signed. <!-- docs/ethics/README.md --> [PLACEHOLDER: signature and date; the Owner's step]

## 4. Preprocessing, cleaning and labelling

- **What was done?**
  - Names, numbers and emails were replaced with codes where found, and street addresses for four countries.
  - Passwords and similar secrets were removed. <!-- docs/research/preregistration-draft.md Amendment 2j -->
  - Lines written by the apps, such as notices, were removed. <!-- docs/RESEARCH_LOG.md 2026-12-31 -->
  - The Owner's sensitive items went to the Vault. Counterparts' sensitive items were dropped, whatever their consent, when two of the three models called them sensitive or all three differed.
  - In December 2026, slices of most of the chats were sent to language models with the names still in them, to test the sorting.
- **Is the raw data kept?** Yes. The Owner keeps the raw exports in their own online storage.
- **Is the software available?** The code is public in the repository. <!-- README.md --> It has no licence yet. <!-- docs/RESEARCH_LOG.md 2026-12-26 -->

## 5. Uses

- **Has it been used?** For privacy checks, a counts-only dry run of the freeze, and a search for names. <!-- docs/RESEARCH_LOG.md 2026-12-22, dry run of the freeze --> <!-- docs/RESEARCH_LOG.md 2026-12-23 --> It has not been used for training, and there is no Twin reply on it.
- **Where are uses listed?** In the research log. <!-- docs/RESEARCH_LOG.md --> [PLACEHOLDER: link to the paper; when a preprint exists]
- **What else could it serve?** Nothing else is planned in the study. The Owner plans to keep a private Twin after it ends. <!-- docs/RESEARCH_LOG.md 2026-12-25 -->
- **What could affect later uses?** Model-made privacy labels, missing chats and consent as one person reports it. <!-- docs/research/preregistration-draft.md Amendment 2j -->
- **What should it not be used for?** Claims about people in general. Impersonating the Owner to third parties. <!-- docs/research/training-protocol.md section 5 -->

## 6. Distribution

- **Will it be shared?** No. Only aggregate results, intervals and the hash of the sealed test set are to be published. <!-- docs/research/paper-method.md section 4 -->
- **How can others check the work?** A trusted reviewer may audit it on request, under an agreement. <!-- docs/research/paper-method.md section 4 --> Others can run the code on the invented corpus. <!-- docs/research/paper-method.md section 4 -->
- **When, and under what licence?** Not applicable to the data. [PLACEHOLDER: licence of the code and invented corpus; the Owner's decision]
- **Third-party limits.** Counterparts wrote part of the text. [PLACEHOLDER: whether platform terms limit use of the exports; not recorded in the repository, the Owner's step]
- **Law.** UK data protection law probably applies. This is not legal advice. <!-- docs/research/paper-method.md section 3 --> India's data protection duties start around 13 May 2027, and every friend is to be told again before then.

## 7. Maintenance

- **Who keeps it?** The Owner.
- **Contact.** [PLACEHOLDER: public contact route; the Owner's decision]
- **Errors.** Corrections are added to the public log and the plan's amendments. Old entries stay. <!-- docs/RESEARCH_LOG.md -->
- **Updates.** More exports are to be imported before the test set is sealed. <!-- docs/research/preregistration-draft.md Amendment 2l --> [PLACEHOLDER: date and contents of the last import; freeze-day step 3]
- **How long is it kept?** The study ends on 31 December 2028. The Owner plans to keep the Records, the Vault, the raw exports and the trained versions after that, with no end date. <!-- docs/RESEARCH_LOG.md 2026-12-25 -->
- **Old versions.** Copies remain in the private repository's history until it is rewritten. <!-- docs/runbooks/withdrawal.md section 9 -->
- **Can others add to it?** No. Another person can run the same system on their own data. <!-- docs/REPLICATE.md -->

# Data statement: the Owner's Record corpus

Draft of 2027-01-02. A statement without a source comment comes from `../paper-draft.md`. Sections follow the long form in Bender and Friedman 2018, *Data Statements for Natural Language Processing* (TACL, doi 10.1162/tacl_a_00041), section 5.1. The short form follows section 5.2.

**Status.** The corpus is private, not released and not final. <!-- docs/research/paper-method.md section 4 --> <!-- docs/RESEARCH_LOG.md 2026-12-31, second modularity review --> No adapter has been trained on it. No ethics committee has approved the study. <!-- docs/research/preregistration-draft.md Amendment 2l -->

## Short form

This corpus holds one person's private messages, posts, documents and work-call transcripts from 2017 to 2026, in English and romanised Hindi. Other people's words appear where the Owner reports their consent. Names are replaced by codes where found. Language models, not people, sorted out sensitive messages. The only human labeller planned is the Owner, who is also the subject. The data is private and represents one person, not a population. The long form follows, in sections A to I. <!-- docs/RESEARCH_LOG.md 2026-12-23 --> <!-- docs/research/preregistration-draft.md Amendment 2j -->

## A. Curation rationale

- The corpus exists to build and test a Twin of one person. <!-- README.md -->
- It takes text from the Owner's own exports: WhatsApp, Instagram, LinkedIn, documents and five recorded work calls. <!-- docs/RESEARCH_LOG.md 2026-12-23 -->
- A chat enters only if the Owner reports that the other person agreed.
- Sensitive items of the Owner go to a separate Vault. Sensitive items of others are dropped. A message that only one of the first two models flagged stays.
- Likely employer chats are held back. <!-- docs/provenance/sources.yaml -->
- The latest total is 33,374 Records. <!-- docs/RESEARCH_LOG.md 2026-12-31 --> [PLACEHOLDER: final total and counts by source; freeze-day step 3]

## B. Language variety

- The system assumes two languages: English (`en`) and romanised Hindi (`hi-Latn`). <!-- docs/REPLICATE.md --> Messages can mix both.
- [PLACEHOLDER: regional variety of English, such as `en-IN` or `en-GB`; the Owner must state it]
- [PLACEHOLDER: share of each language, of mixed messages and of Devanagari script; no current step measures this, a counts-only run is needed]

## C. Speaker demographic

The Owner:

- One person who lives in the UK. <!-- docs/research/ethics-review-routes.md -->
- [PLACEHOLDER: age range, gender, ethnicity, native languages and socioeconomic status, or a statement that they are withheld; the Owner's decision]

Counterparts:

- Friends, professional contacts and people on work calls. <!-- docs/RESEARCH_LOG.md 2026-12-23 -->
- [PLACEHOLDER: number of different speakers; a counts-only run is needed]
- Age, gender, ethnicity, native language and socioeconomic status are not recorded in the public files. The source paper allows a statement that such facts are unavailable. With so few people, detail could identify someone.
- [PLACEHOLDER: ranges, if the people concerned agree; the Owner's decision]
- Whether any speaker has disordered speech is not recorded.

## D. Annotator demographic

- **Sensitive messages.** Claude Opus 5.5 and Claude Fable 5.2 each labelled the messages. Claude Sonnet 5.5 settled their differences. <!-- docs/research/preregistration-draft.md Amendment 2j --> No person has checked a label. <!-- docs/research/preregistration-draft.md Amendment 2j -->
- **Names.** A model proposed names and the coding agent, also a language model, ticked them. No person made a second check. <!-- docs/research/preregistration-draft.md Amendment 2j --> The Owner decided some of the shared first names. <!-- docs/RESEARCH_LOG.md 2026-12-24 -->
- **Study labels.** The Owner alone is to label the replies. They are also the subject of the study. There is no second grader. None of these labels exists yet, because no reply exists.
- **Guidelines.** A written guide for the grounding labels is public. <!-- docs/research/preregistration/h2a-annotation-guide.md -->
- [PLACEHOLDER: the Owner's training in linguistics or a related field, and the demographic facts they choose to give; the Owner's decision]
- [PLACEHOLDER: agreement of the Owner with their own earlier labels; freeze-day steps 17c and 24]

## E. Speech situation

| Source | Time | Form | Timing | Audience |
|---|---|---|---|---|
| WhatsApp, Instagram | 2018 to 2026 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> | written, mostly unscripted | not live, often quick | friends |
| LinkedIn messages | 2021 to 2026 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> | written | not live | professional contacts |
| LinkedIn posts, comments | 2021 to 2026 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> | written, may be edited | not live | the public |
| Documents | 2017 to 2026 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> | written, edited | not live | varies |
| Work calls | March 2026 <!-- docs/RESEARCH_LOG.md 2026-12-23 --> | spoken, transcribed | live | colleagues |

- The form, timing and audience columns describe the kind of source. Nobody measured them.
- [PLACEHOLDER: places where the speakers were; not recorded, the Owner may give countries]
- The texts date from May 2017 to September 2026. <!-- docs/RESEARCH_LOG.md 2026-12-23 --> The study's first import was in December 2026, so they were not written for it. <!-- docs/RESEARCH_LOG.md 2026-12-05 -->

## F. Text characteristics

- **Genre.** Private chat, professional messages, public posts, personal and professional documents, and work meetings. <!-- docs/RESEARCH_LOG.md 2026-12-23 -->
- **Topic.** Topics were not counted. [PLACEHOLDER: a topic summary, if the Owner wants one; no current step makes it]
- **Form.** Messages have codes in place of names, numbers and addresses. App notices and attachments are removed. <!-- docs/RESEARCH_LOG.md 2026-12-31 --> <!-- docs/RESEARCH_LOG.md 2026-12-05, First real-data run -->

## G. Recording quality

- The chats and documents were written, so this does not apply to them.
- The work calls are machine transcripts. The time of each line is an estimate. <!-- docs/RESEARCH_LOG.md 2026-12-22 --> [PLACEHOLDER: transcript error rate; not measured, no current step]

## H. Other

- **Consent.** Consent is as the Owner reports it. [PLACEHOLDER: wording people agreed to; the Owner must supply it]
- **Bias.** The corpus shows the relationships in which people agreed. A chat without consent is left out whole.
- **Limit.** One person's language cannot stand for English and Hindi speakers in general.
- **Remaining risk.** Some sensitive messages stay in the ordinary Records. <!-- docs/research/preregistration-draft.md Amendment 2j -->

## I. Provenance appendix

- The sources are described in `docs/provenance/`. <!-- docs/provenance/sources.yaml -->
- A separate invented corpus of Hinglish chat was used to compare base models. It is not part of this corpus. <!-- docs/RESEARCH_LOG.md 2026-12-22 -->
- No data statement for the base model's training data is recorded in the repository. [PLACEHOLDER: pointer to the base model's own documentation; after the EXP-001 decision]

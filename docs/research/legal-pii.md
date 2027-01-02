# Digital-twin SaaS: legal and PII research brief (as of 5 Dec 2026)

*Not legal advice. "[Unverified]" marks claims I could not confirm from a primary source.*

## 1. UK GDPR household exemption

- **Numbering.** The UK provision is **UK GDPR Art 2(2)(a)**; 2(2)(c) is the EU numbering. When it applies, the UK GDPR and the DPA 2018 do not apply at all ([ICO FOI bundle](https://ico.org.uk/media2/migrated/4029266/ic-281826-g6m4-bundle.pdf)).
- **ICO test:** "purely personal or household activity, with no connection to a professional or commercial activity" ([ICO](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/exemptions/a-guide-to-the-data-protection-exemptions/)).
- **v1:** arguably covered, but as a commercial prototype it may not be "purely" personal.
- **v2:** Recital 18 says the GDPR "applies to controllers or processors which provide the means for processing personal data for such personal or household activities" ([GDPR](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32016R0679)).
  **The platform is never exempt.** A user is exempt only for private use, and likely loses it on exposing the twin to others, especially at work (*Lindqvist* C-101/01 and *Ryneš* C-212/13 read it narrowly) [cited from memory].
- **Research use.** Processing for research "must be carried out subject to appropriate safeguards for the rights and freedoms of the data subject" ([Art 84B(2)](https://www.legislation.gov.uk/eur/2016/679/article/84B)). The safeguards are not met if the processing is "likely to cause substantial damage or substantial distress to a data subject" or is carried out "for the purposes of measures or decisions with respect to a particular data subject", and they include measures for data minimisation "such as, for example, pseudonymisation" ([Art 84C(2) to (4)](https://www.legislation.gov.uk/eur/2016/679/article/84C)). Both read 2026-12-18; the site did not answer on 2027-01-02, so they were not read again.

## 2. Third-party data in a user's exports (v2)

- **Controller.** Likely joint or separate controllers: the user uploads, the platform sets training, retention and access for its own commercial purpose (cross-user reuse makes it a controller outright). Correspondents get no Art 14 notice; any "disproportionate effort" reliance must be documented.
- **Lawful basis.** Third-party consent is impractical, so legitimate interests (Art 6(1)(f)) is the realistic option. It balances poorly: private messages carry high privacy expectations, delegates chatting with a model trained on them exceeds those expectations, and messages may hold special category data.
- **Mitigations:** train only on the owner's **outgoing** messages; redact third-party text or keep it as never-quoted context; honour objections and erasure.
- **Pseudonymised data is still personal data in your hands.** ICO: "Pseudonymised data is personal data in the hands of someone who holds the additional information", but it "may be anonymous information in [a recipient's] hands" ([ICO](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/data-sharing/anonymisation/pseudonymisation/); Recital 26).
- ***EDPS v SRB*** (C-413/23 P, 4 Sep 2025; not binding in the UK) confirms the relative approach, but holds that opinions are "necessarily closely linked" to their author and identifiability is judged "from the point of view of the controller" ([CURIA](https://curia.europa.eu/jcms/upload/docs/application/pdf/2025-09/cp250107en.pdf)). Chat text rarely anonymises.

## 3. The owner's health data (Art 9)

- **Rule.** Art 9(2)(a) requires "explicit consent ... for one or more specified purposes".
- **In practice:** a separate, affirmative, unbundled consent; a record of it; a withdrawal path whose effect on a trained model is defined; and a control that keeps health topics from delegates.
- **DPIA:** likely mandatory.
- **Correspondents' health data** is not covered by the owner's consent. Redact it.

## 4. EU AI Act Art 50, and the UK

- **Art 50(1):** "Providers shall ensure that AI systems intended to interact directly with natural persons are designed and developed in such a way that the natural persons concerned are informed that they are interacting with an AI system, unless this is obvious from the point of view of a natural person who is reasonably well-informed, observant and circumspect..." ([Reg 2024/1689](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R1689)).
- **Also:** 50(2) machine-readable marking of output; 50(4) deepfake disclosure (image, audio, video: a cloned voice is caught, text is not); 50(5) disclosure "at the latest at the time of the first interaction".
- **Date.** Art 50 has applied since **2 Aug 2026** (Art 113). The Digital Omnibus delayed only the high-risk rules. Systems already on the market got a grace period, to 2 Dec 2026, for the 50(2) marking duty only ([Jones Walker](https://www.joneswalker.com/en/insights/blogs/ai-law-blog/yes-august-2-still-matters-the-eu-approved-a-high-risk-ai-delay-but-most-trans.html), [EC](https://digital-strategy.ec.europa.eu/en/policies/guidelines-ai-transparency-obligations)). The Omnibus is [Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng) of 8 July 2026, in the Official Journal (read 2027-01-02).
- **Reach.** A UK provider is caught when "the output produced by the AI system is used in the Union" (Art 2(1)(c)). Art 2(10) exempts deployers acting in a purely personal, non-professional activity, but not the provider.
- **UK.** No AI Act or chatbot disclosure statute. Transparency comes from UK GDPR Arts 5(1)(a), 13 and 14 and the ICO's [AI guidance](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/artificial-intelligence/guidance-on-ai-and-data-protection/). No DSIT rule found; consumer law on misleading practices may apply [unverified]. Always label the twin as an AI.

## 5. India: DPDP Act 2023 and DPDP Rules 2025

- **Exemption.** s.3(c)(i): the Act does not apply to "personal data processed by an individual for any personal or domestic purpose" ([India Code](https://www.indiacode.nic.in/bitstream/123456789/22037/1/a2023-22.pdf)). That covers v1.
- **Reach outside India.** s.3(b) covers processing abroad connected with offering goods or services to Data Principals in India [paraphrased]. v2 is in scope if offered to Indian users. Whether Indian correspondents alone trigger it is open.
- **Commencement.** G.S.R. 843(E), 13 Nov 2025 ([Gazette](https://www.meity.gov.in/static/uploads/2025/11/c56ceae6c383460ca69577428d36828b.pdf)): Board and definitions immediately; consent managers after 1 year; ss.3–17 and penalties after 18 months, 13 May 2027; the government gave that date again on 14 Nov 2026 ([PIB](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2336151)). **As of Jan 2027 the substantive duties, s.3 included, are not in force.**
- **Changes.** None to the dates (checked 2027-01-02). A proposed 12-month cut appears ungazetted [secondary sources]. A 5 Oct 2026 Removal of Difficulties Order, S.O. 5458(E), reworded ss.9–10; "The existing commencement schedule remains unchanged" ([King Stubb & Kasiva](https://ksandk.com/usa-desk/dpdp-act-december-2026-update-us-businesses/), [Legal500](https://www.legal500.com/intelligence/india/privacy/dpdp-(removal-of-difficulties)-order-2026-what-changes-in-sections-9-and-10-of-the-dpdp-act)) [the order itself was not read in the Gazette].

## 6. The fine-tuning vendor

**Require from any vendor:** Art 28 processor duties (instructions only; **no training of vendor or shared models on your data**; sub-processor list with notice; security and breach notice; help with data-subject rights; certified deletion of datasets, weights and backups; audits), plus a UK→US transfer mechanism (IDTA, the ICO Addendum, or UK Data Privacy Framework certification) and a transfer risk assessment.

**What adaptionlabs.ai says** (Privacy Policy and Terms, both "Last updated February 24, 2026"):
- **No sub-processor list or trust page.** `/legal`, `/security`, `/trust` and `/subprocessors` all return 404.
- **Model providers receive your data:** "your input, output, and personal information will be shared with and processed by these AI Service Providers", namely "Google Cloud AI, Fireworks, Together.ai, Hugging Face, Cerebras, Amazon Web Services (AWS) AI and FriendliAI" ([privacy](https://adaptionlabs.ai/privacy-policy)).
- **Transfers:** "Our servers are located in the United States"; EU SCCs "provided upon request"; no UK IDTA or Addendum. Not on dataprivacyframework.gov.
- **Retention:** "No purpose in this notice will require us keeping your personal information for longer than three (3) months past the termination of the user's account"; backups isolated "until deletion is possible".
- **Training use:** no promise that customer datasets stay out of Adaption's own training (the only such promise covers Google user data).
- **Licence over uploads (risk).** Terms §9 grants "an unrestricted, unlimited, irrevocable, perpetual ... license to host, use, copy, reproduce, disclose, sell ... and distribute such Contributions". Users also warrant "written consent ... of each and every identifiable individual person in your Contributions" ([terms](https://adaptionlabs.ai/terms-of-service)).
  Whether datasets are "Contributions" is unclear; if they are, the licence is incompatible with a processor role, and the warranty cannot be met for non-consenting correspondents.
- **Action:** upload no real data to Adaption.

**What supabase.com says** (the database; [terms](https://supabase.com/terms) and [data processing addendum](https://supabase.com/legal/customer-resources/data-processing-addendum), both read 2027-01-02):
- **Training use:** it will not use customer data "to train, fine-tune, or otherwise improve any artificial intelligence or machine learning model, without Customer's prior written consent".
- **Place:** the project database and its backups stay in the chosen region; "project metadata, system logs, telemetry, support records" may be processed elsewhere (addendum, 6.1).
- **Deletion:** covered data, backups included, is removed "within thirty (30) days" after the customer deletes it; system logs are kept up to 365 days (addendum, 11.2).
- **Who may use it:** the services are "not primarily directed at personal, family, or household use", and the customer warrants use "for purposes relating to a trade, business, craft, or profession and not as a consumer" (section 3). Whether a one-person research study fits that sentence is not something the page says. The Owner was told of this doubt on 2027-01-02 and chose to use the service without asking the company. [Certain: decision]

## 7. PII redaction tooling

**Microsoft Presidio**
- It combines regex recognisers with spaCy NER, using English models by default. Its README says "there is no guarantee that Presidio will find all sensitive information" ([repo](https://github.com/data-privacy-stack/presidio)).
- No published benchmark on Indian names or Hinglish found; expect misses on romanised names that are common words, mixed scripts and transliteration variants [inference]. A competitor claims Presidio recall of 0.386 ([Limina](https://www.getlimina.ai/en/competitive/microsoft-presidio)) [vendor claim].

**Alternatives:**

| Tool | Published result | Caveat |
|---|---|---|
| nvidia/gliner-PII | Strict F1 0.70 (Argilla), 0.64 (AI4Privacy), 0.87 (Nemotron-PII) ([card](https://huggingface.co/nvidia/gliner-PII)) | English; synthetic training data |
| knowledgator/gliner-pii-base | F1 80.99%; large 83.25% ([card](https://huggingface.co/knowledgator/gliner-pii-base-v1.0)) | Synthetic test set |
| AI4Bharat IndicNER | F1 above 80 in 7 of 9 languages ([Naamapadam](https://arxiv.org/html/2212.10168v2)) | Native script only |
| Hinglish NER | Singh et al.: F1 0.95 ([ACL](https://aclanthology.org/W18-2405/)); COMI-LINGUA-NER: 94.90 ([card](https://huggingface.co/LingoIITGN/COMI-LINGUA-NER)) | Small, in-domain test sets |
| spaCy custom NER | No numbers | Needs your own labelled sample |

**Recommendation:** layer Presidio regex (phones, emails, Aadhaar/PAN-style IDs), GLiNER, IndicNER and a **dictionary of contact names taken from the export itself**; measure recall on a hand-labelled sample. The output is pseudonymised, not anonymised.

## Open questions for a lawyer

1. Is v1 "purely personal" while it is a commercial prototype?
2. Who is v2 controller for third-party content, and who gives Art 14 notice?
3. Does legitimate interests hold for non-consenting correspondents, even with outgoing-only training?
4. What does Art 9 consent withdrawal require for a trained model?
5. Impersonation, defamation and confidentiality risk when the twin speaks for the owner.
6. Do Indian correspondents alone trigger DPDP s.3(b) from May 2027?
7. Is Adaption's licence acceptable, and which UK transfer mechanism will it sign?
8. For EU-facing use, is the platform provider, deployer or both under Art 50?

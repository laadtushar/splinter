# Psychological constructs for a personal digital-twin self-model

Sources: PubMed (PMIDs) and primary web pages. "Unverified" means this session did not confirm it against a primary source.

## Summary table

| # | Construct | Instrument (items) | Licence / use | Test-retest | Inferable from text? | Clinical? |
|---|---|---|---|---|---|---|
| 1 | Big Five | BFI-2 (60) [PMID 27055049] | "Permission is granted for personal and research use of the BFI-2"; nothing is said about commercial use, so a product has to ask ([Colby lab](https://www.colby.edu/academics/departments-and-programs/psychology/research-opportunities/personality-lab/the-bfi-2/), read 2027-01-02; [PsycTESTS note](https://psibeta.org/wp-content/uploads/2021/02/Soto-Oliver-2017.pdf)) | 6-month stability shown for language-based scores (PMID 25365036). BFI-2 own retest: unverified | **Yes**, the best-evidenced construct | No |
| 1b | HEXACO | HEXACO-PI-R (60/100) [PMID 18453460] | Free only for non-profit academic research. Non-academic use costs C$3 per administration, at least 50, and the user needs graduate training in psychology ([hexaco.org](https://hexaco.org/nonacademicuse.htm), read 2027-01-02) | unverified | Plausible. No direct study checked | No |
| 1c | Big Five and HEXACO, open alternative | IPIP scales, such as the IPIP-NEO-120 the study uses, and 24 [IPIP-HEXACO scales](https://ipip.ori.org/newHEXACO_PI_key.htm) | Public domain: "for any purpose, commercial or non-commercial" ([IPIP](https://ipip.ori.org/newPermission.htm), read 2027-01-02) | unverified | as rows 1 and 1b | No |
| 2 | Attachment | ECR-R (36) [PMID 10707340]; ECR-RS (9 items × 4 targets) [PMID 21443364] | ECR-RS items and scoring published openly by the author ([Fraley](https://labs.psychology.illinois.edu/~rcfraley/measures/relstructures.htm)). Formal licence: unverified | ECR-RS, 30 days: ≈.65 romantic, ≈.80 parental (same page) | Weak. No validated text model found | No (research) |
| 3 | Values | PVQ-RR (57), 19 values [PMID 22823292] | Free for academic research; commercial use needs a licence (Schwartz repository, read 2026-12-20; `preregistration-draft.md` S31). The [repository](https://doi.org/10.9707/2307-0919.1173) itself is CC BY-NC-ND 3.0 (read 2027-01-02) | unverified | Partly: Personal Values Dictionary ([DOI 10.1002/per.2294](https://doi.org/10.1002/per.2294)); LLM value detectors ([arXiv 2605.27373](https://arxiv.org/html/2605.27373v1)) | No |
| 3b | Moral foundations | MFQ-2 (36) | The authors' [OSF project](https://osf.io/srtxn/) is "CC-By Attribution 4.0 International" (read again 2027-01-02; `preregistration-draft.md` S32). The questionnaire's own site could not be read | unverified | not checked | No |
| 4a | Defences | DSQ-40 [PMID 8473876]; DSQ-60 (unverified) | Permission from authors is customary ([ResearchGate thread](https://www.researchgate.net/post/Does-anyone-have-the-email-or-telephone-number-of-Defense-Style-Questionnaire-40-authors-Andrews-G-Singh-M-Bond-M)). Unverified | unverified | No validated automated method found (PubMed search returned nothing relevant) | **Clinical framing** |
| 4b | Self-concealment | SCS (10), Larson & Chastain 1990 | Widely reproduced. Licence unverified | .81 ([PMC12144041](https://pmc.ncbi.nlm.nih.gov/articles/PMC12144041/)) | Indirect only: what a person never discusses | No |
| 5 | Early maladaptive schemas | YSQ-S3 (90) [PMID 39747149, 36767144] | Copyright held by Young / Schema Therapy Institute (unverified) | unverified | Text classifiers exist for disorders, not for schemas (PMID 40605829) | **Yes: clinical** |
| 6 | Emotion regulation | ERQ (10) [PMID 12916575]; DERS (36), DERS-18 / DERS-SF ([PMC12788809](https://pmc.ncbi.nlm.nih.gov/articles/PMC12788809/)) | ERQ free for research (unverified). DERS widely reproduced (unverified) | unverified | Partly: suppression and reappraisal language is observable. No validated model found | ERQ no. DERS is a dysregulation measure, so semi-clinical |
| 7 | Decision style and risk | GDMS (25) ([SJDM DMIDI](https://sjdm.org/dmidi/General_Decision_Making_Style.html)); Melbourne DMQ (22, unverified); DOSPERT (30) ([Blais & Weber 2006](https://ideas.repec.org/p/cir/cirwor/2006s-24.html)) | Research measures, freely published. Commercial terms unverified | unverified | Partly: deliberation, advice-seeking and procrastination are visible in chats and email | No |
| 8 | CAPS if-then signatures | No single scale. Shoda, Mischel & Wright 1994 [PMID 7965613] | n/a | Signatures stable within a person (same study) | **Yes, and the best fit for a twin**: extract situation → behaviour pairs from dated text | No |

## Notes per construct

**1. Big Five / HEXACO.** Broad trait dimensions; HEXACO adds Honesty-Humility.
- Text evidence: Park et al. 2015 trained on 66,732 Facebook users. Their language-based scores converged with self-reports and informant reports, discriminated between traits and were stable over 6 months (PMID 25365036, [DOI](https://doi.org/10.1037/pspp0000020)). Effect sizes of about r≈.35 and retest about .70 are from memory and unverified.
- Zero-shot GPT-4 on Facebook posts: mean r=.29, less accurate for older users and for men (PMID 38948324, [DOI](https://doi.org/10.1093/pnasnexus/pgae231)).
- Averaging several commercial LLMs over open-ended narratives matched or beat self-other agreement benchmarks and predicted daily behaviour (PMID 41617861, [DOI](https://doi.org/10.1038/s41562-025-02389-x)).
- On interview transcripts, fine-tuning reached r≈.72 for Conscientiousness; prompting alone was weak and inconsistent; Openness was hard (PMID 42886570, [DOI](https://doi.org/10.2196/87129)).
- Machine-learning assessments are less reliable than questionnaires and depend on how much text there is (PMID 40651430).
- Computer judgments from Facebook Likes beat friends' judgments (PMID 25583507).
- Behaviour: traits shape decisions as broad priors, not as situational predictions.

**2. Attachment.** Two dimensions, anxiety (fear of abandonment) and avoidance (discomfort with closeness).
- The ECR-RS asks the same 9 items about mother, father, partner and best friend, so the twin can hold a separate attachment vector for each relationship.
- Relationship-specific scores predict relational outcomes better than global scores. Global scores predict traits better (PMID 21443364, [DOI](https://doi.org/10.1037/a0022898)).
- Design implication: store a global prior plus one score per key person. Fit the per-person scores from that relationship's message history: response latency, self-disclosure, reassurance-seeking. These text cues are a design hypothesis and have not been validated.

**3. Values (Schwartz).** 19 motivational goals arranged on a circle, so compatible values sit next to each other and conflicting values sit opposite (PMID 22823292, [DOI](https://doi.org/10.1037/a0029393)).
- Values predict value-expressive behaviour, more strongly for some values than others (Bardi & Schwartz 2003, PMID 15189583).
- In the twin, values act as tie-breakers when choosing between options.
- LLMs carry their own value bias toward benevolence and universalism, so the twin should not let the model's defaults overwrite the user's values ([review](https://arxiv.org/html/2505.08245v3)).

**4. Defences and concealment.** Vaillant ranks defences from immature to neurotic to mature (projection, then repression, then humour and sublimation) (PMID 5539856). The DSQ-40 scores defences on the same three levels (PMID 8473876).
- Defences are mostly unconscious, so self-report is weak evidence and inferring them from text amounts to interpretation.
- In the product, model *observable* avoidance instead: topic deflection, humour after a disclosure, changing the subject. Use the SCS for the conscious tendency to conceal.
- Do not label a user's defences.

**5. Early maladaptive schemas.** A therapy-formulation construct ("abandonment", "defectiveness"). The YSQ is used in clinical assessment and correlates with depression and anxiety (PMID 39747149, 36767144). **Leave it out of the consumer product**, or show results only through a clinician.

**6. Emotion regulation.**
- ERQ: reappraisal and suppression. Suppressors experience more negative emotion and function worse interpersonally (PMID 12916575, [DOI](https://doi.org/10.1037/0022-3514.85.2.348)).
- DERS: six facets of dysregulation (nonacceptance, goals, impulse, awareness, strategies, clarity).
- Recommendation: ERQ for the self-model. Treat DERS as sensitive.

**7. Decision style and risk.**
- GDMS styles: rational, intuitive, dependent, avoidant, spontaneous. The avoidant and spontaneous styles correlate with worse decision outcomes (r≈−.29 and −.33, SJDM page above).
- DOSPERT treats risk-taking as domain-specific (ethical, financial, health/safety, recreational, social), so the twin should hold one risk parameter per domain.
- The Melbourne DMQ (vigilance, buck-passing, procrastination, hypervigilance) has details unverified here.

**8. CAPS (Mischel & Shoda 1995, PMID 7740090).**
- Personality is a stable network of cognitive-affective units: encodings, expectancies, goals and values, affects, competencies and self-regulatory plans.
- Psychological features of a situation activate the network, which produces a stable **if-then behavioural signature**. In Shoda et al. 1994 one child "aggresses when warned by adults but complies when threatened by peers" (PMID 7965613, [DOI](https://doi.org/10.1037//0022-3514.67.4.674)).
- Encoding: store records like `{situation_features: [who, power relation, valence, stakes, channel], activated_units: [appraisal, goal, emotion], behaviour, evidence_refs[], count, confidence}`.
- Cluster situations by psychological features, not by place.
- At inference, retrieve the closest signatures and condition on them. Traits (row 1) act only as priors.
- An LLM can extract situation-behaviour pairs from dated text, as LLM event classification already does in ambulatory assessment (PMID 42507383).

**9. Neuroscience (background only).** The amygdala (threat appraisal), the HPA axis and cortisol (stress response) and dopamine reward prediction can explain why a pattern exists.
- Text **cannot** measure amygdala reactivity, cortisol or dopamine function.
- One SJDM-cited study links an avoidant decision style with higher salivary cortisol in a small military sample. That is a group correlation and cannot be used to infer anything about one person.
- The twin should never state biological claims about its user.

## Ethics: what is safe for a consumer product

- **Safe as self-report research instruments, but check commercial licences:** BFI-2, HEXACO, ECR-R/ECR-RS, PVQ-RR, ERQ, GDMS, DOSPERT, SCS. BFI-2 is free for personal and research use and HEXACO for non-profit academic research, so a paid product needs a licence or the IPIP scales (row 1c), which are in the public domain.
- **Clinical, to be interpreted only by registered clinicians:** YSQ-S3 (schemas), DSQ-40/60 (defences), DERS (dysregulation).
- Text inference of mental-health status is already technically possible (PMID 40605829). That makes it special-category health data under GDPR Art. 9: unverified as a legal reading.
- Inference accuracy varies by age and gender (PMID 38948324). Show users a confidence value with every inferred score. Let them correct it. Never present an inferred score as a diagnosis.

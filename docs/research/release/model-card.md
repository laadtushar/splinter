# Model card: the Twin's Voice model (arm A3)

Draft of 2027-01-02. A statement without a source comment comes from `../paper-draft.md`. Sections follow Mitchell et al. 2019, *Model Cards for Model Reporting* (arXiv 1810.03993), Figure 1.

**The model in this card does not exist yet.** No adapter has been trained on real text. The card states the plan, what was measured on invented text, and what waits on a run. "Planned" means fixed in the public plan. The study is not pre-registered: no registry holds the plan. <!-- docs/research/preregistration-draft.md Amendment 2l --> No ethics committee has approved the study. <!-- docs/research/preregistration-draft.md Amendment 2l -->

Terms: the Owner is the person the Twin imitates. A Counterpart is a person who wrote to or with the Owner. A Grantee is a friend who may talk to the Twin. <!-- CONTEXT.md --> T is the cut-off date between training and test data.

## 1. Model details

- **Developed by.** The Owner, an independent researcher in the UK with no university affiliation. <!-- docs/research/ethics-review-routes.md --> The Owner is the subject, the builder and a possible commercial beneficiary. <!-- docs/research/paper-method.md section 2 --> A language-model coding agent writes the study's code. <!-- docs/research/preregistration-draft.md Amendment 2i -->
- **Date.** [PLACEHOLDER: training date; laptop-training runbook step 4]
- **Version.** [PLACEHOLDER: adapter sha256, chosen seed and base-model revision; laptop-training steps 1 and 4, recorded in the A3 addendum]
- **Type.** A causal language model of about 4 billion parameters with a small LoRA adapter for style.
- **Base model.** The winner of experiment EXP-001, and Qwen3-4B-Base on a tie. <!-- docs/research/preregistration-draft.md section 2, arm A3 --> EXP-001 has no decision: two of its four candidates have run, one was excluded because it does not fit a 12 GiB card, one waits for access, and no score has been computed. [PLACEHOLDER: final base model; EXP-001 decision]
- **Role.** The adapter carries style only. Facts are to come from retrieval. In arm A3 it writes the reply inside a pipeline of retrieval with a date filter, a sealed brief of the Owner's dispositions and examples of the Owner's style. <!-- docs/research/preregistration-draft.md section 2, arm A3 --> The code also has a claim check, but it never acts on a reply from the local model. <!-- docs/research/preregistration-draft.md section 2, arm A3; Amendment 2k -->
- **Not the live model.** The live Twin is built to generate with a hosted model, Opus 5.5, stepping down to Sonnet 5.5 at the cost ceiling. It is not deployed. <!-- README.md --> That set-up is arm A3o. This card does not describe it.
- **Planned training recipe.** QLoRA with a 4-bit base; LoRA rank 16, alpha 32, on all linear layers; dropout 0.05; learning rate 2e-4; at most 512 tokens per example; 16 examples per optimiser step; 3 epochs; early stopping on validation loss. <!-- docs/runbooks/laptop-training.md step 4 --> At least five seeds are planned. A3 is the seed with the best score on data before T. <!-- docs/runbooks/laptop-training.md step 4 --> A search of at most 12 configurations is allowed, and all are reported. <!-- docs/research/training-protocol.md section 3 --> [PLACEHOLDER: configurations run and the one used; laptop-training step 4]
- **Loss.** Only the Owner's turn that is the target counts in the loss. Earlier turns are context. <!-- docs/RESEARCH_LOG.md 2026-12-21, Voice v0 slices 1 and 2 -->
- **Decoding.** Temperature 0.7 and top-p 0.9 are the planned settings. <!-- docs/RESEARCH_LOG.md 2026-12-21, Voice v0 verification on Modal --> [PLACEHOLDER: final decoding settings, generation path and batch size; A3 addendum, before the first A3 reply]
- **Compute.** Training may run on the Owner's 12 GB laptop GPU or on Modal cloud GPUs. <!-- docs/research/preregistration-draft.md Amendment 1l --> [PLACEHOLDER: where each run ran, GPU type, library versions and GPU-hours; A3 addendum]
- **Fairness constraints.** None is described in the plan. <!-- docs/research/preregistration-draft.md section 2 and 5 -->
- **Licence.** Qwen3-4B-Base is listed as Apache-2.0, which the source marks as likely and not confirmed. <!-- docs/research/training-protocol.md section 1 --> The project's own code is under GPL-3.0: anyone may use and change it, and whoever passes on a changed version shares its source under the same licence. <!-- LICENSE --> No licence has been chosen for trained weights, because none are released. <!-- docs/research/release/model-card.md -->
- **Availability.** The plan for release covers code, settings, synthetic data and aggregate results. It does not list adapter weights. <!-- docs/research/paper-method.md section 4 --> The Owner plans to keep the trained versions after the study for a private Twin. <!-- docs/RESEARCH_LOG.md 2026-12-25, what is kept after the study -->
- **More information.** The plan (`docs/research/preregistration-draft.md`), the paper draft and the research log are public in the repository. <!-- README.md -->
- **Citation and contact.** [PLACEHOLDER: citation; when a preprint exists] [PLACEHOLDER: public contact route; the Owner's decision]

## 2. Intended use

- **Primary use.** To write replies in the Owner's style inside the Twin, so the study can test whether friends can tell them from the Owner's real replies.
- **Primary users.** The Owner as researcher. Grantees and at least six strangers read its replies as raters. Nobody has read one, because none exists.
- **Out of scope.**
  - Impersonating the Owner to third parties. <!-- docs/research/training-protocol.md section 5 -->
  - Stating facts about the Owner from the weights alone. <!-- docs/research/training-protocol.md section 5 -->
  - Claims about people in general. The study covers one person.
  - Claims that the model predicts what the Owner will do. The decision test uses what the Owner says they would do.
  - Acting for the Owner, such as sending messages. That part is planned and not built.
  - Use by people outside the closed group before it is shown to be safe. <!-- README.md -->

## 3. Factors

- **Relevant factors.** Relationship, period, channel and language mix. <!-- docs/research/training-protocol.md section 5 -->
- **Groups in the test set.** One-to-one friend chats, professional chats, work calls and the Owner's own writing. Group chats are not a required class; their items after T are sampled and reported if there are enough. <!-- docs/research/preregistration-draft.md Amendment 2f -->
- **Rater groups.** Friends and strangers are analysed apart.
- **Not measured.** No analysis by age, gender or ethnicity is planned. One person is imitated, so the study cannot show how the method works for other groups. <!-- docs/research/preregistration-draft.md section 5 and 6 -->
- **Work calls.** A3's training text contains no work call. Its results on the work class may be lower for that reason. <!-- docs/research/preregistration-draft.md Amendment 2i -->
- **Language.** The system assumes English or romanised Hindi unless an Owner supplies other texts and word lists. <!-- docs/REPLICATE.md -->
- **Small groups.** A result on fewer than three people is not shown.

## 4. Metrics

Four hypotheses are primary. They are corrected together with Holm's method.

| Id | What is measured | Threshold |
|---|---|---|
| H1 voice | How often friends pick the real reply against A3, compared with the untrained base model with a short bio (A0) | Holm-adjusted p < .05, and at least 5 Grantees |
| H2a grounding | Share of world-fact claims in A3's replies that no Record supports | Upper 95% bound at most 5%, also after correcting for claims the judge misses |
| H3a memory | How often A3 avoids stating what it could not know at the date asked, compared with the same model without the pipeline (A1) | Adjusted p < .05; A3 must also decline more often where it should |
| H5 decisions | A3's agreement with the Owner on 200 held-out situations, divided by the Owner's agreement with themself | Lower 95% bound at least 0.75; the Owner's own agreement at least .75; A3 must also beat A0 and the majority answer |

- **Privacy measure.** A memorisation audit trains a second model with the same recipe plus 30 invented secrets. It must pass before any rater sees an A3 reply. <!-- docs/research/preregistration-draft.md Amendment 1s --> It passes if, for secrets inserted once, mean exposure is at most 3.0 bits and none is extracted, and if at most 5% of 200 replies repeat eight words in a row from training text that the prompt does not hold. <!-- docs/research/preregistration-draft.md Amendment 1s --> Membership inference is reported and does not decide. <!-- docs/research/preregistration-draft.md Amendment 1s -->
- **Uncertainty.** Each test has its own interval method, set out in the plan.

## 5. Evaluation data

- **Data.** Items drawn from the Owner's messages after T, sealed by a hash before any arm answers. Planned sizes are 800 style prompts, 320 answerable memory questions and 320 questions the Twin should decline. Two more sets do not come from messages: 200 decision situations and 60 opinion prompts. No test set is sealed yet. <!-- docs/RESEARCH_LOG.md 2026-12-31, second modularity review -->
- **Why.** Testing on messages after T guards against leakage from training. <!-- docs/research/paper-method.md section 2 -->
- **Cut-off T.** [PLACEHOLDER: T; freeze-day step 4] T is chosen by counts only. A dry run on older data gave February 2026. It is not the final T. <!-- docs/RESEARCH_LOG.md 2026-12-24, every stored message sorted again -->
- **Preparation.** Names, numbers and addresses are replaced. <!-- docs/research/preregistration-draft.md Amendment 2i --> A prompt that holds such a code is not shown to raters. <!-- docs/research/preregistration-draft.md Amendment 2i -->
- **Labels.** The Owner labels every memory reply without seeing which arm wrote it. The Owner is the only labeller and is also the person imitated. There is no second grader.
- **Sizes and hash.** [PLACEHOLDER: items by kind and manifest sha256; freeze-day step 5]

## 6. Training data

See `datasheet.md` and `data-statement.md` for the corpus.

- **Scope.** The Owner's own messages and writing from before T are the targets. Counterparts' pseudonymised words appear only as context. <!-- docs/research/preregistration-draft.md Amendment 1l --> <!-- docs/RESEARCH_LOG.md 2026-12-21, Voice v0 slices 1 and 2 -->
- **Left out.** The Vault (the Owner's private part), work calls, and every test item with its neighbours. <!-- docs/research/preregistration-draft.md Amendments 1l and 2i -->
- **Repeats.** A text of five words or more that was sent several times is one example. <!-- docs/research/preregistration-draft.md Amendment 2n --> A training text that equals a test reply of five words or more is removed. <!-- docs/research/preregistration-draft.md Amendment 2i -->
- **Size.** [PLACEHOLDER: examples, tokens, train and validation split, and removals by reason; laptop-training step 3] A dry run on older data gave 12,681 examples and about 227,000 tokens with T at February 2026. <!-- docs/RESEARCH_LOG.md 2026-12-22, dry run of the freeze --> That was before several later changes to the data, so it is not the final size.
- **Base model.** What the base model was trained on is not recorded in the repository. That private chats are not in it is only likely. <!-- docs/research/preregistration-draft.md section 6, leakage -->

## 7. Quantitative analyses

**There is no result for this model.** Every outcome below waits on a run.

Unitary results:

- H1: [PLACEHOLDER: estimate, interval and decision; freeze-day step 27]
- H2a: [PLACEHOLDER: estimate, upper bounds and decision; freeze-day steps 18 and 28]
- H3a: [PLACEHOLDER: estimate, interval and decision; freeze-day step 24]
- H5: [PLACEHOLDER: normalised accuracy, lower bound, retest agreement and decision; freeze-day step 26]
- Memorisation audit: [PLACEHOLDER: exposure, extractions, overlap, membership inference, pass or fail; laptop-training step 5a]
- Secondary results: [PLACEHOLDER: H1b, H1t, H2b, H3b, H3c, H4, H5b, H6a, H6b, H7, H8; freeze-day step 28]

Intersectional results:

- [PLACEHOLDER: results by relationship class and by style pool; freeze-day step 28] The plan samples by class, channel and style pool together, and names no such cross for outcomes.

**Checks on invented text only.** These test the tools, not the model in this card.

- The 4B model trained and generated under a 12 GiB memory cap on a cloud GPU. The laptop GPU has not been measured.
- The audit tells two extreme cases apart. A model that saw each secret once had a mean exposure of 2.33 bits and gave up none of 10. A model that saw each 100 times had 10.0 bits and gave up 8 of 10. <!-- docs/RESEARCH_LOG.md 2026-12-21, memorisation audit -->

## 8. Ethical considerations

- **Approval.** No ethics committee has approved the study, and no independent opinion exists. <!-- docs/research/preregistration-draft.md Amendment 2l --> None is sought. <!-- docs/research/preregistration-draft.md Amendment 2o -->
- **Impact assessment.** A data protection impact assessment is drafted and not signed. <!-- docs/ethics/README.md -->
- **Sensitive data.** The corpus holds private messages. Language models sorted sensitive ones out. No person has checked a label. <!-- docs/research/preregistration-draft.md Amendment 2j --> Some sensitive messages therefore stay among the ordinary Records, and may reach training. <!-- docs/research/preregistration-draft.md Amendment 2j -->
- **Other people's words.** Counterparts' words are in the training context. <!-- docs/research/preregistration-draft.md Amendment 1l --> An adapter trained on replies to many people could reproduce their content. Weights cannot hide from one friend what another may see, so A3 trains only on Records that every Grant may see. <!-- docs/research/preregistration-draft.md Amendment 1l -->
- **Withdrawal.** If a Counterpart says no, their messages leave the Records, and a version trained with them goes through the removal procedure. <!-- docs/runbooks/withdrawal.md section 9 -->
- **Impersonation.** Friends are told at the start of every conversation that they talk to an AI. In the rating trials against a real reply, raters see "one real, one AI-written".
- **Human life.** The decision test asks what the Owner would do. No health or safety use is planned. <!-- docs/research/preregistration-draft.md section 1 -->
- **Where data goes.** Pseudonymised training text and the test prompts may go to Modal. No training on real text has run there. The Vault, the pseudonym key, raw exports and held-out situations may not. <!-- docs/research/preregistration-draft.md Amendments 1l and 2e -->
- **Conflict of interest.** The person who builds the model is the person it imitates and may profit from it. <!-- docs/research/paper-method.md section 2 -->

## 9. Caveats and recommendations

- This is one person, so the results say nothing about people in general.
- A pass of the memorisation audit does not show that no training text can be extracted. <!-- docs/research/preregistration-draft.md Amendment 1s --> The audit measures a second model, not A3 itself. <!-- docs/research/preregistration-draft.md Amendment 1s -->
- The rating friends will have chatted with the live Twin and may know its habits. They may also remember the real reply.
- With eight friends, H1 has power .88 (.63 at Holm's first step) for a 15-point gap and .80 (.51) for 12 points. <!-- docs/research/preregistration-draft.md Amendment 2p --> A 10-point gap was not computed.
- A 4B model may do worse than a larger one on facts and decisions.
- Two outputs from the same settings can differ with the batch size and the generation path. Both are to be fixed before the first reply.
- Do not use this model outside the study until the audit has passed and the results above are filled in. This is a recommendation of this card.

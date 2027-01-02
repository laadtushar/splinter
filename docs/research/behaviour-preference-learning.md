# Behaviour learning for a personal twin: does preference learning beat ADR 0001?

Checked 2026-12-18. Sources are arXiv abstracts read this session [V]; I did not read full texts. Items marked [U] are from memory.

## Verdict on ADR 0001: KEEP, with one refinement
No source I found shows DPO/KTO/RLHF on one person's choices beating persona prompt + retrieval on held-out decisions of that person. The evidence that does exist (post-mid-2025) keeps pointing at representation and prompt-space methods. Refinement: ADR 0001 says "no weights for behaviour". Add that **learned preference artefacts kept outside the weights (a preference profile, a reranker or reward model used only at inference, few-shot pairs) are allowed and are the planned route**. They keep per-Grant scope, because they can be filtered or deleted per Grant. Weights cannot.

## 1. Twins vs the human ceiling
- Park et al. 2411.10109 (updated Nov 2026): "demographic simulation led to 60.4% accuracy, whereas interview and survey simulation achieved 69.4% and 69.3%, and combining them reached 72.8%, compared with 79.5% for participants' two-week test-retest agreement." A model fine-tuned on *other participants'* answers reached 75.2% on GSS. [V] https://arxiv.org/abs/2411.10109
- Twin-2K-500 2505.17479: N=2,058, 500 questions, final wave repeats earlier tasks "to establish a test-retest accuracy baseline". [V] https://arxiv.org/abs/2505.17479 (ADR numbers: 71.72% prompt, 69.61% light fine-tune, 81.72% ceiling.)
- Funhouse Mirrors 2509.19088: twins "are only modestly more accurate than those of a homogeneous base LLM and exhibit weak correlation with human responses (average r = 0.20)"; five distortions incl. "insufficient individuation" and "hyper-rationality". [V] https://arxiv.org/abs/2509.19088
- Centaur (Binz et al., Nature 2025): fine-tuned on Psych-101 (60,000+ participants, 10M+ choices, 160 experiments); "generalizes to previously unseen cover stories... and entirely new domains". [V, Princeton page] Scale is the point: fine-tuning works on tens of thousands of people, not one.
- Cross-instrument study 2609.32638: untuned open-weight models conditioned on individual answers track human cross-instrument correlation at r = 0.70-0.73, "without any fine-tuning"; capability "does not improve monotonically across model releases". [V]

## 2. Does anything since mid-2025 overturn ADR 0001?
| Finding | Bearing on ADR |
|---|---|
| 2611.08730: a structured profile (Background / Decision procedure / Evaluation) beats the raw survey transcript by ~1.2 pp on held-out answers (p<0.01); adding "Evaluation" helps. [V] | Supports: gains come from representation of the Self-model, not weights. Small effect. |
| 2608.20344: a learned compact persona plus mechanism lifts accuracy 0.573 to 0.623 for a small model; larger models with the full transcript "do not achieve statistically significant improvements". [V] | Supports: learned prompt-side artefact beats scale. |
| 2602.19403: twins using prior ratings beat few-shot LLMs by ~12 pp and supervised baselines by ~13 pp, but absolute accuracy is 0.45-0.49 (5-point scale). [V] | Supports retrieval of own history; ceiling is low. |
| PRELUDE/CIPHER 2404.15269: infer a "description of the user's latent preference" from edits and put it in the prompt, which "avoids fine-tuning... costly, challenging to scale with the number of users". [V] | This is the non-weight route, from before mid-2025, and it still stands. |
| HyperTrace 2609.09835: training-free natural-language preference hypotheses, updated per turn; improves preference prediction on PRISM and PersonaMem-v2. [V] | Non-weight route works. |
| PrefReward 2607.21067: a preference matrix used as a decoding-time reward, beats retrieval baselines on LongLaMP (style/text generation). [V] | Inference-time reward is viable, but for **style**, not decisions. |
| C-BPO 2605.10043: binary-feedback preference optimisation with other users' data as negatives beats baselines. [V] | Weights, but needs many other users. For one Owner, the negatives are not there. |
| Meta Reward Modeling 2601.18731: "scarcity of feedback from individual users" is the problem; meta-learning across many users gives few-shot adaptation. [V] | Few-shot personal reward needs a population prior (SaaS later), not one person's data. |
| VIBE-Bench 2609.00921: current personalised LLMs "largely rely on shallow semantic correlations" and fail when profile and preference sit in different concept spaces. [V] | Warns that retrieval alone is weak for judgement. Test for it. |
| 2611.22738: activation steering approximates an affective prime only at one strength, then "overshoots". [V] | Weight/activation edits are hard to calibrate. |
| 2609.13148: twin estimates need diagnostics; CI coverage fell to 88-94% (and near 0 under non-ignorable nonresponse). [V] | Report calibration, not only accuracy. |

**Not found:** a controlled DPO/KTO-on-one-person vs prompt+retrieval comparison on held-out decisions. Absence of evidence, not evidence of absence, but the bar for superseding the ADR is a result like that.

## 2a. Why there is no trial-and-error reinforcement learning (added 2026-12-26)

**What Splinter trains.** The style adapter learns from the Owner's own messages (supervised fine-tuning). Choices are learned outside the weights (a profile, a reranker) and, for comparison only, by one offline preference stage, DPO (arm B3, H6b). Nothing here writes replies, has them scored and learns from the score.

**What the field does.** Since June 2026 that is a live line of work for simulated users, and it helps. Turing-RL rewards a model for replies a judge cannot tell from the real user's; people then took the simulated user for the real one in .57 of chat trials against .49 for supervised fine-tuning alone, and .50 against .41 on Reddit [V, 2606.19336]. So "we did not try it" needs a reason.

**The reasons.**
1. **The reward would be the thing under test.** The study asks whether eight friends can tell the Twin from the Owner. A model trained against a model that judges "is this the Owner?" learns what that judge misses. OdysSim: a model as judge "induces reward-hacking patterns" [V, 2606.14199]; Turing-RL's authors "indeed found this type of reward hacking" and capped the reward. Friends' ratings cannot be the reward either: they are the outcome.
2. **One person.** Those systems pool about 1,280 people per dataset. No source found trains by reinforcement on one named person.
3. **Cost.** Turing-RL reports "about 1680 GPU hours" on B200 and B300 machines; this study has one 12 GB laptop card and USD 30 of cloud GPU a month.

**What this limits.** "Online alignment (e.g., GRPO) is generally more performant than offline alignment (e.g., DPO)" [V, 2509.24207]. If B3 does not beat the profile, that says offline DPO on about 60 choices did not; it does not say that no training on choices could. The paper states this limit.

**What good practice asks of the offline stage.** The reference and the trained model must be compared without dropout (TRL: `disable_dropout` defaults to `True`, [DPO trainer](https://huggingface.co/docs/trl/main/en/dpo_trainer)); and the log-probabilities of both replies must be logged, because the preferred reply can become less likely while the loss falls, "even when training on a single prompt with single token responses" [V, 2410.08847], which is the shape of B3's one-letter pairs. The trainer does both since 2026-12-26. Two more faults were found by training on invented people: the loss read the full stop and the end token beside the letter, and early stopping would have been decided by rewrites, which hold no decision. Both are fixed; the settings and what they reach are in the plan's Amendment 2k item 8.

## 2b. Checkable rewards, and distilling a profile into the weights (added 2026-12-30)

**Checkable rewards.** Reinforcement learning with verifiable rewards (RLVR) scores a model's answer with a program instead of a judge ([Kyars, *The RLVR Book*, 2026](https://rlvrbook.com), chapters 5, 7 and 11 read). A person's logged choice looks like such a check: did the Twin say A when the Owner said A? It adds nothing here, for three reasons.
1. **It is the supervised update, made weaker.** With two options and a one-letter answer, let *p* be the model's probability of the Owner's choice and the reward 1 for a match. The expected policy-gradient step on the log-odds is *p*(1 − *p*); the supervised step is 1 − *p*. The direction is the same and the step is smallest where the model is most wrong. [Certain: derived.] A difference appears only if the model reasons before it answers.
2. **It pulls towards the usual answer.** "exact-match rewards encourage the model to concentrate on the most frequent human response" [V, 2611.28048, on survey answers].
3. **The check itself is noisy.** People repeat 70 to 80% of such choices (see [`decision-evidence.md`](decision-evidence.md)), so a fifth or more of the rewards would be wrong. The book: "the ease of training AI to solve a task is proportional to how verifiable the task is" (quoting Jason Wei).

Where a program *can* check the Twin exactly, the method fits: declining when memory holds nothing, naming only Records that exist, and never showing a hidden-name code. The book reports that RL "needs remarkably few distinct problems". The caution is that reasoning tuning "degrades" abstention elsewhere (2506.09038, `related-work.md` row 20). This is a candidate after the study, and only if H3a or the leak flags show a fault worth it.

**Distilling a profile.** On-policy distillation trains a model to answer without its context as it would with it. GRASP does this with rubrics about each user (2609.35262) and On-Policy Context Distillation with system prompts and past experience (2602.12275) [V, abstracts]. For the Twin it would move the profile into the weights, where no Grant can narrow it and no withdrawal can take a line out (ADR 0001, reason 2). Not used.

## 3. Personality and preference learning (background)
- BIG5-CHAT 2410.16491: SFT and DPO on 100,000 dialogues "outperform prompting on personality assessments such as BFI and IPIP-NEO". [V] So training does shift questionnaire scores, but with a large dataset aimed at *trait targets*, not one person's idiosyncrasies. Questionnaire validity for an LLM is contested [U]: scores can reflect self-description rather than behaviour. Treat as a *check*, not proof.
- PAPI 2408.11779: 320,000+ subjects' inventories; an activation-intervention method aligns to individuals "using minimal data". [V] Same caveat as above.
- PersonaGym 2407.18416: GPT-4.1 had "the exact same PersonaScore as LLaMA-3-8b"; bigger is not better at persona fidelity. [V]
- VPL 2408.10075: standard RLHF "simply average[s]" over differing preferences; fix = per-user latent. [V] Personalized Soups 2310.11564: merge separately trained preference dimensions. [V]
- Pairs needed from ONE person: I found no source giving a number. Meta-RM and VPL frame it as scarce and borrow from a population [V]. Treat any figure as [Guessing] and measure it.

## 4. Eliciting decisions
Scenario vignettes, pairwise choices, think-aloud and value surveys: see [`decisions-drift-language.md`](decisions-drift-language.md) §1 and [`psychology.md`](psychology.md) (not re-done). New: Twin-2K-500 shows a 500-item battery plus a repeat wave is feasible (2.42 h per person) and gives a test-retest ceiling. Whether trained-on-vignettes models transfer to new situations: only Centaur-scale evidence [V]; none at N=1.

## 5. Risks
Weak individuation and stereotyping (Funhouse Mirrors); hyper-rationality (the twin is more "sensible" than the person); sycophancy toward the asker [U]; reward hacking of a small learned reward [U]; memorising fact fixes (already routed to records, Q8); a thumbs-down is ambiguous (Q9 one-tap reason). Imitating a real person: consent of third parties, impersonation, and weights that cannot be scoped per Grant (ADR reason 2).

## Implications for a v0 twin (framed against ADR 0001)
1. [Certain] Keep ADR 0001. Fine-tune style only; behaviour = retrieval + Self-model.
2. [Likely] Refine: the Self-model should be a *structured, editable profile* (Background / Decision procedure / Evaluation, per 2611.08730), versioned, with Grant tags per item.
3. [Certain] Capture each feedback record with: context id, candidate(s) shown, chosen/edited reply, edit type (style / fact / judgement), optional one-tap reason (Q9), Grant scope, timestamp, retrieved-evidence ids, model/profile version.
4. [Certain] Capture explicit "what would you do" choices as pairs (chosen, rejected, situation, confidence, stated reason). Cheap now; usable by DPO, a reranker or few-shot later.
5. [Likely] If behaviour learning is wanted, try non-weight routes first: reranker/reward model at inference over N candidate replies, few-shot own-choice pairs, CIPHER-style preference text in the prompt. All respect per-Grant scope.
6. [Certain] Add eval: held-out real decisions by *temporal split*, scored against the Owner's own test-retest (answer the same items twice, 2 weeks apart) as ceiling, and against persona-prompt and no-memory baselines.
7. [Likely] Add a personality check: Owner and Twin answer the same Big Five/values items; report as a sanity check only, plus a behavioural held-out set.
8. [Likely] Report calibration and distortion (variance compression, hyper-rationality), not accuracy alone.
9. [Guessing] RLHF/DPO on weights is NOT worth it below thousands of the Owner's own pairs or without a population prior; stay prompt-side until a controlled N=1 test beats the baseline.
10. [Likely] Keep every behaviour learner behind one interface (inputs: records; output: profile patch or reranker), so a SaaS tenant can swap or disable it.

## For paper-method.md
- Eval: use Twin-2K-500-style repeat wave so human test-retest is the ceiling (2505.17479, 2411.10109: 79.5%).
- Eval: report twin vs persona-prompt vs base LLM on the same items; Funhouse Mirrors shows twins barely beat the base (r = 0.20).
- Eval: add distortion metrics (compressed variance, hyper-rationality) from 2411.10109 / 2509.19088.
- Eval: add a calibration diagnostic (2609.13148).
- Related work: representation beats volume (2611.08730, 2608.20344).
- Related work: non-weight personalisation (CIPHER 2404.15269, HyperTrace 2609.09835, PrefReward 2607.21067).
- Related work: few-shot personal rewards need a population prior (2601.18731, VPL 2408.10075).
- Related work: Centaur (Nature 2025) as the large-N fine-tuning counter-case; the contrast with N=1 is the argument for ADR 0001.
- Eval: include a preference-reasoning probe where profile and preference differ (VIBE-Bench 2609.00921).
- Stale-check: 2411.10109 was revised Nov 2026 with new numbers (72.8% / 79.5%); re-verify any older figure copied from v1.

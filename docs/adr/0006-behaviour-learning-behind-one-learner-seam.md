# Behaviour is learned behind one learner seam, outside the weights by default

This refines ADR 0001. That ADR keeps fine-tuning to style and draws behaviour from retrieval plus the Self-model. ADR 0001 still holds for what ships to Grantees. The Owner now wants decisions, judgement and personality learned from feedback as well (2026-12-18). The evidence so far favours learning that stays outside the weights. No source found shows DPO or RLHF on one person's choices beating a persona prompt plus retrieval on held-out decisions. Learned profiles beat raw history (arXiv 2611.08730, 2608.20344). Training-free preference learners already exist (CIPHER 2404.15269, HyperTrace 2609.09835). The large-N case that does train weights, Centaur, used 60,000+ people. The full survey is `docs/research/behaviour-preference-learning.md`.

So every behaviour learner sits behind one seam: given an As-of date, a Grant and the context, it returns guidance for the reply. That guidance is a profile, a reranking of candidate replies, or few-shot pairs. Three adapters are built and measured on the same held-out decisions and the frozen post-T set:

- a learned profile (background, decision procedure, judgement);
- an inference-time reranker or reward model that picks between candidates;
- weight-level preference training (DPO or KTO) on the Owner's judgement rewrites and decision pairs.

The best measured adapter is the default. The weight-trained adapter serves only the Owner until it beats the others and its training data is limited to what every Grant may see. Weights cannot hide one Facet from a Grantee who lacks it. Per-Owner learners are keyed by Owner, so the seam replicates for other Owners later. Shared priors across Owners stay out until there are other consenting Owners.

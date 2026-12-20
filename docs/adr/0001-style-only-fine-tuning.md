# Fine-tuning carries style only; behaviour comes from retrieval and the Self-model

Status: accepted; refined by [ADR 0006](0006-behaviour-learning-behind-one-learner-seam.md) (behaviour learned behind one learner seam).

The obvious design is "train a model on me". We train only a small style layer (Voice model) on the Owner's own outgoing text, and predict behaviour from retrieval plus the explicit Self-model, because light fine-tuning made individual behaviour prediction worse than a persona prompt (Twin-2K-500, arXiv 2505.17479: 69.61% vs 71.72%, ceiling 81.72%) and anything trained into weights can be extracted by whoever can query the model, so weights cannot honour per-Grant scope.

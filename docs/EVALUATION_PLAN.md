# Evaluation plan

## Primary question

Does the LoRA-adapted model improve finance-domain classification over non-neural and untuned baselines without sacrificing calibration or critical-slice performance?

## Metrics

- Primary: macro-F1 with 1,000-sample stratified bootstrap 95% confidence interval.
- Secondary: per-class precision/recall/F1, accuracy, confusion matrix, and expected calibration error (ECE, 10 bins).
- Efficiency: p50/p95 latency, peak memory, adapter size, and examples/second.
- Slices: sector, source type, text-length quartile, negation, numeric content, and out-of-time period.

## Comparisons

1. Majority-class baseline.
2. TF-IDF + logistic regression baseline.
3. Frozen base encoder classification head, if compute permits.
4. LoRA fine-tuned model.

All systems use the same immutable test manifest. Hyperparameters are selected only on validation data.

## Release gates

- Macro-F1 >= 0.78 and at least +0.05 absolute over logistic regression.
- Lower bound of bootstrap improvement over the strongest baseline > 0.
- Each class recall >= 0.65.
- ECE <= 0.08.
- No evaluated critical slice more than 0.10 macro-F1 below overall.
- Dataset manifest, seed, git SHA, model revision, and evaluation artifacts recorded.

Failure of any gate produces a research artifact, not a deployable release.

## Error review

Review at least 100 errors sampled across confusion pairs and slices. Assign one cause: annotation ambiguity, missing context, temporal shift, negation, numeric reasoning, entity confusion, truncation, or taxonomy gap. Two reviewers adjudicate proposed label changes.


---
language: en
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
tags: [finance, sentiment, peft, lora, model-card]
---

# FinTone LoRA

## Model description

FinTone is a research adapter for classifying the market-relevant tone of short English financial statements as negative, neutral, or positive. It is based on `distilroberta-base` with LoRA adapters.

## Intended use

- Research on domain adaptation, monitoring, and document triage.
- Batch classification of public financial communications with human review.

## Out-of-scope use

- Trading, portfolio allocation, credit decisions, or individualized financial advice.
- Claims about future returns or factual verification.
- Non-English text, long documents, or material non-public information.

## Training data

The repository contains synthetic records solely for pipeline tests. A released adapter must document the licensed production corpus, annotation protocol, adjudication rate, time span, issuer coverage, removals, and immutable manifest hash.

## Evaluation

No quality claim should be made from synthetic smoke-test data. Release gates are defined in `docs/EVALUATION_PLAN.md`; completed model releases must replace this section with baseline comparisons, confidence intervals, calibration, and slice metrics.

## Limitations and bias

Financial language varies by issuer, sector, geography, reporting regime, and market cycle. A label may reflect linguistic tone rather than subsequent market response. Class probabilities can be miscalibrated under drift.


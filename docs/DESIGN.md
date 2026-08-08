# Design: FinTone

## Decision summary

FinTone adapts `distilroberta-base` with LoRA for three-way sentiment classification of financial statements: `negative`, `neutral`, and `positive`. The unit of analysis is a sentence or short paragraph from public financial communications. The system predicts market-relevant tone, not investment advice.

## Why fine-tuning, not RAG

The target capability is a stable decision boundary: apply a specialist annotation policy consistently to compact text. Retrieval can supply facts, but it does not change a generic model's label calibration, output discipline, or finance-specific interpretation of phrases such as “below guidance,” “one-time impairment,” or “margin expansion.” Fine-tuning also supports deterministic low-latency batch scoring without a retrieval index.

RAG should be added when the question requires current evidence, document citations, issuer history, or policy lookup. In a production research stack the two approaches are complementary: RAG retrieves evidence; FinTone classifies each retrieved passage under a versioned taxonomy.

## Model and adaptation

- Base: `distilroberta-base`, selected as a reproducible encoder baseline with modest serving cost.
- Adapter: LoRA on attention query/value projections. The base weights remain frozen.
- Head: three-class sequence-classification head.
- Baselines: majority class and TF-IDF logistic regression.
- Loss: cross entropy with optional inverse-frequency class weights.

## Data assumptions

1. Only data with explicit redistribution and commercial-use rights may enter a release dataset.
2. Each record includes `text`, `label`, `source_id`, `issuer_id`, `event_date`, and `license`.
3. Exact and normalized duplicates are removed before splitting.
4. All examples from one issuer and source document stay in one split.
5. The test split is time-forward where dates permit; otherwise group-stratified by issuer.
6. Synthetic examples may be used for smoke tests, never for headline quality claims.
7. Material non-public information, personal data, and customer records are prohibited.

## System boundaries

```text
raw licensed records -> validate/deduplicate -> group/time split -> immutable JSONL
                                              |-> baseline training
                                              |-> LoRA fine-tuning -> adapter + model card
test JSONL -> predictions -> aggregate + slice metrics -> error report
HTTP request -> validated text -> adapter inference -> label + probability + model version
```

## Risks

- Language drift across market regimes and industries.
- Annotation ambiguity: sentiment toward the company may differ from market reaction.
- Class imbalance and issuer leakage can inflate accuracy.
- Confidence is not correctness; probabilities require calibration checks.
- Outputs must not be presented as trading recommendations.


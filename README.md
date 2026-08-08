# FinTone: domain-fine-tuned financial sentiment model

FinTone is a production-shaped applied-ML repository for adapting a general encoder to the language and annotation rules of financial communications. It includes licensed-data controls, group-aware dataset construction, LoRA fine-tuning, classical baselines, calibration-aware evaluation, experiment tracking, error analysis, a model card, and a deployment endpoint.

> This repository is an engineering and research template, not an investment product. The included dataset is synthetic and exists only to exercise the pipeline.

## Research question

Can parameter-efficient domain adaptation classify the market-relevant tone of short financial statements more accurately and consistently than a generic representation plus a classical classifier?

The taxonomy is deliberately narrow: `negative`, `neutral`, and `positive`. A released model must pass the gates in [the evaluation plan](docs/EVALUATION_PLAN.md) on licensed, human-reviewed data.

## Why fine-tuning instead of RAG?

This task needs a learned behavior, not a fact lookup. The hard part is consistently applying a finance-specific labeling policy to phrases such as “margin expansion,” “below guidance,” or “one-time impairment.” RAG can retrieve definitions or current filings, but retrieval alone does not calibrate a generic model to stable class boundaries, guarantee a three-label output, or deliver cheap deterministic batch inference.

Use RAG when the answer needs current documents, provenance, issuer history, or citations. In a larger system, RAG and FinTone are complementary: retrieval selects evidence; the fine-tuned model scores its tone. The full decision record is in [DESIGN.md](docs/DESIGN.md).

## Architecture

```text
licensed raw JSONL
    │ validation · license allowlist · normalization · deduplication
    ▼
group/time-aware train ─ validation ─ test + manifest
    │                         │
    ├── majority baseline     └── immutable evaluation set
    ├── TF-IDF + logistic regression
    └── DistilRoBERTa + LoRA ── Trackio metrics ── adapter + provenance
                                         │
                              evaluation, slices, calibration
                                         │
                                   FastAPI endpoint
```

## Data strategy

Production data must have explicit redistribution and commercial-use rights. Every record carries source, issuer, event date, sector, source type, and license metadata. Exact/normalized duplicates are removed before splitting, and issuer/document groups cannot cross splits. Time-forward holdout is preferred when a sufficiently large dated corpus is available.

Expected schema:

```json
{"id":"row-001","text":"Management raised guidance...","label":"positive","source_id":"filing-001","issuer_id":"issuer-001","event_date":"2025-01-10","license":"CC-BY-4.0","sector":"software","source_type":"guidance"}
```

The checked-in synthetic data must never support a model-quality claim. Replace it with an approved corpus and update the model card before training a release candidate.

## Reproduce locally

Requires Python 3.11+. GPU training is recommended; preparation, baselines, and tests run on CPU.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev,tracking,serve]"

fintone prepare
fintone baseline
pytest
fintone train
```

Configuration is versioned under `configs/`. Training uses LoRA adapters on attention query/value projections and saves model provenance alongside the adapter.

## Evaluate

Create `artifacts/predictions.jsonl` with one row per test ID:

```json
{"id":"row-001","label":"positive","probabilities":{"negative":0.02,"neutral":0.08,"positive":0.90}}
```

Then run:

```bash
fintone evaluate
```

The report includes macro-F1, per-class metrics, confusion matrix, ECE, bootstrap confidence interval, domain slices, and a review-ready error file. Headline release gates are:

- Macro-F1 ≥ 0.78 and ≥ 0.05 above TF-IDF logistic regression
- 95% bootstrap lower bound for improvement above zero
- Recall ≥ 0.65 for every class
- ECE ≤ 0.08
- Critical-slice gap ≤ 0.10

These are proposed gates, not achieved results. No benchmark values are fabricated in this repository.

## Experiment tracking

Install the `tracking` extra to enable Trackio. The trainer records loss, evaluation macro-F1, ECE, hyperparameters, and run identity. For remote training, configure a persistent Hugging Face Space and never expose tokens in configuration or source control.

## Inference

```bash
fintone predict "Revenue declined after the loss of a major customer."
python examples/inference.py
```

Serve the adapter:

```bash
set MODEL_PATH=artifacts/fintone-lora
set MODEL_VERSION=fintone-lora-v1
uvicorn fintone.api:app --host 0.0.0.0 --port 8000
```

See [`examples/request.http`](examples/request.http) for request examples. The container runs as a non-root user.

## Repository map

```text
configs/                versioned data, training, and evaluation settings
data/raw/               synthetic smoke-test records
docs/                   modeling decision and evaluation plan
examples/               Python and HTTP inference examples
model-card/             release documentation template
notebooks/              error-analysis review workflow
src/fintone/            pipelines, metrics, training, inference, and API
tests/                  schema, leakage, and metrics tests
```

## Risks and limitations

- Tone is not market impact, factual correctness, or a forecast.
- Label ambiguity and missing document context create an irreducible ceiling.
- Issuer, sector, geography, and market-regime drift require monitoring.
- Confidence scores may be miscalibrated out of distribution.
- The model must not be used for autonomous trading, credit decisions, or personalized financial advice.
- Licensed production data, independent review, security testing, monitoring, and rollback are required before deployment.

## Governance checklist

- [ ] Dataset rights and prohibited-data review completed
- [ ] Annotation guide and inter-annotator agreement published
- [ ] Immutable manifest and model revision recorded
- [ ] Baseline and release-gate report attached
- [ ] Critical slices and out-of-time evaluation passed
- [ ] Model card, owner, monitoring, and rollback plan approved

## License

Code is Apache-2.0. Dataset records retain their own declared licenses; the synthetic demo records may be used for testing.


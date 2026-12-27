# Privacy Metadata Classification Lab

**AI-assisted independent technical demo, synthetic metadata only.** Not a privacy certification, legal classification, release authorization or license grant. No actual personal data or field values are accessed.

A data catalog can use header names and aggregate profiling signals to prioritize columns for privacy review. A binary classifier creates an uncomfortable choice: miss sensitive columns or burden stewards with false alarms. This lab demonstrates a *three-band* routing policy and then tests whether the validation targets transfer to genuinely different synthetic operational domains. A holdout failure is an explicit stop signal, not hidden by aggregate AUC.

## Run locally

Python 3.12 recommended; installation may require package downloads. The application itself is local, has no keys and makes no external requests.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8015. Review the validation/holdout policy panel and inspect synthetic metadata cases by domain and routing band. Expand a case for scored evidence and largest signed log-odds feature contributions. The app does not persist personal data or provide any upload input and does not automatically classify data for disclosure.

```bash
python classifier.py
python -m unittest -v test_classifier
node --check ui.js
```

## Data design and methodology

```text
synthetic field metadata (names + aggregate pattern fractions)
    |   domain-disjoint splits, no raw personal values
    v
train: char n-gram TF-IDF + standardized numeric profiles + logistic regression
    |  frozen model
    v
validation: choose low/high scores to maximize routing coverage under risk limits
    |  frozen thresholds
    v
held-out domains: classification metrics, false-clear / false-restrict counts
    |
FastAPI + browser review bands, per-domain evidence and hold warning
```

- Eight fictional domains, 2,900 column metadata rows total. Train 1,600 (finance, CRM, support, HR); validation 600 (training, clinic administration); test 700 (logistics, claims). Domains do not overlap. Label is simulated and never entered as a feature.
- The header-only logistic model is compared against char n-grams plus five standardized numeric features: unique fraction, contact-like pattern fraction, identifier-like pattern fraction, missing fraction and average length. These profiles are sampled summaries, not calculated from actual private values. Generation contains ambiguous names, overlap and noise; holdout weakens contact/identifier signals.
- With the train-fitted model fixed, grid-search threshold pairs on validation: choose maximal coverage subject to false-clear rate ≤5% among sensitive fields and false-restrict rate ≤8% among nonsensitive fields. The lower/upper thresholds are inclusive. Intermediate cases route to human review. High and low score are recommendations for investigation, **not authorization**. No test-based retuning.
- Coefficient × transformed feature is an additive log-odds term, not causation or a calibrated certainty. The UI shows the largest signed terms and intercept, not all terms.
- The binary label is an illustrative target, not a GDPR/DPDP/other legal definition or determination. Probabilities are uncalibrated logistic outputs.

## Reproducible measured results

Default synthetic seeds 91–93, fixed grid and held-out domains. Chosen thresholds: lower **0.150**, upper **0.525**.

| Ranking metric (held-out) | Header only | Header + profiles |
|---|---:|---:|
| Average precision | 0.5235 | 0.9151 |
| ROC AUC | 0.6501 | 0.9396 |
| Brier score | 0.2156 | 0.0933 |

| Frozen band policy | Validation | Holdout |
|---|---:|---:|
| Cases | 600 | 700 |
| Low score / review / high score | 260 / 114 / 226 | 362 / 123 / 215 |
| False-clear rate (sensitive denominator) | 10/243 = 4.12% | 18/256 = 7.03% |
| False-restrict rate (nonsensitive denominator) | 28/357 = 7.84% | 25/444 = 5.63% |
| Non-review coverage | 81.00% | 82.43% |

**HOLD: false-clear target fails in both held-out domains.** The forced 0.5 comparison low-scores 61 sensitive columns versus 18 under the frozen band policy, but refers zero cases to review versus 123. Different routing workloads must be compared explicitly, not interpreted as better real-world protection. In a production project, stop automated authorization, collect adjudicated representative evidence, inspect domain gaps, independently recalibrate and validate on another untouched cohort. The holdout is reported once here, not used to select thresholds. The synthetic results are intentionally constructed, not estimates of actual data sensitivity detection.

## API

- GET /api/benchmark — measured ranking, policy and domain metrics.
- GET /api/queue?domain=claims&route=Review&limit=12 — paginated held-out scores.
- GET /api/cases/claims-0000 — profile, model score and top log-odds contributions.
- Unknown cases return 404; invalid routes and limits return 422.

## What remains for production

Robust label protocol with legal/privacy and domain specialists, category-specific definitions, field-level and content-based validation on authorized systems, data minimization, uncertainty bounds, sample representativeness, multilingual synonyms, drift and subgroup evaluation, confidence calibration, human decision traces, and access controls. This demo is a static offline evaluation, not a DLP classifier, not a deployment gate or permission service. No actual records, private assets, third-party code or model weights bundled; dependencies retain their own licenses. Public source does not grant commercial reuse; ask the owner.

**Verification:** 15 unit/API/integration tests passed and JavaScript syntax plus static asset serving checked. Interactive browser rendering was not independently verified. Benchmark is reproducible in tested package environment; package version differences may affect exact numeric output.

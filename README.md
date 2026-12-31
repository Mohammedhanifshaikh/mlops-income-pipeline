# MLOps Income Pipeline

![CI](https://github.com/Mohammedhanifshaikh/mlops-income-pipeline/actions/workflows/ci.yml/badge.svg)
# MLOps Income Pipeline

![CI](https://github.com/Mohammedhanifshaikh/mlops-income-pipeline/actions/workflows/ci.yml/badge.svg)

An end-to-end MLOps project: a reproducible training pipeline, experiment tracking,
automated tests and quality gates, containerized serving, CI/CD, and drift monitoring.

**Live demo:** https://income-api-7h5r.onrender.com/docs
*(Free tier: the first request after idle can take about a minute to wake the service.)*

## What it does
Predicts whether a person's income exceeds $50K (UCI Adult dataset) and serves
predictions through a FastAPI service. The focus of the project is the **engineering around the model**, not the model itself.

## Architecture
```
params.yaml ─► DVC pipeline (prepare ─► train) ─► MLflow tracking
                                   │
                                   ▼
                        models/model.joblib
                                   │
git push ─► GitHub Actions: dvc repro ─► champion gate ─► tests
                                   │
                                   ▼
              Docker build ─► smoke test ─► GHCR ─► Render deploy
                                   │
                                   ▼
                  FastAPI /predict ─► prediction log ─► drift check
```

## Key features
- **Reproducible pipeline:** DVC stages for data prep and training, driven by `params.yaml`
- **Experiment tracking:** MLflow logs parameters, metrics and model artifacts
- **Champion/challenger gate:** CI fails if a retrained model is worse than `champion.json`
- **Testing:** <N> Pytest tests covering the API, validation and model sanity
- **Containerized serving:** FastAPI + Pydantic validation, packaged with Docker
- **CI/CD:** GitHub Actions retrains, tests, builds, smoke-tests, publishes to GHCR and deploys to Render
- **Drift monitoring:** KS and chi-square tests compare live inputs against training data

## Results
| Model | ROC-AUC | F1 |
|---|---|---|
| Random Forest (baseline) | 0.9142 | 0.6637 |
| <Gradient Boosting, if promoted> | <value> | <value> |

Accuracy is about 86%, but the dataset is imbalanced, so I gate on ROC-AUC and watch F1.

## Drift detection demo
Simulated normal traffic: 0 of 13 features flagged, no dataset drift.
Simulated drifted traffic (older users, longer hours, more singles): `age`, `hours_per_week`
and `marital_status` flagged, dataset drift detected.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
dvc repro
uvicorn src.api:app --port 8000
python -m pytest -v
docker build -t income-api . && docker run -p 8000:8000 income-api
```

## Limitations and next steps
- The prediction log lives on local disk; production would use a database or object storage
- Retraining is triggered manually; a scheduler (Airflow/Prefect) is the next step
- Single metric gate; a production gate would also check fairness and latency
- Python 3.9 is end-of-life; planned upgrade to 3.11+
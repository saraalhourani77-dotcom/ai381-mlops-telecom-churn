# Telecom Customer Churn Prediction Service (MLOps Project)

AI381 Machine Learning Operations — Group 10.

A FastAPI service that predicts whether a telecom customer will churn, with
MLflow tracking, a promotion gate, Docker, CI, and deployment to minikube.

## Quick start (one command)

Requires Docker Desktop.

```bash
docker compose up --build
```

Then open http://localhost:8000/docs to try the API.
The build trains the model and runs the promotion gate automatically.

## Project structure

```
src/train.py          Training, MLflow tracking, promotion gate
src/app.py            FastAPI service (/health, /predict)
tests/                Pytest tests (11)
Dockerfile            Two-stage image: train + gate, then small runtime
docker-compose.yml    One-command local start
.github/workflows/    CI pipeline
k8s/                  Kubernetes manifests (Deployment + Service)
docs/architecture.md  Architecture diagram
RUNBOOK.md            How to run, debug and roll back
COST.md               Cost note
```

## ML training, MLflow and promotion gate (`src/train.py`)

- Generates telecom customer features (`tenure`, `monthly_charges`, `total_charges`, `contract_type`, `tech_support`) and trains a preprocessing + `RandomForestClassifier` pipeline.
- Logs parameters, metrics (`accuracy`, `f1_score`) and the model to MLflow under `mlruns/`.
- **Promotion gate:** the model is saved to `models/model.joblib` only if `f1_score >= 0.70`. If not, the script exits with code 1, which stops CI and the Docker build.

```bash
python src/train.py
mlflow ui     # view runs at http://localhost:5000
```

## API (`src/app.py`)

- `GET /health` — service status and whether the model is loaded.
- `POST /predict` — returns `churn_prediction`, `churn_label` (`Churn` / `Stay`) and `churn_probability`.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"tenure": 2, "monthly_charges": 105, "total_charges": 210, "contract_type": "Month-to-month", "tech_support": "No"}'
```

## Tests

```bash
pip install -r requirements.txt
pytest -v
```

If the model is missing, the tests train it first (`tests/conftest.py`).

## CI (`.github/workflows/ci.yml`)

Runs on every pull request and every push to `main`:

1. Train the model + promotion gate
2. Run the tests
3. Validate the Kubernetes manifests (kubeconform)
4. Build the Docker image
5. Security scan with Trivy (fails on critical vulnerabilities)
6. Push the image to GitHub Container Registry (only on `main`)

## Deploy to minikube

```bash
minikube start
minikube image build -t churn-api:1.0.0 .
kubectl apply -f k8s/
minikube service churn-api --url
```

See [RUNBOOK.md](RUNBOOK.md) for troubleshooting, [COST.md](COST.md) for cost,
and [docs/architecture.md](docs/architecture.md) for the architecture diagram.

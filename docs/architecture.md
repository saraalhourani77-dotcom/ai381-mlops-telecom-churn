# Architecture

```mermaid
flowchart LR
    Dev[Developer] -->|pull request| GH[GitHub repository<br/>code + k8s manifests]

    subgraph CI[GitHub Actions CI]
        T[Train model<br/>MLflow tracking] --> G{Promotion gate<br/>f1 >= 0.70?}
        G -->|pass| PT[pytest<br/>11 tests]
        V[kubeconform<br/>validate manifests]
        PT --> B[Docker build]
        V --> B
        B --> S[Trivy<br/>security scan]
        S -->|main only| P[Push image to GHCR]
    end

    GH --> T
    GH --> V
    G -->|fail| X[Pipeline stops<br/>model not promoted]

    subgraph K8S[minikube cluster]
        SVC[Service churn-api<br/>NodePort 30080] --> POD1[Pod churn-api]
        SVC --> POD2[Pod churn-api]
    end

    GH -->|kubectl apply -f k8s/| K8S
    User[Client] -->|POST /predict| SVC
```

## Components

| Component | What it does |
|---|---|
| `src/train.py` | Builds the training data, trains a RandomForest pipeline and logs params, metrics and the model to MLflow. |
| Promotion gate | Only saves the model to `models/model.joblib` if `f1_score >= 0.70`; otherwise exits with code 1 so CI and the Docker build stop. |
| `src/app.py` (FastAPI) | Loads the promoted model and serves `GET /health` and `POST /predict`. |
| `Dockerfile` | Two stages: stage 1 trains and runs the gate, stage 2 is a small non-root image with only the runtime packages and the promoted model. |
| CI (`.github/workflows/ci.yml`) | On every pull request and push to `main`: trains + gate, runs tests, validates manifests, builds the image, scans it with Trivy, and pushes it to GHCR on `main`. |
| Kubernetes (`k8s/`) | Deployment with 2 replicas, liveness and readiness probes on `/health`, resource limits, and a NodePort Service. |

## Life of one request

1. A client sends `POST /predict` with customer data to the Service on port 30080.
2. The Service sends it to one of the ready Pods (readiness probe passed).
3. FastAPI validates the JSON with Pydantic (`422` if invalid).
4. The model returns a churn probability; the API answers with `churn_prediction`, `churn_label` and `churn_probability`.

## Life of one change

1. A developer opens a pull request.
2. CI trains the model, checks the promotion gate, runs the tests, validates the manifests, builds and scans the image.
3. After merge to `main`, CI pushes the image to GHCR.
4. The manifests in `k8s/` (in Git) are applied to minikube with `kubectl apply -f k8s/`.

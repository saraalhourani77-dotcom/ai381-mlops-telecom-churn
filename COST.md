# Cost note

## Current cost: $0

| Item | Where it runs | Cost |
|---|---|---|
| CI (GitHub Actions) | GitHub-hosted runners | Free for public repositories |
| Container registry (GHCR) | GitHub Container Registry | Free for public images |
| Kubernetes | minikube on a laptop | Free (uses local CPU/RAM) |
| MLflow tracking | Local `mlruns/` folder | Free |

## Resources used per pod

Each pod requests **0.1 CPU and 256 MiB RAM** and is limited to **0.5 CPU and 512 MiB RAM**.
With 2 replicas the service needs at most **1 CPU and 1 GiB RAM**.

## If we moved to the cloud (estimate)

A small managed Kubernetes cluster with one small node (2 vCPU, 4 GiB RAM) is
enough for this service. The node is the main cost; the exact monthly price
depends on the provider and region, so check the provider's pricing calculator
before deploying.

## How we keep cost low

- Small runtime image: MLflow and pytest are not installed in the final image.
- Resource limits stop one pod from using the whole node.
- 2 replicas only: enough for one pod to fail without downtime.
- Model is trained once in CI/Docker build, not on every request.

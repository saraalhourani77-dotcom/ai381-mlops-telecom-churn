# Runbook

## Start the service on minikube

```bash
minikube start
minikube image build -t churn-api:1.0.0 .
kubectl apply -f k8s/
kubectl get pods            # wait until both pods are 1/1 Running
minikube service churn-api --url
```

## Check that it is healthy

```bash
kubectl get pods -l app=churn-api
curl <URL>/health           # {"status":"ok","model_loaded":true}
```

## Common problems

| Symptom | Likely cause | Fix |
|---|---|---|
| Pod status `ErrImageNeverPull` | Image not built inside minikube | `minikube image build -t churn-api:1.0.0 .` then `kubectl rollout restart deployment churn-api` |
| Pod `CrashLoopBackOff` | App fails on start | `kubectl logs deployment/churn-api` and read the error |
| Pod Running but `0/1` ready | Readiness probe on `/health` failing | `kubectl describe pod <pod-name>` and check the Events section |
| `/predict` returns `503` | Model file missing in the image | Rebuild the image; the promotion gate must pass during the build |
| Docker build stops at `python src/train.py` | Model failed the promotion gate (f1 < 0.70) | Improve the model or check the data; do not lower the threshold without team agreement |
| CI red on a pull request | Tests, gate, manifest check or security scan failed | Open the failed step in the GitHub Actions tab and read the log |

## Roll back

```bash
kubectl rollout undo deployment churn-api
```

## Stop everything

```bash
kubectl delete -f k8s/
minikube stop
```

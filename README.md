\# Telecom Customer Churn Prediction Service (MLOps Project)



\## Overview

This module implements the \*\*ML Core, MLflow Experiment Tracking, Promotion Gate, FastAPI Inference Service, and Automated Unit Tests\*\* for predicting telecom customer churn using a `RandomForest` pipeline.



\## ML Training, MLflow Tracking \& Promotion Gate (`src/train.py`)

\- \*\*Dataset Generation \& Preprocessing:\*\* Generates telecom customer features (`tenure`, `monthly\_charges`, `total\_charges`, `contract\_type`, `tech\_support`) and trains a preprocessing + `RandomForestClassifier` pipeline.

\- \*\*MLflow Tracking:\*\* Logs experiment parameters, evaluation metrics (`accuracy`, `f1\_score`), and artifacts under `mlruns/`.

\- \*\*Promotion Gate:\*\* Enforces a strict quality threshold (`f1\_score >= 0.70`). Models meeting or exceeding the threshold are promoted and saved to `models/model.joblib`; models below the threshold are blocked from promotion.



\### Run Training

```powershell

python src\\train.py

```



\## FastAPI Inference Service (`src/app.py`)

\- \*\*`GET /health`:\*\* Checks API health status and whether the trained model artifact is loaded.

\- \*\*`POST /predict`:\*\* Validates customer payload via Pydantic (`ChurnInput`) and returns `churn\_prediction`, `churn\_label` (`Churn` / `Stay`), and `churn\_probability`.



\### Run Service Locally

```powershell

uvicorn src.app:app --reload

```



\## Unit Testing (`tests/test\_service.py`)

Includes \*\*11 Pytest unit tests\*\* covering data generation, promotion gate thresholds, `/health`, valid and edge-case `/predict` requests (`422` validation errors and `503` missing-model handling).



\### Run Tests

```powershell

$env:PYTHONPATH="."; pytest -v

```


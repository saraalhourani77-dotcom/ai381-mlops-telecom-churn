import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROMOTION_F1_THRESHOLD = 0.70


def generate_churn_data(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 73, size=n_samples)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.45, 0.55])
    monthly_charges = np.round(rng.uniform(20.0, 120.0, size=n_samples), 2)
    total_charges = np.round(tenure * monthly_charges * rng.uniform(0.95, 1.03, size=n_samples), 2)

    risk_score = (
        -0.3
        + np.where(contract_type == "Month-to-month", 2.2, np.where(contract_type == "One year", -0.4, -1.8))
        + np.where(tech_support == "No", 1.1, -0.9)
        + 0.02 * (monthly_charges - 65.0)
        - 0.03 * (tenure - 24.0)
    )
    probs = 1.0 / (1.0 + np.exp(-risk_score))
    churn = (rng.random(n_samples) < probs).astype(int)

    return pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "tech_support": tech_support,
            "churn": churn,
        }
    )


def evaluate_promotion_gate(f1: float, threshold: float = PROMOTION_F1_THRESHOLD) -> bool:
    return bool(f1 >= threshold)


def train_and_promote(
    n_estimators: int = 200,
    max_depth: int = 12,
    threshold: float = PROMOTION_F1_THRESHOLD,
) -> dict:
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("telecom-churn-prediction")

    df = generate_churn_data()
    X = df.drop(columns=["churn"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_cols = ["tenure", "monthly_charges", "total_charges"]
    categorical_cols = ["contract_type", "tech_support"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    with mlflow.start_run():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds))
        promoted = evaluate_promotion_gate(f1, threshold)

        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "promotion_f1_threshold": threshold,
            }
        )
        mlflow.log_metrics({"accuracy": acc, "f1_score": f1})
        mlflow.log_param("promoted", promoted)
        mlflow.sklearn.log_model(clf, artifact_path="model")

        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "model.joblib"
        metrics_path = models_dir / "champion_metrics.json"

        if promoted:
            joblib.dump(clf, model_path)
            metrics_payload = {
                "accuracy": round(acc, 4),
                "f1_score": round(f1, 4),
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "promoted": True,
            }
            metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

        return {
            "accuracy": acc,
            "f1_score": f1,
            "promoted": promoted,
            "model_path": str(model_path),
        }


if __name__ == "__main__":
    import sys

    result = train_and_promote()
    print("Training result:", result)
    if not result["promoted"]:
        # Promotion gate: a non-zero exit code stops CI and the Docker build,
        # so a weak model can never reach the image or the cluster.
        print(f"Promotion gate FAILED: f1_score < {PROMOTION_F1_THRESHOLD}")
        sys.exit(1)
    print("Promotion gate PASSED: model saved to models/model.joblib")
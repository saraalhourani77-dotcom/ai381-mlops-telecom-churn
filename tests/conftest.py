"""Shared pytest setup.

The /predict tests need a trained model. The model file is not stored in Git
(it is built by the pipeline), so we train it once before the tests start if
it is missing. This keeps the tests working the same way on a laptop and in CI.
"""
from pathlib import Path

MODEL_PATH = Path("models/model.joblib")


def pytest_sessionstart(session):
    if not MODEL_PATH.exists():
        from src.train import train_and_promote

        train_and_promote()

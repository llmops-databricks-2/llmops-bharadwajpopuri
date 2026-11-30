"""Shared test setup: no test writes MLflow data into the repository.

The agent loop opens MLflow spans on every turn. Left alone, MLflow would create `mlflow.db` and
`mlruns/` in the working directory the first time a test calls the agent, so the whole run points
at a throwaway SQLite store and tracing is switched off; the tracing tests switch it on with
`trace_store`.
"""

from collections.abc import Iterator

import mlflow
import pytest


@pytest.fixture(autouse=True, scope="session")
def _mlflow_in_tmp(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path_factory.mktemp('mlflow') / 'mlflow.db'}")
    mlflow.tracing.disable()
    yield
    mlflow.tracing.enable()
    mlflow.set_tracking_uri(previous)


@pytest.fixture(scope="module")
def trace_store() -> Iterator[str]:
    """Enable tracing against the throwaway store for the rest of a test module; yields the experiment ID.

    Module-scoped because switching tracing off again waits for the exporter (about 3 s each time).
    """
    experiment = mlflow.set_experiment("tracing-tests")
    mlflow.tracing.enable()
    try:
        yield experiment.experiment_id
    finally:
        mlflow.flush_trace_async_logging()
        mlflow.tracing.disable()

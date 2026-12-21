import os
import mlflow


def setup_mlflow() -> None:
    """
    Configures MLflow tracking and enables CrewAI auto-tracing.
    Set MLFLOW_TRACKING_URI and MLFLOW_EXPERIMENT in .env to customize.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    experiment = os.getenv("MLFLOW_EXPERIMENT", "store_locator")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    mlflow.crewai.autolog()

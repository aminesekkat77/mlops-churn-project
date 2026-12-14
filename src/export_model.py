import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import get_model_info


NAME = "churn-predictor"
ALIAS = "production"


def export_model(destination: Path):
    uri = f"models:/{NAME}@{ALIAS}"
    version = MlflowClient().get_model_version_by_alias(NAME, ALIAS)
    # Resolve the alias once so that the signature and artifact come from the same version.
    version_uri = f"models:/{NAME}/{version.version}"
    model = mlflow.sklearn.load_model(version_uri)
    signature = get_model_info(version_uri).signature

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mlflow-export-", dir=destination.parent) as temp:
        candidate = Path(temp) / "model"
        mlflow.sklearn.save_model(model, str(candidate), signature=signature)
        backup = Path(temp) / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            candidate.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise

    print(f"{uri} (version {version.version}, run {version.run_id}) -> {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exporter le modèle de production MLflow.")
    parser.add_argument("--output", type=Path, default=Path("models/production_model"))
    export_model(parser.parse_args().output)

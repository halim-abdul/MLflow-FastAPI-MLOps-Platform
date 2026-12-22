"""Register a run artifact and promote validated model versions."""
import argparse
import json

import mlflow
from mlflow import MlflowClient

from mlops.config import MODEL_NAME, tracking_uri


def register(run_id: str) -> str:
    client = MlflowClient()
    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise ValueError("Only completed runs can be registered")
    version = mlflow.register_model(
        f"runs:/{run_id}/model", MODEL_NAME, await_registration_for=120
    )
    return str(version.version)


def promote(version: str, min_accuracy: float = 0.90) -> None:
    if not 0 <= min_accuracy <= 1:
        raise ValueError("Minimum accuracy must be between zero and one")
    client = MlflowClient()
    model = client.get_model_version(MODEL_NAME, version)
    run = client.get_run(model.run_id)
    accuracy = run.data.metrics.get("accuracy")
    if run.info.status != "FINISHED" or accuracy is None or accuracy < min_accuracy:
        raise ValueError("Model did not satisfy the promotion gate")
    if model.status != "READY":
        raise ValueError("Model version is not ready")
    client.set_registered_model_alias(MODEL_NAME, "champion", version)


def main():
    mlflow.set_tracking_uri(tracking_uri())
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--run-id", required=True)
    pro = sub.add_parser("promote")
    pro.add_argument("--version", required=True)
    pro.add_argument("--min-accuracy", type=float, default=0.90)
    args = parser.parse_args()
    if args.action == "register":
        print(json.dumps({"model": MODEL_NAME, "version": register(args.run_id)}))
    else:
        promote(args.version, args.min_accuracy)
        print(json.dumps({"alias": "champion", "version": args.version}))


if __name__ == "__main__":
    main()

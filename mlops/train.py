"""Train an Iris classifier, log metrics and a model to MLflow."""
import argparse
import json

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlops.config import EXPERIMENT, SEED, tracking_uri
from mlops.data import load_split


def train(c: float = 1.0, seed: int = SEED) -> dict:
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    x_train, x_test, y_train, y_test = load_split(seed=seed)
    pipeline = make_pipeline(
        StandardScaler(), LogisticRegression(C=c, max_iter=500, random_state=seed)
    )
    with mlflow.start_run() as run:
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        }
        mlflow.log_params({"C": c, "seed": seed, "test_fraction": 0.2,
                           "algorithm": "logistic_regression"})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            pipeline, artifact_path="model",
            signature=infer_signature(x_train, pipeline.predict(x_train)),
            input_example=x_train[:3],
        )
        return {"run_id": run.info.run_id, **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.c <= 0:
        parser.error("--c must be positive")
    print(json.dumps(train(args.c, args.seed), indent=2))


if __name__ == "__main__":
    main()

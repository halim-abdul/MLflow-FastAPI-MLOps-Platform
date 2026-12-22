# MLflow + FastAPI MLOps Platform

An end-to-end educational MLOps platform for reproducible model training, experiment tracking, model registry, S3-compatible artifact storage and online inference. The example uses scikit-learn's bundled Iris dataset, logistic regression and four numeric measurements.

## Architecture

```mermaid
flowchart LR
  D[Iris dataset] --> T[Training pipeline]
  T --> M[MLflow tracking and registry]
  M --> S[(SQLite metadata)]
  M --> O[(MinIO artifacts)]
  M --> A[FastAPI model serving]
  C[Client] --> A
  A --> P[Prometheus]
```

- **Training:** deterministic stratified split, standardization, accuracy and macro F1.
- **Registry:** explicit registration and accuracy-gated promotion to the champion alias.
- **Serving:** validated single or batch requests, startup loading and Prometheus metrics.
- **Deployment:** Docker Compose, persistent local metadata and artifact volumes.

## Quick start with Docker

Requires Docker Engine and Compose v2. The commands below use the repository root.

```sh
docker compose up -d --wait mlflow
docker compose run --rm trainer
```

Copy the printed run ID, register it, then copy the returned version number.

```sh
docker compose run --rm trainer python -m mlops.registry register --run-id YOUR_RUN_ID
docker compose run --rm trainer python -m mlops.registry promote --version YOUR_VERSION
docker compose --profile serving up -d --wait
```

- Swagger UI: http://localhost:8000/docs
- MLflow tracking UI: http://localhost:5000
- MinIO console: http://localhost:9001
- Prometheus: http://localhost:9090

The default MinIO credentials are intended only for a local demonstration; override them using a local .env file (see .env.example).

## Inference example

POST http://localhost:8000/predict with JSON:

```json
{
  "instances": [
    {
      "sepal_length_cm": 5.1,
      "sepal_width_cm": 3.5,
      "petal_length_cm": 1.4,
      "petal_width_cm": 0.2
    }
  ]
}
```

Returns the predicted species and configured model URI. Send up to 128 instances in one request. Input lengths are measured in centimeters.

## Run without Docker

Python 3.11 is recommended. Create and activate a virtual environment, then install dependencies.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
mlflow server --backend-store-uri sqlite:///mlflow.db --serve-artifacts --artifacts-destination ./mlartifacts --port 5000
```

In a second terminal with the same environment activated:

```sh
python -m mlops.train
python -m mlops.registry register --run-id YOUR_RUN_ID
python -m mlops.registry promote --version YOUR_VERSION
uvicorn app.main:app --port 8000
```

## Verification and model lifecycle

```sh
python -m pytest -q
```

Tests cover deterministic data splitting, request validation, inference contracts, metrics and a local SQLite-backed training/registry lifecycle. No MinIO server is required for these tests.

Train a new model with a different regularization strength using `python -m mlops.train --c 0.5`. Register the resulting run, promote the chosen version, then restart the API to load the new alias target. To roll back, promote a previous validated version and restart again.

```sh
docker compose restart api
docker compose logs -f api
docker compose down
```

Stopping Compose preserves named volumes. Do not remove the volumes if you need your experiment history.

## Operational notes

This is a local reference implementation, not a hardened production service. Before external deployment, use authentication and TLS, a managed database, least-privilege storage credentials, immutable container image digests, monitoring alerts, request limits and independent model validation. The accuracy promotion gate is demonstrative rather than a substitute for independent evaluation. MinIO images use floating tags for convenience.

## License

MIT. See [LICENSE](LICENSE).

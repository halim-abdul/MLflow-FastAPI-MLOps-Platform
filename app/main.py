"""HTTP inference with one model load per service process."""
from contextlib import asynccontextmanager

import mlflow
import mlflow.pyfunc
import numpy as np
from fastapi import FastAPI, Request

from app.monitoring import instrument
from app.schemas import PredictionRequest, PredictionResponse
from mlops.config import CLASS_NAMES, model_uri, tracking_uri


def load_model(uri: str):
    mlflow.set_tracking_uri(tracking_uri())
    return mlflow.pyfunc.load_model(uri)


def create_app(model_loader=load_model) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.uri = model_uri()
        app.state.model = model_loader(app.state.uri)
        yield
        app.state.model = None

    app = FastAPI(title="Iris MLOps API", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        return {"status": "ready", "model_uri": request.app.state.uri}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request):
        matrix = np.asarray([row.as_vector() for row in payload.instances], dtype=np.float64)
        labels = request.app.state.model.predict(matrix)
        return PredictionResponse(
            predictions=[CLASS_NAMES[int(label)] for label in labels],
            model_uri=request.app.state.uri,
        )

    instrument(app)
    return app


app = create_app()

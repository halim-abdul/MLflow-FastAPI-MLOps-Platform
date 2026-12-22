import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app

SAMPLE = dict(sepal_length_cm=5.1, sepal_width_cm=3.5,
              petal_length_cm=1.4, petal_width_cm=0.2)


class FakeModel:
    def predict(self, batch):
        assert batch.shape[1] == 4
        return np.zeros(len(batch), dtype=int)


def test_api_health_prediction_and_metrics():
    with TestClient(create_app(lambda uri: FakeModel())) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/ready").json()["status"] == "ready"
        response = client.post("/predict", json={"instances": [SAMPLE, SAMPLE]})
        assert response.status_code == 200
        assert response.json()["predictions"] == ["setosa", "setosa"]
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "mlops_http_requests_total" in metrics.text
        assert "/predict" in metrics.text


def test_invalid_inputs():
    with TestClient(create_app(lambda uri: FakeModel())) as client:
        assert client.post("/predict", json={"instances": []}).status_code == 422
        assert client.post("/predict", json={"instances": [dict(SAMPLE, petal_length_cm=-1)]}).status_code == 422
        assert client.post("/predict", json={"instances": [dict(SAMPLE, extra=5)]}).status_code == 422

import mlflow
from mlops.train import train
from mlops.registry import register, promote
from mlops.config import MODEL_NAME


def test_local_tracking_registry_and_serving(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(uri)
    result = train()
    assert 0.9 <= result["accuracy"] <= 1
    version = register(result["run_id"])
    promote(version)
    assert mlflow.MlflowClient().get_model_version_by_alias(
        MODEL_NAME, "champion"
    ).version == version
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    from mlops.data import load_split
    _, x_test, _, y_test = load_split()
    assert (model.predict(x_test) == y_test).mean() >= 0.9

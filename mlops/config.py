"""Runtime settings shared by training, registry and serving."""
import os

FEATURE_NAMES = ("sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm")
CLASS_NAMES = ("setosa", "versicolor", "virginica")
MODEL_NAME = "iris-classifier"
EXPERIMENT = "iris-classification"
SEED = 42


def tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def model_uri() -> str:
    return os.getenv("MODEL_URI", f"models:/{MODEL_NAME}@champion")

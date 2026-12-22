from pydantic import BaseModel, ConfigDict, Field

from mlops.config import FEATURE_NAMES


class IrisFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sepal_length_cm: float = Field(gt=0, le=20, allow_inf_nan=False)
    sepal_width_cm: float = Field(gt=0, le=20, allow_inf_nan=False)
    petal_length_cm: float = Field(gt=0, le=20, allow_inf_nan=False)
    petal_width_cm: float = Field(gt=0, le=20, allow_inf_nan=False)

    def as_vector(self) -> list[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]


class PredictionRequest(BaseModel):
    instances: list[IrisFeatures] = Field(min_length=1, max_length=128)


class PredictionResponse(BaseModel):
    predictions: list[str]
    model_uri: str

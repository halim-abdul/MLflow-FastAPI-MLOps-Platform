"""Use a bundled, public benchmark; no network download is required."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from mlops.config import SEED


def load_split(test_size: float = 0.2, seed: int = SEED):
    data = load_iris()
    return train_test_split(
        data.data, data.target, test_size=test_size,
        random_state=seed, stratify=data.target,
    )

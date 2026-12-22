import numpy as np
from mlops.data import load_split


def test_stratified_reproducible_split():
    x_train, x_test, y_train, y_test = load_split()
    assert x_train.shape == (120, 4)
    assert x_test.shape == (30, 4)
    assert np.bincount(y_test).tolist() == [10, 10, 10]
    for first, second in zip((x_train, x_test, y_train, y_test), load_split()):
        np.testing.assert_array_equal(first, second)

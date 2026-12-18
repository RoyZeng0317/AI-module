import numpy as np
from stock_predict import samples


def test_next_day():
    close = np.array([10, 11, 12, 13, 14, 15, 15, 16, 14])
    x, y = samples(close)
    assert x.shape == (4, 5)
    np.testing.assert_allclose(x[0], 1 / np.arange(10, 15))
    np.testing.assert_array_equal(y, [0, 1, 0])
    assert x[-1, -1] == -2 / 16

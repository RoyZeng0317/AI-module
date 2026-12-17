import runpy
from pathlib import Path
import numpy as np


def test_folds():
    cnn = runpy.run_path(str(Path(__file__).with_name("CNN-MNIST_Classification.py")))
    labels = np.arange(333) % cnn["num_classes"]
    seen = np.zeros(len(labels), dtype=int)
    counts = []
    for train, val in cnn["stratified_folds"](labels):
        assert not np.intersect1d(train, val).size
        assert len(train) + len(val) == len(labels)
        seen[val] += 1
        counts.append(np.bincount(labels[val]))
    assert np.all(seen == 1) and np.ptp(counts, axis=0).max() <= 1

    images = np.random.default_rng(1).integers(256, size=(len(labels), 28, 28, 1), dtype=np.uint8)
    validate = cnn["cross_validate"]
    validate.__globals__["epochs"] = 1
    history, predictions = validate(images, labels, images[:1])
    assert np.isfinite(history["val_loss"]).all()
    assert np.shape(predictions) == (5, 62)


if __name__ == "__main__":
    test_folds()

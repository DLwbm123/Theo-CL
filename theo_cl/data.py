"""Load public MNIST from the Keras data mirror. Never cache task examples in a model."""
from pathlib import Path
from urllib.request import urlopen
import shutil

import numpy as np

SOURCE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
CACHE = Path("outputs/data/01.npz")


def load_images():
    if not CACHE.is_file():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".part")
        with urlopen(SOURCE, timeout=45) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp.replace(CACHE)
    with np.load(CACHE, allow_pickle=False) as data:
        X, y, T, labels = (data[key] for key in ("x_train", "y_train", "x_test", "y_test"))
    if (X.shape, y.shape, T.shape, labels.shape) != ((60000, 28, 28), (60000,), (10000, 28, 28), (10000,)):
        raise ValueError("unexpected MNIST arrays")
    return X.reshape(-1, 784), y, T.reshape(-1, 784), labels

from pathlib import Path

import numpy as np
import pandas as pd


def load_mnist_train(train_path="data/train.csv.zip", validation_size=1000):
    """Load Kaggle Digit Recognizer training data.

    Expected format:
    label, pixel0, pixel1, ..., pixel783
    """
    train_path = Path(train_path)
    if not train_path.exists():
        raise FileNotFoundError(
            f"Could not find {train_path}. Place train.csv.zip inside the data folder."
        )

    data = pd.read_csv(train_path).to_numpy()
    x = data[:, 1:].astype(np.float32) / 255.0
    y = data[:, 0].astype(np.int64)

    x_val = x[:validation_size]
    y_val = y[:validation_size]
    x_train = x[validation_size:]
    y_train = y[validation_size:]

    return x_train, y_train, x_val, y_val


def ensure_results_dir(path="results"):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

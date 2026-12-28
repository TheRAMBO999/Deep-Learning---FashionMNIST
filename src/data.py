import numpy as np
import tensorflow as tf

from config import DATA_DIR


DATASET_PATH = DATA_DIR / "fashion_mnist.npz"


def download_fashion_mnist():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )
    np.savez_compressed(
        DATASET_PATH,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    return (x_train, y_train), (x_test, y_test)


def load_fashion_mnist():
    if not DATASET_PATH.exists():
        print(f"Dataset not found at {DATASET_PATH}. Downloading...")
        return download_fashion_mnist()

    with np.load(DATASET_PATH) as dataset:
        return (
            (dataset["x_train"], dataset["y_train"]),
            (dataset["x_test"], dataset["y_test"]),
        )


if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = download_fashion_mnist()
    print(f"Saved Fashion-MNIST to {DATASET_PATH}")
    print(f"Training: {x_train.shape}, Test: {x_test.shape}")

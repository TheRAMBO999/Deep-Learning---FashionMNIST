import joblib
import numpy as np
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import MODEL_DIR
from data import load_fashion_mnist


def extract_hog(images):
    features = [
        hog(
            image,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )
        for image in images
    ]
    return np.array(features)


def main():
    (x_train, y_train), _ = load_fashion_mnist()
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=5, gamma="scale"),
    )

    print("Extracting HOG features...")
    model.fit(extract_hog(x_train), y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output = MODEL_DIR / "svm_model.pkl"
    joblib.dump(model, output)
    print(f"SVM model saved to {output}")


if __name__ == "__main__":
    main()

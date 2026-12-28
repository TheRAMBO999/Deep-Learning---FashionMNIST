import joblib
import numpy as np
import tensorflow as tf
from skimage.feature import hog

from .config import CLASS_NAMES, LATENT_DIM, MODEL_DIR

from .model_files import download_if_missing

svm_model = joblib.load(download_if_missing("svm_model.pkl"))
cnn_model = tf.keras.models.load_model(download_if_missing("cnn_model.keras"), compile=False)
decoder = tf.keras.models.load_model(download_if_missing("cvae_decoder.keras"), compile=False)


def pil_to_array(image, invert=False):
    arr = np.array(image.convert("L").resize((28, 28)))
    return 255 - arr if invert else arr


def predict_array(arr):
    features = hog(arr, orientations=9, pixels_per_cell=(4, 4),
                   cells_per_block=(2, 2), block_norm="L2-Hys")
    svm_id = int(svm_model.predict(features.reshape(1, -1))[0])
    probs = cnn_model.predict(arr.reshape(1, 28, 28, 1), verbose=0)[0]
    cnn_id = int(np.argmax(probs))
    top3 = [(CLASS_NAMES[i], float(probs[i])) for i in np.argsort(probs)[::-1][:3]]
    return {
        "svm": CLASS_NAMES[svm_id],
        "cnn": CLASS_NAMES[cnn_id],
        "confidence": float(probs[cnn_id]),
        "top3": top3,
        "agree": svm_id == cnn_id,
    }


def format_prediction(p):
    text = (f"SVM: {p['svm']}\nCNN: {p['cnn']} ({p['confidence']:.1%})\n"
            "Top 3: " + ", ".join(f"{n} {c:.1%}" for n, c in p["top3"]))
    if not p["agree"]:
        text += "\nWarning: SVM and CNN disagree, treat as uncertain."
    return text


def generate_array(class_name):
    class_id = CLASS_NAMES.index(class_name)
    noise = np.random.normal(size=(1, LATENT_DIM)).astype("float32")
    label = tf.keras.utils.to_categorical([class_id], 10).astype("float32")
    out = decoder.predict([noise, label], verbose=0)[0, :, :, 0]
    return np.clip(out * 255, 0, 255).astype("uint8")
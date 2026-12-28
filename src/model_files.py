import os

import gdown

from .config import MODEL_DIR

DRIVE_IDS = {
    "cvae_encoder.keras": "1cYzfAX9alaeANbp5F_F4GznLVqceT38s",
    "cvae_decoder.keras": "1P3eO05m2pqdBb29Xgvu7wfT1jSJFqEEg",
    "cnn_model.keras":    "1Mk3PWq9MCzXB8LgtGv00C7CJoWnV_Uva",
    "svm_model.pkl":      "1FfCKk6FgZItk1yQlP6vAjzLeAdubKCh7",
}


def download_if_missing(name):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = MODEL_DIR / name
    if not path.exists():
        gdown.download(id=DRIVE_IDS[name], output=str(path), quiet=False)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Could not download {name}")
    return path
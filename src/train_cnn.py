"""Final CNN training with the best Optuna parameters.

Run from the repo root:  python src/train_cnn.py
Requires results/optuna.db from `python src/tuning.py`.
"""
import json

import numpy as np
import optuna
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from cnn_model import build_tuned_model
from config import CLASS_NAMES, MODEL_DIR, PROJECT_ROOT, RANDOM_SEED
from data import load_fashion_mnist

STUDY_NAME = "cnn_fashion_mnist"
RESULTS_DIR = PROJECT_ROOT / "results"
STUDY_DB = RESULTS_DIR / "optuna.db"

MAX_EPOCHS = 40
PATIENCE = 10


def load_best_params():
    """Load the best completed trial from the Optuna study database."""
    if not STUDY_DB.is_file():
        raise FileNotFoundError(
            f"Optuna study database not found: {STUDY_DB}. "
            "Run `python src/tuning.py` first."
        )

    study = optuna.load_study(
        study_name=STUDY_NAME,
        storage=f"sqlite:///{STUDY_DB}",
    )
    completed_trials = study.get_trials(
        states=(optuna.trial.TrialState.COMPLETE,)
    )
    if not completed_trials:
        raise RuntimeError(
            f"No completed trials in {STUDY_DB}. "
            "Run the Optuna search and complete at least one trial first."
        )

    best_trial = study.best_trial
    params = dict(best_trial.params)

    # Map the optimizer-specific learning rate to a single "lr" key
    learning_rate = params.pop("lr_adamw", None)
    if learning_rate is None:
        learning_rate = params.pop("lr_sgd", None)
    params["lr"] = learning_rate

    required = {
        "optimizer",
        "batch_size",
        "dropout",
        "weight_decay",
        "n_blocks",
        "conv_per_block",
        "base_filters",
        "dense_units",
        "augment",
        "lr",
    }
    missing = required.difference(params)
    if missing:
        raise ValueError(
            f"The best Optuna trial is missing required values: {sorted(missing)}"
        )
    if params["lr"] is None:
        raise ValueError("The best Optuna trial has no optimizer learning rate.")
    return params, best_trial.number


def main():
    params, best_trial_number = load_best_params()

    # Fix all seeds for reproducibility
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    # Same split as in tuning.py (15% validation, stratified, same seed)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train,
        y_train,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=y_train,
    )

    model = build_tuned_model(params)
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=int(params["batch_size"]),
        callbacks=[
            # Monitor val_accuracy to match the Optuna objective
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=PATIENCE,
                restore_best_weights=True,
            )
        ],
    )

    # Validation score with the restored best weights
    _, val_acc = model.evaluate(x_val, y_val, verbose=0)

    # The test set is evaluated exactly once, after training is finished
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro"
    )
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
    )

    print(f"Using best Optuna trial: {best_trial_number}")
    print(f"CNN training stopped after {len(history.epoch)} epoch(s)")
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Test loss:           {test_loss:.4f}")
    print(f"Test accuracy:       {test_acc:.4f}")
    print(
        f"Macro precision / recall / F1: "
        f"{precision:.4f} / {recall:.4f} / {f1:.4f}"
    )
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    # Save metrics, parameters, and training history for the report and RAG docs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "trial": best_trial_number,
        "seed": RANDOM_SEED,
        "tf_version": tf.__version__,
        "params": params,
        "epochs_run": len(history.epoch),
        "val_accuracy": float(val_acc),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "per_class": report,
        "confusion_matrix": cm.tolist(),
    }
    with open(RESULTS_DIR / "cnn_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(RESULTS_DIR / "cnn_history.json", "w") as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.history.items()},
            f,
            indent=2,
        )

    # Save the final model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output = MODEL_DIR / "cnn_model.keras"
    model.save(output)
    print(f"CNN model saved to {output}")


if __name__ == "__main__":
    main()
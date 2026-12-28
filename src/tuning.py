"""Optuna hyperparameter search for the Fashion-MNIST CNN.

Run from the repo root:  python src/tuning.py
Resume after an interruption: run the same command again.
"""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import argparse
import json
from pathlib import Path

import optuna
import tensorflow as tf
from sklearn.model_selection import train_test_split

from cnn_model import build_tuned_model

tf.get_logger().setLevel("ERROR")

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def load_data():
    (X_full, y_full), _ = tf.keras.datasets.fashion_mnist.load_data()
    X_full = X_full.reshape(-1, 28, 28, 1)
    # Fixed split, identical for all trials and for the final training
    return train_test_split(
        X_full, y_full, test_size=0.15, random_state=SEED, stratify=y_full
    )


class PruningCallback(tf.keras.callbacks.Callback):
    def __init__(self, trial):
        super().__init__()
        self.trial = trial

    def on_epoch_end(self, epoch, logs=None):
        self.trial.report(logs["val_accuracy"], step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


def sample_params(trial):
    p = {
        "optimizer": trial.suggest_categorical("optimizer", ["adamw", "sgd"]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "n_blocks": trial.suggest_int("n_blocks", 2, 4),
        "conv_per_block": trial.suggest_int("conv_per_block", 1, 3),
        "base_filters": trial.suggest_categorical("base_filters", [32, 64]),
        "dense_units": trial.suggest_categorical("dense_units", [0, 128, 256]),
        "augment": trial.suggest_categorical("augment", [True, False]),
    }
    if p["optimizer"] == "adamw":
        p["lr"] = trial.suggest_float("lr_adamw", 3e-4, 1e-2, log=True)
    else:
        p["lr"] = trial.suggest_float("lr_sgd", 1e-2, 1e-1, log=True)
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--timeout-min", type=int, default=120)
    parser.add_argument(
        "--no-timeout",
        action="store_true",
        help="Run without a wall-clock timeout.",
    )
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    X_tr, X_va, y_tr, y_va = load_data()

    def objective(trial):
        p = sample_params(trial)
        tf.keras.backend.clear_session()
        model = build_tuned_model(p)
        history = model.fit(
            X_tr, y_tr,
            epochs=args.epochs,
            batch_size=p["batch_size"],
            validation_data=(X_va, y_va),
            verbose=0,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=4, restore_best_weights=True
                ),
                PruningCallback(trial),
            ],
        )
        val_acc = history.history["val_accuracy"]
        trial.set_user_attr("best_epoch", val_acc.index(max(val_acc)) + 1)
        return max(val_acc)

    study = optuna.create_study(
        study_name="cnn_fashion_mnist",
        direction="maximize",
        storage=f"sqlite:///{RESULTS / 'optuna.db'}",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    done = len([t for t in study.trials if t.state.is_finished()])
    remaining = max(args.trials - done, 0)
    if remaining:
        timeout = None if args.no_timeout else args.timeout_min * 60
        study.optimize(objective, n_trials=remaining, timeout=timeout)

    best = dict(study.best_params)
    lr = best.pop("lr_adamw", None) or best.pop("lr_sgd", None)
    best.pop("lr_sgd", None)
    best["lr"] = lr
    best["n_blocks"] = int(best["n_blocks"])
    best["best_epoch"] = study.best_trial.user_attrs["best_epoch"]
    best["val_accuracy"] = study.best_value

    with open(RESULTS / "optuna_best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    study.trials_dataframe().to_csv(RESULTS / "optuna_trials.csv", index=False)

    print("Best validation accuracy:", study.best_value)
    print("Best parameters:", best)


if __name__ == "__main__":
    main()
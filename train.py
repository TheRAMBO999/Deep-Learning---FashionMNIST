import argparse
import subprocess
import sys


TRAINERS = {
    "svm": "src/train_svm.py",
    "cnn": "src/train_cnn.py",
    "cvae": "src/train_cvae.py",
    "all": None,
}


def main():
    parser = argparse.ArgumentParser(description="Train Fashion-MNIST models.")
    parser.add_argument(
        "model",
        nargs="?",
        choices=["svm", "cnn", "cvae", "all"],
        default="all",
    )
    args = parser.parse_args()

    scripts = list(TRAINERS.values())[:-1] if args.model == "all" else [TRAINERS[args.model]]
    for script in scripts:
        subprocess.run([sys.executable, script], check=True)


if __name__ == "__main__":
    main()

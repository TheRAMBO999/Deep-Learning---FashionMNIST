# Fashion-MNIST Intelligent Multimodal Assistant

This project explores Fashion-MNIST with a HOG+SVM classifier, a CNN, a
conditional variational autoencoder (CVAE), and a local RAG assistant.

## Structure

- `notebooks/` contains the original exploratory Colab notebook.
- `src/` contains reusable data, training, RAG, and app code.
- `models/` stores trained model artifacts (generated, not committed).
- `data/` stores generated local data such as the RAG vector database.
- `runs/` is reserved for reports and training outputs.
- `train.py` provides a single entry point for model training.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Prepare the dataset

Download Fashion-MNIST once and store it locally in `data/`:

```bash
python src/data.py
```

This creates `data/fashion_mnist.npz`. The training scripts call
`load_fashion_mnist()` and reuse this file automatically; they only download it
again if it is missing.

## Train

Run the Optuna search first so the final CNN can load the selected parameters:

```bash
python src/tuning.py --trials 30 --epochs 20 --timeout-min 120
python train.py cnn
```

The final CNN training runs for up to 40 epochs and uses early stopping on
validation loss (patience 4), restoring the best validation weights.

To disable the tuning time limit while keeping the 30-trial limit, use
`python src/tuning.py --trials 30 --epochs 20 --no-timeout`.

Then train the other models as needed:

```bash
python train.py svm
python train.py cvae
# or train all three:
python train.py all
```

`python train.py all` also requires the Optuna search to have completed first.

## Tune CNN hyperparameters

Run the Optuna search from the repository root:

```bash
python src/tuning.py --trials 30 --epochs 20 --timeout-min 120
```

The study is stored in `results/optuna.db` and can resume when rerun with the
same settings. Best parameters and trial results are written to `results/`.
This script tunes parameters but does not train or save the final CNN model.

## Run the application

Start Ollama (run `ollama serve` in a separate WSL terminal if it is not already
running) and make sure `llama3.1` and `nomic-embed-text` are available:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
python -m src.app
```

The RAG assistant recursively indexes `.txt`, `.md`, and text-extractable `.pdf`
files under `knowledge_base/`. It creates or reuses a persistent index in
`data/fashion_chroma/`; restart the app after changing knowledge-base files.
PDF pages without extractable text are skipped with a warning (OCR is not
performed).

To measure a relevance cutoff before enabling it, run this benchmark with
Ollama available:

```bash
python -m src.evaluate_rag_relevance
```

Review the retrieved passages and distance ranges, then set the measured
`RAG_MAX_DISTANCE` environment variable before starting the app. With no
measured cutoff configured, retrieval is unfiltered.

In WSL, replace the placeholder with the numeric value selected from the
benchmark output:

```bash
export RAG_MAX_DISTANCE="replace-with-measured-value"
python -m src.app
```

The Gradio app requires the trained `svm_model.pkl`, `cnn_model.keras`, and
`cvae_decoder.keras` files in `models/`.

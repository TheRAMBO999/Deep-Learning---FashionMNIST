# Fashion-MNIST Intelligent Multimodal Assistant

An implementation of the **IG.3513 Advanced Deep Learning** project. The
project combines Fashion-MNIST classification, conditional image generation,
and knowledge-based question answering in one application.

## Project components

- **HOG + SVM:** traditional machine-learning baseline using histogram of
  oriented gradients features and an RBF support-vector classifier.
- **CNN:** deep-learning classifier with convolutional blocks and Optuna
  hyperparameter tuning.
- **Conditional VAE:** generates Fashion-MNIST-style images for a selected
  clothing class.
- **RAG assistant:** retrieves relevant information from local documents and
  generates answers with Ollama.
- **Gradio interface:** provides classification, generation, RAG question
  answering, and an integrated assistant.

## Results

Both supervised classifiers were evaluated on the same held-out test set of
10,000 Fashion-MNIST images.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| HOG + SVM | 91.38% | 91.36% | 91.38% | 91.36% |
| Tuned CNN | 93.48% | 93.64% | 93.48% | 93.53% |

The CNN architecture and training parameters are optimized with Optuna. The
selected run is recorded in `results/cnn_metrics.json` and
`results/optuna_best_params.json`.

## Repository structure

- `notebooks/fashion_mnist_experiments.ipynb` - interactive EDA, evaluation,
  scenarios, and complete Gradio application.
- `src/tuning.py` - Optuna hyperparameter search.
- `src/train_svm.py` - trains the HOG + SVM baseline.
- `src/train_cnn.py` - trains the final CNN with the Optuna parameters.
- `src/train_cvae.py` - trains and saves the conditional VAE.
- `src/app.py` - launches the Gradio application.
- `src/rag.py` - builds and queries the local document vector database.
- `src/model_files.py` - downloads models from Google Drive when missing.
- `models/` - trained model artifacts.
- `knowledge_base/` - source documents used by the RAG assistant.
- `results/` - training histories, tuning results, and CNN metrics.
- `data/` - local dataset cache and RAG vector database.

Model and result artifacts are generated locally and excluded from Git by
`.gitignore`.

## Setup

### Local environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Prepare the dataset

Download Fashion-MNIST and create the local cache:

```bash
python src/data.py
```

This creates `data/fashion_mnist.npz`. Training scripts reuse the cache and
download the dataset only if it is missing.

## Train the models

Run the CNN hyperparameter search first:

```bash
python src/tuning.py --trials 30 --epochs 20 --timeout-min 120
```

The Optuna study is stored in `results/optuna.db` and resumes after
interruption. The best parameters and trial summary are written to
`results/`. This command tunes the CNN but does not save the final model.

To keep the 30-trial limit while disabling the time limit:

```bash
python src/tuning.py --trials 30 --epochs 20 --no-timeout
```

Train the individual models:

```bash
python train.py svm
python train.py cnn
python train.py cvae
```

Or train all three:

```bash
python train.py all
```

`python train.py all` and `python train.py cnn` require the Optuna search to
have completed first. The final CNN trains for up to 40 epochs with early
stopping on validation loss and restores the best weights.

## Run the notebook

Open `notebooks/fashion_mnist_experiments.ipynb` in Google Colab or Jupyter.

In Colab, the notebook mounts Google Drive, downloads missing trained models,
and loads:

- `svm_model.pkl`
- `cnn_model.keras`
- `cvae_encoder.keras`
- `cvae_decoder.keras`

For the application, trained models must exist in `models/`. They can be
created by running the training scripts or downloaded automatically by
`src/model_files.py` when the configured Google Drive files are available.

## Run the application

Install and start Ollama:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
ollama serve
```

In a second terminal, start the Gradio app:

```bash
python -m src.app
```

The application requires:

- `models/svm_model.pkl`
- `models/cnn_model.keras`
- `models/cvae_encoder.keras`
- `models/cvae_decoder.keras`

## RAG knowledge base

The RAG assistant recursively indexes text-extractable `.txt`, `.md`, and
`.pdf` files under `knowledge_base/`. It stores or reuses a persistent
Chroma index in `data/fashion_chroma/`.

Restart the application after changing knowledge-base files. PDF pages without
extractable text are skipped; OCR is not performed.

To measure a retrieval relevance cutoff:

```bash
python -m src.evaluate_rag_relevance
```

Set the measured cutoff before starting the app:

```powershell
$env:RAG_MAX_DISTANCE="replace-with-measured-value"
python -m src.app
```

Without `RAG_MAX_DISTANCE`, retrieved documents are not filtered by distance.

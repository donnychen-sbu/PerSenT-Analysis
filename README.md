# PerSenT Analysis

CSE 354 - Natural Language Processing  
Stony Brook University, Fall 2026

## Authors

- Donny Chen
- Jason Li

## Overview

This project compares traditional machine learning and transformer-based models for person-targeted sentiment classification using the PerSenT dataset.

We evaluate four models:

- TF-IDF + Logistic Regression
- DistilBERT
- BERT-base
- RoBERTa-base

Our experiments investigate context length, entity-focused context, training data size, entity representation, and training seed stability.

## Requirements

- Python 3.10–3.12
- PyTorch 2.8.0
- CUDA 12.8
- Hugging Face Transformers
- Scikit-learn
- Pandas
- Matplotlib
- GNU Make
- Linux or WSL2

Additional dependencies are listed in `requirements.txt`.

## Usage

Install dependencies and verify the environment:

```bash
make setup
make smoke
```

Run all experiments:

```bash
make all
```

### Individual Commands

| Command | Description |
|---|---|
| `make data` | Download the dataset |
| `make core` | Train baseline and transformer models |
| `make select` | Select follow-up configurations |
| `make ablations` | Train follow-up experiments |
| `make freeze` | Finalize model selection |
| `make evaluate` | Evaluate models on test sets |
| `make analyze` | Generate tables and figures |
| `make status` | Check experiment progress |
| `make resume` | Resume unfinished experiments |
| `make run ID=B2` | Run a specific experiment |
| `make redo ID=B2` | Retrain a specific experiment |
| `make manual` | Summarize manual annotations |
| `make notebooks` | Launch JupyterLab |

## Source Code

The experimental pipeline was implemented separately from the original PerSenT codebase.

| File | Purpose |
|---|---|
| `run.py` | Experiment execution and management |
| `src/data.py` | Dataset loading and validation |
| `src/preprocess.py` | Input representation and tokenization |
| `src/models.py` | Model training and inference |
| `src/metrics.py` | Evaluation metrics |
| `src/plan.py` | Experiment configuration and selection |
| `src/analysis.py` | Results analysis and visualization |
| `configs/core.json` | Core experiment configurations |
| `Makefile` | Pipeline automation |
| `notebooks/` | Interactive analysis |
| `tests/` | Pipeline tests |

See `ARCHITECTURE.md` for function-level documentation.

## Results and Trained Models

Experimental results are generated in `results/`.

Trained models are saved in `artifacts/`.

Generated tables and figures are available in `results/analysis/`.

Trained model download: [Google Drive Link](https://drive.google.com/drive/folders/1tdf0-I9r1R3KxcCP0jKDMs1y9rmtDWp2?usp=sharing)

## Dataset and References

Original PerSenT repository and dataset:  
https://github.com/StonyBrookNLP/PerSenT

Bastan, M., Koupaee, M., Son, Y., Sicoli, R., & Balasubramanian, N. (2020). *Author’s Sentiment Prediction*. COLING 2020, 604–615.

https://doi.org/10.18653/v1/2020.coling-main.52

## AI Assistance

GPT-6.2 was used to assist with software implementation, experimental pipeline design, testing, and documentation.
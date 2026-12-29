# Multilingual Propaganda Detection and Neutralization

HLE Project 2026/2027 – Universitat Politècnica de Catalunya (UPC)  
Maximilian Knell & Ebba Thenander

## Project Overview

This project investigates multilingual propaganda detection,
technique classification, and LLM-based neutralization using
the DIPROMATS 2024 dataset (English and Spanish).

## Methodology

- **Task 1:** Binary propaganda detection.
- **Task 2:** Broad propaganda category classification.
- **Task 3:** Fine-grained propaganda technique classification.
- **Neutralization:** Text rewriting using Qwen3-8B with and
  without propaganda technique labels.

We compare TF-IDF with logistic regression, mmBERT-small,
mmBERT-base, and MrBERT, including ensemble strategies and
cross-lingual evaluation.

## Key Results

| Model (Task 1) | English Macro-F1 | Spanish Macro-F1 |
|---|---:|---:|
| TF-IDF + LR | 0.625 | 0.555 |
| mmBERT-small | 0.800 | 0.850 |
| mmBERT-base | 0.829 | 0.859 |
| MrBERT | 0.826 | 0.856 |
| Best Ensemble | 0.841 | 0.872 |

- Weighted BCE achieves a Task 3 Macro-F1 of 0.677.
- Multilingual training matches or slightly improves monolingual performance.
- Technique labels reduce propaganda detection rates after rewriting,
  but meaning preservation remains a challenge.

All classification results are based on validation data.

## Setup and Experiments

Install the model dependencies in a Python 3.10 environment:

```powershell
python -m pip install -r requirements-model.txt
```

- [TF-IDF Baseline](code/tfidf_baseline.ipynb)
- [mmBERT Experiments](code/mmbert_experiments.ipynb)
- [Task 1 Configuration](configs/task1.yaml)
- [MareNostrum 5 Training Instructions](cluster/README.md)

Transformer fine-tuning is implemented in `src/finetune/`.

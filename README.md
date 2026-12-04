# HLE-Propaganda-detection

## mmBERT-small experiment

From the repository root in PowerShell, install the CPU build of PyTorch
and the model dependencies into the existing Python 3.10 virtual environment.

```powershell
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
.venv\Scripts\python.exe -m pip install -r requirements-model.txt
```

Open [mmbert_experiments.ipynb](code/mmbert_experiments.ipynb) in VS Code,
select the `.venv` Python kernel, and run all cells. The first run downloads
the pinned Hugging Face checkpoint (about 580 MB). The notebook demonstrates
English and Spanish tokenization, embeddings, and masked-token prediction.

## English Task 1 baseline

[TF-IDF with logistic regression](code/tfidf_baseline.ipynb) on the English
split (7,146 training tweets and 1,262 validation tweets) achieved 62.54%
macro-F1, 78.97% macro-precision, 60.91% macro-recall, and 80.51% accuracy.
It detected 71 of 296 propaganda tweets in validation.

## English Task 1 fine-tuning

From the repository root, run one epoch of mmBERT-small fine-tuning on the
same English split used by [the TF-IDF baseline](code/tfidf_baseline.ipynb).

```powershell
.venv\Scripts\python.exe -m src.train_mmbert
```

The script writes the trained model and `validation_results.json` to
`outputs/mmbert-task1-en/`, which Git ignores. Add `--smoke-test` to check two
training steps and a small validation batch before running the full experiment.

## Fine-tuning mmBERT and MrBERT on MareNostrum 5

`src/finetune/` fine-tunes encoders (mmBERT, MrBERT) for task 1 from
[configs/task1.yaml](configs/task1.yaml).
See [cluster/README.md](cluster/README.md) for running on MareNostrum 5 at BSC.

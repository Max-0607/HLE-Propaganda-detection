# Fine-tuning mmBERT and MrBERT on MareNostrum 5 (BSC)

The jobs use the preinstalled `deepLearning` conda environment (see [launch.sh](../launch.sh)).
It has torch but not transformers, so those wheels and the models are downloaded on your own
machine, since MareNostrum 5 has no internet.

Commands marked **local** run on your own machine, from the repo root, in Git Bash.
Commands marked **server** run on the login node, in `~/HLE`.
Replace `<user>`, `<account>` and `<queue>` with your own (`bsc_project list` and `bsc_queues`
on the server show your account and queues).

## The usual round

```bash
# 1. local: send code and data (only what changed since the last sync)
BSC_USER=<user> bash cluster/sync_to_mn5.sh

# 2. server: log in and submit
ssh <user>@alogin1.bsc.es
cd ~/HLE
sbatch -A <account> -q <queue> launch.sh -m src.finetune.study --config configs/task1.yaml --set model.name=BSC-LT/MrBERT --set "data.train_languages=[en,es]"

# 3. server: follow it
squeue -u $USER                                   # PD = waiting, R = running, gone = finished
tail -f outputs/study-MrBERT-en+es/study.log      # a study; Ctrl+C stops watching, not the job
tail -f logs/<job name>_<job id>.out              # any job; errors are in the .err file

# 4. local: fetch results, then summary table and loss plots are made
BSC_USER=<user> bash cluster/fetch_results.sh
```

Write `sbatch` commands on one line: a line broken inside a word (e.g. `train_langua` + `ges`)
silently gives a wrong setting.

## Submitting jobs (server)

```bash
# Settings search for one model (~1.5 h): LR screen, dropout, loss, label smoothing, weight decay,
# epochs, then 3 seeds. Submitting it again continues where it stopped.
sbatch -A <account> -q <queue> launch.sh -m src.finetune.study --config configs/task1.yaml --set model.name=jhu-clsp/mmBERT-base --set "data.train_languages=[en,es]"

# One training run (~5 min); any config value can be changed with --set
sbatch -A <account> -q <queue> launch.sh -m src.finetune.train --config configs/task1.yaml --set model.name=BSC-LT/MrBERT --set "data.train_languages=[es]"
#   e.g. --set training.learning_rate=5e-5 --set model.dropout=0.1 --set loss.type=weighted_ce --set seed=1

# Every model x training set (2 models x en / es / en+es = 6 jobs)
bash cluster/submit_all.sh -A <account> -q <queue>
MODELS="BSC-LT/MrBERT" TRAIN_SETS="en,es" bash cluster/submit_all.sh -A <account> -q <queue>   # a subset

# Cross-lingual on 3 seeds with each study's settings: 2 models x en / es x 3 seeds = 12 jobs.
# Needs outputs/study-<model>-en+es/final_cfg.yaml; runs go to outputs/crosslingual/
bash cluster/submit_crosslingual.sh -A <account> -q <queue>

# Task 3 (7 techniques; gives task 2 and 1 too): 3 variants x 3 seeds = 9 jobs.
# One variant starts from a task 1 model: if the default is missing, the script lists the ones there are
bash cluster/submit_task3.sh -A <account> -q <queue>

# Task 3 study (weighted BCE; epochs, lr and weight strength, 3 seeds per step, ~21 runs, ~2.5 h):
sbatch -A <account> -q <queue> launch.sh -m src.finetune.study --config configs/task3.yaml
# follow it: tail -f outputs/study-task3-mmBERT-base-en+es/study.log

# Validation + test predictions with probabilities for runs from before train.py saved them
# (needed for voting; a few minutes). New runs save them themselves.
sbatch -A <account> -q <queue> launch.sh -m src.finetune.predict outputs/study-*/final_seed*

# Rewrite propaganda tweets neutrally with an LLM and test whether our models still flag them.
# Needs the LLM (see Setting up) and the final runs of the three studies.
# Try a prompt on 10 training tweets per language (read them; the flag rates mean nothing on train):
sbatch -A <account> -q <queue> launch.sh -m src.rewrite.generate --config configs/rewrite.yaml --set data.split=train data.max_samples=10
# then all validation tweets: the result
sbatch -A <account> -q <queue> launch.sh -m src.rewrite.generate --config configs/rewrite.yaml

# Quick check that the pipeline works (tiny data, 1 epoch)
sbatch -A <account> -q <queue> launch.sh -m src.finetune.train --config configs/smoke_test.yaml

scancel <job id>                                   # stop a job
```

Updating the code while jobs run is fine: a running job keeps the code it started with, a job
still waiting (PD) gets the new code. Do not start a second study for the same model while one
runs: both would write to the same folder.

## Results (local)

`bash cluster/fetch_results.sh` (see above) fetches every run's metrics, predictions and logs into
`outputs/` and `logs/`, then writes:

- `results/task1_summary.md` and `.csv`: every run, tested on its training languages and
  cross-lingually (`python -m src.finetune.summarize`)
- `results/task1_crosslingual.md`: trained on en, es or en+es, tested on both, mean ± sd over
  seeds (`python -m src.finetune.crosslingual`, runs of `submit_crosslingual.sh`)
- `results/loss_<run>.png`: training and validation loss per epoch for en+es runs
  (`python -m src.finetune.plot_losses`, add `--langs en es en+es` for all). The job id is in the
  file name and existing files are never overwritten, so older plots stay.
- `results/study_<model>-<languages>_ladder.png`: every run of a study and which steps were kept;
  `_loss.png`: loss curves of its final runs (`python -m src.finetune.plot_study`). These follow the
  study, so they are rewritten on each fetch.
- per study, `outputs/study-<model>-<languages>/ladder.md` (each step and whether it was kept)
  and `final_cfg.yaml` (the chosen settings)

- `results/task3_summary.md`: the task 3 variants compared, with and without task 1 as a gate, and F1
  per technique (`python -m src.finetune.task3_report`); figures `results/task3_*.png`
  (`python -m src.finetune.plot_task3`). The gate needs task 1 validation
  predictions: run `src.finetune.predict` once (see above).
- `results/task3_thresholds.md`: whether other decision thresholds than 0.5 help task 3, cross-validated
  within the validation set (`python -m src.finetune.task3_thresholds`).
- `results/ensemble_summary.md`: voting between the final seeds of each study, between `train.py`
  runs that differ only in seed, and between all of them; measured on the validation set
  (`python -m src.finetune.ensemble`). The vote's test predictions go to `outputs/ensemble-<group>/`.
  Use an odd number of models: with two, a majority means both must agree.

- `results/rewrite_<model>-<tag>.md`: how often our models flag the rewritten tweets, per prompt variant,
  with `_examples.md` to read the rewrites (`python -m src.rewrite.report`). `_review.csv` (full runs) is for
  rating English ones by hand: fill in `meaning_kept` and `neutral` with yes, partly or no, then run the report again.
  To share the work: `python -m src.rewrite.split_review <review.csv> <name> <name> --shared 14`.

Models (`final/`, ~1.2 GB each) are not fetched. For one:
`scp -r <user>@transfer2.bsc.es:HLE/outputs/<run>/final outputs/<run>/`

Each run folder `outputs/<run>/` holds `val_metrics.json`, `log_history.json` (metrics per
epoch), `config.yaml` and `test_predictions_<lang>.json`.

## Setting up (once, or when packages or models change)

```bash
# local
python cluster/download_models.py                 # mmBERT-small, mmBERT-base, MrBERT -> models/
bash cluster/download_packages.sh                 # transformers etc. (Linux wheels) -> packages/
BSC_USER=<user> bash cluster/sync_to_mn5.sh models packages   # + models and packages -> ~/HLE

# local: the LLM for src/rewrite (16 GB; check `bsc_quota` on the server first)
python cluster/download_models.py Qwen/Qwen3-8B
BSC_USER=<user> bash cluster/sync_to_mn5.sh models

# server
bash cluster/install_packages.sh                  # wheels -> ~/HLE/pylibs; ends by loading every tokenizer
```

`install_packages.sh` should print `OK: protobuf 7.36.x` and an `OK tokenizer` line per model.

## When something goes wrong

| Problem | Fix |
|---|---|
| `ssh: connect ... Connection timed out` | That transfer node is down: add `BSC_HOST=alogin1.bsc.es` (or `transfer1.bsc.es`) before the command. |
| `sbatch: error: Invalid --distribution specification` | A space is missing before `launch.sh` (e.g. `-q acc_traininglaunch.sh`), so sbatch reads `-m` as its own option. |
| `Cannot install regex X and regex Y` | Two versions of a wheel in `packages/`: run `download_packages.sh` again (it empties the folder first), sync `packages`, install. |
| `VersionError: ... Protobuf Gencode/Runtime` | Old protobuf in `~/HLE/pylibs`: run `install_packages.sh` again (it recreates `pylibs`). |
| `Disk quota exceeded (os error 122)` | Home is full. Server: `bsc_quota`, then `du -sh ~/HLE/* ~/HLE/outputs/* \| sort -h \| tail`. Delete leftover checkpoints (safe: metrics are in the JSON files, models in `final/`): `find ~/HLE/outputs -type d -name 'checkpoint-*' -prune -exec rm -rf {} +`. Then submit the job again; a study continues where it stopped. |
| Sync seems to miss files | `FULL=1 BSC_USER=<user> bash cluster/sync_to_mn5.sh <folders>` sends everything again. |
| Terminal stuck in `>>>` | Python: `exit()` or Ctrl+D. |
| Terminal shows only `>` | Unclosed quote: Ctrl+C. |
| `~` down the left / `-- INSERT --` | Vim: Esc, then `:q!` and Enter. |
| `:` or `(END)` at the bottom | A pager: `q`. |

Check what the server has: run this both locally and on the server (in `~/HLE`); equal sums mean
equal folders.

```bash
for d in src configs data packages models; do printf '%-9s ' $d; find $d -type f -not -path '*/__pycache__/*' -not -path '*/.cache/*' -not -name '*.ipynb' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum; done
```

## Languages

`data.train_languages` are merged into one training set; every run is evaluated on each of
`data.eval_languages` (en, es) separately, so `val_metrics.json` has `eval_en_f1_macro`,
`eval_es_f1_macro` and their mean `eval_f1_macro_mean`, which picks the best epoch.
The Spanish split (`data/*_split_es.json`) was made with the same script and settings as the
English one: `python -m src.make_validation_set --input data/original_train_es.json
--train-out data/train_split_es.json --val-out data/val_split_es.json`.

## Adding a model

`python cluster/download_models.py <org>/<name>`, sync it (`sync_to_mn5.sh models`), then use
`--set model.name=<org>/<name>` (or add it to `MODELS` in [submit_all.sh](submit_all.sh)).
`BSC-LT/MrBERT-es` is the Spanish variant.

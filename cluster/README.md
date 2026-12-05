# Fine-tuning mmBERT and MrBERT on MareNostrum 5 (BSC)

The jobs use the preinstalled `deepLearning` conda environment (see [launch.sh](../launch.sh)).
It has torch but not transformers, so those wheels and the models are downloaded on your own
machine, since MareNostrum 5 has no internet.

## Once, on your own machine (repo root, Git Bash)

```bash
python cluster/download_models.py                 # mmBERT-small, mmBERT-base, MrBERT -> models/
bash cluster/download_packages.sh                 # transformers etc. (Linux wheels) -> packages/
BSC_USER=<user> bash cluster/sync_to_mn5.sh models packages   # code + data + models + packages -> ~/HLE
```

After a code change, `BSC_USER=<user> bash cluster/sync_to_mn5.sh` copies only code and data.

## On MareNostrum 5

```bash
ssh <user>@alogin1.bsc.es
cd ~/HLE
bash cluster/install_packages.sh                        # once: transformers -> ~/HLE/pylibs
sbatch -A <account> -q <queue> launch.sh -m src.finetune.train --config configs/smoke_test.yaml
bash cluster/submit_all.sh -A <account> -q <queue>      # task 1 x mmBERT-base + MrBERT
sbatch -A <account> -q <queue> launch.sh -m src.finetune.train --config configs/task1.yaml \
    --set model.name=BSC-LT/MrBERT --set training.learning_rate=5e-5
squeue -u $USER ; tail -f logs/<job>.out
```

Each run writes to `outputs/task1-<model>-seed<seed>-<jobid>/`: `val_metrics.json`, `config.yaml`,
`test_predictions.json` and the model in `final/`. Fetch them with
`scp -r <user>@transfer1.bsc.es:HLE/outputs .`

## Adding a model

`python cluster/download_models.py <org>/<name>`, sync again, then use
`--set model.name=<org>/<name>` (or add it to `MODELS` in [submit_all.sh](submit_all.sh)).
`BSC-LT/MrBERT-es` is the Spanish variant.

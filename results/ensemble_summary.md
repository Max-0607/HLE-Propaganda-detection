# Ensembles: voting between trained models

Macro-F1 on the validation sets. *Single models* is the mean ± std (and the best) of the
models alone; *soft vote* averages their probabilities of propaganda, *majority* counts their
yes/no answers. The soft-vote test predictions are in `outputs/ensemble-<group>/`.

| group | models | lang | single models | best single | soft vote | majority |
|---|---:|---|---:|---:|---:|---:|
| mmBERT-base-en+es | 3 | en | 0.829 ± 0.001 | 0.830 | 0.827 | 0.830 |
| mmBERT-base-en+es | 3 | es | 0.859 ± 0.008 | 0.870 | 0.868 | 0.864 |
| MrBERT-en+es | 3 | en | 0.826 ± 0.006 | 0.833 | 0.825 | 0.828 |
| MrBERT-en+es | 3 | es | 0.856 ± 0.005 | 0.860 | 0.870 | 0.870 |
| all-models | 6 | en | 0.827 ± 0.004 | 0.833 | 0.835 | 0.841 |
| all-models | 6 | es | 0.857 ± 0.007 | 0.870 | 0.872 | 0.868 |

# Task 3 results: propaganda techniques

Macro-F1 on the validation sets, en and es pooled unless the column says otherwise. Task 2 and
task 1 are derived from the same task 3 predictions. Best task 3 score first.

| variant | seeds | task 3 | task 3 en | task 3 es | task 2 | task 1 |
|---|---:|---:|---:|---:|---:|---:|
| mmBERT-base, en+es, weighted_bce | 3 | 0.677 ± 0.012 | 0.692 ± 0.015 | 0.659 ± 0.006 | 0.664 ± 0.005 | 0.839 ± 0.008 |
| mmBERT-base, en+es, bce | 3 | 0.655 ± 0.012 | 0.660 ± 0.004 | 0.646 ± 0.043 | 0.634 ± 0.008 | 0.825 ± 0.002 |
| mmBERT-base, en+es, weighted_bce + task 1 gate | 3 | 0.651 ± 0.005 | 0.660 ± 0.004 | 0.653 ± 0.010 | 0.656 ± 0.006 | 0.843 ± 0.000 |
| mmBERT-base, en+es, bce, from task 1 | 3 | 0.650 ± 0.009 | 0.664 ± 0.003 | 0.625 ± 0.027 | 0.655 ± 0.006 | 0.840 ± 0.003 |
| mmBERT-base, en+es, bce + task 1 gate | 3 | 0.635 ± 0.017 | 0.645 ± 0.009 | 0.620 ± 0.051 | 0.645 ± 0.006 | 0.843 ± 0.000 |
| mmBERT-base, en+es, bce, from task 1 + task 1 gate | 3 | 0.620 ± 0.017 | 0.644 ± 0.010 | 0.572 ± 0.038 | 0.655 ± 0.002 | 0.843 ± 0.000 |

Gate: mean task 1 probability of outputs/study-mmBERT-base-en+es/final_seed0, outputs/study-mmBERT-base-en+es/final_seed1, outputs/study-mmBERT-base-en+es/final_seed2.

## F1 per technique

Mean over seeds. *n* = validation tweets with the technique: below ~20, one tweet more or less
moves the F1 by several points.

| technique | n | mmBERT-base, en+es, weighted_bce | mmBERT-base, en+es, bce | mmBERT-base, en+es, weighted_bce + task 1 gate | mmBERT-base, en+es, bce, from task 1 | mmBERT-base, en+es, bce + task 1 gate | mmBERT-base, en+es, bce, from task 1 + task 1 gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 loaded language | 211 | 0.673 | 0.643 | 0.649 | 0.685 | 0.641 | 0.662 |
| 2 discrediting the opponent - undiplomatic assertiveness/whataboutism | 197 | 0.720 | 0.701 | 0.727 | 0.702 | 0.721 | 0.715 |
| 1 appeal to commonality - flag waving | 96 | 0.517 | 0.453 | 0.514 | 0.461 | 0.471 | 0.482 |
| 2 discrediting the opponent - name calling | 54 | 0.707 | 0.666 | 0.704 | 0.739 | 0.648 | 0.727 |
| 1 appeal to commonality - ad populum | 16 | 0.711 | 0.752 | 0.668 | 0.747 | 0.760 | 0.654 |
| 2 discrediting the opponent - fear appeals (destructive) | 12 | 0.723 | 0.709 | 0.679 | 0.612 | 0.619 | 0.510 |
| 2 discrediting the opponent - doubt | 10 | 0.688 | 0.658 | 0.619 | 0.604 | 0.587 | 0.593 |

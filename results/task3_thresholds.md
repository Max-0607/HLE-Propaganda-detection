# Task 3: decision thresholds

Macro-F1 on the validation sets (en and es pooled), mean ± std over seeds. *CV*: thresholds
chosen on other tweets than the ones scored (5-fold cross-validation within the validation set,
20 random splits), so these are honest. The last column chooses and scores on the same tweets
and is too optimistic: do not report it as a result.

## Task 3

| variant | 0.5 | global (CV) | per technique (CV) | per technique, tuned on all of val |
|---|---:|---:|---:|---:|
| mmBERT-base, en+es, weighted_bce | 0.677 ± 0.012 | 0.669 ± 0.010 | 0.671 ± 0.014 | 0.706 ± 0.006 |
| mmBERT-base, en+es, bce, from task 1 | 0.650 ± 0.009 | 0.647 ± 0.005 | 0.663 ± 0.013 | 0.683 ± 0.006 |
| mmBERT-base, en+es, bce | 0.655 ± 0.012 | 0.648 ± 0.014 | 0.660 ± 0.003 | 0.690 ± 0.005 |

## Task 2

| variant | 0.5 | global (CV) | per technique (CV) | per technique, tuned on all of val |
|---|---:|---:|---:|---:|
| mmBERT-base, en+es, weighted_bce | 0.664 ± 0.005 | 0.653 ± 0.008 | 0.656 ± 0.007 | 0.674 ± 0.001 |
| mmBERT-base, en+es, bce, from task 1 | 0.655 ± 0.006 | 0.653 ± 0.005 | 0.663 ± 0.010 | 0.675 ± 0.005 |
| mmBERT-base, en+es, bce | 0.634 ± 0.008 | 0.637 ± 0.006 | 0.650 ± 0.002 | 0.663 ± 0.004 |

## Task 1

| variant | 0.5 | global (CV) | per technique (CV) | per technique, tuned on all of val |
|---|---:|---:|---:|---:|
| mmBERT-base, en+es, weighted_bce | 0.839 ± 0.008 | 0.835 ± 0.007 | 0.837 ± 0.003 | 0.843 ± 0.005 |
| mmBERT-base, en+es, bce, from task 1 | 0.840 ± 0.003 | 0.839 ± 0.002 | 0.845 ± 0.004 | 0.849 ± 0.002 |
| mmBERT-base, en+es, bce | 0.825 ± 0.002 | 0.828 ± 0.003 | 0.837 ± 0.005 | 0.841 ± 0.007 |

## Per technique: mmBERT-base, en+es, weighted_bce

F1 with 0.5 and with cross-validated thresholds per technique; the threshold is the one chosen on
the whole validation set (mean over seeds), which `task3_thresholds.json` keeps for the test set.

| technique | F1 at 0.5 | F1, per technique (CV) | threshold |
|---|---:|---:|---:|
| 1 appeal to commonality - ad populum | 0.711 ± 0.046 | 0.686 ± 0.030 | 0.77 |
| 1 appeal to commonality - flag waving | 0.517 ± 0.016 | 0.508 ± 0.010 | 0.33 |
| 2 discrediting the opponent - doubt | 0.688 ± 0.038 | 0.703 ± 0.040 | 0.78 |
| 2 discrediting the opponent - fear appeals (destructive) | 0.723 ± 0.024 | 0.738 ± 0.056 | 0.83 |
| 2 discrediting the opponent - name calling | 0.707 ± 0.026 | 0.690 ± 0.020 | 0.20 |
| 2 discrediting the opponent - undiplomatic assertiveness/whataboutism | 0.720 ± 0.010 | 0.709 ± 0.006 | 0.52 |
| 3 loaded language | 0.673 ± 0.008 | 0.665 ± 0.015 | 0.60 |

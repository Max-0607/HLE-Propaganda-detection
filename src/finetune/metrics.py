import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.finetune.data import TASK2_LABELS, TASK3_LABELS, to_task2


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "precision_macro": precision_score(labels, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, preds, average="macro", zero_division=0),
        "f1_propaganda": f1_score(labels, preds, pos_label=1, zero_division=0),
        "f1_not_propaganda": f1_score(labels, preds, pos_label=0, zero_division=0),
    }


def compute_metrics_task3(eval_pred):
    """Multi-label: a technique is predicted when its probability is >= 0.5 (logit >= 0).

    f1_macro = mean F1 over the 7 techniques. The other two scores come from the same predictions,
    merged upwards: f1_macro_task2 (3 categories) and f1_propaganda (any technique, as in task 1).
    """
    logits, labels = eval_pred
    preds, labels = logits >= 0, labels > 0.5
    columns = [[i for i, name in enumerate(TASK3_LABELS) if to_task2(name) == parent] for parent in TASK2_LABELS]
    merge = lambda m: np.stack([m[:, c].any(axis=1) for c in columns], axis=1)
    return {
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "f1_micro": f1_score(labels, preds, average="micro", zero_division=0),
        "f1_macro_task2": f1_score(merge(labels), merge(preds), average="macro", zero_division=0),
        "f1_propaganda": f1_score(labels.any(axis=1), preds.any(axis=1), zero_division=0),
    }

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def binary_classification_metrics(expected, predicted):
    """Return accuracy and metrics averaged equally over both Task 1 labels."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, labels=[False, True], average="macro", zero_division=0
    )
    return {
        "Macro-F1": f1,
        "Macro-Precision": precision,
        "Macro-Recall": recall,
        "Accuracy": accuracy_score(expected, predicted),
    }

"""Training loss, chosen with the `loss` section of the config.

    loss:
      type: ce              # ce | weighted_ce | focal
      class_weights: auto   # weighted_ce (default auto), focal (default none):
                            #   auto = inverse class frequency in the training set, or e.g. [1.0, 3.0]
      gamma: 2.0            # focal only: how much easy, confident examples are down-weighted

ce is what the model computed before (plain cross-entropy). training.label_smoothing_factor applies
to all three. The training set is ~22% propaganda, so weighted_ce and focal give the propaganda
class more weight. Validation loss is always plain cross-entropy (see train.py), so it stays
comparable between losses.
"""
import torch
import torch.nn.functional as F

LOSS_TYPES = ("ce", "weighted_ce", "focal")


def class_weights(spec, train_labels, num_labels):
    """None, "auto" (inverse frequency, mean weight 1) or an explicit list."""
    if spec in (None, "none"):
        return None
    if spec == "auto":
        counts = torch.bincount(torch.tensor(train_labels), minlength=num_labels).float()
        return counts.sum() / (num_labels * counts)
    if len(spec) != num_labels:
        raise ValueError(f"loss.class_weights needs {num_labels} values, got {spec}")
    return torch.tensor(spec, dtype=torch.float)


def make_loss_fn(loss_cfg, train_labels, num_labels, label_smoothing=0.0):
    """Returns (loss_fn(logits, labels) -> mean loss, description for the log)."""
    loss_cfg = loss_cfg or {}
    kind = loss_cfg.get("type", "ce")
    if kind not in LOSS_TYPES:
        raise ValueError(f"loss.type must be one of {LOSS_TYPES}, got {kind!r}")
    default_weights = "auto" if kind == "weighted_ce" else None
    weights = None if kind == "ce" else class_weights(loss_cfg.get("class_weights", default_weights), train_labels, num_labels)
    gamma = float(loss_cfg.get("gamma", 2.0))

    def loss_fn(logits, labels):
        logits = logits.float()  # bf16 autocast: compute the loss in float32
        w = weights.to(logits.device) if weights is not None else None
        if kind != "focal":
            return F.cross_entropy(logits, labels, weight=w, label_smoothing=label_smoothing)
        # Focal loss: cross-entropy scaled by (1 - p_true)^gamma, so confident correct
        # predictions count little and hard examples count most
        ce = F.cross_entropy(logits, labels, weight=w, label_smoothing=label_smoothing, reduction="none")
        p_true = logits.softmax(-1).gather(1, labels[:, None]).squeeze(1)
        loss = (1 - p_true) ** gamma * ce
        # Same normalisation as weighted cross-entropy: divide by the summed weights
        return loss.sum() / (w[labels].sum() if w is not None else len(labels))

    desc = kind
    if weights is not None:
        desc += f", class weights {[round(x, 3) for x in weights.tolist()]}"
    if kind == "focal":
        desc += f", gamma {gamma}"
    if label_smoothing:
        desc += f", label smoothing {label_smoothing}"
    return loss_fn, desc

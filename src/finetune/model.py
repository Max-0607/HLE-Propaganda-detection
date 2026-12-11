"""Load an encoder (mmBERT, MrBERT, ...) with a new classification head on top.

Both mmBERT and MrBERT use the ModernBERT architecture, so the same code loads both.

MareNostrum 5 has no internet access, so models are downloaded with cluster/download_models.py
into models/ in the repo root. A config keeps the Hugging Face id (e.g. jhu-clsp/mmBERT-base)
and the local copy models/jhu-clsp/mmBERT-base is used when it exists.
"""
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.finetune.data import LABEL_NAMES

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def resolve_model_path(name):
    """Return the local copy in models/ if there is one, otherwise the Hub id."""
    local = MODELS_DIR / name
    return str(local) if local.is_dir() else name


def load_tokenizer(model_name):
    return AutoTokenizer.from_pretrained(resolve_model_path(model_name))


def load_model(model_name, attn_implementation="sdpa", dropout=None):
    """dropout: one rate for every dropout layer of ModernBERT (embedding, attention, MLP and
    classifier head). mmBERT and MrBERT ship with 0.0 everywhere; None keeps that."""
    path = resolve_model_path(model_name)
    print(f"Loading model from {path}" + (f" (dropout {dropout})" if dropout is not None else ""))
    extra = {}
    if dropout is not None:
        extra = {k: dropout for k in ("embedding_dropout", "attention_dropout", "mlp_dropout", "classifier_dropout")}
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=len(LABEL_NAMES),
        id2label=dict(enumerate(LABEL_NAMES)),
        label2id={name: i for i, name in enumerate(LABEL_NAMES)},
        attn_implementation=attn_implementation,
        **extra,
    )
    # Weights stay in float32 (some transformers versions load in bf16); training.bf16 uses autocast
    model.float()
    # ModernBERT returns the mean loss per batch, so Trainer must scale it for gradient accumulation
    model.accepts_loss_kwargs = False
    return model

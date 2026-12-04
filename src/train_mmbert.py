import argparse
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.data_io import load_json_file
from src.evaluation import binary_classification_metrics

MODEL_ID = "jhu-clsp/mmBERT-small"
MODEL_REVISION = "ffaae3d46e9b171c3a001dfd4252b71d62a18c78"
ROOT = Path(__file__).resolve().parents[1]
LABELS = {0: "non-propaganda", 1: "propaganda"}


def tokenize_tweets(tweets, tokenizer, max_length):
    dataset = Dataset.from_dict({
        "text": [tweet["text"] for tweet in tweets],
        "labels": [int(tweet["label_task1"]) for tweet in tweets],
    })
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )


def compute_metrics(prediction):
    predicted = np.argmax(prediction.predictions, axis=-1)
    return binary_classification_metrics(prediction.label_ids, predicted)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune mmBERT-small for English DIPROMATS Task 1.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "mmbert-task1-en")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--optimizer", choices=("adamw_torch", "adamw_torch_fused"), default="adamw_torch")
    parser.add_argument("--smoke-test", action="store_true", help="Run two optimizer steps and a small validation batch.")
    args = parser.parse_args()

    seed = 42
    set_seed(seed)
    train_tweets = load_json_file(ROOT / "data" / "train_split_en.json")
    validation_tweets = load_json_file(ROOT / "data" / "val_split_en.json")
    for field in ("tweet_id", "text"):
        if {tweet[field] for tweet in train_tweets} & {tweet[field] for tweet in validation_tweets}:
            raise ValueError(f"Training and validation data overlap on {field}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        attn_implementation="eager",
        num_labels=len(LABELS),
        id2label=LABELS,
        label2id={name: label for label, name in LABELS.items()},
    )
    # ModernBERT returns a mean loss per batch. Let Trainer scale it for accumulation.
    model.accepts_loss_kwargs = False
    train = tokenize_tweets(train_tweets, tokenizer, args.max_length)
    validation = tokenize_tweets(validation_tweets, tokenizer, args.max_length)
    if args.smoke_test:
        smoke_train_size = 2 * args.batch_size * args.gradient_accumulation
        train = train.shuffle(seed=seed).select(range(min(smoke_train_size, len(train))))
        validation = validation.shuffle(seed=seed).select(range(min(args.batch_size, len(validation))))

    output_dir = args.output_dir / "smoke-test" if args.smoke_test else args.output_dir
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=2e-5,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        optim=args.optimizer,
        max_steps=2 if args.smoke_test else -1,
        seed=seed,
        report_to="none",
        logging_steps=1 if args.smoke_test else 10,
        logging_first_step=True,
        disable_tqdm=True,
        save_strategy="no",
        dataloader_pin_memory=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    if not args.smoke_test:
        trainer.save_model()
    trainer.log_metrics("validation", metrics)
    trainer.save_metrics("validation", metrics)


if __name__ == "__main__":
    main()

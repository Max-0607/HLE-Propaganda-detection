# 002: Fine-tuning setup

Date: 2026-12-01 | Status: proposed

## Question
How do we fine-tune an LLM for task 1 (binary) and task 2 (multi-label, 3 classes)
on the cluster? The choice of model, formulation and fine-tuning method decides both
the results and how much GPU time we need.

## Options considered
1. Decoder LLM (e.g. Qwen/Llama) + classification head + LoRA (`AutoModelForSequenceClassification`)
2. Decoder LLM, generative instruction-tuning (the model writes the label as text)
3. Encoder model (e.g. XLM-R / DeBERTa) with full fine-tuning, as a baseline
4. QLoRA (4-bit) variant of option 1, if GPU memory runs out

## Evidence
TODO: references (LoRA, QLoRA, DIPROMATS 2024 overview, the best systems in the shared task).

## Decision
Proposal: start with option 1, because it gives one forward pass per tweet,
directly comparable logits/probabilities, and simple metrics. Option 3 as a cheap baseline.
The model is not yet chosen (placeholder in `configs/task1_lora.yaml`).

## Consequences and limitations
- The classification head is trained from scratch, so the model's zero-shot ability is not used directly.
- Task 2 uses a fixed threshold of 0.5 per class; it may need tuning on the validation set.
- Hyperparameters are not tuned yet; the defaults come from common LoRA practice.

#!/usr/bin/env python3
"""
OwnAI milestone 1: train the first adapter (state -> behavior).

Trains a small LoRA adapter on memory/feel_train.jsonl: each example is a question
plus the raw <state> block, and the reply that would have served the model well
(answer / clarify / research). The model learns to let the state shape its reply.

Learning is deliberately gentle (the "clamp" idea): a low learning rate, clipped
updates, and only 2 passes over the data. The base model is untouched; the
adapter is a separate small file that can be switched on, off, or thrown away.

The prompt is built EXACTLY the way the model sees it at chat time (same system
prompt, same template, thinking off), and the loss is computed only on the reply.

Needs the GPU to itself: stop the model server first (Ctrl+C in its window).
Run in the training environment (~/envs/train), not the project one.

Usage:
    python train_feel.py                    # saves adapters/feel_v1
    python train_feel.py --name feel_v2 --epochs 3 --lr 5e-5
    python train_feel.py --name feel_v3 --lr 5e-5 --data feel chat   # quiz + chat format
"""
import argparse
import json
from pathlib import Path

from unsloth import FastLanguageModel  # import unsloth first, so it can patch the libraries below

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3.5-4B"
HERE = Path(__file__).resolve().parent
MEMORY_DIR = HERE / "memory"


def load(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def to_prompt_completion(rows, tokenizer):
    """Prompt = system + user turn, templated exactly as at chat time with thinking off.
    Completion = the assistant reply. The loss is computed on the completion only."""
    out = []
    for r in rows:
        msgs = r["messages"]
        prompt = tokenizer.apply_chat_template(
            msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        out.append({"prompt": prompt, "completion": msgs[2]["content"]})
    return Dataset.from_list(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="feel_v1")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--data", nargs="+", default=["feel"],
                    help="datasets to train on: feel (quiz format), chat (chat format), or both")
    args = ap.parse_args()
    out_dir = HERE / "adapters" / args.name

    print(f"Loading {MODEL} (16-bit)...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=2048,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    train_rows, eval_rows = [], []
    for d in args.data:
        train_rows += load(MEMORY_DIR / f"{d}_train.jsonl")
        eval_rows += load(MEMORY_DIR / f"{d}_eval.jsonl")
    import random
    random.Random(7).shuffle(train_rows)
    train_ds = to_prompt_completion(train_rows, tokenizer)
    eval_ds = to_prompt_completion(eval_rows, tokenizer)
    kinds = {}
    for r in train_rows:
        kinds[r["meta"]["kind"]] = kinds.get(r["meta"]["kind"], 0) + 1
    print(f"Training examples: {len(train_ds)} {kinds} | eval: {len(eval_ds)}")
    print("\n--- one training example, as the model sees it ---")
    print(train_ds[0]["prompt"] + "[REPLY START]" + train_ds[0]["completion"] + "[REPLY END]")
    print("--- end of example ---\n")

    config = SFTConfig(
        output_dir=str(HERE / "outputs" / args.name),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,      # 8 examples per update: conflicting nudges average out
        learning_rate=args.lr,              # gentle
        max_grad_norm=1.0,                  # the clamp: no single update can be too big
        lr_scheduler_type="cosine",
        warmup_steps=5,
        weight_decay=0.01,
        optim="adamw_8bit",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        bf16=True,
        seed=3407,
        max_length=2048,
        completion_only_loss=True,          # learn the reply, not the question
        report_to="none",
        dataset_num_proc=1,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=config,
    )

    # Sanity check: the reply part must end with the end-of-turn token, or the model won't learn to stop.
    sample = trainer.train_dataset[0]
    tail = tokenizer.decode(sample["input_ids"][-12:])
    print(f"End of first tokenized example: {tail!r}\n")

    trainer.train()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"\nAdapter saved to {out_dir}")
    print("Next: restart the server with this adapter, then run:")
    print(f"    python evaluate_feel.py --label after --model {args.name.split('_')[0]}")


if __name__ == "__main__":
    main()

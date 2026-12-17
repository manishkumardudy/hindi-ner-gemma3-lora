"""LoRA fine-tuning in float32 (T4 has no bf16; Gemma 3 is unstable in fp16)."""
import argparse, json, os, time
import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          set_seed)
from transformers.trainer_utils import get_last_checkpoint
from common import *


def encode(tok, row, end_id, max_len):
    prompt = tok.apply_chat_template(messages(row["sentence"]), tokenize=False,
                                     add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(row["output"], add_special_tokens=False)["input_ids"] + [end_id]
    if len(p) + len(t) > max_len:
        return None  # truncating would cut the JSON, so skip the row
    return {"input_ids": p + t, "labels": [-100] * len(p) + t}  # loss on the answer only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--train_file", default="data/train.jsonl")
    ap.add_argument("--val_file", default="data/val.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=768)
    a = ap.parse_args()
    set_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    end_id = tok.convert_tokens_to_ids("<end_of_turn>") if "gemma" in a.model else tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def load(path):
        rows = read_jsonl(path)
        out = [x for x in (encode(tok, r, end_id, a.max_len) for r in rows) if x]
        print(f"{path}: {len(out)} used, {len(rows) - len(out)} skipped (too long)")
        return out

    def collate(batch):
        n = max(len(x["input_ids"]) for x in batch)
        fill = lambda k, v: torch.tensor([x[k] + [v] * (n - len(x[k])) for x in batch])
        ids = fill("input_ids", pad)
        mask = torch.tensor([[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"]))
                             for x in batch])
        return {"input_ids": ids, "attention_mask": mask, "labels": fill("labels", -100)}

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32,
                                                 attn_implementation="eager")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out, seed=a.seed, data_seed=a.seed, num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.01,
        eval_strategy="steps", eval_steps=250, save_steps=250, save_total_limit=2,
        logging_steps=50, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, fp16=False, bf16=False, report_to="none",
        remove_unused_columns=False, label_names=["labels"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        gradient_accumulation_steps=8,
        prediction_loss_only=True)
    trainer = Trainer(model=model, args=args, train_dataset=load(a.train_file),
                      eval_dataset=load(a.val_file), data_collator=collate)
    start = time.time()
    resume = get_last_checkpoint(a.out) if os.path.isdir(a.out) else None
    trainer.train(resume_from_checkpoint=resume)
    hours = (time.time() - start) / 3600

    model.save_pretrained(f"{a.out}/adapter")
    tok.save_pretrained(f"{a.out}/adapter")
    with open(f"{a.out}/run_log.json", "w") as f:
        json.dump({"config": vars(a), "gpu": torch.cuda.get_device_name(0),
                   "gpu_hours_this_session": hours, "resumed_from": resume,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "best_eval_loss": trainer.state.best_metric,
                   "history": trainer.state.log_history}, f, indent=2)


if __name__ == "__main__":
    main()

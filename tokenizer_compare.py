"""Tokens per Hindi word on validation sentences, for the model choice (Gemma needs HF login)."""
from transformers import AutoTokenizer
from common import read_jsonl

CANDIDATES = ["google/gemma-3-1b-it", "Qwen/Qwen2.5-1.5B-Instruct",
              "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
sents = [r["sentence"] for r in read_jsonl("data/val.jsonl")]
words = sum(len(s.split()) for s in sents)
for name in CANDIDATES:
    tok = AutoTokenizer.from_pretrained(name)
    n = sum(len(tok(s, add_special_tokens=False)["input_ids"]) for s in sents)
    print(f"{name}: {n / len(sents):.1f} tokens/sentence, {n / words:.2f} tokens/word")

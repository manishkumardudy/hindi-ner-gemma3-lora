"""Greedy decoding on test. Without --adapter this is the few-shot base-model baseline."""
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--adapter")
    ap.add_argument("--zero_shot", action="store_true", help="zero-shot prompt for the base model")
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=384)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.cuda().eval()
    stop = [tok.eos_token_id]
    if "gemma" in a.model:
        stop.append(tok.convert_tokens_to_ids("<end_of_turn>"))

    rows = read_jsonl(a.data)
    few = not a.adapter and not a.zero_shot
    prompts = [tok.apply_chat_template(messages(r["sentence"], few), tokenize=False,
                                       add_generation_prompt=True) for r in rows]
    outputs, start = [], time.time()
    for i in range(0, len(rows), a.batch):
        enc = tok(prompts[i:i + a.batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 eos_token_id=stop, pad_token_id=tok.pad_token_id)
        outputs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    seconds = time.time() - start
    outputs = [o if r["sentence"].strip() else '{"entities": []}'
               for r, o in zip(rows, outputs)]

    # Submission file: required JSON only (invalid output -> empty list). Raw text kept separately.
    write_jsonl(a.out, [{"entities": parse_output(o)[0]} for o in outputs])
    write_jsonl(a.out.replace(".jsonl", ".raw.jsonl"), [{"raw": o} for o in outputs])
    cost = {"sentences": len(rows), "seconds": seconds, "gpu": torch.cuda.get_device_name(0),
            "batch": a.batch,
            "avg_tokens_per_sentence": sum(len(tok(r["sentence"], add_special_tokens=False)
                                               ["input_ids"]) for r in rows) / len(rows)}
    with open(a.out.replace(".jsonl", ".cost.json"), "w") as f:
        json.dump(cost, f, indent=2)
    print(cost)


if __name__ == "__main__":
    main()

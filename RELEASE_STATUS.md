# Release status and final submission gates

## Published and verified from upload logs

- [x] Public GitHub source repository created and pushed: https://github.com/manishkumardudy/hindi-ner-gemma3-lora
- [x] GitHub README updated with results, report links, AI-tools disclosure, and Hugging Face links.
- [x] Public Hugging Face model repository created; 14/14 files uploaded: https://huggingface.co/manishkumardudy/gemma3-1b-hindi-ner-lora
- [x] Public Hugging Face dataset repository created; 5/5 upload items committed: https://huggingface.co/datasets/manishkumardudy/naamapadam-hindi-ner-cleaned
- [x] Source scripts for preparation, training, inference, evaluation, and tokenizer comparison included in GitHub.
- [x] Strict scorer and evaluation outputs included.
- [x] Top-level `predictions.jsonl` included (867 rows; strict JSON and PER/ORG/LOC schema validator passed).
- [x] Base, cleaned fine-tuned, and unfiltered ablation predictions and run logs included.
- [x] Research report (DOCX and PDF) includes the author-confirmed 30-error review counts.
- [x] AI-tools disclosure covers ChatGPT, Claude, and Gemini.
- [x] No held-out `data/test.jsonl` or test gold labels included in the public GitHub package or HF dataset release.
- [x] No API keys or access tokens detected in the staged text/code scan.
- [x] Dataset redistribution confirmation reported by the project author; processed release published with a conservative CC BY-NC 4.0 declaration and source-metadata discrepancy documented.
- [x] Gemma adapter release includes the model card, terms copy, required NOTICE, and modified-files notice.

## Remaining polish

- [ ] Add the direct public resume URL to the GitHub README when available.
- [ ] Open both Hugging Face repository pages in a signed-out/incognito browser to confirm public visibility and inspect the rendered model/dataset cards.
- [ ] Retain the original maintainer confirmation with project records.

## Public package safety rules

Do not add `data/test.jsonl`, held-out test labels, raw upstream archives, credentials, `.env` files, private keys, or model weights to the GitHub source repository. Keep the Gemma adapter in its separate Hugging Face model repository and preserve the Gemma distribution notices.

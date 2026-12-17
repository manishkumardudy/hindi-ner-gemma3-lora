# Reproduction guide

These commands reflect the accepted artifacts and the actual script arguments in this repository. Run from the repository root.

## 1. Environment

Python 3.10+ is recommended. Install dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The base model is gated on Hugging Face. Sign in to Hugging Face in a browser, open `https://huggingface.co/google/gemma-3-1b-it`, review/accept the applicable Gemma access terms, then authenticate locally:

```bash
hf auth login
```

Never paste your access token into source files, notebooks, screenshots, or this chat.

## 2. Prepare local data

```bash
python prepare_data.py --seed 42 --n_train 12000 --n_val 1000 --pool 300000 --neg_frac 0.25
```

The script downloads the upstream Hindi archive, audits it, writes local `data/train.jsonl`, `data/train_unfiltered.jsonl`, `data/val.jsonl`, `data/test.jsonl`, and `data/data_report.json`. Inspect the report before any training. The repository intentionally does not commit the assignment test labels.

**Publication caveat:** do not upload the processed text dataset publicly until the conflicting CC0 vs CC BY-NC declarations from the upstream repository have been clarified. Details are in `DATA_LICENSE_REVIEW.md`.

## 3. Tokenizer comparison

```bash
python tokenizer_compare.py
```

Run this after data preparation. The reported comparison was made on 1,000 Hindi validation sentences.

## 4. Baseline prediction and evaluation

```bash
python predict.py --data data/test.jsonl --batch 1 --out preds/base.jsonl
```

This default run uses the hand-written three-example few-shot prompt. The script also writes `preds/base.raw.jsonl` and a cost JSON file. Evaluate after the fine-tuned predictions exist (step 6).

## 5. Fine-tune the cleaned sample

```bash
python train.py --seed 42 --epochs 2 --batch 1 --max_len 384 --lr 2e-4 --r 16 --train_file data/train.jsonl --val_file data/val.jsonl --out runs/s42_safe
```

The accepted run used FP32, gradient checkpointing, gradient accumulation 8, cosine scheduling, 5% warmup, and weight decay 0.01. The script's defaults/configuration and `runs/s42_safe/run_log.json` document the run. For an exact reproduction, use the same compatible package versions and model revision where possible.

## 6. Fine-tuned prediction and assignment output

```bash
python predict.py --data data/test.jsonl --batch 1 --adapter runs/s42_safe/adapter --out preds/ft42.jsonl
cp preds/ft42.jsonl predictions.jsonl
```

On Windows PowerShell use:

```powershell
Copy-Item preds/ft42.jsonl predictions.jsonl
```

`predictions.jsonl` must contain one JSON object per test sentence, in the original test order. It is already included in the repository package. `validate_submission.py` checks line count and the strict output schema against a local `data/test.jsonl`.

## 7. Evaluate baseline vs. fine-tuned

```bash
python evaluate.py --gold data/test.jsonl --base preds/base.raw.jsonl --ft preds/ft42.raw.jsonl --errors errors.csv
```

The official primary score is strict matching: exact entity type plus normalised entity text (Unicode NFC, zero-width joiner/non-joiner removal, and whitespace collapse), one-to-one multiset matching per sentence. Any invalid required-format output counts as zero predicted entities.

## 8. Cleaned vs. unfiltered ablation

```bash
python train.py --seed 42 --epochs 2 --batch 1 --max_len 384 --lr 2e-4 --r 16 --train_file data/train_unfiltered.jsonl --val_file data/val.jsonl --out runs/unf42
python predict.py --data data/test.jsonl --batch 1 --adapter runs/unf42/adapter --out preds/unf42.jsonl
python evaluate.py --gold data/test.jsonl --base preds/unf42.raw.jsonl --ft preds/ft42.raw.jsonl --errors errors_ablation.csv
```

For the ablation command, the evaluator's `base` argument is the unfiltered model and `ft` is the cleaned model; the reported paired difference is cleaned minus unfiltered. The original logs and predictions are included under `runs/` and `preds/`.

## 9. Validate the packaged predictions

```bash
# Public repository check (no held-out gold labels required)
python validate_submission.py --predictions predictions.jsonl --expected-rows 867

# Optional local check when your private assignment test file is available
python validate_submission.py --predictions predictions.jsonl --test data/test.jsonl
```

This verifies the 867-line count, valid JSON, the exact top-level `entities` key, exact `text`/`type` entity keys, non-empty entity text, and PER/ORG/LOC-only types. The public repo intentionally excludes held-out test labels; use `--test` only with your private local copy.

## 10. Upload notes

The model staging folder is provided as a separate archive and now includes the adapter at its repository root, full Gemma Terms copy, exact NOTICE, use-restrictions clause and modification notice. Re-check the live terms before uploading. Dataset publication is on hold until the upstream CC0 vs CC BY-NC conflict is clarified in writing. Do not use placeholders as published repository links.

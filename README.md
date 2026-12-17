# Hindi NER as JSON — Gemma 3 1B + LoRA

**Author:** Manish Kumar  
**Task:** AI Research Intern Assessment — Models, Data & Evals  
**Language:** Hindi (`hi`)  
**Output:** one strict JSON object per sentence, with `PER`, `ORG`, or `LOC` entities.

> **Release status:** the GitHub package is prepared locally. Public Hugging Face dataset publication is on hold because the upstream Naamapadam dataset card says CC0-1.0 while its legacy loading script declares CC BY-NC 4.0. The model release also needs the full current Gemma Terms copy and the required notice. See `DATA_LICENSE_REVIEW.md` and `GEMMA_DISTRIBUTION_CHECKLIST.md`. Do not present either Hugging Face repo as public until these checks are resolved.

## Repositories and links

- GitHub: `https://github.com/manishkumardudy/hindi-ner-gemma3-lora` *(create and push this repository)*
- Hugging Face model: `https://huggingface.co/manishkumardudy/gemma3-1b-hindi-ner-lora` *(staging folder provided separately; publish after Gemma terms checklist)*
- Hugging Face dataset: **not published yet** — licence clarification required before distributing processed source text.
- Resume: https://drive.google.com/file/d/16lCEaO3lDYcuBrMpYa5BD7JVDpgiaLho/view?usp=sharing
- Research report: [`report/Hindi_NER_Research_Report_Manually_Reviewed_AI_Disclosure.pdf`](report/Hindi_NER_Research_Report_Manually_Reviewed_AI_Disclosure.pdf)
- Release checklist and remaining publication gates: [`RELEASE_STATUS.md`](RELEASE_STATUS.md)

## Summary

This project adapts `google/gemma-3-1b-it` (1.0B parameters) using LoRA to extract person, organisation, and location entities from Hindi sentences as strict JSON. The base model was evaluated with a three-example few-shot prompt. The fine-tuned run used seed 42, two epochs, and a Tesla T4.

| Entity | Base P | Base R | Base F1 | Fine-tuned P | Fine-tuned R | Fine-tuned F1 |
|---|---:|---:|---:|---:|---:|---:|
| PER | 0.4757 | 0.2722 | 0.3462 | 0.7880 | 0.8139 | 0.8007 |
| ORG | 0.3787 | 0.2171 | 0.2760 | 0.6702 | 0.7314 | 0.6995 |
| LOC | 0.4888 | 0.2134 | 0.2971 | 0.7729 | 0.7818 | 0.7773 |
| **Overall micro** | **0.4505** | **0.2385** | **0.3119** | **0.7498** | **0.7812** | **0.7652** |

- Baseline overall F1: **0.3119** (95% sentence-bootstrap CI: 0.2813–0.3446).
- Fine-tuned overall F1: **0.7652** (95% CI: 0.7442–0.7858).
- Paired bootstrap CI for fine-tuned minus baseline F1: **+0.4208 to +0.4872** (2,000 resamples; entirely above zero).
- Invalid required-format outputs: baseline **24.45% (212/867)**; fine-tuned **0.00% (0/867)**. Invalid outputs count as zero predictions.
- Submission predictions: [`predictions.jsonl`](predictions.jsonl), 867 lines in original test order.

## Model and training

- Base model: [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it), 1.0B parameters according to its model card.
- Fine-tuning: PEFT LoRA; rank 16, alpha 32, dropout 0.05; targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Optimisation: 2 epochs, learning rate 2e-4, cosine schedule, 5% warmup, weight decay 0.01.
- Precision: FP32. BF16 was unavailable on the T4; FP16 was not benchmarked for this setup, so no FP16 overflow claim is made.
- Max sequence length 384; per-device batch 1; gradient accumulation 8; effective batch 8.
- Training file: 12,000 rows; **11,965 used**, 35 skipped for sequence length. Validation: 1,000 rows; **992 used**, 8 skipped.
- 2,992 optimizer steps. Best validation loss **0.100227** at step 2,750; checkpoint selected by validation loss, never by test F1.
- Run log records 2.20 GPU-hours for the resumed final session; the earlier Colab session time was not captured, so this is not a claim of total end-to-end GPU time.

## Data audit and decisions

Source: [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam), Hindi configuration. Its train and validation annotations are machine-projected from English through word alignment; the assignment's test split is manually annotated.

- Raw archive counts used in this project: train 985,787; validation 13,460; test 867.
- A deterministic 300,000-row training pool was sampled with seed 42; 286,004 rows remained after sequential cleaning rules; 12,000 rows were sampled for training.
- No-entity examples were capped at 25% (3,000 at the configured cap).
- Final processed train–validation, train–test, and validation–test normalized overlap checks were all zero. Five duplicate rows in the supplied test set were retained as supplied.
- The dataset card's Hindi test count is 437, while the assignment brief and the local archive used here provide 867. All reported inference/evaluation uses 867 rows. The discrepancy is recorded rather than silently reconciled.

Sequential training rule applications (row-drop rules and span-level edits are different counters):

| Rule | Count |
|---|---:|
| Drop conflicting duplicate-label groups | 4,664 |
| Retype to corpus-majority entity type | 3,852 span edits |
| Drop length outside 3–80 tokens | 3,804 |
| Trim postposition/punctuation at span edge | 10,147 span edits |
| Drop likely missed-entity rows | 855 |
| Drop rows below 50% Devanagari letters | 646 |
| Drop overlap with validation or test | 575 |
| Remove digit/symbol-only entity spans | 80 span edits |
| Drop exact duplicate rows | 3,452 |

The six complete-row drop counters sum to 13,996 (= 300,000 − 286,004). Retyping, trimming, and removing digit/symbol-only spans are span-level actions, not additional unique-row drops. See `data/data_report.json` and the report for details.

### Upstream licence note

The current Hugging Face dataset card labels the packaging **CC0-1.0**, but the repository's `naamapadam.py` declares **Creative Commons Attribution-NonCommercial 4.0**. That conflict is unresolved. The processed train/validation text files are therefore not included in this public GitHub package and the dataset staging archive is not for public upload until the upstream terms are clarified. This is a release caution, not legal advice.

## Ablation: cleaned vs. unfiltered labels

Both conditions used Gemma 3 1B, seed 42, two epochs, the same LoRA settings and validation/test protocol. The unfiltered training file had 11,966 usable rows versus 11,965 for the cleaned run (one-row effective difference after sequence-length skipping); both source files contained 12,000 rows.

| Condition | Strict overall F1 | 95% CI | Invalid JSON |
|---|---:|---:|---:|
| Cleaned | 0.7652 | 0.7442–0.7858 | 0.00% |
| Unfiltered | 0.7755 | 0.7534–0.7993 | 0.12% (1/867) |

Paired cleaned-minus-unfiltered F1 difference: **−0.0103**, 95% CI **[−0.0280, +0.0072]**, which includes zero. This single-seed ablation does not demonstrate a clear overall F1 benefit from the cleaning heuristics. The cleaned model did have zero invalid outputs versus one for the unfiltered model.

## Manual error analysis (30 records)

The first 30 sampled fine-tuned errors were individually reviewed and assigned one primary author-confirmed category. Counts sum to 30:

| Primary category | Count | Share |
|---|---:|---:|
| Boundary / span mismatch | 12 | 40.0% |
| Missed gold entity | 6 | 20.0% |
| False positive / hallucinated entity | 6 | 20.0% |
| Spelling / orthographic mismatch | 3 | 10.0% |
| Entity-type confusion | 1 | 3.3% |
| Possible gold-label anomaly | 2 | 6.7% |

Possible improvements include span-boundary contrastive examples, better short/abbreviated entity coverage, hard negatives for common nouns, orthographic variation handling, and context-sensitive type decisions. Suspected gold-label anomalies should be adjudicated against the source/context rather than changed to fit the model. The complete report includes representative examples and the 30-record register. The row-level worksheet is retained separately rather than exposing additional held-out examples in this public repository.

## Tokenizer and inference cost

- Gemma 3 1B: 28.7 tokens/sentence (1.26 tokens/whitespace word) on 1,000 validation sentences.
- Comparison: Qwen2.5-1.5B 102.5 tokens/sentence; SmolLM2-1.7B 121.7.
- Test input average: 28.905 tokens/sentence.
- Fine-tuned test inference: 2,338.29 seconds / 38.97 minutes over 867 sentences, Tesla T4, batch 1; mean 2.70 seconds/sentence.
- Baseline inference: 1,362.75 seconds / 22.71 minutes; mean 1.57 seconds/sentence.

## What did not work

- The initial FP32 run with batch size 8 and a longer sequence limit ran out of memory on the 14.56-GiB T4. Batch size was reduced to 1, max length to 384, gradient checkpointing enabled, and gradient accumulation raised to 8.
- A Kaggle PEFT adapter-injection attempt conflicted with the preinstalled optional `torchao` 0.10.0 package; removing the optional package allowed standard LoRA training.
- The free Colab GPU quota ended before the full run completed; training resumed from checkpoint-1000 on Kaggle.
- The cleaning ablation did not show a statistically clear overall F1 gain; its confidence interval crosses zero.

## Next steps

With one additional week: adjudicate a targeted sample of suspicious machine labels, compare cleaned/unfiltered data at matched sizes over multiple seeds, add an encoder NER baseline, and test span-boundary and abbreviation-focused data augmentation. With a larger GPU: scale the training pool to 50k and 100k rows in controlled stages, compare longer context windows where errors indicate truncation, and run rank/precision/batch-size sweeps. Keep the official assessment model below 2B parameters; label larger models as optional comparisons.

## AI tools and assistance disclosure

- **ChatGPT (OpenAI):** used mainly for basic queries, explanations of concepts and operations, and routine troubleshooting when the workflow or an error message was unclear.
- **Claude (Anthropic):** used for complex coding questions and repeated debugging when implementation errors persisted.
- **Gemini (Google):** used to track project progress, maintain the task/checklist structure, audit the report PDF, and provide a first-pass pre-check of the 30 error records. The author reviewed and confirmed the final error categories against the gold entities and model outputs.

AI assistance supported understanding, debugging, organisation, and first-pass review; the reported experiments, final decisions, evaluation outputs, and author-confirmed categories are presented as the project work and should be explainable by the author.

## Reproduction

See [`RUN.md`](RUN.md). Test data is not committed in this repository; the preparation script recreates the local data splits from the upstream archive. Do not train on the test split or choose checkpoints using test metrics.

## References

1. AI4Bharat, [Naamapadam dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam).
2. Mhaske et al. (2023), [“Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages”](https://doi.org/10.18653/v1/2023.acl-long.582), ACL 2023.
3. Google, [`google/gemma-3-1b-it` model card](https://huggingface.co/google/gemma-3-1b-it).
4. Google, [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
5. Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
6. Hugging Face, [Transformers documentation](https://huggingface.co/docs/transformers/index) and [PEFT documentation](https://huggingface.co/docs/peft/index).
7. Hugging Face, [Hub CLI upload documentation](https://huggingface.co/docs/huggingface_hub/en/guides/cli).

<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/a2d8e1e1-05f6-42f5-ae52-984fcb077b93" /># Hindi NER as JSON — Gemma 3 1B + LoRA

**Author:** Manish Kumar  
**Assessment:** AI Research Intern — Models, Data & Evals  
**Language:** Hindi (`hi`)  
**Task:** Extract person (`PER`), organisation (`ORG`), and location (`LOC`) entities and return one strict JSON object per sentence.

## Project links

- **Public GitHub repository:** https://github.com/manishkumardudy/hindi-ner-gemma3-lora
- **Research report (PDF):** [`report/Hindi_NER_Research_Report_Manually_Reviewed_AI_Disclosure.pdf`](report/Hindi_NER_Research_Report_Manually_Reviewed_AI_Disclosure.pdf)
- **Research report (editable DOCX):** [`report/Hindi_NER_Research_Report_Manually_Reviewed_AI_Disclosure.docx`](report/Hindi_NER_Research_Report_Manually_Reviewed_AI_Disclosure.docx)
- **Required test predictions:** [`predictions.jsonl`](predictions.jsonl) — 867 JSONL records in the supplied test order.
- **Reproduction guide:** [`RUN.md`](RUN.md)
- **Release status and publication checks:** [`RELEASE_STATUS.md`](RELEASE_STATUS.md)
- **Manual error-analysis category counts:** [`error_analysis/category_counts.csv`](error_analysis/category_counts.csv)
- **Resume:** https://drive.google.com/file/d/16lCEaO3lDYcuBrMpYa5BD7JVDpgiaLho/view
- **Hugging Face model:** [Gemma 3 1B Hindi NER LoRA](https://huggingface.co/manishkumardudy/gemma3-1b-hindi-ner-lora) — public model repository; adapter and tokenizer files uploaded.
- **Hugging Face dataset:** [Naamapadam Hindi NER Cleaned](https://huggingface.co/datasets/manishkumardudy/naamapadam-hindi-ner-cleaned) — public dataset repository; cleaned train, unfiltered ablation train, validation, and data audit files uploaded. The held-out test split and gold labels are not included.

## Results at a glance

This project adapts [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it), a 1.0B-parameter instruction-tuned model, using parameter-efficient LoRA fine-tuning.

| Entity | Base P | Base R | Base F1 | Fine-tuned P | Fine-tuned R | Fine-tuned F1 |
|---|---:|---:|---:|---:|---:|---:|
| PER | 0.4757 | 0.2722 | 0.3462 | 0.7880 | 0.8139 | 0.8007 |
| ORG | 0.3787 | 0.2171 | 0.2760 | 0.6702 | 0.7314 | 0.6995 |
| LOC | 0.4888 | 0.2134 | 0.2971 | 0.7729 | 0.7818 | 0.7773 |
| **Overall micro** | **0.4505** | **0.2385** | **0.3119** | **0.7498** | **0.7812** | **0.7652** |

- Baseline overall strict F1: **0.3119** (95% sentence-bootstrap CI: 0.2813–0.3446).
- Fine-tuned overall strict F1: **0.7652** (95% CI: 0.7442–0.7858).
- Paired bootstrap CI for fine-tuned minus baseline F1: **+0.4208 to +0.4872** (2,000 resamples; entirely above zero).
- Invalid required-format outputs: baseline **24.45% (212/867)**; fine-tuned **0.00% (0/867)**. Invalid outputs count as zero predictions under the strict evaluation policy.
- The packaged [`predictions.jsonl`](predictions.jsonl) passed the 867-record strict JSON/schema validator.

## Model and training setup

- **Base model:** [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it).
- **Fine-tuning:** Hugging Face PEFT LoRA; rank 16, alpha 32, dropout 0.05.
- **Target modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.
- **Training:** seed 42, two epochs, learning rate 2e-4, cosine schedule, 5% warmup, weight decay 0.01.
- **Precision and memory:** FP32, gradient checkpointing, per-device batch 1, gradient accumulation 8 (effective batch 8), maximum sequence length 384.
- **Rows used:** training file 12,000 rows (11,965 encoded; 35 skipped for sequence length); validation file 1,000 rows (992 encoded; 8 skipped).
- **Training steps:** 2,992 optimizer steps. Best validation loss **0.100227** at step 2,750; checkpoint selection was based on validation loss, not test F1.
- **Compute note:** the resumed final session recorded 2.20 GPU-hours on a Tesla T4; the earlier Colab session time was not captured, so this is not the total end-to-end GPU time.

## Dataset audit and data decisions

Source: [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam), Hindi configuration (`hi`). Training and validation labels are projected from English-side predictions through word alignment; the assignment test split is described as manually annotated.

- Raw archive counts used in this project: train **985,787**, validation **13,460**, test **867**.
- A deterministic 300,000-row training pool was sampled with seed 42. After sequential cleaning, 286,004 rows remained; 12,000 were sampled for the cleaned training set.
- No-entity examples were capped at 25% (3,000 at the configured cap).
- Final processed train–validation, train–test, and validation–test normalized overlap checks were all zero. Five duplicate rows in the supplied test set were retained as supplied.
- The dataset card's Hindi test count is 437, whereas the assessment brief and local archive used here provide 867. All reported inference and evaluation use the 867-row local test file; the discrepancy is documented rather than silently reconciled.

Sequential training rule applications:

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

### Dataset redistribution status

The project author reports receiving affirmative confirmation from the dataset maintainers that there is no objection to publishing this processed Hindi release. Based on that confirmation, the cleaned release is now available in the public [Hugging Face dataset repository](https://huggingface.co/datasets/manishkumardudy/naamapadam-hindi-ner-cleaned). The upstream metadata discrepancy is still documented for transparency: the dataset card labels the packaging **CC0-1.0**, while the legacy loading script declares **CC BY-NC 4.0**. The maintainer clarification should be retained with the project's research records; this README does not infer a broader licence grant beyond the permission the author reports receiving. See [`DATA_LICENSE_REVIEW.md`](DATA_LICENSE_REVIEW.md).

## Cleaned vs. unfiltered ablation

Both conditions used Gemma 3 1B, seed 42, two epochs, the same LoRA settings, and the same validation/test protocol. The source files each contained 12,000 rows; 11,965 cleaned and 11,966 unfiltered rows were usable after sequence-length filtering.

| Condition | Strict overall F1 | 95% CI | Invalid JSON |
|---|---:|---:|---:|
| Cleaned | 0.7652 | 0.7442–0.7858 | 0.00% |
| Unfiltered | 0.7755 | 0.7534–0.7993 | 0.12% (1/867) |

Paired cleaned-minus-unfiltered F1 difference: **−0.0103**, 95% CI **[−0.0280, +0.0072]**, which includes zero. This single-seed ablation does not demonstrate a clear overall F1 benefit from the cleaning heuristics. The cleaned model had zero invalid outputs versus one for the unfiltered model.

## Manual error analysis — 30 records

The first 30 sampled fine-tuned-model errors were reviewed by the author. Each record was assigned one primary author-confirmed category; the counts sum to 30.

| Primary category | Count | Share |
|---|---:|---:|
| Boundary / span mismatch | 12 | 40.0% |
| Missed gold entity | 6 | 20.0% |
| False positive / hallucinated entity | 6 | 20.0% |
| Spelling / orthographic mismatch | 3 | 10.0% |
| Entity-type confusion | 1 | 3.3% |
| Possible gold-label anomaly | 2 | 6.7% |

Potential improvements include span-boundary contrastive examples, better coverage of short and abbreviated entities, hard negatives for common nouns, orthographic-variation handling, and context-sensitive type decisions. Suspected gold-label anomalies should be checked against the source and context rather than changed to fit the model. The research report contains representative examples and the 30-record review register. The row-level worksheet is retained separately to avoid exposing additional held-out examples in this public repository.

## Tokenizer and inference cost

- Gemma 3 1B: **28.7 tokens/sentence** (1.26 tokens/whitespace-delimited word) on 1,000 validation sentences.
- Comparison: Qwen2.5-1.5B **102.5 tokens/sentence**; SmolLM2-1.7B **121.7**.
- Test input average: **28.905 tokens/sentence**.
- Fine-tuned test inference: **2,338.29 seconds / 38.97 minutes** over 867 sentences, Tesla T4, batch 1; mean **2.70 seconds/sentence**.
- Baseline inference: **1,362.75 seconds / 22.71 minutes**; mean **1.57 seconds/sentence**.

## Failed experiments and limitations

- An initial FP32 run with batch size 8 and a longer sequence limit ran out of memory on the 14.56-GiB T4. The accepted run used batch size 1, max length 384, gradient checkpointing, and gradient accumulation 8.
- A Kaggle PEFT adapter-injection attempt conflicted with the preinstalled optional `torchao` 0.10.0 package; removing that optional package allowed standard LoRA training.
- The free Colab GPU quota ended before the full run completed; training resumed from checkpoint-1000 on Kaggle.
- The cleaning ablation did not show a statistically clear overall F1 gain; its confidence interval crosses zero.
- Only seed 42 was trained; bootstrap intervals quantify sentence-sample uncertainty, not training-seed variability.

## AI tools and assistance disclosure

AI tools were used as development and research assistants. Their roles were:

- **ChatGPT (OpenAI):** mainly for basic queries, explanations of concepts and operations, and routine troubleshooting when a workflow or error message was unclear.
- **Claude (Anthropic):** for complex coding questions and repeated debugging when implementation errors persisted.
- **Gemini (Google):** for tracking project progress, keeping the task/checklist structure organised, auditing the report PDF, and providing a first-pass pre-check of the 30 error records.

The author reviewed the final error categories against the gold entities and actual model outputs. AI suggestions were treated as assistance, not as a substitute for the author's final verification. No quantitative usage percentages are claimed because prompt counts or time spent per tool were not systematically recorded.

## Reproduction

See [`RUN.md`](RUN.md) for environment setup, data preparation, baseline inference, fine-tuning, ablation, evaluation, and validation commands. The public repository does **not** include the held-out `data/test.jsonl` or its gold labels. Do not train on the test split or select checkpoints using test metrics.

## Repository structure

```text
.
├── data/                  # Aggregate data audit report (no test labels)
├── error_analysis/        # Author-confirmed category counts
├── preds/                 # Baseline, fine-tuned, and ablation predictions/costs
├── report/                # Research report (PDF and DOCX)
├── runs/                  # Run logs (not model checkpoints)
├── common.py
├── prepare_data.py
├── tokenizer_compare.py
├── train.py
├── predict.py
├── evaluate.py
├── validate_submission.py
├── predictions.jsonl
├── requirements.txt
├── README.md
└── RUN.md
```

The Gemma adapter weights are intentionally kept out of this GitHub source repository and are published separately in the [Hugging Face model repository](https://huggingface.co/manishkumardudy/gemma3-1b-hindi-ner-lora). The model repository includes the adapter, tokenizer files, model card, and required distribution notices. See [`GEMMA_DISTRIBUTION_CHECKLIST.md`](GEMMA_DISTRIBUTION_CHECKLIST.md).

## References

1. AI4Bharat, [Naamapadam dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam).
2. Mhaske et al. (2023), [“Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages”](https://doi.org/10.18653/v1/2023.acl-long.582), ACL 2023.
3. Google, [`google/gemma-3-1b-it` model card](https://huggingface.co/google/gemma-3-1b-it).
4. Google, [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
5. Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
6. Hugging Face, [Transformers documentation](https://huggingface.co/docs/transformers/index) and [PEFT documentation](https://huggingface.co/docs/peft/index).
7. Hugging Face, [Hub CLI upload documentation](https://huggingface.co/docs/huggingface_hub/en/guides/cli).

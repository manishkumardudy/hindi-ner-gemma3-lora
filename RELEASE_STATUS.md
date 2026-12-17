# Release status and final submission gates

## Ready in the local release package

- [x] Source scripts for preparation, training, inference, evaluation, and tokenizer comparison
- [x] Strict scorer and evaluation outputs
- [x] Top-level `predictions.jsonl` (867 rows; strict JSON and PER/ORG/LOC schema validation passes)
- [x] Base, cleaned fine-tuned, and unfiltered ablation prediction files and run logs
- [x] Research report (DOCX and PDF) with author-confirmed 30-error review counts
- [x] AI-tool disclosure for ChatGPT, Claude, and Gemini
- [x] No held-out `data/test.jsonl` or test gold labels in this public-code package
- [x] No API keys or access tokens detected in the staged text/code files

## Still pending before public distribution

- [ ] Add the direct public resume URL to the README.
- [ ] Create the GitHub repository under `manishkumardudy`, then push this local package and verify the public URL.
- [ ] Authenticate to Hugging Face with a write-enabled token and verify account identity.
- [ ] Re-check the live Gemma Terms and publish the adapter model repository with the complete terms, exact NOTICE, use restrictions, and modified-files notice.
- [ ] Obtain written clarification from AI4Bharat resolving the CC0 dataset-card vs. CC BY-NC loader-script conflict. Until then, do not upload the processed text dataset.
- [ ] Once the licence is confirmed, update the dataset card's licence metadata and publish the dataset repository.

## Public package safety rules

Do not commit `data/test.jsonl`, held-out test labels, raw upstream archives, credentials, `.env` files, private keys, or the separate model-weight staging folder into the GitHub source repository. Publish the Gemma adapter separately and retain all Gemma distribution notices. The processed source-text dataset remains out of public release until licence clarification is documented.

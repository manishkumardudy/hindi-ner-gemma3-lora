# Publish the GitHub repository

The local folder `hindi-ner-github-ready/` is the public-code package. It excludes held-out test labels, raw source archives, processed source text, API keys, and the Gemma adapter weights. The adapter is a separate Hugging Face release.

## Target repository

Create a **public, empty** repository named `hindi-ner-gemma3-lora` under `manishkumardudy`. Do not add a README, licence, or `.gitignore` during creation because these files are already present locally.

Expected URL: `https://github.com/manishkumardudy/hindi-ner-gemma3-lora`

## Push from Windows PowerShell

Open PowerShell in the extracted folder and sign in through Git Credential Manager/browser if Git prompts you. Do not paste a personal access token into commands or save it in source files.

```powershell
git init
git add .
git status
git commit -m "Publish Hindi NER Gemma 3 1B LoRA research"
git branch -M main
git remote add origin https://github.com/manishkumardudy/hindi-ner-gemma3-lora.git
git push -u origin main
```

If `origin` already exists, use `git remote set-url origin https://github.com/manishkumardudy/hindi-ner-gemma3-lora.git` instead of `git remote add origin`.

## Before sharing the link

- Replace the resume placeholder in `README.md` with the direct public resume URL.
- Run `python validate_submission.py --predictions predictions.jsonl --expected-rows 867`.
- Verify both report files open correctly.
- Confirm `git status` stages no `.env`, credential, raw archive, test data, or private key.
- Keep processed train/validation text out of the public repository until the upstream dataset licence conflict is clarified.

The repository URL above is the planned destination until the empty repo is created and `git push` succeeds.

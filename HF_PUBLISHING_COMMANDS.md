# Hugging Face publication steps

These commands require a write-enabled Hugging Face token. Authenticate interactively; never paste tokens into source files or this chat.

```bash
hf auth login
hf auth whoami
```

## Model adapter

Before publishing, open the live [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and verify that the bundled copy is current. The model staging folder includes the adapter, adapter config, tokenizer, complete terms text, required NOTICE, and modification notice. It is separate from the GitHub source repository.

```bash
hf repos create manishkumardudy/gemma3-1b-hindi-ner-lora --type model --public --exist-ok
hf upload manishkumardudy/gemma3-1b-hindi-ner-lora ./hindi-ner-hf-model-staging . --commit-message "Publish Hindi NER Gemma 3 1B LoRA adapter"
```

## Dataset

**Do not create or upload the dataset repository yet.** The upstream Naamapadam Hugging Face card lists CC0-1.0, whereas its legacy loading script declares CC BY-NC 4.0. Obtain written clarification from AI4Bharat first. Once resolved, update the staging dataset card to the exact confirmed licence and required attribution, rename it to `README.md`, then create and upload:

```bash
hf repos create manishkumardudy/naamapadam-hi-ner-cleaned --type dataset --public --exist-ok
hf upload manishkumardudy/naamapadam-hi-ner-cleaned ./hindi-ner-hf-dataset-staging . --repo-type dataset --commit-message "Publish cleaned Hindi NER training data"
```

Official Hub CLI guide: https://huggingface.co/docs/huggingface_hub/en/guides/cli

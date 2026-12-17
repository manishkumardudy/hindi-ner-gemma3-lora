# Dataset licence and redistribution note

## Release status

The project author reports receiving affirmative confirmation from the Naamapadam maintainers that there is no objection to publicly redistributing the processed Hindi research splits in this project. On that basis, the processed release has been published at:

- https://huggingface.co/datasets/manishkumardudy/naamapadam-hindi-ner-cleaned

The author should retain the maintainer's original confirmation (email or message) with the research records. This note records the author's report of that confirmation; it is not a substitute for the original communication and does not claim a broader licence grant than the maintainers confirmed.

## Upstream metadata discrepancy

The upstream `ai4bharat/naamapadam` Hugging Face dataset card has displayed **CC0-1.0**, while the legacy `naamapadam.py` loading script declares **CC BY-NC 4.0**. This discrepancy is retained here for transparency. The processed Hugging Face dataset card uses the more restrictive **CC BY-NC 4.0** declaration and includes source attribution. Users should review the upstream source terms and this processed repository's card before reuse.

## Scope of the published processed release

The public repository contains the cleaned 12,000-row training sample, the matched-size unfiltered ablation training sample, the 1,000-row validation sample, and the data audit report. It does not contain the held-out 867-row assignment test split or its gold labels.

## Sources

- Dataset card: https://huggingface.co/datasets/ai4bharat/naamapadam
- Legacy loading script: https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py
- Source paper: https://doi.org/10.18653/v1/2023.acl-long.582

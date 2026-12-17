# Dataset licence review — release blocker

The upstream `ai4bharat/naamapadam` Hugging Face dataset page currently displays `cc0-1.0` and its licensing text states that AI4Bharat licenses the packaging under CC0. However, the repository's `naamapadam.py` loading script sets `_LICENSE` to `Creative Commons Attribution-NonCommercial 4.0 International Public License`.

This is a genuine metadata conflict. The assessment brief itself says CC0, but the source repository has both declarations. Do not silently pick one or upload the processed 12k Hindi text split under a licence until the dataset maintainers confirm which declaration governs the source archive and whether redistribution of the derived split is permitted.

The report and README record the conflict. The processed data staging archive is supplied for internal use only; it is not a public-release package until this issue is resolved.

Sources:
- Dataset card: https://huggingface.co/datasets/ai4bharat/naamapadam
- Loader script: https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py
- Dataset card contact information: https://huggingface.co/datasets/ai4bharat/naamapadam

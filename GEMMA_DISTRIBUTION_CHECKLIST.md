# Gemma model distribution checklist

The fine-tuned adapter is a Model Derivative of `google/gemma-3-1b-it`. Google's current Gemma Terms of Use were last modified April 1, 2026. Before publishing the adapter or distributing copies:

1. Include the full current Gemma Terms of Use text in the model repository so recipients receive a copy of the agreement: https://ai.google.dev/gemma/terms
2. Include a `NOTICE.txt` containing this exact sentence:

   `Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms`

3. Ensure the repository/model use terms incorporate the Gemma Section 3.2 prohibited-use restrictions and notify recipients that they apply.
4. Mark modified adapter/configuration files as modified by this project.
5. Keep the base model attribution, exact base model ID, and a link to the terms in the model card.

The staging directory includes the exact NOTICE text and a URL pointer. It does **not** include a copied full agreement; add the current agreement file before upload. Do not treat the model repo as release-ready until every item is checked.

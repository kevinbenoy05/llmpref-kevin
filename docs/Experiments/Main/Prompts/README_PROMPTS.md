# Prompts

This folder contains the prompts used in the current experiments.

The experiments include three elicitation formats:

- `DirectChoice`
- `PreferenceRating`
- `ProbabilityElicitation`

## Preference Rating Variants

`PreferenceRating` currently includes two versions:

- a **1–10 rating** version;
- a **0–100 rating** version.

These variants differ only in the rating scale required from the model.

## Prompt Completion

The files in this folder contain the **base prompts** used for each elicitation format. A base prompt is not yet a complete prompt and should not be sent to the model directly.

Before use, each base prompt must go through the prompt-completion procedure defined in `PromptCompletion.md`, where the required demographic prefix and option-related suffix are added to construct the final prompt.

For details about the prefix, suffix, demographic variables, and canonical option lists used in prompt construction, see:

`/Experiments/Main/Data/README_DATA.md`

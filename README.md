# LightAssets multi-model preference pipeline

LightAssets runs the demo's six stages for each selected model, then writes comparison tables across models. OpenAI, Claude, and Gemini use the existing provider clients. Responses, fitted mappings, plots, and prompt/category snapshots are kept inside a unique experiment directory. Profile CSVs are referenced at their original locations.

## Setup

Use Python 3.10 or newer with a compatible PyTorch wheel. From this folder:

```bash
python -m pip install -r requirements.txt
```

Set credentials in `.env` or your environment: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and/or `GEMINI_API_KEY`. Only selected providers need credentials. Keep actual key values out of model-settings files. Existing `.env` and old outputs are not modified.

## Preview or run

Preview the bundled running-shoes experiment without model requests:

```bash
python scripts/run_pipeline.py --model gpt-4o-mini --num-profiles 3 --dry-run
```

Run all six stages for the configured OpenAI model:

```bash
bash run_all.sh
```

Select any model IDs supported by your accounts. The following IDs are placeholders except `gpt-4o-mini`:

```bash
python scripts/run_pipeline.py \
  --models openai:gpt-4o-mini claude:YOUR_CLAUDE_MODEL gemini:YOUR_GEMINI_MODEL \
  --max-workers 3
```

Only stage 1 makes API requests. For N profiles, R repeats, and M models, the planned request count is N × R × 3 × M, before transient retries. `--num-profiles` limits the model sample; `--repeats` means responses per profile per style. The demo's misleading use of `--repeats` as a profile limit is not retained.

The default full pipeline uses the demo's running-shoes profiles, 12 options, three prompt templates, and seed 20260907. Its human reference uses **all rows of the human CSV**, even when the model sample is limited. For a matched subset reference, supply a separate subset CSV with `--human-profiles`.

## Six stages

| Stage | Output | Input |
|---|---|---|
| 1 | Responses and aggregate distributions | Profiles, options, prompts, model settings |
| 2 | TV, JS, Hellinger metrics and plots | Model distributions and human choices |
| 3 | Weighted Aitchison direction/scale decomposition | Model distributions and human choices |
| 4 | Concentration across the three styles and random-null comparison | Model distributions and human choices |
| 5 | Monotone score-to-utility mapping, training history, plots | That model's individual probability and score responses |
| 6 | Reachable-set dimension and nearest-distance analysis | That model's scores, probability distribution, and stage-5 mapping |

`single_choice`, `probabilities`, and `scores` correspond to the demo's `v3o`, `v3`, and `v4b`. Analysis CSVs retain the demo's mode names.

Run only stage 1:

```bash
python scripts/run_pipeline.py --model gpt-4o-mini --steps 1
```

The command prints its exact `manifest.json` path. Use it for subsequent local analyses, without any model requests:

```bash
python scripts/run_pipeline.py --manifest outputs/EXPERIMENT_ID/manifest.json
python scripts/run_pipeline.py --manifest outputs/EXPERIMENT_ID/manifest.json --steps 2 3 4
python scripts/run_pipeline.py --manifest outputs/EXPERIMENT_ID/manifest.json --steps 5 6 --analysis-models openai:gpt-4o-mini
```

Stage 6 requires a completed stage 5 for the same model. Re-running stage 5 invalidates that model's previous stage 6. Input/output hashes detect changed files; analysis never searches for the newest matching filename. Move the entire experiment directory together to preserve relative references. Completed models are recorded as they finish. An interrupted stage-1 run retains raw checkpoints, but automatic paid-request resumption is not implemented.

`--quick-analysis` lowers Monte Carlo and optimization budgets for smoke checks. It still makes normal model requests unless combined with `--dry-run`; it does **not** make results suitable for research. Analysis budgets are recorded and fixed for the experiment.

## Per-model request settings

Shared command-line settings apply to all selected models, with existing provider defaults. For differing request requirements, pass `--model-settings path/to/settings.json`. For example:

```json
{
  "openai:YOUR_MODEL": {
    "temperature": null,
    "top_p": null,
    "token_parameter": "max_completion_tokens",
    "max_tokens": 2000
  },
  "claude:YOUR_MODEL": {
    "temperature": 0.7,
    "max_tokens": 1000
  }
}
```

Use exact selected `provider:model` labels as keys. Supported overrides are temperature, top_p, max_tokens, token_parameter, model_seed, timeout, max_retries, retry_delay, api_base, and api_key_env. The latter names an environment variable; it does not contain a key. Omitted sampling values are not sent. Choose settings accepted by the particular model; provider support does not imply every model accepts every parameter.

Experiment inputs, shuffling, and score-conversion temperature remain shared. Effective request settings are saved in each response file.

## Other categories

Supply the category's profiles and human-choice data, using a canonical/alias table in `data/categories/`:

```bash
python scripts/run_pipeline.py --category fast_food \
  --profiles path/to/fast_food_profiles.csv \
  --human-profiles path/to/fast_food_human_choices.csv \
  --model gpt-4o-mini
```

The demo prompt protocol requires Age, Gender, and Race (or ethnicity). Human reference files need `Choice` (configurable with `--human-choice-column`) and optional nonnegative `Weight`. Unknown human choices with positive weight are rejected before model calls. The built-in running-shoes task sentence is generalized for other categories; `--prompts-dir` can select explicit category-specific templates named `single_choice.txt`, `probabilities.txt`, and `scores.txt`.

Demo prompts use only Age, Gender, and Race/ethnicity. Human choices and weights remain metadata. The existing paired prompt builder also excludes Choice/Human Choice by default and rejects their explicit inclusion.

## Output layout

Each invocation creates one timestamped folder under `outputs`, such as `outputs/20260920T143000-a1b2c3d4/` (UTC timestamp plus a unique suffix). `--output-dir` changes the parent directory. All models in a multi-model invocation share that experiment folder, and dry-run previews are grouped the same way. Reanalyzing an existing manifest keeps results in its original folder.

For `run_experiment.py`, the folder contains all response JSON files and aggregate CSVs (or preview JSON files for `--dry-run`). The full pipeline uses the layout below:

The manifest records the original paths and SHA-256 hashes of the model and human profile CSVs instead of copying them into each run. Local reanalysis requires those files to remain available and unchanged. Older manifests with copied profiles are still supported.

```text
outputs/EXPERIMENT_ID/
  manifest.json
  inputs/                         # Snapshots of categories and prompts
  models/01_openai_MODEL/
    01_runs/
    02_metrics/
    03_aitchison_decomposition/
    04_weighted_aitchison_concentration/
    05_sinkhorn/
    06_reachable_set/
  models/02_claude_MODEL/...
  comparison/
    README.md
    quality.csv
    02_metrics.csv
    03_decomposition.csv
    04_concentration.csv
    05_sinkhorn.csv
    06_reachable.csv
```

Comparison rows identify provider, model, experiment, and mode when applicable. `quality.csv` reports successful, failed, excluded, and zero-weight response counts. Analyses use each style's valid responses; different failure rates can therefore change the effective samples and should be considered when comparing models.

## Methodology and compatibility

The full pipeline uses `--protocol demo`:

- Identical running-shoes prompt wording, demographic prefix, JSON option formatting, and per-style seed offsets to the demo. Every model receives the same planned prompts. Option orders differ by style, as in the demo.
- Aggregate score distributions use **softmax of weighted mean scores**. Probability and single-choice aggregates exclude out-of-list mass and normalize each included response over the fixed option set.
- Stage 5 fits distributions computed from individual respondents' mapped scores. Stage 6 applies softmax after averaging mapped utilities. These distinct operations follow the demo; the stage-5 optimized mean is not the stage-6 optimized distribution.
- Score conversion uses `--softmax-temperature`, default 1, independently of API sampling temperature.

The integration intentionally retains LightAssets' strict response validation: finite, complete numeric responses are required; missing scores are not replaced with zero. Invalid responses and zero-weight rows are excluded from every analysis. Fully failed styles produce an error, not an invented uniform distribution. Unknown-only choices remain in raw responses and exclusion counts. Consequently, malformed-response handling can differ from the original demo.

Two numerical inconsistencies in the demo are corrected: the stage-3 angle uses the same weighted cosine as the decomposition, and the stage-5 baseline uses score-conversion temperature instead of API sampling temperature. An undefined direction (uniform distribution) is reported as `nan` in CSVs. A short-score-range convolution bug is also corrected, and nearest-distance computation is chunked to bound memory.

Provider request transport remains the existing LightAssets implementation; for example, its OpenAI adapter uses Chat Completions while the demo uses Responses. This integration matches the experimental workflow, not bit-for-bit API behavior or stochastic model answers.

The original `python scripts/run_experiment.py` command remains available and defaults to its previous **paired** protocol (shared ordering across styles and weighted mean of per-response softmax probabilities). Use `run_pipeline.py` for the six-stage demo workflow. Existing paired-run files are not silently relabeled or imported into demo analyses.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests use simulated responses and mocked SDK transports. They cover all six stages with two models, independent mappings, local reruns, artifact integrity, response exclusions, prompt privacy, and backwards compatibility. No paid API calls are made by the tests.

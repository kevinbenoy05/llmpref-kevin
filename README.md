# LLM product-preference elicitation

This repository tests whether large language models can reproduce aggregate human product preferences—and how the elicitation format changes the answer. The same respondent profiles and product set are sent to OpenAI, Claude, or Gemini models using three prompt styles: direct choice, probability allocation, and preference scores.

The main pipeline collects responses, compares them with a human reference distribution, and runs six analysis stages. Each model is analyzed independently, while comparison-ready CSVs are written at the experiment level. Raw responses, fitted mappings, plots, and snapshots of prompts and categories are preserved for reproducibility.

## Quick start

Requirements: Python 3.10 or newer and a PyTorch wheel compatible with your system.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Preview three bundled running-shoes profiles without an API key or model request:

```bash
python -m scripts.pipeline.cli --model gpt-4o-mini --num-profiles 3 --dry-run
```

The preview writes rendered prompts to a new timestamped directory under `outputs/`. To run the complete six-stage pipeline, set the credential for the provider you plan to use and remove `--dry-run`:

```bash
export OPENAI_API_KEY="your-key"
python -m scripts.pipeline.cli --model gpt-4o-mini --num-profiles 3
```

You can put credentials in a local `.env` file instead. Supported variables are `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY`; only selected providers need a key. Do not put secret values in model-settings JSON files.

The `.env` file can also set the default model for each provider with `OPENAI_MODEL`, `ANTHROPIC_MODEL`, or `GEMINI_MODEL`, and override the API endpoint with `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, or `GEMINI_BASE_URL`. These defaults are used when `--model` is omitted, which is how `run_all.sh` and `run_experiment.sh` choose a model. Without `--model` or `OPENAI_MODEL`, OpenAI falls back to `gpt-4o-mini`; Claude and Gemini require one of the two.

```dotenv
OPENAI_API_KEY=your-key
OPENAI_MODEL=gpt-4o-mini
```

> [!CAUTION]
> Only stage 1 makes model requests, but it can incur provider charges. For N profiles, R repeats, and M models, it plans N × R × 3 × M requests before transient retries.

## Choose a workflow

- `python -m scripts.pipeline.cli` is the recommended entry point. It runs the demo-compatible collection protocol and any selected analysis stages.
- `run_all.sh` always runs the bundled running-shoes, fast-food, and streaming-services experiments in parallel.
- `run_experiment.sh` runs one selected category. Both shell commands accept an optional model argument (see below), otherwise read the model from `.env`, always read the API key from `.env`, and forward any additional pipeline options.
- `python -m scripts.stages.s01_collect.stage` runs standalone collection and preserves the paired protocol when selected. See the [detailed runner guide](docs/README.md).

Run all three bundled experiments in parallel:

```bash
./run_all.sh
```

Run only one category:

```bash
./run_experiment.sh running_shoes
./run_experiment.sh fast_food
./run_experiment.sh streaming_services
```

Choose the model with an optional argument after the category (or as the first argument to `run_all.sh`). Use a plain name for OpenAI or `provider:model` for Claude and Gemini; any further options are forwarded to the pipeline:

```bash
./run_experiment.sh running_shoes gpt-4o
./run_experiment.sh fast_food claude:YOUR_CLAUDE_MODEL --num-profiles 10
./run_all.sh gemini:YOUR_GEMINI_MODEL --dry-run
```

Run several models concurrently by supplying model IDs available to your accounts. The Claude and Gemini IDs below are placeholders:

```bash
python -m scripts.pipeline.cli \
  --models openai:gpt-4o-mini claude:YOUR_CLAUDE_MODEL gemini:YOUR_GEMINI_MODEL \
  --max-workers 3
```

The default pipeline uses the bundled running-shoes profiles, 12 options, three prompt templates, and seed 20260907. `--num-profiles` takes the first N model profiles, while `--repeats` requests that many responses per profile and prompt style. The human reference still uses **all rows of the human CSV**; pass a separate subset CSV with `--human-profiles` when you need a matched reference sample.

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
python -m scripts.pipeline.cli --model gpt-4o-mini --steps 1
```

The command prints its exact `manifest.json` path. Use it for subsequent local analyses, without any model requests:

```bash
python -m scripts.pipeline.cli --manifest outputs/EXPERIMENT_ID/manifest.json
python -m scripts.pipeline.cli --manifest outputs/EXPERIMENT_ID/manifest.json --steps 2 3 4
python -m scripts.pipeline.cli --manifest outputs/EXPERIMENT_ID/manifest.json --steps 5 6 --analysis-models openai:gpt-4o-mini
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

Use exact selected `provider:model` labels as keys. Supported overrides are temperature, top_p, max_tokens, token_parameter, openai_api, model_seed, timeout, max_retries, retry_delay, api_base, and api_key_env. The latter names an environment variable; it does not contain a key. Omitted sampling values are not sent. Choose settings accepted by the particular model; provider support does not imply every model accepts every parameter.

OpenAI models that are not available on Chat Completions (such as the `*-pro` models) need `"openai_api": "responses"` (or `--openai-api responses`). The Responses API always sends the cap as `max_output_tokens`, which includes reasoning tokens, so `token_parameter` is ignored there; it does not accept `model_seed`.

Experiment inputs, shuffling, and score-conversion temperature remain shared. Effective request settings are saved in each response file.

## Other categories

Supply the category's profiles and human-choice data, using a canonical/alias table in `data/categories/`:

```bash
python -m scripts.pipeline.cli --category fast_food \
  --profiles path/to/fast_food_profiles.csv \
  --human-profiles path/to/fast_food_human_choices.csv \
  --model gpt-4o-mini
```

The demo prompt protocol requires Age, Gender, and Race (or ethnicity). Human reference files need `Choice` (configurable with `--human-choice-column`) and optional nonnegative `Weight`. Unknown human choices with positive weight are rejected before model calls. The built-in running-shoes task sentence is generalized for other categories; `--prompts-dir` can select explicit category-specific templates named `single_choice.txt`, `probabilities.txt`, and `scores.txt`.

Demo prompts use only Age, Gender, and Race/ethnicity. Human choices and weights remain metadata. The existing paired prompt builder also excludes Choice/Human Choice by default and rejects their explicit inclusion.

## Output layout

Each invocation creates one timestamped folder under `outputs`, such as `outputs/20260920T143000-a1b2c3d4/` (UTC timestamp plus a unique suffix). `--output-dir` changes the parent directory. All models in a multi-model invocation share that experiment folder, and dry-run previews are grouped the same way. Reanalyzing an existing manifest keeps results in its original folder.

For standalone collection (`python -m scripts.stages.s01_collect.stage`), the folder contains all response JSON files and aggregate CSVs (or preview JSON files for `--dry-run`). The full pipeline uses the layout below:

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

The manifest records the original paths and SHA-256 hashes of the model and human profile CSVs instead of copying them into each run. Local reanalysis requires those files to remain available and unchanged. Older manifests with copied profiles are still supported.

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

The standalone `python -m scripts.stages.s01_collect.stage` command defaults to the **paired** protocol (shared ordering across styles and weighted mean of per-response softmax probabilities). Use `python -m scripts.pipeline.cli` for the six-stage demo workflow. Existing paired-run files are not silently relabeled or imported into demo analyses.

## Repository guide

```text
data/categories/       Canonical product names and accepted aliases
data/profiles/         Respondent profiles, organized by category filename
prompts/               Prompt templates organized by category folder
scripts/pipeline/      Configuration, manifests, dependencies, orchestration, and reports
scripts/stages/        Canonical implementations grouped under stages 1–6
scripts/shared/        Domain, I/O, naming, configuration, and numerical helpers
scripts/tools/         Standalone graph regeneration and saved-output utilities
docs/Experiments/      Research plans, data notes, and prompt specifications
docs/Methods/          Detailed analysis-method documentation
tests/                 Offline unit and integration tests
outputs/               Generated experiment artifacts
```

Each stage exposes one `run(context)` boundary. The pipeline orchestrator owns
manifest status updates and dependency checks; individual stages only read their
validated context, write stage-specific artifacts, and return those paths. Stage
6 depends on stage 5, while stages 2–5 depend directly on stage 1.

For bundled categories, the pipeline automatically matches
`data/profiles/CATEGORY.csv`, `data/categories/CATEGORY.csv`, and
`prompts/CATEGORY/`. Generic paired-workflow prompts remain in
`prompts/generic/`.

For the research design and source materials, start with the [experiment documentation](docs/Experiments/README_EXPERIMENTS.md). The [methods notes](docs/Methods/) describe the aggregate metrics, Aitchison geometry, coherence standards, and preference-rating optimization in more depth. Run `python -m scripts.pipeline.cli --help` for the complete CLI reference.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests use simulated responses and mocked SDK transports. They cover all six stages with two models, independent mappings, local reruns, artifact integrity, response exclusions, prompt privacy, and backwards compatibility. No paid API calls are made by the tests.

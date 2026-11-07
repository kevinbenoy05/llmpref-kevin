# LLM product preference simulations

For the full six-stage demo workflow with separate analyses and comparison reports for every model, see the [pipeline guide](../README.md). `run_experiment.sh` runs one bundled category, while `run_all.sh` runs all three bundled categories in parallel. The module commands below provide direct access to the pipeline and stage-1 collection workflows.

Run the same respondent profiles and product options through three LLM prompt styles, then compare their aggregate choice probabilities. OpenAI, Claude, and Gemini models can run concurrently, with separate results for each model. Categories, profiles, prompts, and endpoints are configurable.

This runner implements the collection and basic aggregation described in [the main analysis](Experiments/Main/Analysis/Analysis.md). The existing research notes and data remain the reference for the broader project. The original repository overview is preserved below.

## Quickstart

Use Python 3.10 or newer. Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows, activate the environment with `.venv\Scripts\activate` in Command Prompt or `.venv\Scripts\Activate.ps1` in PowerShell, and copy the file with `copy .env.example .env`.

Open `.env` in your editor and set the keys for the providers you use: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and/or `GEMINI_API_KEY`. Unused providers do not need keys. The file is ignored by Git. Existing environment variables override values in `.env`.

Preview the completed prompts before making requests:

```bash
python -m scripts.stages.s01_collect.stage --category running_shoes --num-profiles 2 --dry-run
```

A dry run writes prompt previews to JSON without contacting a provider, loading the API client, or requiring a key. It does not invent model responses or aggregate results. Without a `.env` file, a dry run and the offline tests also work using only Python's standard library; reading `.env` requires `python-dotenv` from `requirements.txt`.

Run a small experiment:

```bash
python -m scripts.stages.s01_collect.stage \
  --category running_shoes \
  --model gpt-4o-mini \
  --api-base https://api.openai.com/v1 \
  --profiles data/profiles/example_profiles.csv \
  --num-profiles 2 \
  --repeats 1 \
  --temperature 1.0 \
  --seed 123
```

This makes six requests: two profiles × one repeat × three prompt styles. Each request is a separate conversation. For the provided five profiles, `--repeats 50` makes 750 requests before any retries; usage charges depend on your provider and model.

## Run multiple models

Replace `YOUR_CLAUDE_MODEL` and `YOUR_GEMINI_MODEL` with model IDs enabled for your accounts:

```bash
python -m scripts.stages.s01_collect.stage \
  --models openai:gpt-4o-mini claude:YOUR_CLAUDE_MODEL gemini:YOUR_GEMINI_MODEL \
  --num-profiles 2 \
  --max-workers 3 \
  --temperature none --top-p none \
  --dry-run
```

Remove `--dry-run` to make API requests. This example makes 18 requests before retries: three models × two profiles × three prompt styles. Up to `--max-workers` models run concurrently; each model processes its own samples sequentially. Every model receives the same seeded option order and prompts. Each gets its own JSON files and aggregate CSV, without pooling answers across models. You can also include multiple model IDs from the same provider.

For a single provider, use `--provider claude --model YOUR_CLAUDE_MODEL` or `--provider gemini --model YOUR_GEMINI_MODEL`. The original `--model gpt-4o-mini` command still selects OpenAI. If `--model` is omitted, the runner reads `OPENAI_MODEL`, `ANTHROPIC_MODEL`, or `GEMINI_MODEL`; OpenAI additionally defaults to `gpt-4o-mini`.

With `--models`, credentials and endpoints come from each provider's environment variables in `.env`; `--api-base` and `--api-key-env` are single-model options. Generation flags apply to every selected model. Use the Python helper below when models need different settings.

## Use the model helper in Python

All model calling logic lives in [`scripts/stages/s01_collect/client.py`](../scripts/stages/s01_collect/client.py). `ModelClient.query()` routes to `query_openai()`, `query_claude()`, or `query_gemini()`. The three methods return the same record format and can also be called explicitly on a client configured for that provider.

```python
import os
from contextlib import ExitStack
from scripts.shared.config import load_environment
from scripts.stages.s01_collect.client import ModelClient, query_models

load_environment(None)  # Load the project's .env, if present.
with ExitStack() as stack:
    clients = {
        "openai": stack.enter_context(ModelClient(
            api_key=os.environ["OPENAI_API_KEY"], provider="openai",
            model="gpt-4o-mini", temperature=None, top_p=None,
        )),
        "claude": stack.enter_context(ModelClient(
            api_key=os.environ["ANTHROPIC_API_KEY"], provider="claude",
            model="YOUR_CLAUDE_MODEL", temperature=None, top_p=None,
        )),
        "gemini": stack.enter_context(ModelClient(
            api_key=os.environ["GEMINI_API_KEY"], provider="gemini",
            model="YOUR_GEMINI_MODEL", temperature=None, top_p=None,
        )),
    }
    results = query_models("Choose one: Nike or Adidas. Return only the name.", clients)
    for label, result in results.items():
        print(label, result["response_text"], result["query_error"])
```

`query_models()` sends the prompt concurrently and returns a dictionary keyed by your client labels, in input order. It leaves clients open for reuse; the context managers above close them. A failed provider returns its own error record while other models' results are retained. For one call, use `client.query(prompt)` or its provider method, such as `client.query_claude(prompt)`.

Each record includes `provider`, `model`, `response_text`, `response_id`, `usage`, `response_time`, `timestamp`, `attempts`, and `query_error`. `usage` always has `prompt_tokens`, `completion_tokens`, and `total_tokens`, with `None` for unavailable counts. Claude input counts include cache reads/writes; Gemini completion counts include thought tokens. Provider accounting can differ, so these counts are not a cost estimate. `raw_response` preserves the provider's complete JSON whenever a response is received, including usage details and reasoning/tool blocks excluded from `response_text`. Request failures have empty text and a populated `query_error`; an empty or blocked answer is left for the existing parser to flag.

## Files and responsibilities

```text
data/categories/          Product names and aliases, one CSV per category
data/profiles/            Respondent CSVs, named by category
prompts/CATEGORY/         Category-specific templates for the three prompt styles
outputs/                 Generated detailed JSON and aggregate CSV files
scripts/stages/s01_collect/stage.py      Stage-1 command and experiment loop
scripts/stages/s01_collect/client.py     Provider requests, normalized results, and retries
scripts/stages/s01_collect/parser.py     Response parsing and probability conversion
scripts/stages/s01_collect/aggregate.py  Weighted aggregation across valid responses
scripts/shared/config.py                 Defaults, arguments, and settings validation
scripts/shared/common.py                 Paths, CSVs, aliases, prompt rendering, and JSON
tests/                   Offline unit and integration checks
docs/Experiments/        Original research assets and methodology
docs/Methods/            Original analysis-method specifications
```

## Add or choose a category

The category name is the filename without `.csv` in `data/categories/`. The provided research categories are `running_shoes` (12 products), `fast_food` (20), and `streaming_services` (14). Their CSVs are exact copies of the existing [canonical-alias tables](Experiments/Main/Data/canonical%20aliases). The canonical strings in those tables, including their lowercase spelling, define the saved option names. `example_category` is a small beverage demonstration.

To add a category, create a CSV such as `data/categories/soft_drinks.csv`:

```csv
canonical,alias
coca-cola,Coca-Cola
coca-cola,Coke
coca-cola,Coca Cola
pepsi,Pepsi
```

Then run `python -m scripts.stages.s01_collect.stage --category soft_drinks`. Column order does not matter. Each distinct canonical name becomes one option; repeated canonical names add aliases. Canonical names also match themselves. The parser normalizes names before alias lookup, so capitalization, surrounding whitespace, and common punctuation variations do not need separate rows. An alias must identify only one canonical product. Add newly observed aliases to the table as the [data instructions](Experiments/Main/Data/README_DATA.md) require.

Use `--categories-dir path/to/categories` to load a different category folder. No Python edits are needed to add a CSV category.

## Add profiles and weights

Create a CSV with one respondent per row and pass its path with `--profiles`. The example profiles are **synthetic demonstration data**, not a representative sample or real respondents.

```csv
subID,Age,Gender,Race,Income,Region,Weight
example_001,24,Woman,Asian,45000,Northeast,1.0
example_002,36,Man,Black,65000,South,1.5
```

Column names are matched without case sensitivity. Profile fields can include age, gender, race or ethnicity, income, region, and other available fields. Identifiers and `Weight` are saved as metadata rather than included in the default demographic prompt. Without a `Weight` column, every respondent has weight 1. When that column is present, every value must be a finite, nonnegative number; blanks are rejected. A zero weight retains the response in the detailed output but contributes no probability mass. At least one selected respondent must have positive weight.

`--num-profiles N` uses the first N CSV rows; it does not randomly sample respondents. Omit it to use every row. `--repeats N` sends N requests per respondent and prompt style.

For the existing `indiv_charac*.csv` research files, the default prompt fields are **age, gender, and ethnicity**, following [PromptCompletion.md](Experiments/Main/Prompts/PromptCompletion.md). Task-order columns, analysis scores, and location are excluded from the default prompt. To explicitly include location when using `indiv_charac_with_location.csv`:

```bash
python -m scripts.stages.s01_collect.stage \
  --profiles docs/Experiments/Main/Data/indiv_charac_with_location.csv \
  --profile-fields age,gender,ethnicity,location \
  --num-profiles 2 \
  --dry-run
```

For other profile CSVs, available non-identifier fields are included by default. Use `--profile-fields Age,Gender,Region` to choose a subset or `--profile-fields all` to include every eligible field explicitly. The complete input profile is retained in JSON, regardless of which fields were sent to the model. Keep this in mind when sharing outputs.

## Edit prompts and understand conversion

The paired workflow loads generic templates from `prompts/generic/`. The full
pipeline automatically loads `prompts/CATEGORY/` when that folder exists:

| File / style | Requested answer | Conversion to a probability distribution |
| --- | --- | --- |
| `single_choice.txt` | Exactly one product name | Chosen product gets 1; all others get 0 |
| `probabilities.txt` | `{"probabilities": {"product": 0.5, ...}}` | Normalize nonnegative values by their total |
| `scores.txt` | `{"scores": {"product": 8, ...}}` | Apply softmax to the 1–10 scores for that response |

`[[OPTIONS]]` is replaced by the shuffled canonical names, one per line. `[[CATEGORY]]` is replaced by the category label. A respondent profile prefix is added automatically; optionally put `[[PROFILE]]` in a template to control where that profile text appears. Use `--prompts-dir` for another template folder and `--prompt-styles single_choice probabilities` to run only selected styles.

The same `--seed` reproduces option shuffling for the same input profiles and settings. Each profile/repeat gets a new shuffle, and its option order is shared across styles for paired comparisons. This seed controls local option order, not model generation. An optional `--model-seed` is sent to providers that support a generation seed; provider outputs may still vary.

Probability and score responses must include every canonical product after alias matching. Missing options, invalid numbers, negative probability values, out-of-range scores, and malformed JSON are recorded as parse failures. A zero probability total is invalid. Probability values are normalized, so positive masses summing to 100 also work. Bare product-to-number JSON objects are accepted as well as the documented wrappers.

Unrecognized single choices become `__other__`. Extra unknown keys in otherwise complete probability or score responses retain their resulting mass in `__other__`. This mass is included in aggregation so off-list answers remain visible. Raw responses are always retained, and parse failures do not stop later requests.

For scores, the conversion is `p_i = exp((score_i - max_score) / T) / sum_j exp((score_j - max_score) / T)`, where `T` is `--softmax-temperature` (default 1). Subtracting the maximum prevents overflow. Lower T makes distributions more concentrated; higher T makes them flatter. This T is separate from the model's sampling `--temperature`. The pipeline applies softmax **to each response first**, then averages the resulting probabilities. Original score metadata is retained for later analysis. The alternative of averaging scores before softmax would produce different results and is not used by this runner.

## Models, endpoints, and retry behavior

The helper uses the native SDK for each provider:

| Provider | Calling method | Credential | Optional endpoint override |
| --- | --- | --- | --- |
| OpenAI | `chat.completions.create` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` |
| Claude | `messages.create` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` |
| Gemini | `models.generate_content` | `GEMINI_API_KEY` | `GEMINI_BASE_URL` |

For OpenAI-compatible services, select `openai` and set `OPENAI_BASE_URL`. For single-model runs, `--api-base` overrides the selected provider's endpoint. Native Claude bases exclude `/v1`; Gemini bases exclude `/v1beta` because their SDKs add the API version. The Python helper accepts `api_base` directly; the CLI resolves endpoint environment variables.

For an alternative provider's credential variable, put it in `.env` and pass `--api-key-env PROVIDER_API_KEY`. A local server that ignores authentication can use a placeholder value for its key. Credentials are not intentionally written to result files.

Supported generation parameters vary by model and provider. Omit sampling parameters with `--temperature none --top-p none` when needed. Claude defaults to omitting `top_p`; this helper accepts either temperature or top-p for Claude, and rejects `--model-seed` because its Messages API does not accept a seed. OpenAI and Gemini forward a supplied seed. For OpenAI models requiring `max_completion_tokens`, use `--token-parameter max_completion_tokens`. Claude uses `max_tokens`; Gemini maps `--max-tokens` to `max_output_tokens`. Model-specific rejection errors are recorded without silently changing settings. See the official [OpenAI Chat Completions reference](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create), [Claude Messages reference](https://platform.claude.com/docs/en/api/messages/create), and [Google Gen AI SDK reference](https://googleapis.github.io/python-genai/).

Transient request failures are retried up to `--max-retries` times, default 3, in addition to the initial request. Retries use exponential backoff starting at `--retry-delay` seconds. Authentication and invalid-request failures are recorded without repeatedly sending the same request. Parse errors are retained without automatically issuing another paid request. Request timing includes retries and backoff.

## Command-line settings

Run `python -m scripts.stages.s01_collect.stage --help` for the full argument descriptions.

| Argument | Default / meaning |
| --- | --- |
| `--category` | `running_shoes`; CSV stem |
| `--model` | Provider's model environment variable; OpenAI falls back to `gpt-4o-mini` |
| `--provider` | `openai`; also `claude` or `gemini` for a single model |
| `--models` | Space-separated `provider:model` IDs; mutually exclusive with `--model` |
| `--max-workers` | `3` concurrent models; `1` runs them sequentially |
| `--api-base` | Provider's base URL environment variable, then its native endpoint |
| `--profiles` | `data/profiles/example_profiles.csv` |
| `--num-profiles` | All rows; otherwise the first N |
| `--repeats` | `1` per profile and style |
| `--seed` | `123` for option shuffling |
| `--no-shuffle` | Keep options in category CSV order instead of shuffling |
| `--temperature`, `--top-p` | Temperature `1.0`; top-p `1.0` for OpenAI, omitted for Claude/Gemini; `none` omits either |
| `--max-tokens` | `800` |
| `--token-parameter` | `max_tokens`; also accepts `max_completion_tokens` |
| `--model-seed` | Omitted unless provided |
| `--softmax-temperature` | `1.0`; must be positive |
| `--prompt-styles` | `single_choice probabilities scores` |
| `--profile-fields` | Automatic field selection described above |
| `--timeout` | `60` seconds per API attempt |
| `--max-retries`, `--retry-delay` | `3` retries (allowed range 0–3); `1` second initial backoff |
| `--output-dir` | `outputs` |
| `--categories-dir`, `--prompts-dir` | `data/categories`, `prompts` |
| `--env-file`, `--api-key-env` | `.env`, provider's credential variable |
| `--dry-run` | Save prompt previews without requests |

## Interpret outputs

A normal run creates one detailed JSON file per selected prompt style and one CSV comparing the aggregate distributions, for each selected model. Filenames include category, style (or `aggregate` for CSV), provider, model, and a UTC timestamp; unsafe filename characters are replaced. With all three styles selected, the CSV has these columns:

```csv
product,single_choice,probabilities,scores
```

Each completed JSON contains `config`, `results`, and aggregate statistics. Settings include the canonical choices, provider endpoint, model, generation parameters, seed, profile selection, and conversion settings. Every result includes the original profile and weight, sample/repeat indices, shuffled choices, rendered prompt, response text, parsed probabilities, top choice, timing, timestamp, attempts, and query/parse errors. The raw provider response and usage are saved when available. For score responses, score metadata is also saved. An error is a failed observation, not a zero-probability preference.

Detailed JSON is checkpointed after each response. An interrupted run retains completed observations with `status: "running"`; a finished file has `status: "completed"`. When interrupting concurrent runs, already active requests can finish their bounded retries before clients close, but no further samples are started. Checkpoint files can be inspected but are not automatically resumed. Exit code 0 indicates that each selected style for every model has an estimate (individual failures may still exist), 1 means at least one style has no valid estimate, 2 means a configuration or file error, and 130 means interruption.

For each style, the final probability for product i is:

```text
sum(weight_r * probability_ri for valid response rows r)
------------------------------------------------------
       sum(weight_r for valid response rows r)
```

Each repeat carries its respondent's weight. With equal completed repeats, this is equivalent to averaging each respondent's repeated distributions before weighting respondents. If failures leave different numbers of valid repeats, respondents with more valid rows contribute more; inspect the recorded failure counts before comparing styles. Failed queries and parses are excluded from the denominator. Aggregate metadata reports total, valid, included, zero-weight, and failed response counts. If a style has no positive valid weight, JSON reports an unavailable distribution as `null` and its CSV cells are blank. The `__other__` row preserves any off-list mass.

The outputs support the subsequent analyses described under `Methods/`. This runner does not fit the monotone score calibration, construct a human benchmark, calculate the TV/JS/Hellinger metrics, or settle the open coherence specifications. Its default score scale is the requested 1–10 range, while the calibration note describes a separate 0–100 research method.

## Run offline checks

```bash
python -m unittest discover -s tests -v
```

Tests exercise parsing, aliases, weights, shuffling, API retry behavior, and the runner without real API requests. To inspect your own category or edited templates, use a dry run before a paid experiment.

---

# What is this folder

This folder is a frame for the LLM preference project. The full repository is loaded with dated experiments from earlier stages and is thus less trackable. So a frame with lightweight but core assets of the project might be a better starting point for the next stage of work.

The content here is designed for both AI code assistants and human readers. I tried to extract as much as possible about the settings, methods, and assumptions of the project, to an extent where code assistants can fully rebuild a clean pipeline for the project. I also hope the content here can offer a structured way for human readers to develop an initial understanding of the full picture and discuss detailed work plans further.

# How to use & What to read

It is recommended to feed the content here to code assistants such as Codex, GitHub Copilot, or Claude Code. I expect they can help with the pipeline very efficiently. There are also some important files that I highly suggest readers go through themselves.

Here are some suggestions on how to use this folder.

- Please make sure you have read and understood all Markdown files in `/Experiments/Main` before writing code. These files describe the current treatment of the main pipeline. `~/Analysis/Analysis.md` contains the main storyline of our current work and is therefore key to understanding the whole picture. `~/Data/README_DATA.md` and `~/Prompts/README_PROMPTS.md` are practical guides to how we handle data processing and prompt generation. These may still be helpful if we adapt the pipeline to new data sources or new versions of the prompts.

- Please go over the files in `Methods`. These files document the detailed methods used in our analyses. `A_Aggregate_Metrics.md` and `B_Decomposition_and_Aitchison_Geometry.md` can be a little technical, but having some basic intuition about their mathematical meaning is crucial. `A` explains why we use metrics such as Hellinger distance instead of more conventional metrics such as RMSE. `B` is mainly about the geometric interpretation of the decomposition. `C_Coherence_Standards.md` contains some open decisions; see Section 8. `D_Optimizaion_for_Preference_Rating` mainly contains a highly technical description of the optimization algorithm we use in Phase 2.5, as described in `/Experiments/Main/Anaylysis/Analysis.md`. It is recommended to feed this file directly to code assistants when needed.

- `/Experiments/Extended/Plan_for_Extended_Experiments.md` is a plan outlining possible routes from our current standpoint toward a complete project. The details are still to be discussed and decided.

- `/Experiments/Validation` contains off-track experiments that might still have a place in the overall project.

- For `/Graphics`, my initial plan was to document our current visualization choices. It now mainly contains a package of the color palette I use to create figures. This might still be helpful. If there are questions about visualization, please reach out.

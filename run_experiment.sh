#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Select the project's Python environment. Model settings and credentials are
# loaded by the pipeline from the repository's .env file.
if [[ -x .venv/bin/python ]]; then
  python_cmd=(.venv/bin/python)
elif [[ -x venv/bin/python ]]; then
  python_cmd=(venv/bin/python)
else
  python_cmd=(python3)
fi

# Show the singular experiment command and its valid category names.
usage() {
  cat <<'EOF'
Usage: ./run_experiment.sh <running_shoes|fast_food|streaming_services> [MODEL] [pipeline options]

MODEL is optional and may be a plain model name (OpenAI) or PROVIDER:MODEL,
where PROVIDER is openai, claude, or gemini. When omitted, the model is read
from .env (OPENAI_MODEL, ANTHROPIC_MODEL, or GEMINI_MODEL).

Examples:
  ./run_experiment.sh running_shoes
  ./run_experiment.sh running_shoes gpt-4o
  ./run_experiment.sh fast_food claude:YOUR_CLAUDE_MODEL --num-profiles 10
  ./run_experiment.sh streaming_services gemini:YOUR_GEMINI_MODEL --dry-run

API keys are read from .env.
EOF
}

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 2
fi

category=$1
shift

case "$category" in
  running_shoes|fast_food|streaming_services) ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    echo "Unknown category: $category" >&2
    usage >&2
    exit 2
    ;;
esac

# Optional model argument: anything after the category that is not an option.
model_args=()
if [[ $# -gt 0 && $1 != -* ]]; then
  model=$1
  shift
  provider=${model%%:*}
  case "$provider" in
    openai|claude|gemini)
      if [[ $model != *:* || -z ${model#*:} ]]; then
        echo "Missing model name after '$provider:'" >&2
        exit 2
      fi
      model_args=(--provider "$provider" --model "${model#*:}")
      ;;
    *)
      # No known provider prefix: treat the whole value as an OpenAI model
      # name (this keeps fine-tuned IDs such as ft:gpt-4o-mini:... intact).
      model_args=(--model "$model")
      ;;
  esac
fi

# Run exactly one category; the pipeline selects matching profiles and prompts.
exec "${python_cmd[@]}" -m scripts.pipeline.cli \
  --category "$category" \
  ${model_args[@]+"${model_args[@]}"} \
  "$@"

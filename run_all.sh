#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Explain that this command always runs every category in parallel.
usage() {
  cat <<'EOF'
Usage: ./run_all.sh [MODEL] [pipeline options]

MODEL is optional and may be a plain model name (OpenAI) or PROVIDER:MODEL,
where PROVIDER is openai, claude, or gemini. When omitted, the model is read
from .env.

Examples:
  ./run_all.sh
  ./run_all.sh gpt-4o --num-profiles 10
  ./run_all.sh claude:YOUR_CLAUDE_MODEL --dry-run

API keys are read from .env. To run one category, use:
  ./run_experiment.sh <running_shoes|fast_food|streaming_services> [MODEL]
EOF
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
  running_shoes|fast_food|streaming_services)
    echo "run_all.sh always runs all categories; use ./run_experiment.sh $1 instead." >&2
    exit 2
    ;;
esac

# Start the three category experiments together and collect their process IDs.
categories=(running_shoes fast_food streaming_services)
pids=()

for category in "${categories[@]}"; do
  echo "[$category] Starting experiment"
  ./run_experiment.sh "$category" "$@" &
  pids+=("$!")
done

# Wait for every experiment and return a failure if any category failed.
result=0
for index in "${!pids[@]}"; do
  category=${categories[$index]}
  if wait "${pids[$index]}"; then
    echo "[$category] Experiment completed"
  else
    echo "[$category] Experiment failed" >&2
    result=1
  fi
done

exit "$result"

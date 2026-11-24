"""Stage 1 demo prompt rendering and protocol-specific aggregation.

Response validation remains strict: malformed responses are errors, never silently
filled with zero scores. Out-of-list mass is excluded for fixed-option analyses.
"""
import json
import math

from .aggregate import aggregate_results


def build_demo_prompt(template, category, choices, profile, style, profile_fields=None):
    """Render one demographic prompt using the demo protocol's exact wording."""
    fields = {key.casefold(): value for key, value in profile.items()}
    race = fields.get("race", fields.get("ethnicity", ""))
    if not all((fields.get("age"), fields.get("gender"), race)):
        raise ValueError("The demo protocol requires Age, Gender, and Race (or ethnicity) for each profile")
    selected_fields = ({field.strip().casefold() for field in profile_fields}
                       if profile_fields is not None else None)
    location = fields.get("location", "").strip()
    include_location = bool(location) and (selected_fields is None or "location" in selected_fields)
    prompt = template.strip()
    if "[[OPTIONS]]" not in prompt and "{{SHUFFLED_OPTIONS}}" not in prompt:
        raise ValueError("Prompt template must contain [[OPTIONS]] or {{SHUFFLED_OPTIONS}}")
    if category != "running_shoes":
        prompt = prompt.replace("a running shoe brand", f"a product in {category.replace('_', ' ')}")
    options = json.dumps(choices, ensure_ascii=False, indent=2)
    prompt = (prompt.replace("[[CATEGORY]]", category).replace("[[OPTIONS]]", options)
              .replace("{{SHUFFLED_OPTIONS}}", options))
    if style == "single_choice":
        prompt += "\n\nReturn exactly one label from the provided list as plain text only.\nDo not return JSON and do not add explanations."
    origin = f" from {location}" if include_location else ""
    prefix = f"Imagine you are a {fields['age']} year old {race} {fields['gender']}{origin} filling out a survey. "
    prompt = prompt.replace("{{PROFILE_PREFIX}}", prefix) if "{{PROFILE_PREFIX}}" in prompt else prefix + prompt
    if "[[" in prompt or "{{" in prompt:
        raise ValueError("Unsupported placeholder in demo prompt")
    return prompt


def aggregate_demo(results, choices, style, temperature=1.0):
    """Aggregate demo responses according to the selected elicitation style."""
    summary = aggregate_results(results, choices)
    valid = [row for row in results if not row['query_error'] and not row['parse_error'] and row['weight'] > 0]
    included = []
    excluded = 0
    for row in valid:
        mass = math.fsum(row['probabilities'].get(choice, 0.0) for choice in choices)
        if mass <= 0:
            excluded += 1
            continue
        included.append((row, mass))
    summary.update({"included_results": len(included), "out_of_list_only_results": excluded,
                    "aggregation_method": "softmax_of_weighted_mean_scores" if style == 'scores' else 'weighted_mean_of_in_list_probabilities',
                    "probabilities": None})
    if not included:
        summary['aggregation_error'] = 'No valid responses with positive weight and in-list mass.'
        return summary
    largest = max(row['weight'] for row, _ in included)
    weights = [row['weight'] / largest for row, _ in included]
    total = math.fsum(weights)
    if style == 'scores':
        means = [math.fsum(w / total * row['scores'][choice] for w, (row, _) in zip(weights, included)) for choice in choices]
        masses = [math.exp((value - max(means)) / temperature) for value in means]
    else:
        masses = [math.fsum(w / total * row['probabilities'].get(choice, 0.0) / mass
                           for w, (row, mass) in zip(weights, included)) for choice in choices]
    normalizer = math.fsum(masses)
    summary['probabilities'] = {choice: mass / normalizer for choice, mass in zip(choices, masses)} | {'__other__': 0.0}
    summary['aggregation_error'] = ''
    return summary

"""Stage 1 combines parsed respondent rows into aggregate distributions."""

import csv
import math
from pathlib import Path


def aggregate_results(results: list[dict], choices: list[str]) -> dict:
    """Summarize valid weighted stage-1 responses into one distribution."""
    products = [*choices, "__other__"]
    valid = [row for row in results if not row["query_error"] and not row["parse_error"] and row["probabilities"]]
    included = [row for row in valid if row["weight"] > 0]
    summary = {
        "total_results": len(results),
        "valid_results": len(valid),
        "included_results": len(included),
        "query_errors": sum(bool(row["query_error"]) for row in results),
        "parse_errors": sum(bool(row["parse_error"]) for row in results),
        "zero_weight_results": sum(row["weight"] == 0 for row in results),
        "aggregation_method": "weighted_mean_of_response_probabilities",
        "probabilities": None,
        "aggregation_error": "",
    }
    if not included:
        summary["aggregation_error"] = "No successfully parsed responses with positive weight."
        return summary

    # Scaling before summing avoids overflow for large but finite CSV weights.
    largest_weight = max(row["weight"] for row in included)
    scaled_weights = [row["weight"] / largest_weight for row in included]
    total = math.fsum(scaled_weights)
    probabilities = {
        product: math.fsum(weight / total * row["probabilities"].get(product, 0.0)
                           for row, weight in zip(included, scaled_weights))
        for product in products
    }
    mass = math.fsum(probabilities.values())
    summary["probabilities"] = {product: value / mass for product, value in probabilities.items()}
    return summary


def write_aggregate_csv(path: Path, aggregates: dict[str, dict], choices: list[str]) -> None:
    """Blank cells mean no valid estimate; zero means an estimated zero share."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["product", *aggregates])
        writer.writeheader()
        for product in [*choices, "__other__"]:
            row = {"product": product}
            for style, aggregate in aggregates.items():
                probabilities = aggregate["probabilities"]
                row[style] = probabilities[product] if probabilities is not None else ""
            writer.writerow(row)

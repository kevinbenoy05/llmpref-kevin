"""Stage 2 computes distance metrics and calibration plots against human choices."""

from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np

from scripts.shared.math import hellinger_distance, js_distance, js_divergence, tv_distance
from scripts.pipeline.context import MODES, aggregate_distribution



def run(ctx) -> dict:
    """Run stage 2 for one model and return metric and plot artifacts."""
    choices = ctx.choices
    profiles = ctx.human_profiles
    human = ctx.human_distribution

    out_dir = ctx.output_dir / "02_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    by_mode = {}
    for mode in MODES:
        path = ctx.paths[mode]
        payload = ctx.payloads[mode]
        t_soft = float(payload.get("config", {}).get("score_softmax_temperature", payload.get("config", {}).get("temperature", 1.0)))
        dist = aggregate_distribution(payload, mode=mode, choices=choices, v4_softmax_temperature=t_soft)
        by_mode[mode] = dist
        rows.append(
            {
                "mode": mode,
                "result_file": str(path.name),
                "tv_vs_human": round(tv_distance(dist, human), 8),
                "js_vs_human": round(js_distance(dist, human, base=2.0), 8),
                "js_divergence_base2_vs_human": round(js_divergence(dist, human, base=2.0), 8),
                "js_divergence_nats_vs_human": round(js_divergence(dist, human), 8),
                "hellinger_vs_human": round(hellinger_distance(dist, human), 8),
            }
        )

    ts = "results"
    csv_path = out_dir / f"tv_js_hellinger_vs_human_{ts}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metric_names = ["tv_vs_human", "js_vs_human", "hellinger_vs_human"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0))
    x = np.arange(len(MODES))
    for i, metric in enumerate(metric_names):
        vals = [float(r[metric]) for r in rows]
        bars = axes[i].bar(x, vals, color=["#F58518", "#4C78A8", "#54A24B"], alpha=0.9)
        axes[i].set_xticks(x, MODES)
        axes[i].set_title(metric.replace("_vs_human", "").upper())
        axes[i].grid(axis="y", alpha=0.25)
        axes[i].bar_label(bars, labels=[f"{value:.4f}" for value in vals], padding=3)
        axes[i].set_ylim(0, max(vals) * 1.18)
    fig.suptitle(f"{ctx.category} / {ctx.label}: distance to human distribution - Kevin's Scripts")
    fig.tight_layout()
    png_path = out_dir / f"tv_js_hellinger_vs_human_{ts}.png"
    fig.savefig(png_path, dpi=220)
    plt.close(fig)

    human_csv = out_dir / f"human_distribution_{ts}.csv"
    with human_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["choice", "human_probability"])
        for c, p in zip(choices, human):
            writer.writerow([c, f"{float(p):.8f}"])

    print(csv_path)
    print(png_path)
    print(human_csv)

    return {"summary": csv_path, "plot": png_path, "human": human_csv}

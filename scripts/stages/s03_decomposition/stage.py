"""Stage 3 decomposes Aitchison differences into direction and scale."""

from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np

from scripts.shared.math import normalize, compute_reliability_weights, weighted_clr, weighted_dot, weighted_norm
from scripts.pipeline.context import MODES, aggregate_distribution



ALPHA = 0.5


def run(ctx) -> dict:
    """Run stage 3 for one model and return its summary and plot artifacts."""
    choices = ctx.choices
    profiles = ctx.human_profiles
    human = ctx.human_distribution
    n_human = float(np.sum(np.asarray([float(p["Weight"]) for p in profiles], dtype=float)))
    if n_human <= 0:
        raise ValueError("Human sample size must be positive")

    human_smoothed = normalize(human * n_human + ALPHA)
    rel_w = compute_reliability_weights(human_smoothed, n_human)
    h = weighted_clr(human_smoothed, rel_w)
    h_norm = weighted_norm(h, rel_w)

    out_dir = ctx.output_dir / "03_aitchison_decomposition"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for mode in MODES:
        path = ctx.paths[mode]
        payload = ctx.payloads[mode]
        t_soft = float(payload.get("config", {}).get("score_softmax_temperature", payload.get("config", {}).get("temperature", 1.0)))
        p = aggregate_distribution(payload, mode=mode, choices=choices, v4_softmax_temperature=t_soft)
        p_smoothed = normalize(p * n_human + ALPHA)

        m = weighted_clr(p_smoothed, rel_w)
        m_norm = weighted_norm(m, rel_w)
        cosine = float(weighted_dot(h, m, rel_w) / (h_norm * m_norm)) if h_norm > 1e-12 and m_norm > 1e-12 else float("nan")
        cosine = min(1.0, max(-1.0, cosine)) if np.isfinite(cosine) else cosine

        angle = float(np.degrees(np.arccos(cosine))) if np.isfinite(cosine) else float("nan")

        diff = h - m
        total_sq = float(weighted_dot(diff, diff, rel_w))
        scale_sq = float((h_norm - m_norm) ** 2)
        direction_sq = float(2.0 * h_norm * m_norm * (1.0 - cosine)) if np.isfinite(cosine) else 0.0

        rows.append(
            {
                "mode": mode,
                "result_file": str(path.name),
                "geometry": "weighted_aitchison_human_reference",
                "human_norm": round(h_norm, 8),
                "model_norm": round(m_norm, 8),
                "scale_ratio_model_over_human": round(m_norm / h_norm, 8) if h_norm > 0 else float("nan"),
                "angle_deg": round(angle, 8),
                "cosine": round(cosine, 8),
                "aitchison_distance": round(float(np.sqrt(total_sq)), 8),
                "aitchison_distance_sq": round(total_sq, 8),
                "scale_component_sq": round(scale_sq, 8),
                "direction_component_sq": round(direction_sq, 8),
                "component_sum_sq": round(scale_sq + direction_sq, 8),
            }
        )

    ts = "results"
    csv_path = out_dir / f"aitchison_decomposition_{ts}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    x = np.arange(len(rows))
    axes[0].bar(x, [float(r["angle_deg"]) for r in rows], color="#4C78A8", alpha=0.9)
    axes[0].set_xticks(x, [r["mode"] for r in rows])
    axes[0].set_ylabel("degrees")
    axes[0].set_title("Direction difference (angle)")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - 0.18, [float(r["scale_component_sq"]) for r in rows], width=0.36, label="scale", color="#F58518", alpha=0.9)
    axes[1].bar(x + 0.18, [float(r["direction_component_sq"]) for r in rows], width=0.36, label="direction", color="#54A24B", alpha=0.9)
    axes[1].set_xticks(x, [r["mode"] for r in rows])
    axes[1].set_title("Aitchison sq decomposition")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    png_path = out_dir / f"aitchison_decomposition_{ts}.png"
    fig.savefig(png_path, dpi=220)
    plt.close(fig)

    print(csv_path)
    print(png_path)

    return {"summary": csv_path, "plot": png_path}

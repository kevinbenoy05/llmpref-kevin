"""Stage 6 measures the probability region reachable from mapped scores."""

from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np

from scripts.pipeline.context import aggregate_distribution



B_MIN = 1e-3
B_MAX = 30.0


def softmax(x: np.ndarray) -> np.ndarray:
    """Convert one utility vector into a normalized probability vector."""
    z = x - float(np.max(x))
    e = np.exp(z)
    return e / float(np.sum(e))


def nearest_tv_distances(targets: np.ndarray, reachable: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    """Find each target's nearest reachable point using bounded-memory chunks."""
    out = np.full(targets.shape[0], np.inf, dtype=float)
    for i in range(0, targets.shape[0], chunk_size):
        t = targets[i : i + chunk_size]
        for j in range(0, len(reachable), 512):
            d = 0.5 * np.abs(t[:, None, :] - reachable[None, j:j + 512, :]).sum(axis=2)
            out[i : i + chunk_size] = np.minimum(out[i : i + chunk_size], d.min(axis=1))
    return out


def simplex_pr_dimension(points: np.ndarray) -> tuple[float, int, np.ndarray]:
    """Estimate participation-ratio dimension and covariance eigenvalues."""
    cov = np.cov(points.T)
    evals = np.linalg.eigvalsh(cov)
    evals = np.maximum(evals, 0.0)
    evals = np.sort(evals)[::-1]
    s1 = float(np.sum(evals))
    s2 = float(np.sum(evals * evals))
    pr = (s1 * s1 / s2) if s2 > 0 else 0.0
    cumsum = np.cumsum(evals)
    d90 = int(np.searchsorted(cumsum, 0.9 * s1) + 1) if s1 > 0 else 0
    return pr, d90, evals


def run(ctx) -> dict:
    """Run stage 6 for one model using its stage-5 mapping artifact."""
    rng = np.random.default_rng(ctx.settings["analysis_seed"])

    out_dir = ctx.output_dir / "06_reachable_set"
    out_dir.mkdir(parents=True, exist_ok=True)

    choices = ctx.choices

    p3 = ctx.payloads["v3"]
    p4 = ctx.payloads["v4b"]

    t_soft = float(p4.get("config", {}).get("score_softmax_temperature", p4.get("config", {}).get("temperature", 1.0)))
    v3_dist = aggregate_distribution(p3, mode="v3", choices=choices, v4_softmax_temperature=t_soft)

    idx = {c: i for i, c in enumerate(choices)}
    score_rows = []
    weights = []
    for row in p4.get("results", []):
        scores = row.get("scores") if isinstance(row.get("scores"), dict) else row.get("raw_scores")
        if not isinstance(scores, dict):
            continue
        vec = np.zeros(len(choices), dtype=float)
        for c, j in idx.items():
            try:
                vec[j] = float(scores.get(c, 0.0))
            except Exception:
                vec[j] = 0.0
        score_rows.append(vec)
        weights.append(float(row.get("weight", 1.0) or 1.0))

    score_rows = np.asarray(score_rows, dtype=float)
    row_weights = np.asarray(weights, dtype=float)
    row_weights = row_weights / float(np.sum(row_weights))

    mapping_csv = ctx.mapping_file
    mx = []
    my = []
    with mapping_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mx.append(float(row["score"]))
            my.append(float(row["utility"]))
    xk = np.asarray(mx, dtype=float)
    yk = np.asarray(my, dtype=float)
    order = np.argsort(xk)
    xk = xk[order]
    yk = yk[order]

    lo = float(xk[0])
    hi = float(xk[-1])
    clamped = np.clip(score_rows, lo, hi)

    reachable = np.zeros((ctx.settings["n_maps"], len(choices)), dtype=float)
    for i in range(ctx.settings["n_maps"]):
        inc = rng.gamma(shape=1.0, scale=1.0, size=len(xk))
        y = np.cumsum(inc)
        y = (y - y.mean()) / (y.std() + 1e-12)
        b = np.exp(rng.uniform(np.log(B_MIN), np.log(B_MAX)))

        util_rows = np.empty_like(clamped)
        for j in range(clamped.shape[1]):
            util_rows[:, j] = b * np.interp(clamped[:, j], xk, y)
        mean_util = (row_weights[:, None] * util_rows).sum(axis=0)
        reachable[i] = softmax(mean_util)

    util_opt = np.empty_like(clamped)
    for j in range(clamped.shape[1]):
        util_opt[:, j] = np.interp(clamped[:, j], xk, yk)
    opt_dist = softmax((row_weights[:, None] * util_opt).sum(axis=0))

    raw_v4_dist = softmax((row_weights[:, None] * score_rows).sum(axis=0) / t_soft)

    reachable_aug = np.vstack([reachable, opt_dist[None, :], raw_v4_dist[None, :]])

    v3_nn = float(nearest_tv_distances(v3_dist[None, :], reachable_aug)[0])
    v4_nn = float(nearest_tv_distances(raw_v4_dist[None, :], reachable_aug)[0])

    rand_targets = rng.dirichlet(alpha=np.ones(len(choices), dtype=float), size=ctx.settings["n_rand_targets"])
    rand_nn = nearest_tv_distances(rand_targets, reachable_aug)
    rand_mean = float(np.mean(rand_nn))
    rand_sd = float(np.std(rand_nn, ddof=1))
    z_v3 = (v3_nn - rand_mean) / (rand_sd + 1e-12)
    p_v3 = (1.0 + float(np.sum(rand_nn <= v3_nn))) / (ctx.settings["n_rand_targets"] + 1.0)

    pr, d90, evals = simplex_pr_dimension(reachable_aug)

    ts = "results"
    summary_csv = out_dir / f"reachable_summary_{ts}.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "n_choices",
                "n_v4_rows",
                "n_maps",
                "n_rand_targets",
                "v3_nearest_reachable_tv",
                "v4_nearest_reachable_tv",
                "rand_nn_mean",
                "rand_nn_sd",
                "z_v3_vs_rand",
                "p_rand_nn_le_v3",
                "simplex_pr_dimension",
                "simplex_dim90",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "n_choices": len(choices),
                "n_v4_rows": int(score_rows.shape[0]),
                "n_maps": ctx.settings["n_maps"],
                "n_rand_targets": ctx.settings["n_rand_targets"],
                "v3_nearest_reachable_tv": round(v3_nn, 8),
                "v4_nearest_reachable_tv": round(v4_nn, 8),
                "rand_nn_mean": round(rand_mean, 8),
                "rand_nn_sd": round(rand_sd, 8),
                "z_v3_vs_rand": round(z_v3, 8),
                "p_rand_nn_le_v3": round(p_v3, 8),
                "simplex_pr_dimension": round(pr, 8),
                "simplex_dim90": int(d90),
            }
        )

    eig_csv = out_dir / f"reachable_simplex_eigenvalues_{ts}.csv"
    with eig_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "eigenvalue"])
        for i, ev in enumerate(evals, start=1):
            w.writerow([i, f"{float(ev):.12e}"])

    hist_png = out_dir / f"reachable_nn_hist_{ts}.png"
    plt.figure(figsize=(7.0, 4.4))
    plt.hist(rand_nn, bins=50, alpha=0.85, color="#4C78A8")
    plt.axvline(v3_nn, linestyle="--", linewidth=2.0, color="#F58518", label="v3")
    plt.axvline(v4_nn, linestyle=":", linewidth=2.0, color="#54A24B", label="v4")
    plt.title("Nearest TV to v4 reachable set")
    plt.xlabel("nearest TV distance")
    plt.ylabel("count")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(hist_png, dpi=220)
    plt.close()

    print(summary_csv)
    print(eig_csv)
    print(hist_png)

    return {"summary": summary_csv, "eigenvalues": eig_csv, "plot": hist_png}

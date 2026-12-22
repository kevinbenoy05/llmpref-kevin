"""Stage 4 measures agreement in preference direction across prompt styles."""

from __future__ import annotations

import csv

import numpy as np

from scripts.shared.math import compute_reliability_weights, weighted_clr, weighted_dot, weighted_norm
from scripts.pipeline.context import MODES, aggregate_distribution
from scripts.stages.s04_concentration.enclosing_cap import cap_area_fraction, cap_cos_radius, cap_geometry, cap_radius_deg



ALPHA = 0.5


def normalize(v: np.ndarray) -> np.ndarray:
    """Normalize a vector to unit mass for this stage's local calculations."""
    s = float(np.sum(v))
    return v / s


def direction_unit(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Return a vector with unit length under the reliability-weighted norm."""
    n = weighted_norm(v, w)
    if n <= 0:
        raise ValueError("zero weighted norm")
    return v / n


def observed_c_and_r(directions: list[np.ndarray], w: np.ndarray) -> tuple[float, float]:
    """Compute pairwise concentration C and resultant length R."""
    n = len(directions)
    dots = []
    for i in range(n):
        for j in range(i + 1, n):
            dots.append(weighted_dot(directions[i], directions[j], w))
    c = float((2.0 / (n * (n - 1.0))) * np.sum(np.asarray(dots, dtype=float)))
    mean_vec = sum(directions) / float(n)
    r = float(weighted_norm(mean_vec, w))
    return c, r


def null_directions(rng: np.random.Generator, reps: int, n_points: int, w: np.ndarray) -> np.ndarray:
    """Draw random unit directions (weighted norm) in the weighted CLR space."""
    d = w.size
    s = np.sqrt(w)
    s = s / np.linalg.norm(s)

    g = rng.normal(size=(reps, n_points, d))
    proj = np.sum(g * s[None, None, :], axis=2, keepdims=True)
    y = g - proj * s[None, None, :]
    yn = np.linalg.norm(y, axis=2, keepdims=True)
    yn = np.maximum(yn, 1e-12)
    y = y / yn
    return y / np.sqrt(w)[None, None, :]


def null_c_distribution(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Concentration C for each set of random directions from null_directions."""
    n_points = x.shape[1]
    dots = []
    for i in range(n_points):
        for j in range(i + 1, n_points):
            dots.append(np.sum(w[None, :] * x[:, i, :] * x[:, j, :], axis=1))
    return (2.0 / (n_points * (n_points - 1.0))) * np.sum(np.stack(dots, axis=1), axis=1)


def weighted_gram(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted dot products between the points of each set: shape (..., n, n)."""
    return np.einsum("...id,d,...jd->...ij", x, w, x)


def run(ctx) -> dict:
    """Run stage 4 for one model and return concentration artifacts."""
    choices = ctx.choices
    profiles = ctx.human_profiles
    human_probs = ctx.human_distribution
    human_counts = np.array([float(p["Weight"]) for p in profiles], dtype=float)
    n_human = float(np.sum(human_counts))
    if n_human <= 0:
        raise ValueError("Human sample size must be positive")

    out_dir = ctx.output_dir / "04_weighted_aitchison_concentration"
    out_dir.mkdir(parents=True, exist_ok=True)

    payloads = ctx.payloads

    t_soft = float(payloads["v4b"].get("config", {}).get("score_softmax_temperature", payloads["v4b"].get("config", {}).get("temperature", 1.0)))
    dists = {
        "v3o": aggregate_distribution(payloads["v3o"], "v3o", choices, t_soft),
        "v3": aggregate_distribution(payloads["v3"], "v3", choices, t_soft),
        "v4b": aggregate_distribution(payloads["v4b"], "v4b", choices, t_soft),
    }

    # Use human distribution as reference for reliability weights.
    ref_probs = human_probs
    ref_smoothed = normalize(ref_probs * n_human + ALPHA)
    w = compute_reliability_weights(ref_smoothed, n_human)

    vectors = {}
    for mode in ["v3o", "v3", "v4b"]:
        p = normalize(dists[mode] * n_human + ALPHA)
        vectors[mode] = weighted_clr(p, w)

    # Uniform distributions have no direction. Report an undefined statistic,
    # rather than aborting all subsequent analyses or inventing a direction.
    if any(weighted_norm(vectors[m], w) <= 1e-12 for m in MODES):
        c_obs, r_obs = float("nan"), float("nan")
        cap_cos_obs = float("nan")
    else:
        dirs = [direction_unit(vectors[m], w) for m in MODES]
        c_obs, r_obs = observed_c_and_r(dirs, w)
        cap_cos_obs = float(cap_cos_radius(weighted_gram(np.stack(dirs), w)))

    rng = np.random.default_rng(ctx.settings["analysis_seed"])
    null_x = null_directions(rng, ctx.settings["mc_reps"], 3, w)
    null_c = null_c_distribution(null_x, w)
    null_mean = float(np.mean(null_c))
    null_sd = float(np.std(null_c, ddof=1))
    z = (c_obs - null_mean) / (null_sd + 1e-12)
    p_right = float(np.mean(null_c >= c_obs)) if np.isfinite(c_obs) else float("nan")

    # Smallest enclosing cap of the three directions on a 3D sphere, and the
    # same statistic for random directions (smaller area = tighter agreement).
    cap_area_obs = float(cap_area_fraction(cap_cos_obs))
    cap_radius_obs = float(cap_radius_deg(cap_cos_obs))
    null_area = cap_area_fraction(cap_cos_radius(weighted_gram(null_x, w)))
    null_area_mean = float(np.mean(null_area))
    p_left_area = float(np.mean(null_area <= cap_area_obs)) if np.isfinite(cap_area_obs) else float("nan")

    ts = "results"
    csv_path = out_dir / f"weighted_aitchison_concentration_{ts}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "modes",
                "observed_c",
                "observed_r",
                "null_mean_c",
                "null_sd_c",
                "z_sigma",
                "p_right_tail",
                "mc_reps",
                "cap_radius_deg",
                "cap_area_pct",
                "null_mean_cap_area_pct",
                "p_left_tail_cap_area",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "modes": "v3o,v3,v4b",
                "observed_c": round(c_obs, 8),
                "observed_r": round(r_obs, 8),
                "null_mean_c": round(null_mean, 8),
                "null_sd_c": round(null_sd, 8),
                "z_sigma": round(z, 8),
                "p_right_tail": round(p_right, 8),
                "mc_reps": ctx.settings["mc_reps"],
                "cap_radius_deg": round(cap_radius_obs, 8),
                "cap_area_pct": round(100.0 * cap_area_obs, 8),
                "null_mean_cap_area_pct": round(100.0 * null_area_mean, 8),
                "p_left_tail_cap_area": round(p_left_area, 8),
            }
        )

    weights_csv = out_dir / f"weighted_aitchison_weights_{ts}.csv"
    with weights_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["choice", "weight", "ref_prob_human"])
        for c, wi, pi in zip(choices, w, ref_probs):
            writer.writerow([c, f"{float(wi):.10f}", f"{float(pi):.10f}"])

    # The three dots and the cap centre in 3D coordinates, for drawing the sphere.
    points_csv = out_dir / f"weighted_aitchison_sphere_points_{ts}.csv"
    with points_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["point", "x", "y", "z"])
        if np.isfinite(cap_cos_obs):
            coords, centre, _ = cap_geometry(np.stack(dirs) * np.sqrt(w)[None, :])
            for name, xyz in [*zip(MODES, coords), ("cap_centre", centre)]:
                writer.writerow([name, *(f"{float(v):.10f}" for v in xyz)])

    print(csv_path)
    print(weights_csv)
    print(points_csv)

    return {"summary": csv_path, "weights": weights_csv, "sphere_points": points_csv}

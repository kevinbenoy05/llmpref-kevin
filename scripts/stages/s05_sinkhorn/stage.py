"""Stage 5 fits and visualizes a monotone score-to-utility mapping."""

from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.shared.math import score_percentiles



EPS = 0.03
ADAM_LR = 0.04
LAMBDA_SMOOTH = 3e-3
LAMBDA_SCALE = 5e-4
B_MIN = 1e-3
B_MAX = 30.0


def normalize_np(v: np.ndarray) -> np.ndarray:
    """Normalize a NumPy mass vector and reject non-positive totals."""
    s = float(v.sum())
    if s <= 0:
        raise ValueError("non-positive mass")
    return v / s


def collect_v3_prob_set(payload: dict, choices: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Collect valid stage-1 probability responses and respondent weights."""
    idx = {c: i for i, c in enumerate(choices)}
    arr = []
    wts = []
    for row in payload.get("results", []):
        probs = row.get("probabilities")
        if not isinstance(probs, dict):
            continue
        vec = np.zeros(len(choices), dtype=float)
        mass = 0.0
        for k, v in probs.items():
            ck = k
            if ck not in idx:
                continue
            try:
                fv = float(v)
            except Exception:
                continue
            if fv > 0:
                vec[idx[ck]] += fv
                mass += fv
        if mass <= 0:
            continue
        arr.append(vec / mass)
        wts.append(float(row.get("weight", 1.0) or 1.0))
    if not arr:
        raise ValueError("no valid v3 probability rows")
    return np.vstack(arr), normalize_np(np.asarray(wts, dtype=float))


def collect_v4_scores(payload: dict, choices: list[str]) -> tuple[np.ndarray, np.ndarray, float]:
    """Collect valid stage-1 score responses, weights, and score temperature."""
    idx = {c: i for i, c in enumerate(choices)}
    arr = []
    wts = []
    for row in payload.get("results", []):
        scores = row.get("scores") if isinstance(row.get("scores"), dict) else row.get("raw_scores")
        if not isinstance(scores, dict):
            continue
        vec = np.zeros(len(choices), dtype=float)
        for c, j in idx.items():
            try:
                vec[j] = float(scores.get(c, 0.0))
            except Exception:
                vec[j] = 0.0
        arr.append(vec)
        wts.append(float(row.get("weight", 1.0) or 1.0))
    if not arr:
        raise ValueError("no valid v4 score rows")
    t = float(payload["config"]["softmax_temperature"])
    return np.vstack(arr), normalize_np(np.asarray(wts, dtype=float)), t


def pairwise_sq_l2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return the pairwise squared Euclidean costs used by Sinkhorn loss."""
    x2 = (x * x).sum(dim=1, keepdim=True)
    y2 = (y * y).sum(dim=1, keepdim=True).T
    return torch.clamp(x2 + y2 - 2.0 * (x @ y.T), min=0.0)


def sinkhorn_ot_cost(a: torch.Tensor, b: torch.Tensor, cost: torch.Tensor, eps: float, n_iters: int) -> torch.Tensor:
    """Compute entropic optimal-transport cost through Sinkhorn iterations."""
    k = torch.exp(-cost / eps)
    u = torch.ones_like(a)
    v = torch.ones_like(b)
    tiny = 1e-12
    for _ in range(n_iters):
        u = a / torch.clamp(k @ v, min=tiny)
        v = b / torch.clamp(k.T @ u, min=tiny)
    pi = (u.unsqueeze(1) * k) * v.unsqueeze(0)
    return torch.sum(pi * cost)


def sinkhorn_divergence(p: torch.Tensor, a: torch.Tensor, q: torch.Tensor, b: torch.Tensor, eps: float, n_iters: int) -> torch.Tensor:
    """Compute debiased Sinkhorn divergence between two weighted point sets."""
    c_pq = pairwise_sq_l2(p, q)
    c_pp = pairwise_sq_l2(p, p)
    c_qq = pairwise_sq_l2(q, q)
    ot_pq = sinkhorn_ot_cost(a, b, c_pq, eps, n_iters)
    ot_pp = sinkhorn_ot_cost(a, a, c_pp, eps, n_iters)
    ot_qq = sinkhorn_ot_cost(b, b, c_qq, eps, n_iters)
    return ot_pq - 0.5 * ot_pp - 0.5 * ot_qq


def build_mapping(knots: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """Build monotone utility values at fixed score knots."""
    inc = torch.nn.functional.softplus(eta) + 1e-6
    y = torch.cat([torch.zeros(1, dtype=eta.dtype), torch.cumsum(inc, dim=0)])
    y = y - y.mean()
    y = y / torch.sqrt((y * y).mean() + 1e-12)
    return y


def interp_piecewise(scores: torch.Tensor, knots: torch.Tensor, knot_vals: torch.Tensor) -> torch.Tensor:
    """Interpolate score utilities along the learned piecewise-linear map."""
    n_knots = int(knots.shape[0])
    dx = float(knots[1] - knots[0])
    idx = torch.clamp(((scores - knots[0]) / dx).long(), min=0, max=n_knots - 2)
    left = knots[idx]
    t = torch.clamp((scores - left) / dx, min=0.0, max=1.0)
    return (1.0 - t) * knot_vals[idx] + t * knot_vals[idx + 1]


def probs_from_scores(scores: torch.Tensor, knots: torch.Tensor, eta: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Convert raw score rows into probabilities through the learned mapping."""
    y = build_mapping(knots, eta)
    b = B_MIN + (B_MAX - B_MIN) * torch.sigmoid(beta)
    util = b * interp_piecewise(scores, knots, y)
    return torch.softmax(util, dim=1)


def mapping_regularizers(knots: torch.Tensor, eta: torch.Tensor, beta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return smoothness and scale penalties for mapping optimization."""
    y = build_mapping(knots, eta)
    d2 = y[2:] - 2.0 * y[1:-1] + y[:-2]
    smooth = torch.sum(d2 * d2)
    b = B_MIN + (B_MAX - B_MIN) * torch.sigmoid(beta)
    scale_pen = torch.log(b + 1e-12) ** 2
    return smooth, scale_pen


def initial_eta(kind: str, n_intervals: int, rng: np.random.Generator) -> np.ndarray:
    """Create one reproducible initialization for monotone interval slopes."""
    if kind == "linear":
        return np.zeros(n_intervals, dtype=float)
    if kind == "smooth_random":
        raw = rng.normal(0.0, 0.5, size=n_intervals)
        kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=float)
        kernel = kernel / kernel.sum()
        # Match the demo's centered convolution while preserving the requested
        # parameter count even when the score range has fewer than 5 intervals.
        return np.convolve(raw, kernel, mode="full")[2:2 + n_intervals]
    c = rng.uniform(0.25, 0.75)
    t = rng.uniform(0.06, 0.2)
    mids = np.linspace(0.0, 1.0, n_intervals)
    bump = -((mids - c) ** 2) / (2 * t * t)
    return bump - bump.mean()


def baseline_row_probs(scores_np: np.ndarray, temp: float) -> np.ndarray:
    """Convert score rows with the original softmax rule for comparison."""
    logits = (scores_np - np.max(scores_np, axis=1, keepdims=True)) / temp
    ex = np.exp(logits)
    return ex / np.sum(ex, axis=1, keepdims=True)


def optimize(ctx):
    """Fit the stage-5 mapping and return parameters plus training history."""
    p3 = ctx.payloads["v3"]
    p4 = ctx.payloads["v4b"]

    choices = ctx.choices

    q_np, b_np = collect_v3_prob_set(p3, choices)
    s_np, a_np, t_gen = collect_v4_scores(p4, choices)

    dtype = torch.float64
    dev = torch.device("cpu")
    q = torch.tensor(q_np, dtype=dtype, device=dev)
    b = torch.tensor(b_np, dtype=dtype, device=dev)
    scores = torch.tensor(s_np, dtype=dtype, device=dev)
    a = torch.tensor(a_np, dtype=dtype, device=dev)

    s_min = float(np.floor(np.min(s_np)))
    s_max = float(np.ceil(np.max(s_np)))
    if s_max <= s_min:
        s_max = s_min + 1.0
    knots_np = np.linspace(s_min, s_max, int(round(s_max - s_min)) + 1)
    if len(knots_np) < 3:
        knots_np = np.linspace(s_min, s_max, 5)

    knots = torch.tensor(knots_np, dtype=dtype, device=dev)
    n_intervals = int(knots.shape[0] - 1)

    p_base_np = baseline_row_probs(s_np, t_gen)
    p_base = torch.tensor(p_base_np, dtype=dtype, device=dev)
    baseline_sink = float(sinkhorn_divergence(p_base, a, q, b, eps=EPS, n_iters=ctx.settings["sinkhorn_iters"]).detach())

    rng = np.random.default_rng(ctx.settings["analysis_seed"])
    init_kinds = ["linear", "smooth_random", "single_bump", "single_bump"]

    history_rows = []
    best = None
    best_state = None

    for restart_id in range(ctx.settings["restarts"]):
        kind = init_kinds[restart_id % len(init_kinds)]
        eta = torch.tensor(initial_eta(kind, n_intervals, rng), dtype=dtype, device=dev, requires_grad=True)
        beta = torch.tensor(np.array([0.0]), dtype=dtype, device=dev, requires_grad=True)
        params = [eta, beta]

        opt = torch.optim.Adam(params, lr=ADAM_LR)
        for step in range(ctx.settings["adam_steps"]):
            opt.zero_grad()
            p = probs_from_scores(scores, knots, eta, beta)
            sink = sinkhorn_divergence(p, a, q, b, eps=EPS, n_iters=ctx.settings["sinkhorn_iters"])
            smooth, scale_pen = mapping_regularizers(knots, eta, beta)
            loss = sink + LAMBDA_SMOOTH * smooth + LAMBDA_SCALE * scale_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            opt.step()

            if (step + 1) % 40 == 0 or step == 0 or step + 1 == ctx.settings["adam_steps"]:
                history_rows.append(
                    {
                        "restart_id": restart_id,
                        "phase": "adam",
                        "step": step + 1,
                        "loss": round(float(loss.detach()), 10),
                        "sinkhorn_div": round(float(sink.detach()), 10),
                        "smooth_penalty": round(float(smooth.detach()), 10),
                        "init_kind": kind,
                    }
                )

        lb = torch.optim.LBFGS(
            params,
            max_iter=ctx.settings["lbfgs_steps"],
            history_size=40,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
        )

        def closure() -> torch.Tensor:
            """Recompute the differentiable objective for one LBFGS step."""
            lb.zero_grad()
            p = probs_from_scores(scores, knots, eta, beta)
            sink = sinkhorn_divergence(p, a, q, b, eps=EPS, n_iters=ctx.settings["sinkhorn_iters"])
            smooth, scale_pen = mapping_regularizers(knots, eta, beta)
            loss = sink + LAMBDA_SMOOTH * smooth + LAMBDA_SCALE * scale_pen
            loss.backward()
            return loss

        lb.step(closure)

        with torch.no_grad():
            p_final = probs_from_scores(scores, knots, eta, beta)
            sink_final = float(sinkhorn_divergence(p_final, a, q, b, eps=EPS, n_iters=ctx.settings["sinkhorn_iters"]))
            smooth_final, scale_final = mapping_regularizers(knots, eta, beta)
            loss_final = sink_final + LAMBDA_SMOOTH * float(smooth_final) + LAMBDA_SCALE * float(scale_final)
            y = build_mapping(knots, eta).detach().cpu().numpy()
            b_scale = float((B_MIN + (B_MAX - B_MIN) * torch.sigmoid(beta)).detach().cpu().numpy()[0])

        cur = {
            "restart_id": restart_id,
            "init_kind": kind,
            "loss": loss_final,
            "sinkhorn_div": sink_final,
            "smooth_penalty": float(smooth_final),
            "scale_b": b_scale,
            "y": y.copy(),
            "knots": knots_np.copy(),
        }

        history_rows.append(
            {
                "restart_id": restart_id,
                "phase": "lbfgs_final",
                "step": ctx.settings["lbfgs_steps"],
                "loss": round(float(loss_final), 10),
                "sinkhorn_div": round(float(sink_final), 10),
                "smooth_penalty": round(float(smooth_final), 10),
                "init_kind": kind,
            }
        )

        if best is None or cur["loss"] < best["loss"]:
            best = cur
            best_state = (eta.detach().clone(), beta.detach().clone())

    assert best is not None and best_state is not None

    with torch.no_grad():
        eta_best, beta_best = best_state
        p_best = probs_from_scores(scores, knots, eta_best, beta_best).detach().cpu().numpy()

    mean_q = (b_np[:, None] * q_np).sum(axis=0)
    mean_base = (a_np[:, None] * p_base_np).sum(axis=0)
    mean_best = (a_np[:, None] * p_best).sum(axis=0)

    tv_base = 0.5 * float(np.sum(np.abs(mean_base - mean_q)))
    tv_opt = 0.5 * float(np.sum(np.abs(mean_best - mean_q)))

    summary = {
        "category": ctx.category,
        "n_v4_rows": int(s_np.shape[0]),
        "n_v3_rows": int(q_np.shape[0]),
        "n_choices": int(s_np.shape[1]),
        "score_min": float(s_min),
        "score_max": float(s_max),
        "baseline_sinkhorn_div": baseline_sink,
        "optimized_sinkhorn_div": float(best["sinkhorn_div"]),
        "sinkhorn_improvement": baseline_sink - float(best["sinkhorn_div"]),
        "baseline_mean_tv_to_v3_mean": tv_base,
        "optimized_mean_tv_to_v3_mean": tv_opt,
        "mean_tv_improvement": tv_base - tv_opt,
        "best_restart_id": int(best["restart_id"]),
        "best_init_kind": str(best["init_kind"]),
        "best_scale_b": float(best["scale_b"]),
    }

    mapping_rows = []
    flat_scores = s_np.reshape(-1)
    pct = score_percentiles(flat_scores, best["knots"])
    for x, y, p in zip(best["knots"], best["scale_b"] * best["y"], pct):
        mapping_rows.append(
            {
                "score": round(float(x), 6),
                "utility": round(float(y), 10),
                "score_percentile": round(float(p), 6),
                "scale_b": round(float(best["scale_b"]), 10),
            }
        )

    return summary, history_rows, np.array(mapping_rows, dtype=object), best["knots"], best["scale_b"] * best["y"]


def run(ctx) -> dict:
    """Run stage 5 for one model and write mapping, history, and plot artifacts."""
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    out_dir = ctx.output_dir / "05_sinkhorn"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, history_rows, mapping_arr, x, y = optimize(ctx)

    ts = "results"
    summary_csv = out_dir / f"sinkhorn_summary_{ts}.csv"
    history_csv = out_dir / f"sinkhorn_training_history_{ts}.csv"
    mapping_csv = out_dir / f"sinkhorn_mapping_curve_{ts}.csv"

    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    with history_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    mapping_rows = [dict(row) for row in list(mapping_arr)]
    with mapping_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mapping_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mapping_rows)

    pct = np.array([float(r["score_percentile"]) for r in mapping_rows], dtype=float)
    util = np.array([float(r["utility"]) for r in mapping_rows], dtype=float)

    # Combined figure with both x-axes for quick comparison.
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    fig.suptitle(
        f"{ctx.category} / {ctx.label}: Sinkhorn score -> utility mapping",
        fontsize=12,
        y=1.02,
    )

    axes[0].plot(x, y, marker="o", color="#1f77b4", linewidth=2.4, markersize=4.2)
    axes[0].fill_between(x, y, np.min(y), color="#1f77b4", alpha=0.08)
    axes[0].axhline(0.0, color="#444444", linewidth=1.0, alpha=0.8)
    axes[0].set_title("Raw score x-axis")
    axes[0].set_xlabel("v4b score")
    axes[0].set_ylabel("mapped utility")
    axes[0].set_xticks(np.arange(int(np.min(x)), int(np.max(x)) + 1, 1))
    axes[0].grid(alpha=0.25, linestyle=":")

    axes[1].plot(pct, util, marker="o", color="#d62728", linewidth=2.4, markersize=4.2)
    axes[1].fill_between(pct, util, np.min(util), color="#d62728", alpha=0.08)
    axes[1].axhline(0.0, color="#444444", linewidth=1.0, alpha=0.8)
    axes[1].set_title("Percentile x-axis")
    axes[1].set_xlabel("score percentile P(score <= s)")
    axes[1].set_ylabel("mapped utility")
    axes[1].set_xlim(-1.0, 101.0)
    axes[1].set_xticks(np.arange(0, 101, 10))
    axes[1].grid(alpha=0.25, linestyle=":")

    improve = float(summary["sinkhorn_improvement"])
    base_sink = float(summary["baseline_sinkhorn_div"])
    opt_sink = float(summary["optimized_sinkhorn_div"])
    tv_base = float(summary["baseline_mean_tv_to_v3_mean"])
    tv_opt = float(summary["optimized_mean_tv_to_v3_mean"])
    fig.text(
        0.5,
        -0.02,
        (
            f"Sinkhorn div: {base_sink:.4f} -> {opt_sink:.4f}  "
            f"(improve {improve:+.4f})   |   "
            f"Mean TV to v3: {tv_base:.4f} -> {tv_opt:.4f}"
        ),
        ha="center",
        fontsize=10,
    )

    fig.tight_layout()
    png_path = out_dir / f"sinkhorn_mapping_{ts}.png"
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    # Publication-friendly single panel focused on percentile axis.
    single_png = out_dir / f"sinkhorn_mapping_percentile_focus_{ts}.png"
    fig2, ax2 = plt.subplots(figsize=(7.8, 4.8))
    ax2.plot(pct, util, marker="o", color="#d62728", linewidth=2.6, markersize=4.8)
    ax2.fill_between(pct, util, np.min(util), color="#d62728", alpha=0.10)
    ax2.axhline(0.0, color="#333333", linewidth=1.0, alpha=0.85)
    ax2.set_title("Optimized mapping: score percentile -> utility")
    ax2.set_xlabel("score percentile P(score <= s)")
    ax2.set_ylabel("mapped utility")
    ax2.set_xlim(-1.0, 101.0)
    ax2.set_xticks(np.arange(0, 101, 10))
    ax2.grid(alpha=0.25, linestyle=":")
    ax2.text(
        0.02,
        0.03,
        f"sinkhorn improve {improve:+.4f}",
        transform=ax2.transAxes,
        fontsize=10,
        bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.9},
    )
    fig2.tight_layout()
    fig2.savefig(single_png, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print(summary_csv)
    print(history_csv)
    print(mapping_csv)
    print(png_path)
    print(single_png)

    return {"summary": summary_csv, "history": history_csv, "mapping": mapping_csv, "plot": png_path, "percentile_plot": single_png}

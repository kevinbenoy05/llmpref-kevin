"""Numerical helpers shared by analysis stages 2 through 6."""
import math
import numpy as np

def normalize(v):
    """Normalize finite nonnegative mass to sum to one."""
    v = np.asarray(v, dtype=float)
    total = float(v.sum())
    if not np.all(np.isfinite(v)) or np.any(v < 0) or total <= 0:
        raise ValueError("Expected finite nonnegative mass with positive sum")
    return v / total

def entropy_bits(p: np.ndarray) -> float:
    """Compute Shannon entropy in bits for a probability vector."""
    p = normalize(np.asarray(p, dtype=float))
    m = p > 0
    return float(-np.sum(p[m] * np.log2(p[m])))


def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Compute total-variation distance between aligned distributions."""
    return 0.5 * float(np.abs(p - q).sum())


def js_divergence(p: np.ndarray, q: np.ndarray, *, base: float = math.e) -> float:
    """Compute Jensen-Shannon divergence using the requested logarithm base."""
    p = normalize(np.asarray(p, dtype=float))
    q = normalize(np.asarray(q, dtype=float))
    m = 0.5 * (p + q)
    log_base = math.log(base)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        """Compute the finite-support KL term used by this JS divergence."""
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * (np.log(a[mask] / b[mask]) / log_base)))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def js_distance(p: np.ndarray, q: np.ndarray, *, base: float = 2.0) -> float:
    """Compute the square-root Jensen-Shannon distance."""
    div = js_divergence(p, q, base=base)
    return float(np.sqrt(max(div, 0.0)))


def hellinger_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Hellinger distance between aligned distributions."""
    p = normalize(np.asarray(p, dtype=float))
    q = normalize(np.asarray(q, dtype=float))
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


def clr(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return the ordinary centered log-ratio transform."""
    p = normalize(np.asarray(p, dtype=float))
    lp = np.log(p + eps)
    return lp - float(np.mean(lp))


def weighted_clr(p: np.ndarray, w: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return a reliability-weighted centered log-ratio transform."""
    p = normalize(np.asarray(p, dtype=float))
    w = normalize(np.asarray(w, dtype=float))
    lp = np.log(p + eps)
    return lp - float(np.dot(w, lp))


def weighted_dot(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    """Compute the reliability-weighted dot product."""
    return float(np.dot(w, a * b))


def weighted_norm(a: np.ndarray, w: np.ndarray) -> float:
    """Compute the norm induced by the reliability-weighted dot product."""
    return float(np.sqrt(max(weighted_dot(a, a, w), 0.0)))


def compute_reliability_weights(ref_probs: np.ndarray, n_ref: float, variance_floor: float = 1e-18) -> np.ndarray:
    """Estimate normalized inverse-variance weights from the human reference."""
    h = normalize(np.asarray(ref_probs, dtype=float))
    d = h.size
    sigma = (np.diag(h) - np.outer(h, h)) / max(n_ref, 1.0)
    inv_h = 1.0 / np.clip(h, 1e-15, None)
    j_identity = np.diag(inv_h)
    j_mean = np.ones((d, 1)) @ ((1.0 / (d * np.clip(h, 1e-15, None))).reshape(1, d))
    jacobian = j_identity - j_mean
    v_clr = jacobian @ sigma @ jacobian.T
    variances = np.clip(np.diag(v_clr), variance_floor, None)
    inv_var = 1.0 / variances
    return normalize(inv_var)


def score_percentiles(all_scores: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Locate mapping knots as percentiles of all observed score values."""
    sorted_scores = np.sort(np.asarray(all_scores, dtype=float))
    ranks = np.searchsorted(sorted_scores, knots, side="right") / float(sorted_scores.size)
    return 100.0 * ranks

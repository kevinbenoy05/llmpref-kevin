"""Smallest spherical cap enclosing three preference directions.

Each elicitation format gives one unit direction. Any three directions lie in a
3D subspace, so they sit on an ordinary 3D unit sphere with every angle between
them preserved. The smallest cap (circle) on that sphere holding all three dots
measures how far the formats disagree about preference structure; its area as
a share of the sphere is (1 - cos r) / 2 for angular radius r.

Only the dots' pairwise dot products are needed, so the 3D coordinates are
never built explicitly. All functions accept a batch of Gram matrices so the
same code serves the observed dots and the Monte Carlo null.
"""

from __future__ import annotations

import numpy as np


def cap_cos_radius(gram: np.ndarray) -> np.ndarray:
    """Return cos(angular radius) of the smallest cap for each 3x3 Gram matrix.

    The smallest cap is either:
    - the cap whose diameter is the farthest pair (when it also holds the
      third dot); for pair (a, b) this happens when g_ac + g_bc >= 1 + g_ab,
      and then cos(r) = sqrt((1 + g_ab) / 2); or
    - the cap through all three dots, centred on the point equally far from
      each; then cos(r) = 1 / sqrt(1' G^-1 1).
    If the dots lie on one great circle and the first case fails, they cover
    more than half of it, so the cap is a hemisphere (cos(r) = 0).
    """
    g = np.clip(np.asarray(gram, dtype=float), -1.0, 1.0)
    single = g.ndim == 2
    if single:
        g = g[None]

    pairs = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
    pair_dots = np.stack([g[:, i, j] for i, j, _ in pairs], axis=1)
    farthest = np.argmin(pair_dots, axis=1)
    rows = np.arange(g.shape[0])
    idx = np.asarray(pairs)[farthest]
    g_ab = g[rows, idx[:, 0], idx[:, 1]]
    g_ac = g[rows, idx[:, 0], idx[:, 2]]
    g_bc = g[rows, idx[:, 1], idx[:, 2]]

    covers_third = g_ac + g_bc >= 1.0 + g_ab - 1e-12
    cos_r = np.sqrt(np.clip((1.0 + g_ab) / 2.0, 0.0, 1.0))

    circum = ~covers_third
    if np.any(circum):
        gc = g[circum]
        det = np.linalg.det(gc)
        solvable = det > 1e-12
        cos_circum = np.zeros(gc.shape[0])
        if np.any(solvable):
            ones = np.ones((int(solvable.sum()), 3, 1))
            alpha = np.linalg.solve(gc[solvable], ones)
            total = np.sum(alpha, axis=(1, 2))
            cos_circum[solvable] = 1.0 / np.sqrt(np.maximum(total, 1.0))
        cos_r[circum] = cos_circum

    return cos_r[0] if single else cos_r


def cap_geometry(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Place three Euclidean unit vectors on an ordinary 3D sphere.

    Returns (coords, centre, cos_r): the three dots as rows of 3D coordinates
    (exact; all angles preserved), the smallest cap's centre, and cos(radius).
    Used for drawing; the statistics come from cap_cos_radius alone.
    """
    points = np.asarray(points, dtype=float)
    q, _ = np.linalg.qr(points.T)
    coords = points @ q
    coords /= np.linalg.norm(coords, axis=1, keepdims=True)
    gram = np.clip(coords @ coords.T, -1.0, 1.0)
    cos_r = float(cap_cos_radius(gram))

    pairs = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
    i, j, k = min(pairs, key=lambda p: gram[p[0], p[1]])
    if gram[i, k] + gram[j, k] >= 1.0 + gram[i, j] - 1e-12:
        centre = coords[i] + coords[j]
    elif np.linalg.det(gram) > 1e-12:
        centre = np.linalg.solve(gram, np.ones(3)) @ coords
    else:
        centre = np.cross(coords[1] - coords[0], coords[2] - coords[0])
    norm = np.linalg.norm(centre)
    centre = centre / norm if norm > 0 else coords[0]
    return coords, centre, cos_r


def cap_area_fraction(cos_r: np.ndarray) -> np.ndarray:
    """Return the cap's area as a fraction of the full 3D sphere."""
    return (1.0 - np.asarray(cos_r, dtype=float)) / 2.0


def cap_radius_deg(cos_r: np.ndarray) -> np.ndarray:
    """Return the cap's angular radius in degrees."""
    return np.degrees(np.arccos(np.clip(cos_r, -1.0, 1.0)))

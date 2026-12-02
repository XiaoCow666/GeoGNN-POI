"""Geospatial distance calculation and density-adaptive score fusion utilities."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """Compute spherical great-circle distance in kilometers using Haversine formula.

    Supports scalar floats as well as NumPy arrays with standard broadcasting.
    """
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * (np.sin(dlon / 2.0) ** 2)
    )
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return EARTH_RADIUS_KM * c


def compute_adaptive_beta(
    alpha: float,
    user_density: float | np.ndarray,
    median_density: float = 1736.5,
) -> float | np.ndarray:
    """Compute density-adaptive decay exponent beta_eff(u).

    In hyper-dense urban cores (e.g. Midtown Manhattan), decay is steeper;
    in sparse outer boroughs, decay is gentler to avoid choking valid distant POIs.
    """
    d_arr = np.maximum(np.asarray(user_density, dtype=np.float64), 1.0)
    med = max(float(median_density), 1.0)
    ratio = np.power(np.log1p(d_arr) / np.log1p(med), 0.6)
    scale = np.clip(ratio, 0.65, 1.45)
    beta = float(alpha) * scale
    return float(beta) if np.ndim(user_density) == 0 else beta


def compute_geo_decay(
    distances_km: np.ndarray | float,
    mode: str = "powerlaw",
    alpha: float = 0.5,
    user_density: float | np.ndarray | None = None,
    median_density: float = 1736.5,
) -> np.ndarray | float:
    """Compute distance decay factor in [0, 1] given distance(s) in km.

    Modes:
        - 'exponential': exp(-alpha * d)
        - 'powerlaw': (1 + d) ** (-alpha)
        - 'gaussian': exp(-d^2 / (2 * sigma^2)), where sigma = max(alpha, 1e-4)
        - 'adaptive': (1 + d) ** (-beta_eff(u)), density-adaptive power-law decay
    """
    d = np.maximum(np.asarray(distances_km, dtype=np.float64), 0.0)
    if alpha <= 0 and mode == "gaussian":
        raise ValueError("alpha (sigma) must be positive for gaussian decay")

    if mode == "exponential":
        val = np.exp(-alpha * d)
    elif mode == "powerlaw":
        val = np.power(1.0 + d, -alpha)
    elif mode == "gaussian":
        sigma = max(float(alpha), 1e-4)
        val = np.exp(-(d ** 2) / (2.0 * (sigma ** 2)))
    elif mode == "adaptive":
        if user_density is None:
            beta = float(alpha)
        else:
            beta = compute_adaptive_beta(alpha, user_density, median_density)
            if np.ndim(beta) == 1 and d.ndim == 2:
                beta = beta[:, None]
        val = np.power(1.0 + d, -beta)
    else:
        raise ValueError(f"Unsupported decay mode: {mode}")

    return float(val) if np.ndim(distances_km) == 0 else val


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize a 1D or 2D array along the last axis to [0, 1]."""
    arr = np.asarray(scores, dtype=np.float64)
    s_min = np.min(arr, axis=-1, keepdims=True)
    s_max = np.max(arr, axis=-1, keepdims=True)
    denom = s_max - s_min
    safe_denom = np.where(denom > 1e-12, denom, 1.0)
    normed = (arr - s_min) / safe_denom
    return np.where(denom > 1e-12, normed, 0.0)


def compute_fused_scores(
    interest_scores: np.ndarray,
    distances_km: np.ndarray,
    mode: str = "powerlaw",
    alpha: float = 0.5,
    weight_geo: float = 0.18,
    fusion_type: str = "linear",
    user_density: float | np.ndarray | None = None,
    median_density: float = 1736.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse normalized interest scores with geographical distance decay.

    Returns:
        Tuple of (fused_scores, norm_interest, geo_decay).
    """
    norm_interest = minmax_normalize(interest_scores)
    geo_decay = np.asarray(
        compute_geo_decay(
            distances_km,
            mode=mode,
            alpha=alpha,
            user_density=user_density,
            median_density=median_density,
        ),
        dtype=np.float64,
    )

    w = float(np.clip(weight_geo, 0.0, 1.0))
    if fusion_type == "linear":
        fused = (1.0 - w) * norm_interest + w * geo_decay
    elif fusion_type == "multiplicative":
        fused = norm_interest * np.power(np.maximum(geo_decay, 1e-9), w)
    else:
        raise ValueError(f"Unsupported fusion_type: {fusion_type}")
    return fused, norm_interest, geo_decay

"""Shared PyTorch utilities for BPR sampling, multi-view graph construction, and seeding."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch
from scipy import sparse


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_bipartite_norm_adj(
    num_users: int,
    num_pois: int,
    train_pairs: np.ndarray,
    use_log_freq: bool = True,
) -> sparse.coo_matrix:
    """Build symmetric normalized User-POI bipartite adjacency matrix D^{-1/2} A D^{-1/2}."""
    n_total = num_users + num_pois
    # Count (user, poi) check-in frequency
    df_pairs = pd.DataFrame(train_pairs, columns=["u", "p"])
    grouped = df_pairs.groupby(["u", "p"], sort=False).size().reset_index(name="cnt")
    u_idx = grouped["u"].to_numpy(dtype=np.int64)
    p_idx = grouped["p"].to_numpy(dtype=np.int64) + num_users
    if use_log_freq:
        w = (1.0 + np.log1p(grouped["cnt"].to_numpy(dtype=np.float32))).astype(np.float32)
    else:
        w = np.ones(len(u_idx), dtype=np.float32)

    rows = np.concatenate([u_idx, p_idx])
    cols = np.concatenate([p_idx, u_idx])
    vals = np.concatenate([w, w])
    adj = sparse.csr_matrix((vals, (rows, cols)), shape=(n_total, n_total), dtype=np.float32)

    deg = np.asarray(adj.sum(axis=1)).ravel()
    d_inv_sqrt = np.zeros_like(deg, dtype=np.float32)
    nz = deg > 0
    d_inv_sqrt[nz] = np.power(deg[nz], -0.5)
    d_mat = sparse.diags(d_inv_sqrt)
    return (d_mat @ adj @ d_mat).tocoo()


def build_transition_adj(
    num_pois: int,
    train_df: pd.DataFrame,
    max_delta_sec: int = 6 * 3600,
) -> sparse.csr_matrix:
    """Build undirected POI-POI sequential transition graph from consecutive check-ins <= 6h."""
    edge_counts: dict[tuple[int, int], float] = {}
    sorted_df = train_df.sort_values(["user_idx", "timestamp"])
    users = sorted_df["user_idx"].to_numpy(dtype=np.int64)
    pois = sorted_df["poi_idx"].to_numpy(dtype=np.int64)
    times = sorted_df["timestamp"].to_numpy(dtype=np.int64)

    for i in range(1, len(users)):
        if users[i] == users[i - 1]:
            dt = times[i] - times[i - 1]
            p1, p2 = int(pois[i - 1]), int(pois[i])
            if p1 != p2 and 0 <= dt <= max_delta_sec:
                u, v = (p1, p2) if p1 < p2 else (p2, p1)
                edge_counts[(u, v)] = edge_counts.get((u, v), 0.0) + 1.0

    if not edge_counts:
        return sparse.csr_matrix((num_pois, num_pois), dtype=np.float32)

    rows, cols, vals = [], [], []
    for (u, v), c in edge_counts.items():
        w = float(np.log1p(c))
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([w, w])
    return sparse.csr_matrix(
        (np.array(vals, dtype=np.float32), (np.array(rows), np.array(cols))),
        shape=(num_pois, num_pois),
        dtype=np.float32,
    )


def build_poi_multiview_norm_adj(
    num_pois: int,
    spatial_adj: sparse.csr_matrix | None,
    transition_adj: sparse.csr_matrix | None,
    spatial_weight: float = 0.6,
    transition_weight: float = 0.4,
) -> sparse.coo_matrix:
    """Build symmetric normalized POI-POI graph combining spatial proximity and transitions."""
    adj = sparse.eye(num_pois, dtype=np.float32, format="csr") * 0.5
    if spatial_adj is not None:
        adj = adj + spatial_adj * float(spatial_weight)
    if transition_adj is not None:
        adj = adj + transition_adj * float(transition_weight)

    deg = np.asarray(adj.sum(axis=1)).ravel()
    d_inv_sqrt = np.zeros_like(deg, dtype=np.float32)
    nz = deg > 0
    d_inv_sqrt[nz] = np.power(deg[nz], -0.5)
    d_mat = sparse.diags(d_inv_sqrt)
    return (d_mat @ adj @ d_mat).tocoo()


def scipy_coo_to_torch_sparse(coo_mat: sparse.coo_matrix, device: torch.device) -> torch.Tensor:
    """Convert scipy COO matrix to PyTorch sparse COO tensor on target device."""
    indices = torch.tensor(
        np.vstack((coo_mat.row, coo_mat.col)).astype(np.int64),
        dtype=torch.long,
        device=device,
    )
    values = torch.tensor(coo_mat.data.astype(np.float32), dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, size=coo_mat.shape, device=device).coalesce()


def build_user_positive_sets(train_pairs: np.ndarray, num_users: int) -> list[set[int]]:
    """Build per-user set of positive POI indices for fast negative sampling."""
    pos_sets: list[set[int]] = [set() for _ in range(num_users)]
    for u, p in train_pairs:
        pos_sets[int(u)].add(int(p))
    return pos_sets


def sample_bpr_negatives(
    batch_users: np.ndarray,
    user_pos_sets: list[set[int]],
    num_pois: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one negative POI per user in batch, avoiding known positives."""
    neg = rng.integers(0, num_pois, size=len(batch_users), dtype=np.int64)
    for idx, u in enumerate(batch_users):
        pos = user_pos_sets[int(u)]
        while int(neg[idx]) in pos:
            neg[idx] = int(rng.integers(0, num_pois))
    return neg

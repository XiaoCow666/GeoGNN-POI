"""Pure PyTorch implementation of Node2Vec on the User-POI bipartite (+ optional spatial) graph."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from ml.models.common import get_device, set_seed


def _build_adj_list(
    num_users: int,
    num_pois: int,
    train_pairs: np.ndarray,
    spatial_adj: sparse.csr_matrix | None = None,
) -> list[np.ndarray]:
    """Build unweighted/unique neighbor arrays for fast random walks."""
    n_total = num_users + num_pois
    neighbors: list[set[int]] = [set() for _ in range(n_total)]
    for u, p in train_pairs:
        ui = int(u)
        pi = int(p) + num_users
        neighbors[ui].add(pi)
        neighbors[pi].add(ui)

    if spatial_adj is not None:
        sp_coo = spatial_adj.tocoo()
        for r, c in zip(sp_coo.row, sp_coo.col):
            ri = int(r) + num_users
            ci = int(c) + num_users
            if ri != ci:
                neighbors[ri].add(ci)

    return [np.array(sorted(s), dtype=np.int32) for s in neighbors]


def _generate_node2vec_walks(
    adj_list: list[np.ndarray],
    num_walks: int = 8,
    walk_length: int = 16,
    p: float = 1.0,
    q: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Generate second-order biased random walks (Node2Vec) across all nodes."""
    rng = np.random.default_rng(seed)
    n_nodes = len(adj_list)
    neighbor_sets = [set(arr.tolist()) for arr in adj_list]
    walks = []

    nodes = np.arange(n_nodes, dtype=np.int32)
    inv_p = 1.0 / p
    inv_q = 1.0 / q

    for _ in range(num_walks):
        rng.shuffle(nodes)
        for start in nodes:
            nbrs = adj_list[start]
            if len(nbrs) == 0:
                continue
            walk = [int(start)]
            # First step uniform
            curr = int(nbrs[rng.integers(0, len(nbrs))])
            walk.append(curr)

            for _step in range(2, walk_length):
                prev = walk[-2]
                curr = walk[-1]
                curr_nbrs = adj_list[curr]
                if len(curr_nbrs) == 0:
                    break
                if len(curr_nbrs) == 1:
                    walk.append(int(curr_nbrs[0]))
                    continue

                if p == 1.0 and q == 1.0:
                    nxt = int(curr_nbrs[rng.integers(0, len(curr_nbrs))])
                else:
                    prev_set = neighbor_sets[prev]
                    weights = np.empty(len(curr_nbrs), dtype=np.float64)
                    for idx, dst in enumerate(curr_nbrs):
                        if dst == prev:
                            weights[idx] = inv_p
                        elif int(dst) in prev_set:
                            weights[idx] = 1.0
                        else:
                            weights[idx] = inv_q
                    probs = weights / weights.sum()
                    nxt = int(curr_nbrs[rng.choice(len(curr_nbrs), p=probs)])
                walk.append(nxt)

            if len(walk) >= 2:
                walks.append(walk)

    # Convert to fixed-width array padded with -1 if any walk terminated early
    out = np.full((len(walks), walk_length), -1, dtype=np.int32)
    for i, w in enumerate(walks):
        out[i, : len(w)] = w
    return out


def _extract_skipgram_pairs(walks: np.ndarray, window_size: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Extract (center, context) pairs from random walks."""
    centers = []
    contexts = []
    n_walks, length = walks.shape
    for offset in range(1, window_size + 1):
        c1 = walks[:, : length - offset]
        t1 = walks[:, offset:]
        valid1 = (c1 >= 0) & (t1 >= 0)
        centers.append(c1[valid1])
        contexts.append(t1[valid1])
        centers.append(t1[valid1])
        contexts.append(c1[valid1])
    return np.concatenate(centers).astype(np.int64), np.concatenate(contexts).astype(np.int64)


def train_node2vec(
    num_users: int,
    num_pois: int,
    train_pairs: np.ndarray,
    spatial_adj: sparse.csr_matrix | None = None,
    embed_dim: int = 64,
    num_walks: int = 8,
    walk_length: int = 16,
    window_size: int = 3,
    p: float = 1.0,
    q: float = 0.5,
    epochs: int = 12,
    batch_size: int = 8192,
    num_negatives: int = 5,
    lr: float = 0.01,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train Node2Vec embeddings with PyTorch GPU Skip-Gram negative sampling."""
    set_seed(seed)
    device = get_device()
    n_total = num_users + num_pois

    adj_list = _build_adj_list(num_users, num_pois, train_pairs, spatial_adj=spatial_adj)
    walks = _generate_node2vec_walks(
        adj_list, num_walks=num_walks, walk_length=walk_length, p=p, q=q, seed=seed
    )
    centers_np, contexts_np = _extract_skipgram_pairs(walks, window_size=window_size)

    # Unigram^0.75 negative sampling distribution
    degrees = np.array([max(len(a), 1) for a in adj_list], dtype=np.float64)
    neg_probs = np.power(degrees, 0.75)
    neg_probs /= neg_probs.sum()
    neg_probs_t = torch.tensor(neg_probs, dtype=torch.float32, device=device)

    in_emb = nn.Embedding(n_total, embed_dim, device=device)
    out_emb = nn.Embedding(n_total, embed_dim, device=device)
    nn.init.xavier_uniform_(in_emb.weight)
    nn.init.xavier_uniform_(out_emb.weight)

    optimizer = torch.optim.Adam(list(in_emb.parameters()) + list(out_emb.parameters()), lr=lr)

    centers_t = torch.tensor(centers_np, dtype=torch.long, device=device)
    contexts_t = torch.tensor(contexts_np, dtype=torch.long, device=device)
    n_pairs = len(centers_np)

    loss_history: list[float] = []
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_pairs, device=device)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, n_pairs, batch_size):
            idx = perm[start : start + batch_size]
            c = centers_t[idx]
            pos = contexts_t[idx]
            neg = torch.multinomial(neg_probs_t, len(c) * num_negatives, replacement=True).view(
                len(c), num_negatives
            )

            v_c = in_emb(c)  # (B, D)
            v_pos = out_emb(pos)  # (B, D)
            v_neg = out_emb(neg)  # (B, K, D)

            pos_dot = (v_c * v_pos).sum(dim=-1)
            pos_loss = F.logsigmoid(pos_dot)

            neg_dot = torch.bmm(v_neg, v_c.unsqueeze(-1)).squeeze(-1)
            neg_loss = F.logsigmoid(-neg_dot).sum(dim=-1)

            loss = -(pos_loss + neg_loss).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        loss_history.append(round(avg_loss, 5))
        if epoch % 3 == 0 or epoch == epochs:
            print(f"  [Node2Vec] Epoch {epoch:02d}/{epochs} | SkipGram Loss: {avg_loss:.4f}")

    with torch.no_grad():
        emb = in_emb.weight.detach().cpu().numpy().astype(np.float32)

    return emb[:num_users], emb[num_users:], loss_history

"""Pure PyTorch Distance-Biased GraphSAGE with Category Features & Collaborative Residual."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from ml.models.common import (
    build_bipartite_norm_adj,
    build_poi_multiview_norm_adj,
    build_user_positive_sets,
    get_device,
    sample_bpr_negatives,
    scipy_coo_to_torch_sparse,
    set_seed,
)


class SAGEConvLayer(nn.Module):
    """Inductive GraphSAGE mean-aggregator layer: W_self * h_v + W_neigh * Mean(h_N(v))."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.eye_(self.lin_self.weight)
        nn.init.xavier_uniform_(self.lin_neigh.weight, gain=0.5)

    def forward(self, x: torch.Tensor, row_norm_adj: torch.Tensor) -> torch.Tensor:
        neigh = torch.sparse.mm(row_norm_adj, x)
        return self.lin_self(x) + self.lin_neigh(neigh)


class DistanceBiasedGraphSAGE(nn.Module):
    """Multi-view GraphSAGE: LightGCN collaborative backbone + distance-biased SAGE POI encoder."""

    def __init__(
        self,
        num_users: int,
        num_pois: int,
        num_categories: int,
        poi_cats: torch.Tensor,
        embed_dim: int = 64,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_pois = num_pois
        self.register_buffer("poi_cats", poi_cats)

        self.node_emb = nn.Embedding(num_users + num_pois, embed_dim)
        self.cat_emb = nn.Embedding(num_categories, embed_dim)
        nn.init.normal_(self.node_emb.weight, std=0.1)
        nn.init.normal_(self.cat_emb.weight, std=0.05)

        self.sage1 = SAGEConvLayer(embed_dim, embed_dim)
        self.sage2 = SAGEConvLayer(embed_dim, embed_dim)
        self.sage_gate = nn.Parameter(torch.tensor(0.22, dtype=torch.float32))

    def forward(
        self,
        bipartite_adj: torch.Tensor,
        poi_spatial_row_adj: torch.Tensor,
    ) -> torch.Tensor:
        # View 1: Collaborative User-POI message passing
        x = self.node_emb.weight
        l1 = torch.sparse.mm(bipartite_adj, x)
        l2 = torch.sparse.mm(bipartite_adj, l1)
        l3 = torch.sparse.mm(bipartite_adj, l2)
        collab = (x + l1 + l2 + l3) * 0.25

        # View 2: Distance-biased POI-POI GraphSAGE aggregation with category semantic prior
        p_in = self.node_emb.weight[self.num_users :] + 0.1 * self.cat_emb(self.poi_cats)
        h1 = F.leaky_relu(self.sage1(p_in, poi_spatial_row_adj), negative_slope=0.2)
        h2 = self.sage2(h1, poi_spatial_row_adj)

        gate = torch.clamp(self.sage_gate, 0.0, 0.4)
        u_out = collab[: self.num_users]
        p_out = collab[self.num_users :] + gate * (0.5 * h1 + 0.5 * h2)
        return torch.cat([u_out, p_out], dim=0)


def train_graphsage(
    num_users: int,
    num_pois: int,
    num_categories: int,
    poi_cats: np.ndarray,
    train_pairs: np.ndarray,
    spatial_adj: sparse.csr_matrix | None = None,
    transition_adj: sparse.csr_matrix | None = None,
    embed_dim: int = 64,
    epochs: int = 120,
    batch_size: int = 4096,
    lr: float = 0.008,
    reg_weight: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train Distance-Biased GraphSAGE on collaborative + spatial-transition views."""
    set_seed(seed)
    device = get_device()
    rng = np.random.default_rng(seed)

    bip_coo = build_bipartite_norm_adj(num_users, num_pois, train_pairs, use_log_freq=True)
    bip_t = scipy_coo_to_torch_sparse(bip_coo, device)

    # Row-normalize POI spatial+transition graph for distance-biased SAGE mean aggregation
    poi_mv = build_poi_multiview_norm_adj(
        num_pois, spatial_adj=spatial_adj, transition_adj=transition_adj
    ).tocsr()
    row_sum = np.asarray(poi_mv.sum(axis=1)).ravel()
    d_inv = np.where(row_sum > 0, 1.0 / np.maximum(row_sum, 1e-12), 0.0).astype(np.float32)
    poi_row_coo = (sparse.diags(d_inv) @ poi_mv).tocoo()
    poi_row_t = scipy_coo_to_torch_sparse(poi_row_coo, device)

    poi_cats_t = torch.tensor(poi_cats, dtype=torch.long, device=device)

    unique_pairs = np.unique(train_pairs, axis=0)
    user_pos_sets = build_user_positive_sets(unique_pairs, num_users)

    model = DistanceBiasedGraphSAGE(
        num_users=num_users,
        num_pois=num_pois,
        num_categories=num_categories,
        poi_cats=poi_cats_t,
        embed_dim=embed_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_edges = len(train_pairs)
    loss_history: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_edges)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_edges, batch_size):
            batch_idx = perm[start : start + batch_size]
            batch_u = train_pairs[batch_idx, 0]
            batch_pos = train_pairs[batch_idx, 1]
            batch_neg = sample_bpr_negatives(batch_u, user_pos_sets, num_pois, rng)

            u_t = torch.tensor(batch_u, dtype=torch.long, device=device)
            pos_t = torch.tensor(batch_pos + num_users, dtype=torch.long, device=device)
            neg_t = torch.tensor(batch_neg + num_users, dtype=torch.long, device=device)

            all_emb = model(bip_t, poi_row_t)
            u_emb = all_emb[u_t]
            pos_emb = all_emb[pos_t]
            neg_emb = all_emb[neg_t]

            pos_scores = (u_emb * pos_emb).sum(dim=-1)
            neg_scores = (u_emb * neg_emb).sum(dim=-1)
            bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()

            reg_loss = (
                model.node_emb.weight[u_t].pow(2).sum()
                + model.node_emb.weight[pos_t].pow(2).sum()
                + model.node_emb.weight[neg_t].pow(2).sum()
            ) / (2.0 * len(u_t))

            loss = bpr_loss + reg_weight * reg_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        loss_history.append(round(avg_loss, 5))
        if epoch % 30 == 0 or epoch == epochs:
            print(f"  [GraphSAGE] Epoch {epoch:03d}/{epochs} | BPR Loss: {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        final_emb = model(bip_t, poi_row_t).detach().cpu().numpy().astype(np.float32)

    return final_emb[:num_users], final_emb[num_users:], loss_history

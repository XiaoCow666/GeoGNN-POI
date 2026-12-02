"""Pure PyTorch Geo-Inject GAT (Multi-Head Spatial Graph Attention Network) for POI recommendation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from ml.models.common import (
    build_bipartite_norm_adj,
    build_user_positive_sets,
    get_device,
    sample_bpr_negatives,
    scipy_coo_to_torch_sparse,
    set_seed,
)


def _edge_softmax(logits: torch.Tensor, dst_idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Compute numerically stable softmax grouped by destination node index."""
    num_heads = logits.size(1)
    max_per_dst = torch.full((num_nodes, num_heads), -1e9, device=logits.device, dtype=logits.dtype)
    idx_exp = dst_idx.unsqueeze(-1).expand(-1, num_heads)
    max_per_dst.scatter_reduce_(0, idx_exp, logits, reduce="amax", include_self=True)
    exp_logits = torch.exp(logits - max_per_dst[dst_idx])

    sum_exp = torch.zeros((num_nodes, num_heads), device=logits.device, dtype=logits.dtype)
    sum_exp.index_add_(0, dst_idx, exp_logits)
    return exp_logits / (sum_exp[dst_idx] + 1e-12)


class SparseGeoGATLayer(nn.Module):
    """Sparse multi-head GAT layer injecting spatial/transition decay bias into attention."""

    def __init__(self, in_dim: int, head_dim: int, num_heads: int = 4, concat: bool = True, dropout: float = 0.05):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.concat = concat
        out_dim = num_heads * head_dim

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(num_heads, head_dim))
        self.a_dst = nn.Parameter(torch.empty(num_heads, head_dim))
        self.gamma_prior = nn.Parameter(torch.ones(num_heads) * 0.8)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.W.weight, gain=0.8)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(
        self,
        x: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        edge_prior: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = x.size(0)
        h = self.W(x).view(n_nodes, self.num_heads, self.head_dim)

        s_scores = (h * self.a_src.unsqueeze(0)).sum(dim=-1)
        d_scores = (h * self.a_dst.unsqueeze(0)).sum(dim=-1)

        edge_logits = s_scores[src_idx] + d_scores[dst_idx] + edge_prior.unsqueeze(-1) * self.gamma_prior
        edge_logits = F.leaky_relu(edge_logits, negative_slope=0.2)

        alpha = _edge_softmax(edge_logits, dst_idx, n_nodes)
        alpha = self.dropout(alpha)

        msg = h[src_idx] * alpha.unsqueeze(-1)
        out = torch.zeros((n_nodes, self.num_heads, self.head_dim), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst_idx, msg)

        if self.concat:
            return out.reshape(n_nodes, self.num_heads * self.head_dim)
        return out.mean(dim=1)


class GeoInjectGATRec(nn.Module):
    """Multi-View Geo-Inject GAT: Collaborative LightGCN + Multi-Head Spatial-Transition GAT."""

    def __init__(
        self,
        num_users: int,
        num_pois: int,
        num_categories: int,
        poi_cats: torch.Tensor,
        embed_dim: int = 64,
        num_heads: int = 4,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_pois = num_pois
        self.register_buffer("poi_cats", poi_cats)

        self.node_emb = nn.Embedding(num_users + num_pois, embed_dim)
        self.cat_emb = nn.Embedding(num_categories, embed_dim)
        nn.init.normal_(self.node_emb.weight, std=0.1)
        nn.init.normal_(self.cat_emb.weight, std=0.05)

        head_dim = embed_dim // num_heads
        self.gat1 = SparseGeoGATLayer(embed_dim, head_dim, num_heads=num_heads, concat=True, dropout=0.05)
        self.gat2 = SparseGeoGATLayer(embed_dim, embed_dim, num_heads=2, concat=False, dropout=0.05)
        self.gat_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(
        self,
        bipartite_adj: torch.Tensor,
        poi_src: torch.Tensor,
        poi_dst: torch.Tensor,
        poi_prior: torch.Tensor,
    ) -> torch.Tensor:
        # Collaborative view (3-layer LightGCN)
        x = self.node_emb.weight
        l1 = torch.sparse.mm(bipartite_adj, x)
        l2 = torch.sparse.mm(bipartite_adj, l1)
        l3 = torch.sparse.mm(bipartite_adj, l2)
        collab = (x + l1 + l2 + l3) * 0.25

        # Spatial-transition attention view over POI graph
        p_in = self.node_emb.weight[self.num_users :] + 0.1 * self.cat_emb(self.poi_cats)
        g1 = F.elu(self.gat1(p_in, poi_src, poi_dst, poi_prior))
        g2 = self.gat2(g1, poi_src, poi_dst, poi_prior)

        gate = torch.clamp(self.gat_gate, 0.0, 0.45)
        u_out = collab[: self.num_users]
        p_out = collab[self.num_users :] + gate * (0.5 * g1 + 0.5 * g2)
        return torch.cat([u_out, p_out], dim=0)


def _build_poi_gat_edges(
    num_pois: int,
    spatial_adj: sparse.csr_matrix | None,
    transition_adj: sparse.csr_matrix | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine POI spatial proximity edges, sequential transition edges, and self-loops."""
    combined = sparse.eye(num_pois, dtype=np.float32, format="csr")
    if spatial_adj is not None:
        combined = combined + spatial_adj * 0.65
    if transition_adj is not None:
        combined = combined + transition_adj * 0.35

    coo = combined.tocoo()
    src_t = torch.tensor(coo.row.astype(np.int64), dtype=torch.long, device=device)
    dst_t = torch.tensor(coo.col.astype(np.int64), dtype=torch.long, device=device)
    prior_t = torch.tensor(coo.data.astype(np.float32), dtype=torch.float32, device=device)
    return src_t, dst_t, prior_t


def train_geogat(
    num_users: int,
    num_pois: int,
    num_categories: int,
    poi_cats: np.ndarray,
    train_pairs: np.ndarray,
    spatial_adj: sparse.csr_matrix | None = None,
    transition_adj: sparse.csr_matrix | None = None,
    embed_dim: int = 64,
    num_heads: int = 4,
    epochs: int = 120,
    batch_size: int = 4096,
    lr: float = 0.008,
    reg_weight: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train Multi-View Geo-Inject GAT recommender on CUDA."""
    set_seed(seed)
    device = get_device()
    rng = np.random.default_rng(seed)

    bip_coo = build_bipartite_norm_adj(num_users, num_pois, train_pairs, use_log_freq=True)
    bip_t = scipy_coo_to_torch_sparse(bip_coo, device)
    poi_src, poi_dst, poi_prior = _build_poi_gat_edges(
        num_pois, spatial_adj, transition_adj, device
    )
    poi_cats_t = torch.tensor(poi_cats, dtype=torch.long, device=device)

    unique_pairs = np.unique(train_pairs, axis=0)
    user_pos_sets = build_user_positive_sets(unique_pairs, num_users)

    model = GeoInjectGATRec(
        num_users=num_users,
        num_pois=num_pois,
        num_categories=num_categories,
        poi_cats=poi_cats_t,
        embed_dim=embed_dim,
        num_heads=num_heads,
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

            all_emb = model(bip_t, poi_src, poi_dst, poi_prior)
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
            print(f"  [Geo-GAT] Epoch {epoch:03d}/{epochs} | BPR Loss: {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        final_emb = model(bip_t, poi_src, poi_dst, poi_prior).detach().cpu().numpy().astype(np.float32)

    return final_emb[:num_users], final_emb[num_users:], loss_history

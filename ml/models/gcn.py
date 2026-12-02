"""Pure PyTorch LightGCN and Decoupled Multi-View GCN+Spatial models."""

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


class DecoupledLightGCN(nn.Module):
    """Multi-layer LightGCN with optional decoupled POI spatial-transition late fusion."""

    def __init__(
        self,
        num_users: int,
        num_pois: int,
        embed_dim: int = 64,
        num_layers: int = 3,
        use_spatial_fusion: bool = False,
        gamma_init: float = 0.15,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_pois = num_pois
        self.num_layers = num_layers
        self.use_spatial_fusion = use_spatial_fusion

        self.embedding = nn.Embedding(num_users + num_pois, embed_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)

        if use_spatial_fusion:
            self.geo_gate = nn.Parameter(torch.tensor(float(gamma_init), dtype=torch.float32))
        else:
            self.register_parameter("geo_gate", None)

    def propagate(
        self,
        bipartite_adj: torch.Tensor,
        poi_geo_adj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Propagate collaborative view and fuse spatial-transition POI view cleanly."""
        x = self.embedding.weight
        layers = [x]
        for _ in range(self.num_layers):
            x = torch.sparse.mm(bipartite_adj, x)
            layers.append(x)
        collab_emb = torch.stack(layers, dim=0).mean(dim=0)

        if not self.use_spatial_fusion or poi_geo_adj is None:
            return collab_emb

        u_emb = collab_emb[: self.num_users]
        p_collab = collab_emb[self.num_users :]
        # 1-hop & 2-hop smoothing over POI spatial+transition view
        p_geo1 = torch.sparse.mm(poi_geo_adj, self.embedding.weight[self.num_users :])
        p_geo2 = torch.sparse.mm(poi_geo_adj, p_geo1)
        p_geo = 0.5 * p_geo1 + 0.5 * p_geo2
        gate = torch.clamp(self.geo_gate, 0.0, 0.35)
        p_fused = p_collab + gate * p_geo
        return torch.cat([u_emb, p_fused], dim=0)


def train_gcn(
    num_users: int,
    num_pois: int,
    train_pairs: np.ndarray,
    spatial_adj: sparse.csr_matrix | None = None,
    transition_adj: sparse.csr_matrix | None = None,
    use_spatial_edges: bool = True,
    embed_dim: int = 64,
    num_layers: int = 3,
    epochs: int = 120,
    batch_size: int = 4096,
    lr: float = 0.008,
    reg_weight: float = 1e-4,
    seed: int = 42,
    tag: str = "GCN-Spatial",
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train LightGCN (pure bipartite) or Decoupled Multi-View GCN+Spatial."""
    set_seed(seed)
    device = get_device()
    rng = np.random.default_rng(seed)

    bip_coo = build_bipartite_norm_adj(num_users, num_pois, train_pairs, use_log_freq=True)
    bip_t = scipy_coo_to_torch_sparse(bip_coo, device)

    poi_geo_t = None
    if use_spatial_edges and (spatial_adj is not None or transition_adj is not None):
        poi_geo_coo = build_poi_multiview_norm_adj(
            num_pois, spatial_adj=spatial_adj, transition_adj=transition_adj
        )
        poi_geo_t = scipy_coo_to_torch_sparse(poi_geo_coo, device)

    unique_pairs = np.unique(train_pairs, axis=0)
    user_pos_sets = build_user_positive_sets(unique_pairs, num_users)

    model = DecoupledLightGCN(
        num_users=num_users,
        num_pois=num_pois,
        embed_dim=embed_dim,
        num_layers=num_layers,
        use_spatial_fusion=use_spatial_edges and (poi_geo_t is not None),
        gamma_init=0.15,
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

            all_emb = model.propagate(bip_t, poi_geo_t)
            u_emb = all_emb[u_t]
            pos_emb = all_emb[pos_t]
            neg_emb = all_emb[neg_t]

            pos_scores = (u_emb * pos_emb).sum(dim=-1)
            neg_scores = (u_emb * neg_emb).sum(dim=-1)
            bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()

            reg_loss = (
                model.embedding.weight[u_t].pow(2).sum()
                + model.embedding.weight[pos_t].pow(2).sum()
                + model.embedding.weight[neg_t].pow(2).sum()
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
            print(f"  [{tag}] Epoch {epoch:03d}/{epochs} | BPR Loss: {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        final_emb = model.propagate(bip_t, poi_geo_t).detach().cpu().numpy().astype(np.float32)

    return final_emb[:num_users], final_emb[num_users:], loss_history

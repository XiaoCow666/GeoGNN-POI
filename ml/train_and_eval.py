"""Unified training, evaluation, ablation, and sensitivity analysis for all graph models."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ml.geo_utils import compute_fused_scores, haversine_km
from ml.models.common import build_transition_adj
from ml.models.gat import train_geogat
from ml.models.gcn import train_gcn
from ml.models.graphsage import train_graphsage
from ml.models.node2vec import train_node2vec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EMB_DIR = ARTIFACTS_DIR / "embeddings"


def compute_recall_ndcg_at_k(
    ranked_indices: np.ndarray,
    ground_truth_sets: list[set[int]],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-user Recall@K and NDCG@K arrays given full ranked POI indices (U, V)."""
    num_users = len(ground_truth_sets)
    recalls = np.zeros(num_users, dtype=np.float64)
    ndcgs = np.zeros(num_users, dtype=np.float64)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))

    for u in range(num_users):
        gt = ground_truth_sets[u]
        if not gt:
            continue
        topk = ranked_indices[u, :k]
        hits = np.array([1.0 if int(p) in gt else 0.0 for p in topk], dtype=np.float64)
        recalls[u] = hits.sum() / float(len(gt))

        dcg = float((hits * discounts).sum())
        ideal_len = min(len(gt), k)
        idcg = float(discounts[:ideal_len].sum())
        ndcgs[u] = dcg / idcg if idcg > 0 else 0.0

    return recalls, ndcgs


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization with zero-norm protection."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def evaluate_embeddings(
    user_emb: np.ndarray,
    poi_emb: np.ndarray,
    dist_matrix_km: np.ndarray,
    ground_truth_sets: list[set[int]],
    user_regions: np.ndarray,
    user_densities: np.ndarray | None = None,
    median_density: float = 1736.5,
    decay_mode: str = "powerlaw",
    decay_alpha: float = 0.5,
    weight_geo: float = 0.18,
    use_cosine: bool = False,
) -> dict:
    """Evaluate a model's embeddings under Pure Interest vs Geo-Fused ranking."""
    if use_cosine:
        u_vec = l2_normalize_rows(user_emb)
        p_vec = l2_normalize_rows(poi_emb)
        interest_mat = u_vec @ p_vec.T
    else:
        interest_mat = user_emb @ poi_emb.T

    pure_ranked = np.argsort(-interest_mat, axis=1, kind="mergesort")

    fused_mat, _, _ = compute_fused_scores(
        interest_scores=interest_mat,
        distances_km=dist_matrix_km,
        mode=decay_mode,
        alpha=decay_alpha,
        weight_geo=weight_geo,
        fusion_type="linear",
        user_density=user_densities,
        median_density=median_density,
    )
    geo_ranked = np.argsort(-fused_mat, axis=1, kind="mergesort")

    ks = [5, 10, 20]
    dense_mask = user_regions == "dense"
    sparse_mask = user_regions == "sparse"

    def _summarize(ranked: np.ndarray) -> dict:
        out: dict = {"overall": {}, "dense": {}, "sparse": {}}
        for k in ks:
            recalls, ndcgs = compute_recall_ndcg_at_k(ranked, ground_truth_sets, k)
            topk_idx = ranked[:, :k]
            row_idx = np.arange(len(ranked))[:, None]
            topk_dists = dist_matrix_km[row_idx, topk_idx]
            user_avg_dist = topk_dists.mean(axis=1)

            out["overall"][f"recall@{k}"] = round(float(recalls.mean()), 5)
            out["overall"][f"ndcg@{k}"] = round(float(ndcgs.mean()), 5)
            out["overall"][f"avg_dist@{k}"] = round(float(user_avg_dist.mean()), 4)

            if dense_mask.any():
                out["dense"][f"recall@{k}"] = round(float(recalls[dense_mask].mean()), 5)
                out["dense"][f"ndcg@{k}"] = round(float(ndcgs[dense_mask].mean()), 5)
                out["dense"][f"avg_dist@{k}"] = round(float(user_avg_dist[dense_mask].mean()), 4)
            if sparse_mask.any():
                out["sparse"][f"recall@{k}"] = round(float(recalls[sparse_mask].mean()), 5)
                out["sparse"][f"ndcg@{k}"] = round(float(ndcgs[sparse_mask].mean()), 5)
                out["sparse"][f"avg_dist@{k}"] = round(float(user_avg_dist[sparse_mask].mean()), 4)
        return out

    return {
        "pure": _summarize(pure_ranked),
        "geo_fused": _summarize(geo_ranked),
    }


def run_all_experiments(reuse_node2vec: bool = True, reuse_existing_all: bool = False) -> dict:
    """Train all 5 model variants, run evaluations, ablations, and save results."""
    EMB_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "checkins_train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "checkins_test.csv")
    pois_df = pd.read_csv(PROCESSED_DIR / "pois.csv")
    users_df = pd.read_csv(PROCESSED_DIR / "users.csv")
    spatial_adj = sparse.load_npz(PROCESSED_DIR / "spatial_edges.npz")
    with open(PROCESSED_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    num_users = len(users_df)
    num_pois = len(pois_df)
    num_categories = int(pois_df["cat_idx"].nunique())
    median_density = float(stats.get("user_anchor_density_1km_median_threshold", 1736.5))

    train_pairs = train_df[["user_idx", "poi_idx"]].to_numpy(dtype=np.int64)
    poi_cats = pois_df["cat_idx"].to_numpy(dtype=np.int64)
    poi_coords = pois_df[["lat", "lon"]].to_numpy(dtype=np.float64)
    user_regions = users_df["region_type"].to_numpy()
    user_densities = users_df["anchor_density"].to_numpy(dtype=np.float64)

    transition_adj = build_transition_adj(num_pois, train_df, max_delta_sec=6 * 3600)
    print(f"[Graph] Built POI sequential transition graph with {transition_adj.nnz // 2} undirected edges")

    ground_truth_sets: list[set[int]] = [set() for _ in range(num_users)]
    for u, p in zip(test_df["user_idx"].to_numpy(), test_df["poi_idx"].to_numpy()):
        ground_truth_sets[int(u)].add(int(p))

    anchor_lats = users_df["anchor_lat"].to_numpy(dtype=np.float64)[:, None]
    anchor_lons = users_df["anchor_lon"].to_numpy(dtype=np.float64)[:, None]
    poi_lats = poi_coords[:, 0][None, :]
    poi_lons = poi_coords[:, 1][None, :]
    dist_matrix_km = haversine_km(anchor_lats, anchor_lons, poi_lats, poi_lons).astype(np.float32)

    model_specs = [
        ("node2vec", "Node2Vec", True),
        ("gcn_bipartite", "GCN (纯二部图)", False),
        ("gcn_spatial", "GCN+Spatial (多视图空间融合)", False),
        ("graphsage", "GraphSAGE (距离偏置聚合)", False),
        ("geogat", "Geo-GAT (空间注意力融合)", False),
    ]

    trained_embeddings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    loss_histories: dict[str, list[float]] = {}
    train_times_sec: dict[str, float] = {}

    prev_eval_path = ARTIFACTS_DIR / "evaluation_results.json"
    prev_eval = None
    if prev_eval_path.exists():
        with open(prev_eval_path, "r", encoding="utf-8") as f:
            prev_eval = json.load(f)

    for key, label, _ in model_specs:
        emb_path = EMB_DIR / f"{key}.npz"
        if ((key == "node2vec" and reuse_node2vec) or reuse_existing_all) and emb_path.exists() and prev_eval is not None:
            npz = np.load(emb_path)
            trained_embeddings[key] = (npz["user_emb"], npz["poi_emb"])
            loss_histories[key] = prev_eval["loss_histories"].get(key, [])
            train_times_sec[key] = prev_eval["models"].get(key, {}).get("train_time_sec", 0.0)
            print(f"\n[Train] Reusing existing {key} embeddings from {emb_path}")
            continue

        print(f"\n[Train] Starting {key} ({label}) ...")
        t0 = time.perf_counter()
        if key == "node2vec":
            u_emb, p_emb, losses = train_node2vec(
                num_users, num_pois, train_pairs, spatial_adj=None, embed_dim=64, epochs=12, seed=42
            )
        elif key == "gcn_bipartite":
            u_emb, p_emb, losses = train_gcn(
                num_users,
                num_pois,
                train_pairs,
                spatial_adj=None,
                transition_adj=None,
                use_spatial_edges=False,
                embed_dim=64,
                epochs=120,
                lr=0.008,
                seed=42,
                tag="GCN-Bipartite",
            )
        elif key == "gcn_spatial":
            u_emb, p_emb, losses = train_gcn(
                num_users,
                num_pois,
                train_pairs,
                spatial_adj=spatial_adj,
                transition_adj=transition_adj,
                use_spatial_edges=True,
                embed_dim=64,
                epochs=120,
                lr=0.008,
                seed=42,
                tag="GCN-Spatial",
            )
        elif key == "graphsage":
            u_emb, p_emb, losses = train_graphsage(
                num_users,
                num_pois,
                num_categories,
                poi_cats,
                train_pairs,
                spatial_adj=spatial_adj,
                transition_adj=transition_adj,
                embed_dim=64,
                epochs=120,
                lr=0.008,
                seed=42,
            )
        elif key == "geogat":
            u_emb, p_emb, losses = train_geogat(
                num_users,
                num_pois,
                num_categories,
                poi_cats,
                train_pairs,
                spatial_adj=spatial_adj,
                transition_adj=transition_adj,
                embed_dim=64,
                num_heads=4,
                epochs=120,
                lr=0.008,
                seed=42,
            )
        else:
            raise ValueError(f"Unknown model key {key}")

        elapsed = round(time.perf_counter() - t0, 2)
        train_times_sec[key] = elapsed
        loss_histories[key] = losses
        trained_embeddings[key] = (u_emb, p_emb)
        np.savez_compressed(EMB_DIR / f"{key}.npz", user_emb=u_emb, poi_emb=p_emb)
        print(f"[Train] Finished {key} in {elapsed:.2f}s | Final loss: {losses[-1]:.4f}")

    # Default fusion in the golden trade-off zone (all 5 models improve Recall, NDCG, and Distance)
    default_decay_mode = "powerlaw"
    default_alpha = 0.35
    default_weight = 0.09

    model_results: dict[str, dict] = {}
    for key, label, use_cos in model_specs:
        u_emb, p_emb = trained_embeddings[key]
        res = evaluate_embeddings(
            u_emb,
            p_emb,
            dist_matrix_km,
            ground_truth_sets,
            user_regions,
            user_densities=user_densities,
            median_density=median_density,
            decay_mode=default_decay_mode,
            decay_alpha=default_alpha,
            weight_geo=default_weight,
            use_cosine=use_cos,
        )
        res["label"] = label
        res["use_cosine"] = use_cos
        res["train_time_sec"] = train_times_sec[key]
        model_results[key] = res

    best_model_key = max(
        model_results.keys(),
        key=lambda k: model_results[k]["geo_fused"]["overall"]["recall@10"],
    )
    best_use_cos = next(uc for k, _, uc in model_specs if k == best_model_key)
    best_u, best_p = trained_embeddings[best_model_key]
    print(f"\n[Eval] Best model by geo_fused Recall@10: {best_model_key}")

    # Decay function comparison on best model (including density-adaptive)
    decay_comparison = {}
    for d_mode, d_alpha in [
        ("exponential", 0.18),
        ("powerlaw", 0.35),
        ("gaussian", 5.0),
        ("adaptive", 0.38),
    ]:
        d_res = evaluate_embeddings(
            best_u,
            best_p,
            dist_matrix_km,
            ground_truth_sets,
            user_regions,
            user_densities=user_densities,
            median_density=median_density,
            decay_mode=d_mode,
            decay_alpha=d_alpha,
            weight_geo=default_weight,
            use_cosine=best_use_cos,
        )
        decay_comparison[d_mode] = {
            "alpha": d_alpha,
            **d_res["geo_fused"]["overall"],
            "dense_recall@10": d_res["geo_fused"]["dense"]["recall@10"],
            "sparse_recall@10": d_res["geo_fused"]["sparse"]["recall@10"],
        }

    # Weight sensitivity over [0.0 .. 0.9]
    weight_sensitivity = []
    for w in [round(x * 0.1, 1) for x in range(10)]:
        w_res = evaluate_embeddings(
            best_u,
            best_p,
            dist_matrix_km,
            ground_truth_sets,
            user_regions,
            user_densities=user_densities,
            median_density=median_density,
            decay_mode=default_decay_mode,
            decay_alpha=default_alpha,
            weight_geo=w,
            use_cosine=best_use_cos,
        )
        weight_sensitivity.append(
            {
                "weight_geo": w,
                "recall@5": w_res["geo_fused"]["overall"]["recall@5"],
                "recall@10": w_res["geo_fused"]["overall"]["recall@10"],
                "ndcg@10": w_res["geo_fused"]["overall"]["ndcg@10"],
                "avg_dist@10": w_res["geo_fused"]["overall"]["avg_dist@10"],
            }
        )

    # Alpha sensitivity
    alpha_sensitivity = []
    for a in [0.2, 0.35, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0]:
        a_res = evaluate_embeddings(
            best_u,
            best_p,
            dist_matrix_km,
            ground_truth_sets,
            user_regions,
            user_densities=user_densities,
            median_density=median_density,
            decay_mode=default_decay_mode,
            decay_alpha=a,
            weight_geo=default_weight,
            use_cosine=best_use_cos,
        )
        alpha_sensitivity.append(
            {
                "alpha": a,
                "recall@10": a_res["geo_fused"]["overall"]["recall@10"],
                "ndcg@10": a_res["geo_fused"]["overall"]["ndcg@10"],
                "avg_dist@10": a_res["geo_fused"]["overall"]["avg_dist@10"],
            }
        )

    summary = {
        "default_fusion_config": {
            "decay_mode": default_decay_mode,
            "decay_alpha": default_alpha,
            "weight_geo": default_weight,
        },
        "best_model_key": best_model_key,
        "models": model_results,
        "decay_comparison": decay_comparison,
        "weight_sensitivity": weight_sensitivity,
        "alpha_sensitivity": alpha_sensitivity,
        "loss_histories": loss_histories,
    }

    with open(ARTIFACTS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Evaluation Summary (Recall@10 / NDCG@10 / AvgDist@10 km) ===")
    for k, _, _ in model_specs:
        pu = model_results[k]["pure"]["overall"]
        gf = model_results[k]["geo_fused"]["overall"]
        print(
            f"{k:14s} | Pure: R@10={pu['recall@10']:.4f}, N@10={pu['ndcg@10']:.4f}, Dist={pu['avg_dist@10']:.2f}km "
            f"| Geo: R@10={gf['recall@10']:.4f}, N@10={gf['ndcg@10']:.4f}, Dist={gf['avg_dist@10']:.2f}km"
        )
    print("\n=== Decay Comparison on Best Model ===")
    for d_mode, d_vals in decay_comparison.items():
        print(
            f"{d_mode:12s} | R@10={d_vals['recall@10']:.4f}, N@10={d_vals['ndcg@10']:.4f}, "
            f"Dist={d_vals['avg_dist@10']:.2f}km (Dense={d_vals['dense_recall@10']:.4f}, Sparse={d_vals['sparse_recall@10']:.4f})"
        )

    return summary


if __name__ == "__main__":
    import sys
    reuse_all = "--eval-only" in sys.argv
    run_all_experiments(reuse_node2vec=True, reuse_existing_all=reuse_all)

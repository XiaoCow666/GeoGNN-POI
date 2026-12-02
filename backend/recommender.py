"""In-memory recommendation engine supporting 5 graph models and 4 geo-decay functions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ml.geo_utils import compute_fused_scores, haversine_km
from ml.train_and_eval import l2_normalize_rows

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EMB_DIR = ARTIFACTS_DIR / "embeddings"


class PoiRecommenderEngine:
    """Loads processed NYC dataset and pre-trained embeddings for sub-15ms inference."""

    def __init__(self) -> None:
        self.pois_df = pd.read_csv(PROCESSED_DIR / "pois.csv")
        self.users_df = pd.read_csv(PROCESSED_DIR / "users.csv")
        self.train_df = pd.read_csv(PROCESSED_DIR / "checkins_train.csv")
        self.test_df = pd.read_csv(PROCESSED_DIR / "checkins_test.csv")

        with open(PROCESSED_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
            self.dataset_stats = json.load(f)

        with open(ARTIFACTS_DIR / "evaluation_results.json", "r", encoding="utf-8") as f:
            self.eval_results = json.load(f)

        self.median_density = float(
            self.dataset_stats.get("user_anchor_density_1km_median_threshold", 1736.5)
        )

        # Precompute fast lookup arrays
        self.poi_lats = self.pois_df["lat"].to_numpy(dtype=np.float64)
        self.poi_lons = self.pois_df["lon"].to_numpy(dtype=np.float64)
        self.poi_categories = self.pois_df["category"].astype(str).tolist()
        self.poi_venue_ids = self.pois_df["venue_id"].astype(str).tolist()
        self.poi_regions = self.pois_df["region_type"].astype(str).tolist()
        self.poi_checkins = self.pois_df["total_checkins"].to_numpy(dtype=int)
        self.poi_densities = self.pois_df["density_1km"].to_numpy(dtype=float)

        # Build human-readable display names: "<Category> #<poi_idx>"
        self.poi_names = [
            f"{cat} #{idx}" for idx, cat in enumerate(self.poi_categories)
        ]

        # Per-user test ground-truth POI sets and trajectories
        self.test_gt_map: dict[int, set[int]] = {}
        for u, p in zip(self.test_df["user_idx"].to_numpy(), self.test_df["poi_idx"].to_numpy()):
            self.test_gt_map.setdefault(int(u), set()).add(int(p))

        # Load all 5 model embeddings
        self.embeddings: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
        for model_key, meta in self.eval_results["models"].items():
            npz_path = EMB_DIR / f"{model_key}.npz"
            if npz_path.exists():
                npz = np.load(npz_path)
                u_emb = npz["user_emb"].astype(np.float32)
                p_emb = npz["poi_emb"].astype(np.float32)
                use_cos = bool(meta.get("use_cosine", False))
                if use_cos:
                    u_emb = l2_normalize_rows(u_emb)
                    p_emb = l2_normalize_rows(p_emb)
                self.embeddings[model_key] = (u_emb, p_emb, use_cos)

        self.default_model = self.eval_results.get("best_model_key", "geogat")
        if self.default_model not in self.embeddings and self.embeddings:
            self.default_model = next(iter(self.embeddings.keys()))

    def get_available_models(self) -> list[dict]:
        """Return model metadata list for frontend selectors."""
        items = []
        for k, meta in self.eval_results["models"].items():
            if k in self.embeddings:
                items.append(
                    {
                        "key": k,
                        "label": meta.get("label", k),
                        "is_best": k == self.default_model,
                        "recall_10_pure": meta["pure"]["overall"]["recall@10"],
                        "recall_10_geo": meta["geo_fused"]["overall"]["recall@10"],
                        "avg_dist_10_pure": meta["pure"]["overall"]["avg_dist@10"],
                        "avg_dist_10_geo": meta["geo_fused"]["overall"]["avg_dist@10"],
                    }
                )
        return items

    def list_sample_users(self, region: str = "all", limit: int = 40) -> list[dict]:
        """Return representative dataset users with region and check-in counts."""
        df = self.users_df
        if region in ("dense", "sparse"):
            df = df[df["region_type"] == region]
        # Prefer users with >= 3 test check-ins and diverse activity
        df = df.sort_values(["test_count", "train_count"], ascending=[False, False]).head(limit)
        out = []
        for _, r in df.iterrows():
            uid = int(r["user_idx"])
            out.append(
                {
                    "user_idx": uid,
                    "raw_user_id": str(r["raw_user_id"]),
                    "region_type": str(r["region_type"]),
                    "train_count": int(r["train_count"]),
                    "test_count": int(r["test_count"]),
                    "anchor_lat": float(r["anchor_lat"]),
                    "anchor_lon": float(r["anchor_lon"]),
                    "anchor_time": str(r["anchor_time"]),
                    "anchor_density": float(r["anchor_density"]),
                }
            )
        return out

    def get_user_trajectory(self, user_idx: int) -> dict:
        """Return chronological train trajectory, anchor, and test ground truth."""
        if user_idx < 0 or user_idx >= len(self.users_df):
            raise ValueError(f"Invalid user_idx: {user_idx}")

        u_row = self.users_df.iloc[user_idx]
        tr = (
            self.train_df[self.train_df["user_idx"] == user_idx]
            .sort_values("timestamp")
            .tail(40)
        )
        te = self.test_df[self.test_df["user_idx"] == user_idx].sort_values("timestamp")

        train_points = [
            {
                "poi_idx": int(r["poi_idx"]),
                "name": self.poi_names[int(r["poi_idx"])],
                "category": self.poi_categories[int(r["poi_idx"])],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "local_time": str(r["local_time"]),
            }
            for _, r in tr.iterrows()
        ]
        test_points = [
            {
                "poi_idx": int(r["poi_idx"]),
                "name": self.poi_names[int(r["poi_idx"])],
                "category": self.poi_categories[int(r["poi_idx"])],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "local_time": str(r["local_time"]),
            }
            for _, r in te.iterrows()
        ]

        return {
            "user_idx": int(user_idx),
            "region_type": str(u_row["region_type"]),
            "train_count": int(u_row["train_count"]),
            "test_count": int(u_row["test_count"]),
            "anchor": {
                "poi_idx": int(u_row["anchor_poi_idx"]),
                "name": self.poi_names[int(u_row["anchor_poi_idx"])],
                "lat": float(u_row["anchor_lat"]),
                "lon": float(u_row["anchor_lon"]),
                "local_time": str(u_row["anchor_time"]),
                "density": float(u_row["anchor_density"]),
            },
            "train_trajectory": train_points,
            "test_ground_truth": test_points,
        }

    def recommend(
        self,
        user_idx: int,
        model_name: str = "geogat",
        decay_type: str = "powerlaw",
        decay_alpha: float = 0.5,
        weight_geo: float = 0.18,
        top_k: int = 10,
        custom_lat: Optional[float] = None,
        custom_lon: Optional[float] = None,
        blocked_pois: Optional[set[int]] = None,
        favorite_pois: Optional[set[int]] = None,
    ) -> dict:
        """Compute Pure-Interest vs Geo-Fused Top-K recommendations with full explanation."""
        if user_idx < 0 or user_idx >= len(self.users_df):
            raise ValueError(f"Invalid user_idx: {user_idx}")
        if model_name not in self.embeddings:
            raise ValueError(f"Unknown model: {model_name}")
        if decay_type not in ("exponential", "powerlaw", "gaussian", "adaptive"):
            raise ValueError(f"Unsupported decay_type: {decay_type}")

        u_row = self.users_df.iloc[user_idx]
        anchor_lat = float(custom_lat) if custom_lat is not None else float(u_row["anchor_lat"])
        anchor_lon = float(custom_lon) if custom_lon is not None else float(u_row["anchor_lon"])
        is_custom_anchor = custom_lat is not None and custom_lon is not None

        u_emb, p_emb, _ = self.embeddings[model_name]
        raw_interest = (u_emb[user_idx] @ p_emb.T).astype(np.float64)
        distances = haversine_km(anchor_lat, anchor_lon, self.poi_lats, self.poi_lons)

        # Estimate local density if custom anchor is set, otherwise use user's anchor density
        if is_custom_anchor:
            local_density = float(self.poi_checkins[distances <= 1.0].sum())
        else:
            local_density = float(u_row["anchor_density"])

        fused_scores, norm_interest, geo_decay = compute_fused_scores(
            interest_scores=raw_interest,
            distances_km=distances,
            mode=decay_type,
            alpha=decay_alpha,
            weight_geo=weight_geo,
            fusion_type="linear",
            user_density=local_density,
            median_density=self.median_density,
        )

        # Apply user blacklist filtering (set score to -inf)
        blocked_set = blocked_pois or set()
        fav_set = favorite_pois or set()
        if blocked_set:
            for bp in blocked_set:
                if 0 <= bp < len(raw_interest):
                    norm_interest[bp] = -1e9
                    fused_scores[bp] = -1e9

        pure_order = np.argsort(-norm_interest, kind="mergesort")
        fused_order = np.argsort(-fused_scores, kind="mergesort")

        # Rank lookup for computing rank change delta
        pure_rank_lookup = np.empty(len(pure_order), dtype=np.int64)
        pure_rank_lookup[pure_order] = np.arange(1, len(pure_order) + 1)

        gt_set = self.test_gt_map.get(user_idx, set())

        def _format_items(order: np.ndarray, is_fused: bool) -> list[dict]:
            items = []
            for rank_pos, idx in enumerate(order[:top_k], start=1):
                p = int(idx)
                pure_rank = int(pure_rank_lookup[p])
                rank_delta = (pure_rank - rank_pos) if is_fused else 0
                items.append(
                    {
                        "rank": rank_pos,
                        "poi_idx": p,
                        "venue_id": self.poi_venue_ids[p],
                        "name": self.poi_names[p],
                        "category": self.poi_categories[p],
                        "lat": float(self.poi_lats[p]),
                        "lon": float(self.poi_lons[p]),
                        "region_type": self.poi_regions[p],
                        "distance_km": round(float(distances[p]), 3),
                        "interest_score": round(float(max(norm_interest[p], 0.0)), 4),
                        "geo_score": round(float(geo_decay[p]), 4),
                        "final_score": round(
                            float(fused_scores[p] if is_fused else max(norm_interest[p], 0.0)), 4
                        ),
                        "rank_delta": rank_delta,
                        "hit_test": p in gt_set,
                        "is_favorite": p in fav_set,
                        "total_checkins": int(self.poi_checkins[p]),
                    }
                )
            return items

        pure_items = _format_items(pure_order, is_fused=False)
        fused_items = _format_items(fused_order, is_fused=True)

        pure_avg_dist = round(float(np.mean([it["distance_km"] for it in pure_items])), 3)
        fused_avg_dist = round(float(np.mean([it["distance_km"] for it in fused_items])), 3)
        pure_hits = sum(1 for it in pure_items if it["hit_test"])
        fused_hits = sum(1 for it in fused_items if it["hit_test"])

        return {
            "user_idx": user_idx,
            "user_region": str(u_row["region_type"]),
            "model_name": model_name,
            "decay_type": decay_type,
            "decay_alpha": float(decay_alpha),
            "weight_geo": float(weight_geo),
            "top_k": int(top_k),
            "anchor": {
                "lat": anchor_lat,
                "lon": anchor_lon,
                "is_custom": is_custom_anchor,
                "local_density": round(local_density, 1),
            },
            "summary": {
                "pure_avg_dist_km": pure_avg_dist,
                "fused_avg_dist_km": fused_avg_dist,
                "dist_reduction_pct": round(
                    ((pure_avg_dist - fused_avg_dist) / max(pure_avg_dist, 1e-6)) * 100.0, 2
                ),
                "pure_hits": pure_hits,
                "fused_hits": fused_hits,
                "test_ground_truth_count": len(gt_set),
                "blocked_filtered_count": len(blocked_set),
            },
            "pure_top_k": pure_items,
            "fused_top_k": fused_items,
        }

    def search_pois(self, query: str = "", region: str = "all", limit: int = 120) -> list[dict]:
        """Search POIs by category/ID or return top popular POIs for map/preferences."""
        df = self.pois_df
        if region in ("dense", "sparse"):
            df = df[df["region_type"] == region]
        q = query.strip().lower()
        if q:
            mask = (
                df["category"].str.lower().str.contains(q, regex=False)
                | df["poi_idx"].astype(str).str.contains(q, regex=False)
                | df["venue_id"].str.lower().str.contains(q, regex=False)
            )
            df = df[mask]
        df = df.sort_values("total_checkins", ascending=False).head(limit)
        return [
            {
                "poi_idx": int(r["poi_idx"]),
                "venue_id": str(r["venue_id"]),
                "name": f"{r['category']} #{int(r['poi_idx'])}",
                "category": str(r["category"]),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "region_type": str(r["region_type"]),
                "total_checkins": int(r["total_checkins"]),
                "density_1km": float(r["density_1km"]),
            }
            for _, r in df.iterrows()
        ]

    def get_map_pois_sample(self, limit: int = 2500) -> list[dict]:
        """Return sampled NYC POIs for background density layer rendering."""
        step = max(1, len(self.pois_df) // limit)
        sub = self.pois_df.iloc[::step].head(limit)
        return [
            {
                "poi_idx": int(r["poi_idx"]),
                "lat": round(float(r["lat"]), 5),
                "lon": round(float(r["lon"]), 5),
                "region_type": str(r["region_type"]),
                "total_checkins": int(r["total_checkins"]),
                "category": str(r["category"]),
            }
            for _, r in sub.iterrows()
        ]

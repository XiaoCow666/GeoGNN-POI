"""Export compact static assets, sharded trajectories, and Float32 model embeddings
for Cloudflare Workers + Static Assets deployment.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ml.train_and_eval import l2_normalize_rows

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EMB_DIR = ARTIFACTS_DIR / "embeddings"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

CF_DIR = PROJECT_ROOT / "cloudflare"
PUBLIC_DIR = CF_DIR / "public"
STATIC_DIR = PUBLIC_DIR / "static"
EDGE_DATA_DIR = PUBLIC_DIR / "edge-data"
TRAJ_DIR = EDGE_DATA_DIR / "traj"


def export_all() -> None:
    if PUBLIC_DIR.exists():
        shutil.rmtree(PUBLIC_DIR)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    EDGE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy frontend files preserving exact /static/... and / URL paths
    shutil.copy2(FRONTEND_DIR / "index.html", PUBLIC_DIR / "index.html")
    for sub in ("css", "js", "data"):
        src = FRONTEND_DIR / sub
        if src.exists():
            shutil.copytree(src, STATIC_DIR / sub)

    # 2. Load processed dataset & evaluation metadata
    pois_df = pd.read_csv(PROCESSED_DIR / "pois.csv")
    users_df = pd.read_csv(PROCESSED_DIR / "users.csv")
    train_df = pd.read_csv(PROCESSED_DIR / "checkins_train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "checkins_test.csv")

    with open(PROCESSED_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
        dataset_stats = json.load(f)
    with open(ARTIFACTS_DIR / "evaluation_results.json", "r", encoding="utf-8") as f:
        eval_results = json.load(f)

    # Build category list aligned with cat_idx
    cat_df = pois_df[["cat_idx", "category"]].drop_duplicates().sort_values("cat_idx")
    categories = cat_df["category"].astype(str).tolist()

    best_model = eval_results.get("best_model_key", "gcn_spatial")
    models_meta = []
    for k, m in eval_results["models"].items():
        models_meta.append(
            {
                "key": k,
                "label": m.get("label", k),
                "is_best": k == best_model,
                "use_cosine": bool(m.get("use_cosine", False)),
                "recall_10_pure": m["pure"]["overall"]["recall@10"],
                "recall_10_geo": m["geo_fused"]["overall"]["recall@10"],
                "avg_dist_10_pure": m["pure"]["overall"]["avg_dist@10"],
                "avg_dist_10_geo": m["geo_fused"]["overall"]["avg_dist@10"],
            }
        )

    meta = {
        "dataset_stats": dataset_stats,
        "evaluation_results": eval_results,
        "categories": categories,
        "models": models_meta,
        "default_fusion": eval_results.get("default_fusion_config", {}),
        "best_model_key": best_model,
        "median_density": float(dataset_stats.get("user_anchor_density_1km_median_threshold", 1736.5)),
        "num_users": int(len(users_df)),
        "num_pois": int(len(pois_df)),
        "embed_dim": 64,
    }
    (EDGE_DATA_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # 3. Compact columnar POIs JSON
    pois_payload = {
        "lats": [round(float(x), 6) for x in pois_df["lat"]],
        "lons": [round(float(x), 6) for x in pois_df["lon"]],
        "cat_idx": [int(x) for x in pois_df["cat_idx"]],
        "regions": [1 if r == "dense" else 0 for r in pois_df["region_type"]],
        "checkins": [int(x) for x in pois_df["total_checkins"]],
        "densities": [round(float(x), 1) for x in pois_df["density_1km"]],
        "venue_ids": pois_df["venue_id"].astype(str).tolist(),
    }
    (EDGE_DATA_DIR / "pois.json").write_text(
        json.dumps(pois_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # 4. Compact users metadata JSON
    users_payload = [
        {
            "user_idx": int(r["user_idx"]),
            "raw_user_id": str(r["raw_user_id"]),
            "region_type": str(r["region_type"]),
            "train_count": int(r["train_count"]),
            "test_count": int(r["test_count"]),
            "anchor_poi_idx": int(r["anchor_poi_idx"]),
            "anchor_lat": round(float(r["anchor_lat"]), 6),
            "anchor_lon": round(float(r["anchor_lon"]), 6),
            "anchor_time": str(r["anchor_time"]),
            "anchor_density": round(float(r["anchor_density"]), 1),
        }
        for _, r in users_df.iterrows()
    ]
    (EDGE_DATA_DIR / "users.json").write_text(
        json.dumps(users_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # 5. Sharded user trajectories (100 users per chunk)
    train_groups = {
        int(uid): grp.sort_values("timestamp").tail(40)
        for uid, grp in train_df.groupby("user_idx")
    }
    test_groups = {
        int(uid): grp.sort_values("timestamp")
        for uid, grp in test_df.groupby("user_idx")
    }

    chunk_size = 100
    num_users = len(users_df)
    for start in range(0, num_users, chunk_size):
        chunk_id = start // chunk_size
        chunk_map = {}
        for uid in range(start, min(start + chunk_size, num_users)):
            tr = train_groups.get(uid)
            te = test_groups.get(uid)
            tr_list = (
                [
                    [int(r["poi_idx"]), round(float(r["lat"]), 6), round(float(r["lon"]), 6), str(r["local_time"])]
                    for _, r in tr.iterrows()
                ]
                if tr is not None
                else []
            )
            te_list = (
                [
                    [int(r["poi_idx"]), round(float(r["lat"]), 6), round(float(r["lon"]), 6), str(r["local_time"])]
                    for _, r in te.iterrows()
                ]
                if te is not None
                else []
            )
            chunk_map[str(uid)] = {"tr": tr_list, "te": te_list}
        (TRAJ_DIR / f"chunk_{chunk_id}.json").write_text(
            json.dumps(chunk_map, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )

    # 6. Float32 binary embeddings for all 5 models
    for m_meta in models_meta:
        key = m_meta["key"]
        npz = np.load(EMB_DIR / f"{key}.npz")
        u_emb = npz["user_emb"].astype("<f4")
        p_emb = npz["poi_emb"].astype("<f4")
        if m_meta["use_cosine"]:
            u_emb = l2_normalize_rows(u_emb).astype("<f4")
            p_emb = l2_normalize_rows(p_emb).astype("<f4")
        out_bin = EDGE_DATA_DIR / f"emb_{key}.bin"
        with open(out_bin, "wb") as f:
            f.write(u_emb.tobytes(order="C"))
            f.write(p_emb.tobytes(order="C"))

    total_kb = sum(p.stat().st_size for p in PUBLIC_DIR.rglob("*") if p.is_file()) / 1024.0
    print(f"[Export] Edge assets exported cleanly to {PUBLIC_DIR} (total {total_kb:.1f} KB)")


if __name__ == "__main__":
    export_all()

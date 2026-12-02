"""Data acquisition, cleaning, temporal splitting, and spatial graph construction
for the Foursquare NYC check-in dataset.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import sparse
from sklearn.neighbors import BallTree

try:
    from ml.geo_utils import EARTH_RADIUS_KM
except ImportError:
    from geo_utils import EARTH_RADIUS_KM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASET_URL = "http://www-public.imtbs-tsp.eu/~zhang_da/pub/dataset_tsmc2014.zip"
ZIP_PATH = RAW_DIR / "dataset_tsmc2014.zip"
NYC_TXT_NAME = "dataset_TSMC2014_NYC.txt"
NYC_TXT_PATH = RAW_DIR / NYC_TXT_NAME

# NYC bounding box filter
NYC_LAT_MIN, NYC_LAT_MAX = 40.47, 40.92
NYC_LON_MIN, NYC_LON_MAX = -74.26, -73.68


def download_and_extract() -> Path:
    """Download Foursquare TSMC2014 zip archive if absent and extract NYC txt."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if NYC_TXT_PATH.exists() and NYC_TXT_PATH.stat().st_size > 1_000_000:
        print(f"[Data] Found existing raw file: {NYC_TXT_PATH}")
        return NYC_TXT_PATH

    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 10_000_000:
        print(f"[Data] Downloading {DATASET_URL} ...")
        with requests.get(DATASET_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(ZIP_PATH, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        print(f"[Data] Downloaded {ZIP_PATH.stat().st_size / (1024 * 1024):.2f} MB")

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        matching = [m for m in zf.namelist() if m.endswith(NYC_TXT_NAME)]
        if not matching:
            raise FileNotFoundError(f"{NYC_TXT_NAME} not found inside {ZIP_PATH}")
        member = matching[0]
        with zf.open(member) as src, open(NYC_TXT_PATH, "wb") as dst:
            dst.write(src.read())
    print(f"[Data] Extracted {NYC_TXT_PATH}")
    return NYC_TXT_PATH


def load_and_clean_raw(txt_path: Path) -> pd.DataFrame:
    """Load raw Foursquare NYC txt using latin-1 encoding and clean coordinates/time."""
    cols = [
        "raw_user_id",
        "venue_id",
        "category_id",
        "category",
        "lat",
        "lon",
        "tz_offset",
        "utc_time",
    ]
    df = pd.read_csv(
        txt_path,
        sep="\t",
        header=None,
        names=cols,
        encoding="latin-1",
        dtype={
            "raw_user_id": str,
            "venue_id": str,
            "category_id": str,
            "category": str,
            "lat": float,
            "lon": float,
            "tz_offset": int,
            "utc_time": str,
        },
    )
    raw_count = len(df)
    df = df.dropna(subset=["raw_user_id", "venue_id", "lat", "lon", "utc_time"]).copy()
    df["category"] = df["category"].fillna("Unknown").astype(str).str.strip()

    # Spatial bounding box filter for NYC
    bbox_mask = (
        (df["lat"] >= NYC_LAT_MIN)
        & (df["lat"] <= NYC_LAT_MAX)
        & (df["lon"] >= NYC_LON_MIN)
        & (df["lon"] <= NYC_LON_MAX)
    )
    df = df[bbox_mask].copy()

    # Parse UTC time + tz_offset (in minutes) -> local timestamp
    dt_utc = pd.to_datetime(df["utc_time"], format="%a %b %d %H:%M:%S +0000 %Y", errors="coerce")
    df = df[dt_utc.notna()].copy()
    dt_local = dt_utc[dt_utc.notna()] + pd.to_timedelta(df["tz_offset"], unit="m")
    df["local_time"] = dt_local
    df["timestamp"] = (dt_local.astype("int64") // 10**9).astype(np.int64)

    # Sort deterministically and drop exact duplicate (user, venue, timestamp)
    df = df.sort_values(["raw_user_id", "timestamp", "venue_id"]).drop_duplicates(
        subset=["raw_user_id", "venue_id", "timestamp"]
    )
    print(f"[Data] Raw rows: {raw_count:,} -> Cleaned NYC rows: {len(df):,}")
    return df.reset_index(drop=True)


def kcore_filter(
    df: pd.DataFrame, min_user_checkins: int = 10, min_poi_checkins: int = 10
) -> pd.DataFrame:
    """Iteratively filter users and POIs to satisfy minimum interaction counts."""
    cur = df.copy()
    while True:
        u_counts = cur["raw_user_id"].value_counts()
        v_counts = cur["venue_id"].value_counts()
        valid_u = u_counts[u_counts >= min_user_checkins].index
        valid_v = v_counts[v_counts >= min_poi_checkins].index
        nxt = cur[cur["raw_user_id"].isin(valid_u) & cur["venue_id"].isin(valid_v)]
        if len(nxt) == len(cur):
            break
        cur = nxt

    # If candidate POIs exceed 6000, tighten POI threshold to 12 for fast full-ranking
    if cur["venue_id"].nunique() > 6000 and min_poi_checkins < 12:
        print(
            f"[Data] POI count {cur['venue_id'].nunique()} > 6000, tightening min_poi_checkins=12..."
        )
        return kcore_filter(cur, min_user_checkins=min_user_checkins, min_poi_checkins=12)

    return cur.reset_index(drop=True)


def temporal_split_and_encode(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Encode contiguous indices and perform per-user 80/20 temporal split."""
    df = df.sort_values(["raw_user_id", "timestamp", "venue_id"]).reset_index(drop=True)

    unique_users = sorted(df["raw_user_id"].unique())
    user_map = {u: idx for idx, u in enumerate(unique_users)}

    # Canonical POI attributes (median coords and most frequent category)
    poi_meta = (
        df.groupby("venue_id", sort=True)
        .agg(
            category=("category", lambda s: s.mode().iloc[0]),
            lat=("lat", "median"),
            lon=("lon", "median"),
            total_checkins=("venue_id", "size"),
        )
        .reset_index()
    )
    poi_meta["poi_idx"] = np.arange(len(poi_meta), dtype=np.int64)
    poi_map = dict(zip(poi_meta["venue_id"], poi_meta["poi_idx"]))

    unique_cats = sorted(poi_meta["category"].unique())
    cat_map = {c: idx for idx, c in enumerate(unique_cats)}
    poi_meta["cat_idx"] = poi_meta["category"].map(cat_map).astype(np.int64)

    df["user_idx"] = df["raw_user_id"].map(user_map).astype(np.int64)
    df["poi_idx"] = df["venue_id"].map(poi_map).astype(np.int64)
    df["cat_idx"] = df["poi_idx"].map(dict(zip(poi_meta["poi_idx"], poi_meta["cat_idx"]))).astype(np.int64)

    # Per-user chronological 80/20 split (ensure >=1 test item and >=1 train item)
    train_parts = []
    test_parts = []
    user_records = []

    for uid, grp in df.groupby("user_idx", sort=True):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        n = len(grp)
        split_idx = int(np.floor(n * 0.8))
        split_idx = max(1, min(n - 1, split_idx))
        tr = grp.iloc[:split_idx]
        te = grp.iloc[split_idx:]
        train_parts.append(tr)
        test_parts.append(te)

        anchor = tr.iloc[-1]
        user_records.append(
            {
                "user_idx": int(uid),
                "raw_user_id": str(anchor["raw_user_id"]),
                "train_count": int(len(tr)),
                "test_count": int(len(te)),
                "anchor_poi_idx": int(anchor["poi_idx"]),
                "anchor_lat": float(anchor["lat"]),
                "anchor_lon": float(anchor["lon"]),
                "anchor_time": anchor["local_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "anchor_timestamp": int(anchor["timestamp"]),
            }
        )

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    users_df = pd.DataFrame(user_records)

    # Also store train check-in count per POI
    train_poi_counts = train_df["poi_idx"].value_counts().to_dict()
    poi_meta["train_checkins"] = poi_meta["poi_idx"].map(lambda x: int(train_poi_counts.get(x, 0)))

    return train_df, test_df, poi_meta, users_df


def build_spatial_graph_and_regions(
    pois_df: pd.DataFrame,
    users_df: pd.DataFrame,
    radius_km: float = 1.0,
    k_spatial: int = 8,
    sigma_km: float = 0.5,
) -> tuple[sparse.csr_matrix, pd.DataFrame, pd.DataFrame, dict]:
    """Construct undirected POI-POI spatial adjacency graph and dense/sparse labels."""
    coords_rad = np.radians(pois_df[["lat", "lon"]].to_numpy(dtype=np.float64))
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = radius_km / EARTH_RADIUS_KM

    # Query neighbors within radius_km for spatial edges (include self + k_spatial)
    num_pois = len(pois_df)
    k_query = min(k_spatial + 1, num_pois)
    dists_rad, nbrs = tree.query(coords_rad, k=k_query)
    dists_km = dists_rad * EARTH_RADIUS_KM

    edge_dict: dict[tuple[int, int], float] = {}
    for i in range(num_pois):
        for j_pos in range(k_query):
            j = int(nbrs[i, j_pos])
            d = float(dists_km[i, j_pos])
            if i == j or d > radius_km:
                continue
            w = float(np.exp(-d / sigma_km))
            u, v = (i, j) if i < j else (j, i)
            if (u, v) not in edge_dict or w > edge_dict[(u, v)]:
                edge_dict[(u, v)] = w

    if edge_dict:
        rows, cols, weights = [], [], []
        for (u, v), w in edge_dict.items():
            rows.extend([u, v])
            cols.extend([v, u])
            weights.extend([w, w])
        spatial_adj = sparse.csr_matrix(
            (np.array(weights, dtype=np.float32), (np.array(rows), np.array(cols))),
            shape=(num_pois, num_pois),
        )
    else:
        spatial_adj = sparse.csr_matrix((num_pois, num_pois), dtype=np.float32)

    # Compute local training check-in density within 1.0 km for every POI
    train_counts_arr = pois_df["train_checkins"].to_numpy(dtype=np.float64)
    ind_within_r = tree.query_radius(coords_rad, r=radius_rad)
    poi_density_1km = np.array([train_counts_arr[idx_arr].sum() for idx_arr in ind_within_r], dtype=np.float64)
    poi_density_median = float(np.median(poi_density_1km))

    pois_df = pois_df.copy()
    pois_df["density_1km"] = poi_density_1km
    pois_df["region_type"] = np.where(poi_density_1km >= poi_density_median, "dense", "sparse")

    # Compute anchor local density for each user using train check-in density at anchor
    anchor_coords_rad = np.radians(users_df[["anchor_lat", "anchor_lon"]].to_numpy(dtype=np.float64))
    user_ind_r = tree.query_radius(anchor_coords_rad, r=radius_rad)
    user_density_1km = np.array([train_counts_arr[idx_arr].sum() for idx_arr in user_ind_r], dtype=np.float64)
    user_density_median = float(np.median(user_density_1km))

    users_df = users_df.copy()
    users_df["anchor_density"] = user_density_1km
    users_df["region_type"] = np.where(user_density_1km >= user_density_median, "dense", "sparse")

    region_stats = {
        "spatial_radius_km": radius_km,
        "k_spatial": k_spatial,
        "num_spatial_undirected_edges": len(edge_dict),
        "poi_density_1km_median_threshold": poi_density_median,
        "user_anchor_density_1km_median_threshold": user_density_median,
        "num_dense_pois": int((pois_df["region_type"] == "dense").sum()),
        "num_sparse_pois": int((pois_df["region_type"] == "sparse").sum()),
        "num_dense_users": int((users_df["region_type"] == "dense").sum()),
        "num_sparse_users": int((users_df["region_type"] == "sparse").sum()),
    }
    return spatial_adj, pois_df, users_df, region_stats


def run_pipeline() -> dict:
    """Execute full data preprocessing pipeline and save artifacts."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    txt_path = download_and_extract()
    clean_df = load_and_clean_raw(txt_path)
    core_df = kcore_filter(clean_df, min_user_checkins=10, min_poi_checkins=10)
    train_df, test_df, pois_df, users_df = temporal_split_and_encode(core_df)
    spatial_adj, pois_df, users_df, region_stats = build_spatial_graph_and_regions(
        pois_df, users_df, radius_km=1.0, k_spatial=8, sigma_km=0.5
    )

    keep_cols = ["user_idx", "poi_idx", "cat_idx", "lat", "lon", "timestamp", "local_time"]
    train_out = train_df[keep_cols].copy()
    test_out = test_df[keep_cols].copy()
    train_out["local_time"] = train_out["local_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    test_out["local_time"] = test_out["local_time"].dt.strftime("%Y-%m-%d %H:%M:%S")

    train_out.to_csv(PROCESSED_DIR / "checkins_train.csv", index=False, encoding="utf-8")
    test_out.to_csv(PROCESSED_DIR / "checkins_test.csv", index=False, encoding="utf-8")
    pois_df.to_csv(PROCESSED_DIR / "pois.csv", index=False, encoding="utf-8")
    users_df.to_csv(PROCESSED_DIR / "users.csv", index=False, encoding="utf-8")
    sparse.save_npz(PROCESSED_DIR / "spatial_edges.npz", spatial_adj)

    stats = {
        "dataset": "Foursquare NYC (TSMC2014)",
        "num_users": int(len(users_df)),
        "num_pois": int(len(pois_df)),
        "num_categories": int(pois_df["cat_idx"].nunique()),
        "num_total_checkins": int(len(train_out) + len(test_out)),
        "num_train_checkins": int(len(train_out)),
        "num_test_checkins": int(len(test_out)),
        "train_ratio": round(len(train_out) / (len(train_out) + len(test_out)), 4),
        "time_range_start": str(train_out["local_time"].min()),
        "time_range_end": str(test_out["local_time"].max()),
        "lat_range": [float(pois_df["lat"].min()), float(pois_df["lat"].max())],
        "lon_range": [float(pois_df["lon"].min()), float(pois_df["lon"].max())],
        **region_stats,
    }
    with open(PROCESSED_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[Data] Pipeline complete. Summary:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    run_pipeline()

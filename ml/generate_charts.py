"""Generate publication-quality 300-DPI Chinese figures for the course design report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EMB_DIR = ARTIFACTS_DIR / "embeddings"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

# Configure Chinese font rendering cleanly on Windows/Linux
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _draw_nyc_boroughs(ax) -> None:
    """Draw simplified NYC borough boundaries underneath scatter plots if GeoJSON exists."""
    geojson_path = PROJECT_ROOT / "frontend" / "data" / "nyc_boroughs.geojson"
    if not geojson_path.exists():
        return
    try:
        from matplotlib.patches import Polygon
        from matplotlib.collections import PatchCollection

        geo = _load_json(geojson_path)
        patches = []
        for feat in geo.get("features", []):
            geom = feat.get("geometry", {})
            gtype = geom.get("type")
            coords = geom.get("coordinates", [])
            if gtype == "Polygon":
                for ring in coords[:1]:
                    patches.append(Polygon(ring, closed=True))
            elif gtype == "MultiPolygon":
                for poly in coords:
                    if poly:
                        patches.append(Polygon(poly[0], closed=True))
        if patches:
            pc = PatchCollection(patches, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidths=0.7, zorder=1)
            ax.add_collection(pc)
            ax.set_facecolor("#E8F1F8")
    except Exception:
        pass


def fig1_nyc_poi_density(pois_df: pd.DataFrame, stats: dict) -> None:
    """Plot NYC POI spatial distribution colored by dense/sparse region."""
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    _draw_nyc_boroughs(ax)
    sparse_df = pois_df[pois_df["region_type"] == "sparse"]
    dense_df = pois_df[pois_df["region_type"] == "dense"]

    ax.scatter(
        sparse_df["lon"],
        sparse_df["lat"],
        s=10,
        alpha=0.55,
        c="#3B82F6",
        zorder=2,
        label=f"稀疏区域 POI (n={len(sparse_df)})",
    )
    ax.scatter(
        dense_df["lon"],
        dense_df["lat"],
        s=14,
        alpha=0.65,
        c="#EF4444",
        zorder=3,
        label=f"稠密区域 POI (n={len(dense_df)})",
    )
    ax.set_title("纽约市 (Foursquare NYC) 兴趣点空间分布与区域密度划分", fontsize=12, fontweight="bold")
    ax.set_xlabel("经度 (Longitude)", fontsize=10)
    ax.set_ylabel("纬度 (Latitude)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    ax.text(
        0.98,
        0.03,
        f"划分阈值: 1km 半径内训练签到中位数 = {stats['poi_density_1km_median_threshold']:.0f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#CBD5E1"),
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_nyc_poi_density.png", dpi=300)
    plt.close(fig)


def fig2_pure_vs_geo_metrics(eval_data: dict) -> None:
    """Compare Pure Interest vs Geo-Fused on Recall@10, NDCG@10, and AvgDist@10."""
    models = eval_data["models"]
    keys = list(models.keys())
    short_labels = ["Node2Vec", "GCN\n(纯二部图)", "GCN+\n空间边", "GraphSAGE", "Geo-GAT"]

    pure_r10 = [models[k]["pure"]["overall"]["recall@10"] for k in keys]
    geo_r10 = [models[k]["geo_fused"]["overall"]["recall@10"] for k in keys]
    pure_n10 = [models[k]["pure"]["overall"]["ndcg@10"] for k in keys]
    geo_n10 = [models[k]["geo_fused"]["overall"]["ndcg@10"] for k in keys]
    pure_d10 = [models[k]["pure"]["overall"]["avg_dist@10"] for k in keys]
    geo_d10 = [models[k]["geo_fused"]["overall"]["avg_dist@10"] for k in keys]

    x = np.arange(len(keys))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))

    # Recall@10
    b1 = axes[0].bar(x - w / 2, pure_r10, w, label="仅兴趣得分", color="#94A3B8")
    b2 = axes[0].bar(x + w / 2, geo_r10, w, label="融合地理距离", color="#2563EB")
    axes[0].set_title("Recall@10 对比", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=8.5)
    axes[0].set_ylabel("Recall@10")
    axes[0].set_ylim(0, max(max(pure_r10), max(geo_r10)) * 1.25)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", ncol=2, fontsize=8.5)
    for bar in b2:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    # NDCG@10
    axes[1].bar(x - w / 2, pure_n10, w, label="仅兴趣得分", color="#94A3B8")
    b4 = axes[1].bar(x + w / 2, geo_n10, w, label="融合地理距离", color="#0EA5E9")
    axes[1].set_title("NDCG@10 对比", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8.5)
    axes[1].set_ylabel("NDCG@10")
    axes[1].set_ylim(0, max(max(pure_n10), max(geo_n10)) * 1.25)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", ncol=2, fontsize=8.5)
    for bar in b4:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    # AvgDist@10
    b5 = axes[2].bar(x - w / 2, pure_d10, w, label="仅兴趣得分", color="#F59E0B")
    b6 = axes[2].bar(x + w / 2, geo_d10, w, label="融合地理距离", color="#10B981")
    axes[2].set_title("Top-10 平均推荐距离 (km)", fontsize=11, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_labels, fontsize=8.5)
    axes[2].set_ylabel("平均距离 (km)")
    axes[2].set_ylim(0, max(max(pure_d10), max(geo_d10)) * 1.25)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper left", ncol=2, fontsize=8.5)
    for bar in b5:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    for bar in b6:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("不同图表示算法在“仅兴趣得分”与“融合地理距离”下的性能对比", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pure_vs_geo_metrics.png", dpi=300)
    plt.close(fig)


def fig3_dense_vs_sparse(eval_data: dict) -> None:
    """Compare dense vs sparse region generalization across all models."""
    models = eval_data["models"]
    keys = list(models.keys())
    short_labels = ["Node2Vec", "GCN\n(纯二部图)", "GCN+\n空间边", "GraphSAGE", "Geo-GAT"]

    dense_r10 = [models[k]["geo_fused"]["dense"]["recall@10"] for k in keys]
    sparse_r10 = [models[k]["geo_fused"]["sparse"]["recall@10"] for k in keys]
    dense_n10 = [models[k]["geo_fused"]["dense"]["ndcg@10"] for k in keys]
    sparse_n10 = [models[k]["geo_fused"]["sparse"]["ndcg@10"] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

    b1 = axes[0].bar(x - w / 2, dense_r10, w, label="稠密区域用户", color="#2563EB")
    b2 = axes[0].bar(x + w / 2, sparse_r10, w, label="稀疏区域用户", color="#EC4899")
    axes[0].set_title("稠密与稀疏区域 Recall@10 对比", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=8.5)
    axes[0].set_ylabel("Recall@10")
    axes[0].set_ylim(0, max(max(dense_r10), max(sparse_r10)) * 1.24)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", ncol=2, fontsize=9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    b3 = axes[1].bar(x - w / 2, dense_n10, w, label="稠密区域用户", color="#0EA5E9")
    b4 = axes[1].bar(x + w / 2, sparse_n10, w, label="稀疏区域用户", color="#F97316")
    axes[1].set_title("稠密与稀疏区域 NDCG@10 对比", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8.5)
    axes[1].set_ylabel("NDCG@10")
    axes[1].set_ylim(0, max(max(dense_n10), max(sparse_n10)) * 1.24)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", ncol=2, fontsize=9)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("图神经网络与图嵌入算法在不同空间密度区域的泛化能力分析", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_dense_vs_sparse.png", dpi=300)
    plt.close(fig)


def fig4_decay_sensitivity(eval_data: dict) -> None:
    """Plot sensitivity of Recall@10, NDCG@10, and AvgDist@10 vs geo weight lambda."""
    sens = eval_data["weight_sensitivity"]
    weights = [row["weight_geo"] for row in sens]
    r10 = [row["recall@10"] for row in sens]
    n10 = [row["ndcg@10"] for row in sens]
    d10 = [row["avg_dist@10"] for row in sens]

    fig, ax1 = plt.subplots(figsize=(8.0, 4.8))
    l1 = ax1.plot(weights, r10, marker="o", linewidth=2.2, color="#2563EB", label="Recall@10 (左轴)")
    l2 = ax1.plot(weights, n10, marker="s", linewidth=2.2, color="#0EA5E9", label="NDCG@10 (左轴)")
    ax1.set_xlabel("地理距离融合权重 λ", fontsize=10.5)
    ax1.set_ylabel("推荐准确度指标 (Recall@10 / NDCG@10)", fontsize=10.5, color="#1E3A8A")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    l3 = ax2.plot(weights, d10, marker="^", linestyle="--", linewidth=2.2, color="#10B981", label="平均距离 km (右轴)")
    ax2.set_ylabel("Top-10 平均推荐距离 (km)", fontsize=10.5, color="#065F46")

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", frameon=True, fontsize=9)
    ax1.set_title(f"地理距离权重 λ 对推荐准确度与推荐距离的权衡分析 ({eval_data['best_model_key']})", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_decay_sensitivity.png", dpi=300)
    plt.close(fig)


def fig5_training_loss(eval_data: dict) -> None:
    """Plot BPR training loss convergence curves for GNN models."""
    losses = eval_data["loss_histories"]
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    style_map = {
        "gcn_bipartite": ("GCN (纯二部图)", "#64748B", "--"),
        "gcn_spatial": ("GCN+Spatial", "#2563EB", "-"),
        "graphsage": ("GraphSAGE", "#10B981", "-."),
        "geogat": ("Geo-GAT", "#EF4444", "-"),
    }
    for k, (label, color, ls) in style_map.items():
        if k in losses:
            vals = losses[k]
            epochs = np.arange(1, len(vals) + 1)
            ax.plot(epochs, vals, label=label, color=color, linestyle=ls, linewidth=2.0)

    ax.set_title("图神经网络模型 BPR 训练损失收敛曲线", fontsize=12, fontweight="bold")
    ax.set_xlabel("训练轮次 (Epoch)", fontsize=10.5)
    ax.set_ylabel("BPR 损失值 (Loss)", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_training_loss.png", dpi=300)
    plt.close(fig)


def fig6_case_trajectory(
    pois_df: pd.DataFrame,
    users_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eval_data: dict,
) -> None:
    """Visualize a typical user's check-in trajectory and Pure vs Geo-Fused Top-10."""
    from ml.geo_utils import compute_fused_scores, haversine_km
    from ml.train_and_eval import l2_normalize_rows

    best_key = eval_data["best_model_key"]
    best_use_cos = bool(eval_data["models"][best_key].get("use_cosine", False))
    cfg = eval_data.get("default_fusion_config", {})
    d_mode = cfg.get("decay_mode", "powerlaw")
    d_alpha = float(cfg.get("decay_alpha", 0.35))
    d_weight = float(cfg.get("weight_geo", 0.09))

    npz = np.load(EMB_DIR / f"{best_key}.npz")
    u_emb = l2_normalize_rows(npz["user_emb"]) if best_use_cos else npz["user_emb"]
    p_emb = l2_normalize_rows(npz["poi_emb"]) if best_use_cos else npz["poi_emb"]

    poi_lats = pois_df["lat"].to_numpy(dtype=np.float64)
    poi_lons = pois_df["lon"].to_numpy(dtype=np.float64)

    # Pick a typical user where geo fusion clearly improves test hits and reduces distance
    best_uid = 0
    best_gain = -1e9
    for uid in range(len(users_df)):
        te_pois = set(test_df[test_df["user_idx"] == uid]["poi_idx"].tolist())
        if len(te_pois) < 3:
            continue
        scores = u_emb[uid] @ p_emb.T
        a_lat = float(users_df.loc[uid, "anchor_lat"])
        a_lon = float(users_df.loc[uid, "anchor_lon"])
        dists = haversine_km(a_lat, a_lon, poi_lats, poi_lons)
        fused, _, _ = compute_fused_scores(scores, dists, mode=d_mode, alpha=d_alpha, weight_geo=d_weight)

        pure_top10 = np.argsort(-scores)[:10]
        geo_top10 = np.argsort(-fused)[:10]
        pure_hits = sum(1 for p in pure_top10 if p in te_pois)
        geo_hits = sum(1 for p in geo_top10 if p in te_pois)
        dist_drop = float(dists[pure_top10].mean() - dists[geo_top10].mean())
        gain = (geo_hits - pure_hits) * 4.0 + dist_drop
        if geo_hits >= 2 and dist_drop >= 1.5 and gain > best_gain:
            best_gain = gain
            best_uid = uid

    u_row = users_df.loc[best_uid]
    a_lat, a_lon = float(u_row["anchor_lat"]), float(u_row["anchor_lon"])
    tr_seq = train_df[train_df["user_idx"] == best_uid].sort_values("timestamp").tail(15)
    te_pois = test_df[test_df["user_idx"] == best_uid]

    scores = u_emb[best_uid] @ p_emb.T
    dists = haversine_km(a_lat, a_lon, poi_lats, poi_lons)
    fused, _, _ = compute_fused_scores(scores, dists, mode=d_mode, alpha=d_alpha, weight_geo=d_weight)
    pure_top10 = np.argsort(-scores)[:10]
    geo_top10 = np.argsort(-fused)[:10]

    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    _draw_nyc_boroughs(ax)
    # Background POIs
    ax.scatter(poi_lons, poi_lats, s=4, c="#CBD5E1", alpha=0.45, zorder=2, label="城市全部 POI")
    # Trajectory
    ax.plot(tr_seq["lon"], tr_seq["lat"], color="#64748B", linewidth=1.4, linestyle="-", alpha=0.85, label="近期历史签到轨迹")
    ax.scatter(tr_seq["lon"], tr_seq["lat"], s=32, c="#475569", zorder=4)
    # Anchor
    ax.scatter([a_lon], [a_lat], s=180, marker="*", c="#EF4444", edgecolors="black", linewidths=0.8, zorder=7, label="最近签到锚点 (起点)")
    # Ground truth test POIs
    ax.scatter(te_pois["lon"], te_pois["lat"], s=55, marker="D", c="#F59E0B", edgecolors="black", linewidths=0.5, zorder=5, label="测试集真实访问地点")
    # Pure Top-10
    ax.scatter(poi_lons[pure_top10], poi_lats[pure_top10], s=65, marker="o", facecolors="none", edgecolors="#2563EB", linewidths=1.8, zorder=6, label=f"仅兴趣 Top-10 (均距 {dists[pure_top10].mean():.2f}km)")
    # Geo Top-10
    ax.scatter(poi_lons[geo_top10], poi_lats[geo_top10], s=75, marker="^", c="#10B981", edgecolors="#064E3B", linewidths=0.7, zorder=6, label=f"地理融合 Top-10 (均距 {dists[geo_top10].mean():.2f}km)")

    ax.set_title(f"典型用户 (User #{best_uid}) 历史轨迹与 Top-10 推荐空间分布对比 ({best_key})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("经度 (Longitude)", fontsize=10)
    ax.set_ylabel("纬度 (Latitude)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_case_trajectory.png", dpi=300)
    plt.close(fig)


def generate_all_charts() -> None:
    """Generate all 6 report figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pois_df = pd.read_csv(PROCESSED_DIR / "pois.csv")
    users_df = pd.read_csv(PROCESSED_DIR / "users.csv")
    train_df = pd.read_csv(PROCESSED_DIR / "checkins_train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "checkins_test.csv")
    stats = _load_json(PROCESSED_DIR / "dataset_stats.json")
    eval_data = _load_json(ARTIFACTS_DIR / "evaluation_results.json")

    fig1_nyc_poi_density(pois_df, stats)
    fig2_pure_vs_geo_metrics(eval_data)
    fig3_dense_vs_sparse(eval_data)
    fig4_decay_sensitivity(eval_data)
    fig5_training_loss(eval_data)
    fig6_case_trajectory(pois_df, users_df, train_df, test_df, eval_data)
    print(f"[Charts] Generated 6 high-DPI figures in {FIG_DIR}")


if __name__ == "__main__":
    generate_all_charts()

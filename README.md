# GeoGNN-POI：融合用户签到与地理距离的兴趣点推荐系统

> 沈阳航空航天大学《网络综合课程设计》项目  
> **永久在线演示**：https://geo-poi-recsys.daiyupeng5.workers.dev  
> **演示账号**：`demo` / `Demo123!`（管理员：`admin` / `Admin123!`）

---

## 项目亮点

- **真实数据集与严格时序划分**：基于 Foursquare NYC (TSMC2014) 签到数据集（1,080 名用户、4,974 个 POI、206 个类别、141,954 条签到），按每名用户本地时间严格执行前 80% 训练 / 后 20% 测试切分（零数据泄漏），构建 21,887 条 1km 空间邻接无向边与 22,430 条 6h 时序转移无向边，并以 1km 签到密度中位数划分稠密区（540 用户）与稀疏区（540 用户）。
- **纯 PyTorch GPU 多视图图神经网络**：完整实现并对比 **Node2Vec**、**LightGCN（纯二部图消融）**、**GCN+Spatial（双通道解耦多视图空间融合）**、**GraphSAGE（距离偏置邻居聚合）** 与 **Geo-GAT（空间注意力偏置注入）** 五组模型。
- **四种距离衰减函数**：支持指数衰减（`exponential`）、幂律衰减（`powerlaw`）、高斯衰减（`gaussian`）与**区域密度自适应幂律衰减（`adaptive`）**。
- **双部署形态**：支持本地 FastAPI + SQLite 全栈运行，同时已无缝部署至 **Cloudflare Workers + Static Assets + D1** 边缘无服务器架构，全球毫秒级响应。
- **Spatial-First 科研地理交互前端**：零必需外部 CDN，内置官方纽约五大区 GeoJSON 底图、时空轨迹回放播放器、1/3/5km 距离圈、地图自定义选点、双栏 Top-K 对比抽屉、本地 SVG 多算法评估看板及 POI 收藏/屏蔽名单。

---

## 核心实验结果（Foursquare NYC 严格时序 80/20 划分）

统一融合协议（`powerlaw, α=0.35, λ=0.09`）下，全部 5 组模型均实现 **准确率提升 + 平均推荐距离下降**：

| 模型 | 纯兴趣 Recall@10 | 地理融合 Recall@10 | 纯兴趣 NDCG@10 | 地理融合 NDCG@10 | 平均距离变化 (km) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `node2vec` | 0.3416 | 0.3473 | 0.4350 | 0.4452 | 5.82 → 5.27 |
| `gcn_bipartite` | 0.4001 | 0.4002 | 0.5129 | 0.5206 | 6.00 → 5.25 |
| **`gcn_spatial`** | 0.3992 | **0.4005** | 0.5164 | **0.5229** | 5.94 → 5.18 |
| `graphsage` | 0.3448 | 0.3537 | 0.4361 | 0.4541 | 6.31 → 5.16 |
| `geogat` | 0.3767 | 0.3803 | 0.4847 | 0.4938 | 6.14 → 5.13 |

<p align="center">
  <img src="reports/figures/fig2_pure_vs_geo_metrics.png" width="88%" alt="仅兴趣与地理融合性能对比" />
</p>
<p align="center">
  <img src="reports/figures/fig6_case_trajectory.png" width="68%" alt="典型用户轨迹与 Top-10 空间分布对比" />
</p>

---

## 目录结构

```text
├── ml/                         # 数据流水线、地理衰减工具、5 个纯 PyTorch 图模型、评估与制图
│   ├── data_pipeline.py        # Foursquare NYC 下载清洗、时序划分、空间图与密度区划分
│   ├── geo_utils.py            # Haversine 球面距离与 4 种距离衰减融合
│   ├── models/                 # node2vec.py / gcn.py / graphsage.py / gat.py
│   ├── train_and_eval.py       # CUDA 训练、消融、稠密/稀疏对比与超参敏感性扫描
│   └── generate_charts.py      # 300-DPI 中文科研配图生成
├── backend/                    # 本地 FastAPI 服务、SQLAlchemy + SQLite 与 PBKDF2/HMAC 认证
├── frontend/                   # 离线可用 NYC 矢量地图工作台、SVG 评估看板、收藏屏蔽与历史复盘
├── cloudflare/                 # Cloudflare Workers + Static Assets + D1 边缘部署包
│   ├── src/worker.js           # 边缘推荐推理引擎与 D1 API
│   ├── export_edge_assets.py   # 导出分片轨迹与 Float32 二进制模型嵌入
│   └── wrangler.jsonc          # Workers 与 D1 生产配置
├── deploy/                     # Linux Systemd 最小权限单元、Nginx 反代与 Dockerfile
├── tests/                      # 单元测试、API 安全集成测试与并发压测脚本
├── reports/figures/            # 6 张 300-DPI 论文高清配图
└── artifacts/evaluation_results.json
```

---

## 本地复现与运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 数据清洗、按时间 80/20 切分与空间图构建
python -m ml.data_pipeline

# 3. 训练 5 种图模型并执行全量评估与消融/敏感性实验
python -m ml.train_and_eval

# 4. 生成 6 张 300-DPI 中文课程设计报告配图
python -m ml.generate_charts

# 5. 运行单元测试与接口安全测试
python -m unittest discover -s tests -v

# 6. 启动本地 Web 服务（http://127.0.0.1:8000）
python run.py
```

---

## Cloudflare Workers + D1 部署

```bash
# 1. 导出边缘静态资源与 Float32 嵌入
python -m cloudflare.export_edge_assets

# 2. 进入 cloudflare 目录部署并注入会话密钥
cd cloudflare
npx wrangler deploy
npx wrangler secret put SESSION_SECRET
```

---

## Git 版本管理与分支规范

- `main`：稳定可发布主分支（已打标签 `v1.0.0`，每次合并通过 GitHub Actions CI 校验）。
- `dev`：日常开发集成分支，功能开发请从 `dev` 切出 `feat/<模块>` 分支，完成后 PR 合入。
- 提交信息遵循 **Conventional Commits**（`feat` / `fix` / `docs` / `test` / `chore` / `ci`）。

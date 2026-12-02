"""FastAPI application serving GeoGNN-POI recommendation APIs and static frontend."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.auth import (
    COOKIE_NAME,
    create_access_token,
    get_optional_user,
    hash_password,
    require_user,
    verify_password,
)
from backend.database import PoiPreference, RecommendationLog, User, get_db, init_db
from backend.recommender import PoiRecommenderEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

engine_instance: Optional[PoiRecommenderEngine] = None


def get_recommender() -> PoiRecommenderEngine:
    """Lazy-initialize and return singleton PoiRecommenderEngine."""
    global engine_instance
    if engine_instance is None:
        engine_instance = PoiRecommenderEngine()
    return engine_instance


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    get_recommender()
    yield


app = FastAPI(
    title="GeoGNN-POI 融合用户签到与地理距离的兴趣点推荐系统",
    version="2.0.0",
    lifespan=lifespan,
)


# ---------------- Pydantic Schemas ----------------


class AuthPayload(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=6, max_length=64)


class RecommendRequest(BaseModel):
    user_idx: int = Field(0, ge=0)
    model_name: str = Field("geogat")
    decay_type: str = Field("powerlaw")
    decay_alpha: float = Field(0.5, gt=0.0, le=20.0)
    weight_geo: float = Field(0.18, ge=0.0, le=1.0)
    top_k: int = Field(10, ge=3, le=30)
    custom_lat: Optional[float] = Field(None, ge=40.3, le=41.2)
    custom_lon: Optional[float] = Field(None, ge=-74.5, le=-73.4)
    save_history: bool = Field(True)


class PreferenceRequest(BaseModel):
    poi_idx: int = Field(..., ge=0)
    pref_type: str = Field(..., pattern="^(favorite|blocked)$")
    note: str = Field("", max_length=200)


# ---------------- Auth Routes ----------------


@app.post("/api/auth/register")
def register(payload: AuthPayload, db: Session = Depends(get_db)):
    uname = payload.username.strip()
    if not re.match(r"^[A-Za-z0-9_]{3,32}$", uname):
        raise HTTPException(status_code=400, detail="用户名须为 3-32 位字母、数字或下划线")

    existing = db.query(User).filter(User.username == uname).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail="用户名已存在")

    user = User(username=uname, password_hash=hash_password(payload.password), role="user")
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"message": "注册成功", "user_id": user.user_id, "username": user.username}


@app.post("/api/auth/login")
def login(payload: AuthPayload, response: Response, db: Session = Depends(get_db)):
    uname = payload.username.strip()
    user = db.query(User).filter(User.username == uname).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    token = create_access_token(user.user_id, user.username, user.role)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
    )
    return {
        "message": "登录成功",
        "token": token,
        "user": {"user_id": user.user_id, "username": user.username, "role": user.role},
    }


@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie(key=COOKIE_NAME)
    return {"message": "已安全退出登录"}


@app.get("/api/auth/me")
def get_me(user: Optional[User] = Depends(get_optional_user)):
    if user is None:
        return {"authenticated": False, "user": None}
    return {
        "authenticated": True,
        "user": {"user_id": user.user_id, "username": user.username, "role": user.role},
    }


# ---------------- Dataset & Evaluation Routes ----------------


@app.get("/api/overview")
def get_overview(rec: PoiRecommenderEngine = Depends(get_recommender)):
    return {
        "dataset_stats": rec.dataset_stats,
        "models": rec.get_available_models(),
        "default_fusion": rec.eval_results.get("default_fusion_config", {}),
    }


@app.get("/api/metrics")
def get_metrics(rec: PoiRecommenderEngine = Depends(get_recommender)):
    return rec.eval_results


@app.get("/api/users/sample")
def get_sample_users(
    region: str = Query("all", pattern="^(all|dense|sparse)$"),
    limit: int = Query(50, ge=5, le=200),
    rec: PoiRecommenderEngine = Depends(get_recommender),
):
    return {"users": rec.list_sample_users(region=region, limit=limit)}


@app.get("/api/user/{user_idx}/trajectory")
def get_trajectory(user_idx: int, rec: PoiRecommenderEngine = Depends(get_recommender)):
    try:
        return rec.get_user_trajectory(user_idx)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/map/pois")
def get_map_pois(
    limit: int = Query(2500, ge=200, le=5000),
    rec: PoiRecommenderEngine = Depends(get_recommender),
):
    return {"pois": rec.get_map_pois_sample(limit=limit)}


@app.get("/api/pois/search")
def search_pois(
    q: str = Query("", max_length=64),
    region: str = Query("all", pattern="^(all|dense|sparse)$"),
    limit: int = Query(60, ge=5, le=200),
    rec: PoiRecommenderEngine = Depends(get_recommender),
):
    return {"pois": rec.search_pois(query=q, region=region, limit=limit)}


# ---------------- Core Recommendation Route ----------------


@app.post("/api/recommend")
def recommend(
    req: RecommendRequest,
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
    rec: PoiRecommenderEngine = Depends(get_recommender),
):
    blocked_set: set[int] = set()
    fav_set: set[int] = set()
    if user is not None:
        prefs = db.query(PoiPreference).filter(PoiPreference.user_id == user.user_id).all()
        for pr in prefs:
            if pr.pref_type == "blocked":
                blocked_set.add(int(pr.poi_idx))
            elif pr.pref_type == "favorite":
                fav_set.add(int(pr.poi_idx))

    try:
        result = rec.recommend(
            user_idx=req.user_idx,
            model_name=req.model_name,
            decay_type=req.decay_type,
            decay_alpha=req.decay_alpha,
            weight_geo=req.weight_geo,
            top_k=req.top_k,
            custom_lat=req.custom_lat,
            custom_lon=req.custom_lon,
            blocked_pois=blocked_set,
            favorite_pois=fav_set,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved_log_id = None
    if user is not None and req.save_history:
        log_entry = RecommendationLog(
            user_id=user.user_id,
            target_dataset_user_idx=req.user_idx,
            model_name=req.model_name,
            decay_type=req.decay_type,
            decay_alpha=req.decay_alpha,
            weight_geo=req.weight_geo,
            top_k=req.top_k,
            anchor_lat=result["anchor"]["lat"],
            anchor_lon=result["anchor"]["lon"],
            pure_avg_dist=result["summary"]["pure_avg_dist_km"],
            fused_avg_dist=result["summary"]["fused_avg_dist_km"],
            result_json=json.dumps(result, ensure_ascii=False),
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)
        saved_log_id = log_entry.log_id

    result["saved_log_id"] = saved_log_id
    return result


# ---------------- POI Preferences (Whitelist/Blacklist) ----------------


@app.get("/api/preferences")
def list_preferences(user: User = Depends(require_user), db: Session = Depends(get_db)):
    rows = (
        db.query(PoiPreference)
        .filter(PoiPreference.user_id == user.user_id)
        .order_by(PoiPreference.created_at.desc())
        .all()
    )
    return {
        "preferences": [
            {
                "pref_id": r.pref_id,
                "poi_idx": r.poi_idx,
                "poi_name": r.poi_name,
                "pref_type": r.pref_type,
                "note": r.note,
                "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for r in rows
        ]
    }


@app.post("/api/preferences")
def add_preference(
    payload: PreferenceRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
    rec: PoiRecommenderEngine = Depends(get_recommender),
):
    if payload.poi_idx < 0 or payload.poi_idx >= len(rec.poi_names):
        raise HTTPException(status_code=404, detail="指定的 POI 不存在")

    existing = (
        db.query(PoiPreference)
        .filter(
            PoiPreference.user_id == user.user_id,
            PoiPreference.poi_idx == payload.poi_idx,
            PoiPreference.pref_type == payload.pref_type,
        )
        .first()
    )
    if existing is not None:
        raise HTTPException(status_code=409, detail="该兴趣点已存在于对应名单中")

    # Remove opposite preference if present so a POI isn't both favorite & blocked
    db.query(PoiPreference).filter(
        PoiPreference.user_id == user.user_id,
        PoiPreference.poi_idx == payload.poi_idx,
    ).delete()

    poi_name = rec.poi_names[payload.poi_idx]
    item = PoiPreference(
        user_id=user.user_id,
        poi_idx=payload.poi_idx,
        poi_name=poi_name,
        pref_type=payload.pref_type,
        note=payload.note.strip(),
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return {
        "message": "添加成功",
        "preference": {
            "pref_id": item.pref_id,
            "poi_idx": item.poi_idx,
            "poi_name": item.poi_name,
            "pref_type": item.pref_type,
            "note": item.note,
            "created_at": item.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }


@app.delete("/api/preferences/{pref_id}")
def delete_preference(
    pref_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    row = (
        db.query(PoiPreference)
        .filter(PoiPreference.pref_id == pref_id, PoiPreference.user_id == user.user_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="记录不存在或无权删除")
    db.delete(row)
    db.commit()
    return {"message": "已移除规则"}


# ---------------- Recommendation History Routes ----------------


@app.get("/api/history")
def list_history(user: User = Depends(require_user), db: Session = Depends(get_db)):
    rows = (
        db.query(RecommendationLog)
        .filter(RecommendationLog.user_id == user.user_id)
        .order_by(RecommendationLog.created_at.desc(), RecommendationLog.log_id.desc())
        .limit(100)
        .all()
    )
    return {
        "history": [
            {
                "log_id": r.log_id,
                "target_dataset_user_idx": r.target_dataset_user_idx,
                "model_name": r.model_name,
                "decay_type": r.decay_type,
                "decay_alpha": r.decay_alpha,
                "weight_geo": r.weight_geo,
                "top_k": r.top_k,
                "anchor_lat": round(r.anchor_lat, 5),
                "anchor_lon": round(r.anchor_lon, 5),
                "pure_avg_dist": r.pure_avg_dist,
                "fused_avg_dist": r.fused_avg_dist,
                "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for r in rows
        ]
    }


@app.get("/api/history/{log_id}")
def get_history_detail(
    log_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    row = (
        db.query(RecommendationLog)
        .filter(RecommendationLog.log_id == log_id, RecommendationLog.user_id == user.user_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="历史记录不存在或无权访问")
    return {"log_id": row.log_id, "detail": json.loads(row.result_json)}


@app.delete("/api/history/{log_id}")
def delete_history_item(
    log_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    row = (
        db.query(RecommendationLog)
        .filter(RecommendationLog.log_id == log_id, RecommendationLog.user_id == user.user_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="历史记录不存在或无权删除")
    db.delete(row)
    db.commit()
    return {"message": "记录已删除"}


@app.delete("/api/history")
def clear_history(user: User = Depends(require_user), db: Session = Depends(get_db)):
    deleted = (
        db.query(RecommendationLog)
        .filter(RecommendationLog.user_id == user.user_id)
        .delete()
    )
    db.commit()
    return {"message": f"已清空 {deleted} 条历史记录"}


# ---------------- Static Frontend Mounting ----------------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return {"status": "backend ready", "message": "Frontend index.html not yet built."}
    return FileResponse(str(index_path))

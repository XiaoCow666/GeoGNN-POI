"""API integration, security (SQLi & isolation), preference filtering, and history tests."""

from __future__ import annotations

import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

# Use an isolated temporary SQLite DB for tests before importing backend modules
_TMP_DB = Path(tempfile.gettempdir()) / "test_geo_poi_recsys.db"
if _TMP_DB.exists():
    _TMP_DB.unlink()
os.environ["POI_RECSYS_DB_URL"] = f"sqlite:///{_TMP_DB.as_posix()}"

import requests  # noqa: E402
import uvicorn  # noqa: E402
from backend.app import app  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestGeoPoiAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="warning")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()

        # Wait until server is accepting requests
        for _ in range(60):
            try:
                r = requests.get(f"{cls.base_url}/api/overview", timeout=1)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

        cls.session = requests.Session()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.session.close()
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        if _TMP_DB.exists():
            try:
                _TMP_DB.unlink()
            except OSError:
                pass

    def test_01_overview_and_metrics(self) -> None:
        r = self.session.get(f"{self.base_url}/api/overview")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertGreaterEqual(data["dataset_stats"]["num_users"], 1000)
        self.assertGreaterEqual(len(data["models"]), 5)

        rm = self.session.get(f"{self.base_url}/api/metrics")
        self.assertEqual(rm.status_code, 200)
        self.assertIn("gcn_spatial", rm.json()["models"])

    def test_02_auth_register_login_sqli_protection(self) -> None:
        r_dup = self.session.post(
            f"{self.base_url}/api/auth/register",
            json={"username": "demo", "password": "Password123"},
        )
        self.assertEqual(r_dup.status_code, 409)

        r_reg = self.session.post(
            f"{self.base_url}/api/auth/register",
            json={"username": "tester_a", "password": "Pass1234!"},
        )
        self.assertEqual(r_reg.status_code, 200)

        r_sqli = self.session.post(
            f"{self.base_url}/api/auth/login",
            json={"username": "' OR '1'='1", "password": "password123"},
        )
        self.assertEqual(r_sqli.status_code, 401)

        r_bad = self.session.post(
            f"{self.base_url}/api/auth/login",
            json={"username": "tester_a", "password": "wrong_pass"},
        )
        self.assertEqual(r_bad.status_code, 401)

        r_ok = self.session.post(
            f"{self.base_url}/api/auth/login",
            json={"username": "tester_a", "password": "Pass1234!"},
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["user"]["username"], "tester_a")

    def test_03_recommend_and_geo_distance_reduction(self) -> None:
        r = self.session.post(
            f"{self.base_url}/api/recommend",
            json={
                "user_idx": 0,
                "model_name": "gcn_spatial",
                "decay_type": "adaptive",
                "decay_alpha": 0.5,
                "weight_geo": 0.35,
                "top_k": 10,
                "save_history": True,
            },
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body["pure_top_k"]), 10)
        self.assertEqual(len(body["fused_top_k"]), 10)
        self.assertLessEqual(
            body["summary"]["fused_avg_dist_km"],
            body["summary"]["pure_avg_dist_km"],
        )
        self.assertIsNotNone(body["saved_log_id"])

    def test_04_preferences_block_filtering(self) -> None:
        r1 = self.session.post(
            f"{self.base_url}/api/recommend",
            json={"user_idx": 1, "model_name": "gcn_spatial", "top_k": 5, "save_history": False},
        )
        top_poi = r1.json()["fused_top_k"][0]["poi_idx"]

        r_add = self.session.post(
            f"{self.base_url}/api/preferences",
            json={"poi_idx": top_poi, "pref_type": "blocked", "note": "unit test block"},
        )
        self.assertEqual(r_add.status_code, 200)
        pref_id = r_add.json()["preference"]["pref_id"]

        r2 = self.session.post(
            f"{self.base_url}/api/recommend",
            json={"user_idx": 1, "model_name": "gcn_spatial", "top_k": 5, "save_history": False},
        )
        new_pois = [x["poi_idx"] for x in r2.json()["fused_top_k"]]
        self.assertNotIn(top_poi, new_pois)

        r_del = self.session.delete(f"{self.base_url}/api/preferences/{pref_id}")
        self.assertEqual(r_del.status_code, 200)

    def test_05_history_isolation_and_deletion(self) -> None:
        rh = self.session.get(f"{self.base_url}/api/history")
        self.assertEqual(rh.status_code, 200)
        items = rh.json()["history"]
        self.assertGreaterEqual(len(items), 1)
        log_id = items[0]["log_id"]

        self.session.post(
            f"{self.base_url}/api/auth/register",
            json={"username": "tester_b", "password": "Pass1234!"},
        )
        self.session.post(
            f"{self.base_url}/api/auth/login",
            json={"username": "tester_b", "password": "Pass1234!"},
        )
        rh_b = self.session.get(f"{self.base_url}/api/history")
        self.assertEqual(len(rh_b.json()["history"]), 0)

        r_iso = self.session.delete(f"{self.base_url}/api/history/{log_id}")
        self.assertEqual(r_iso.status_code, 404)

        self.session.post(
            f"{self.base_url}/api/auth/login",
            json={"username": "tester_a", "password": "Pass1234!"},
        )
        r_del = self.session.delete(f"{self.base_url}/api/history/{log_id}")
        self.assertEqual(r_del.status_code, 200)


if __name__ == "__main__":
    unittest.main()

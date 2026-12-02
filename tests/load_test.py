"""Concurrent HTTP load test script against running GeoGNN-POI server."""

from __future__ import annotations

import concurrent.futures
import time

import numpy as np
import requests


def run_load_test(
    base_url: str = "http://127.0.0.1:8000",
    total_requests: int = 100,
    concurrency: int = 10,
) -> None:
    session = requests.Session()

    def _hit(i: int) -> tuple[int, float]:
        t0 = time.perf_counter()
        resp = session.post(
            f"{base_url}/api/recommend",
            json={
                "user_idx": i % 50,
                "model_name": "gcn_spatial",
                "decay_type": "powerlaw",
                "decay_alpha": 0.35,
                "weight_geo": 0.09,
                "top_k": 10,
                "save_history": False,
            },
            timeout=10,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status_code, dt_ms

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(_hit, range(total_requests)))
    wall_sec = time.perf_counter() - t_start

    statuses = [r[0] for r in results]
    latencies = np.array([r[1] for r in results], dtype=np.float64)
    ok_count = sum(1 for s in statuses if s == 200)

    print(f"=== Concurrent Load Test ({total_requests} requests, concurrency={concurrency}) ===")
    print(f"HTTP 200 Success : {ok_count}/{total_requests} ({ok_count / total_requests * 100:.1f}%)")
    print(f"Total Wall Time  : {wall_sec:.3f} s")
    print(f"Throughput (QPS) : {total_requests / wall_sec:.2f} req/s")
    print(f"Mean Latency     : {latencies.mean():.2f} ms")
    print(f"P50 Latency      : {np.percentile(latencies, 50):.2f} ms")
    print(f"P95 Latency      : {np.percentile(latencies, 95):.2f} ms")


if __name__ == "__main__":
    run_load_test()

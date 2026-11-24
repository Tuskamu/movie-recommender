"""Load test: does a busy /recommendations endpoint slow down /health?

Start the server first (without --reload):
    uvicorn recommender.api.main:app
Then, in a second terminal:
    python scripts/bench_api.py
"""

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import time

import httpx

MAX_USER_ID = 200_948


async def flood(client: httpx.AsyncClient, k: int, stop_at: float, out: list[float]) -> None:
    while time.perf_counter() < stop_at:
        user_id = random.randint(1, MAX_USER_ID)
        start = time.perf_counter()
        response = await client.get(f"/recommendations/{user_id}", params={"k": k})
        response.raise_for_status()
        out.append(time.perf_counter() - start)


async def probe(
    client: httpx.AsyncClient, interval: float, stop_at: float, out: list[float]
) -> None:
    while time.perf_counter() < stop_at:
        start = time.perf_counter()
        response = await client.get("/health")
        response.raise_for_status()
        out.append(time.perf_counter() - start)
        await asyncio.sleep(interval)


def summarize(name: str, latencies: list[float], duration: float | None = None) -> None:
    ms = sorted(x * 1000 for x in latencies)
    q = statistics.quantiles(ms, n=100, method="inclusive")
    line = (
        f"{name:<17} n={len(ms):>6}  p50={q[49]:7.1f}ms  p95={q[94]:7.1f}ms  "
        f"p99={q[98]:7.1f}ms  max={ms[-1]:7.1f}ms"
    )
    if duration is not None:
        line += f"  throughput={len(ms) / duration:,.0f} req/s"
    print(line)


async def main(args: argparse.Namespace) -> None:
    limits = httpx.Limits(max_connections=args.concurrency + 1)
    async with httpx.AsyncClient(base_url=args.url, limits=limits, timeout=30) as client:
        await client.get("/health")

        idle: list[float] = []
        await probe(client, args.interval, time.perf_counter() + 3, idle)

        recs: list[float] = []
        loaded: list[float] = []
        stop_at = time.perf_counter() + args.duration
        await asyncio.gather(
            *(flood(client, args.k, stop_at, recs) for _ in range(args.concurrency)),
            probe(client, args.interval, stop_at, loaded),
        )

    print(f"concurrency={args.concurrency}  k={args.k}  duration={args.duration}s")
    summarize("health (idle)", idle)
    summarize("health (loaded)", loaded)
    summarize("recommendations", recs, args.duration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--interval", type=float, default=0.05)
    asyncio.run(main(parser.parse_args()))

"""Run a Locust load test and record latency, throughput, cache and cost.

    python loadtest/run.py --users 20 --duration 3m
    python loadtest/run.py --host https://your-demo.sslip.io --metrics-url http://localhost:8000/metrics

Steps: snapshot /metrics -> run Locust headless -> snapshot /metrics again ->
write loadtest/results/<timestamp>-<label>.json and append a row to
loadtest/results/RESULTS.md. Cost and cache numbers come from the server's own
Prometheus counters (the same ones Grafana shows), so they reflect what the
service actually spent, not an estimate.

Before a load test, raise the per-user rate limit on the server
(RATE_LIMIT=100000/minute) or most requests will be 429s by design.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def scrape(url: str) -> dict[str, float] | None:
    try:
        text = httpx.get(url, timeout=10).text
    except httpx.HTTPError as e:
        print(f"!! could not scrape {url}: {e}; cost and cache stats will be missing")
        return None
    out = {"queries_ok": 0.0, "queries_cached": 0.0, "queries_other": 0.0,
           "cost": 0.0, "tok_in": 0.0, "tok_out": 0.0, "rate_limited": 0.0}
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            if s.name == "secure_rag_queries_total":
                if s.labels["outcome"] == "ok":
                    out["queries_ok"] += s.value
                    if s.labels["cached"] == "true":
                        out["queries_cached"] += s.value
                else:
                    out["queries_other"] += s.value
            elif s.name == "secure_rag_llm_cost_usd_total":
                out["cost"] += s.value
            elif s.name == "secure_rag_llm_tokens_total":
                out["tok_in" if s.labels["kind"] == "input" else "tok_out"] += s.value
            elif s.name == "secure_rag_rate_limited_total":
                out["rate_limited"] += s.value
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:8000")
    ap.add_argument("--metrics-url", default=None, help="default: <host>/metrics")
    ap.add_argument("--users", type=int, default=20)
    ap.add_argument("--spawn-rate", type=float, default=2)
    ap.add_argument("--duration", default="3m")
    ap.add_argument("--label", default=None, help="e.g. groq, mock, no-cache")
    args = ap.parse_args()
    metrics_url = args.metrics_url or f"{args.host.rstrip('/')}/metrics"
    RESULTS.mkdir(exist_ok=True)

    cfg = httpx.get(f"{args.host.rstrip('/')}/config", timeout=10).json()
    label = args.label or cfg["generator"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    prefix = RESULTS / f"{stamp}-{label}"

    before = scrape(metrics_url)
    cmd = [sys.executable, "-m", "locust", "-f", str(HERE / "locustfile.py"), "--headless",
           "-u", str(args.users), "-r", str(args.spawn_rate), "-t", args.duration,
           "--host", args.host, "--csv", str(prefix), "--only-summary"]
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=False, env={**os.environ})
    after = scrape(metrics_url)

    with open(f"{prefix}_stats.csv", newline="") as f:
        rows = {r["Name"]: r for r in csv.DictReader(f)}
    q = rows.get("/query")
    if q is None:
        sys.exit("no /query rows in Locust output; did the test run?")
    n, fails = int(q["Request Count"]), int(q["Failure Count"])
    result = {
        "timestamp_utc": stamp, "label": label, "host": args.host, "users": args.users,
        "duration": args.duration, "generator": cfg["generator"], "model": cfg["model"],
        "reranker": cfg["reranker"], "requests": n, "failures": fails,
        "error_rate": round(fails / n, 4) if n else None,
        "rps": round(float(q["Requests/s"]), 2),
        "p50_ms": float(q["50%"]), "p95_ms": float(q["95%"]), "p99_ms": float(q["99%"]),
    }
    if before and after:
        d = {k: after[k] - before[k] for k in before}
        ok = d["queries_ok"]
        uncached = ok - d["queries_cached"]
        result.update({
            "server_ok_queries": int(ok),
            "cache_hit_rate": round(d["queries_cached"] / ok, 4) if ok else None,
            "llm_cost_usd": round(d["cost"], 6),
            "cost_per_1k_queries_usd": round(1000 * d["cost"] / ok, 4) if ok else None,
            "cost_per_1k_uncached_usd": round(1000 * d["cost"] / uncached, 4) if uncached else None,
            "avg_input_tokens": round(d["tok_in"] / uncached, 1) if uncached else None,
            "avg_output_tokens": round(d["tok_out"] / uncached, 1) if uncached else None,
            "rate_limited": int(d["rate_limited"]),
        })
        if d["rate_limited"]:
            print(f"!! {int(d['rate_limited'])} requests were rate-limited; raise RATE_LIMIT on the server")
    Path(f"{prefix}.json").write_text(json.dumps(result, indent=2))

    md = RESULTS / "RESULTS.md"
    if not md.exists():
        md.write_text("| when (UTC) | label | model | users | requests | errors | rps | p50 ms | p95 ms "
                      "| cache hit | $ / 1k queries | $ / 1k uncached |\n"
                      "|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    fmt = lambda v, spec="": "n/a" if v is None else format(v, spec)  # noqa: E731
    with md.open("a") as f:
        f.write(f"| {stamp} | {label} | {cfg['model']} | {args.users} | {n} | {fmt(result['error_rate'], '.1%')} "
                f"| {result['rps']} | {result['p50_ms']:.0f} | {result['p95_ms']:.0f} "
                f"| {fmt(result.get('cache_hit_rate'), '.0%')} | {fmt(result.get('cost_per_1k_queries_usd'))} "
                f"| {fmt(result.get('cost_per_1k_uncached_usd'))} |\n")
    print(json.dumps(result, indent=2))
    print(f"\nwrote {prefix}.json and appended to {md}")


if __name__ == "__main__":
    main()

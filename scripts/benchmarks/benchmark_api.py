#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Measure warm HTTP game operations against a local single-worker API process."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import resource
import socket
import statistics
import subprocess
import sys
import tempfile
import time

from poker_bot.evaluation.runtime import hardware


def request(connection, method, path, body=None):
    data = None if body is None else json.dumps(body)
    connection.request(method, path, body=data, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    contents = response.read()
    if response.status >= 400:
        raise RuntimeError(f"benchmark request failed with HTTP {response.status}")
    return json.loads(contents) if contents else None


def step(connection, view):
    path = f"/sessions/{view['session_id']}"
    body = {"expected_revision": view["revision"]}
    kind = "new_hand" if view["terminated"] else "action"
    if kind == "action":
        body["action_id"] = 1
    start = time.perf_counter()
    result = request(connection, "POST", path + ("/hands" if kind == "new_hand" else "/actions"), body)
    elapsed_ms = (time.perf_counter() - start) * 1000
    if result["player_to_act"] not in (0, None):
        raise RuntimeError("API returned before completing the bot's turns")
    return result, elapsed_ms, kind


def summary(samples):
    ordered = sorted(samples)
    return {
        "count": len(samples), "p50_ms": statistics.median(samples),
        "p95_ms": ordered[max(0, (95 * len(samples) + 99) // 100 - 1)],
        "max_ms": ordered[-1],
    }


def benchmark_case(port, concurrency, operations, warmup):
    def worker(index):
        with closing(HTTPConnection("127.0.0.1", port, timeout=30)) as connection:
            view = request(connection, "POST", "/sessions")
            for _ in range(warmup):
                view, _, _ = step(connection, view)
            measurements = []
            for _ in range(operations // concurrency + (index < operations % concurrency)):
                view, elapsed, kind = step(connection, view)
                measurements.append((elapsed, kind))
            request(connection, "DELETE", f"/sessions/{view['session_id']}")
            return measurements
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(worker, range(concurrency)))
    measurements = [item for result in results for item in result]
    return {
        "concurrent_sessions": concurrency, "warmup_operations_per_session": warmup,
        "latency": summary([elapsed for elapsed, _ in measurements]),
        "operation_counts": {kind: sum(item[1] == kind for item in measurements) for kind in ("action", "new_hand")},
    }


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=root / "models/trained_policy.pt")
    parser.add_argument("--requests", type=int, default=500, help="Measured operations per concurrency case")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up operations per session")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 10])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.requests, *args.concurrency) <= 0 or args.warmup < 0 or args.requests < max(args.concurrency):
        parser.error("requests must cover all positive concurrency counts; warmup must be nonnegative")
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    checkpoint = args.checkpoint.resolve()
    environment = dict(os.environ, POKER_MODEL_PATH=str(checkpoint), POKER_TORCH_THREADS="1",
                       POKER_MAX_SESSIONS=str(max(args.concurrency)), POKER_SESSION_TTL_SECONDS="1800",
                       POKER_CREATE_PER_MINUTE="1000000", POKER_CREATE_BURST="1000000",
                       POKER_MUTATION_PER_MINUTE="1000000", POKER_MUTATION_BURST="1000000",
                       POKER_MODEL_SHA256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "poker_bot.api", "--port", str(port)],
            cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30
            while True:
                if process.poll() is not None:
                    raise RuntimeError("API process exited before becoming ready")
                try:
                    with closing(HTTPConnection("127.0.0.1", port, timeout=1)) as connection:
                        health = request(connection, "GET", "/healthz")
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("API startup timed out") from None
                    time.sleep(0.05)
            results = [benchmark_case(port, count, args.requests, args.warmup) for count in args.concurrency]
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        # This process has spawned only the API child when resource usage is read.
        peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        peak_rss_bytes = int(peak_rss if sys.platform == "darwin" else peak_rss * 1024)
        log.seek(0)
        inference_ms = [float(value) for value in re.findall(rb"policy_inference duration_ms=([0-9.]+)", log.read())]
    report = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "hardware": hardware(),
        "python": platform.python_version(),
        "library_versions": {name: version(name) for name in ("torch", "numpy", "pokerkit", "fastapi", "uvicorn")},
        "model_sha256": health["model_sha256"], "device": health["device"], "torch_threads": 1,
        "backend_processes": 1, "backend_peak_rss_bytes": peak_rss_bytes,
        "workload": "loopback HTTP/1.1 with connection reuse; human check/calls; new hand after termination",
        "measurement": "warm request serialization, server game progression/inference, transfer and response decoding; excludes session creation",
        "rate_limit_scope": "Budgets raised to 1,000,000/minute and burst for this isolated localhost benchmark; limiter checks remain enabled",
        "results": results,
        "policy_inference_including_warmup": summary(inference_ms) if inference_ms else None,
    }
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(contents)
    print(contents, end="")


if __name__ == "__main__":
    main()

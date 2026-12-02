"""Latency / throughput / per-GPU load summaries.

Definitions (per batch of B requests decoded together, N new tokens each):
  ttft     time from request start until the first output token (prefill + 1 token)
  itl      gap between consecutive output tokens (inter-token latency)
  tpot     mean itl of a request = (latency - ttft) / (N - 1)
  latency  time from request start until the last token
  throughput  output tokens per second of wall time, summed over the batch
"""
from __future__ import annotations

import numpy as np


def _dist(xs) -> dict:
    if len(xs) == 0:
        return {}
    a = np.asarray(xs, dtype=float)
    return {
        "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
    }


def batch_record(stamps: list[float], batch_size: int) -> dict:
    n = len(stamps)
    itl = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
    return {
        "ttft_ms": stamps[0] * 1e3,
        "tpot_ms": (stamps[-1] - stamps[0]) * 1e3 / (n - 1) if n > 1 else float("nan"),
        "latency_ms": stamps[-1] * 1e3,
        "out_tokens": n * batch_size,
        "tokens_per_s": n * batch_size / stamps[-1],
        "itl_ms": itl,
    }


def _imbalance(vals, alive) -> float:
    live = [v for v, a in zip(vals, alive) if a]
    mean = sum(live) / len(live) if live else 0.0
    return max(live) / mean if mean > 0 else float("nan")


def gpu_summary(totals: dict, alive: list[bool]) -> dict:
    """totals: GpuMonitor.totals() (or a difference of two snapshots)."""
    tok, busy, rer = totals["tokens"], totals["busy_ms"], totals["rerouted"]
    tsum, bsum = sum(tok) or 1.0, sum(busy) or 1.0
    return {
        "alive": list(alive),
        "traffic_share": [t / tsum for t in tok],
        "compute_share": [b / bsum for b in busy],
        "busy_ms": list(busy),
        "rerouted_assignments": list(rer),
        "rerouted_frac": sum(rer) / tsum,
        # max / mean over GPUs that still host a healthy expert; 1.0 == perfectly even
        "traffic_imbalance": _imbalance(tok, alive),
        "compute_imbalance": _imbalance(busy, alive),
    }


def summarize(records: list[dict]) -> dict:
    if not records:
        return {}
    batch_size = records[0]["batch_size"]
    wall_s = sum(r["latency_ms"] for r in records) / 1e3
    out_tokens = sum(r["out_tokens"] for r in records)
    return {
        "batches": len(records),
        "requests": len(records) * batch_size,
        "ttft_ms": _dist([r["ttft_ms"] for r in records]),
        "tpot_ms": _dist([r["tpot_ms"] for r in records]),
        "itl_ms": _dist([x for r in records for x in r["itl_ms"]]),
        "latency_ms": _dist([r["latency_ms"] for r in records]),
        "throughput_tok_s": out_tokens / wall_s,
        "throughput_req_s": len(records) * batch_size / wall_s,
    }


def diff_totals(now: dict, then: dict) -> dict:
    return {k: [a - b for a, b in zip(now[k], then[k])] for k in now}

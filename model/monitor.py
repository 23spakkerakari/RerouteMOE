"""Per-GPU traffic and compute monitoring.

GpuMonitor tracks, for every logical GPU:
  * traffic  - (token, expert) assignments dispatched to experts on that GPU
  * compute  - time the GPU spent executing expert MLPs (CUDA event timing)
  * rerouted - assignments that landed there only because another expert failed
The load-aware policy reads a normalised blend of the traffic/compute EMAs.

NvmlSampler is an optional background thread that logs hardware-level
utilisation / memory / power from NVML to a CSV for the whole run.
"""
from __future__ import annotations

import csv
import threading
import time


class GpuMonitor:
    def __init__(self, num_gpus: int):
        self.n = num_gpus
        self.configure()
        self.reset()

    def configure(self, ema_beta: float = 0.9, w_tokens: float = 0.5, w_busy: float = 0.5) -> None:
        self.beta, self.w_tokens, self.w_busy = ema_beta, w_tokens, w_busy

    def reset(self) -> None:
        """Forget everything, including the EMAs."""
        self.ema_tokens = None
        self.ema_busy = None
        self._step_tokens = [0.0] * self.n
        self._step_busy = [0.0] * self.n
        self.reset_totals()

    def reset_totals(self) -> None:
        """Zero the cumulative counters but keep the EMAs (used after warmup)."""
        self.total_tokens = [0.0] * self.n
        self.total_busy_ms = [0.0] * self.n
        self.total_rerouted = [0.0] * self.n
        self.steps = 0

    def record(self, gpu: int, tokens: float, busy_ms: float, rerouted: float = 0.0) -> None:
        self._step_tokens[gpu] += tokens
        self._step_busy[gpu] += busy_ms
        self.total_tokens[gpu] += tokens
        self.total_busy_ms[gpu] += busy_ms
        self.total_rerouted[gpu] += rerouted

    def end_step(self) -> None:
        b = self.beta
        if self.ema_tokens is None:
            self.ema_tokens, self.ema_busy = list(self._step_tokens), list(self._step_busy)
        else:
            self.ema_tokens = [b * a + (1 - b) * x for a, x in zip(self.ema_tokens, self._step_tokens)]
            self.ema_busy = [b * a + (1 - b) * x for a, x in zip(self.ema_busy, self._step_busy)]
        self._step_tokens = [0.0] * self.n
        self._step_busy = [0.0] * self.n
        self.steps += 1

    @staticmethod
    def _normalise(vals, alive):
        live = [v for v, a in zip(vals, alive) if a]
        mean = sum(live) / len(live) if live else 0.0
        if mean <= 0:
            return None
        return [v / mean if a else 0.0 for v, a in zip(vals, alive)]

    def normalized_load(self, alive: list[bool]) -> list[float]:
        """Per-GPU load where 1.0 == mean over GPUs that still host a healthy
        expert. Blend of traffic and compute EMAs; neutral (1.0) with no data."""
        neutral = [1.0 if a else 0.0 for a in alive]
        if self.ema_tokens is None:
            return neutral
        parts = []
        for vals, w in ((self.ema_tokens, self.w_tokens), (self.ema_busy, self.w_busy)):
            norm = self._normalise(vals, alive)
            if norm is not None and w > 0:
                parts.append((norm, w))
        if not parts:
            return neutral
        wsum = sum(w for _, w in parts)
        return [sum(norm[g] * w for norm, w in parts) / wsum for g in range(self.n)]

    def totals(self) -> dict:
        return {
            "tokens": list(self.total_tokens),
            "busy_ms": list(self.total_busy_ms),
            "rerouted": list(self.total_rerouted),
        }


class NvmlSampler:
    """Samples NVML utilisation/memory/power for all visible GPUs into a CSV."""

    def __init__(self, path: str, interval_s: float = 0.5):
        self.path, self.interval = path, interval_s
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> bool:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        except Exception as exc:  # no NVML (CPU box, missing package): monitoring is optional
            print(f"[nvml] disabled: {exc}")
            return False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        nv = self._nvml
        t0 = time.perf_counter()
        with open(self.path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "gpu", "util_pct", "mem_used_mb", "power_w"])
            while not self._stop.wait(self.interval):
                t = time.perf_counter() - t0
                for i, h in enumerate(self._handles):
                    util = nv.nvmlDeviceGetUtilizationRates(h).gpu
                    mem = nv.nvmlDeviceGetMemoryInfo(h).used / 2**20
                    try:
                        power = nv.nvmlDeviceGetPowerUsage(h) / 1000
                    except Exception:
                        power = float("nan")
                    w.writerow([f"{t:.3f}", i, util, f"{mem:.0f}", f"{power:.1f}"])
                f.flush()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

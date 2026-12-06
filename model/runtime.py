"""Shared runtime state: expert->GPU placement, failure state, routing policy config.

One Runtime instance is shared by every MoE block in the model. "GPU" ids are
logical: on a machine without CUDA every logical GPU maps to the CPU, which lets
the whole pipeline (placement, failures, rerouting, metrics) be tested locally.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .monitor import GpuMonitor

POLICIES = ("naive", "load_aware")


def resolve_device(gpu: int) -> torch.device:
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        if gpu >= n:
            raise ValueError(f"logical GPU {gpu} requested but only {n} CUDA devices are visible")
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def assign_experts(num_experts: int, expert_gpus: list[int], strategy: str) -> list[int]:
    """Return expert_id -> gpu_id. The same placement is used for every layer
    (an expert-parallel rank hosts expert e of all layers)."""
    g = len(expert_gpus)
    if strategy == "round_robin":
        return [expert_gpus[e % g] for e in range(num_experts)]
    if strategy == "contiguous":
        return [expert_gpus[e * g // num_experts] for e in range(num_experts)]
    raise ValueError(f"unknown placement strategy {strategy!r}")


class Runtime:
    def __init__(self, num_experts: int, top_k: int, placement: dict, routing: dict, monitor: dict):
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_gpus = int(placement["num_gpus"])
        self.backbone_gpu = int(placement.get("backbone_gpu", 0))
        self.expert_gpus = list(placement.get("expert_gpus") or range(self.num_gpus))
        if len(self.expert_gpus) > num_experts:
            raise ValueError("more expert GPUs than experts")
        self.home = resolve_device(self.backbone_gpu)
        self.expert_gpu = assign_experts(num_experts, self.expert_gpus, placement.get("strategy", "contiguous"))

        # Device-major ordering: experts grouped by GPU, so each GPU's work is one
        # contiguous slice of the sorted (token, expert) assignment list.
        self.groups = []  # (gpu_id, device, [expert ids])
        order = []
        for g in self.expert_gpus:
            experts = [e for e in range(num_experts) if self.expert_gpu[e] == g]
            self.groups.append((g, resolve_device(g), experts))
            order += experts
        rank = [0] * num_experts
        for r, e in enumerate(order):
            rank[e] = r
        self.rank_t = torch.tensor(rank, device=self.home)
        self.expert_gpu_t = torch.tensor(self.expert_gpu, device=self.home)

        self.time_compute = bool(monitor.get("time_compute", True))
        self.batch_experts = bool(placement.get("batch_experts", False))
        self.monitor = GpuMonitor(self.num_gpus)
        self.failed = [False] * num_experts
        self.failed_gpus: set[int] = set()
        self.configure(routing)
        self._refresh()

    # ------------------------------------------------------------------ config
    def configure(self, routing: dict) -> None:
        if routing["policy"] not in POLICIES:
            raise ValueError(f"routing.policy must be one of {POLICIES}")
        self.policy = dict(routing)
        self.monitor.configure(
            ema_beta=float(routing.get("ema_beta", 0.9)),
            w_tokens=float(routing.get("w_tokens", 0.5)),
            w_busy=float(routing.get("w_busy", 0.5)),
        )

    def device_of_expert(self, e: int) -> torch.device:
        return resolve_device(self.expert_gpu[e])

    # ---------------------------------------------------------------- failures
    def fail_gpus(self, gpus) -> None:
        for g in gpus:
            if g not in self.expert_gpus:
                raise ValueError(f"GPU {g} hosts no experts (expert_gpus={self.expert_gpus})")
            self.failed_gpus.add(g)
            for e in range(self.num_experts):
                if self.expert_gpu[e] == g:
                    self.failed[e] = True
        self._refresh()

    def fail_experts(self, experts) -> None:
        for e in experts:
            self.failed[e] = True
        self._refresh()

    def recover_gpus(self, gpus) -> None:
        for g in gpus:
            self.failed_gpus.discard(g)
            for e in range(self.num_experts):
                if self.expert_gpu[e] == g:
                    self.failed[e] = False
        self._refresh()

    def recover_all(self) -> None:
        self.failed = [False] * self.num_experts
        self.failed_gpus.clear()
        self._refresh()

    @contextmanager
    def healthy(self):
        """Temporarily clear every failure (for failure-free reference outputs)."""
        failed, gpus = list(self.failed), set(self.failed_gpus)
        self.recover_all()
        try:
            yield
        finally:
            self.failed, self.failed_gpus = failed, gpus
            self._refresh()

    def _refresh(self) -> None:
        self.n_healthy = self.failed.count(False)
        if self.n_healthy == 0:
            raise RuntimeError("all experts have failed; nothing to route to")
        self.any_failed = self.n_healthy < self.num_experts
        self.alive_gpu = [
            any(self.expert_gpu[e] == g and not self.failed[e] for e in range(self.num_experts))
            for g in range(self.num_gpus)
        ]
        self.failed_t = torch.tensor(self.failed, device=self.home)
        self.alive_gpu_t = torch.tensor(self.alive_gpu, device=self.home)
        self._refresh_load()

    # -------------------------------------------------------------- monitoring
    def end_step(self) -> None:
        """Call once per model forward pass: folds this step's per-GPU traffic and
        compute into the EMAs that the load-aware policy reads on the next step."""
        self.monitor.end_step()
        self._refresh_load()

    def _refresh_load(self) -> None:
        self.load_t = torch.tensor(
            self.monitor.normalized_load(self.alive_gpu), dtype=torch.float32, device=self.home
        )

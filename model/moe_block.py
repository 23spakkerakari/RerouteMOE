"""Drop-in replacement for the HF sparse MoE block (Mixtral / Qwen-MoE) that
spreads experts over several GPUs, supports failed experts, and reports
per-GPU traffic/compute to the monitor."""
from __future__ import annotations

import time

import torch
from torch import nn

from .policies import route
from .runtime import Runtime


class ReroutableMoE(nn.Module):
    def __init__(self, orig: nn.Module, rt: Runtime):
        super().__init__()
        self.gate = orig.gate
        self.top_k = orig.top_k
        self.num_experts = orig.num_experts
        self.normalize = bool(getattr(orig, "norm_topk_prob", True))  # Mixtral always renormalises
        self.shared_expert = getattr(orig, "shared_expert", None)  # Qwen-MoE only
        self.shared_expert_gate = getattr(orig, "shared_expert_gate", None)
        self.rt = rt
        # Plain list on purpose: keeps the experts out of model.to()/state_dict so
        # moving the backbone to its GPU does not drag every expert along.
        self._experts = list(orig.experts)
        for e, m in enumerate(self._experts):
            m.to(rt.device_of_expert(e))

    def forward(self, hidden_states: torch.Tensor):
        b, s, h = hidden_states.shape
        x = hidden_states.reshape(-1, h)
        router_logits = self.gate(x)
        sel, w, rerouted = route(router_logits, self.top_k, self.normalize, self.rt)
        out = self._dispatch(x, sel, w, rerouted)
        if self.shared_expert is not None:
            out = out + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return out.reshape(b, s, h), router_logits

    def _run_group(self, dev, x, wd, experts, counts):
        timed = self.rt.time_compute
        if timed and dev.type == "cuda":
            stream = torch.cuda.current_stream(dev)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(stream)
        else:
            t0 = time.perf_counter()
        outs, off = [], 0
        for e, c in zip(experts, counts):
            if c:
                outs.append(self._experts[e](x[off:off + c]))
                off += c
        y = torch.cat(outs) * wd.unsqueeze(1)
        if timed and dev.type == "cuda":
            end.record(stream)
            return y, (start, end)
        return y, (time.perf_counter() - t0) * 1e3

    def _dispatch(self, x, sel, w, rerouted):
        rt = self.rt
        t, k = sel.shape
        flat_e = sel.reshape(-1)
        flat_t = torch.arange(t, device=x.device).repeat_interleave(k)
        flat_w = w.reshape(-1).to(x.dtype)
        flat_r = rerouted.reshape(-1) if rerouted is not None else None
        if rt.any_failed and rt.n_healthy < k:  # not enough survivors: drop dead slots
            keep = ~rt.failed_t[flat_e]
            flat_e, flat_t, flat_w, flat_r = flat_e[keep], flat_t[keep], flat_w[keep], flat_r[keep]

        # Sort assignments GPU-major so each GPU gets one transfer in, one out.
        rank = rt.rank_t[flat_e]
        order = torch.argsort(rank, stable=True)
        t_sorted, w_sorted = flat_t[order], flat_w[order]
        counts = torch.bincount(rank, minlength=rt.num_experts).tolist()
        rer = None
        if flat_r is not None:
            rer = torch.bincount(rt.expert_gpu_t[flat_e], weights=flat_r.float(), minlength=rt.num_gpus).tolist()

        # Phase 1: launch every GPU's experts (CUDA calls are async, so GPUs overlap).
        pending, pos, r = [], 0, 0
        for g, dev, experts in rt.groups:
            cs = counts[r:r + len(experts)]
            r += len(experts)
            n = sum(cs)
            if n == 0:
                continue
            idx = t_sorted[pos:pos + n]
            y, timing = self._run_group(dev, x[idx].to(dev), w_sorted[pos:pos + n].to(dev), experts, cs)
            pending.append((g, idx, y, timing, n))
            pos += n

        # Phase 2: gather back to the backbone GPU.
        out = x.new_zeros(x.shape)
        for g, idx, y, timing, n in pending:
            out.index_add_(0, idx, y.to(x.device))
        for g, idx, y, timing, n in pending:
            if isinstance(timing, tuple):
                timing[1].synchronize()
                timing = timing[0].elapsed_time(timing[1])
            rt.monitor.record(g, n, timing, rer[g] if rer else 0.0)
        return out


def find_moe_blocks(model: nn.Module):
    """Yield (layer, attribute_name, block) for every sparse MoE block."""
    for layer in model.model.layers:
        for attr in ("block_sparse_moe", "mlp"):  # Mixtral, Qwen-MoE
            m = getattr(layer, attr, None)
            if m is not None and hasattr(m, "gate") and hasattr(m, "experts"):
                yield layer, attr, m


def wrap_model(model: nn.Module, placement: dict, routing: dict, monitor: dict) -> Runtime:
    """Replace every sparse MoE block, place experts on their GPUs and the rest
    of the model on the backbone GPU. Returns the shared Runtime."""
    blocks = list(find_moe_blocks(model))
    if not blocks:
        raise RuntimeError("no sparse MoE blocks found (supported: Mixtral, Qwen-MoE architectures)")
    first = blocks[0][2]
    if not isinstance(first.experts, nn.ModuleList) or not hasattr(first, "top_k"):
        raise RuntimeError(
            "unexpected MoE block layout - this code targets transformers==4.48.x (see requirements.txt)"
        )
    rt = Runtime(first.num_experts, first.top_k, placement, routing, monitor)
    for layer, attr, block in blocks:
        setattr(layer, attr, ReroutableMoE(block, rt))
    model.to(rt.home)
    return rt

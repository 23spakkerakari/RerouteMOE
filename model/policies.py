"""Expert selection under failures.

naive       Mask failed experts in the router logits and take top-k. A token
            whose expert died goes to its next-best healthy expert, wherever
            that expert lives (the paper's "tolerate expert loss" behaviour).

load_aware  Tokens keep every healthy expert the router originally chose. Only
            the displaced slots are re-picked, by router logit minus a penalty
            on the hosting GPU's monitored load (traffic + compute). GPUs that
            are already "hot" - typically the ones absorbing rerouted traffic -
            are excluded outright unless a token has no other option.

With lam=0 and exclude_hot=false, load_aware reduces exactly to naive.
"""
from __future__ import annotations

import torch

_HOT = 1e4   # effectively excludes an expert, but still finite => usable as a last resort
_KEEP = 1e8  # forces the router's surviving original choices to be retained


def _expert_penalty(rt, orig_sel: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    """Per-expert penalty (logit units) from the load of the GPU hosting it."""
    p = rt.policy
    alive = rt.alive_gpu_t
    load = rt.load_t  # EMA from previous steps; 1.0 == mean over alive GPUs
    gamma = float(p.get("inbatch_weight", 0.5))
    if gamma > 0:
        # Traffic this very batch already commits to each GPU (non-displaced slots).
        gpu = rt.expert_gpu_t[orig_sel].reshape(-1)
        cnt = torch.bincount(gpu, weights=kept.reshape(-1).float(), minlength=rt.num_gpus).float()
        mean = (cnt * alive).sum() / alive.sum().clamp_min(1)
        load = (1 - gamma) * load + gamma * cnt / mean.clamp_min(1e-6)
    pen = float(p.get("lam", 1.0)) * (load - 1).clamp_min(0)
    if p.get("exclude_hot", True):
        pen = pen + _HOT * (load > 1 + float(p.get("hot_threshold", 0.25)))
    return pen[rt.expert_gpu_t]


def route(logits: torch.Tensor, top_k: int, normalize: bool, rt):
    """logits: [tokens, experts]. Returns (selected [T,k], weights [T,k] float32,
    rerouted [T,k] bool or None). Slots pointing at a failed expert (only
    possible when fewer than k experts survive) carry weight 0."""
    logits = logits.float()
    if not rt.any_failed:  # identical to the stock HF block
        w, sel = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
        if normalize:
            w = w / w.sum(-1, keepdim=True)
        return sel, w, None

    failed = rt.failed_t
    orig_sel = torch.topk(logits, top_k, dim=-1).indices
    masked = logits.masked_fill(failed, float("-inf"))
    if rt.policy["policy"] == "load_aware":
        kept = ~failed[orig_sel]
        score = masked - _expert_penalty(rt, orig_sel, kept)
        score.scatter_add_(1, orig_sel, kept.float() * _KEEP)
        sel = torch.topk(score, top_k, dim=-1).indices
    else:
        sel = torch.topk(masked, top_k, dim=-1).indices

    # Combine weights always come from the true router distribution over survivors.
    w = torch.softmax(masked, dim=-1).gather(1, sel)
    if normalize:
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
    rerouted = (sel.unsqueeze(2) != orig_sel.unsqueeze(1)).all(2)
    return sel, w, rerouted

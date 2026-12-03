"""Teacher-forced output quality under failure.

Token match compares two free-running greedy decodes, so one early difference
changes every token after it. Here the failed model is instead fed the healthy
run's own tokens, and its next-token distribution is compared with the healthy
model's at every generated position, so each position is scored on its own.
"""
from __future__ import annotations

import torch

from .metrics import _dist

_ROWS = 8  # requests per forward pass: full-vocabulary logits for whole sequences are large


def _logprobs(model, ids: torch.Tensor, mask: torch.Tensor, n: int) -> torch.Tensor:
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -n:]
    return torch.log_softmax(logits.float(), dim=-1)


@torch.inference_mode()
def teacher_forced_quality(model, rt, batches, reference) -> dict:
    """Call while the scenario's failures are still active. `reference` holds the
    healthy run's generated tokens, one [B, N] tensor per batch.

    top1_agreement        positions where failed and healthy model pick the same next token
    kl_nats               KL(healthy || failed) per position
    reference_self_match  positions where the healthy model, teacher-forced, reproduces
                          its own generated token; below 1.0 only through numerical
                          noise, so it is the noise floor of the other two numbers

    Routing uses the load estimate as it stood at the end of the scenario; these
    passes do not advance it. They do add to the monitor's totals, so read those
    before calling."""
    kls, agree, self_match, total = [], 0, 0, 0
    for (ids, mask), toks in zip(batches, reference):
        n = toks.shape[1]
        full = torch.cat([ids, toks[:, :-1]], dim=1)
        full_mask = torch.cat([mask, mask.new_ones(toks[:, :-1].shape)], dim=1)
        for r in range(0, full.shape[0], _ROWS):
            x, m = full[r:r + _ROWS].to(rt.home), full_mask[r:r + _ROWS].to(rt.home)
            failed = _logprobs(model, x, m, n)
            with rt.healthy():
                healthy = _logprobs(model, x, m, n)
            top = healthy.argmax(-1)
            kls += (healthy.exp() * (healthy - failed)).sum(-1).flatten().tolist()
            agree += (failed.argmax(-1) == top).sum().item()
            self_match += (top.cpu() == toks[r:r + _ROWS]).sum().item()
            total += top.numel()
    return {
        "top1_agreement": agree / total,
        "kl_nats": _dist(kls),
        "reference_self_match": self_match / total,
    }

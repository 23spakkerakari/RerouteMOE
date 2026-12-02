"""Timed greedy decoding.

A hand-rolled loop (instead of model.generate) so that every token gets a
wall-clock timestamp and the runtime's monitor is advanced once per forward
pass. Every request in a batch generates exactly max_new_tokens tokens (EOS is
ignored) so all scenarios do the same amount of work.
"""
from __future__ import annotations

import time

import torch
from transformers import DynamicCache


def sync() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


@torch.inference_mode()
def generate(model, rt, ids: torch.Tensor, mask: torch.Tensor, max_new_tokens: int):
    """Returns (tokens [B, max_new_tokens] on CPU, stamps): stamps[i] is the time
    in seconds from request start until token i was available."""
    ids, mask = ids.to(rt.home), mask.to(rt.home)
    stamps, toks, past, inp = [], [], DynamicCache(), ids
    sync()
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        out = model(input_ids=inp, attention_mask=mask, past_key_values=past, use_cache=True)
        rt.end_step()
        nxt = out.logits[:, -1].argmax(-1)
        sync()
        stamps.append(time.perf_counter() - t0)
        toks.append(nxt)
        past, inp = out.past_key_values, nxt[:, None]
        mask = torch.cat([mask, mask.new_ones((mask.shape[0], 1))], dim=1)
    return torch.stack(toks, dim=1).cpu(), stamps

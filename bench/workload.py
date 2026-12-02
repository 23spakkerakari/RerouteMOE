"""Builds the fixed list of request batches that every scenario replays."""
from __future__ import annotations

import torch

_TOPICS = [
    "the history of the printing press", "how vaccines train the immune system",
    "the causes of the 2008 financial crisis", "how a compiler turns source code into machine code",
    "the life cycle of a star", "why the Roman Empire declined", "how public-key cryptography works",
    "the water cycle and its role in weather", "the rules and strategy of chess openings",
    "how transformers process language", "the economics of renewable energy",
    "plate tectonics and earthquakes", "the plot and themes of Hamlet",
    "how databases keep transactions consistent", "the physiology of long-distance running",
    "how GPS determines a position",
]
_STYLES = [
    "Write a detailed explanation of {}.", "Summarise the key ideas behind {} for a new student.",
    "Give a step-by-step account of {}.", "Discuss common misconceptions about {}.",
]


def _prompts(cfg: dict, n: int) -> list[str]:
    path = cfg.get("prompts_file")
    if path:
        with open(path, encoding="utf-8") as f:
            base = [line.strip() for line in f if line.strip()]
    else:
        base = [s.format(t) for s in _STYLES for t in _TOPICS]
    return [base[i % len(base)] for i in range(n)]


def build_batches(tok, cfg: dict, vocab_size: int):
    """Returns [(input_ids, attention_mask)] of length num_batches, on CPU.
    With a tokenizer: text prompts, left-padded, truncated to prompt_tokens.
    Without (tiny random model): random ids of exactly prompt_tokens."""
    nb, bs, plen = int(cfg["num_batches"]), int(cfg["batch_size"]), int(cfg["prompt_tokens"])
    if tok is None:
        g = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
        return [
            (torch.randint(0, vocab_size, (bs, plen), generator=g), torch.ones(bs, plen, dtype=torch.long))
            for _ in range(nb)
        ]
    tok.padding_side = "left"
    tok.truncation_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts = _prompts(cfg, nb * bs)
    batches = []
    for b in range(nb):
        enc = tok(prompts[b * bs:(b + 1) * bs], return_tensors="pt", padding=True, truncation=True, max_length=plen)
        batches.append((enc["input_ids"], enc["attention_mask"]))
    return batches

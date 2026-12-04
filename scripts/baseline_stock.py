"""Times the stock Hugging Face model, unwrapped and whole on one GPU, with the
same workload and decode loop as run_experiment.py.

    python scripts/baseline_stock.py --config configs/qwen_moe.yaml --name stock

This is the reference for the cost of the multi-GPU block: whatever
run_experiment.py's healthy scenario takes beyond this comes from the wrapper
(dispatch, cross-GPU copies, monitoring). The stock block also runs its experts
one at a time in a Python loop, so this is not a lower bound on what a batched
implementation could reach. Needs the whole model on one GPU (~29 GB for
Qwen1.5-MoE in bfloat16).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import types

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.engine import generate  # noqa: E402
from bench.metrics import batch_record, summarize  # noqa: E402
from bench.workload import build_batches  # noqa: E402
from model import load_model  # noqa: E402
from run_experiment import DEFAULTS, merge  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="model and workload are read from this config")
    ap.add_argument("--name", default="stock")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = merge(DEFAULTS, yaml.safe_load(f))
    wl = cfg["workload"]

    torch.manual_seed(int(wl["seed"]))
    tok, model, _ = load_model(cfg, wrap=False)
    home = next(model.parameters()).device
    print(f"[load] {cfg['model']['name']}: stock model on {home}")
    rt = types.SimpleNamespace(home=home, end_step=lambda: None)  # all the decode loop needs
    batches = build_batches(tok, wl, model.config.vocab_size)

    for i in range(int(wl["warmup_batches"])):
        generate(model, rt, *batches[i % len(batches)], int(wl["max_new_tokens"]))
    records = []
    for i, (ids, mask) in enumerate(batches):
        _, stamps = generate(model, rt, ids, mask, int(wl["max_new_tokens"]))
        rec = batch_record(stamps, ids.shape[0])
        rec.update(batch=i, batch_size=ids.shape[0])
        records.append(rec)
    overall = summarize(records)

    out_dir = os.path.join(cfg["output"]["dir"], args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "scenarios": {"stock": {"overall": overall}}}, f, indent=2)
    print(f"\nstock   ttft p50 {overall['ttft_ms']['p50']:.3f}   tpot mean {overall['tpot_ms']['mean']:.3f}   "
          f"lat p50 {overall['latency_ms']['p50']:.3f}   tok/s {overall['throughput_tok_s']:.3f}   (times in ms)")
    print(f"[run] results written to {out_dir}")


if __name__ == "__main__":
    main()

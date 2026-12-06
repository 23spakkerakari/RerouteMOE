"""Run the failure-rerouting inference benchmark.

    python run_experiment.py --config configs/qwen_moe.yaml [--name myrun] [--scenarios healthy naive]

Every scenario replays the same request batches on the same loaded model; only
the failure set and the routing policy change. Results go to
<output.dir>/<name>/{summary.json, batches.csv, nvml.csv}.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time

import torch
import yaml

from bench.engine import generate
from bench.metrics import batch_record, diff_totals, gpu_summary, summarize
from bench.quality import teacher_forced_quality
from bench.workload import build_batches
from model import load_model
from model.monitor import NvmlSampler

DEFAULTS = {
    "model": {"name": "Qwen/Qwen1.5-MoE-A2.7B", "dtype": "bfloat16"},
    "placement": {"num_gpus": 4, "backbone_gpu": 0, "expert_gpus": None, "strategy": "contiguous",
                  "batch_experts": False},
    "routing": {
        "policy": "naive", "ema_beta": 0.9, "w_tokens": 0.5, "w_busy": 0.5,
        "lam": 1.0, "exclude_hot": True, "hot_threshold": 0.25, "inbatch_weight": 0.5,
    },
    "monitor": {"time_compute": True, "nvml": True, "nvml_interval_s": 0.5},
    "workload": {
        "batch_size": 8, "num_batches": 20, "warmup_batches": 3, "prompt_tokens": 256,
        "max_new_tokens": 128, "seed": 0, "prompts_file": None,
    },
    "scenarios": [
        {"name": "healthy", "policy": "naive"},
        {"name": "naive", "policy": "naive", "fail_gpus": [1]},
        {"name": "load_aware", "policy": "load_aware", "fail_gpus": [1]},
    ],
    "output": {"dir": "results"},
}


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def run_scenario(sc: dict, cfg: dict, model, rt, batches) -> tuple[dict, list[dict], list[torch.Tensor]]:
    wl = cfg["workload"]
    fail_at = int(sc.get("fail_at_batch", 0))  # 0: failed from the start; n>0: fails before measured batch n
    has_failure = bool(sc.get("fail_gpus") or sc.get("fail_experts"))

    def inject():
        rt.fail_gpus(sc.get("fail_gpus") or [])
        rt.fail_experts(sc.get("fail_experts") or [])

    rt.recover_all()
    rt.configure(merge(cfg["routing"], {"policy": sc["policy"], **(sc.get("routing") or {})}))
    rt.monitor.reset()
    if has_failure and fail_at == 0:
        inject()
    for i in range(int(wl["warmup_batches"])):  # also warms the load EMAs
        ids, mask = batches[i % len(batches)]
        generate(model, rt, ids, mask, int(wl["max_new_tokens"]))
    rt.monitor.reset_totals()

    records, outputs, snap = [], [], None
    for i, (ids, mask) in enumerate(batches):
        if has_failure and fail_at > 0 and i == fail_at:
            snap = rt.monitor.totals()
            inject()
        toks, stamps = generate(model, rt, ids, mask, int(wl["max_new_tokens"]))
        rec = batch_record(stamps, ids.shape[0])
        rec.update(scenario=sc["name"], batch=i, batch_size=ids.shape[0], failed=rt.any_failed)
        records.append(rec)
        outputs.append(toks)

    summary = {
        "policy": sc["policy"],
        "failed_gpus": sorted(rt.failed_gpus),
        "failed_experts": [e for e, f in enumerate(rt.failed) if f],
        "overall": summarize(records),
        "gpus": gpu_summary(rt.monitor.totals(), rt.alive_gpu),
    }
    if snap is not None:  # mid-run failure: split the timeline at the injection point
        summary["before_failure"] = summarize([r for r in records if not r["failed"]])
        summary["after_failure"] = summarize([r for r in records if r["failed"]])
        summary["gpus_after_failure"] = gpu_summary(diff_totals(rt.monitor.totals(), snap), rt.alive_gpu)
    return summary, records, outputs


def token_match(outputs, reference) -> float:
    """Fraction of generated tokens identical to the failure-free run (greedy
    decoding, same prompts). A cheap proxy for how much rerouting perturbs output."""
    same = sum((a == b).sum().item() for a, b in zip(outputs, reference))
    return same / sum(a.numel() for a in outputs)


def write_results(out_dir: str, cfg: dict, rt, summaries: dict, records: list[dict]) -> None:
    """Called after every scenario, so a timeout or crash keeps the finished ones.
    Each file is replaced in one step, so a kill mid-write cannot truncate it."""
    tmp = os.path.join(out_dir, "summary.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "expert_gpu": rt.expert_gpu, "scenarios": summaries}, f, indent=2)
    os.replace(tmp, os.path.join(out_dir, "summary.json"))
    tmp = os.path.join(out_dir, "batches.csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        fields = ["scenario", "batch", "batch_size", "failed", "ttft_ms", "tpot_ms", "latency_ms", "out_tokens", "tokens_per_s"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    os.replace(tmp, os.path.join(out_dir, "batches.csv"))


def print_table(summaries: dict) -> None:
    nan = float("nan")
    quality = lambda s: s.get("quality_vs_healthy") or {}  # noqa: E731
    cols = [
        ("ttft p50", lambda s: s["overall"]["ttft_ms"]["p50"]), ("ttft p99", lambda s: s["overall"]["ttft_ms"]["p99"]),
        ("tpot mean", lambda s: s["overall"]["tpot_ms"]["mean"]), ("itl p99", lambda s: s["overall"]["itl_ms"].get("p99", nan)),
        ("lat p50", lambda s: s["overall"]["latency_ms"]["p50"]), ("lat p99", lambda s: s["overall"]["latency_ms"]["p99"]),
        ("tok/s", lambda s: s["overall"]["throughput_tok_s"]),
        ("traf imb", lambda s: s["gpus"]["traffic_imbalance"]), ("comp imb", lambda s: s["gpus"]["compute_imbalance"]),
        ("rerouted", lambda s: s["gpus"]["rerouted_frac"]), ("tok match", lambda s: s.get("token_match_vs_healthy", nan)),
        ("top1 agree", lambda s: quality(s).get("top1_agreement", nan)),
        ("kl mean", lambda s: quality(s).get("kl_nats", {}).get("mean", nan)),
    ]
    print("\n" + f"{'scenario':<20}" + "".join(f"{c:>11}" for c, _ in cols) + "   (times in ms)")
    for name, s in summaries.items():
        print(f"{name:<20}" + "".join(f"{fn(s):>11.3f}" for _, fn in cols))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None, help="run name (default: <config stem>-<timestamp>)")
    ap.add_argument("--scenarios", nargs="*", help="subset of scenario names to run")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = merge(DEFAULTS, yaml.safe_load(f))
    scenarios = [s for s in cfg["scenarios"] if not args.scenarios or s["name"] in args.scenarios]
    if not scenarios:
        raise SystemExit(f"no scenarios selected; available: {[s['name'] for s in cfg['scenarios']]}")
    name = args.name or f"{os.path.splitext(os.path.basename(args.config))[0]}-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = os.path.join(cfg["output"]["dir"], name)
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(int(cfg["workload"]["seed"]))
    tok, model, rt = load_model(cfg)
    batches = build_batches(tok, cfg["workload"], model.config.vocab_size)

    nvml = None
    if cfg["monitor"].get("nvml", True) and torch.cuda.is_available():
        nvml = NvmlSampler(os.path.join(out_dir, "nvml.csv"), float(cfg["monitor"]["nvml_interval_s"]))
        nvml = nvml if nvml.start() else None

    summaries, all_records, reference = {}, [], None
    try:
        for sc in scenarios:
            print(f"[run] scenario {sc['name']}: policy={sc['policy']} fail_gpus={sc.get('fail_gpus') or []} "
                  f"fail_experts={sc.get('fail_experts') or []} fail_at_batch={sc.get('fail_at_batch', 0)}", flush=True)
            summary, records, outputs = run_scenario(sc, cfg, model, rt, batches)
            if not summary["failed_experts"] and reference is None:
                reference = outputs
            if reference is not None:
                summary["token_match_vs_healthy"] = token_match(outputs, reference)
                if summary["failed_experts"]:  # the scenario's failures are still active here
                    summary["quality_vs_healthy"] = teacher_forced_quality(model, rt, batches, reference)
            summaries[sc["name"]] = summary
            all_records += records
            write_results(out_dir, cfg, rt, summaries, all_records)
    finally:
        if nvml:
            nvml.stop()

    print_table(summaries)
    print(f"\n[run] results written to {out_dir}")


if __name__ == "__main__":
    main()

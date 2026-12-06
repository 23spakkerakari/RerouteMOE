# RerouteMOE

Inference-time cost of losing MoE experts, measured on a multi-GPU node
(Perlmutter). Motivated by Huawei's ReviveMoE (arXiv 2602.21140), whose last
fallback is to tolerate expert loss and let tokens go to other experts.

Experts of a Hugging Face MoE model (Qwen1.5-MoE, Mixtral) are spread over the
node's GPUs. A GPU "fails" (its experts become unavailable) and two rerouting
policies are compared:

| policy | behaviour |
| --- | --- |
| `naive` | mask failed experts, take the router's top-k among survivors, on whichever GPU they live |
| `load_aware` | keep each token's surviving original experts; re-pick only displaced slots by router logit minus a penalty on the hosting GPU's monitored load (traffic + compute), excluding GPUs that are already hot |

Failures are simulated in the router: the GPU itself keeps running, its experts
simply stop receiving tokens. The backbone (attention, router, shared expert)
lives on `backbone_gpu` and is never failed.

## Layout

```
model/    runtime.py (placement, failure state)  monitor.py (per-GPU traffic/compute, NVML)
          policies.py (naive / load_aware)       moe_block.py (multi-GPU MoE block)  loader.py
bench/    engine.py (timed greedy decoding)  workload.py (request batches)  metrics.py
          quality.py (teacher-forced comparison with the healthy model)
configs/  tiny.yaml (CPU smoke test)  qwen_moe.yaml  mixtral.yaml
          qwen_moe_notiming.yaml (timing-overhead diagnostic)
          qwen_moe_onegpu.yaml (all experts on one GPU: loop vs copy cost)
          qwen_moe_heavy.yaml (batch 64, long prompts)
          qwen_moe_batched.yaml, qwen_moe_heavy_batched.yaml (batched expert execution)
data/     prompts_long.txt (128 prompts of 253-305 tokens)
scripts/  setup_perlmutter.sh  perlmutter.sbatch  gpu_test.py  make_prompts.py
          baseline_stock.py (stock HF model on one GPU, same decode loop)
run_experiment.py
```

## Run

Local smoke test (CPU, random tiny model, timings are meaningless):

```
pip install -r requirements.txt
python -m pytest tests -q
python run_experiment.py --config configs/tiny.yaml --name smoke
```

Perlmutter:

```
bash scripts/setup_perlmutter.sh                 # once, on a login node
mkdir -p logs
sbatch -A <your_account> scripts/perlmutter.sbatch configs/qwen_moe.yaml
```

## Output

`results/<name>/summary.json` (per scenario), `batches.csv` (per batch, for
time series around a mid-run failure) and `nvml.csv` (GPU util/memory/power).
The first two are rewritten after every scenario, so a job that times out
keeps the scenarios it finished.

| metric | meaning |
| --- | --- |
| TTFT | request start to first output token (prefill + one token) |
| TPOT | mean gap between output tokens of a request |
| ITL | every individual inter-token gap (pooled for percentiles) |
| latency | request start to last token |
| throughput | output tokens (and requests) per second of wall time |
| traffic / compute imbalance | max / mean over surviving GPUs of token assignments / expert execution time; 1.0 is even |
| rerouted | fraction of (token, expert) assignments that went to a replacement expert |
| token match | fraction of generated tokens identical to the failure-free run; one early difference changes everything after it |
| top-1 agreement | the failed model is fed the healthy run's tokens; fraction of positions where it picks the same next token as the healthy model |
| KL | KL(healthy \|\| failed) of the next-token distributions at those positions, in nats |

Requests are served in closed-loop batches: each batch is decoded greedily for
exactly `max_new_tokens` tokens, so every scenario does the same amount of work
and all requests in a batch share one TTFT.

Scenarios are defined in the config: `policy`, `fail_gpus` and/or
`fail_experts`, optional `fail_at_batch` (inject the failure before that
measured batch instead of from the start) and optional per-scenario `routing`
overrides for sweeps (e.g. `routing: {lam: 2.0}`).

`placement.batch_experts: true` runs each GPU's experts as three batched
matmuls instead of one call per expert (default: off, the Hugging Face loop).
It is fixed when the model is loaded, so it cannot change between scenarios.

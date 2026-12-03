# RerouteMOE results

## 2026-12-03: `trial` (first run on real GPUs)

Interactive Perlmutter node, 4x A100-SXM4-40GB. Two of the five scenarios in
`configs/qwen_moe.yaml`:

```
python run_experiment.py --config configs/qwen_moe.yaml --name trial --scenarios healthy naive
```

Setup: Qwen1.5-MoE-A2.7B in bfloat16, 60 experts per layer, top-4, experts
0..14 / 15..29 / 30..44 / 45..59 on GPUs 0..3, backbone on GPU 0. Workload:
20 measured batches of 8 requests (3 warmup), 128 new tokens each, built-in
prompt set. Raw files are in `results/trial/` on Perlmutter (gitignored).

Status: one run, 20 batches. Readings below are provisional.

### Numbers

Times in ms.

| scenario | ttft p50 | ttft p99 | tpot mean | itl p99 | lat p50 | lat p99 | tok/s | traf imb | comp imb | rerouted | tok match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `healthy` | 165.618 | 199.269 | 100.225 | 112.032 | 12831.841 | 13685.994 | 79.373 | 1.009 | 1.003 | 0.000 | 1.000 |
| `naive` (GPU 1 failed from the start) | 157.187 | 160.827 | 100.906 | 108.067 | 13153.238 | 13297.138 | 78.952 | 1.004 | 1.008 | 0.249 | 0.030 |

### Sanity checks

- `healthy`: rerouted 0.000 and token match 1.000, as required.
- `naive`: rerouted 0.249. GPU 1 holds 15 of 60 experts (25%), so this is
  what an evenly spreading router should give.
- Throughput is self-consistent: 8 requests x 128 tokens in about 12.9 s is
  the reported 79 tokens per second.
- The multi-GPU paths (cross-device dispatch, CUDA event timing) ran for the
  first time without error.

### Notes

**1. Losing a GPU costs almost nothing in latency here.**
TPOT is 100.2 ms healthy and 100.9 ms with GPU 1 dead; throughput drops 0.5%.
With one run, this is not distinguishable from noise.

**2. Decoding looks overhead-bound.**
100 ms per token over 24 layers is about 4 ms per layer for only 8 tokens.
This fits tradeoff 3 in the journal: time goes to the per-expert Python loop
and the timing waits, not to expert computation, so rerouting has little to
slow down. Not yet confirmed by profiling.

**3. TTFT is slightly lower with the failure (157 vs 166 ms).**
Possible cause: 45 live experts means fewer small expert calls than 60. It
could also be noise or warm-up; the healthy p99 of 199 ms looks like one slow
batch. Unexplained for now.

**4. Naive rerouting creates no pile-up.**
Traffic imbalance over the three survivors is 1.004 and compute imbalance is
1.008. Displaced tokens spread evenly on their own, which leaves `load_aware`
almost nothing to correct in this setup. Caveat: these are totals over all
layers, so per-layer skew could be hidden.

**5. Token match of 0.030 says little about quality.**
Only 3% of generated tokens match the healthy run. With a quarter of expert
assignments changed, greedy decoding diverges within the first few tokens and
never re-aligns. Whether the text is still good is unknown; the outputs have
not been read.

**6. Timing.**
About 13 s per batch, so about 5 minutes per scenario (23 batches). All five
scenarios should take about 25 minutes plus model load.

### Open questions

- Does GPU 0 look artificially cheap? Check the per-GPU section of
  `results/trial/summary.json` (journal tradeoff 2).
- Do `load_aware` and the mid-run scenarios differ from `naive` at all? Batch
  job `62538607` (`first-run`) covers these. Expectation: nearly identical on
  latency and imbalance.
- Is the TTFT difference in note 3 real? Needs repeated runs.

### Next steps

1. Read the full five-scenario results from `first-run` when the job
   finishes.
2. Make the benchmark sensitive to rerouting before sweeping knobs: larger
   batches or longer prompts so expert compute matters, or Mixtral, where one
   GPU is a quarter of far larger experts.
3. Add a better quality measure than token match, such as comparing
   next-token distributions on the same prefix (teacher forcing).

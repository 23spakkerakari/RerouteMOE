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

## 2026-12-03: `notiming` (timing-overhead diagnostic)

Interactive Perlmutter node, 4x A100-40GB, a different session from `trial`.

```
python run_experiment.py --config configs/qwen_moe_notiming.yaml --name notiming
```

Purpose: find out how much of the ~100 ms per output token in `trial` was the
per-GPU CUDA event timing. Same model, placement, workload and two scenarios
as `trial`; the only differences are `time_compute: false` and a load signal
that uses traffic only (`w_busy: 0`). This was also the first GPU run of the
incremental result saving and the teacher-forced quality measure.

Status: one run. `comp imb` is meaningless in this run (timing is off).

### Numbers

Times in ms.

| scenario | ttft p50 | ttft p99 | tpot mean | itl p99 | lat p50 | lat p99 | tok/s | traf imb | rerouted | tok match | top1 agree | kl mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `healthy` | 155.864 | 170.394 | 89.304 | 100.368 | 11451.776 | 11854.362 | 89.064 | 1.009 | 0.000 | 1.000 | n/a | n/a |
| `naive` (GPU 1 failed from the start) | 133.517 | 146.147 | 87.220 | 97.775 | 11181.277 | 11658.154 | 91.341 | 1.004 | 0.249 | 0.028 | 0.799 | 0.278 |

Against `trial` (timing on):

| | tpot healthy | tpot naive | ttft p50 healthy | ttft p50 naive |
| --- | --- | --- | --- | --- |
| `trial` | 100.225 | 100.906 | 165.618 | 157.187 |
| `notiming` | 89.304 | 87.220 | 155.864 | 133.517 |
| difference | -10.9 (11%) | -13.7 (14%) | -9.8 | -23.7 |

### Notes

**1. The timing is not the main overhead.**
Switching it off removed 11 to 14 ms per token. About 88 ms remains. Caveat:
the two runs were separate sessions, possibly on different nodes, so a few ms
of the gap could be node-to-node variation.

**2. The failure makes the run slightly faster.**
With GPU 1 dead, TTFT drops 156 -> 134 ms and TPOT 89.3 -> 87.2 ms. `trial`
showed the same direction for TTFT. Probable cause, not yet tested: one GPU
fewer means fewer expert calls and one fewer round trip per layer, and at
8 requests per batch those fixed costs outweigh any extra work on the
survivors. If so, this workload measures per-call overhead, not expert
compute.

**3. Where the remaining 88 ms probably goes (estimate, not measured).**
A decode step routes 8 tokens x top-4 = 32 assignments per layer. Spread over
60 experts that is about 25 distinct experts, each run as its own small
module call on one or two tokens: about 600 expert calls per token over 24
layers, plus up to 4 copies out and 4 back per layer and one blocking
`.tolist()` per layer in the dispatch. The backbone's own cost per token is
unknown because the stock model has never been timed.

**4. Quality: token match overstated the damage.**
Given the same prefix, the failed model picks the same next token as the
healthy one at 79.9% of positions (token match: 2.8%). Mean KL(healthy ||
failed) is 0.278 nats, so the distributions do shift: one position in five
changes its top choice. `reference_self_match` in `summary.json` has not been
checked yet; if it is well below 1.0, part of the 20% is bfloat16 noise.

**5. The new code paths work on GPUs.**
The quality pass and per-scenario saving ran without error.

### Suggested diagnostics, in order

1. `heavy-trial` (`configs/qwen_moe_heavy.yaml`, `healthy` and `naive`): does
   a dead GPU cost anything once experts have real work? Look at TTFT first;
   prefill is where 64 x 305 tokens hit the experts at once.
2. All experts on one GPU (`placement.num_gpus: 1`, timing off), with
   `fail_experts: [15..29]` standing in for the dead GPU. Same expert loop, no
   cross-GPU copies. TPOT near 88 ms means the loop is the cost; a large drop
   means the copies are.
3. Stock Hugging Face model on one GPU, same decode loop, no wrapper. Gives
   the floor: everything above it is the cost of this implementation.
4. Repeat one config twice in the same session to measure run-to-run noise
   before reading anything into differences of a few ms.

## 2026-12-03: `heavy-trial` (batch 64, long prompts)

Interactive Perlmutter node, 4x A100-40GB.

```
python run_experiment.py --config configs/qwen_moe_heavy.yaml --name heavy-trial --scenarios healthy naive
```

Purpose: see whether a dead GPU costs anything once the experts have real
work. 64 requests per batch (was 8), prompts of 253 to 305 tokens from
`data/prompts_long.txt` (were one line), 10 measured batches, 128 new tokens
each. Timing is on, as in `trial`.

Status: one run, two of five scenarios.

### Numbers

Times in ms.

| scenario | ttft p50 | ttft p99 | tpot mean | itl p99 | lat p50 | lat p99 | tok/s | traf imb | comp imb | rerouted | tok match | top1 agree | kl mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `healthy` | 743.223 | 749.317 | 173.690 | 180.621 | 22785.904 | 22924.929 | 359.319 | 1.016 | 1.005 | 0.000 | 1.000 | n/a | n/a |
| `naive` (GPU 1 failed from the start) | 764.434 | 769.898 | 142.134 | 147.341 | 18819.986 | 18880.587 | 435.391 | 1.003 | 1.006 | 0.253 | 0.051 | 0.867 | 0.189 |

### Notes

**1. Prefill shows the first real cost of the failure, and it is small.**
TTFT rises 743 -> 764 ms (+2.9%), outside the spread of either scenario
(p99 is within 6 ms of p50 in both). The survivors take a third more tokens
each, so a 3% rise means expert compute is still a minor part of prefill.

**2. Decoding is 18% faster with a GPU dead.**
TPOT falls 173.7 -> 142.1 ms and throughput rises 359 -> 435 tokens per
second. This is the `notiming` oddity at full size, and it is an artefact of
the implementation, not a property of rerouting: the failure removes a
quarter of the expert calls.

**3. A simple model fits: fixed cost plus a cost per expert call.**
At batch 64 a decode step has 256 assignments per layer, enough to touch
nearly all 60 experts when healthy and all 45 survivors when failed. Solving
`tpot = a + b x (expert calls per token)` on these two rows gives
b = 0.088 ms per expert call and a = 47.5 ms. Checks against the batch-8
`trial` run, also with timing on:

| | expert calls per layer (if routing were uniform) | predicted tpot | measured |
| --- | --- | --- | --- |
| `trial` healthy | 25.0 | 100.0 | 100.2 |
| `trial` naive | 23.1 | 96.1 | 100.9 |

It lands on the healthy number and misses the failed one by 5 ms, so treat it
as a rough guide: about 126 of the 174 ms per token at batch 64 scales with
the number of expert calls. `b` bundles the per-call cost with any per-GPU
cost (copies, timing waits); the one-GPU run separates them.

**4. Balance is unchanged.**
Traffic imbalance over the survivors is 1.003. Still nothing for
`load_aware` to correct.

**5. Quality is better with long prompts.**
Top-1 agreement 0.867 and mean KL 0.189 nats, against 0.799 and 0.278 with
one-line prompts. More context makes the next token less sensitive to the
lost experts.

**6. Runtime.**
About 23 s per batch healthy, so a scenario (12 batches) is under 5 minutes
and all five fit in an hour.

### What this changes

Decode-time latency in this implementation is dominated by the number of
expert calls, so it cannot be used as evidence about rerouting policy until
the expert loop is batched. TTFT at large batch is the only number so far
that moves in the expected direction.

### Next

1. `configs/qwen_moe_onegpu.yaml`: same expert loop, no cross-GPU copies.
   Compare TPOT with `notiming` (89.3 healthy, 87.2 naive).
2. `scripts/baseline_stock.py`: stock model on one GPU, same decode loop.
3. If both confirm the loop is the cost, batch each GPU's experts into one
   operation and re-run `heavy`.

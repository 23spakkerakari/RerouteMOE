# RerouteMOE journal

## 2026-12-02: architecture and tradeoffs

State at this entry: commit `250b510`, 6/6 tests passing on CPU. Nothing has run
on real GPUs yet.

### The project in one sentence

When a GPU holding some of a model's experts dies, tokens that wanted those
experts must go somewhere else; this project measures what that costs at
inference time and whether a smarter rerouting rule beats the obvious one.

### Background needed to follow the rest

- A mixture-of-experts (MoE) layer has many small networks ("experts") and a
  **router** that sends each token to its top-k favourites (4 of 60 for
  Qwen1.5-MoE, 2 of 8 for Mixtral).
- Experts are spread over the 4 GPUs of a node. Lose a GPU, lose its experts.
- The **backbone** is everything that is not an expert: attention, the router,
  embeddings, and Qwen's always-on shared expert.

### The two policies being compared

| policy | rule | in plain words |
| --- | --- | --- |
| `naive` | hide the dead experts, take the router's top-k of what is left | "next best expert, wherever it lives" |
| `load_aware` | keep the token's surviving picks; refill only the lost slots, preferring experts on GPUs that are not already busy | "next best expert that is not on an overloaded GPU" |

With the load penalty set to zero and hot-GPU exclusion off, `load_aware` gives
exactly the same picks as `naive` (there is a test for this).

### How one MoE layer runs

```
tokens (on backbone GPU)
   |
   v
router scores every expert for every token
   |
   v
policy picks k experts per token        <- failures and load are applied here
   |
   v
sort the (token, expert) pairs by GPU
   |
   +--> GPU 0 experts --+
   +--> GPU 1 experts --+   all launched first, so they run at the same time
   +--> GPU 2 experts --+
   +--> GPU 3 experts --+
                        |
                        v
        results copied back to the backbone GPU and summed
```

### The five parts

| part | file | job |
| --- | --- | --- |
| Runtime | `model/runtime.py` | the shared "state of the world": which expert is on which GPU, which are failed, policy settings |
| MoE block | `model/moe_block.py` | replaces the Hugging Face MoE layer; does the send-out / gather-back shown above |
| Policies | `model/policies.py` | the expert-picking rules (`naive`, `load_aware`) |
| Monitor | `model/monitor.py` | counts tokens and execution time per GPU; this is what `load_aware` reads |
| Benchmark | `bench/`, `run_experiment.py` | generates text token by token with a timestamp on each, across scenarios |

Details worth remembering:

- One Runtime is shared by all layers, and expert *e* sits on the same GPU in
  every layer.
- GPU ids are logical. Without CUDA they all map to the CPU, which is why the
  whole pipeline can be tested on a laptop.
- The weights used to combine expert outputs always come from the real router
  scores over the surviving experts, under both policies.
- "Load" is a smoothed blend of traffic (tokens sent to a GPU) and compute
  (time its experts spent running), where 1.0 means average. A GPU more than
  25% above average counts as "hot" and is avoided unless there is no choice.
- Each scenario replays the same batches on the same loaded model. A failure
  can be present from the start or injected part-way through
  (`fail_at_batch`).

### Tradeoffs

Each one is: what was chosen, what it buys, what it costs.

**1. The failure is faked in the router.**
- Chosen: the "dead" GPU keeps running; its experts just stop receiving tokens.
- Buys: simple, repeatable, can fail and recover instantly between scenarios.
- Costs: measures only the steady cost of rerouting. Says nothing about
  detecting a failure, recovery time, or losing the backbone GPU.

**2. One process, with the backbone GPU as a hub.**
- Chosen: every layer copies activations from GPU 0 out to the expert GPUs and
  back.
- Buys: far simpler than a real multi-process expert-parallel deployment.
- Costs: GPU 0 is special. Its own experts pay no copy cost, and it also does
  all the attention work, which the monitor does not count. So `load_aware`
  thinks GPU 0 is less busy than it is.

**3. Experts run one at a time in a Python loop.**
- Chosen: for each GPU, loop over its experts and run each on its slice.
- Buys: straightforward and matches the Hugging Face implementation exactly.
- Costs: during decoding there are only 8 tokens per step spread over 60
  experts, so most of the time is loop overhead, not computation. Policy
  differences will probably show in prefill (TTFT) and barely in TPOT.

**4. Timing each GPU's expert work forces a wait.**
- Chosen: CUDA events time each GPU's experts in every layer.
- Buys: an accurate "compute" signal for the load estimate.
- Costs: the waiting adds overhead to the thing being measured. Known wart:
  with `time_compute: false` on CUDA the code records launch time instead,
  which is meaningless, and it still feeds the load blend unless `w_busy: 0`.

**5. Load is refreshed once per forward pass, not per layer.**
- Chosen: all layers in one step read the same load numbers.
- Buys: cheap, and no feedback loop inside a single step.
- Costs: the numbers are slightly stale. `inbatch_weight` partly fixes this by
  counting the traffic the current batch is already committing.

**6. `load_aware` gives up some output fidelity for balance.**
- Chosen: displaced slots may go to an expert the router liked less.
- Buys: less pile-up on the GPUs next in line.
- Costs: outputs drift further from the healthy model. The only quality
  measure is "token match vs healthy", which is crude: one early difference
  changes every token after it.

**7. Closed-loop, fixed-length workload.**
- Chosen: batches run back to back, each request generates exactly
  `max_new_tokens` tokens, end-of-sequence is ignored.
- Buys: every scenario does identical work, so comparisons are clean.
- Costs: no request arrivals or queueing; all requests in a batch share one
  TTFT; with 20 batches, "p99" is effectively the worst batch.

**8. All scenarios run on one loaded model, one after another.**
- Buys: no reload time, guaranteed identical weights.
- Costs: possible order effects (later scenarios run on a warmer machine).

**9. `transformers` pinned to 4.48.0.**
- Buys: the block replacement can rely on that version's internal layout.
- Costs: upgrading means re-checking `model/moe_block.py`.

### What to watch in the first Perlmutter run

- Tradeoffs 2 and 3 are the most likely to distort results: check whether
  GPU 0 looks artificially cheap, and whether TPOT moves at all between
  policies.
- The multi-GPU paths (CUDA event timing, cross-device copies, NVML logging)
  have never executed. Treat the first job as a test of the code, not as data.

## 2026-12-03: first Perlmutter run and what is left to benchmark

State at this entry: commit `af90b66`. Setup on Perlmutter is done (venv and
model in `$SCRATCH`). Job `62538607` (`first-run`, account `m4999`, 1 node,
4x A100) is submitted and was still pending on priority when this was written.
No GPU results yet.

### What the first run tests

`configs/qwen_moe.yaml`: Qwen1.5-MoE-A2.7B, 15 experts per GPU, the same 160
requests (20 batches of 8, 128 new tokens each) replayed under five scenarios.

| scenario | policy | failure | what it tells us |
| --- | --- | --- | --- |
| `healthy` | naive | none | baseline, and the reference outputs for token match |
| `naive` | naive | GPU 1 dead from the start | cost of "next best expert, wherever it lives" |
| `load_aware` | load-aware | GPU 1 dead from the start | whether avoiding busy GPUs reduces pile-up |
| `midrun_naive` | naive | GPU 1 dies before batch 10 | before/after timeline around a failure |
| `midrun_load_aware` | load-aware | GPU 1 dies before batch 10 | same timeline with load-aware routing |

Recorded per scenario: TTFT, TPOT, latency, throughput, traffic and compute
imbalance over the surviving GPUs, rerouted fraction, token match vs healthy.

### Context

- Motivation is ReviveMoE (arXiv 2602.21140), whose last fallback is to
  tolerate expert loss and let tokens go to other experts. This measures what
  that fallback costs.
- The failure is simulated in the router (tradeoff 1 in the previous entry),
  so this is the steady cost of rerouting, not detection or recovery time.
- This run is a test of the code, not data: the multi-GPU paths have never
  executed. Sanity checks: `healthy` should show rerouted = 0 and token
  match = 1.0; failure scenarios should show rerouted > 0 and no traffic on
  GPU 1. Then the two checks from the previous entry (GPU 0 looking cheap,
  TPOT not moving between policies).
- Results are only written after the last scenario, so a job that hits its
  time limit saves nothing.

### Left to benchmark

Everything here is supported by the code but not yet in any config.

1. A clean Qwen run for real numbers once the first run checks out, repeated
   to see run-to-run noise.
2. Mixtral-8x7B (`configs/mixtral.yaml`): one GPU is 2 of 8 experts, a much
   harsher failure. Gated on the Hub (accept the licence, log in), and the
   config has no mid-run scenarios yet.
3. `load_aware` knob sweeps: `lam`, `hot_threshold`, `exclude_hot`,
   `inbatch_weight`, the `w_tokens` / `w_busy` blend. Per-scenario `routing`
   overrides make this config-only.
4. Which GPU fails and how many: only GPU 1 is ever failed. Try GPU 2 or 3,
   two GPUs at once, and single experts via `fail_experts`.
5. Placement: `round_robin` vs the current `contiguous`.
6. Monitoring overhead: a run with `time_compute: false` (and `w_busy: 0`,
   see tradeoff 4).
7. Workload shape: other batch sizes, longer prompts (the built-in ones are
   far below the 256-token cap, so prefill is light), a real prompt file.

Limits that are part of the design rather than left to run: no request
arrivals or queueing, and token match is the only quality measure.

## 2026-12-03 (later): trial result and four changes

State at this entry: changes below are in the working tree, not committed.
7/7 tests pass on CPU and the `tiny.yaml` smoke run completes. None of the new
code or configs has run on a GPU yet.

### What prompted this

The interactive `trial` run (`healthy` and `naive` only) worked end to end.
Full numbers and notes are in `results.md`. The short version:

- Losing GPU 1 changed TPOT from 100.2 ms to 100.9 ms. No visible cost.
- 100 ms per token for 8 requests looks like overhead, not expert compute.
- Naive rerouting left the survivors balanced (traffic imbalance 1.004), so
  `load_aware` has nothing to correct.
- Token match fell to 0.030, which says nothing about quality.

So the benchmark, as configured, cannot see the effect it is meant to measure.
The four changes below are aimed at that.

### 1. Timing-overhead diagnostic (`configs/qwen_moe_notiming.yaml`)

- Same as `qwen_moe.yaml` but `time_compute: false`, with `w_busy: 0` and
  `w_tokens: 1` so the meaningless compute numbers never reach the load signal
  (tradeoff 4). Scenarios: `healthy` and `naive`, to match `trial`.
- A separate config because `time_compute` is read once when the model is
  wrapped; it cannot be switched per scenario.
- How to read it: compare TPOT with `trial`. A sharp drop means the 96 timing
  waits per token (24 layers x 4 GPUs) were the overhead. No change means the
  time is in the per-expert loop or the cross-GPU copies.
- Ignore `comp imb`, `compute_share` and `busy_ms` in this run's output.

### 2. Heavier workload (`configs/qwen_moe_heavy.yaml`)

- `batch_size: 64` (was 8), prompts from `data/prompts_long.txt`, all five
  scenarios, 10 measured batches, mid-run failure before batch 5.
- The prompt file is written by `scripts/make_prompts.py`: 8 instruction
  styles x the same 16 topics = 128 prompts. Each is an instruction, a
  paragraph of background notes on the topic and a fixed list of
  requirements. 253 to 305 Qwen tokens each (measured with the tokenizer).
- `prompt_tokens: 512` so nothing is truncated. A batch is 64 x 305 tokens
  after padding, so prefill sends about 78,000 assignments through the
  experts instead of a few hundred.
- Costs: only two distinct batches, which alternate, so batch-to-batch spread
  is mostly timing noise. All prompts share the requirements text. Runtime
  and GPU 0 memory at this size are unmeasured.

### 3. Results are written after every scenario (`run_experiment.py`)

- `summary.json` and `batches.csv` are rewritten each time a scenario
  finishes, through a temporary file that then replaces the old one.
- Buys: a timeout or crash in scenario five keeps the first four.
- The comparison table is still only printed at the end.

### 4. Teacher-forced quality measure (`bench/quality.py`)

- After a failure scenario, with the failure still active, the model is fed
  each prompt plus the healthy run's generated tokens in one forward pass.
  The same input is then run with failures cleared (new `Runtime.healthy()`
  context manager), and the two next-token distributions are compared at
  every generated position.
- Reported per scenario as `quality_vs_healthy` in `summary.json`:
  - `top1_agreement`: positions where both models pick the same next token.
  - `kl_nats`: KL(healthy || failed), mean and percentiles.
  - `reference_self_match`: positions where the healthy model, teacher-forced,
    reproduces its own generated token. Should be about 1.0; anything lower
    is numerical noise and sets the floor for the other two.
- The table gains `top1 agree` and `kl mean` columns. Token match is kept.
- Buys: every position is scored on the same prefix, so one early divergence
  no longer wipes out the rest.
- Costs: two extra forward passes per 8 requests per failure scenario (small
  next to 128 decode steps). Under `load_aware` the routing in these passes
  uses the load estimate frozen at the end of the scenario and sees the whole
  sequence at once, so it is close to, but not the same as, the routing during
  decoding. It still says how different the distributions are, not whether
  the text is good.
- The healthy reference is recomputed per scenario rather than cached:
  full-vocabulary log-probabilities for every position would be about 12 GB
  for the standard workload.

### To run on Perlmutter

```
python run_experiment.py --config configs/qwen_moe_notiming.yaml --name notiming
python run_experiment.py --config configs/qwen_moe_heavy.yaml --name heavy-trial --scenarios healthy naive
```

Both interactively first. For the full heavy run as a batch job, raise the
time limit (`sbatch -t 02:00:00 ...`) until its runtime is known. Job
`62538607` was submitted before these changes; if it starts from this
checkout after a pull it will pick them up.

## 2026-12-03 (evening): two more diagnostics

State: in the working tree, not committed. 7/7 tests pass; both additions
smoke-tested on CPU with the tiny model, neither run on a GPU.

`notiming` and `heavy-trial` have run (see `results.md`). Timing accounts for
only 11 to 14 ms per token, and at batch 64 decoding is 18% faster with a GPU
dead, because the failure removes a quarter of the per-expert calls. The
overhead is somewhere in the multi-GPU block; these two find out where.

**`configs/qwen_moe_onegpu.yaml`**
- All 60 experts and the backbone on one GPU (`num_gpus: 1`), timing off,
  otherwise identical to `qwen_moe_notiming.yaml`.
- The failure is `fail_experts: [15..29]`, the experts GPU 1 hosts in the
  4-GPU placement, so the routing matches the other configs' `naive`.
- Reading: TPOT about equal to `notiming` means the expert loop is the cost;
  a large drop means the cross-GPU copies are.

**`scripts/baseline_stock.py`**
- Loads the stock Hugging Face model unwrapped on one GPU
  (`load_model(cfg, wrap=False)`, new option) and times it with the same
  workload and decode loop. Writes `results/<name>/summary.json`.
- Reading: the gap between this and the wrapped `healthy` scenario is the
  cost of the wrapper.
- Limit: the stock block also loops over experts one at a time, so this is
  not a floor for what a batched implementation could reach.

```
python run_experiment.py --config configs/qwen_moe_onegpu.yaml --name onegpu
python scripts/baseline_stock.py --config configs/qwen_moe.yaml --name stock
```

Both need the whole model (~29 GB) on one 40 GB GPU. That should fit at
batch 8 but has not been tried.

## 2026-12-06: batched expert execution (opt-in)

State: in the working tree, not committed. 8/8 tests pass on CPU and the tiny
smoke run gives the same routing and quality numbers with the flag on and off.
Not run on a GPU. `onegpu` and `stock` from the previous entry have still not
been run, so this was written before knowing whether the loop or the copies
are the cost. It is off by default for that reason.

**`placement.batch_experts: true`** (`model/moe_block.py`)
- Each GPU's expert weights are stacked into three tensors (gate, up, down),
  one row per expert. A layer's work on a GPU becomes three batched matmuls
  instead of one module call per expert.
- Tokens arrive sorted by expert. Each active expert's slice is padded to the
  longest slice, and experts with no tokens are left out of the batch.
- The stacks replace the expert modules, so weights are stored once.
- Routing, weights, monitoring and the dispatch to GPUs are unchanged. Only
  what happens on a GPU after its tokens arrive differs.
- Supports the Qwen-MoE and Mixtral expert layouts (no biases).

Costs and unknowns:
- Padding wastes work when routing is skewed. If the padded batch is more
  than 4x the real rows and above 4096 rows, the block falls back to a loop
  over slices of the stacks. So prefill may run either path; decode at these
  batch sizes always runs the batched one.
- When some experts are idle (batch 8 decode: about 6 of 15 per GPU are
  active), the active experts' weights are copied out of the stack every
  layer, about 17 MB per expert. Whether that copy costs more than the loop
  it replaces is unmeasured.
- bfloat16 `bmm` on CUDA has not been exercised by this code.
- Results differ from the loop by floating-point rounding (1e-5 in float32 on
  the tiny model), so token-level outputs need not match earlier runs exactly.

Configs: `qwen_moe_batched.yaml` (= `notiming` + the flag) and
`qwen_moe_heavy_batched.yaml` (= `heavy` + the flag).

### To run on Perlmutter, in this order

```
python run_experiment.py --config configs/qwen_moe_onegpu.yaml --name onegpu
python scripts/baseline_stock.py --config configs/qwen_moe.yaml --name stock
python run_experiment.py --config configs/qwen_moe_batched.yaml --name batched
python run_experiment.py --config configs/qwen_moe_heavy_batched.yaml --name heavy-batched --scenarios healthy naive
```

How to read them:

| run | compare with | reading |
| --- | --- | --- |
| `onegpu` | `notiming` (89.3 / 87.2 ms TPOT) | about equal: the loop is the cost. Large drop: the copies are. |
| `stock` | `onegpu` healthy | the gap is the wrapper's own cost on one GPU |
| `batched` | `notiming` | drop in TPOT = what the per-expert calls cost at batch 8 |
| `heavy-batched` | `heavy-trial` (173.7 / 142.1 ms TPOT) | the model in `results.md` predicts roughly 126 ms of the 174 scales with expert calls. Also check that a dead GPU no longer makes decoding faster. |

If `heavy-batched` behaves, the full five-scenario heavy run with batching is
the first one where `load_aware` can be judged on latency.

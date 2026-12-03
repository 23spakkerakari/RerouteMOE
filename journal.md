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

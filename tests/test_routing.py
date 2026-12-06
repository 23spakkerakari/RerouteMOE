import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.engine import generate  # noqa: E402
from bench.quality import teacher_forced_quality  # noqa: E402
import model.moe_block as moe_block  # noqa: E402
from model.loader import build_tiny  # noqa: E402
from model.moe_block import wrap_model  # noqa: E402
from model.policies import route  # noqa: E402
from model.runtime import Runtime  # noqa: E402

PLACEMENT = {"num_gpus": 4, "strategy": "contiguous"}  # 8 experts -> 2 per GPU
ROUTING = {"policy": "naive"}
MONITOR = {"time_compute": True}


def make_rt(**routing):
    return Runtime(8, 2, PLACEMENT, {**ROUTING, **routing}, MONITOR)


def test_wrapped_model_matches_hf_without_failures():
    ref = build_tiny()
    wrapped = copy.deepcopy(ref)
    wrap_model(wrapped, PLACEMENT, ROUTING, MONITOR)
    ids = torch.randint(0, 1000, (3, 17))
    with torch.inference_mode():
        a, b = ref(input_ids=ids).logits, wrapped(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-5)


def test_naive_never_selects_failed_and_takes_next_best():
    rt = make_rt()
    rt.fail_gpus([1])  # experts 2, 3
    logits = torch.randn(200, 8)
    sel, w, rerouted = route(logits, 2, True, rt)
    assert not rt.failed_t[sel].any()
    expect = torch.topk(logits.masked_fill(rt.failed_t, float("-inf")), 2).indices
    assert torch.equal(sel, expect)
    assert torch.allclose(w.sum(-1), torch.ones(200))
    orig = torch.topk(logits, 2).indices
    assert rerouted.sum() == rt.failed_t[orig].sum()  # one new expert per displaced slot


def test_load_aware_reduces_to_naive_without_penalty():
    logits = torch.randn(200, 8)
    naive = make_rt()
    naive.fail_gpus([1])
    aware = make_rt(policy="load_aware", lam=0.0, exclude_hot=False)
    aware.fail_gpus([1])
    a, b = route(logits, 2, True, naive), route(logits, 2, True, aware)
    assert torch.equal(a[0].sort(-1).values, b[0].sort(-1).values)


def test_load_aware_keeps_survivors_and_avoids_hot_gpu():
    rt = make_rt(policy="load_aware", inbatch_weight=0.0)
    rt.fail_gpus([1])
    # Monitor says GPU 2 (experts 4, 5) is carrying far more than its share.
    for _ in range(5):
        for g, load in ((0, 100), (2, 400), (3, 100)):
            rt.monitor.record(g, load, load)
        rt.end_step()
    assert rt.load_t[2] > 1.25 and rt.load_t[1] == 0
    logits = torch.randn(500, 8)
    logits[:, 4] += 3  # the router's favourite replacement lives on the hot GPU
    orig = torch.topk(logits, 2).indices
    sel, _, rerouted = route(logits, 2, True, rt)
    assert not rt.failed_t[sel].any()
    for t in range(500):
        chosen, original = set(sel[t].tolist()), set(orig[t].tolist())
        survivors = {e for e in original if not rt.failed[e]}
        assert survivors <= chosen  # healthy original picks are never dropped
        assert not {e for e in chosen - original if rt.expert_gpu[e] == 2}  # new picks avoid GPU 2
    assert rerouted.any()


def test_single_surviving_gpu_still_serves():
    rt = make_rt(policy="load_aware", inbatch_weight=0.0)
    rt.fail_gpus([0, 1, 3])  # only GPU 2 (experts 4, 5) survives
    sel, w, _ = route(torch.randn(50, 8), 2, True, rt)
    assert set(sel.unique().tolist()) == {4, 5}
    assert torch.isfinite(w).all()


def test_generation_under_failure_and_recovery():
    model = build_tiny()
    rt = wrap_model(model, PLACEMENT, {"policy": "load_aware"}, MONITOR)
    ids, mask = torch.randint(0, 1000, (2, 12)), torch.ones(2, 12, dtype=torch.long)
    healthy, stamps = generate(model, rt, ids, mask, 6)
    assert healthy.shape == (2, 6) and stamps == sorted(stamps)
    rt.monitor.reset()
    rt.fail_gpus([1])
    generate(model, rt, ids, mask, 6)
    totals = rt.monitor.totals()
    assert totals["tokens"][1] == 0 and sum(totals["rerouted"]) > 0
    # every (token, slot) assignment is accounted for: 2 layers x top-2 x tokens processed
    assert sum(totals["tokens"]) == 2 * 2 * (2 * 12 + 2 * 5)
    rt.recover_all()
    again, _ = generate(model, rt, ids, mask, 6)
    assert torch.equal(healthy, again)


def test_teacher_forced_quality():
    model = build_tiny()
    rt = wrap_model(model, PLACEMENT, ROUTING, MONITOR)
    batches = [(torch.randint(0, 1000, (3, 12)), torch.ones(3, 12, dtype=torch.long)) for _ in range(2)]
    reference = [generate(model, rt, ids, mask, 6)[0] for ids, mask in batches]
    same = teacher_forced_quality(model, rt, batches, reference)  # no failure: identical distributions
    assert same["top1_agreement"] == 1.0 and same["reference_self_match"] == 1.0
    assert abs(same["kl_nats"]["mean"]) < 1e-6
    rt.fail_gpus([1])
    q = teacher_forced_quality(model, rt, batches, reference)
    assert q["kl_nats"]["mean"] > 1e-6 and 0.0 <= q["top1_agreement"] <= 1.0
    assert q["reference_self_match"] == 1.0  # the reference pass ran without the failure
    assert rt.failed_gpus == {1} and rt.any_failed  # failure state restored afterwards


def test_batched_experts_match_the_loop(monkeypatch):
    ref = build_tiny()
    loop, batched = copy.deepcopy(ref), copy.deepcopy(ref)
    rt_loop = wrap_model(loop, PLACEMENT, ROUTING, MONITOR)
    rt_batched = wrap_model(batched, {**PLACEMENT, "batch_experts": True}, ROUTING, MONITOR)
    ids = torch.randint(0, 1000, (3, 17))

    def logits(m):
        with torch.inference_mode():
            return m(input_ids=ids).logits

    assert torch.allclose(logits(ref), logits(batched), atol=1e-5)  # healthy: same as stock HF
    for rt in (rt_loop, rt_batched):
        rt.fail_gpus([1])
    for rt in (rt_loop, rt_batched):
        rt.monitor.reset()
    failed = logits(loop)
    assert not torch.allclose(logits(ref), failed, atol=1e-5)
    assert torch.allclose(failed, logits(batched), atol=1e-5)
    assert rt_loop.monitor.totals()["tokens"] == rt_batched.monitor.totals()["tokens"]  # same accounting
    # one token decoded alone: most experts get no tokens (the inactive-expert path)
    with torch.inference_mode():
        assert torch.allclose(loop(input_ids=ids[:1, :1]).logits, batched(input_ids=ids[:1, :1]).logits, atol=1e-5)
    # force the skewed-routing fallback, which loops over slices of the stacks
    monkeypatch.setattr(moe_block, "PAD_LIMIT", 0.0)
    monkeypatch.setattr(moe_block, "PAD_FREE_ROWS", 0)
    assert torch.allclose(failed, logits(batched), atol=1e-5)

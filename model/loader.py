from __future__ import annotations

import torch
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM


from .moe_block import wrap_model
from .runtime import resolve_device

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
TINY = "tiny-random"


def build_tiny(seed: int = 0):
    """Small randomly initialised Qwen-MoE (8 experts, top-2). No download; used
    for CPU smoke tests of the whole pipeline."""

    torch.manual_seed(seed)
    cfg = Qwen2MoeConfig(
        vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, decoder_sparse_step=1,
    )
    return Qwen2MoeForCausalLM(cfg).eval()


def load_model(cfg: dict, wrap: bool = True):
    """Load tokenizer + model, distribute experts over GPUs. Returns (tok, model, rt).
    tok is None for the tiny random model (the workload then uses random token ids).
    wrap=False leaves the stock Hugging Face model whole on the backbone GPU and
    returns rt=None (used by scripts/baseline_stock.py).

    Weights are first materialised in host RAM and then moved module by module,
    so no single GPU ever has to hold the whole model (Mixtral-8x7B needs ~95 GB
    of host RAM in half precision; Perlmutter GPU nodes have 256 GB).
    """
    name = cfg["model"]["name"]
    if name == TINY:
        tok, model = None, build_tiny(int(cfg["model"].get("seed", 0)))
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = _DTYPES[cfg["model"].get("dtype", "bfloat16")]
        if not torch.cuda.is_available() and dtype != torch.float32:
            print("[load] no CUDA: falling back to float32 on CPU")
            dtype = torch.float32
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, low_cpu_mem_usage=True)
        model.eval()
    if not wrap:
        model.to(resolve_device(int(cfg["placement"].get("backbone_gpu", 0))))
        return tok, model, None
    rt = wrap_model(model, cfg["placement"], cfg["routing"], cfg["monitor"])
    print(f"[load] {name}: {rt.num_experts} experts/layer, top-{rt.top_k}, backbone on {rt.home}")
    for g, dev, experts in rt.groups:
        print(f"[load]   gpu {g} ({dev}): experts {experts[0]}..{experts[-1]} ({len(experts)})")
    return tok, model, rt

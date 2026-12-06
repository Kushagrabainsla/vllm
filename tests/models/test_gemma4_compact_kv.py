# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The compact K=V cache of the Gemma 4 global layers (`--compact-k-eq-v-kv-cache`).

The cache stores one row of `[K_rot | V_unrot | V_rot]` per KV head and token,
and attention reads K and V as two views of it. These tests check, on the CPU,
that attention over those views equals dense attention over the model's K and V.
"""

from dataclasses import replace

import pytest
import torch

from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.gemma4 import (
    Gemma4CompactKEqVAttention,
    compact_k_eq_v_dims,
    compact_k_eq_v_indices,
    compact_k_eq_v_page_plan,
    compact_k_eq_v_qkv,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec

pytestmark = [pytest.mark.cpu_test, pytest.mark.usefixtures("default_vllm_config")]

HEAD = 512
ROPE_ANGLES = 64  # partial_rotary_factor 0.25 on a head of 512
NUM_HEADS, NUM_KV_HEADS, NUM_TOKENS = 8, 2, 37


def _k_eq_v_inputs(dtype: torch.dtype, seed: int = 0):
    """q, k, v of a K=V layer after the norms and the real Gemma 4 RoPE:
    k = w * v before RoPE, and RoPE leaves the unrotated dims unchanged."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(NUM_TOKENS, NUM_KV_HEADS, HEAD, generator=gen, dtype=dtype)
    weight = torch.rand(HEAD, generator=gen, dtype=dtype) + 0.5
    q = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD, generator=gen, dtype=dtype)
    v, k = x, x * weight
    rope = get_rope(
        HEAD,
        max_position=4096,
        rope_parameters={
            "rope_type": "proportional",
            "rope_theta": 1_000_000.0,
            "partial_rotary_factor": 0.25,
        },
        dtype=dtype,
    )
    positions = torch.arange(NUM_TOKENS) * 50
    q, k_rope = rope.forward_native(positions, q.flatten(1), k.flatten(1))
    assert k_rope is not None
    q = q.reshape(NUM_TOKENS, NUM_HEADS, HEAD)
    return q, k_rope.reshape(NUM_TOKENS, NUM_KV_HEADS, HEAD), v, weight


def _attention(q, k, v):
    """Causal GQA attention with scale 1 (Gemma 4), float64."""
    k = k.repeat_interleave(NUM_HEADS // NUM_KV_HEADS, dim=1)
    v = v.repeat_interleave(NUM_HEADS // NUM_KV_HEADS, dim=1)
    scores = torch.einsum("thd,shd->hts", q.double(), k.double())
    mask = torch.ones(NUM_TOKENS, NUM_TOKENS, dtype=torch.bool).tril()
    probs = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
    return torch.einsum("hts,shd->thd", probs, v.double())


INDEX = compact_k_eq_v_indices(HEAD, ROPE_ANGLES)


def _qkv(q, k, v, weight):
    return compact_k_eq_v_qkv(
        q, k, v, weight, INDEX["rot"], INDEX["unrot"], INDEX["v_order"]
    )


def _compact_attention(q, k, v, weight):
    """Write the compact row as the backend views do, then attend over it."""
    q2, key, value = _qkv(q, k, v, weight)
    n_rot = 2 * ROPE_ANGLES
    # Both cache writes put the same values into the shared part of the row.
    torch.testing.assert_close(
        key[..., n_rot:], value[..., : HEAD - n_rot], rtol=0, atol=0
    )
    row = k.new_empty(NUM_TOKENS, NUM_KV_HEADS, n_rot + HEAD)
    row.narrow(-1, 0, HEAD).copy_(key)
    row.narrow(-1, n_rot, HEAD).copy_(value)
    out = _attention(q2, row.narrow(-1, 0, HEAD), row.narrow(-1, n_rot, HEAD))
    return out.index_select(-1, INDEX["out_order"])


def test_rotated_dims_match_gemma4_rope():
    """The dims that `compact_k_eq_v_dims` calls unrotated are the dims that the
    real Gemma 4 RoPE leaves unchanged."""
    rot, unrot = compact_k_eq_v_dims(HEAD, ROPE_ANGLES)
    q, k, v, weight = _k_eq_v_inputs(torch.float64)
    assert len(rot) == 2 * ROPE_ANGLES and len(unrot) == HEAD - 2 * ROPE_ANGLES
    torch.testing.assert_close(k[..., unrot], (v * weight)[..., unrot], rtol=0, atol=0)
    assert not torch.equal(k[..., rot], (v * weight)[..., rot])


def test_compact_attention_equals_dense_attention():
    """Attention over the two views of the compact row equals dense attention
    over the model's K and V, in float64."""
    q, k, v, weight = _k_eq_v_inputs(torch.float64)
    got = _compact_attention(q, k, v, weight)
    torch.testing.assert_close(got, _attention(q, k, v), rtol=1e-12, atol=1e-12)


def test_compact_attention_needs_the_k_norm_weight():
    """A broken control: without the k_norm weight in the query, the output
    changes. The equality test above can therefore detect a wrong scale."""
    q, k, v, weight = _k_eq_v_inputs(torch.float64)
    got = _compact_attention(q, k, v, torch.ones_like(weight))
    assert (got - _attention(q, k, v)).abs().max() > 1e-3


def test_bfloat16_query_rounds_once():
    """In BF16 the rotated query dims are copied exactly, and the unrotated
    dims are the float32 product rounded once."""
    q, k, v, weight = _k_eq_v_inputs(torch.bfloat16)
    q2, _, _ = _qkv(q, k, v, weight)
    rot, unrot = compact_k_eq_v_dims(HEAD, ROPE_ANGLES)
    n_rot = len(rot)
    assert torch.equal(q2[..., :n_rot], q[..., rot])
    want = (q[..., unrot].float() * weight[unrot].float()).bfloat16()
    assert torch.equal(q2[..., n_rot:], want)


def _bytes_per_token(spec) -> float:
    return spec.page_size_bytes / spec.block_size


@pytest.mark.parametrize(
    ("block_size", "tp_size", "want_block", "want_saving"),
    [
        (64, 1, 192, 1.5),
        (64, 2, 192, 1.5),
        (64, 4, 192, 1.5),
        # One replicated global KV head next to two sliding heads: no block
        # larger than the sliding block fits, so there is no saving.
        (64, 8, 64, 1.0),
        (16, 1, 48, 1.5),
    ],
)
def test_page_plan_survives_unify(block_size, tp_size, want_block, want_saving):
    """Gemma 4 31B in BF16: sliding layers with 16 KV heads of 256, global K=V
    layers with 4 KV heads of 512. With its page plan, the compact global layer
    keeps its block through `unify_kv_cache_spec_page_size` and uses 1.5 times
    fewer bytes per token than the dense global layer. Without the plan, unify
    pads the compact page at the primary block and the saving is lost."""
    sliding = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=16 // tp_size,
            head_size=256,
            dtype=torch.bfloat16,
        ),
        sliding_window=1024,
    )
    global_heads = max(1, 4 // tp_size)
    dense = AttentionSpec(
        block_size=block_size,
        num_kv_heads=global_heads,
        head_size=512,
        dtype=torch.bfloat16,
    )
    compact = replace(dense, state_content_bytes=(128 + 512) * 2)
    plan_block, plan_page = compact_k_eq_v_page_plan(
        compact_bytes_per_token=compact.page_size_bytes // block_size,
        sliding_page_bytes=sliding.spec.page_size_bytes,
        sliding_block_size=block_size,
    )
    planned = replace(compact, block_size=plan_block, page_size_padded=plan_page)

    unified = unify_kv_cache_spec_page_size(
        {
            "sliding": sliding,
            "dense": FullAttentionManager.layer_config(dense),
            "compact": FullAttentionManager.layer_config(planned),
        }
    )
    got = unified["compact"].spec
    assert got.block_size == want_block
    assert got.page_size_bytes == sliding.spec.page_size_bytes
    saving = _bytes_per_token(unified["dense"].spec) / _bytes_per_token(got)
    assert saving == pytest.approx(want_saving)

    unplanned = unify_kv_cache_spec_page_size(
        {"sliding": sliding, "compact": FullAttentionManager.layer_config(compact)}
    )["compact"].spec
    assert _bytes_per_token(unplanned) >= _bytes_per_token(unified["dense"].spec)


@pytest.mark.parametrize(
    ("cache_dtype", "want_offset", "want_block", "want_content"),
    [("auto", 128, 192, 1280), ("fp8", None, 64, None)],
)
def test_attention_layer_spec(cache_dtype, want_offset, want_block, want_content):
    """A Gemma 4 31B global layer with the Triton backend: in BF16 it publishes
    one 640-value row per KV head and token with the planned block; with a
    quantized KV cache it keeps the dense layout (the two cache writes would
    not store equal bytes in the shared part of the row)."""
    vllm_config = VllmConfig(
        cache_config=CacheConfig(block_size=64, cache_dtype=cache_dtype)
    )
    with set_current_vllm_config(vllm_config):
        layer = Gemma4CompactKEqVAttention(
            32,
            512,
            1.0,
            num_kv_heads=4,
            cache_config=vllm_config.cache_config,
            attn_backend=TritonAttentionBackend,
            kv_value_offset=128,
            sliding_kv_values_per_token=16 * 2 * 256,
            prefix="model.layers.5.self_attn.attn",
        )
    assert layer.kv_value_offset == want_offset
    layer_config = layer.get_kv_cache_config(vllm_config)
    assert layer_config is not None
    spec = layer_config.spec
    assert isinstance(spec, AttentionSpec)
    assert spec.block_size == want_block
    assert spec.state_content_bytes == want_content

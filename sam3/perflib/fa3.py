# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import torch


@torch.library.custom_op("flash::flash_attn_func", mutates_args=())
def flash_attn_func_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    from flash_attn_interface import flash_attn_func as fa3

    return fa3(q, k, v)


def _is_hopper_gpu():
    if not torch.cuda.is_available():
        return False
    # Hopper is compute capability 9.x
    major, _ = torch.cuda.get_device_capability()
    return major >= 9


def flash_attn_func(q, k, v):
    if _is_hopper_gpu():
        dtype = torch.float8_e4m3fn
        return flash_attn_func_op(q.to(dtype), k.to(dtype), v.to(dtype)).to(q.dtype)
    else:
        # Ampere/Ada only support fp16/bf16; skip fp8 cast.
        # Ensure k and v share q's dtype (cross-attention paths can mix dtypes).
        return flash_attn_func_op(q, k.to(q.dtype), v.to(q.dtype))


@flash_attn_func_op.register_fake
def _(q, k, v, **kwargs):
    # two outputs:
    # 1. output: (batch, seq_len, num_heads, head_dim)
    # 2. softmax_lse: (batch, num_heads, seq_len) with dtype=torch.float32
    # output needs to be bfloat16, not float8!
    meta_q = torch.empty_like(q, dtype=torch.bfloat16).contiguous()
    return meta_q

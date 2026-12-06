"""Short-row BF16 projection over sorted vocabulary IDs on SM120."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(
    hidden,
    weight,
    pool,
    out,
    rows: tl.constexpr,
    count: tl.constexpr,
    channels: tl.constexpr,
    h_row: tl.constexpr,
    h_col: tl.constexpr,
    w_row: tl.constexpr,
    w_col: tl.constexpr,
    tile_n: tl.constexpr,
    tile_k: tl.constexpr,
):
    cols = tl.program_id(0) * tile_n + tl.arange(0, tile_n)
    slots = tl.arange(0, 16)
    ids = tl.load(pool + cols, mask=cols < count, other=0).to(tl.int64)
    accum = tl.full((16, tile_n), 0, tl.float32)
    for step in range(channels // tile_k):
        k = step * tile_k + tl.arange(0, tile_k)
        x = tl.load(
            hidden + slots[:, None] * h_row + k[None, :] * h_col,
            mask=slots[:, None] < rows,
            other=0,
        )
        w = tl.load(weight + ids[:, None] * w_row + k[None, :] * w_col)
        accum += tl.dot(x, tl.trans(w))
    # F.linear on BF16 returns logits rounded to BF16 before the caller casts.
    tl.store(
        out + slots[:, None] * count + cols[None, :],
        accum.to(tl.bfloat16).to(tl.float32),
        mask=(slots[:, None] < rows) & (cols[None, :] < count),
    )


def project(hidden, weight, pool):
    rows, channels = hidden.shape
    if (
        rows not in (3, 7)
        or channels != 2048
        or hidden.dtype != torch.bfloat16
        or weight.dtype != hidden.dtype
    ):
        raise ValueError("expected three or seven Qwen4 BF16 rows")
    out = torch.empty((rows, pool.numel()), device=hidden.device, dtype=torch.float32)
    _project[(triton.cdiv(pool.numel(), 64),)](
        hidden,
        weight,
        pool,
        out,
        rows,
        pool.numel(),
        channels,
        *hidden.stride(),
        *weight.stride(),
        64,
        64,
        num_warps=4,
    )
    return out

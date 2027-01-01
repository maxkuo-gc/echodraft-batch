"""Triton kernels that do several small steps in one pass over the data.

Run one by one, normalization, rotation and gating are hundreds of small kernels per pass and take 20 to 30% of the time
of the 0.6B model. rms_norm and gate give exactly the numbers of the separate operations; normalize_and_rotate skips one
rounding in the middle."""
import torch
import triton
import triton.language as tl

HALF, FULL = tl.bfloat16, tl.float32


@triton.jit
def _rms_norm(x_ptr, weight_ptr, out_ptr, stride, width, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    inside = column < width
    x = tl.load(x_ptr + row * stride + column, mask=inside, other=0.0).to(FULL)
    scale = 1.0 / tl.sqrt(tl.sum(x * x, 0) / width + eps)
    y = (x * scale).to(HALF).to(FULL) * tl.load(weight_ptr + column, mask=inside, other=0.0).to(FULL)
    tl.store(out_ptr + row * width + column, y.to(HALF), mask=inside)


@triton.jit
def _normalize_and_rotate(x_ptr, weight_ptr, cos_ptr, sin_ptr, position_ptr, out_ptr, stride, count, heads, eps,
                          DIM: tl.constexpr, ROWS: tl.constexpr):
    index = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    inside = index < count
    token, head = index // heads, index % heads
    here = tl.arange(0, DIM)
    partner = (here + DIM // 2) % DIM
    keep = inside[:, None]
    start = (token * stride + head * DIM)[:, None]
    x = tl.load(x_ptr + start + here[None], mask=keep, other=0.0).to(FULL)
    z = tl.load(x_ptr + start + partner[None], mask=keep, other=0.0).to(FULL)
    scale = (1.0 / tl.sqrt(tl.sum(x * x, 1) / DIM + eps))[:, None]
    x = ((x * scale).to(HALF).to(FULL) * tl.load(weight_ptr + here)[None].to(FULL)).to(HALF).to(FULL)
    z = ((z * scale).to(HALF).to(FULL) * tl.load(weight_ptr + partner)[None].to(FULL)).to(HALF).to(FULL)
    angle = tl.load(position_ptr + token, mask=inside, other=0)[:, None] * DIM + here[None]
    x = (x * tl.load(cos_ptr + angle, mask=keep, other=0.0).to(FULL)).to(HALF).to(FULL)
    z = (z * tl.load(sin_ptr + angle, mask=keep, other=0.0).to(FULL)).to(HALF).to(FULL)
    tl.store(out_ptr + index[:, None] * DIM + here[None], (x + z).to(HALF), mask=keep)


@triton.jit
def _gate(x_ptr, out_ptr, stride, count, width, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = index < count
    at = (index // width) * stride + index % width
    u = tl.load(x_ptr + at, mask=inside, other=0.0).to(FULL)
    w = tl.load(x_ptr + at + width, mask=inside, other=0.0).to(FULL)
    tl.store(out_ptr + index, ((u / (1.0 + tl.exp(-u))).to(HALF).to(FULL) * w).to(HALF), mask=inside)


def rms_norm(x, weight, eps):
    """x (..., width), bfloat16."""
    flat = x.reshape(-1, x.shape[-1])
    rows, width = flat.shape
    out = torch.empty(rows, width, dtype=torch.bfloat16, device=x.device)
    _rms_norm[(rows,)](flat, weight, out, flat.stride(0), width, eps, BLOCK=triton.next_power_of_2(width))
    return out.view(x.shape)


def normalize_and_rotate(x, weight, eps, cos, sin, position, dim):
    """RMSNorm of every head, then the rotary embedding. x (tokens, heads * dim) may be a slice of a wider tensor;
    position (tokens,); cos and sin (positions, dim), see Target.angles. Returns (tokens, heads, dim)."""
    tokens, heads = x.shape[0], x.shape[1] // dim
    out = torch.empty(tokens, heads, dim, dtype=torch.bfloat16, device=x.device)
    _normalize_and_rotate[(triton.cdiv(tokens * heads, 8),)](
        x, weight, cos, sin, position, out, x.stride(0), tokens * heads, heads, eps, DIM=dim, ROWS=8)
    return out


def gate(x):
    """SiLU(first half) * second half. x (..., 2 * width)."""
    flat = x.reshape(-1, x.shape[-1])
    rows, width = flat.shape[0], flat.shape[1] // 2
    out = torch.empty(rows, width, dtype=torch.bfloat16, device=x.device)
    _gate[(triton.cdiv(rows * width, 1024),)](flat, out, flat.stride(0), rows * width, width, BLOCK=1024)
    return out.view(*x.shape[:-1], width)


@triton.jit
def _rotate(x_ptr, cos_ptr, sin_ptr, position_ptr, out_ptr, stride, count, heads, DIM: tl.constexpr, ROWS: tl.constexpr):
    index = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    inside = index < count
    token, head = index // heads, index % heads
    here = tl.arange(0, DIM)
    keep = inside[:, None]
    start = (token * stride + head * DIM)[:, None]
    x = tl.load(x_ptr + start + here[None], mask=keep, other=0.0).to(FULL)
    z = tl.load(x_ptr + start + ((here + DIM // 2) % DIM)[None], mask=keep, other=0.0).to(FULL)
    angle = tl.load(position_ptr + token, mask=inside, other=0)[:, None] * DIM + here[None]
    x = x * tl.load(cos_ptr + angle, mask=keep, other=0.0).to(FULL)
    z = z * tl.load(sin_ptr + angle, mask=keep, other=0.0).to(FULL)
    tl.store(out_ptr + index[:, None] * DIM + here[None], (x + z).to(HALF), mask=keep)


def rotate(x, cos, sin, position, dim):
    """The rotary embedding alone, for a model without normalized queries and keys. Arguments as in normalize_and_rotate."""
    tokens, heads = x.shape[0], x.shape[1] // dim
    out = torch.empty(tokens, heads, dim, dtype=torch.bfloat16, device=x.device)
    _rotate[(triton.cdiv(tokens * heads, 8),)](x, cos, sin, position, out, x.stride(0), tokens * heads, heads, DIM=dim, ROWS=8)
    return out

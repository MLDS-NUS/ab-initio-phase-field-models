"""The Triton kernel behind :class:`aipf.rollout.distributed_noise.CudaNormalReplica`: elements of one launch of
PyTorch's CUDA normal kernel, computed from the seed, the Philox counter and the launch's grid stride. Imported
only when a slab draw is made, so Triton is needed only then."""
import numpy as np
import triton
import triton.language as tl
from triton.language.extra import libdevice

_INV32 = np.float32(2.3283064e-10)                     # 2^-32 as curand's uniform conversion rounds it
_INV32_2PI = np.float32(_INV32 * np.float32(6.2831855))

#: The fused multiply-add constants of the two uniforms: ``u = x A + A2``, ``v = y B + B2``.
CONSTS = dict(A=float(_INV32), A2=float(_INV32 / np.float32(2.0)),
              B=float(_INV32_2PI), B2=float(_INV32_2PI / np.float32(2.0)))


@triton.jit
def _sin(x):
    return tl.inline_asm_elementwise("sin.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True,
                                     pack=1)


@triton.jit
def _cos(x):
    return tl.inline_asm_elementwise("cos.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True,
                                     pack=1)


@triton.jit
def normal_block(out_ptr, count, rel0, call0, stride, seed,
                 A: tl.constexpr, A2: tl.constexpr, B: tl.constexpr, B2: tl.constexpr, BLOCK: tl.constexpr):
    """``out[i]`` <- element ``rel0 + i`` of a launch whose first Philox call is ``call0``, for ``i < count``.
    Philox4x32-10 keyed by the 64-bit seed, counter ``(call, thread)``."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = i < count
    rel = rel0 + i
    thread = rel % stride
    j = rel // stride
    call = call0 + j // 4
    which = j % 4
    x0, x1, x2, x3 = tl.philox(seed, (call & 0xFFFFFFFF).to(tl.uint32), ((call >> 32) & 0xFFFFFFFF).to(tl.uint32),
                               thread.to(tl.uint32), tl.zeros_like(thread).to(tl.uint32))
    first = which < 2
    a = tl.where(first, x0, x2)
    b = tl.where(first, x1, x3)
    u = libdevice.fma(a.to(tl.float32), A, A2)
    v = libdevice.fma(b.to(tl.float32), B, B2)
    s = libdevice.sqrt_rn(-2.0 * libdevice.log(u))
    val = tl.where((which % 2) == 0, _sin(v), _cos(v)) * s
    tl.store(out_ptr + i, val, mask=live)

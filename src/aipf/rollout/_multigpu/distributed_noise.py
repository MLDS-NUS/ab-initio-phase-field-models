"""The white noise of a slab-decomposed rollout: each rank draws exactly its ``x`` slab of the numbers one
process would draw.

The single-process scheme draws ``w = torch.randn((1, n, d, *grid), generator=g)`` once per noisy step
(:func:`aipf.rollout.noise.draw_w`). :class:`SlabNoise` gives every rank ``w[:, :, :, x0:x1]`` of that same
tensor, so a run over several processes sees the noise of the one-process run with the same generator:

- ``"slab"``: on CUDA in float32, the slab is computed directly from the generator's seed and Philox offset with
  the arithmetic of PyTorch's CUDA normal kernel (:class:`CudaNormalReplica`), and the generator is left at the
  offset ``torch.randn`` would have left it at. The replica is compared bit for bit with ``torch.randn`` when it
  is built and refused (falling back to ``"full"``) if they differ.
- ``"full"``: every rank draws the whole tensor with its own copy of the generator and keeps its slab. Exact on
  any device and dtype; it costs the whole draw on every rank and one whole-size temporary.
- ``"auto"`` (the default): ``"slab"`` where it applies, else ``"full"``. One process always draws
  ``torch.randn`` itself.

How PyTorch's kernel lays out the numbers (``distribution_nullary_kernel``, ``curand_normal4``): 256 threads per
block on ``min(SMs * maxThreadsPerSM / 256, ceil(numel / 256))`` blocks, stride ``S = 256 * blocks``; element
``i`` is output ``(i // S) % 4`` of call ``(i // S) // 4`` of thread ``i % S``; a call runs Philox4x32-10 on the
counter ``(offset / 4 + call, thread)`` with the seed as key, and the Box-Muller transform of its outputs
``(x0, x1)`` and ``(x2, x3)``: ``u = x 2^-32 + 2^-33``, ``v = y 2^-32 2 pi + 2^-33 2 pi`` (each one fused
multiply-add), ``s = sqrt(-2 log u)``, outputs ``s sin v, s cos v`` (``sin.approx``, ``cos.approx``). The offset
advances by ``4 * ceil(numel / (4 S))`` per launch. A tensor of more than ``2^29`` float32 elements is launched
in halves, recursively (32-bit indexing), after the whole-size call has advanced the offset once."""
from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import torch

from .distributed import SlabOps

__all__ = ["SlabNoise", "CudaNormalReplica", "NOISE_DRAWS"]

_LOG = logging.getLogger(__name__)

#: How a rank draws its slab of the noise.
NOISE_DRAWS = ("auto", "slab", "full")

#: Elements of a float32 launch whose byte offsets fit in a signed 32-bit integer.
_LEAF = 1 << 29


def _leaves(n: int) -> List[Tuple[int, int]]:
    """``(begin, size)`` of the launches of an ``n``-element draw, in launch order."""
    if n <= _LEAF:
        return [(0, n)]
    a = n // 2
    return _leaves(a) + [(a + b, m) for b, m in _leaves(n - a)]


def _generator_offset(g: torch.Generator) -> Tuple[int, int]:
    """``(seed, offset)`` of a CUDA generator's Philox state."""
    raw = bytes(g.get_state().tolist())
    return int.from_bytes(raw[0:8], "little"), int.from_bytes(raw[8:16], "little", signed=True)


def _set_generator_offset(g: torch.Generator, seed: int, offset: int) -> None:
    state = seed.to_bytes(8, "little") + int(offset).to_bytes(8, "little", signed=True)
    g.set_state(torch.tensor(list(state), dtype=torch.uint8))


class CudaNormalReplica:
    """``torch.randn(shape, generator=g)`` on CUDA in float32, any contiguous run of its elements at a time.
    ``shape`` is fixed; :meth:`advance` moves the replica's offset as one draw moves the generator's and returns
    the launches of that draw, :meth:`fill` writes elements ``[begin, begin + count)`` of it."""

    BLOCK = 1024

    def __init__(self, shape, seed: int, offset: int, device):
        self.numel = math.prod(int(s) for s in shape)
        self.seed, self.offset = int(seed), int(offset)
        props = torch.cuda.get_device_properties(device)
        per_sm = getattr(props, "max_threads_per_multi_processor", 2048) // 256
        self.max_blocks = props.multi_processor_count * per_sm
        self.leaves = _leaves(self.numel)

    def _policy(self, n: int) -> Tuple[int, int]:
        """``(stride, offset increment)`` of one launch of ``n`` elements."""
        blocks = min(self.max_blocks, (n + 255) // 256)
        stride = 256 * blocks
        inc = ((n - 1) // (stride * 4) + 1) * 4
        return stride, ((inc + 3) // 4) * 4

    def advance(self) -> List[Tuple[int, int, int, int]]:
        """One draw: ``[(begin, size, offset, stride)]`` per launch, the offset moved past it."""
        stride, inc = self._policy(self.numel)
        if self.numel <= _LEAF:
            out = [(0, self.numel, self.offset, stride)]
            self.offset += inc
            return out
        self.offset += inc                            # the whole-size call, before its halves
        out = []
        for b, n in self.leaves:
            stride, inc = self._policy(n)
            out.append((b, n, self.offset, stride))
            self.offset += inc
        return out

    def fill(self, launches, begin: int, out: torch.Tensor) -> torch.Tensor:
        """``out`` (contiguous float32, flat) <- elements ``[begin, begin + out.numel())`` of the draw."""
        from .distributed_noise_kernel import CONSTS, normal_block
        flat = out.view(-1)
        end = begin + flat.numel()
        for b, n, off, stride in launches:
            lo, hi = max(begin, b), min(end, b + n)
            if lo >= hi:
                continue
            cnt = hi - lo
            normal_block[((cnt + self.BLOCK - 1) // self.BLOCK,)](flat[lo - begin:], cnt, lo - b, off // 4,
                                                                 stride, self.seed, BLOCK=self.BLOCK, **CONSTS)
        return out


def _replica_matches(device) -> bool:
    """Two successive draws of the replica against ``torch.randn``, bit for bit, and the generator's offset after
    them. The draw is larger than ``4 * 256 * max_blocks`` numbers, so the launch runs on the capped number of
    blocks and every thread makes several Philox calls: all four outputs of a call (both Box-Muller pairs, sine
    and cosine) and the later calls' counters are compared, plus a short draw (one call per thread). Once per
    device per process; a few milliseconds."""
    try:
        g = torch.Generator(device=device)
        g.manual_seed(20231)
        probe = CudaNormalReplica((1,), 0, 0, device)
        cap = 4 * 256 * probe.max_blocks
        for shape in ((1, 2, 3, 5, 7, 11), (2 * cap + 1031,)):
            seed, off = _generator_offset(g)
            rep = CudaNormalReplica(shape, seed, off, device)
            for _ in range(2):
                ref = torch.randn(shape, generator=g, device=device, dtype=torch.float32)
                got = rep.fill(rep.advance(), 0, torch.empty(shape, device=device))
                if not torch.equal(ref, got):
                    return False
            if _generator_offset(g)[1] != rep.offset:
                return False
        return True
    except Exception as exc:  # no Triton, an unknown device, a changed kernel
        _LOG.warning("the slab noise replica is unavailable (%s); drawing whole tensors", exc)
        return False


_CHECKED = {}


class SlabNoise:
    """The rank's slab ``(1, n, d, *real_shape)`` of each successive ``torch.randn((1, n, d, *grid),
    generator=generator)``. ``draw`` (:data:`NOISE_DRAWS`) as the module says; :attr:`mode` is the one used."""

    def __init__(self, ops: SlabOps, n: int, generator: Optional[torch.Generator], device, dtype,
                 draw: str = "auto"):
        if draw not in NOISE_DRAWS:
            raise ValueError(f"draw must be one of {list(NOISE_DRAWS)}, got {draw!r}")
        self.ops, self.generator = ops, generator
        self.device, self.dtype = torch.device(device), dtype
        self.shape = (1, int(n), ops.ndim, *ops.grid)
        self.local_shape = (1, int(n), ops.ndim, *ops.real_shape)
        mode = "full"
        if ops.split and draw in ("auto", "slab"):
            usable = (self.device.type == "cuda" and dtype == torch.float32 and generator is not None
                      and generator.device.type == "cuda")
            if usable:
                key = str(self.device)
                if key not in _CHECKED:
                    _CHECKED[key] = _replica_matches(self.device)
                usable = _CHECKED[key]
            if usable:
                mode = "slab"
            elif draw == "slab":
                raise ValueError(
                    "draw='slab' needs a CUDA float32 run with a CUDA generator and a replica that matches "
                    "torch.randn on this device; draw='full' is exact everywhere")
        self.mode = mode
        self._replica = None
        if mode == "slab":
            seed, off = _generator_offset(generator)
            self._replica = CudaNormalReplica(self.shape, seed, off, self.device)

    def draw(self, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The next draw's slab, ``(1, n, d, *real_shape)``; written into ``out`` (contiguous, that shape, the dtype
        and device) where it is given, which is returned."""
        ops = self.ops
        if self.mode == "full":
            if out is not None and not ops.split:
                return torch.randn(self.shape, generator=self.generator, out=out)
            w = torch.randn(self.shape, generator=self.generator, device=self.device, dtype=self.dtype)
            if not ops.split:
                return w
            if out is not None:
                return out.copy_(w[:, :, :, ops.x0:ops.x1])
            return w[:, :, :, ops.x0:ops.x1].contiguous()
        launches = self._replica.advance()
        if out is None:
            out = torch.empty(self.local_shape, device=self.device, dtype=self.dtype)
        N = math.prod(ops.grid)
        plane = N // ops.grid[0]
        fields = self.shape[1] * self.shape[2]
        flat = out.view(fields, -1)
        for f in range(fields):
            self._replica.fill(launches, f * N + ops.x0 * plane, flat[f])
        return out

    def finish(self) -> None:
        """Leave the generator where the one-process draws would have left it."""
        if self._replica is not None:
            seed, _ = _generator_offset(self.generator)
            _set_generator_offset(self.generator, seed, self._replica.offset)

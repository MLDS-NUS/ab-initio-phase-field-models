"""One simulation box split over several processes, one per GPU: slab decomposition along ``x``.

Real space: every rank holds the ``x`` slab ``[x0, x1)`` of the grid, ``(..., nx, Gy, Gz)`` in three
dimensions and ``(..., nx, Gy)`` in two. Spectral space (the transposed layout): every rank holds all ``kx``
and the slab ``[y0, y1)`` of the second axis, ``(..., Gx, ny, Gzr)``; in two dimensions the second axis is the
half (rfft) axis, ``(..., Gx, nyr)``. Spectral tensors keep the index order of the single-process state
(batch, channels, then the mode axes), so every per-mode formula of :mod:`aipf.rollout.imex` applies to them
as written; only their memory order differs.

A forward transform is the real FFT over ``(y, z)`` on the ``x`` slab, one all-to-all that sends each rank its
``y`` slab, and the FFT over ``x``; the inverse runs the same steps backwards and scales once by ``1 / N``.
:meth:`SlabOps.rfft_many` and :meth:`SlabOps.irfft_many` move several fields in one all-to-all. The
conventions are :class:`aipf.spectral.SpectralOps`' exactly: the forward transform is unnormalised, the inverse
divides by ``N = prod(grid)``, the half axis is the last one, and the Nyquist masks and mode indices are its
buffers, sliced to the rank's modes.

With one process the operator set calls :class:`~aipf.spectral.SpectralOps` itself (``split=False``), so a
one-process run is the single-process scheme bit for bit; ``split=True`` forces the decomposed transforms with
one process, which is what a multi-process run computes.

:class:`SlabGroup` wraps the process group (none: one process); :func:`init_slab_group` starts one from the
environment ``torchrun`` sets."""
from __future__ import annotations

import math
from contextlib import contextmanager
from datetime import timedelta
from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from aipf.spectral import DC, TWO_PI, ops_ndim

__all__ = ["SlabGroup", "SlabOps", "SlabRunError", "init_slab_group", "split_sizes", "DEFAULT_TIMEOUT_S"]


def split_sizes(G: int, P: int) -> List[int]:
    """``G`` items over ``P`` ranks, contiguous and balanced: the first ``G % P`` ranks take one more."""
    G, P = int(G), int(P)
    if P < 1:
        raise ValueError(f"a decomposition needs at least one rank, got {P}")
    if G < P:
        raise ValueError(
            f"{G} planes cannot be split over {P} ranks: every rank needs at least one plane of the "
            f"real-space x axis and one of the spectral second axis")
    base, extra = divmod(G, P)
    return [base + (1 if r < extra else 0) for r in range(P)]


def _starts(sizes: Sequence[int]) -> List[int]:
    out, s = [], 0
    for n in sizes:
        out.append(s)
        s += n
    return out


class SlabRunError(RuntimeError):
    """Raised on every rank when another rank of the group failed (its own error is raised there)."""


def known_everywhere(exc: BaseException) -> BaseException:
    """``exc`` marked as an error every rank of the group already knows of, each rank raising its own (the
    rank's error, or :class:`SlabRunError` naming it): :meth:`SlabGroup.guard` re-raises it without reporting
    it to the other ranks, which are not waiting at a collective."""
    exc._slab_known_everywhere = True
    return exc


#: How long a collective waits for the other ranks before torch.distributed gives up (seconds); a rank that
#: fails is reported to the others at their next collective long before that.
DEFAULT_TIMEOUT_S = 600.0


class SlabGroup:
    """The processes one box is split over: ``torch.distributed``'s default group (or ``group``) when it is
    initialised, else this process alone; ``alone=True`` is this process alone in any case. Reductions of flags
    and small vectors run on ``device``.

    Failures are collective. With ``checked`` (the default), every collective is preceded by a one-integer
    all-reduce of a failure flag; :meth:`guard` turns an exception on one rank into that flag, so the other
    ranks, waiting at their next collective, raise :class:`SlabRunError` naming the failed rank and its error
    instead of waiting for the timeout. The check costs one small all-reduce and one host synchronisation per
    collective; ``checked=False`` drops it (a failure on one rank then leaves the others waiting until the
    process group's timeout)."""

    def __init__(self, group=None, device=None, *, alone: bool = False, checked: bool = True):
        if not alone and dist.is_available() and dist.is_initialized():
            self.pg = group
            self.rank = dist.get_rank(group)
            self.size = dist.get_world_size(group)
            self.backend = dist.get_backend(group)
        else:
            if group is not None:
                raise ValueError("a process group was given beside alone=True, or torch.distributed is "
                                 "not initialised")
            self.pg, self.rank, self.size, self.backend = None, 0, 1, None
        if device is None:
            device = (torch.device("cuda", torch.cuda.current_device())
                      if self.backend == "nccl" else torch.device("cpu"))
        self.device = torch.device(device)
        self.checked = bool(checked)

    @property
    def distributed(self) -> bool:
        return self.size > 1

    # -- failures -----------------------------------------------------------------------------------------

    def _check(self, failed: bool = False) -> None:
        """All-reduce the failure flag; raise :class:`SlabRunError` on the ranks that did not fail."""
        if self.size == 1 or not (self.checked or failed):
            return
        t = torch.tensor([1 if failed else 0], dtype=torch.int32, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.pg)
        if int(t.item()) and not failed:
            raise SlabRunError(self._failure_report(None))

    def _failure_report(self, exc: Optional[BaseException]) -> str:
        """Every rank's error (``None`` where it did not fail), gathered once a failure is known."""
        mine = None if exc is None else f"{type(exc).__name__}: {exc}"
        reports = [None] * self.size
        dist.all_gather_object(reports, mine, group=self.pg)
        failed = [f"rank {r}: {m}" for r, m in enumerate(reports) if m is not None]
        return "another rank of the slab group failed; " + "; ".join(failed)

    def fail(self, exc: BaseException) -> None:
        """Tell the other ranks (waiting at their next collective) that this rank failed with ``exc``."""
        if self.size > 1 and self.checked:
            self._check(failed=True)
            self._failure_report(exc)

    @contextmanager
    def guard(self):
        """Run the block; an exception in it is reported to the other ranks (:meth:`fail`) and re-raised."""
        try:
            yield self
        except SlabRunError:
            raise
        except Exception as exc:
            if not getattr(exc, "_slab_known_everywhere", False):
                self.fail(exc)
            raise

    # -- collectives ------------------------------------------------------------------------------------

    def all_reduce(self, t: torch.Tensor, op=None) -> torch.Tensor:
        """In place over the group (``op`` default sum); a no-op with one process."""
        if self.size > 1:
            self._check()
            dist.all_reduce(t, op=dist.ReduceOp.SUM if op is None else op, group=self.pg)
        return t

    def all_true(self, flag: bool) -> bool:
        """``flag`` on every rank."""
        if self.size == 1:
            return bool(flag)
        t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=self.device)
        self.all_reduce(t, dist.ReduceOp.MIN)
        return bool(t.item())

    def broadcast(self, t: torch.Tensor, src: int) -> torch.Tensor:
        """``t`` from rank ``src`` into every rank's ``t`` (in place)."""
        if self.size > 1:
            self._check()
            if t.is_complex():
                dist.broadcast(torch.view_as_real(t), src=src, group=self.pg)
            else:
                dist.broadcast(t, src=src, group=self.pg)
        return t

    def all_gather(self, t: torch.Tensor) -> List[torch.Tensor]:
        """Every rank's ``t`` (same shape on all ranks), in rank order."""
        if self.size == 1:
            return [t]
        self._check()
        real = torch.view_as_real(t) if t.is_complex() else t
        out = [torch.empty_like(real) for _ in range(self.size)]
        dist.all_gather(out, real.contiguous(), group=self.pg)
        return [torch.view_as_complex(o) if t.is_complex() else o for o in out]

    def _global(self, rank: int) -> int:
        """The rank in the default group of this group's rank ``rank`` (what ``dist.gather`` takes as ``dst``)."""
        return rank if self.pg is None else dist.get_global_rank(self.pg, rank)

    def gather(self, t: torch.Tensor, dst: int = 0) -> Optional[List[torch.Tensor]]:
        """Every rank's ``t`` (same shape on all ranks) on rank ``dst`` in rank order, ``None`` on the others,
        which hold nothing more than their own ``t``."""
        if self.size == 1:
            return [t]
        self._check()
        real = torch.view_as_real(t) if t.is_complex() else t
        out = [torch.empty_like(real) for _ in range(self.size)] if self.rank == dst else None
        dist.gather(real.contiguous(), out, dst=self._global(dst), group=self.pg)
        if out is None:
            return None
        return [torch.view_as_complex(o) if t.is_complex() else o for o in out]

    def all_to_all(self, recv: torch.Tensor, send: torch.Tensor, recv_counts: Sequence[int],
                   send_counts: Sequence[int]) -> torch.Tensor:
        """``send`` (1-D, ``send_counts[s]`` elements for rank ``s`` in rank order) into ``recv`` (1-D,
        ``recv_counts[s]`` from rank ``s``); complex tensors travel as their real views."""
        if send.is_complex():
            send, recv_v = torch.view_as_real(send), torch.view_as_real(recv)
        else:
            recv_v = recv
        self._check()
        dist.all_to_all_single(recv_v, send, output_split_sizes=list(recv_counts),
                               input_split_sizes=list(send_counts), group=self.pg)
        return recv

    def all_gather_objects(self, obj) -> list:
        """Every rank's picklable ``obj`` on every rank (rank order)."""
        if self.size == 1:
            return [obj]
        self._check()
        out = [None] * self.size
        dist.all_gather_object(out, obj, group=self.pg)
        return out

    def gather_objects(self, obj, dst: int = 0) -> Optional[list]:
        """Every rank's picklable ``obj`` on rank ``dst`` (rank order), ``None`` elsewhere."""
        if self.size == 1:
            return [obj]
        self._check()
        out = [None] * self.size if self.rank == dst else None
        dist.gather_object(obj, out, dst=self._global(dst), group=self.pg)
        return out

    def barrier(self) -> None:
        if self.size > 1:
            self._check()
            dist.barrier(group=self.pg)

    def same_everywhere(self, what: str, value) -> None:
        """Raise the same :class:`ValueError` on every rank unless every rank passed an equal ``value`` (a
        dict of picklable entries): the ranks would otherwise wait in collectives that only some of them
        make."""
        values = self.all_gather_objects(value)
        if all(v == values[0] for v in values[1:]):
            return
        keys = sorted({k for v in values for k in v})
        differ = [f"{k}: " + ", ".join(f"rank {r} {v.get(k)!r}" for r, v in enumerate(values))
                  for k in keys if any(v.get(k) != values[0].get(k) for v in values)]
        raise ValueError(f"{what}: every rank must pass the same arguments; they differ in "
                         + "; ".join(differ))


def init_slab_group(backend: Optional[str] = None, timeout_s: float = DEFAULT_TIMEOUT_S,
                    local_rank: Optional[int] = None) -> SlabGroup:
    """Start ``torch.distributed`` from the launcher's environment (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``,
    ``MASTER_ADDR``, ``MASTER_PORT``, as ``torchrun`` sets them) unless it is running, and return the group.
    NCCL with one GPU per process (``cuda:local_rank``; by default the launcher's local rank) when CUDA is
    available, gloo on the CPU otherwise. ``timeout_s`` (default :data:`DEFAULT_TIMEOUT_S`, ten minutes) is how
    long a collective waits for the other ranks before the run is aborted; work that one rank does alone
    between collectives (writing frames, say) must take less than that."""
    if not dist.is_initialized():
        if backend is None:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        kw = {"timeout": timedelta(seconds=float(timeout_s))}
        if backend == "nccl":
            if local_rank is None:
                local_rank = dist.get_node_local_rank()
            device = torch.device("cuda", int(local_rank))
            torch.cuda.set_device(device)
            dist.init_process_group("nccl", device_id=device, **kw)
            return SlabGroup(device=device)
        dist.init_process_group(backend, **kw)
    return SlabGroup()


class SlabOps:
    """:class:`aipf.spectral.SpectralOps` (or ``SpectralOps2D``) on a grid split over a :class:`SlabGroup`.

    ``full`` is the single-process operator set of the whole grid (its buffers, dtype and ``nyquist_mask``
    are this one's); ``group`` the processes. ``grid`` is the whole grid (so ``N = prod(grid)`` reads as in the
    single-process code); ``real_shape`` and ``mode_shape`` are this rank's slab of real space and of the
    half spectrum. ``split`` (default: more than one process) runs the decomposed transforms; with
    ``split=False`` every method is ``full``'s own."""

    def __init__(self, full, group: Optional[SlabGroup] = None, *, split: Optional[bool] = None):
        self.full = full
        self.group = group if group is not None else SlabGroup()
        self.ndim = ops_ndim(full)
        self.grid = tuple(int(g) for g in full.grid)
        self.n_species = int(full.n_species)
        self.nyquist_mask = full.nyquist_mask
        P, r = self.group.size, self.group.rank
        self.split = (P > 1) if split is None else bool(split)
        if P > 1 and not self.split:
            raise ValueError("split=False is the one-process path; a group of several processes splits")
        Gx = self.grid[0]
        # The second axis of the spectrum: full in 3D (the half axis is z), the half axis itself in 2D.
        self.half = (self.grid[2] // 2 + 1) if self.ndim == 3 else (self.grid[1] // 2 + 1)
        self.second = self.grid[1] if self.ndim == 3 else self.half
        self.x_sizes = split_sizes(Gx, P) if self.split else [Gx]
        self.y_sizes = split_sizes(self.second, P) if self.split else [self.second]
        self.x_starts, self.y_starts = _starts(self.x_sizes), _starts(self.y_sizes)
        rr = r if self.split else 0
        self.x0, self.nx = self.x_starts[rr], self.x_sizes[rr]
        self.y0, self.ny = self.y_starts[rr], self.y_sizes[rr]
        self.x1, self.y1 = self.x0 + self.nx, self.y0 + self.ny
        if self.ndim == 3:
            self.real_shape = (self.nx, self.grid[1], self.grid[2])
            self.mode_shape = (Gx, self.ny, self.half)
        else:
            self.real_shape = (self.nx, self.grid[1])
            self.mode_shape = (Gx, self.ny)
        #: The rank whose modes hold ``k = 0``: the one with ``y0 == 0``.
        self.dc_rank = 0
        self.owns_dc = (self.y0 == 0)
        self.n_local = math.prod(self.real_shape)
        #: Whether the transforms keep their exchange buffers and reuse them (:meth:`_exchange_buffer`) rather than
        #: allocating them per transform.
        self.reuse_exchange = False
        self._exchange_buffers: dict = {}
        self._load_buffers()

    # -- buffers ------------------------------------------------------------------------------------------

    def _load_buffers(self) -> None:
        f = self.full
        ys = slice(self.y0, self.y1)
        self.NX, self.MX_ODD = f.NX, f.MX_ODD
        if self.ndim == 3:
            self.NY, self.MY_ODD = f.NY[:, ys, :], f.MY_ODD[:, ys, :]
            self.NZ, self.MZ_ODD, self.MULT = f.NZ, f.MZ_ODD, f.MULT
            self.Gzr = f.Gzr
        else:
            self.NY, self.MY_ODD = f.NY[:, ys], f.MY_ODD[:, ys]
            self.MULT = f.MULT[..., ys]
            self.Gyr = f.Gyr

    def to(self, device) -> "SlabOps":
        self.full = self.full.to(device)
        self._load_buffers()
        return self

    @property
    def device(self):
        return self.NX.device

    # -- k-space: SpectralOps' formulas on this rank's modes -----------------------------------------------

    def k_axes(self, boxes: torch.Tensor):
        """Per-sample angular wavenumbers on this rank's modes, each ``(B, 1, *mode_shape)``."""
        if not self.split:
            return self.full.k_axes(boxes)
        B = boxes.shape[0]
        L = boxes.to(self.NX.dtype) if boxes.dtype != self.NX.dtype else boxes
        inv = TWO_PI / L
        shape = (B, 1, *self.mode_shape)
        ones = (1,) * (self.ndim + 1)
        kx = (self.NX * inv[:, 0].view(B, *ones)).expand(shape)
        ky = (self.NY * inv[:, 1].view(B, *ones)).expand(shape)
        if self.ndim == 2:
            return kx, ky
        kz = (self.NZ * inv[:, 2].view(B, *ones)).expand(shape)
        return kx, ky, kz

    def k2(self, boxes: torch.Tensor) -> torch.Tensor:
        ks = self.k_axes(boxes)
        if self.ndim == 3:
            kx, ky, kz = ks
            return kx * kx + ky * ky + kz * kz
        kx, ky = ks
        return kx * kx + ky * ky

    def band_mask(self, boxes: torch.Tensor, k_max: float) -> torch.Tensor:
        k2 = self.k2(boxes)
        return (k2 > 0) & (k2 <= k_max * k_max)

    def sigma_filter(self, boxes: torch.Tensor, sigma: float) -> torch.Tensor:
        return torch.exp(-self.k2(boxes) * (sigma * sigma / 2.0))

    def grad_hat(self, f_hat, *ks):
        if self.ndim == 3:
            kx, ky, kz = ks
            return (1j * (kx * self.MX_ODD) * f_hat,
                    1j * (ky * self.MY_ODD) * f_hat,
                    1j * (kz * self.MZ_ODD) * f_hat)
        kx, ky = ks
        return (1j * (kx * self.MX_ODD) * f_hat,
                1j * (ky * self.MY_ODD) * f_hat)

    def div_hat(self, *args):
        if self.ndim == 3:
            Jx_hat, Jy_hat, Jz_hat, kx, ky, kz = args
            return 1j * (kx * self.MX_ODD * Jx_hat
                         + ky * self.MY_ODD * Jy_hat
                         + kz * self.MZ_ODD * Jz_hat)
        Jx_hat, Jy_hat, kx, ky = args
        return 1j * (kx * self.MX_ODD * Jx_hat
                     + ky * self.MY_ODD * Jy_hat)

    def laplacian(self, f_hat: torch.Tensor, k2: torch.Tensor) -> torch.Tensor:
        return -k2 * f_hat

    # -- the k = 0 mode ------------------------------------------------------------------------------------

    def dc_local(self, f_hat: torch.Tensor) -> Optional[torch.Tensor]:
        """A copy of ``f_hat[DC]`` on the rank that holds ``k = 0``; ``None`` elsewhere (no communication)."""
        return f_hat[DC[self.ndim]].clone() if self.owns_dc else None

    def dc_values(self, f_hat: torch.Tensor) -> torch.Tensor:
        """``f_hat[DC]`` (shape ``(B, C)``) on every rank, sent from the rank that holds it."""
        at = DC[self.ndim]
        if not self.split:
            return f_hat[at].clone()
        shape = f_hat.shape[:-self.ndim]
        out = (f_hat[at].clone() if self.owns_dc
               else torch.empty(shape, dtype=f_hat.dtype, device=f_hat.device))
        return self.group.broadcast(out.contiguous(), self.dc_rank)

    def set_dc(self, f_hat: torch.Tensor, value) -> torch.Tensor:
        """``f_hat[DC] = value`` on the rank that holds ``k = 0`` (in place); ``f_hat`` back."""
        if self.owns_dc:
            f_hat[DC[self.ndim]] = value
        return f_hat

    # -- transforms ------------------------------------------------------------------------------------------

    def rfft(self, f: torch.Tensor) -> torch.Tensor:
        """``(..., *real_shape)`` real -> ``(..., *mode_shape)`` complex, unnormalised."""
        if not self.split:
            return self.full.rfft(f)
        return self.rfft_many([f])[0]

    def irfft(self, f_hat: torch.Tensor) -> torch.Tensor:
        """``(..., *mode_shape)`` -> ``(..., *real_shape)`` real, divided by ``N``."""
        if not self.split:
            return self.full.irfft(f_hat)
        return self.irfft_many([f_hat])[0]

    def rfft_many(self, fields: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """:meth:`rfft` of each field; with ``split`` all of them in one all-to-all."""
        if not self.split:
            return [self.full.rfft(f) for f in fields]
        return self._forward(list(fields))

    def irfft_many(self, spectra: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """:meth:`irfft` of each spectrum; with ``split`` all of them in one all-to-all."""
        if not self.split:
            return [self.full.irfft(f) for f in spectra]
        return self._inverse(list(spectra))

    def _exchange_buffer(self, kind: str, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
        """A 1-D buffer of ``numel`` elements for a transform's all-to-all (``kind`` ``"send"`` or ``"recv"``): a new
        tensor, or with :attr:`reuse_exchange` the first ``numel`` elements of one buffer kept per kind (made anew
        where it is smaller). Kept buffers serve a step captured in a CUDA graph: the caching allocator frees a
        tensor a collective used on its own stream only once the capture ends, so buffers made per transform would
        all stay in the graph's memory at once. Reuse follows the stream order: a collective starts after the work
        queued before it on the current stream, and the current stream waits for the collective."""
        if not self.reuse_exchange:
            return torch.empty(numel, dtype=dtype, device=device)
        held = self._exchange_buffers.get(kind)
        if held is None or held.numel() < numel or held.dtype != dtype or held.device != torch.device(device):
            self._exchange_buffers.pop(kind, None)
            held = self._exchange_buffers[kind] = torch.empty(numel, dtype=dtype, device=device)
        return held[:numel]

    def _exchange(self, send: torch.Tensor, recv: torch.Tensor, send_counts, recv_counts) -> torch.Tensor:
        if self.group.size == 1:
            return send
        return self.group.all_to_all(recv, send, recv_counts, send_counts)

    def _forward(self, fields: List[torch.Tensor]) -> List[torch.Tensor]:
        """(y, z) real FFT on the x slab, all-to-all to y slabs, x FFT. The send block for rank ``s`` is
        ``(nx, C, Gzr, ny_s)`` (3D) or ``(nx, C, nyr_s)`` (2D): x outermost, so the received blocks stack into
        ``(Gx, ...)``, which the x FFT reads in place."""
        d = self.ndim
        leads = [f.shape[:-d] for f in fields]
        counts = [math.prod(l) for l in leads]
        C = sum(counts)
        nx, Gx, P = self.nx, self.grid[0], len(self.y_sizes)
        rest = self.real_shape[1:]
        tail = (self.half,) if d == 3 else ()          # Gzr, the axis after y in 3D
        dev = fields[0].device
        cplx = torch.complex128 if fields[0].dtype == torch.float64 else torch.complex64
        T = math.prod(tail)
        send_counts = [nx * C * T * n for n in self.y_sizes]
        send = self._exchange_buffer("send", sum(send_counts), cplx, dev)
        offs = _starts(send_counts)
        c0 = 0
        for f, c in zip(fields, counts):
            x = f.reshape(c, *self.real_shape)
            if d == 3:
                a = torch.fft.rfftn(x, dim=(-2, -1))                   # (c, nx, Gy, Gzr)
            else:
                a = torch.fft.rfft(x, dim=-1)                          # (c, nx, Gyr)
            for s in range(P):
                ys = slice(self.y_starts[s], self.y_starts[s] + self.y_sizes[s])
                blk = send[offs[s]:offs[s] + send_counts[s]].view(nx, C, *tail, self.y_sizes[s])
                if d == 3:
                    blk[:, c0:c0 + c].copy_(a[:, :, ys, :].permute(1, 0, 3, 2))
                else:
                    blk[:, c0:c0 + c].copy_(a[:, :, ys].permute(1, 0, 2))
            del a
            c0 += c
        ny = self.ny
        recv_counts = [n * C * T * ny for n in self.x_sizes]
        recv = self._exchange_buffer("recv", sum(recv_counts), cplx, dev) if self.group.size > 1 else None
        recv = self._exchange(send, recv, send_counts, recv_counts)
        del send
        out = torch.fft.fft(recv.view(Gx, C * T * ny), dim=0)       # memory (C, [Gzr,] ny, Gx)
        del recv
        out = out.view(Gx, C, *tail, ny)
        out = out.permute(1, 0, 3, 2) if d == 3 else out.permute(1, 0, 2)   # (C, Gx, ny[, Gzr])
        res, c0 = [], 0
        for lead, c in zip(leads, counts):
            res.append(out[c0:c0 + c].reshape(*lead, *self.mode_shape))
            c0 += c
        return res

    def _inverse(self, spectra: List[torch.Tensor]) -> List[torch.Tensor]:
        """x inverse FFT on the y slab, all-to-all back to x slabs, inverse (y, z) real FFT, one ``1 / N``.
        The send block for rank ``r`` is ``(ny, [Gzr,] C, nx_r)``: y outermost, so the received blocks stack
        into ``(Gy, [Gzr,] C, nx)``, the layout the (y, z) transform reads and writes without a copy."""
        d = self.ndim
        leads = [f.shape[:-d] for f in spectra]
        counts = [math.prod(l) for l in leads]
        C = sum(counts)
        Gx, ny, P = self.grid[0], self.ny, len(self.x_sizes)
        tail = (self.half,) if d == 3 else ()
        T = math.prod(tail)
        dev = spectra[0].device
        cplx = spectra[0].dtype
        send_counts = [ny * T * C * n for n in self.x_sizes]
        send = self._exchange_buffer("send", sum(send_counts), cplx, dev)
        offs = _starts(send_counts)
        c0 = 0
        for f, c in zip(spectra, counts):
            b = torch.fft.ifft(f.reshape(c, *self.mode_shape), dim=1, norm="forward")  # unscaled
            for s in range(P):
                xs = slice(self.x_starts[s], self.x_starts[s] + self.x_sizes[s])
                blk = send[offs[s]:offs[s] + send_counts[s]].view(ny, *tail, C, self.x_sizes[s])
                if d == 3:
                    blk[:, :, c0:c0 + c].copy_(b[:, xs, :, :].permute(2, 3, 0, 1))
                else:
                    blk[:, c0:c0 + c].copy_(b[:, xs, :].permute(2, 0, 1))
            del b
            c0 += c
        nx = self.nx
        recv_counts = [n * T * C * nx for n in self.y_sizes]
        recv = self._exchange_buffer("recv", sum(recv_counts), cplx, dev) if self.group.size > 1 else None
        recv = self._exchange(send, recv, send_counts, recv_counts)
        del send
        N = math.prod(self.grid)
        if d == 3:
            Gy, Gz = self.grid[1], self.grid[2]
            r = torch.fft.irfftn(recv.view(Gy, self.half, C * nx), s=(Gy, Gz), dim=(0, 1),
                                 norm="forward")                     # (Gy, Gz, C*nx)
            r = r.permute(2, 0, 1)
        else:
            Gy = self.grid[1]
            r = torch.fft.irfft(recv.view(self.half, C * nx), n=Gy, dim=0, norm="forward")
            r = r.permute(1, 0)
        del recv
        r = r.mul_(1.0 / N).reshape(C, *self.real_shape)
        res, c0 = [], 0
        for lead, c in zip(leads, counts):
            res.append(r[c0:c0 + c].reshape(*lead, *self.real_shape))
            c0 += c
        return res

    # -- reductions over the whole grid ---------------------------------------------------------------------

    def mean_cells(self, f: torch.Tensor) -> torch.Tensor:
        """The mean over the grid's cells of a real field ``(..., *real_shape)``: ``f.mean`` over the spatial
        axes with one process; with ``split`` each rank's sum (in ``f``'s dtype, as ``mean`` accumulates),
        summed over the ranks in float64, over ``N``."""
        dims = tuple(range(-self.ndim, 0))
        if not self.split:
            return f.mean(dim=dims)
        s = f.sum(dim=dims).to(torch.float64)
        self.group.all_reduce(s)
        return (s / math.prod(self.grid)).to(f.dtype)

    def all_true(self, flag) -> bool:
        """``flag`` (a bool or a 0-d tensor) on every rank."""
        return self.group.all_true(bool(flag))

    # -- moving whole fields ----------------------------------------------------------------------------------

    def local_real(self, f: torch.Tensor) -> torch.Tensor:
        """This rank's ``x`` slab of a whole real field ``(..., Gx, ...)``."""
        if not self.split:
            return f
        return f[(Ellipsis, slice(self.x0, self.x1)) + (slice(None),) * (self.ndim - 1)]

    def local_modes(self, f_hat: torch.Tensor) -> torch.Tensor:
        """This rank's modes of a whole half spectrum ``(..., Gx, Gy, Gzr)`` (2D ``(..., Gx, Gyr)``)."""
        if not self.split:
            return f_hat
        if self.ndim == 3:
            return f_hat[..., self.y0:self.y1, :]
        return f_hat[..., self.y0:self.y1]

    def _gather(self, t: torch.Tensor, sizes, axis: int, dst: Optional[int] = None) -> Optional[torch.Tensor]:
        """Concatenate every rank's ``t`` along ``axis`` (ranks hold ``sizes[r]`` along it), on every rank, or with
        ``dst`` on that rank only (``None`` on the others)."""
        pad = max(sizes) - t.shape[axis]
        if pad:
            shape = list(t.shape)
            shape[axis] = pad
            t = torch.cat([t, torch.zeros(shape, dtype=t.dtype, device=t.device)], dim=axis)
        parts = self.group.all_gather(t.contiguous()) if dst is None else self.group.gather(t.contiguous(), dst)
        if parts is None:
            return None
        return torch.cat([p.narrow(axis, 0, n) for p, n in zip(parts, sizes)], dim=axis)

    def gather_modes(self, f_hat: torch.Tensor, dst: Optional[int] = None) -> Optional[torch.Tensor]:
        """The whole half spectrum from every rank's modes, on every rank, or with ``dst`` on that rank only
        (``None`` on the others, which then hold no copy of the whole)."""
        if not self.split or self.group.size == 1:
            return f_hat
        axis = f_hat.dim() - (2 if self.ndim == 3 else 1)
        return self._gather(f_hat, self.y_sizes, axis, dst)

    def gather_real(self, f: torch.Tensor) -> torch.Tensor:
        """The whole real field from every rank's ``x`` slab, on every rank."""
        if not self.split or self.group.size == 1:
            return f
        return self._gather(f, self.x_sizes, f.dim() - self.ndim)

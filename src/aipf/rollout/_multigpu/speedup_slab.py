"""SpeedUpSPDE's per-step physics on one rank's slab of a box split over several GPUs (internal: what
:class:`aipf.rollout.SpeedUpSPDE` runs for ``n_gpus > 1`` and one box, or with ``cell_chunk``).

:func:`rollout_speedup_slab` is the slab time loop (:func:`.distributed_imex.rollout_imex_slab`: the scheme of
:func:`aipf.rollout.imex.rollout_imex` on a slab-decomposed grid, with the distributed transforms, the slab noise
and the reductions over the ranks) stepping with :class:`SpeedUpSlabPhysics`, which on each rank's slab does what
SpeedUpSPDE's fused right-hand side does on the whole grid:

- ``mu_loc`` and ``M`` from one per-cell function (the ``cell_fn`` hook of :mod:`aipf.rollout.speedup`: the cell
  kernels of :mod:`aipf.rollout.cell_kernels`, or the model's own ``f_local.mu_pointwise``), the ``M`` the step
  hands to both the drift and the noise; where the function gives no ``M``, the model's ``mobility`` on runs of
  ``x`` planes;
- the drift ``div(M grad(mu_loc + W * rho))`` by :class:`~aipf.rollout.speedup.FusedDrift` on the slab's
  operator set, the gradient directions and the flux directions each moved in one all-to-all; with noise
  evaluated at the start of the step (``noise_eval="ito"``) the flux and the noise field are written into one
  buffer, which goes to Fourier space in one transform (``drift_and_noise``);
- the per-cell products (the flux ``M grad(mu)``, the noise field ``amp L w`` with ``L L^T = M + 1e-12 I``) by
  :mod:`aipf.rollout.cell_matrix`, as the engine runs them: its generated kernels where
  :func:`~aipf.rollout.cell_matrix.matrix_ops_rule` takes them on every rank, else the batched ``cholesky_ex``
  and ``einsum`` products (``stats["matrix_ops"]`` and ``stats["matrix_ops_why"]``). A failed noise factor waits
  on the device, with no host synchronisation in the step: the loop calls :meth:`SpeedUpSlabPhysics.begin_step`
  at each step's start and :meth:`SpeedUpSlabPhysics.raise_failures` before a refresh of the stabiliser, at each
  saved frame and at the end, which raises the engine's ``LinAlgError`` (the first failing cell in C order of
  the whole grid, the step) on the rank whose slab holds it, and :class:`~.distributed.SlabRunError` naming it
  on the other ranks, at the same call.

The fused form is the model's drift only for a :class:`~aipf.functional.nonlocal_kernel.NonlocalKernel` whose
``forward``, ``mobility`` and chemical potential are the class's own (SpeedUpSPDE's ``rhs="auto"`` rule); any
other model is refused, since its ``forward`` and ``mobility`` need the whole grid. ``cell_fn`` chooses the
per-cell function by SpeedUpSPDE's rule (:func:`aipf.rollout.speedup.auto_cell_kernel`; no timing, so a run's
bits depend on its inputs alone); ``"kernel"`` and ``"model"`` force one, or a callable with the hook's
contract. ``stats`` receives ``cell_fn`` and ``cell_fn_auto`` as :attr:`SpeedUpSPDE.info` does. A function other
than the model's own is checked once against it on the initial state (the drift to 1e-4 of the largest drift in
float32): a sanity check that catches a wrong function, not a proof that the scheme is unchanged (that rests on
the cell kernels' own unit tests and on the tests' reference slab physics).

With one process the frames are SpeedUpSPDE's for a batch of one with the same per-cell function, bit for bit
where both project the state the same way (the floor; the trust-domain projection's edge distances round
differently on the CPU, as between SpeedUpSPDE and ``rollout_imex``) and refresh a ``"bound"`` stabiliser with
exact eigenvalues (SpeedUpSPDE's ``bound_eig="exact"``); with several, they agree with one process at float32
round-off (the per-cell work is independent of the slab, so the transforms and the reductions are what can
differ). ``cell_chunk`` bounds the memory of the per-cell evaluation.

A per-cell ``kBT`` (``kbt_field``) and an external potential (``v_ext``) are read as SpeedUpSPDE's fused path
reads them: the per-cell function is handed this rank's cells of the ``kBT`` field (``cell_kbt``, the slots of
the cell kernel's chemical potential built from it), and ``v_ext`` is added to its ``mu_loc`` out of place,
for each run of planes; the loop scales each cell's noise draw and takes the field's mean ``kBT``
(:func:`~.distributed_imex.rollout_imex_slab`). A per-cell hook (a callable ``cell_fn``) is handed one ``kBT`` per
box and refuses both fields.

``precision`` (:data:`aipf.rollout.speedup.PRECISION_MODES`) builds the cell kernel with SpeedUpSPDE's products:
``"fp32"`` as above; ``"tf32x3"`` and ``"fp16"`` need a float32 state on CUDA and ``cell_fn`` ``"auto"`` or
``"kernel"``, and the kernel's ``mu_loc`` and ``M`` must agree with the model's own functions on the initial
state within :data:`aipf.rollout.speedup.PRECISION_CHECK_RTOL` of that mode (over every rank's cells, at each
cell's ``kBT``); ``stats["cell_fn_check"]`` records the agreement. Such a run never falls back to float32."""
from __future__ import annotations

import math
from functools import partial
from typing import Optional

import torch

from aipf.spectral import CHANNEL_SECOND, DC, k_squared

from .. import cell_matrix
from .distributed import SlabOps, SlabRunError, known_everywhere
from .distributed_imex import rollout_imex_slab
from .distributed_physics import SlabPhysics
from ..speedup import (_KERNEL_MATMUL, FUSED_CHECK_RTOL, PRECISION_CHECK_RTOL, PRECISION_MODES, FusedDrift,
                       _external_cell_fn, auto_cell_kernel, cell_fn_rule, fused_form_refusal, kernel_refusal,
                       model_cell_fn, noise_factor_message, noise_output)

__all__ = ["SpeedUpSlabPhysics", "rollout_speedup_slab", "SLAB_CELL_FN_MODES"]

#: What ``cell_fn`` may name (besides a callable).
SLAB_CELL_FN_MODES = ("auto", "kernel", "model")

#: The noise factors of a step, in the order the loop takes them: the step's mobility, then (with a
#: ``noise_eval`` predictor) the mobility at the predicted state.
_FACTORS = ("chol", "chol_pred")

#: The step a rank without a failed noise factor reports to the others (after every real step).
_NO_FAILURE = 2 ** 62


class SpeedUpSlabPhysics(SlabPhysics):
    """:class:`~.distributed_physics.SlabPhysics` with SpeedUpSPDE's per-cell function and fused drift on
    ``ops``' slab."""

    reads_pointwise_fields = True

    def __init__(self, model, ops: SlabOps, *, cell_chunk: Optional[int] = None, cell_fn="auto",
                 precision: str = "fp32"):
        # built inside the loop's clamp_rho guard, which replaces model.mobility on the instance: the model's
        # form is checked before (rollout_speedup_slab)
        super().__init__(model, ops, cell_chunk=cell_chunk)
        _check_physics_options(cell_fn, precision)
        if not hasattr(model, "kB"):
            raise ValueError(f"{type(model).__name__} has no kB: the per-cell function reads kBT = model.kB * T")
        self.cell_fn_req = cell_fn
        self.precision = precision
        self.fn = None
        self.kind: Optional[str] = None
        self.info: dict = {}
        self._held = None
        self._fused_key = None
        self._fused: Optional[FusedDrift] = None
        #: the per-cell products' implementation (cell_matrix), settled by prepare
        self.matrix_ops, self.matrix_ops_why = "torch", None
        # the noise factors' failures, kept on the device: the step and the factor of the step (begin_step), what
        # the last factor reported, and per factor (_FACTORS) the first failure as (step, global cell, code)
        self._step, self._factor = 0, 0
        self._fail: Optional[cell_matrix.CellFailures] = None
        self._failed: Optional[dict] = None

    # -- the per-cell function ---------------------------------------------------------------------------

    def _cells(self, fn, rho: torch.Tensor, T: torch.Tensor, *, v: bool = True):
        """``fn`` on the slab, in runs of whole ``x`` planes of at most ``cell_chunk`` cells, with the run's
        fields as SpeedUpSPDE's fused path reads them: each run's cells of the per-cell kBT handed to ``fn`` as
        ``cell_kbt`` (where one is given), then those of ``v_ext`` added to its ``mu_loc`` out of place
        (``v=False``: not added)."""
        kBT = self.model.kB * T
        kbt, V = self.kbt_rows, (self.v_rows if v else None)
        shape, n, second = self.ops.real_shape, self.n, CHANNEL_SECOND[self.ndim]
        runs = self._plane_runs()
        if len(runs) == 1:
            mu, M = fn(rho, kBT, T, **({} if kbt is None else {"cell_kbt": kbt}))
            if V is not None:
                # (cells, n) seen as (1, n, *slab): the layout the engine adds the potential in
                mu = mu + V.view(1, *shape, n).permute(*second)
            return mu, M
        plane = math.prod(shape[1:])
        mu = torch.empty_like(rho)
        M = None
        for i0, i1 in runs:
            r0, r1 = i0 * plane, i1 * plane
            m, Mc = fn(rho[:, :, i0:i1].contiguous(), kBT, T,
                       **({} if kbt is None else {"cell_kbt": kbt[r0:r1]}))
            if V is not None:
                m = m + V[r0:r1].view(1, i1 - i0, *shape[1:], n).permute(*second)
            mu[:, :, i0:i1] = m
            if Mc is not None:
                if M is None:
                    M = torch.empty((rho.shape[0], self.n, self.n, *rho.shape[2:]), dtype=Mc.dtype,
                                    device=Mc.device)
                M[:, :, :, i0:i1] = Mc
        return mu, M

    def _drift_op(self, boxes: torch.Tensor, cplx: torch.dtype) -> FusedDrift:
        """The fused drift's spectral part on this rank's modes, built again only when the box changes."""
        key = (tuple(boxes.reshape(-1).tolist()), cplx, self.matrix_ops)
        if self._fused is not None and self._fused_key == key:
            return self._fused
        model, ops, ndim = self.model, self.ops, self.ndim
        ks = ops.k_axes(boxes)
        kmag = torch.sqrt(k_squared(ks))[:, 0]
        W = model.kernel.w_hat(kmag, grid=ops.grid, boxes=boxes)
        if tuple(W.shape[1:1 + ndim]) != tuple(kmag.shape[1:]):
            # an evaluator that reads the geometry fills every mode of the grid
            W = ops.local_modes(W.movedim((-2, -1), (1, 2))).movedim((1, 2), (-2, -1))
        masks = (ops.MX_ODD, ops.MY_ODD, getattr(ops, "MZ_ODD", None))[:ndim]
        km = [k * m for k, m in zip(ks, masks)]
        dc_mask = torch.zeros((1, 1, *ops.mode_shape), dtype=torch.bool)
        if ops.owns_dc:
            dc_mask[DC[ndim]] = True
        dev = kmag.device
        centre = getattr(model, "kernel_centre", None)
        real = kmag.dtype
        self._fused = FusedDrift(ops, W.to(cplx), km, None if centre is None else centre.to(device=dev, dtype=real),
                                 dc_mask.to(dev), self.matrix_ops)
        self._fused_key = key
        return self._fused

    def _drift_with(self, fn, rho_hat, rho, boxes, T, mu=None, M=None):
        if mu is None:
            mu, M = self._cells(fn, rho, T)
        if M is None:
            M = SlabPhysics.mobility(self, rho, T)
        fd = self._drift_op(boxes, rho_hat.dtype)
        N = math.prod(self.ops.grid)
        J = fd.flux(rho_hat, mu, M)
        return fd.div(self.ops.rfft(J) / N)

    def _global_max(self, t: torch.Tensor) -> float:
        import torch.distributed as dist
        v = t.abs().max().to(torch.float64).reshape(1)
        if self.ops.split and self.ops.group.size > 1:
            v = v.to(self.ops.group.device)
            self.ops.group.all_reduce(v, dist.ReduceOp.MAX)
        return float(v.item())

    def _on_every_rank(self, flag: bool) -> bool:
        v = torch.tensor([1.0 if flag else 0.0], dtype=torch.float64)
        if self.ops.split and self.ops.group.size > 1:
            import torch.distributed as dist
            v = v.to(self.ops.group.device)
            self.ops.group.all_reduce(v, dist.ReduceOp.MIN)
        return bool(v.item() > 0.5)

    def prepare(self, rho_hat: torch.Tensor, boxes: torch.Tensor, T: torch.Tensor) -> None:
        """Choose the per-cell function (``"auto"``: SpeedUpSPDE's rule, where the kernel builds and runs on every
        rank) and check one other than the model's own against it on the initial state; every rank makes the same
        choice."""
        model, ops = self.model, self.ops
        N = math.prod(ops.grid)
        rho = ops.irfft(rho_hat * N)
        self._prepare_matrix_ops(rho)
        req = self.cell_fn_req
        model_fn = model_cell_fn(model, self.ndim, mobility=False)
        if callable(req) and (self.kbt_rows is not None or self.v_rows is not None):
            raise ValueError("cell_fn: a per-cell hook is handed one kBT per box, not a per-cell kBT or an external "
                             "potential; use cell_fn='auto', 'kernel' or 'model'")
        if self.precision != "fp32":
            self._prepare_reduced(rho, T, model_fn)
            return
        why = None
        if callable(req):
            kind, fn = "callable", req
        elif req == "model":
            kind, fn = "model", model_fn
        elif req == "kernel":
            kern = None
            if rho.device.type == "cuda" and rho.dtype == torch.float32:
                kern = _external_cell_fn(model, self.floor)
            if kern is None:
                raise ValueError(f"cell_fn='kernel': no cell kernel for {type(model).__name__}: "
                                 f"{kernel_refusal(model, rho.device, rho.dtype)}; use cell_fn='model'")
            kind, fn = "cell_kernels", kern
        else:
            kern = None
            if rho.device.type == "cuda" and rho.dtype == torch.float32:
                kern, why = auto_cell_kernel(model, self.floor)
                if kern is not None:
                    try:
                        self._cells(kern, rho, T)          # a failed launch shows here, before any collective
                    except (RuntimeError, OSError) as exc:
                        kern, why = None, f"the cell kernel failed to run: {type(exc).__name__}: {exc}"
            else:
                why = "the cell kernels run float32 states on CUDA only"
            if not self._on_every_rank(kern is not None) and kern is not None:
                kern, why = None, "the cell kernel did not build or run on every rank"
            kind, fn = ("cell_kernels", kern) if kern is not None else ("model", model_fn)
        if kind != "model":
            F_ref = self._drift_with(model_fn, rho_hat, rho, boxes, T)
            scale = self._global_max(F_ref)
            tol = FUSED_CHECK_RTOL[rho.dtype]
            diff = self._global_max(self._drift_with(fn, rho_hat, rho, boxes, T) - F_ref)
            ok = diff <= tol * max(scale, torch.finfo(rho.dtype).tiny)
            del F_ref
            if not ok and req == "auto":
                why = f"the cell kernel failed the check (max |difference| {diff!r}, max |F| {scale!r})"
                kind, fn = "model", model_fn
            elif not ok:
                raise ValueError(
                    f"the per-cell function cell_fn={kind!r} does not reproduce {type(model).__name__}'s own "
                    f"f_local.mu_pointwise and mobility on the initial state (max |difference| of the drift "
                    f"{diff!r} against max |F| {scale!r}, tolerance {tol} relative)")
        self.kind, self.fn = kind, fn
        self.info = {"cell_fn": kind, **cell_fn_rule(model),
                     **({"cell_fn_auto": why} if why is not None and kind != "cell_kernels" else {}),
                     **self._matrix_info()}

    def _prepare_matrix_ops(self, rho: torch.Tensor) -> None:
        """The per-cell products' implementation by :func:`~aipf.rollout.cell_matrix.matrix_ops_rule`, the same on
        every rank (the kernels only where they build on every rank), and the failure records on the device."""
        mode, why = cell_matrix.matrix_ops_rule(self.n, self.ndim, rho.dtype, rho.device)
        if not self._on_every_rank(mode == "kernel") and mode == "kernel":
            mode, why = "torch", "the matrix kernels did not build on every rank"
        self.matrix_ops, self.matrix_ops_why = mode, why
        self._failure_records(rho.device)

    def _matrix_info(self) -> dict:
        return {"matrix_ops": self.matrix_ops, "matrix_ops_why": self.matrix_ops_why}

    # -- the noise factor's failures, on the device ------------------------------------------------------------

    def _failure_records(self, device) -> cell_matrix.CellFailures:
        """What a noise factor reports into, the records made on first use."""
        if self._fail is None:
            self._fail = cell_matrix.CellFailures.empty(1, device)
            self._failed = {k: torch.zeros(3, dtype=torch.int64, device=device) for k in _FACTORS}
        return self._fail

    def _record_factor(self) -> None:
        """Keep what the last noise factor reported as the step's next factor (:data:`_FACTORS`), where that factor
        has not failed before: the step, the failing cell in C order of the whole grid (this slab's cells follow
        the planes before it) and the code; no host synchronisation."""
        kind = _FACTORS[min(self._factor, len(_FACTORS) - 1)]
        self._factor += 1
        fail, rec = self._fail, self._failed[kind]
        offset = self.ops.x0 * math.prod(self.ops.real_shape[1:])
        new = (fail.first >= 0) & (rec[0] == 0)
        got = torch.cat([torch.full_like(fail.first, self._step), fail.first + offset, fail.code.to(torch.int64)])
        rec.copy_(torch.where(new, got, rec))

    def begin_step(self, step: int) -> None:
        """The loop's call at the start of step ``step`` (1-based), before its first noise factor."""
        self._step, self._factor = int(step), 0

    def raise_failures(self) -> None:
        """Raise the engine's ``LinAlgError`` for the whole grid's first failed noise factor (the earliest step, the
        step's mobility before the predicted state's, the first failing cell in C order), if any. With several
        ranks each rank's first failure is gathered (one small all-gather): the rank whose slab holds the grid's
        first raises the ``LinAlgError``, every other rank :class:`~.distributed.SlabRunError` naming it, at this
        same call, so that no rank is left waiting at a collective. One host synchronisation. The loop calls it
        before a refresh of the stabiliser, at each saved frame and at the end."""
        if self._failed is None:
            return
        recs = torch.stack([self._failed[k] for k in _FACTORS]).cpu()
        found = [(int(recs[i, 0]), i, int(recs[i, 1]), int(recs[i, 2])) for i in range(len(_FACTORS))
                 if int(recs[i, 0]) > 0]
        first = min(found) if found else None
        group, holder = self.ops.group, None
        if group.size > 1:
            none = (_NO_FAILURE, 0, 0, 0)
            mine = torch.tensor(first or none, dtype=torch.int64, device=group.device)
            every = [tuple(int(v) for v in t.cpu().tolist()) for t in group.all_gather(mine)]
            first = min(every)
            if first == none:
                return
            holder = every.index(first)
        if first is None:
            return
        step, i, cell, code = first
        message = noise_factor_message(cell, code, 0, step, _FACTORS[i] == "chol_pred")
        if holder is None:
            raise torch.linalg.LinAlgError(message)
        if holder != group.rank:
            raise SlabRunError(f"another rank of the slab group failed; rank {holder}: LinAlgError: {message}")
        raise known_everywhere(torch.linalg.LinAlgError(message))

    def _prepare_reduced(self, rho: torch.Tensor, T: torch.Tensor, model_fn) -> None:
        """The cell kernel with ``precision``'s products, checked as SpeedUpSPDE checks it: its ``mu_loc`` and
        ``M`` against the model's own functions on the initial state (at each cell's kBT, without ``v_ext``),
        the largest difference over every rank's cells relative to the largest value, within
        :data:`~aipf.rollout.speedup.PRECISION_CHECK_RTOL`; raises where the kernel cannot run, never falls
        back."""
        mode, model = self.precision, self.model
        if rho.device.type != "cuda" or rho.dtype != torch.float32:
            raise ValueError(f"precision={mode!r} needs a float32 state on CUDA")
        fn = _external_cell_fn(model, self.floor, _KERNEL_MATMUL[mode])
        if fn is None:
            raise ValueError(f"precision={mode!r}: aipf.rollout.cell_kernels has no kernel for "
                             f"{type(model).__name__} (or is not installed)")
        got = self._cells(fn, rho, T, v=False)
        ref = (self._cells(model_fn, rho, T, v=False)[0], SlabPhysics.mobility(self, rho, T))
        tiny = torch.finfo(rho.dtype).tiny
        errs = {name: self._global_max(a - b) / max(self._global_max(b), tiny)
                for name, a, b in zip(("mu", "M"), got, ref) if a is not None}
        tol = PRECISION_CHECK_RTOL[mode]
        if not max(errs.values()) <= tol:
            raise ValueError(f"precision={mode!r}: the cell kernel differs from the model's functions on the "
                             f"initial state by {errs} (largest difference over the largest value), beyond {tol}")
        self.kind, self.fn = "cell_kernels", fn
        self.info = {"cell_fn": "cell_kernels", **cell_fn_rule(model), "cell_fn_check": max(errs.values()),
                     **self._matrix_info()}

    # -- the SlabPhysics methods ---------------------------------------------------------------------------

    def model_mobility(self, rho, T):
        """The model's mobility, where SpeedUpSPDE reads it rather than the step's ``M`` (which a cell kernel
        gives, and which can differ from it in the last bit): the frozen stabiliser, before the first step and
        at each refresh (SpeedUpSPDE's exact refresh), and the noise amplitude at the predicted state."""
        return SlabPhysics.mobility(self, rho, T)

    def mobility(self, rho, T):
        if self.fn is None:
            raise RuntimeError("SpeedUpSlabPhysics.prepare must run before the first step")
        if self.kind == "model":
            return SlabPhysics.mobility(self, rho, T)
        mu, M = self._cells(self.fn, rho, T)
        self._held = (rho, mu)                       # the drift of the same state reuses mu
        return M if M is not None else SlabPhysics.mobility(self, rho, T)

    def _mu(self, rho, T):
        held, self._held = self._held, None
        if held is not None and held[0] is rho:
            return held[1]
        return self._cells(self.fn, rho, T)[0]

    def drift(self, rho_hat, rho, M, boxes, T):
        return self._drift_with(self.fn, rho_hat, rho, boxes, T, mu=self._mu(rho, T), M=M)

    def noise_field(self, M, w, amp):
        """``amp L w``, ``L L^T = M + 1e-12 I`` per cell, by :func:`~aipf.rollout.cell_matrix.cell_noise` (the
        engine's products); a failed factor is kept on the device (:meth:`raise_failures`), not raised here."""
        out = noise_output(M, w, amp, self.matrix_ops)
        cell_matrix.cell_noise(M, w, amp, out, self._failure_records(M.device), self.matrix_ops)
        self._record_factor()
        return out

    def drift_and_noise(self, rho_hat, rho, M, boxes, T, w, amp):
        """The drift and the transformed noise field ``amp L w`` (one list entry per direction, divided by the
        number of cells): the flux and the noise written into one buffer (from one read of ``M`` by the kernels),
        which one transform moves to Fourier space."""
        fd = self._drift_op(boxes, rho_hat.dtype)
        N, ndim = math.prod(self.ops.grid), self.ndim
        JZ = torch.empty((rho.shape[0], self.n, 2 * ndim, *rho.shape[2:]), dtype=rho.dtype, device=rho.device)
        fd.flux_and_noise(rho_hat, self._mu(rho, T), M, w, amp, JZ, self._failure_records(rho.device))
        self._record_factor()
        fh = self.ops.rfft(JZ) / N
        del JZ
        return fd.div(fh[:, :, :ndim]), [fh[:, :, ndim + d] for d in range(ndim)]


def _check_physics_options(cell_fn, precision) -> None:
    if not (callable(cell_fn) or cell_fn in SLAB_CELL_FN_MODES):
        raise ValueError(f"cell_fn must be a callable or one of {list(SLAB_CELL_FN_MODES)}, got {cell_fn!r}")
    if not isinstance(precision, str) or precision not in PRECISION_MODES:
        raise ValueError(f"precision must be one of {list(PRECISION_MODES)}, got {precision!r}: it sets the "
                         f"arithmetic of the per-cell products, while the dtype follows the inputs")
    if precision != "fp32" and (callable(cell_fn) or cell_fn not in ("auto", "kernel")):
        raise ValueError(f"precision={precision!r} sets the cell kernel's arithmetic; it needs cell_fn='auto' or "
                         f"'kernel', got {cell_fn!r}")


def rollout_speedup_slab(model, rho_hat0: torch.Tensor, box: torch.Tensor, T: float, dt: float, n_steps: int,
                         *, cell_fn="auto", precision: str = "fp32", **kw):
    """:func:`~.distributed_imex.rollout_imex_slab` (same arguments, same return) stepping with
    :class:`SpeedUpSlabPhysics`, ``cell_fn`` and ``precision``. Every rank calls it with the same arguments."""
    if kw.pop("physics", None) is not None:
        raise ValueError("rollout_speedup_slab builds its own physics")
    _check_physics_options(cell_fn, precision)
    why = fused_form_refusal(model)
    if why is not None:
        raise NotImplementedError(
            f"a box split over GPUs runs SpeedUpSPDE's fused right-hand side, which is not "
            f"{type(model).__name__}'s drift ({why}); run it on one GPU, or split a batch of boxes")
    return rollout_imex_slab(model, rho_hat0, box, T, dt, n_steps,
                             physics=partial(SpeedUpSlabPhysics, cell_fn=cell_fn, precision=precision), **kw)

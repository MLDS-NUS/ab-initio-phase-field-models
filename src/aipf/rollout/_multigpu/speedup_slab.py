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
  and ``einsum`` products (``stats["matrix_ops"]`` and ``stats["matrix_ops_why"]``);
- the per-mode products by :mod:`aipf.rollout.mode_update` where
  :func:`~aipf.rollout.mode_update.mode_ops_rule` takes its kernels on every rank (``stats["mode_ops"]`` and
  ``stats["mode_ops_why"]``): the drift's gradient stage, and the step's update from the forward transforms of the
  flux and the noise field, ``A_inv (h + dt F + MH h + dt n)`` with the divergences, the noise filter and the
  ``k = 0`` rule in one kernel (:meth:`SpeedUpSlabPhysics.imex_update`, which the loop then calls in place of
  its own drift, noise and update), as the engine's fused step does; with the torch expressions the loop runs its
  own update. A ``kbt_field``'s per-cell factor of the noise draw is applied in the noise products. A failed noise
  factor waits on the device, with no host synchronisation in the step: the loop calls
  :meth:`SpeedUpSlabPhysics.begin_step` at each step's start and :meth:`SpeedUpSlabPhysics.raise_failures` before a
  refresh of the stabiliser, at each saved frame and at the end, which raises the engine's ``LinAlgError`` (the
  first failing cell in C order of the whole grid, the step) on the rank whose slab holds it, and
  :class:`~.distributed.SlabRunError` naming it on the other ranks, at the same call.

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
differ). ``cell_chunk`` bounds the memory of the per-cell evaluation; a chunked or split box also transforms its
flux and noise one channel at a time, which bounds the step's peak (the batched transform's values up to its
rounding, which can depend on how many channels are transformed together).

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

from .. import cell_matrix, mode_update
from .distributed import SlabOps, SlabRunError, known_everywhere
from .distributed_imex import rollout_imex_slab
from .distributed_physics import SlabPhysics
from ..imex import _operators
from ..speedup import (_KERNEL_MATMUL, AUTO_CHUNK_MEMORY_SHARE, FUSED_CHECK_RTOL, PRECISION_CHECK_RTOL,
                       PRECISION_MODES, FusedDrift, _external_cell_fn, auto_cell_kernel, cell_activations,
                       cell_fn_rule, device_total_memory, fused_form_refusal, kernel_refusal, model_cell_fn,
                       noise_factor_message, noise_output, real_if_real, run_bytes_per_cell)

__all__ = ["SpeedUpSlabPhysics", "rollout_speedup_slab", "SLAB_CELL_FN_MODES", "SLAB_GRAPH_MODES",
           "GRAPH_BYTES_PER_CELL_SPECIES", "graph_auto"]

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
    #: The step from the state to the Hermitian projection waits on nothing on the host (the noise factor's failures
    #: and the step stay on the device), so the loop may capture it in a CUDA graph (``rollout_imex_slab(graph=)``).
    capturable = True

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
        self._slot_cache = None
        #: the per-cell products' implementation (cell_matrix) and the per-mode products' (mode_update), settled by
        #: prepare
        self.matrix_ops, self.matrix_ops_why = "torch", None
        self.mode_ops, self.mode_ops_why = "torch", None
        # the noise factors' failures, kept on the device: the step (also on the device, which a captured step reads)
        # and the factor of the step (begin_step), what the last factor reported, and per factor (_FACTORS) the first
        # failure as (step, global cell, code)
        self._step, self._factor = 0, 0
        self._step_t: Optional[torch.Tensor] = None
        self._fail: Optional[cell_matrix.CellFailures] = None
        self._failed: Optional[dict] = None

    # -- the per-cell function ---------------------------------------------------------------------------

    def _cells(self, fn, rho: torch.Tensor, T: torch.Tensor, *, v: bool = True):
        """``fn`` on the slab, in runs of whole ``x`` planes of at most ``cell_chunk`` cells, with the run's
        fields as SpeedUpSPDE's fused path reads them: each run's cells of the per-cell kBT handed to ``fn`` as
        ``cell_kbt`` (where one is given; a function with ``cell_slots`` is handed the run's rows of the slots it
        built once from them, :meth:`_slots`), then those of ``v_ext`` added to its ``mu_loc`` out of place
        (``v=False``: not added)."""
        kBT = self.model.kB * T
        kbt, V = self.kbt_rows, (self.v_rows if v else None)
        shape, n, second = self.ops.real_shape, self.n, CHANNEL_SECOND[self.ndim]
        slots = self._slots(fn, kbt)

        def kw(r0, r1):
            if kbt is None:
                return {}
            if slots is not None:
                return {"cell_slots": slots[r0:r1]}
            return {"cell_kbt": kbt[r0:r1]}
        runs = self._plane_runs()
        if len(runs) == 1:
            mu, M = fn(rho, kBT, T, **kw(0, None))
            if V is not None:
                # (cells, n) seen as (1, n, *slab): the layout the engine adds the potential in
                mu = mu + V.view(1, *shape, n).permute(*second)
            return mu, M
        plane = math.prod(shape[1:])
        mu = torch.empty_like(rho)
        M = None
        for i0, i1 in runs:
            r0, r1 = i0 * plane, i1 * plane
            m, Mc = fn(rho[:, :, i0:i1].contiguous(), kBT, T, **kw(r0, r1))
            if V is not None:
                m = m + V[r0:r1].view(1, i1 - i0, *shape[1:], n).permute(*second)
            mu[:, :, i0:i1] = m
            if Mc is not None:
                if M is None:
                    M = torch.empty((rho.shape[0], self.n, self.n, *rho.shape[2:]), dtype=Mc.dtype,
                                    device=Mc.device)
                M[:, :, :, i0:i1] = Mc
        return mu, M

    def _slots(self, fn, kbt: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """The slots of this rank's per-cell kBT ``kbt`` for ``fn`` where it builds them
        (:meth:`aipf.rollout.cell_kernels.CellFn.cell_slots`), built once per function and field: the field is the
        same at every step. ``None`` without a field or for a function without them."""
        build = getattr(fn, "cell_slots", None)
        if kbt is None or not callable(build):
            return None
        held = self._slot_cache
        if held is None or held[0] is not fn or held[1] is not kbt:
            held = self._slot_cache = (fn, kbt, build(kbt))
        return held[2]

    def _drift_op(self, boxes: torch.Tensor, cplx: torch.dtype) -> FusedDrift:
        """The fused drift's spectral part on this rank's modes, built again only when the box changes. The loop
        hands the same ``boxes`` tensor at every step, which is recognised without reading it back from the device
        (no host synchronisation in a step)."""
        held = self._fused_key
        if (self._fused is not None and held[0] is boxes
                and held[2:] == (cplx, self.matrix_ops, self.mode_ops)):
            return self._fused
        key = (boxes, tuple(boxes.reshape(-1).tolist()), cplx, self.matrix_ops, self.mode_ops)
        if self._fused is not None and held[1:] == key[1:]:
            self._fused_key = key
            return self._fused
        model, ops, ndim = self.model, self.ops, self.ndim
        ks = ops.k_axes(boxes)
        kmag = torch.sqrt(k_squared(ks))[:, 0]
        W = model.kernel.w_hat(kmag, grid=ops.grid, boxes=boxes)
        if tuple(W.shape[1:1 + ndim]) != tuple(kmag.shape[1:]):
            # an evaluator that reads the geometry fills every mode of the grid
            W = ops.local_modes(W.movedim((-2, -1), (1, 2))).movedim((1, 2), (-2, -1))
        masks = (ops.MX_ODD, ops.MY_ODD, getattr(ops, "MZ_ODD", None))[:ndim]
        # each k times its axis's mask on the axes it varies along, broadcast to the modes (the same products,
        # without an array per mode)
        km = [(_compact(k) * m).expand(k.shape) for k, m in zip(ks, masks)]
        dc_mask = torch.zeros((1, 1, *ops.mode_shape), dtype=torch.bool)
        if ops.owns_dc:
            dc_mask[DC[ndim]] = True
        dev = kmag.device
        centre = getattr(model, "kernel_centre", None)
        real = kmag.dtype
        # the gradient's inverse transform one direction at a time: a lower peak, which bounds the largest box
        self._fused = FusedDrift(ops, W.to(cplx), km, None if centre is None else centre.to(device=dev, dtype=real),
                                 dc_mask.to(dev), self.matrix_ops, self.mode_ops, per_direction=True)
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
        self._slot_cache = None
        self._prepare_matrix_ops(rho)
        req = self.cell_fn_req
        model_fn = model_cell_fn(model, self.ndim, mobility=False)
        if callable(req) and (self.kbt_rows is not None or self.v_rows is not None):
            raise ValueError("cell_fn: a per-cell hook is handed one kBT per box, not a per-cell kBT or an external "
                             "potential; use cell_fn='auto', 'kernel' or 'model'")
        if self.precision != "fp32":
            self._prepare_reduced(rho, T, model_fn)
            self._drift_op(boxes, rho_hat.dtype)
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
        # the drift's spectral part built on the run's box (kept from the check where it ran), so that no step reads
        # the box back from the device; built last, so that it is not held while the checks evaluate every cell
        self._drift_op(boxes, rho_hat.dtype)

    def _prepare_matrix_ops(self, rho: torch.Tensor) -> None:
        """The per-cell products' implementation by :func:`~aipf.rollout.cell_matrix.matrix_ops_rule` and the
        per-mode products' by :func:`~aipf.rollout.mode_update.mode_ops_rule`, each the same on every rank (the
        kernels only where every rank takes them), and the failure records on the device."""
        mode, why = cell_matrix.matrix_ops_rule(self.n, self.ndim, rho.dtype, rho.device)
        if not self._on_every_rank(mode == "kernel") and mode == "kernel":
            mode, why = "torch", "the matrix kernels did not build on every rank"
        self.matrix_ops, self.matrix_ops_why = mode, why
        mode, why = mode_update.mode_ops_rule(self.n, self.ndim, rho.dtype, rho.device)
        if not self._on_every_rank(mode == "kernel") and mode == "kernel":
            mode, why = "torch", "the per-mode kernels did not build on every rank"
        self.mode_ops, self.mode_ops_why = mode, why
        self._failure_records(rho.device)

    def _matrix_info(self) -> dict:
        return {"matrix_ops": self.matrix_ops, "matrix_ops_why": self.matrix_ops_why, "mode_ops": self.mode_ops,
                "mode_ops_why": self.mode_ops_why}

    # -- the noise factor's failures, on the device ------------------------------------------------------------

    def _failure_records(self, device) -> cell_matrix.CellFailures:
        """What a noise factor reports into, the records made on first use."""
        if self._fail is None:
            self._fail = cell_matrix.CellFailures.empty(1, device)
            self._failed = {k: torch.zeros(3, dtype=torch.int64, device=device) for k in _FACTORS}
            self._step_t = torch.full((), self._step, dtype=torch.int64, device=device)
        return self._fail

    def _record_factor(self) -> None:
        """Keep what the last noise factor reported as the step's next factor (:data:`_FACTORS`), where that factor
        has not failed before: the step (read on the device, so that a captured step records the step it is
        replayed at), the failing cell in C order of the whole grid (this slab's cells follow the planes before it)
        and the code; no host synchronisation."""
        kind = _FACTORS[min(self._factor, len(_FACTORS) - 1)]
        self._factor += 1
        fail, rec = self._fail, self._failed[kind]
        offset = self.ops.x0 * math.prod(self.ops.real_shape[1:])
        new = (fail.first >= 0) & (rec[0] == 0)
        got = torch.cat([self._step_t.expand_as(fail.first), fail.first + offset, fail.code.to(torch.int64)])
        rec.copy_(torch.where(new, got, rec))

    def begin_step(self, step: int) -> None:
        """The loop's call at the start of step ``step`` (1-based), before its first noise factor (outside a captured
        step: it sets the step the step's failure records read on the device)."""
        self._step, self._factor = int(step), 0
        if self._step_t is not None:
            self._step_t.fill_(self._step)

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

    def noise_field(self, M, w, amp, scale=None):
        """``amp L w``, ``L L^T = M + 1e-12 I`` per cell, by :func:`~aipf.rollout.cell_matrix.cell_noise` (the
        engine's products), ``w`` times ``scale`` (``(1, 1, 1, *slab)``) where given; a failed factor is kept on the
        device (:meth:`raise_failures`), not raised here."""
        out = noise_output(M, w, amp, self.matrix_ops)
        cell_matrix.cell_noise(M, w, amp, out, self._failure_records(M.device), self.matrix_ops, scale=scale)
        self._record_factor()
        return out

    def drift_and_noise(self, rho_hat, rho, M, boxes, T, w, amp):
        """The drift and the transformed noise field ``amp L w`` (one list entry per direction, divided by the
        number of cells): the flux and the noise written into one buffer (from one read of ``M`` by the kernels),
        which one transform moves to Fourier space."""
        fd = self._drift_op(boxes, rho_hat.dtype)
        N, ndim = math.prod(self.ops.grid), self.ndim
        JZ = fd.flux_and_noise(rho_hat, self._mu(rho, T), M, w, amp, None, self._failure_records(rho.device))
        self._record_factor()
        fh = self.ops.rfft(JZ) / N
        del JZ
        return fd.div(fh[:, :, :ndim]), [fh[:, :, ndim + d] for d in range(ndim)]

    # -- the step's update by the per-mode kernels -------------------------------------------------------------

    @property
    def imex_update(self):
        """The step's update (:meth:`_imex_update`) where the per-mode products run in kernels (``mode_ops ==
        "kernel"``), which the loop then calls for the step's drift, noise and update; ``None`` with the torch
        expressions (the loop runs its own update)."""
        return self._imex_update if self.mode_ops == "kernel" else None

    def operators(self, M_s, H_k, k2, dt, n, device, real, cplx, frac):
        """The frozen operators ``(A_inv, MH, A_pred_inv, MH_pred)`` the loop builds at its start and at each refresh
        (:func:`aipf.rollout.imex._operators`), stored as this physics' update reads them: real where the per-mode
        kernels run (``dtL`` is real, as the kernel's ``w_hat(|k|)`` and the local Hessian are: half the memory,
        the values unchanged, as SpeedUpSPDE stores them), complex for the loop's own update."""
        ops = _operators(M_s, H_k, k2, dt, n, device, real, cplx, frac)
        if self.mode_ops != "kernel":
            return ops
        stored = [None if A is None else real_if_real(A) for A in ops]
        del ops
        if any(A is not None and A.is_complex() for A in stored):
            # a complex dtL (none of the fused path's kernels give one): kept complex, as the kernels read both
            return tuple(None if A is None else A.to(cplx) for A in stored)
        return tuple(stored)

    def _imex_update(self, rho_hat, held, boxes, T, amp, dt, MH, A_inv, *, filt=None, w_scale=None, predictor=None):
        """A step on this rank's modes from the step's mobility on, as SpeedUpSPDE's fused step runs it; ``held`` the
        loop's list ``[rho, M, w]`` (the real-space state, its mobility ``M``, the raw draw or ``None`` without
        noise), emptied here, so that each is freed once read: the drift, the noise field (``w_scale`` a
        ``kbt_field``'s per-cell factor of the draw, ``(*slab)``), their forward transforms, and the update ``A_inv
        (h + dt F + MH h + dt n)`` by :func:`aipf.rollout.mode_update.imex_update`; ``filt`` the noise filter;
        ``predictor`` ``(frac dt, MH_pred, A_pred_inv, floor)`` of a ``noise_eval`` predictor (the predicted state from
        the flux and the noise at the start of the step, the noise field at its mobility). Returns the new modes,
        before the Hermitian projection."""
        rho, M, w = held
        held.clear()
        fd = self._drift_op(boxes, rho_hat.dtype)
        ops, ndim, mode = self.ops, self.ndim, self.mode_ops
        N = math.prod(ops.grid)
        mu = self._mu(rho, T)
        del rho
        if w is None:
            fh = ops.rfft(fd.flux(rho_hat, mu, M)).div_(N)
            del mu, M
            return mode_update.imex_update(rho_hat, fh, fd.km, None, None, fd.dc_mask, MH, A_inv, dt, None, mode,
                                           noise=False)
        scale = None if w_scale is None else w_scale.view(1, 1, 1, *w_scale.shape)
        if predictor is None:
            JZ = fd.flux_and_noise(rho_hat, mu, M, w, amp, None, self._failure_records(rho_hat.device), scale=scale)
            del mu, M, w
            self._record_factor()
            if ops.split or self.cell_chunk is not None:
                # a box too large to run whole: one channel at a time, so that the transform's work space (and on a
                # split box its exchange buffers) hold one channel rather than all
                fh = _rfft_by_channel(ops, JZ, N)
            else:
                fh = ops.rfft(JZ)
                fh.div_(N)
            del JZ
        else:
            fdt, MH_pred, A_pred_inv, floor = predictor
            fh = torch.empty((rho_hat.shape[0], self.n, 2 * ndim, *rho_hat.shape[2:]), dtype=rho_hat.dtype,
                             device=rho_hat.device)
            torch.div(ops.rfft(fd.flux(rho_hat, mu, M)), N, out=fh[:, :, :ndim])
            del mu
            zeta0 = self.noise_field(M, w, amp, scale)
            del M
            n0_hat = _noise_div(fd, [z / N for z in ops.rfft_many([zeta0[:, :, d] for d in range(ndim)])], filt)
            del zeta0
            star = mode_update.imex_update(rho_hat, fh, fd.km, None, None, fd.dc_mask, MH_pred, A_pred_inv, fdt, None,
                                           mode, noise=False)
            rho_amp = ops.irfft((star + fdt * n0_hat) * N)
            del star, n0_hat
            M_amp = self.model_mobility(rho_amp.clamp(min=floor), T)
            del rho_amp
            zeta = self.noise_field(M_amp, w, amp, scale)
            del M_amp, w
            for d, z in enumerate(ops.rfft_many([zeta[:, :, d] for d in range(ndim)])):
                torch.div(z, N, out=fh[:, :, ndim + d])
            del zeta
        return mode_update.imex_update(rho_hat, fh, fd.km, fd.km, filt, fd.dc_mask, MH, A_inv, dt, None, mode,
                                       noise=True)


def _rfft_by_channel(ops, f: torch.Tensor, N: int) -> torch.Tensor:
    """``ops.rfft(f) / N`` for ``f`` ``(B, n, k, *slab)``, one channel ``f[:, :, c]`` at a time into one buffer, so that
    the transform's work space and exchange buffers hold one channel rather than all ``k`` (the same values up to
    the transform's rounding, which may differ with the number of channels transformed together)."""
    first = ops.rfft(f[:, :, 0])
    out = torch.empty((*f.shape[:3], *first.shape[2:]), dtype=first.dtype, device=first.device)
    torch.div(first, N, out=out[:, :, 0])
    del first
    for c in range(1, f.shape[2]):
        torch.div(ops.rfft(f[:, :, c]), N, out=out[:, :, c])
    return out


def _compact(t: torch.Tensor) -> torch.Tensor:
    """``t`` with each broadcast axis (stride zero) cut to length one: the values it holds, without repeats."""
    return t[tuple(slice(0, 1) if s == 0 else slice(None) for s in t.stride())]


def _noise_div(fd: FusedDrift, z_hat, filt):
    """``i k . z_hat`` with the noise filter ``filt``, zero at ``k = 0``: the noise divergence on the drift's modes
    and wavenumbers (the engine's, and the loop's ``noise_div``)."""
    acc = fd.km[0] * z_hat[0]
    for d in range(1, fd.ndim):
        acc = acc + fd.km[d] * z_hat[d]
    n_hat = 1j * acc
    if filt is not None:
        n_hat = n_hat * filt
    return torch.where(fd.dc_mask, torch.zeros((), dtype=n_hat.dtype, device=n_hat.device), n_hat)


def _check_physics_options(cell_fn, precision) -> None:
    if not (callable(cell_fn) or cell_fn in SLAB_CELL_FN_MODES):
        raise ValueError(f"cell_fn must be a callable or one of {list(SLAB_CELL_FN_MODES)}, got {cell_fn!r}")
    if not isinstance(precision, str) or precision not in PRECISION_MODES:
        raise ValueError(f"precision must be one of {list(PRECISION_MODES)}, got {precision!r}: it sets the "
                         f"arithmetic of the per-cell products, while the dtype follows the inputs")
    if precision != "fp32" and (callable(cell_fn) or cell_fn not in ("auto", "kernel")):
        raise ValueError(f"precision={precision!r} sets the cell kernel's arithmetic; it needs cell_fn='auto' or "
                         f"'kernel', got {cell_fn!r}")


#: What ``graph`` of :func:`rollout_speedup_slab` may be.
SLAB_GRAPH_MODES = ("auto", True, False)

#: Bytes per cell and species (at a float32 state; twice that at float64) that a step captured in a CUDA graph adds
#: to a rank's peak: the graph keeps the step's memory in a pool of its own, which the state projection (run outside
#: the graph) and the saved frames cannot use, and the draw and the transforms' exchange buffers stay allocated
#: between steps. Set with a margin from the H/He model (two species) on a 480^3 grid split over two GPUs, where the
#: graph raised a rank's peak reserved memory from 58.0 GB to 69.5 GB, 104 bytes per cell and species (at 624^3 it
#: reached 143.5 GB of the GPU's 150.1 GB, which this allowance declines).
GRAPH_BYTES_PER_CELL_SPECIES = 125


def graph_auto(model, rho_hat0: torch.Tensor, *, group=None, grid=None, device=None):
    """``(take, why)``: whether ``graph="auto"`` captures an unchunked box's step, ``why`` the reason where it does not.
    It does where a rank's estimated peak with the graph, :data:`~aipf.rollout.speedup.RUN_BYTES_PER_CELL`'s
    ``"slab"`` estimate (as ``cell_chunk="auto"`` makes it) plus :data:`GRAPH_BYTES_PER_CELL_SPECIES` per cell and
    species, times the rank's cells, is at most :data:`~aipf.rollout.speedup.AUTO_CHUNK_MEMORY_SHARE` of the GPU's
    total memory, so that a box ``cell_chunk="auto"`` leaves whole near that share still fits; like that rule it reads
    the GPU's total memory, never what is free: the smallest of this rank's GPU and the GPUs it sees, so that the
    ranks of one machine decide alike (ranks that decide differently are refused by the loop's argument check, on
    every rank, before its first collective). Off CUDA ``take`` is true (the loop then says why it takes no graph)."""
    device = torch.device(device) if device is not None else rho_hat0.device
    seen = ([torch.device("cuda", i) for i in range(torch.cuda.device_count())]
            if device.type == "cuda" and torch.cuda.is_available() else [])
    total = device_total_memory([device, *seen])
    if total is None:
        return True, None
    ndim = rho_hat0.dim() - 2
    if grid is not None:
        grid = tuple(int(g) for g in grid)
    elif ndim == 3:
        Gx, Gy, Gzr = (int(g) for g in rho_hat0.shape[-3:])
        grid = (Gx, Gy, 2 * (Gzr - 1))
    else:
        Gx, Gyr = (int(g) for g in rho_hat0.shape[-2:])
        grid = (Gx, 2 * (Gyr - 1))
    if group is not None:
        P = group.size
    else:
        import torch.distributed as dist
        P = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    cells = -(-grid[0] // P) * math.prod(grid[1:])
    n = int(rho_hat0.shape[1])
    itemsize = 8 if rho_hat0.dtype in (torch.complex128, torch.float64) else 4
    per_cell = run_bytes_per_cell("slab", n, cell_activations(model), itemsize) \
        + GRAPH_BYTES_PER_CELL_SPECIES * n * itemsize / 4
    est = cells * per_cell
    limit = AUTO_CHUNK_MEMORY_SHARE * total
    if est <= limit:
        return True, None
    return False, (f"graph='auto': a rank's estimated peak with the graph, {est / 1e9:.1f} GB, is above "
                   f"{AUTO_CHUNK_MEMORY_SHARE} of the GPU's {total / 1e9:.1f} GB (the graph keeps the step's memory "
                   f"apart from the state projection's); graph=True captures it anyway")


def rollout_speedup_slab(model, rho_hat0: torch.Tensor, box: torch.Tensor, T: float, dt: float, n_steps: int,
                         *, cell_fn="auto", precision: str = "fp32", graph="auto", **kw):
    """:func:`~.distributed_imex.rollout_imex_slab` (same arguments, same return) stepping with
    :class:`SpeedUpSlabPhysics`, ``cell_fn`` and ``precision``. Every rank calls it with the same arguments.

    ``graph``: each step up to the state projection captured in a CUDA graph and replayed (``rollout_imex_slab``'s
    ``graph``, the same frames bit for bit), with ``"auto"`` on CUDA where the box is not chunked (``cell_chunk``
    ``None``) and its estimated peak with the graph leaves room (:func:`graph_auto`): the graph holds the step's
    memory in a pool of its own, besides what the projection takes, and a chunked box is one that runs near the
    GPU's memory; ``True`` also where it is chunked or the estimate is above the share; ``False`` never. Where
    ``"auto"`` takes no graph for its memory, ``stats["graph_error"]`` says so."""
    if kw.pop("physics", None) is not None:
        raise ValueError("rollout_speedup_slab builds its own physics")
    if not (graph is True or graph is False or (isinstance(graph, str) and graph == "auto")):
        raise ValueError(f"graph must be one of {list(SLAB_GRAPH_MODES)}, got {graph!r}")
    memory_why = None
    if graph == "auto" and kw.get("cell_chunk") is None:
        take, memory_why = graph_auto(model, rho_hat0, group=kw.get("group"), grid=kw.get("grid"),
                                      device=kw.get("device"))
        kw["graph"] = take
    else:
        kw["graph"] = graph is True
    _check_physics_options(cell_fn, precision)
    why = fused_form_refusal(model)
    if why is not None:
        raise NotImplementedError(
            f"a box split over GPUs runs SpeedUpSPDE's fused right-hand side, which is not "
            f"{type(model).__name__}'s drift ({why}); run it on one GPU, or split a batch of boxes")
    out = rollout_imex_slab(model, rho_hat0, box, T, dt, n_steps,
                            physics=partial(SpeedUpSlabPhysics, cell_fn=cell_fn, precision=precision), **kw)
    stats = kw.get("stats")
    if memory_why is not None and stats is not None:
        stats["graph_error"] = memory_why
    return out

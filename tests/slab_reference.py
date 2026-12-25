"""The reference per-slab physics: the oracle the multi-GPU tests compare SpeedUpSPDE's slab physics against.

:class:`NonlocalKernelSlab` is :class:`aipf.functional.nonlocal_kernel.NonlocalKernel`'s ``forward`` written on
a slab, operation for operation (with one process its drift is the model's ``forward`` bit for bit), as
:func:`aipf.rollout.imex.rollout_imex` is the oracle of the single-GPU engine. Test models whose ``forward`` and
``mobility`` the slab cannot run as they are (``toy_slab_model.py``, ``toy_gradient_mobility_model.py``)
register their own subclass with :func:`register_slab_physics`; :func:`slab_physics` picks the one registered for
a model's class (or a base class). A subclass reads the pointwise ``mu`` through
:meth:`~aipf.rollout._multigpu.distributed_physics.SlabPhysics.pointwise_mu` (which applies a per-cell ``kBT``
field and an external potential, as :func:`aipf.rollout.imex.pointwise_fields` does) and calls the model's own
``mobility`` and ``f_local``, so the density floor of :func:`aipf.rollout.imex.pointwise_guard` applies. A
mobility that reads gradients of the field takes them from ``ops``, not from its own full-grid operator set.

:func:`rollout_imex_slab` is the slab time loop stepping with the registered reference physics, and
:func:`imex_rows` a row runner that calls :func:`aipf.rollout.imex.rollout_imex` once per row. Lives on the path
``conftest.py`` sets, so spawned test processes import it by name."""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Type

import torch

from aipf.rollout._multigpu import distributed_imex as _loop
from aipf.rollout._multigpu.distributed import SlabOps
from aipf.rollout._multigpu.distributed_physics import SlabPhysics
from aipf.rollout.imex import rollout_imex
from aipf.spectral import CHANNEL_LAST, CHANNEL_SECOND, DC, FLUX_EINSUM, k_squared

__all__ = ["NonlocalKernelSlab", "register_slab_physics", "slab_physics", "rollout_imex_slab", "imex_rows"]


class NonlocalKernelSlab(SlabPhysics):
    """:class:`aipf.functional.nonlocal_kernel.NonlocalKernel`'s ``forward`` on a slab. ``W_hat`` is evaluated
    once per run on the rank's modes (a pure function of ``|k|``, the grid and the box). An evaluator that reads
    the geometry returns ``W_hat`` on every mode of the grid; the rank keeps its own. A model whose
    ``chemical_potential`` is overridden reads ``mu`` on the whole grid and is refused."""

    reads_pointwise_fields = True

    def __init__(self, model, ops: SlabOps, *, cell_chunk: Optional[int] = None):
        super().__init__(model, ops, cell_chunk=cell_chunk)
        if model._chemical_potential_is_overridden():
            raise NotImplementedError(
                f"{type(model).__name__}.chemical_potential is overridden, and the override reads mu on "
                f"the whole grid; a slab cannot run it. Register a SlabPhysics for this model "
                f"(slab_reference.register_slab_physics)")
        self._w_held = None

    def _w_key(self, kmag: torch.Tensor, boxes: torch.Tensor) -> tuple:
        """What ``W_hat`` depends on: the box, the dtype and device, and the kernel's tensors (by identity and
        version, so an optimiser step or ``load_state_dict`` is seen)."""
        kernel = self.model.kernel
        tensors = list(kernel.parameters()) + list(kernel.buffers())
        return (tuple(boxes.reshape(-1).tolist()), kmag.dtype, str(kmag.device),
                tuple((id(t), t._version) for t in tensors))

    def _w_hat(self, kmag: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """``W_hat`` on this rank's modes, evaluated again only when the box or the kernel changes."""
        key = self._w_key(kmag, boxes)
        held = self._w_held
        if held is not None and held[0] == key:
            return held[1]
        W = self.model.kernel.w_hat(kmag, grid=self.ops.grid, boxes=boxes)
        if tuple(W.shape[1:1 + self.ndim]) != tuple(kmag.shape[1:]):
            # an evaluator that reads the geometry fills every mode of the grid
            W = self.ops.local_modes(W.movedim((-2, -1), (1, 2))).movedim((1, 2), (-2, -1))
        self._w_held = (key, W)
        return W

    def _mu_hat(self, rho: torch.Tensor, boxes: torch.Tensor, T: torch.Tensor,
                rho_hat: torch.Tensor) -> torch.Tensor:
        """``NonlocalKernel._mu_hat`` with the caller's ``rho_hat``, on the slab."""
        model, ops, ndim, n = self.model, self.ops, self.ndim, self.n
        N = math.prod(ops.grid)
        B = rho.shape[0]
        grid = ops.real_shape
        kBT = model.kB * T
        rho_flat = rho.permute(*CHANNEL_LAST[ndim]).reshape(-1, n)
        kBT_flat = kBT.view(B, *(1,) * len(grid)).expand(B, *grid).reshape(-1)
        mu_flat = self.pointwise_mu(rho_flat, kBT_flat)
        del rho_flat, kBT_flat
        mu = mu_flat.view(B, *grid, n).permute(*CHANNEL_SECOND[ndim])
        kmag = torch.sqrt(k_squared(ops.k_axes(boxes)))[:, 0]
        Wm = self._w_hat(kmag, boxes)
        del kmag
        mu_hat = ops.rfft(mu) / N
        del mu, mu_flat
        if model.kernel_centre is not None:
            rho_hat = rho_hat.clone()
            if ops.owns_dc:
                rho_hat[DC[ndim]] -= model.kernel_centre.to(rho_hat.real.dtype).view(1, -1)
        rho_hat_last = rho_hat.permute(*CHANNEL_LAST[ndim])
        kernel_term = torch.einsum("b...ij,b...j->b...i", Wm.to(rho_hat_last.dtype), rho_hat_last)
        return mu_hat + kernel_term.permute(*CHANNEL_SECOND[ndim])

    def drift(self, rho_hat, rho, M, boxes, T):
        ops, ndim = self.ops, self.ndim
        N = math.prod(ops.grid)
        ks = ops.k_axes(boxes)
        mu_hat = self._mu_hat(rho, boxes, T, rho_hat)
        grads = ops.grad_hat(mu_hat * N, *ks)
        del mu_hat
        grad_mu = torch.stack(ops.irfft_many(grads), dim=2)            # (B, n, ndim, *slab)
        del grads
        J = [torch.einsum(FLUX_EINSUM[ndim], M, grad_mu[:, :, d]) for d in range(ndim)]
        del grad_mu
        J_hat = [j / N for j in ops.rfft_many(J)]
        del J
        return ops.div_hat(*J_hat, *ks)


#: Model class -> its :class:`SlabPhysics` factory ``(model, ops, cell_chunk=...) -> SlabPhysics``.
_REGISTRY: Dict[type, tuple] = {}


def register_slab_physics(model_cls: Type, factory: Callable, mirrors: Sequence[str] = ()) -> None:
    """Run models of ``model_cls`` (and its subclasses, unless they have their own) on a slab with ``factory``
    (a :class:`SlabPhysics` subclass, or any callable ``(model, ops, cell_chunk=...)`` returning one).
    ``mirrors``: the methods of ``model_cls`` the factory's physics reproduces; a subclass that overrides one
    of them is refused (the slab would run the base class's version)."""
    _REGISTRY[model_cls] = (factory, tuple(mirrors))


def slab_physics(model, ops: SlabOps, *, cell_chunk: Optional[int] = None) -> SlabPhysics:
    """The registered :class:`SlabPhysics` of ``model``'s class (nearest in its method resolution order)."""
    for cls in type(model).__mro__:
        entry = _REGISTRY.get(cls)
        if entry is None:
            continue
        factory, mirrors = entry
        changed = [m for m in mirrors if getattr(type(model), m, None) is not getattr(cls, m, None)]
        if changed:
            raise NotImplementedError(
                f"{type(model).__name__} overrides {', '.join(changed)} of {cls.__name__}, which the slab "
                f"physics registered for {cls.__name__} reproduces from the base class; it would run the base "
                f"version. Register a SlabPhysics for {type(model).__name__} "
                f"(slab_reference.register_slab_physics)")
        return factory(model, ops, cell_chunk=cell_chunk)
    raise NotImplementedError(
        f"no slab physics is registered for {type(model).__name__}: its forward transforms the whole grid, "
        f"which one rank does not hold. Write a SlabPhysics subclass whose drift does the same with the "
        f"SlabOps it is given, and register it (slab_reference.register_slab_physics)")


def _register_builtin() -> None:
    from aipf.functional.nonlocal_kernel import NonlocalKernel
    # mobility too: a subclass's mobility may read neighbouring cells, which a slab does not hold
    register_slab_physics(NonlocalKernel, NonlocalKernelSlab,
                          mirrors=("forward", "_mu_hat", "kernel_offset", "mobility", "chemical_potential"))


_register_builtin()


def rollout_imex_slab(model, rho_hat0, box, T, dt, n_steps, *, physics=None, cell_chunk=None, **kw):
    """The slab time loop (:func:`aipf.rollout._multigpu.distributed_imex.rollout_imex_slab`, same arguments)
    stepping with ``physics``, by default the reference physics registered for the model's class."""
    if physics is None:
        physics = slab_physics
    return _loop.rollout_imex_slab(model, rho_hat0, box, T, dt, n_steps, physics=physics, cell_chunk=cell_chunk,
                                   **kw)


def imex_rows(model, *, dt: float, n_steps: int, device, **common) -> Callable:
    """A ``run_block`` for :func:`aipf.rollout._multigpu.distributed_rows.run_rows` that calls
    :func:`aipf.rollout.imex.rollout_imex` once per row on ``device``. A row is a dict with ``rho_hat0``, ``box``
    and ``T``, optionally ``seed`` (then a generator on ``device`` seeded with it is passed) and any other
    keyword of :func:`~aipf.rollout.imex.rollout_imex`, which overrides ``common``. Each result is the saved
    states on the CPU."""
    def run_block(block):
        out = []
        for row in block:
            row = dict(row)
            h0 = row.pop("rho_hat0").to(device)
            box, T = row.pop("box"), row.pop("T")
            seed = row.pop("seed", None)
            kw = {**common, **row}
            if seed is not None:
                g = torch.Generator(device=device)
                g.manual_seed(int(seed))
                kw["generator"] = g
            out.append(rollout_imex(model, h0, torch.as_tensor(box), T, dt, n_steps, **kw))
        return out
    return run_block

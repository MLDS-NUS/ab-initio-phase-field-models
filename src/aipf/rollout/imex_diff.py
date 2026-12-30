"""The deterministic semi-implicit scheme of :mod:`aipf.rollout.imex` with gradients, for a batch of fields.
:func:`rollout_imex_diff` takes the same step, ``rho^{n+1} = A^-1 (rho^n + dt F(rho^n) + dt k^2 M_s H rho^n)``, for
rows with their own temperature, step, number of steps and box, where the box may change at every step. Gradients
reach the model's parameters and the start state through ``F``, ``W_hat(k)`` and ``Hess f_loc``; ``M_s`` is a
constant of the graph. For one row in a constant box the states are those of ``rollout_imex`` bit for bit.

The local chemical potential must keep its dependence on the state, which ``f_local.mu_pointwise`` does not; the
model's ``f_local.mu_pointwise_diff`` replaces it for the length of the call."""
from __future__ import annotations

import math
import numbers
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import torch
from torch.autograd.function import once_differentiable

from aipf.solve import hermitianize, project_state
from aipf.solve.precision import working_dtypes
from aipf.spectral import CHANNEL_LAST, CHANNEL_SECOND, DC, MATRIX_LAST, exact_mode_indices, k_squared, model_ndim

from .imex import (_STABILIZER_RTOL, BOUND, BOUND_RIDGE, StabiliserRefused, _block_ratios, _bound_record,
                   _bound_stabiliser, _check_bound_margin, _check_bound_present, _check_keep_modes,
                   _check_kernel_psd, _check_refresh_every, _check_stabiliser_hessian, _identity, _inverse,
                   _keep_only, _require_pair_kernel, _scheme_ops, _stabilizer_hook, psd_correction)
from .noise import in_matrix_batches, largest_eigenvalues, max_norm_mobility

#: ``DiffRollout.fail_kind``: the row took every step it was asked for,
COMPLETED = 0
#: its ``M_s`` was refused (where :func:`~aipf.rollout.imex.rollout_imex` raises) or is not finite,
REFUSED_STABILISER = 1
#: or a step gave a state that is not finite, or that has diverged (:data:`GROWTH_EXPONENT`).
NON_FINITE_STATE = 2

#: A row has diverged when its state, the sum of its modes' moduli, is ``finfo.max ** GROWTH_EXPONENT`` times that of
#: its start state: 5e7 in float32, 4e61 in float64. Such a step may be finite and its derivative not (a net's second
#: derivative holds squares), and then even a zero gradient through it is NaN, in parameters that every row shares.
GROWTH_EXPONENT = 0.2


@dataclass(frozen=True)
class StabiliserRecord:
    """What the gradient treats as constant, for every step. ``M_s``: ``(n_steps, B, n, n)``, NaN after a row's
    end and where it was refused, so that a run on this record which goes further ends there as refused.
    ``correction``: what ``stabiliser_hessian`` added to ``H``, ``(n_steps, B, n, n)`` for ``"psd_local"`` and
    ``(n_steps, B, *half spectrum, n, n)`` for ``"psd_total"``; ``None`` without it."""

    M_s: torch.Tensor
    correction: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class DiffRollout:
    """``states``: ``(n_saved, B, n, *half spectrum)`` on the start state's device, the start state first; zero, and
    without a gradient, after a row's end. ``steps_ok``: ``(B,)``, the steps each row completed. ``fail_kind``:
    ``(B,)``, :data:`COMPLETED`, :data:`REFUSED_STABILISER` or :data:`NON_FINITE_STATE`. ``stabiliser``: the
    :class:`StabiliserRecord`, or ``None``."""

    states: torch.Tensor
    steps_ok: torch.Tensor
    fail_kind: torch.Tensor
    stabiliser: Optional[StabiliserRecord]


# ---------------------------------------------------------------------------
# the arguments
# ---------------------------------------------------------------------------

def _per_row(value, B: int, name: str) -> List[float]:
    """``value``, one number or one per row, as ``B`` floats, each finite and positive."""
    t = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
    if t.ndim > 1 or (t.ndim == 1 and int(t.shape[0]) != B):
        raise ValueError(f"{name} must be one number or one per row ({B}), got shape {tuple(t.shape)}")
    out = t.expand(B).tolist()
    if not all(math.isfinite(v) and v > 0.0 for v in out):
        raise ValueError(f"{name} must be finite and positive, got {out}")
    return out


def _count(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return int(value)


def _box_path(boxes, B: int, n_steps: int, ndim: int, real: torch.dtype, device) -> Tuple[torch.Tensor, List[bool]]:
    """``(boxes (B, 1 or n_steps, ndim), changed)``: ``changed[i]``, whether any row's box differs from the step
    before."""
    t = torch.as_tensor(boxes).detach()
    if tuple(t.shape) not in ((B, ndim), (B, n_steps, ndim)):
        raise ValueError(f"boxes must be (B, ndim) = {(B, ndim)}, or (B, n_steps, ndim) = {(B, n_steps, ndim)} with "
                         f"one box per step, got {tuple(t.shape)}")
    t = t.to(real)
    if not bool((torch.isfinite(t) & (t > 0)).all()):
        raise ValueError("boxes must be finite and positive")
    if t.ndim == 2:
        return t.unsqueeze(1).to(device), [False] * n_steps
    moved = (t[:, 1:] != t[:, :-1]).flatten(2).any(-1).any(0).tolist()
    return t.to(device), [False] + moved


def _row_steps(row_steps, B: int, n_steps: int, save_every: int) -> List[int]:
    if row_steps is None:
        return [n_steps] * B
    t = torch.as_tensor(row_steps).detach().cpu()
    if tuple(t.shape) != (B,) or t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
        raise ValueError(f"row_steps must be one int per row ({B}), got {t.dtype} {tuple(t.shape)}")
    out = [int(v) for v in t.tolist()]
    if min(out) < 1 or max(out) > n_steps:
        raise ValueError(f"row_steps must lie in [1, n_steps = {n_steps}], got {out}")
    lost = [m for m in out if m % save_every and m != n_steps]
    if lost:
        raise ValueError(f"row_steps {lost} are not saved with save_every={save_every}, so these rows' last states "
                         f"would be lost; use save_every=1 or multiples of it")
    return out


def _scale_path(density_scale, B: int, n_entries: int, real: torch.dtype,
                device) -> Tuple[Optional[torch.Tensor], List[bool]]:
    """``(density_scale (B, n_entries) or None, changed)``, as :func:`_box_path`."""
    if density_scale is None:
        return None, [False] * n_entries
    t = torch.as_tensor(density_scale).detach()
    if tuple(t.shape) != (B, n_entries):
        raise ValueError(f"density_scale must be {(B, n_entries)}: one number per row and step, and with a state_floor "
                         f"above 0 one more for the state after the last step; got {tuple(t.shape)}")
    t = t.to(real)
    if not bool((torch.isfinite(t) & (t > 0)).all()):
        raise ValueError("density_scale must be finite and positive")
    return t.to(device), [False] + (t[:, 1:] != t[:, :-1]).any(0).tolist()


def _check_state_floor(state_floor, real: torch.dtype) -> float:
    if isinstance(state_floor, bool) or not isinstance(state_floor, numbers.Real):
        raise TypeError(f"state_floor must be a number, got {state_floor!r}")
    if not (0.0 <= state_floor <= torch.finfo(real).max):
        raise ValueError(f"state_floor must be finite and >= 0 (0: no floor), got {state_floor!r}")
    return float(state_floor)


def _check_frozen(frozen, shape, C_shape, real: torch.dtype, device) -> tuple:
    """``(M_s, correction)`` of a record, each ``None`` where the call has none; a record of another shape, or with a
    ``correction`` where ``stabiliser_hessian`` is off (or the reverse), is refused."""
    if frozen is None:
        return None, None
    if not isinstance(frozen, StabiliserRecord):
        raise TypeError(f"frozen_stabiliser must be the StabiliserRecord of an earlier call, got "
                        f"{type(frozen).__name__}")
    have = [None if t is None else tuple(t.shape) for t in (frozen.M_s, frozen.correction)]
    if have != [shape, C_shape]:
        raise ValueError(f"frozen_stabiliser holds M_s {have[0]} and correction {have[1]}; with these fields, "
                         f"n_steps and stabiliser_hessian the call needs {shape} and {C_shape}")
    return tuple(None if t is None else t.detach().to(device=device, dtype=real)
                 for t in (frozen.M_s, frozen.correction))


def _check_model(model, m_stab) -> None:
    """Refuse a model whose gradient would be wrong, or whose ``M_s`` has two sources."""
    _require_pair_kernel(model)
    if getattr(model, "stabilizer_mobility", None) is not None:
        raise ValueError(
            f"{type(model).__name__} has a stabilizer_mobility, which would set M_s beside m_stab={m_stab!r}; "
            f"rollout_imex_diff takes M_s from m_stab only, so pass a model without the method")
    _stabilizer_hook(model, m_stab)
    f_local = model.f_local
    if not callable(getattr(f_local, "mu_pointwise_diff", None)):
        raise TypeError(
            f"{type(f_local).__name__} has no mu_pointwise_diff(rho, kBT): the values of mu_pointwise with their full "
            f"dependence on rho. With a mu that is detached from the state the gradient of a rollout is wrong "
            f"without any error")
    replaced = getattr(f_local, "__dict__", {})
    if "mu_pointwise" in replaced and "mu_pointwise_diff" not in replaced:
        raise ValueError(
            f"{type(f_local).__name__}.mu_pointwise is replaced on the instance and mu_pointwise_diff is not, so the "
            f"two may be different functions; replace both, or neither")


def _check_mu(model, rho_hat, ops, kBT) -> None:
    """Refuse an ``f_local`` whose ``mu_pointwise_diff`` is another function than its ``mu_pointwise``, as in a
    subclass that overrides one of them: compared on up to 64 cells of every row of the start state."""
    B, n = int(rho_hat.shape[0]), int(rho_hat.shape[1])
    with torch.no_grad():
        rho = ops.irfft(rho_hat * math.prod(ops.grid)).flatten(2)
        rho = rho[..., ::max(1, rho.shape[-1] // 64)][..., :64].transpose(1, 2)
        kBT = kBT[:, None].expand(rho.shape[:2]).reshape(-1)
        rho = rho.reshape(-1, n)
        want, got = model.f_local.mu_pointwise(rho, kBT), model.f_local.mu_pointwise_diff(rho, kBT)
        finite = torch.isfinite(want).all(-1)                       # a row that starts non-finite ends later
        if not bool(finite.any()):
            return
        want, got = want[finite], got[finite]
        off = float((got - want).abs().max())
        if not off <= math.sqrt(torch.finfo(want.dtype).eps) * float(want.abs().max()):
            raise ValueError(
                f"{type(model.f_local).__name__}: mu_pointwise_diff differs from mu_pointwise by {off:.2g} on the "
                f"start state, so the rollout would be another model's; a subclass that overrides one of them must "
                f"override both")


# ---------------------------------------------------------------------------
# M_s of several rows
# ---------------------------------------------------------------------------

def _bound_rows(M_bar: torch.Tensor, cells: torch.Tensor, margin: float, present: Optional[torch.Tensor] = None,
                block_factor: bool = False, log: bool = False) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """:func:`~aipf.rollout.imex._bound_stabiliser` for several rows at once: ``M_bar`` ``(b, n, n)``, ``cells``
    ``(b, N, n, n)``, ``present`` ``(b, n)``. Returns ``M_s`` ``(b, n, n)``, ``ok`` ``(b,)`` (``False`` where that
    function raises; ``M_s`` is NaN there) and its ``info`` with one entry per row."""
    n = int(M_bar.shape[-1])
    f64 = torch.float64
    eye = torch.eye(n, dtype=f64, device=M_bar.device)
    ok = torch.isfinite(M_bar).flatten(1).all(-1) & torch.isfinite(cells).flatten(1).all(-1)
    Mb = torch.where(ok[:, None, None], M_bar.to(f64), eye)
    lam, V = torch.linalg.eigh(0.5 * (Mb + Mb.transpose(-1, -2)))
    ok = ok & (lam[:, -1] > 0.0) & (lam[:, 0] >= -_STABILIZER_RTOL * lam[:, -1])
    lam = torch.where(ok[:, None], lam, torch.ones_like(lam))
    V = torch.where(ok[:, None, None], V, eye)
    floor = torch.maximum(lam, BOUND_RIDGE * lam[:, -1:])
    W = ((V * floor.rsqrt()[:, None]) @ V.transpose(-1, -2))[:, None]
    C = W @ torch.where(ok[:, None, None, None], cells.to(f64), eye) @ W
    fine = torch.isfinite(C).flatten(1).all(-1)
    ok = ok & fine
    C = torch.where(ok[:, None, None, None], C, eye)
    ratios = largest_eigenvalues(0.5 * (C + C.transpose(-1, -2)))
    r_raw, index = ratios.max(-1)
    r_used = r_raw.clamp(min=1.0)
    floored = (floor != lam).any(-1)
    M_f = (V * floor[:, None]) @ V.transpose(-1, -2)
    base = torch.where(floored[:, None, None], 0.5 * (M_f + M_f.transpose(-1, -2)), Mb)
    M_s = (margin * r_used)[:, None, None] * base
    blocks = {}
    if present is not None:
        every = present.all(-1)
        r_p, B, factor = r_used, base, torch.ones_like(r_used)
        if not bool(every.all()):
            sane = torch.where(ok[:, None, None, None], cells.to(f64), eye)
            r_p, B, factor = _block_ratios(0.5 * (base + base.transpose(-1, -2)), W[:, 0], sane, r_used, present,
                                           block_factor or log)
            applied = margin * factor if block_factor else torch.full_like(r_used, margin)
            M_s = torch.where(every[:, None, None], M_s, applied[:, None, None] * B)
            r_p = torch.where(every, r_used, r_p)
            factor = None if factor is None else torch.where(every, torch.ones_like(factor), factor)
        blocks = {"r_present": r_p, "r_block": factor}
    M_s = M_s.to(M_bar.dtype)
    ok = ok & torch.isfinite(M_s).flatten(1).all(-1)
    M_s = torch.where(ok[:, None, None], M_s, torch.full_like(M_s, float("nan")))
    cond = torch.where(lam[:, 0] > 0.0, lam[:, -1] / lam[:, 0], torch.full_like(r_raw, float("inf")))
    return M_s, ok, {"r_raw": r_raw, "r_used": r_used, "index": index, "ratios": ratios, "cond": cond,
                     "floored": floored, **blocks}


# ---------------------------------------------------------------------------
# the scheme
# ---------------------------------------------------------------------------

def _hessian_rows(model, rho_bar: torch.Tensor, kBT: torch.Tensor) -> torch.Tensor:
    """:func:`~aipf.rollout.imex.local_hessian` at ``rho_bar`` ``(b, n)``, ``kBT`` ``(b,)``: ``(b, n, n)``, a function
    of ``rho_bar`` and the parameters while gradients are on."""
    graph = torch.is_grad_enabled()
    rho = rho_bar if graph and rho_bar.requires_grad else rho_bar.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        f = model.f_local.f_pointwise(rho, kBT).sum()
        g = torch.autograd.grad(f, rho, create_graph=True)[0]
        H = torch.stack([torch.autograd.grad(g[:, a].sum(), rho, retain_graph=True, create_graph=graph)[0]
                         for a in range(rho.shape[-1])], dim=1)
    return H if graph else H.detach()


def _divided(z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``z / s``, exact at ``s = 1``, which torch's complex / real is not."""
    return torch.complex(z.real / s, z.imag / s)


def _inverse_rows(A: torch.Tensor) -> torch.Tensor:
    """:func:`~aipf.rollout.imex._inverse`, with NaN for a singular matrix where that one raises: a singular operator
    ends its row, not the batch."""
    if A.shape[-1] == 2:
        return _inverse(A)

    def inverse(a):
        inv, info = torch.linalg.inv_ex(a)
        return torch.where((info != 0)[..., None, None], torch.full_like(inv, float("nan")), inv)

    return in_matrix_batches(inverse, A)


def _check_leaves(out: torch.Tensor, known) -> None:
    """Refuse a graph that ends in a trainable tensor other than ``known``: its gradient would be lost."""
    known, seen, stack = {id(t) for t in known}, set(), [out.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        leaf = getattr(node, "variable", None)
        if leaf is not None and id(leaf) not in known:
            raise RuntimeError(
                f"checkpoint=True: a step reads a trainable tensor of shape {tuple(leaf.shape)} that was not among "
                f"model.parameters() at the call, and its gradient would be lost; register it as a parameter of the "
                f"model, or use checkpoint=False")
        stack.extend(edge[0] for edge in node.next_functions)


class _Recomputed(torch.autograd.Function):
    """``step(*args)`` without its graph: the backward pass takes the step again. ``tensors``: the ``count`` arguments
    of ``step`` (a tensor or ``None``), then ``scheme.parameters``. ``torch.utils.checkpoint`` would keep most of the
    graph here, because the step differentiates the free energy inside and so reads its own saved tensors."""

    @staticmethod
    def forward(ctx, step, scheme, count: int, *tensors):
        ctx.step, ctx.scheme, ctx.count = step, scheme, count
        ctx.model = [(p, p._version, p.requires_grad) for p in scheme.model.parameters()]
        ctx.save_for_backward(*tensors)                 # and an error if one is changed in place before the backward
        return step(*tensors[:count])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        needs, tensors, parameters = ctx.needs_input_grad[3:], ctx.saved_tensors, ctx.scheme.parameters
        now = list(ctx.scheme.model.parameters())
        if len(now) != len(ctx.model) or any(
                p is not q or p._version != version or p.requires_grad != trained
                for p, (q, version, trained) in zip(now, ctx.model)):
            raise RuntimeError("checkpoint=True: the model's parameters, trained or frozen, are not those of the call, "
                               "so the step cannot be taken again; use checkpoint=False (with "
                               "torch.func.functional_call too)")
        args = [t if t is None else t.detach().requires_grad_(need) for t, need in zip(tensors[:ctx.count], needs)]
        args[0].requires_grad_(True)            # else mu_pointwise_diff differentiates at a leaf of its own
        with torch.enable_grad():
            out = ctx.step(*args)
        inputs = [t for t, need in zip((*args, *parameters), needs) if need]
        _check_leaves(out, (*args, *parameters))
        grads = iter(torch.autograd.grad(out, inputs, grad, allow_unused=True))
        return (None, None, None, *(next(grads) if need else None for need in needs))


def _recomputed(step, scheme, args) -> torch.Tensor:
    return _Recomputed.apply(step, scheme, len(args), *args, *scheme.parameters)


class _Scheme:
    """What every step reads: the model, its operator set and the run's dtypes. The leading axis of every argument is
    the ``b`` rows that are still running."""

    def __init__(self, model, rho_hat0: torch.Tensor, ndim: int, real: torch.dtype, cplx: torch.dtype,
                 stabiliser_hessian: Optional[str]):
        self.stabiliser_hessian = stabiliser_hessian
        self.model, self.ndim, self.real, self.cplx = model, ndim, real, cplx
        self.n = int(rho_hat0.shape[1])
        self.ops = _scheme_ops(model, rho_hat0, self.n, ndim, real, rho_hat0.device)
        self.N = math.prod(self.ops.grid)
        self.eye = _identity(self.n, rho_hat0.device, real)
        self.cell = (1,) * ndim
        self.read_mu = False
        self.parameters = [p for p in model.parameters() if p.requires_grad]

    @contextmanager
    def reading(self) -> Iterator[None]:
        """The model as the scheme reads it: in eval mode, exact mode indices in float64, and ``mu_pointwise`` with
        its dependence on the state. Entered around the run and again inside a recomputed step, which runs after the
        call has returned."""
        model, f_local = self.model, self.model.f_local
        training = [m for m in model.modules() if m.training]
        had, before = "mu_pointwise" in f_local.__dict__, f_local.__dict__.get("mu_pointwise")
        mu_diff = f_local.mu_pointwise_diff

        def mu(rho, kBT):
            self.read_mu = True
            return mu_diff(rho, kBT)

        exact = exact_mode_indices(model) if self.real == torch.float64 else nullcontext()
        with exact:
            for m in training:
                m.training = False
            f_local.mu_pointwise = mu
            try:
                yield
            finally:
                if had:
                    f_local.mu_pointwise = before
                else:
                    del f_local.mu_pointwise
                for m in training:
                    m.training = True

    def per_row(self, v: torch.Tensor, extra: int) -> torch.Tensor:
        return v.view(-1, *(1,) * (self.ndim + extra))

    def mean(self, u: torch.Tensor) -> torch.Tensor:
        return u[DC[self.ndim]].real

    def wavevectors(self, boxes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(k2, W_hat(k))`` of ``boxes`` ``(b, ndim)``: ``(b, *half, 1, 1)`` and ``(b, *half, n, n)``."""
        kmag = torch.sqrt(k_squared(self.ops.k_axes(boxes)))[:, 0]
        return (kmag * kmag).unsqueeze(-1).unsqueeze(-1), self.model.kernel.w_hat(kmag)

    @torch.no_grad()
    def check_kernel(self, boxes, built) -> None:
        """:func:`~aipf.rollout.imex._check_kernel_psd` on ``W_hat`` at every wavenumber of ``boxes``, once each."""
        k2, W_k = built or self.wavevectors(boxes)
        k, at = k2.flatten().sort()
        new = torch.ones_like(at, dtype=torch.bool)
        new[1:] = k[1:] != k[:-1]
        _check_kernel_psd(W_k.reshape(-1, self.n, self.n)[at[new]])

    def correction(self, Hb, W_k) -> Tuple[torch.Tensor, List[dict]]:
        """What ``stabiliser_hessian`` adds to ``H``, a constant, and each row's entries for the log."""
        H = Hb if self.stabiliser_hessian == "psd_local" else self.hessian(W_k, Hb, None)
        C, clipped, lowest = psd_correction(H)
        count, lowest = clipped.reshape(len(Hb), -1).sum(-1), lowest.reshape(len(Hb), -1).amin(-1)
        return C, [{"n_clipped": c, "min_eig": e} for c, e in zip(count.tolist(), lowest.tolist())]

    def hessian(self, W_k, Hb, C) -> torch.Tensor:
        """``H = W_hat(k) + Hb``, plus the correction ``C`` at its place."""
        if C is not None and self.stabiliser_hessian == "psd_local":
            Hb, C = Hb + C, None
        H_k = W_k + Hb.view(-1, *self.cell, self.n, self.n)
        return H_k if C is None else H_k + C

    def operators(self, M_s, W_k, Hb, C, k2, dt) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(A^-1, dt k^2 M_s H)``."""
        H_k = self.hessian(W_k, Hb, C)
        dtL = self.per_row(dt, 2) * k2 * torch.einsum("bij,b...jk->b...ik", M_s, H_k)
        return _inverse_rows(self.eye + dtL).to(self.cplx), dtL.to(self.cplx)

    def advance(self, u, boxes, T, dt, A_inv, MH) -> torch.Tensor:
        F_hat = self.model(u, boxes, T)
        uh = u.permute(*CHANNEL_LAST[self.ndim]).unsqueeze(-1)
        Fh = F_hat.permute(*CHANNEL_LAST[self.ndim]).unsqueeze(-1)
        rhs = uh + self.per_row(dt, 2) * Fh + MH @ uh
        return hermitianize((A_inv @ rhs).squeeze(-1).permute(*CHANNEL_SECOND[self.ndim]), self.ops)

    def whole_step(self, u, boxes, T, dt, M_s, Hb, C) -> torch.Tensor:
        """One step from its inputs alone, for ``checkpoint``."""
        with self.reading():
            k2, W_k = self.wavevectors(boxes)
            return self.advance(u, boxes, T, dt, *self.operators(M_s, W_k, Hb, C, k2, dt))

    def size(self, u) -> torch.Tensor:
        """``(b,)``: the sum of the moduli of each row's modes, at least half its largest density."""
        return u.detach().abs().flatten(1).sum(-1)

    def floored(self, v, s, floor: float, recompute: bool) -> torch.Tensor:
        """The states ``v`` with ``s v >= floor`` in every cell and ``k = 0`` as it was (:func:`project_state` with
        ``"floor"``); a species whose mean is below the floor becomes uniform at its mean. A row that is nowhere below
        the floor is returned untouched: ``project_state`` repeats its pass for a whole batch, which would change that
        row by round-off."""
        u = v if s is None else s * v
        with torch.no_grad():
            lowest = self.ops.irfft(u * self.N).flatten(1).amin(-1)
            low = lowest < torch.tensor(floor, dtype=self.real, device=u.device)
        at = low.nonzero()[:, 0]
        if not len(at):
            return v
        u = u.index_select(0, at)
        if recompute:
            p = _recomputed(lambda x: project_state(x, self.ops, floor, state_proj="floor"), self, (u,))
        else:
            p = project_state(u, self.ops, floor, state_proj="floor")
        if s is not None:
            p = _divided(p, s.index_select(0, at))
            p[DC[self.ndim]] = v.index_select(0, at)[DC[self.ndim]]
        return p if len(at) == len(v) else v.index_copy(0, at, p)

    @torch.no_grad()
    def freeze(self, u, T, m_stab, margin, present, block_factor: bool,
               log: bool) -> Tuple[torch.Tensor, torch.Tensor, List[dict]]:
        """``(M_s (b, n, n), ok (b,), records)`` from the states ``u``; one log record per row when ``log``.
        ``present``: ``None``, or ``(b, n)``."""
        model, ndim, n, b = self.model, self.ndim, self.n, int(u.shape[0])
        source = m_stab if isinstance(m_stab, str) else str(m_stab)
        records: List[dict] = [{"source": source} for _ in range(b)] if log else []
        rho_bar = self.mean(u)
        if m_stab == "mean":
            M_s = self.mean_mobility(rho_bar, T)
        elif m_stab == BOUND and b > 1:
            M_bar = self.mean_mobility(rho_bar, T)
            cells = model.mobility(self.ops.irfft(u * self.N), T)
            cells = cells.permute(*MATRIX_LAST[ndim]).reshape(b, -1, n, n)
            M_s, ok, info = _bound_rows(M_bar, cells, margin, present, block_factor, log)
            for i in range(b if log else 0):
                if bool(ok[i]):
                    row = {key: value[i] if key == "ratios" else value[i].item() for key, value in info.items()}
                    if present is not None:
                        row["block_factor"] = block_factor
                    records[i].update(_bound_record(row, M_s[i], cells[i], margin, self.ops.grid))
        else:
            rows = []
            for i in range(b):
                rho, T_i = self.ops.irfft(u[i:i + 1] * self.N), T[i:i + 1]
                try:
                    if m_stab == BOUND:
                        M, cells, info = _bound_stabiliser(model, rho, rho_bar[i], T_i, n, ndim, margin,
                                                           None if present is None else present[i], block_factor, log)
                        if log:
                            records[i].update(_bound_record(info, M, cells, margin, self.ops.grid))
                    else:
                        M = max_norm_mobility(model, rho, T_i, ndim)
                except (StabiliserRefused, torch.linalg.LinAlgError):
                    M = torch.full((n, n), float("nan"), dtype=self.real, device=u.device)
                rows.append(M)
            M_s = torch.stack(rows)
        return M_s, torch.isfinite(M_s).flatten(1).all(-1), records

    def mean_mobility(self, rho_bar, T) -> torch.Tensor:
        """``model.mobility`` at each row's mean density, a one-cell field."""
        M = self.model.mobility(rho_bar.view(-1, self.n, *self.cell), T)
        return M[(Ellipsis,) + (0,) * self.ndim]


def rollout_imex_diff(model, rho_hat0: torch.Tensor, boxes: torch.Tensor, T, dt, n_steps: int, *, kB: float,
                      m_stab, bound_margin: Optional[float] = None, refresh_every: Optional[int] = None,
                      row_steps=None, density_scale: Optional[torch.Tensor] = None,
                      stabiliser_hessian: Optional[str] = None, bound_present: Optional[torch.Tensor] = None,
                      bound_block_factor: bool = False, keep_modes: Optional[torch.Tensor] = None,
                      state_floor: float = 0.0, save_every: int = 1,
                      checkpoint: bool = False, stabiliser_log: Optional[list] = None,
                      record_stabiliser: bool = False,
                      frozen_stabiliser: Optional[StabiliserRecord] = None) -> DiffRollout:
    """``n_steps`` deterministic steps of the ``B`` fields ``rho_hat0`` ``(B, n, *half spectrum)``, in two or three
    dimensions, with gradients while they are on. ``T`` and ``dt`` are one number or one per row. ``boxes`` is
    ``(B, ndim)``, or ``(B, n_steps, ndim)``, whose entry ``i`` is the box of step ``i + 1``, the one at its start;
    the mode indices do not change with the box. ``m_stab`` (``"mean"``, ``"max"`` or ``"bound"``), ``bound_margin``,
    ``refresh_every``, ``stabiliser_hessian``, ``bound_present`` (``(n,)``, or ``(B, n)`` with a mask per row) and
    ``bound_block_factor`` are those of :func:`~aipf.rollout.imex.rollout_imex`. ``Hess f_loc`` and ``W_hat`` follow
    the density scale and the box at every step; ``M_s`` follows ``refresh_every`` alone.

    ``density_scale`` ``(B, n_steps)``: the step from ``rho`` runs on the density ``s rho`` and its result is divided
    by ``s``, with ``k = 0`` written back, for a state kept per reference volume while the model reads the density in
    the actual one. ``keep_modes``, the mask of ``rollout_imex``, and ``state_floor`` act on the state after each step,
    in this order: the modes outside the mask are set to zero, then the density that the next step reads,
    ``s rho`` with its scale, is projected onto ``>= state_floor`` with every species' mean kept
    (:func:`~aipf.solve.project_state`). ``density_scale`` then has one more entry, ``(B, n_steps + 1)``, for the
    state after the last step. Off: ``None`` and ``0``.

    ``row_steps`` ``(B,)``: a row stops after that many steps. ``checkpoint``: recompute each step in the backward
    pass, which saves memory. ``stabiliser_log``, a list, receives the dict of ``rollout_imex`` with the
    row's index as ``row`` for every ``M_s`` computed. ``record_stabiliser`` returns ``M_s`` and the correction of
    ``stabiliser_hessian`` for every step, and ``frozen_stabiliser``, such a record, is used in their place: a finite
    difference then measures the derivative that the gradient takes, in which both are constant.

    A row whose ``M_s`` is refused, or whose state is not finite or has diverged (:data:`GROWTH_EXPONENT`), ends there;
    its states so far are kept and the other rows go on (:class:`DiffRollout`). There is no noise, no ``clamp_rho`` and
    no external field. A model with a ``stabilizer_mobility`` is refused, and so is one whose ``f_local`` has no
    ``mu_pointwise_diff``, or one with other values than ``mu_pointwise``, or whose forward pass does not read
    ``f_local.mu_pointwise``."""
    _check_model(model, m_stab)
    margin = _check_bound_margin(m_stab, bound_margin, None)
    refresh_every = _check_refresh_every(refresh_every)
    stabiliser_hessian = _check_stabiliser_hessian(stabiliser_hessian)
    if stabiliser_log is not None and not isinstance(stabiliser_log, list):
        raise TypeError(f"stabiliser_log must be None or a list, got {type(stabiliser_log).__name__}")
    n_steps, save_every = _count(n_steps, "n_steps"), _count(save_every, "save_every")
    ndim = model_ndim(model)
    if rho_hat0.dim() != ndim + 2:
        raise ValueError(f"rho_hat0 must be (B, n, *half spectrum) with {ndim} spatial axes, got "
                         f"{tuple(rho_hat0.shape)}")
    real, cplx = working_dtypes(model, rho_hat0, "rollout_imex_diff")
    device, B, n = rho_hat0.device, int(rho_hat0.shape[0]), int(rho_hat0.shape[1])
    present = _check_bound_present(bound_present, bound_block_factor, m_stab, n, B, device)
    keep_mask, floor = _check_keep_modes(keep_modes, rho_hat0, model), _check_state_floor(state_floor, real)
    last = _row_steps(row_steps, B, n_steps, save_every)
    box_path, box_moved = _box_path(boxes, B, n_steps, ndim, real, device)
    scale, scale_moved = _scale_path(density_scale, B, n_steps + (floor > 0.0), real, device)
    T_row, dt_row = _per_row(T, B, "T"), _per_row(dt, B, "dt")
    T_all = torch.tensor(T_row, dtype=real, device=device)
    dt_all = torch.tensor(dt_row, dtype=real, device=device)
    kBT_all = torch.tensor([kB * t for t in T_row], dtype=real, device=device)
    M_shape = (n_steps, B, n, n)
    C_shape = {None: None, "psd_local": M_shape,
               "psd_total": (n_steps, B, *rho_hat0.shape[2:], n, n)}[stabiliser_hessian]
    frozen, frozen_C = _check_frozen(frozen_stabiliser, M_shape, C_shape, real, device)
    record = record_C = None
    if record_stabiliser:
        record = torch.full(M_shape, float("nan"), dtype=real, device=device)
        record_C = None if C_shape is None else torch.full(C_shape, float("nan"), dtype=real, device=device)

    scheme = _Scheme(model, rho_hat0, ndim, real, cplx, stabiliser_hessian)
    _check_mu(model, rho_hat0 if scale is None else scheme.per_row(scale[:, 0], 1) * rho_hat0, scheme.ops, kBT_all)
    limit = torch.finfo(real).max ** GROWTH_EXPONENT * scheme.size(rho_hat0)
    steps_ok, fail_kind = list(last), [COMPLETED] * B
    rows, state = list(range(B)), rho_hat0          # the running rows, ascending, and their states
    saved = [rho_hat0]
    M_s = C = None
    entries: List[dict] = []                        # log entries whose H is not built yet

    def index(positions) -> torch.Tensor:
        return torch.tensor(positions, dtype=torch.long, device=device)

    with scheme.reading():
        for step in range(1, n_steps + 1):
            i = step - 1
            keep = [j for j, b in enumerate(rows) if last[b] >= step]
            stale = len(keep) < len(rows)                    # operators built for other rows
            if stale:
                rows, state = [rows[j] for j in keep], state.index_select(0, index(keep))
                M_s = M_s.index_select(0, index(keep))
            if frozen is not None or step == 1 or (refresh_every is not None and i % refresh_every == 0):
                M_s = None
            while rows:
                at = index(rows)
                T_t, dt_t = T_all[at], dt_all[at]
                box = box_path[at, i if box_path.shape[1] > 1 else 0]
                s = None if scale is None else scheme.per_row(scale[at, i], 1)
                u = state if s is None else s * state
                new_M = M_s is None
                bad: List[int] = []
                if new_M:
                    if frozen is not None:
                        M_s = frozen[i, at]
                        ok = torch.isfinite(M_s).flatten(1).all(-1)
                    else:
                        M_s, ok, entries = scheme.freeze(
                            u, T_t, m_stab, margin, None if present is None else present[at], bound_block_factor,
                            stabiliser_log is not None)
                    if record is not None:
                        record[i, at] = M_s
                    good = ok.tolist()
                    entries = [{"step": i, "row": b, **e} for b, e, g in zip(rows, entries, good) if g]
                    bad = [j for j, g in enumerate(good) if not g]
                    kind = REFUSED_STABILISER
                elif record is not None:
                    record[i, at] = M_s
                if not bad:
                    first = step == 1 or stale
                    recompute = checkpoint and torch.is_grad_enabled()
                    if first or scale_moved[i]:
                        Hb = _hessian_rows(model, scheme.mean(u), kBT_all[at])
                    if not recompute and (first or box_moved[i]):
                        k2, W_k = scheme.wavevectors(box)
                    if stabiliser_hessian == "psd_local" and (step == 1 or box_moved[i]):
                        scheme.check_kernel(box, None if recompute else (k2, W_k))
                    if frozen_C is not None:
                        C = frozen_C[i, at]
                    elif stabiliser_hessian is not None and (
                            first or scale_moved[i] or (box_moved[i] and stabiliser_hessian == "psd_total")):
                        with torch.no_grad():
                            C, clipped = scheme.correction(Hb, scheme.wavevectors(box)[1] if recompute else W_k)
                    if record_C is not None:
                        record_C[i, at] = C
                    if entries:
                        if stabiliser_hessian is not None:
                            entries = [{**e, **c} for e, c in zip(entries, clipped)]
                        stabiliser_log.extend(entries)
                        entries = []
                    if recompute:
                        out = _recomputed(scheme.whole_step, scheme, (u, box, T_t, dt_t, M_s, Hb, C))
                    else:
                        if first or box_moved[i] or scale_moved[i] or new_M:
                            A_inv, MH = scheme.operators(M_s, W_k, Hb, C, k2, dt_t)
                        out = scheme.advance(u, box, T_t, dt_t, A_inv, MH)
                    if not scheme.read_mu:
                        raise TypeError(
                            f"the forward pass of {type(model).__name__} does not read f_local.mu_pointwise, so "
                            f"mu_pointwise_diff cannot restore the dependence of mu on the state, and the gradient "
                            f"may be wrong")
                    within = scheme.size(out if s is None else out / s) <= limit[at]        # False for a NaN
                    bad = [j for j, g in enumerate(within.tolist()) if not g]
                    kind = NON_FINITE_STATE
                if not bad:
                    break
                # The step is taken again without the failed rows: inside a shared graph, even a zero gradient
                # through an infinite derivative would be NaN.
                for j in bad:
                    steps_ok[rows[j]], fail_kind[rows[j]] = i, kind
                keep = [j for j in range(len(rows)) if j not in bad]
                rows, state = [rows[j] for j in keep], state.index_select(0, index(keep))
                M_s, stale = M_s.index_select(0, index(keep)), True
            if rows:
                if s is not None:
                    out = _divided(out, s)
                    out[DC[ndim]] = state[DC[ndim]]
                if keep_mask is not None:
                    out = _keep_only(out, keep_mask)
                if floor > 0.0:
                    s = None if scale is None else scheme.per_row(scale[at, step], 1)
                    out = scheme.floored(out, s, floor, recompute)
                state = out
            if step % save_every == 0 or step == n_steps:
                if len(rows) == B:
                    saved.append(state)
                else:
                    zero = torch.zeros((B, *rho_hat0.shape[1:]), dtype=rho_hat0.dtype, device=device)
                    saved.append(zero.index_copy(0, index(rows), state) if rows else zero)
    return DiffRollout(states=torch.stack(saved), steps_ok=torch.tensor(steps_ok, device=device),
                       fail_kind=torch.tensor(fail_kind, device=device),
                       stabiliser=None if record is None else StabiliserRecord(record, record_C))

"""Fused per-cell GPU kernels for the pointwise parts of a model: ``mu_loc = d f_loc / d rho`` and ``M(rho, T)``.

:func:`build_cell_fn` reads the structure of ``model.f_local`` and of the model's mobility (which heads
exist, layer sizes, activations, Taylor exponents, ideal form, T-basis heads, mobility shape, prefactor and
T form), emits one CUDA C kernel that evaluates, per cell, the ideal term and every excess net forward and
then backward by hand (analytic reverse mode), plus the mobility matrix, and compiles it with NVRTC
(:mod:`aipf.rollout._nvrtc`). One thread owns one cell, or, for nets wider than 32 units, a small group
of threads owns one cell and splits the units of every layer (:func:`auto_group`); every intermediate
stays in registers and the result does not depend on the group size. ``mu_loc`` is taken at one kBT per
row of the batch, or at one kBT per cell (a temperature field: :class:`CellFn`'s ``cell_kbt``).

Arithmetic follows the unfused path formula by formula: the GELU erf form, softplus with its threshold,
``log1p`` in the lattice ideal term, the clamp's NaN rule, and a separate rounding wherever the unfused
path ends one kernel and starts the next (``mu + kBT * dg`` is a product rounded, then a sum rounded).
Matrix products accumulate in fp32 with fused multiply-add, one input at a time, bias last, so they agree
with cuBLAS at round-off level (often bit for bit, which is not guaranteed: cuBLAS may pick another
kernel). No fast-math, no TF32, no flush-to-zero.

Every parameter and buffer the kernel uses (net weights, the mobility's prefactor and activation
energies, the temperature reference and T-basis constants) is copied out of the model when the
:class:`CellFn` is built: a later optimiser step or ``load_state_dict`` is not seen until
:meth:`CellFn.refresh` (no compilation; device-to-device copies, plus one host read of a Taylor term's
exponents) or a new :func:`build_cell_fn`. Compiled images are cached per structure (sizes, forms and
the few scalar constants that enter the source); weights are data, never compiled in.

Only an fp32 model on a CUDA device is generated; anything else gives ``None`` so a caller falls back to
the module. A method replaced on the instance (``f_local.mu_pointwise``, ``model.mobility``, a mobility
module's ``forward``) and a forward hook or forward pre-hook on the model, on any module of ``f_local`` or
on any module of the mobility (:func:`forward_hooks`) are code the kernel cannot see: the builder then
gives ``None`` (``M = None`` when only the mobility is concerned), and a :class:`CellFn` refuses to run
once such a replacement or hook appears, or once the model's attribute that held ``f_local`` or the
mobility module (``_mobility``) at the build holds another module. The one replacement accepted is
:func:`aipf.rollout.imex.pointwise_guard` with the kernel's own ``clamp_rho``.

A custom ``f_local`` opts in by defining ``cell_kernel_spec(self) -> LocalSpec`` (see :class:`LocalSpec`,
:class:`MLPNet`, :class:`ICNNNet`); its own ``mu_pointwise`` must compute the same function. A model's
mobility is generated only for :class:`~aipf.mobility.Mobility` reached through the nonlocal-kernel
model's ``mobility``; anything else (a custom module, a gradient-dependent mobility) gives ``M = None``.

Covered forms (:func:`coverage` reports them per model):

- ``FLocal`` split form: ``u`` as ICNN, MLP (with or without the gauge fix) or Taylor series (ratio or
  difference variable, full or even degree); ``g_exc`` as ICNN or MLP; mirror symmetry; ``T ln T`` and
  ``T^2`` heads (orthogonalised or not); input scaling. ``FLocal`` joint form of any depth.
- Ideal term: gas or lattice. Activations: GELU (erf form), tanh, SiLU, softplus (any beta, threshold).
- Mobility: fixed, constant, MLP of ``rho`` or of ``(rho, T)`` (Cholesky factor), lattice scalar with
  mole-fraction or partial-density factor, without or with an Arrhenius factor.
- Not covered (``None``): GELU tanh approximation, deferred T heads, models without ``f_local``.
"""
from __future__ import annotations

import hashlib
import math
import struct
import threading
import types
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------------------------------
# The structure: what a kernel is generated from.
# ---------------------------------------------------------------------------------------------------

#: Activations the generator knows, by name.
ACTIVATIONS: Tuple[str, ...] = ("gelu", "tanh", "silu", "softplus")

#: Matrix-product modes. ``"ieee"`` (fp32 multiply-add) is the default and the only fp32 one; the others
#: (tiled backend only) use tensor cores and are opt-in: ``"tf32x3"`` differs from fp32 at round-off level,
#: ``"fp16"`` changes single trajectories and is for stochastic ensemble runs only. Plain TF32 is not offered.
MATMUL_MODES: Tuple[str, ...] = ("ieee", "tf32x3", "fp16")

#: Backends: ``"thread"`` (one CUDA thread per cell, NVRTC), ``"tiled"`` (a Triton program per block of
#: cells, every layer a matrix product over the block), ``"auto"`` (see :func:`choose_backend`).
BACKENDS: Tuple[str, ...] = ("auto", "thread", "tiled")

#: Two threads per cell (:func:`auto_group`) when the weight matrices together have more entries than this.
GROUP_ABOVE = 1024


@dataclass
class Dense:
    """``y = x W^T + b``; ``weight`` ``(out, in)``, ``bias`` ``(out,)`` or ``None``."""
    weight: torch.Tensor
    bias: Optional[torch.Tensor]

    @property
    def n_out(self) -> int:
        return int(self.weight.shape[0])

    @property
    def n_in(self) -> int:
        return int(self.weight.shape[1])


@dataclass
class MLPNet:
    """Linear layers with one activation between consecutive layers and none after the last.
    ``softplus_beta`` / ``softplus_threshold`` are read only when ``activation == "softplus"``."""
    layers: List[Dense]
    activation: str
    softplus_beta: float = 1.0
    softplus_threshold: float = 20.0

    @property
    def n_in(self) -> int:
        return self.layers[0].n_in

    @property
    def n_out(self) -> int:
        return self.layers[-1].n_out


@dataclass
class ICNNNet:
    """``z_1 = softplus(W_0 x + b_0)``, ``z_{k+1} = softplus(z_k A_k^T + (W_k x + b_k))``,
    ``out = z_K . a + (w . x + b)``. ``A_k`` and ``a`` are the non-negative matrices themselves
    (already through their softplus), ``skip`` the linear term ``(1, n_in)``."""
    first: Dense
    hidden: List[Tuple[torch.Tensor, Dense]]
    a_out: torch.Tensor
    skip: Dense

    @property
    def n_in(self) -> int:
        return self.first.n_in


@dataclass
class TaylorNet:
    """``u = sum_e c_e prod_s z_s^{e_s}``; ``variable="ratio"``: ``z = rho / rho_ref - 1``,
    ``"difference"``: ``z = rho - rho_ref``."""
    exps: List[Tuple[int, ...]]
    coefs: torch.Tensor
    rho_ref: torch.Tensor
    variable: str
    degree: int

    @property
    def n_in(self) -> int:
        return int(self.rho_ref.numel())


@dataclass
class Term:
    """One excess contribution to ``mu``: ``mu <- mu (+|-) c * d net(x) / d rho``.
    ``coef``: the slot ``c`` (``None``: no factor, ``mu + grad``). ``in_ref``: the net reads
    ``rho / in_ref - 1``. ``mirror``: the net is ``(net(x) + net(1 - x)) / 2``. ``t_slot``: one more net
    input, the slot's value (the joint form's ``kBT / kBT_ref``). ``grad_shift``: subtracted from the
    net's gradient (the gauge-fixed energy's slope at its reference). Slots are per row, or per cell with
    one kBT per cell (:class:`LocalSpec`)."""
    net: object
    coef: Optional[int] = None
    subtract: bool = False
    in_ref: Optional[torch.Tensor] = None
    mirror: bool = False
    t_slot: Optional[int] = None
    grad_shift: Optional[torch.Tensor] = None


@dataclass
class LocalSpec:
    """``mu = mu_id(rho, kBT)`` then each :class:`Term` in order. ``ideal``: ``"gas"``, ``"lattice"`` or
    ``None``. ``row_fn(kBT) -> [ (B,) tensors ]`` gives the per-row slots 1.. (slot 0 is ``kBT``); it runs
    in torch on the ``(B,)`` vector, so it can call the model's own temperature functions. With one kBT
    per cell (:class:`CellFn`'s ``cell_kbt``) it runs on the ``(ncell,)`` vector instead, so it must act
    value by value."""
    n: int
    ideal: Optional[str]
    rho_eps: float
    terms: List[Term]
    row_fn: Optional[Callable[[torch.Tensor], List[torch.Tensor]]] = None
    n_row: int = 1


@dataclass
class MobilitySpec:
    """``M = (L L^T) * (s_i s_j) [* (a_i a_j)]`` with ``L`` from ``raw`` or ``net``, or the one-field
    lattice scalar ``M = r (1 - r) fac``. ``row_fn(T) -> [ (B,) tensors ]`` gives its per-row slots:
    ``a_i`` (Arrhenius), ``fac`` (lattice scalar) or ``T`` (a net reading ``T``)."""
    n: int
    kind: str
    prefactor: str = "partial_density"
    raw: Optional[torch.Tensor] = None
    net: Optional[MLPNet] = None
    in_ref: Optional[torch.Tensor] = None
    with_T: bool = False
    arrhenius: bool = False
    rho_eps: float = 0.0
    row_fn: Optional[Callable[[torch.Tensor], List[torch.Tensor]]] = None
    n_row: int = 0


# ---------------------------------------------------------------------------------------------------
# Parsing aipf modules into the structure.
# ---------------------------------------------------------------------------------------------------

def _activation_name(mod: nn.Module) -> Optional[Tuple[str, float, float]]:
    if isinstance(mod, nn.GELU):
        return ("gelu", 1.0, 20.0) if mod.approximate == "none" else None
    if isinstance(mod, nn.Tanh):
        return ("tanh", 1.0, 20.0)
    if isinstance(mod, nn.SiLU):
        return ("silu", 1.0, 20.0)
    if isinstance(mod, nn.Softplus):
        return ("softplus", float(mod.beta), float(mod.threshold))
    return None


def _dense(lin: nn.Linear) -> Dense:
    return Dense(lin.weight.detach(), None if lin.bias is None else lin.bias.detach())


def mlp_from_sequential(seq: nn.Sequential) -> Optional[MLPNet]:
    """``Linear, act, Linear, act, ..., Linear`` with one activation type; ``None`` otherwise."""
    mods = list(seq)
    if len(mods) < 1 or len(mods) % 2 != 1:
        return None
    layers, acts = [], []
    for k, m in enumerate(mods):
        if k % 2 == 0:
            if type(m) is not nn.Linear:
                return None
            layers.append(_dense(m))
        else:
            a = _activation_name(m)
            if a is None:
                return None
            acts.append(a)
    if len(set(acts)) > 1:
        return None
    for a, b in zip(layers[:-1], layers[1:]):
        if a.n_out != b.n_in:
            return None
    name, beta, thr = acts[0] if acts else ("gelu", 1.0, 20.0)
    return MLPNet(layers, name, beta, thr)


def icnn_from_module(net) -> ICNNNet:
    """The two-layer input-convex net of :mod:`aipf.functional.local_forms`."""
    A = F.softplus(net.A1_raw.detach())
    a = F.softplus(net.a2_raw.detach())
    return ICNNNet(first=_dense(net.W0), hidden=[(A, _dense(net.W1))], a_out=a,
                   skip=_dense(net.w2))


def _net_structure(net) -> Optional[object]:
    from aipf.functional.local_forms import ICNN, GeneralMLP, TaylorEnergy
    if type(net) is ICNN:
        return icnn_from_module(net)
    if type(net) is GeneralMLP:
        mlp = mlp_from_sequential(net.net)
        return mlp if (mlp is not None and mlp.n_out == 1) else None
    if type(net) is TaylorEnergy:
        return TaylorNet(exps=[tuple(int(v) for v in e) for e in net.exps.tolist()],
                         coefs=net.coefs.detach(), rho_ref=net.rho_ref.detach(),
                         variable=net.variable, degree=int(net.degree))
    return None


def _gauge_slope(mlp_energy) -> torch.Tensor:
    """``grad(u_raw)(rho_ref)``, by the module's own autograd, as its forward computes it."""
    dtype = next(mlp_energy.net.parameters()).dtype
    ref = (mlp_energy.rho_ref.detach().clone().to(dtype)
           .unsqueeze(0).requires_grad_(True))
    with torch.enable_grad():
        u_ref = mlp_energy.net(ref)
        g_ref = torch.autograd.grad(u_ref.sum(), ref)[0]
    return g_ref.detach().reshape(-1)


class _Frozen:
    """Copies of the attributes a row function reads, with the module's own methods bound to the copy:
    a row is computed by the module's code from the values of the last build or refresh."""

    def __init__(self, module, attrs: Sequence[str], methods: Sequence[str]):
        for a in attrs:
            if hasattr(module, a):
                v = getattr(module, a)
                setattr(self, a, v.detach().clone() if isinstance(v, torch.Tensor) else v)
        for m in methods:
            setattr(self, m, types.MethodType(getattr(type(module), m), self))


def _frozen_tbasis(f_local) -> _Frozen:
    return _Frozen(f_local, ("kBT_ref", "tbasis_ortho", "_ortho_tlnt_a", "_ortho_tlnt_b",
                             "_ortho_t2_a", "_ortho_t2_b"),
                   ("_kBT_ratio", "_ortho_subtract", "_c_TlnT", "_c_T2"))


def describe_f_local(f_local) -> Optional[LocalSpec]:
    """The :class:`LocalSpec` of ``f_local``, or ``None`` when its structure is not supported."""
    hook = getattr(f_local, "cell_kernel_spec", None)
    if callable(hook):
        return hook()
    from aipf.functional.local_forms import FLocal, MLPEnergy, JointEnergy, ICNN, TaylorEnergy
    if type(f_local) is not FLocal:
        return None
    if getattr(f_local, "_pending_T_heads", False):
        return None
    n = int(f_local.n_species)
    in_ref = None if f_local.in_ref is None else f_local.in_ref.detach()
    tb = _frozen_tbasis(f_local)
    terms: List[Term] = []
    slots: List[Callable[[torch.Tensor], torch.Tensor]] = []

    def slot(fn) -> int:
        slots.append(fn)
        return len(slots)          # slot 0 is kBT itself

    if f_local.f_exc_form == "joint":
        if type(f_local.u_joint_net) is not JointEnergy:
            return None
        mlp = mlp_from_sequential(f_local.u_joint_net.net)
        if mlp is None or mlp.n_in != n + 1 or mlp.n_out != 1:
            return None
        t = slot(lambda kBT, _f=tb: _f._kBT_ratio(kBT).detach())
        terms.append(Term(mlp, coef=None, in_ref=in_ref, t_slot=t))
    else:
        u = f_local.u_net
        if type(u) is MLPEnergy:
            mlp = _net_structure(u.net)
            if mlp is None:
                return None
            shift = _gauge_slope(u) if u.gauge_fix else None
            terms.append(Term(mlp, coef=None, in_ref=in_ref, grad_shift=shift))
        elif type(u) in (ICNN, TaylorEnergy):
            terms.append(Term(_net_structure(u), coef=None, in_ref=in_ref))
        else:
            return None
        g = _net_structure(f_local.g_net)
        if g is None or isinstance(g, TaylorNet):
            return None
        terms.append(Term(g, coef=0, in_ref=in_ref, mirror=(f_local.g_symmetry == "mirror")))
        if f_local.enable_TlnT:
            gh = _net_structure(f_local.g_hat_net)
            if gh is None:
                return None
            terms.append(Term(gh, coef=slot(lambda kBT, _f=tb: _f._c_TlnT(kBT)),
                              in_ref=in_ref))
        if f_local.enable_T2:
            gt = _net_structure(f_local.g_tilde_net)
            if gt is None:
                return None
            terms.append(Term(gt, coef=slot(lambda kBT, _f=tb: _f._c_T2(kBT)),
                              in_ref=in_ref))

    def row_fn(kBT, _slots=tuple(slots)):
        return [fn(kBT) for fn in _slots]

    return LocalSpec(n=n, ideal=f_local.ideal_form, rho_eps=float(f_local.rho_eps),
                     terms=terms, row_fn=row_fn, n_row=1 + len(slots))


def _is_guard(fn, owner, name: str, floor: Optional[float]) -> bool:
    """``fn`` is :func:`~aipf.rollout.imex.pointwise_guard`'s wrapper with floor ``floor`` around
    ``owner``'s own class method ``name`` (the guard the kernel itself applies)."""
    if floor is None or getattr(fn, "__module__", None) != "aipf.rollout.imex":
        return False
    if not getattr(fn, "__qualname__", "").startswith("pointwise_guard.<locals>."):
        return False
    d = getattr(fn, "__defaults__", None) or ()
    if len(d) != 2 or float(d[1]) != float(floor):
        return False
    inner = d[0]
    return (getattr(inner, "__self__", None) is owner
            and getattr(inner, "__func__", None) is getattr(type(owner), name, None))


def instance_overrides(f_local=None, mobility_module=None, model=None,
                       clamp_rho: Optional[float] = None) -> List[str]:
    """The methods replaced on these instances that a kernel would bypass: ``f_local.mu_pointwise``,
    the mobility module's ``forward`` and ``model.mobility``, except
    :func:`~aipf.rollout.imex.pointwise_guard`'s wrapper with floor ``clamp_rho``."""
    found = []
    for obj, name in ((f_local, "mu_pointwise"), (mobility_module, "forward"), (model, "mobility")):
        if obj is None:
            continue
        fn = obj.__dict__.get(name)
        if fn is not None and not _is_guard(fn, obj, name, clamp_rho):
            found.append(f"{type(obj).__name__}.{name}")
    return found


def _hook_sites(model=None, f_local=None, mobility_module=None) -> Tuple[Tuple[str, nn.Module], ...]:
    """``(label, module)`` for every module whose forward hooks a kernel would bypass: ``model`` itself, and
    every module of ``f_local`` and of ``mobility_module`` (their ``mu_pointwise`` and ``forward`` call
    their submodules). ``None`` parts are skipped."""
    sites: List[Tuple[str, nn.Module]] = []
    if isinstance(model, nn.Module):
        sites.append((type(model).__name__, model))
    for label, part in (("f_local", f_local), ("mobility", mobility_module)):
        if isinstance(part, nn.Module):
            sites.extend((f"{label}.{name}" if name else label, mod) for name, mod in part.named_modules())
    return tuple(sites)


def _hooked(mod: nn.Module) -> bool:
    return bool(mod._forward_hooks or mod._forward_pre_hooks)


def forward_hooks(model=None, f_local=None, mobility_module=None) -> List[str]:
    """The modules with a forward hook or forward pre-hook registered that a kernel would bypass: ``model``
    itself, and any module of ``f_local`` or of ``mobility_module`` (labelled ``f_local.<name>``,
    ``mobility.<name>``). Hooks registered for every module at once
    (``torch.nn.modules.module.register_module_forward_hook``) are not counted."""
    return [label for label, mod in _hook_sites(model, f_local, mobility_module) if _hooked(mod)]


def _model_slots(model, *parts) -> Tuple[Tuple[str, nn.Module], ...]:
    """``(name, module)`` for every submodule attribute of ``model`` that holds one of ``parts`` now."""
    if not isinstance(model, nn.Module):
        return ()
    return tuple((name, mod) for name, mod in model._modules.items()
                 if mod is not None and any(mod is p for p in parts if p is not None))


def describe_mobility(model) -> Optional[MobilitySpec]:
    """The :class:`MobilitySpec` of ``model.mobility``, or ``None`` when it is not a generated form:
    only the nonlocal-kernel model's ``mobility`` (the :class:`~aipf.mobility.Mobility` it composes,
    fed the literal ``T``) is generated."""
    from aipf.functional.nonlocal_kernel import NonlocalKernel
    if not isinstance(model, NonlocalKernel) or type(model).mobility is not NonlocalKernel.mobility:
        return None
    return describe_mobility_module(getattr(model, "_mobility", None))


def describe_mobility_module(mob) -> Optional[MobilitySpec]:
    """The :class:`MobilitySpec` of an :class:`~aipf.mobility.Mobility` called on flat cells
    ``(P, n)``, ``T`` ``(P,)``; ``None`` for any other module."""
    from aipf.mobility import Mobility
    if type(mob) is not Mobility:
        return None
    n = int(mob.n_species)
    if mob.shape_form == "lattice_scalar":
        def row_lat(T, _m=_Frozen(mob, ("_log_gamma", "_Ea_raw", "t_form", "kB", "t_ref"), ())):
            fac = torch.exp(_m._log_gamma).expand_as(T)
            if _m.t_form == "arrhenius":
                fac = fac * torch.exp(-F.softplus(_m._Ea_raw)
                                      * (1.0 / (_m.kB * T) - 1.0 / (_m.kB * _m.t_ref)))
            return [fac]
        return MobilitySpec(n=1, kind="lattice_scalar", prefactor="mole_fraction",
                            rho_eps=float(mob.rho_eps), row_fn=row_lat, n_row=1)
    spec = MobilitySpec(n=n, kind="cholesky", prefactor=mob.prefactor_form,
                        arrhenius=(mob.t_form == "arrhenius"))
    if mob.shape_form in ("fixed", "constant"):
        spec.raw = mob._raw.detach().reshape(-1)
        if spec.raw.numel() != n * (n + 1) // 2:
            return None
    else:
        net = mlp_from_sequential(mob.m_net)
        if net is None or net.n_out != n * (n + 1) // 2:
            return None
        spec.net = net
        spec.with_T = mob.shape_form == "mlp_rho_t"
        spec.in_ref = None if mob.in_ref is None else mob.in_ref.detach()

    def row_mob(T, _m=_Frozen(mob, ("_activation_energy_raw", "kB", "t_ref", "n_species"), ()),
                _s=spec):
        out = []
        if _s.with_T:
            out.append(T)
        if _s.arrhenius:
            E = F.softplus(_m._activation_energy_raw)
            inv = (1.0 / (_m.kB * T.unsqueeze(-1)) - 1.0 / (_m.kB * _m.t_ref))
            c = torch.exp(-E * inv).clamp(min=0.0)
            a = torch.sqrt(c)                                   # (B, n)
            out.extend(a[:, i] for i in range(_m.n_species))
        return out
    spec.row_fn = row_mob
    spec.n_row = (1 if spec.with_T else 0) + (n if spec.arrhenius else 0)
    return spec


# ---------------------------------------------------------------------------------------------------
# Code generation.
# ---------------------------------------------------------------------------------------------------

def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _lit(v: float) -> str:
    """An exact fp32 constant (the value ``float(v)`` rounds to, as torch's scalar arguments do)."""
    return f"__int_as_float(0x{_f32_bits(v):08x})"


_K_ALPHA = _lit(math.sqrt(0.5))                                  # M_SQRT1_2
_K_BETA = _lit((2.0 / math.sqrt(math.pi)) * math.sqrt(0.5) * 0.5)  # M_2_SQRTPI * M_SQRT1_2 * 0.5

_PRELUDE = r"""
__device__ __forceinline__ float clamp_min_(float v, float lo) { return isnan(v) ? v : fmaxf(v, lo); }
__device__ __forceinline__ float clamp_(float v, float lo, float hi) {
  return isnan(v) ? v : fminf(fmaxf(v, lo), hi); }
__device__ __forceinline__ float gelu_f(float x) {
  return x * 0.5f * (1.0f + erff(x * KALPHA)); }
__device__ __forceinline__ float gelu_b(float dy, float x) {
  const float cdf = 0.5f * (1.0f + erff(x * KALPHA));
  const float pdf = expf(-0.5f * x * x) * KBETA;
  return dy * (cdf + x * pdf); }
__device__ __forceinline__ float tanh_f(float x) { return tanhf(x); }
__device__ __forceinline__ float tanh_b(float dy, float x) { const float y = tanhf(x); return dy * (1.0f - y * y); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_b(float dy, float x) {
  const float s = 1.0f / (1.0f + expf(-x));
  return dy * s * (1.0f + x * (1.0f - s)); }
__device__ __forceinline__ float softplus_f(float x, float beta, float thr) {
  return (x * beta) > thr ? x : (log1pf(expf(x * beta))) / beta; }
__device__ __forceinline__ float softplus_b(float dy, float x, float beta, float thr) {
  const float z = expf(x * beta);
  return (x * beta) > thr ? dy : dy * z / (z + 1.0f); }
__device__ __forceinline__ float ipow_(float x, int e) {
  return e == 0 ? 1.0f : (e == 1 ? x : (e == 2 ? x * x : (e == 3 ? x * x * x : powf(x, (float)e)))); }
"""


class _Weights:
    """The packed fp32 weight vector and each tensor's offset in it."""

    def __init__(self):
        self.parts: List[torch.Tensor] = []
        self.size = 0
        self._seen: Dict[int, Tuple[torch.Tensor, int]] = {}

    def add(self, t: torch.Tensor, transpose: bool = False, align: int = 1) -> int:
        """The offset of ``t`` (of ``t^T`` with ``transpose``), a multiple of ``align`` floats; a tensor
        added twice (a net evaluated twice) is stored once."""
        key = (id(t), transpose)
        hit = self._seen.get(key)
        if hit is not None and hit[0] is t and hit[1] % align == 0:
            return hit[1]
        pad = -self.size % align
        if pad:
            self.parts.append(torch.zeros(pad, dtype=torch.float32, device=t.device))
            self.size += pad
        off = self.size
        src = t.detach().t() if transpose else t.detach()
        flat = src.reshape(-1).to(torch.float32)
        self.parts.append(flat)
        self.size += int(flat.numel())
        self._seen[key] = (t, off)
        return off

    def tensor(self, device) -> torch.Tensor:
        if not self.parts:
            return torch.zeros(1, dtype=torch.float32, device=device)
        return torch.cat([p.to(device) for p in self.parts]).contiguous()


#: A matrix product with more weights than this keeps its outer loop rolled: a fully unrolled 64 x 64 layer
#: takes minutes to compile, spills anyway, and measured slower than the rolled loop (whose output
#: array then lives in local memory).
UNROLL_LIMIT = 1024


class _Emitter:
    def __init__(self, weights: _Weights):
        self.w = weights
        self.lines: List[str] = []
        self.k = 0

    @staticmethod
    def outer(n_weights: int) -> str:
        return "#pragma unroll" if n_weights <= UNROLL_LIMIT else "#pragma unroll 1"

    def name(self, stem: str) -> str:
        self.k += 1
        return f"{stem}{self.k}"

    def emit(self, line: str) -> None:
        self.lines.append(line)

    # ---- one dense layer, forward: out[i] = (sum_j W[i,j] x[j]) + b[i] ----
    def dense_fwd(self, d: Dense, x: str, out: str) -> None:
        wo = self.w.add(d.weight)
        bo = None if d.bias is None else self.w.add(d.bias)
        no, ni = d.n_out, d.n_in
        self.emit(f"float {out}[{no}];")
        self.emit(f"{self.outer(no * ni)}\nfor (int i = 0; i < {no}; ++i) {{")
        self.emit(f"  float acc = WT({wo} + i * {ni}) * {x}[0];")
        if ni > 1:
            self.emit(f"  #pragma unroll\n  for (int j = 1; j < {ni}; ++j) "
                      f"acc = fmaf(WT({wo} + i * {ni} + j), {x}[j], acc);")
        if bo is not None:
            self.emit(f"  acc = __fadd_rn(acc, WT({bo} + i));")
        self.emit(f"  {out}[i] = acc;\n}}")
        return wo

    # ---- grad_in[j] = sum_i W[i,j] d[i] ----
    def dense_bwd(self, wo: int, no: int, ni: int, d: str, gin: str) -> None:
        self.emit(f"float {gin}[{ni}];")
        self.emit(f"{self.outer(no * ni)}\nfor (int j = 0; j < {ni}; ++j) {{")
        self.emit(f"  float acc = {d}[0] * WT({wo} + j);")
        if no > 1:
            self.emit(f"  #pragma unroll\n  for (int i = 1; i < {no}; ++i) "
                      f"acc = fmaf({d}[i], WT({wo} + i * {ni} + j), acc);")
        self.emit(f"  {gin}[j] = acc;\n}}")

    def act_f(self, net: MLPNet, v: str) -> str:
        if net.activation == "softplus":
            return f"softplus_f({v}, {_lit(net.softplus_beta)}, {_lit(net.softplus_threshold)})"
        return f"{net.activation}_f({v})"

    def act_b(self, net: MLPNet, dy: str, v: str) -> str:
        if net.activation == "softplus":
            return (f"softplus_b({dy}, {v}, {_lit(net.softplus_beta)}, "
                    f"{_lit(net.softplus_threshold)})")
        return f"{net.activation}_b({dy}, {v})"

    def mlp_forward(self, net: MLPNet, x: str) -> Tuple[List[str], List[int], str]:
        """Pre-activations of every hidden layer, the layer weight offsets, and the output array."""
        pres, wos = [], []
        h = x
        for k, layer in enumerate(net.layers):
            a = self.name("a")
            wos.append(self.dense_fwd(layer, h, a))
            if k == len(net.layers) - 1:
                return pres, wos, a
            pres.append(a)
            h = self.name("h")
            self.emit(f"float {h}[{layer.n_out}];")
            self.emit(f"#pragma unroll\nfor (int i = 0; i < {layer.n_out}; ++i) "
                      f"{h}[i] = {self.act_f(net, f'{a}[i]')};")
        raise AssertionError

    def mlp_grad(self, net: MLPNet, x: str, scale: Optional[str]) -> str:
        """``d net(x) / d x`` (``(n_in,)``) for a scalar net; ``scale`` multiplies the output's adjoint."""
        layers = net.layers
        pres, wos = [], []
        h = x
        for k, layer in enumerate(layers[:-1]):
            a = self.name("a")
            wos.append(self.dense_fwd(layer, h, a))
            pres.append(a)
            if k < len(layers) - 2:
                h = self.name("h")
                self.emit(f"float {h}[{layer.n_out}];")
                self.emit(f"#pragma unroll\nfor (int i = 0; i < {layer.n_out}; ++i) "
                          f"{h}[i] = {self.act_f(net, f'{a}[i]')};")
        last = layers[-1]
        wl = self.w.add(last.weight)                       # (1, h)
        if len(layers) == 1:
            g = self.name("g")
            self.emit(f"float {g}[{last.n_in}];")
            up = "" if scale is None else f"{scale} * "
            self.emit(f"#pragma unroll\nfor (int j = 0; j < {last.n_in}; ++j) {g}[j] = {up}WT({wl} + j);")
            return g
        # adjoint of the last hidden activation: scale * w_L
        dy = self.name("dy")
        up = "" if scale is None else f"{scale} * "
        self.emit(f"float {dy}[{last.n_in}];")
        self.emit(f"#pragma unroll\nfor (int j = 0; j < {last.n_in}; ++j) {dy}[j] = {up}WT({wl} + j);")
        for k in range(len(layers) - 2, -1, -1):
            layer = layers[k]
            d = self.name("d")
            self.emit(f"float {d}[{layer.n_out}];")
            self.emit(f"#pragma unroll\nfor (int i = 0; i < {layer.n_out}; ++i) "
                      f"{d}[i] = {self.act_b(net, f'{dy}[i]', f'{pres[k]}[i]')};")
            g = self.name("g")
            self.dense_bwd(wos[k], layer.n_out, layer.n_in, d, g)
            dy = g
        return dy

    def icnn_grad(self, net: ICNNNet, x: str, scale: Optional[str]) -> str:
        n = net.n_in
        sp_f = lambda v: f"softplus_f({v}, 1.0f, 20.0f)"
        sp_b = lambda dy, v: f"softplus_b({dy}, {v}, 1.0f, 20.0f)"
        p = self.name("p")
        w_first = self.dense_fwd(net.first, x, p)
        pres = [p]
        z = self.name("z")
        self.emit(f"float {z}[{net.first.n_out}];")
        self.emit(f"#pragma unroll\nfor (int i = 0; i < {net.first.n_out}; ++i) {z}[i] = {sp_f(f'{p}[i]')};")
        hid_offsets = []
        width = net.first.n_out
        for k, (A, Wk) in enumerate(net.hidden):
            ao = self.w.add(A)                                  # (h_next, h)
            hn = int(A.shape[0])
            q = self.name("q")
            self.emit(f"float {q}[{hn}];")
            self.emit(f"{self.outer(hn * width)}\nfor (int i = 0; i < {hn}; ++i) {{")
            self.emit(f"  float acc = {z}[0] * WT({ao} + i * {width});")
            if width > 1:
                self.emit(f"  #pragma unroll\n  for (int j = 1; j < {width}; ++j) "
                          f"acc = fmaf({z}[j], WT({ao} + i * {width} + j), acc);")
            self.emit(f"  {q}[i] = acc;\n}}")
            r = self.name("r")
            wk = self.dense_fwd(Wk, x, r)
            p = self.name("p")
            self.emit(f"float {p}[{hn}];")
            self.emit(f"#pragma unroll\nfor (int i = 0; i < {hn}; ++i) {p}[i] = __fadd_rn({q}[i], {r}[i]);")
            pres.append(p)
            hid_offsets.append((ao, wk, hn, width))
            if k < len(net.hidden) - 1:
                z = self.name("z")
                self.emit(f"float {z}[{hn}];")
                self.emit(f"#pragma unroll\nfor (int i = 0; i < {hn}; ++i) {z}[i] = {sp_f(f'{p}[i]')};")
            width = hn
        aoff = self.w.add(net.a_out)
        up = "" if scale is None else f"{scale} * "
        dz = self.name("dz")
        self.emit(f"float {dz}[{width}];")
        self.emit(f"#pragma unroll\nfor (int j = 0; j < {width}; ++j) {dz}[j] = {up}WT({aoff} + j);")
        g = self.name("gx")
        so = self.w.add(net.skip.weight)
        self.emit(f"float {g}[{n}];")
        self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = {up}WT({so} + s);")
        for k in range(len(net.hidden) - 1, -1, -1):
            ao, wk, hn, wprev = hid_offsets[k]
            d = self.name("d")
            self.emit(f"float {d}[{hn}];")
            self.emit(f"#pragma unroll\nfor (int i = 0; i < {hn}; ++i) {d}[i] = {sp_b(f'{dz}[i]', f'{pres[k + 1]}[i]')};")
            gw = self.name("gw")
            self.dense_bwd(wk, hn, n, d, gw)
            self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = __fadd_rn({g}[s], {gw}[s]);")
            dzp = self.name("dz")
            self.emit(f"float {dzp}[{wprev}];")
            self.emit(f"{self.outer(hn * wprev)}\nfor (int j = 0; j < {wprev}; ++j) {{")
            self.emit(f"  float acc = {d}[0] * WT({ao} + j);")
            if hn > 1:
                self.emit(f"  #pragma unroll\n  for (int i = 1; i < {hn}; ++i) "
                          f"acc = fmaf({d}[i], WT({ao} + i * {wprev} + j), acc);")
            self.emit(f"  {dzp}[j] = acc;\n}}")
            dz = dzp
        d = self.name("d")
        self.emit(f"float {d}[{net.first.n_out}];")
        self.emit(f"#pragma unroll\nfor (int i = 0; i < {net.first.n_out}; ++i) {d}[i] = {sp_b(f'{dz}[i]', f'{pres[0]}[i]')};")
        gw = self.name("gw")
        self.dense_bwd(w_first, net.first.n_out, n, d, gw)
        self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = __fadd_rn({g}[s], {gw}[s]);")
        return g

    def taylor_grad(self, net: TaylorNet, x: str, scale: Optional[str]) -> str:
        n = net.n_in
        co = self.w.add(net.coefs)
        g = self.name("gt")
        self.emit(f"float {g}[{n}];")
        self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = 0.0f;")
        if net.variable == "ratio":
            P = self.name("P")
            self.emit(f"float {P}[{net.degree + 1}][{n}];")
            self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {{ {P}[0][s] = 1.0f;")
            self.emit(f"  #pragma unroll\n  for (int k = 1; k <= {net.degree}; ++k) "
                      f"{P}[k][s] = {P}[k - 1][s] * {x}[s]; }}")
            pw = lambda s, e: f"{P}[{e}][{s}]"
        else:
            pw = lambda s, e: f"ipow_({x}[{s}], {e})"
        for t, e in enumerate(net.exps):
            for s in range(n):
                if e[s] == 0:
                    continue
                fac = [f"WT({co} + {t})", f"((float){e[s]} * {pw(s, e[s] - 1)})"]
                fac += [pw(r, e[r]) for r in range(n) if r != s and e[r] != 0]
                self.emit(f"{g}[{s}] = __fadd_rn({g}[{s}], {' * '.join(fac)});")
        if scale is not None:
            self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = {scale} * {g}[s];")
        return g

    def net_grad(self, net, x: str, scale: Optional[str]) -> str:
        if isinstance(net, MLPNet):
            return self.mlp_grad(net, x, scale)
        if isinstance(net, ICNNNet):
            return self.icnn_grad(net, x, scale)
        if isinstance(net, TaylorNet):
            return self.taylor_grad(net, x, scale)
        raise TypeError(f"no generator for {type(net).__name__}")


class _GroupEmitter(_Emitter):
    """``G`` threads per cell: a hidden layer whose width divides by ``G`` is split, thread ``r`` of the
    group owning units ``[r U, (r + 1) U)``; an input owned by another thread is broadcast by a warp
    shuffle. Every product still sums its inputs in order 0, 1, ... with one multiply-add each, so the
    arithmetic is that of one thread per cell; only who does it changes."""

    def __init__(self, weights: _Weights, G: int):
        super().__init__(weights)
        self.G = int(G)

    def split(self, width: int) -> bool:
        return self.G > 1 and width % self.G == 0

    def elem(self, name: str, j: int, width: int, part: bool) -> str:
        if not part:
            return f"{name}[{j}]"
        U = width // self.G
        return f"__shfl_sync(0xffffffffu, {name}[{j % U}], {j // U}, {self.G})"

    def _sum(self, out: str, U: int, m: int, src: str, spart: bool, woff, vec: bool, x_first: bool) -> None:
        """``out[u] = sum_j w(j, u) src_j`` over ``j = 0 .. m-1`` in order, one multiply-add per term.
        ``woff(j)`` is the offset expression of ``w(j, u)`` in terms of ``u`` (of ``w(j, 4q)`` with
        ``vec``, read as a ``float4``). When the source is split and this thread's share of the weights
        exceeds :data:`UNROLL_LIMIT`, the loop over source threads stays rolled (the sum starts from
        ``-0``, the exact identity of a multiply-add, so the bits do not change)."""
        def term(jexpr: str, xj: str, first: bool) -> str:
            if vec:
                body = " ".join(f"{out}[4 * q + {c}] = " + (f"w.{l} * {xj};" if first else
                                                           f"fmaf(w.{l}, {xj}, {out}[4 * q + {c}]);")
                                for c, l in enumerate("xyzw"))
                return (f"#pragma unroll\nfor (int q = 0; q < {U // 4}; ++q) {{ "
                        f"const float4 w = WT4({woff(jexpr)}); {body} }}")
            w = f"WT({woff(jexpr)})"
            if first:
                rhs = f"{xj} * {w}" if x_first else f"{w} * {xj}"
            else:
                rhs = f"fmaf({xj}, {w}, {out}[u])" if x_first else f"fmaf({w}, {xj}, {out}[u])"
            return f"#pragma unroll\nfor (int u = 0; u < {U}; ++u) {out}[u] = {rhs};"

        if spart and m * U > UNROLL_LIMIT:
            Us = m // self.G
            self.emit(f"#pragma unroll\nfor (int u = 0; u < {U}; ++u) {out}[u] = -0.0f;")
            self.emit(f"#pragma unroll 1\nfor (int sl = 0; sl < {self.G}; ++sl) {{")
            for jl in range(Us):
                self.emit(f"const float xj{jl} = __shfl_sync(0xffffffffu, {src}[{jl}], sl, {self.G});")
                self.emit(term(f"(sl * {Us} + {jl})", f"xj{jl}", False))
            self.emit("}")
            return
        for j in range(m):
            self.emit(f"const float xj{j} = {self.elem(src, j, m, spart)};")
            self.emit(term(str(j), f"xj{j}", j == 0))

    def gdense(self, W: torch.Tensor, bo: Optional[int], no: int, ni: int, x: str, xpart: bool, out: str,
               opart: bool, x_first: bool = False) -> None:
        """``out = x W^T (+ b)``, ``W`` ``(no, ni)``; the sum over inputs runs in order. A split layer
        whose share is a multiple of 4 reads ``W^T`` four weights per load."""
        U = no // self.G if opart else no
        vec = opart and U % 4 == 0
        self.emit(f"float {out}[{U}];")
        self.emit("{")
        if vec:
            wo = self.w.add(W, transpose=True, align=4)
            self._sum(out, U, ni, x, xpart, lambda j: f"{wo} + {j} * {no} + r * {U} + 4 * q", True, x_first)
        else:
            wo = self.w.add(W)
            base = f"r * {U * ni}" if opart else "0"
            self._sum(out, U, ni, x, xpart, lambda j: f"{wo} + {base} + u * {ni} + {j}", False, x_first)
        if bo is not None:
            bb = f"r * {U}" if opart else "0"
            self.emit(f"#pragma unroll\nfor (int u = 0; u < {U}; ++u) {out}[u] = __fadd_rn({out}[u], WT({bo} + {bb} + u));")
        self.emit("}")

    def gback(self, W: torch.Tensor, no: int, ni: int, d: str, dpart: bool, gin: str, gpart: bool) -> None:
        """``gin = d W``: the adjoint of the layer's input, summed over outputs in order."""
        U = ni // self.G if gpart else ni
        vec = U % 4 == 0
        wo = self.w.add(W, align=4) if vec else self.w.add(W)
        base = f"r * {U}" if gpart else "0"
        self.emit(f"float {gin}[{U}];")
        self.emit("{")
        if vec:
            self._sum(gin, U, no, d, dpart, lambda i: f"{wo} + {i} * {ni} + {base} + 4 * q", True, True)
        else:
            self._sum(gin, U, no, d, dpart, lambda i: f"{wo} + {i} * {ni} + {base} + u", False, True)
        self.emit("}")

    def local_len(self, width: int, part: bool) -> int:
        return width // self.G if part else width

    def gmlp(self, net: MLPNet, x: str, scale: Optional[str], grad: bool):
        layers = net.layers
        h, hw, hpart = x, net.n_in, False
        pres = []
        upto = layers[:-1] if grad else layers
        for k, layer in enumerate(upto):
            last_fwd = (not grad) and k == len(layers) - 1
            opart = self.split(layer.n_out) and not last_fwd
            a = self.name("a")
            bo = None if layer.bias is None else self.w.add(layer.bias)
            self.gdense(layer.weight, bo, layer.n_out, layer.n_in, h, hpart, a, opart)
            if last_fwd:
                return a
            pres.append((a, layer.n_out, opart, layer.weight, hw, hpart))
            if grad and k == len(layers) - 2:
                break
            hn = self.name("h")
            L = self.local_len(layer.n_out, opart)
            self.emit(f"float {hn}[{L}];")
            self.emit(f"#pragma unroll\nfor (int i = 0; i < {L}; ++i) {hn}[i] = {self.act_f(net, f'{a}[i]')};")
            h, hw, hpart = hn, layer.n_out, opart
        last = layers[-1]
        wl = self.w.add(last.weight)
        up = "" if scale is None else f"{scale} * "
        if len(layers) == 1:
            g = self.name("g")
            self.emit(f"float {g}[{last.n_in}];")
            self.emit(f"#pragma unroll\nfor (int j = 0; j < {last.n_in}; ++j) {g}[j] = {up}WT({wl} + j);")
            return g
        a, width, part, _, _, _ = pres[-1]
        L = self.local_len(width, part)
        bb = f"r * {L}" if part else "0"
        dy = self.name("dy")
        self.emit(f"float {dy}[{L}];")
        self.emit(f"#pragma unroll\nfor (int j = 0; j < {L}; ++j) {dy}[j] = {up}WT({wl} + {bb} + j);")
        for k in range(len(pres) - 1, -1, -1):
            a, width, part, wo, inw, inpart = pres[k]
            L = self.local_len(width, part)
            d = self.name("d")
            self.emit(f"float {d}[{L}];")
            self.emit(f"#pragma unroll\nfor (int i = 0; i < {L}; ++i) {d}[i] = {self.act_b(net, f'{dy}[i]', f'{a}[i]')};")
            g = self.name("g")
            self.gback(wo, width, inw, d, part, g, inpart)
            dy = g
        return dy

    def mlp_grad(self, net: MLPNet, x: str, scale: Optional[str]) -> str:
        return self.gmlp(net, x, scale, grad=True)

    def mlp_forward(self, net: MLPNet, x: str):
        return None, None, self.gmlp(net, x, None, grad=False)

    def icnn_grad(self, net: ICNNNet, x: str, scale: Optional[str]) -> str:
        n = net.n_in
        sp_f = lambda v: f"softplus_f({v}, 1.0f, 20.0f)"
        sp_b = lambda dy, v: f"softplus_b({dy}, {v}, 1.0f, 20.0f)"
        h0 = net.first.n_out
        part0 = self.split(h0)
        p = self.name("p")
        w_first = net.first.weight
        b_first = None if net.first.bias is None else self.w.add(net.first.bias)
        self.gdense(w_first, b_first, h0, n, x, False, p, part0)
        pres = [p]
        z = self.name("z")
        L = self.local_len(h0, part0)
        self.emit(f"float {z}[{L}];")
        self.emit(f"#pragma unroll\nfor (int i = 0; i < {L}; ++i) {z}[i] = {sp_f(f'{p}[i]')};")
        hid = []
        width, wpart = h0, part0
        for k, (A, Wk) in enumerate(net.hidden):
            hn = int(A.shape[0])
            hpart = self.split(hn)
            ao = A
            q = self.name("q")
            self.gdense(ao, None, hn, width, z, wpart, q, hpart, x_first=True)
            r_ = self.name("rr")
            wk = Wk.weight
            bk = None if Wk.bias is None else self.w.add(Wk.bias)
            self.gdense(wk, bk, hn, n, x, False, r_, hpart)
            p = self.name("p")
            L = self.local_len(hn, hpart)
            self.emit(f"float {p}[{L}];")
            self.emit(f"#pragma unroll\nfor (int i = 0; i < {L}; ++i) {p}[i] = __fadd_rn({q}[i], {r_}[i]);")
            pres.append(p)
            hid.append((ao, wk, hn, hpart, width, wpart))
            if k < len(net.hidden) - 1:
                z = self.name("z")
                self.emit(f"float {z}[{L}];")
                self.emit(f"#pragma unroll\nfor (int i = 0; i < {L}; ++i) {z}[i] = {sp_f(f'{p}[i]')};")
            width, wpart = hn, hpart
        up = "" if scale is None else f"{scale} * "
        aoff = self.w.add(net.a_out)
        L = self.local_len(width, wpart)
        bb = f"r * {L}" if wpart else "0"
        dz = self.name("dz")
        self.emit(f"float {dz}[{L}];")
        self.emit(f"#pragma unroll\nfor (int j = 0; j < {L}; ++j) {dz}[j] = {up}WT({aoff} + {bb} + j);")
        g = self.name("gx")
        so = self.w.add(net.skip.weight)
        self.emit(f"float {g}[{n}];")
        self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = {up}WT({so} + s);")
        for k in range(len(net.hidden) - 1, -1, -1):
            ao, wk, hn, hpart, wprev, ppart = hid[k]
            L = self.local_len(hn, hpart)
            d = self.name("d")
            self.emit(f"float {d}[{L}];")
            self.emit(f"#pragma unroll\nfor (int i = 0; i < {L}; ++i) {d}[i] = {sp_b(f'{dz}[i]', f'{pres[k + 1]}[i]')};")
            gw = self.name("gw")
            self.gback(wk, hn, n, d, hpart, gw, False)
            self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = __fadd_rn({g}[s], {gw}[s]);")
            dzp = self.name("dz")
            self.gback(ao, hn, wprev, d, hpart, dzp, ppart)
            dz = dzp
        L = self.local_len(h0, part0)
        d = self.name("d")
        self.emit(f"float {d}[{L}];")
        self.emit(f"#pragma unroll\nfor (int i = 0; i < {L}; ++i) {d}[i] = {sp_b(f'{dz}[i]', f'{pres[0]}[i]')};")
        gw = self.name("gw")
        self.gback(w_first, h0, n, d, part0, gw, False)
        self.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = __fadd_rn({g}[s], {gw}[s]);")
        return g


def _emit_local(spec: LocalSpec, em: _Emitter) -> None:
    """Body of ``cell_mu(x, row, wg, mu)``: ``x`` the guarded density, ``row`` the slots (the row's, or
    the cell's own with a per-cell kBT)."""
    n = spec.n
    em.emit("const float kbt = row[0];")
    if spec.ideal == "gas":
        em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {{"
                f" const float rc = clamp_min_(x[s], {_lit(spec.rho_eps)});"
                f" mu[s] = __fmul_rn(kbt, logf(rc)); }}")
    elif spec.ideal == "lattice":
        em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {{"
                f" const float rc = clamp_(x[s], {_lit(spec.rho_eps)}, {_lit(1.0 - spec.rho_eps)});"
                f" mu[s] = __fmul_rn(kbt, __fsub_rn(logf(rc), log1pf(-rc))); }}")
    elif spec.ideal is None:
        em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) mu[s] = 0.0f;")
    else:
        raise ValueError(f"ideal={spec.ideal!r}")
    for term in spec.terms:
        em.emit("{")
        n_in = n + (1 if term.t_slot is not None else 0)
        xin = em.name("xin")
        em.emit(f"float {xin}[{n_in}];")
        if term.in_ref is not None:
            ro = em.w.add(term.in_ref)
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) "
                    f"{xin}[s] = __fsub_rn(__fdiv_rn(x[s], WT({ro} + s)), 1.0f);")
        else:
            ro = None
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {xin}[s] = x[s];")
        if term.t_slot is not None:
            em.emit(f"{xin}[{n}] = row[{term.t_slot}];")
        if isinstance(term.net, TaylorNet):
            # the Taylor energy's own variable from its input
            tz = em.name("tz")
            ref = em.w.add(term.net.rho_ref)
            em.emit(f"float {tz}[{n}];")
            if term.net.variable == "ratio":
                em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) "
                        f"{tz}[s] = __fsub_rn(__fdiv_rn({xin}[s], WT({ref} + s)), 1.0f);")
            else:
                em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) "
                        f"{tz}[s] = __fsub_rn({xin}[s], WT({ref} + s));")
            gz = em.net_grad(term.net, tz, None)
            if term.net.variable == "ratio":
                em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) "
                        f"{gz}[s] = __fdiv_rn({gz}[s], WT({ref} + s));")
            g = gz
        elif term.mirror:
            ga = em.net_grad(term.net, xin, "0.5f")
            xm = em.name("xm")
            em.emit(f"float {xm}[{n_in}];")
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n_in}; ++s) {xm}[s] = __fsub_rn(1.0f, {xin}[s]);")
            gb = em.net_grad(term.net, xm, "0.5f")
            g = em.name("gm")
            em.emit(f"float {g}[{n}];")
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = __fsub_rn({ga}[s], {gb}[s]);")
        else:
            g = em.net_grad(term.net, xin, None)
        if ro is not None:
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = __fdiv_rn({g}[s], WT({ro} + s));")
        if term.grad_shift is not None:
            so = em.w.add(term.grad_shift)
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {g}[s] = __fsub_rn({g}[s], WT({so} + s));")
        op = "__fsub_rn" if term.subtract else "__fadd_rn"
        if term.coef is None:
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) mu[s] = {op}(mu[s], {g}[s]);")
        else:
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) "
                    f"mu[s] = {op}(mu[s], __fmul_rn(row[{term.coef}], {g}[s]));")
        em.emit("}")


def _emit_mobility(spec: MobilitySpec, em: _Emitter) -> None:
    """Body of ``cell_M(x, row, wg, M)``; ``M`` row-major ``n x n``, ``row`` the mobility's slots."""
    n = spec.n
    if spec.kind == "lattice_scalar":
        em.emit(f"const float rs = clamp_(x[0], {_lit(spec.rho_eps)}, {_lit(1.0 - spec.rho_eps)});")
        em.emit("M[0] = __fmul_rn(__fmul_rn(rs, __fsub_rn(1.0f, rs)), row[0]);")
        return
    nchol = n * (n + 1) // 2
    em.emit(f"float raw[{nchol}];")
    if spec.raw is not None:
        ro = em.w.add(spec.raw)
        em.emit(f"#pragma unroll\nfor (int k = 0; k < {nchol}; ++k) raw[k] = WT({ro} + k);")
    else:
        n_in = n + (1 if spec.with_T else 0)
        em.emit(f"float xin[{n_in}];")
        if spec.in_ref is not None:
            ro = em.w.add(spec.in_ref)
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) "
                    f"xin[s] = __fsub_rn(__fdiv_rn(x[s], WT({ro} + s)), 1.0f);")
        else:
            em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) xin[s] = x[s];")
        if spec.with_T:
            em.emit(f"xin[{n}] = row[0];")
        _, _, out = em.mlp_forward(spec.net, "xin")
        em.emit(f"#pragma unroll\nfor (int k = 0; k < {nchol}; ++k) raw[k] = {out}[k];")
    # L, row-major lower triangle, softplus diagonal
    em.emit(f"float L[{n}][{n}];")
    idx = 0
    for i in range(n):
        for j in range(i + 1):
            v = f"raw[{idx}]"
            if i == j:
                v = f"softplus_f({v}, 1.0f, 20.0f)"
            em.emit(f"L[{i}][{j}] = {v};")
            idx += 1
    em.emit(f"float sq[{n}];")
    em.emit(f"#pragma unroll\nfor (int s = 0; s < {n}; ++s) {{ const float rc = clamp_min_(x[s], 0.0f);")
    if spec.prefactor == "mole_fraction":
        em.emit("  const float g = __fmul_rn(rc, clamp_min_(__fsub_rn(1.0f, rc), 0.0f));")
    elif spec.prefactor == "partial_density":
        em.emit("  const float g = rc;")
    else:
        raise ValueError(spec.prefactor)
    em.emit("  sq[s] = sqrtf(clamp_min_(g, 0.0f)); }")
    a_base = 1 if spec.with_T else 0
    for i in range(n):
        for j in range(n):
            em.emit("{")
            em.emit(f"float acc = L[{i}][0] * L[{j}][0];")
            for k in range(1, min(i, j) + 1):
                em.emit(f"acc = fmaf(L[{i}][{k}], L[{j}][{k}], acc);")
            em.emit(f"float m = __fmul_rn(acc, __fmul_rn(sq[{i}], sq[{j}]));")
            if spec.arrhenius:
                em.emit(f"m = __fmul_rn(m, __fmul_rn(row[{a_base + i}], row[{a_base + j}]));")
            em.emit(f"M[{i * n + j}] = m;")
            em.emit("}")


_KERNELS = r"""
extern "C" __global__ void __launch_bounds__(BLOCK) cell_mu_M(
    const float* __restrict__ rho, const float* __restrict__ rowc, const float* __restrict__ cellc,
    const float* __restrict__ wg, float* __restrict__ mu_out, float* __restrict__ m_out,
    const long long ncell, const long long total) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long long b = i / ncell;
  const long long c = i - b * ncell;
  float x[NS];
#pragma unroll
  for (int s = 0; s < NS; ++s) x[s] = GUARD(rho[(b * NS + s) * ncell + c]);
  float mu[NS];
  cell_mu(x, MU_SLOTS, wg, mu, 0);
#pragma unroll
  for (int s = 0; s < NS; ++s) mu_out[(b * NS + s) * ncell + c] = mu[s];
#if HAS_M
  float M[NS * NS];
  cell_M(x, rowc + b * NROW + NROW_MU, wg, M, 0);
#pragma unroll
  for (int k = 0; k < NS * NS; ++k) m_out[(b * NS * NS + k) * ncell + c] = M[k];
#endif
}

extern "C" __global__ void __launch_bounds__(BLOCK) cell_mu_only(
    const float* __restrict__ rho, const float* __restrict__ rowc, const float* __restrict__ cellc,
    const float* __restrict__ wg, float* __restrict__ mu_out, const long long ncell,
    const long long total) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long long b = i / ncell;
  const long long c = i - b * ncell;
  float x[NS];
#pragma unroll
  for (int s = 0; s < NS; ++s) x[s] = GUARD(rho[(b * NS + s) * ncell + c]);
  float mu[NS];
  cell_mu(x, MU_SLOTS, wg, mu, 0);
#pragma unroll
  for (int s = 0; s < NS; ++s) mu_out[(b * NS + s) * ncell + c] = mu[s];
}

#if HAS_M
extern "C" __global__ void __launch_bounds__(BLOCK) cell_M_only(
    const float* __restrict__ rho, const float* __restrict__ rowc, const float* __restrict__ wg,
    float* __restrict__ m_out, const long long ncell, const long long total) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long long b = i / ncell;
  const long long c = i - b * ncell;
  float x[NS];
#pragma unroll
  for (int s = 0; s < NS; ++s) x[s] = GUARD(rho[(b * NS + s) * ncell + c]);
  float M[NS * NS];
  cell_M(x, rowc + b * NROW + NROW_MU, wg, M, 0);
#pragma unroll
  for (int k = 0; k < NS * NS; ++k) m_out[(b * NS * NS + k) * ncell + c] = M[k];
}
#endif
"""




_KERNELS_GROUP = r"""
#define CELL_PROLOGUE \
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; \
  const long long cell = t / GRP; \
  const int r = (int)(threadIdx.x % GRP); \
  const bool live = cell < total; \
  const long long ic = live ? cell : total - 1; \
  const long long b = ic / ncell; \
  const long long c = ic - b * ncell; \
  float x[NS]; \
  _Pragma("unroll") for (int s = 0; s < NS; ++s) x[s] = GUARD(rho[(b * NS + s) * ncell + c]);

extern "C" __global__ void __launch_bounds__(BLOCK) cell_mu_M(
    const float* __restrict__ rho, const float* __restrict__ rowc, const float* __restrict__ cellc,
    const float* __restrict__ wg, float* __restrict__ mu_out, float* __restrict__ m_out,
    const long long ncell, const long long total) {
  CELL_PROLOGUE
  float mu[NS];
  cell_mu(x, MU_SLOTS, wg, mu, r);
#pragma unroll
  for (int s = 0; s < NS; ++s) if (live && s % GRP == r) mu_out[(b * NS + s) * ncell + c] = mu[s];
#if HAS_M
  float M[NS * NS];
  cell_M(x, rowc + b * NROW + NROW_MU, wg, M, r);
#pragma unroll
  for (int k = 0; k < NS * NS; ++k) if (live && k % GRP == r) m_out[(b * NS * NS + k) * ncell + c] = M[k];
#endif
}

extern "C" __global__ void __launch_bounds__(BLOCK) cell_mu_only(
    const float* __restrict__ rho, const float* __restrict__ rowc, const float* __restrict__ cellc,
    const float* __restrict__ wg, float* __restrict__ mu_out, const long long ncell,
    const long long total) {
  CELL_PROLOGUE
  float mu[NS];
  cell_mu(x, MU_SLOTS, wg, mu, r);
#pragma unroll
  for (int s = 0; s < NS; ++s) if (live && s % GRP == r) mu_out[(b * NS + s) * ncell + c] = mu[s];
}

#if HAS_M
extern "C" __global__ void __launch_bounds__(BLOCK) cell_M_only(
    const float* __restrict__ rho, const float* __restrict__ rowc, const float* __restrict__ wg,
    float* __restrict__ m_out, const long long ncell, const long long total) {
  CELL_PROLOGUE
  float M[NS * NS];
  cell_M(x, rowc + b * NROW + NROW_MU, wg, M, r);
#pragma unroll
  for (int k = 0; k < NS * NS; ++k) if (live && k % GRP == r) m_out[(b * NS * NS + k) * ncell + c] = M[k];
}
#endif
"""

@dataclass
class Generated:
    source: str
    weights: _Weights
    n: int
    n_row_mu: int
    n_row_m: int
    has_M: bool
    constant: bool
    group: int = 1


def auto_group(local: LocalSpec, mob: Optional[MobilitySpec]) -> int:
    """Threads per cell: 1 when the weight matrices together have at most :data:`GROUP_ABOVE` entries,
    else 2. On an H200 (fp32, 8 x 64^3 cells) two threads per cell ran 1.7x (3 x 64 GELU MLP), 1.7x
    (three nets of width 16-32) and 1.8x (128-wide ICNN) faster than one; a net of about 800 weights ran
    20% slower; four or eight threads per cell were never faster than two."""
    return 1 if sum(_matrix_sizes(local, mob)) <= GROUP_ABOVE else 2


def generate(local: LocalSpec, mobility: Optional[MobilitySpec], clamp_rho: Optional[float],
             block: int = 128, weights_in: str = "auto", group: int = 1) -> Generated:
    """The CUDA C source for ``local`` (and ``mobility``) under the ``clamp_rho`` guard.
    ``weights_in``: ``"global"`` (read through the read-only cache; ``"auto"``, the default) or
    ``"constant"`` (``__constant__`` memory, which measured 1.5-1.7x slower on H200)."""
    if group not in (1, 2, 4, 8, 16, 32) or block % group:
        raise ValueError(f"group={group!r} must be a power of two up to 32 dividing block={block}")
    if group > 1 and block % 32:
        raise ValueError(f"block={block} must be a multiple of 32 with {group} threads per cell: the "
                         f"warp shuffles that pass a cell's activations need every warp complete")
    weights = _Weights()
    make = (lambda: _Emitter(weights)) if group == 1 else (lambda: _GroupEmitter(weights, group))
    em_mu = make()
    _emit_local(local, em_mu)
    em_m = make()
    if mobility is not None:
        if mobility.n != local.n:
            raise ValueError(f"mobility n={mobility.n} != f_local n={local.n}")
        _emit_mobility(mobility, em_m)
    if weights_in not in ("auto", "constant", "global"):
        raise ValueError(f"weights_in={weights_in!r}")
    constant = weights_in == "constant"
    if constant and weights.size > 16384:
        raise ValueError(f"{weights.size} weights do not fit in constant memory")
    n = local.n
    guard = "(v)" if clamp_rho is None else f"clamp_min_((v), {_lit(clamp_rho)})"
    head = [
        f"#define NS {n}",
        f"#define NROW {local.n_row + (mobility.n_row if mobility is not None else 0)}",
        f"#define NROW_MU {local.n_row}",
        f"#define HAS_M {1 if mobility is not None else 0}",
        f"#define BLOCK {block}",
        f"#define KALPHA {_K_ALPHA}",
        f"#define KBETA {_K_BETA}",
        f"#define GUARD(v) {guard}",
        f"#define GRP {group}",
        # The chemical potential's slots: the cell's own (``cellc``, one kBT per cell, shared by every row
        # and read at the cell index ``c``), or with a null ``cellc`` its row's, as the mobility's always are.
        "#define MU_SLOTS (cellc ? cellc + c * NROW_MU : rowc + b * NROW)",
    ]
    if constant:
        head += [f"__constant__ __align__(16) float CW[{max(weights.size, 1)}];", "#define WT(i) CW[(i)]",
                 "#define WT4(i) (*reinterpret_cast<const float4*>(&CW[(i)]))"]
    else:
        head += ["#define WT(i) __ldg(wg + (i))",
                 "#define WT4(i) __ldg(reinterpret_cast<const float4*>(wg + (i)))"]
    body_mu = "\n".join(em_mu.lines)
    funcs = [
        "__device__ __forceinline__ void cell_mu(const float* __restrict__ x, "
        "const float* __restrict__ row, const float* __restrict__ wg, float* __restrict__ mu, "
        "const int r) {",
        body_mu, "}",
    ]
    if mobility is not None:
        funcs += [
            "__device__ __forceinline__ void cell_M(const float* __restrict__ x, "
            "const float* __restrict__ row, const float* __restrict__ wg, float* __restrict__ M, "
            "const int r) {",
            "\n".join(em_m.lines), "}",
        ]
    kernels = _KERNELS if group == 1 else _KERNELS_GROUP
    src = "\n".join(head) + "\n" + _PRELUDE + "\n" + "\n".join(funcs) + "\n" + kernels
    return Generated(src, weights, n, local.n_row,
                     mobility.n_row if mobility is not None else 0,
                     mobility is not None, constant, group)


# ---------------------------------------------------------------------------------------------------
# A torch reference of the same structure (CPU or GPU): what the generated kernel computes, formula by
# formula, written with tensors. It checks a structure against the module it was read from without a GPU.
# ---------------------------------------------------------------------------------------------------

def _act_fb(net: MLPNet):
    a = net.activation
    if a == "gelu":
        return (lambda x: F.gelu(x),
                lambda dy, x: dy * (0.5 * (1.0 + torch.erf(x * math.sqrt(0.5)))
                                    + x * (torch.exp(-0.5 * x * x) * (2.0 / math.sqrt(math.pi)) * math.sqrt(0.5) * 0.5)))
    if a == "tanh":
        return torch.tanh, lambda dy, x: dy * (1.0 - torch.tanh(x) ** 2)
    if a == "silu":
        return F.silu, lambda dy, x: dy * torch.sigmoid(x) * (1.0 + x * (1.0 - torch.sigmoid(x)))
    b, t = net.softplus_beta, net.softplus_threshold
    return (lambda x: F.softplus(x, b, t),
            lambda dy, x: torch.where(x * b > t, dy, dy * torch.exp(x * b) / (torch.exp(x * b) + 1.0)))


def _sp_b(dy, x):
    return torch.where(x > 20.0, dy, dy * torch.exp(x) / (torch.exp(x) + 1.0))


def _lin(d: Dense, x):
    y = x @ d.weight.to(x.dtype).T
    return y if d.bias is None else y + d.bias.to(x.dtype)


def reference_grad(net, x: torch.Tensor) -> torch.Tensor:
    """``d net(x) / d x`` for ``x`` ``(P, n_in)``, by the generator's hand-written reverse mode."""
    if isinstance(net, MLPNet):
        f, fb = _act_fb(net)
        pres, h = [], x
        for layer in net.layers[:-1]:
            a = _lin(layer, h)
            pres.append(a)
            h = f(a)
        g = net.layers[-1].weight.to(x.dtype).reshape(1, -1).expand(x.shape[0], -1)
        for k in range(len(net.layers) - 2, -1, -1):
            g = fb(g, pres[k]) @ net.layers[k].weight.to(x.dtype)
        return g
    if isinstance(net, ICNNNet):
        p = _lin(net.first, x)
        pres = [p]
        z = F.softplus(p)
        for A, Wk in net.hidden:
            p = z @ A.to(x.dtype).T + _lin(Wk, x)
            pres.append(p)
            z = F.softplus(p)
        dz = net.a_out.to(x.dtype).reshape(1, -1).expand(x.shape[0], -1)
        g = net.skip.weight.to(x.dtype).reshape(1, -1).expand(x.shape[0], -1)
        for k in range(len(net.hidden) - 1, -1, -1):
            A, Wk = net.hidden[k]
            d = _sp_b(dz, pres[k + 1])
            g = g + d @ Wk.weight.to(x.dtype)
            dz = d @ A.to(x.dtype)
        return g + _sp_b(dz, pres[0]) @ net.first.weight.to(x.dtype)
    if isinstance(net, TaylorNet):
        ref = net.rho_ref.to(x.dtype)
        z = x / ref - 1.0 if net.variable == "ratio" else x - ref
        g = torch.zeros_like(z)
        for t, e in enumerate(net.exps):
            for s in range(z.shape[-1]):
                if e[s] == 0:
                    continue
                v = net.coefs[t].to(x.dtype) * e[s] * z[:, s] ** (e[s] - 1)
                for r in range(z.shape[-1]):
                    if r != s and e[r]:
                        v = v * z[:, r] ** e[r]
                g[:, s] = g[:, s] + v
        return g / ref if net.variable == "ratio" else g
    raise TypeError(type(net).__name__)


def reference_mu(spec: LocalSpec, rho: torch.Tensor, kBT: torch.Tensor) -> torch.Tensor:
    """``mu`` of ``spec`` at flat cells ``rho`` ``(P, n)``, ``kBT`` ``(P,)`` (no guard)."""
    rows = [kBT] + (list(spec.row_fn(kBT)) if spec.row_fn is not None else [])
    if spec.ideal == "gas":
        mu = kBT.unsqueeze(-1) * rho.clamp(min=spec.rho_eps).log()
    elif spec.ideal == "lattice":
        rc = rho.clamp(min=spec.rho_eps, max=1.0 - spec.rho_eps)
        mu = kBT.unsqueeze(-1) * (torch.log(rc) - torch.log1p(-rc))
    else:
        mu = torch.zeros_like(rho)
    for term in spec.terms:
        x = rho if term.in_ref is None else rho / term.in_ref.to(rho.dtype) - 1.0
        if term.t_slot is not None:
            x = torch.cat([x, rows[term.t_slot].to(rho.dtype).reshape(-1, 1).expand(x.shape[0], 1)], -1)
        if term.mirror:
            g = 0.5 * reference_grad(term.net, x) - 0.5 * reference_grad(term.net, 1.0 - x)
        else:
            g = reference_grad(term.net, x)
        g = g[:, :spec.n]
        if term.in_ref is not None:
            g = g / term.in_ref.to(rho.dtype)
        if term.grad_shift is not None:
            g = g - term.grad_shift.to(rho.dtype)
        if term.coef is not None:
            g = rows[term.coef].to(rho.dtype).reshape(-1, 1) * g
        mu = mu - g if term.subtract else mu + g
    return mu


def reference_M(spec: MobilitySpec, rho: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """``M`` of ``spec`` at flat cells ``rho`` ``(P, n)``, ``T`` ``(P,)`` (no guard), ``(P, n, n)``."""
    rows = list(spec.row_fn(T)) if spec.row_fn is not None else []
    if spec.kind == "lattice_scalar":
        r = rho.clamp(spec.rho_eps, 1.0 - spec.rho_eps)
        return (r * (1.0 - r) * rows[0].reshape(-1, 1)).unsqueeze(-1)
    n = spec.n
    if spec.raw is not None:
        raw = spec.raw.to(rho.dtype).expand(rho.shape[0], -1)
    else:
        x = rho if spec.in_ref is None else rho / spec.in_ref.to(rho.dtype) - 1.0
        if spec.with_T:
            x = torch.cat([x, rows[0].to(rho.dtype).reshape(-1, 1)], -1)
        f, _ = _act_fb(spec.net)
        for k, layer in enumerate(spec.net.layers):
            x = _lin(layer, x)
            if k < len(spec.net.layers) - 1:
                x = f(x)
        raw = x
    L = torch.zeros(rho.shape[0], n, n, dtype=rho.dtype, device=rho.device)
    idx = 0
    for i in range(n):
        for j in range(i + 1):
            L[:, i, j] = F.softplus(raw[:, idx]) if i == j else raw[:, idx]
            idx += 1
    rc = rho.clamp(min=0.0)
    g = rc * (1.0 - rc).clamp(min=0.0) if spec.prefactor == "mole_fraction" else rc
    s = g.clamp(min=0.0).sqrt()
    M = (L @ L.transpose(-1, -2)) * (s.unsqueeze(-1) * s.unsqueeze(-2))
    if spec.arrhenius:
        a = torch.stack([r.to(rho.dtype) for r in rows[(1 if spec.with_T else 0):]], -1)
        M = M * (a.unsqueeze(-1) * a.unsqueeze(-2))
    return M


# ---------------------------------------------------------------------------------------------------
# Runtime.
# ---------------------------------------------------------------------------------------------------

class CellFn:
    """``(rho, kBT, T) -> (mu_loc, M or None)`` on flat cells; see :func:`build_cell_fn`.

    ``rho`` ``(B, n, *grid)`` float32 contiguous on the kernel's device (any number of grid axes, read
    as flat cells); ``kBT``, ``T`` float32 on the same device, ``(B,)`` or one value for every row.
    ``mu_loc`` ``(B, n, *grid)``; ``M`` ``(B, n, n, *grid)``. ``out=(mu, M)`` writes into preallocated
    float32 contiguous tensors of those shapes (``M`` may be ``None``).

    ``cell_kbt``: one kBT per cell, float32 ``(ncell,)`` on the kernel's device (``ncell`` the cells of
    ``grid``, in C order), the same for every row. ``mu_loc`` is then evaluated at each cell's own kBT: its
    slots are ``cell_kbt`` and ``LocalSpec.row_fn(cell_kbt)``, built in torch on each call as a
    ``(ncell, NROW_MU)`` array that every row reads at its cell index. ``M`` keeps its per-row slots, at
    ``T``; ``kBT`` is still checked and gives the per-row slots that ``mu_loc`` then does not read. With
    ``cell_kbt=None`` the kernel reads the per-row slots, as without the keyword. ``cell_slots``: that array
    built once by :meth:`cell_slots` (or any run of whole rows of it, for a run of cells), in place of
    ``cell_kbt``, for a caller that evaluates the same field at every step: the same values, without the torch
    work of each call.

    Every check reads only shapes, dtypes and devices, so there is no host synchronisation: a call can be
    captured in a CUDA graph (one with ``cell_kbt`` reads its values at each replay, one with ``cell_slots``
    the slots' values).
    A call raises once ``f_local.mu_pointwise`` (or, with ``M``, the mobility) is replaced on the instance
    (:func:`instance_overrides`), once a forward hook appears on the model, on a module of ``f_local`` or,
    with ``M``, on a module of the mobility (:func:`forward_hooks`), and once the model's attribute that
    held ``f_local`` or, with ``M``, the mobility module at the build holds another module. These checks
    read Python attributes only."""

    def __init__(self, f_local, mobility_module, clamp_rho: Optional[float], device,
                 block: int = 128, weights_in: str = "auto", group: Optional[int] = None,
                 model=None):
        from aipf.rollout import _nvrtc
        self.f_local = f_local
        self.mobility_module = mobility_module
        self.model = model
        self.clamp_rho = None if clamp_rho is None else float(clamp_rho)
        self.block = int(block)
        self.weights_in = weights_in
        self.device = _cuda_device(device)
        self.local, self.mobility_spec = self._describe()
        if self.local is None:
            raise ValueError(f"{type(f_local).__name__} is not a supported f_local structure")
        self.group = (auto_group(self.local, self.mobility_spec) if group is None else int(group))
        self.gen = generate(self.local, self.mobility_spec, self.clamp_rho, self.block,
                            self.weights_in, self.group)
        self.n = self.gen.n
        self.has_M = self.gen.has_M
        image = _nvrtc.compile_image(self.gen.source, self.device)
        # Kernels reading weights from global memory share one loaded module per image and device; a
        # module with __constant__ weights holds this model's weights, so it is this CellFn's own.
        self._module = (_nvrtc.Module(image, self.device) if self.gen.constant
                        else _nvrtc.shared_module(image, self.device))
        self._f_mu_M = self._module.function("cell_mu_M")
        self._f_mu = self._module.function("cell_mu_only")
        self._f_M = self._module.function("cell_M_only") if self.has_M else None
        self.structure_key = hashlib.sha256(self.gen.source.encode()).hexdigest()[:16]
        self.weights = self.gen.weights.tensor(self.device)
        self._load_weights()
        self._watch()

    def _watch(self, slots: bool = True) -> None:
        """What a call checks besides replaced methods: the modules whose hooks the kernel would bypass and
        (``slots``: at the build) the model's attributes holding the parts the kernel reads."""
        mob = self.mobility_module if self.has_M else None
        self._sites = _hook_sites(self.model, self.f_local, mob)
        if slots:
            self._slots = _model_slots(self.model, self.f_local, mob)

    def _describe(self):
        local = describe_f_local(self.f_local)
        mob = None
        if self.mobility_module is not None and local is not None:
            mob = describe_mobility_module(self.mobility_module)
            if mob is not None and mob.n != local.n:
                mob = None
        return local, mob

    def _load_weights(self) -> None:
        if self.gen.constant:
            self._module.copy_to_global("CW", self.weights)

    def refresh(self) -> None:
        """Re-read every parameter and buffer the kernel uses from the model (same structure; no
        compilation). Device-to-device copies, plus one host read of a Taylor term's exponents."""
        local, mob = self._describe()
        gen = generate(local, mob, self.clamp_rho, self.block, self.weights_in, self.group)
        if gen.source != self.gen.source:
            raise RuntimeError("the model's structure changed; call build_cell_fn again")
        self.local, self.mobility_spec, self.gen = local, mob, gen
        self.weights.copy_(gen.weights.tensor(self.device))
        self._load_weights()
        self._watch(slots=False)

    def _row_input(self, name: str, v, B: int) -> torch.Tensor:
        """``kBT`` or ``T`` as ``(B,)``: float32 on the kernel's device, ``(B,)`` or one value."""
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(v).__name__}")
        if v.dtype != torch.float32 or v.device != self.device:
            raise ValueError(f"{name} must be float32 on {self.device}, got {v.dtype} on {v.device}")
        if tuple(v.shape) == (B,):
            return v
        if v.numel() == 1 and v.dim() <= 1:
            return v.reshape(1).expand(B)
        raise ValueError(f"{name} must have shape ({B},) (one value per row of rho) or one value, "
                         f"got {tuple(v.shape)}")

    def _rows(self, kBT: torch.Tensor, T: torch.Tensor, B: int) -> torch.Tensor:
        kBT = self._row_input("kBT", kBT, B)
        T = self._row_input("T", T, B)
        cols = [kBT]
        if self.local.row_fn is not None:
            cols += list(self.local.row_fn(kBT))
        return self._row_slots(cols, T, B)

    def _row_slots(self, local_cols: List[torch.Tensor], T: torch.Tensor, B: int) -> torch.Tensor:
        """The per-row slot array ``(B, NROW)``: the chemical potential's slots ``local_cols`` and then the
        mobility's, ``MobilitySpec.row_fn(T)``; each part must have the count its spec declares (the kernel
        reads row ``b`` at ``b * NROW`` and the mobility's slots after ``NROW_MU``)."""
        if len(local_cols) != self.local.n_row:
            raise ValueError(f"{type(self.f_local).__name__}'s row_fn gave {len(local_cols) - 1} slots after "
                             f"kBT; its LocalSpec declares n_row={self.local.n_row}, so {self.local.n_row - 1}")
        mob_cols: List[torch.Tensor] = []
        want = self.mobility_spec.n_row if self.has_M else 0
        if self.has_M and self.mobility_spec.row_fn is not None:
            mob_cols = list(self.mobility_spec.row_fn(T))
        if len(mob_cols) != want:
            raise ValueError(f"the mobility's row_fn gave {len(mob_cols)} slots; its MobilitySpec declares "
                             f"n_row={want}")
        return torch.stack([c.to(torch.float32).expand(B) for c in local_cols + mob_cols], dim=1).contiguous()

    def _cell_rows(self, cell_kbt, ncell: int) -> torch.Tensor:
        """The chemical potential's slots of every cell, ``(ncell, NROW_MU)``: ``cell_kbt`` and
        ``LocalSpec.row_fn(cell_kbt)``, built in torch on the device (shapes, dtypes and devices are the
        only checks, so no host synchronisation)."""
        if not isinstance(cell_kbt, torch.Tensor):
            raise TypeError(f"cell_kbt must be a tensor, got {type(cell_kbt).__name__}")
        if cell_kbt.dtype != torch.float32 or cell_kbt.device != self.device:
            raise ValueError(f"cell_kbt must be float32 on {self.device}, got {cell_kbt.dtype} on "
                             f"{cell_kbt.device}")
        if tuple(cell_kbt.shape) != (ncell,):
            raise ValueError(f"cell_kbt must have shape ({ncell},) (one kBT per cell of the grid, the same "
                             f"for every row of rho), got {tuple(cell_kbt.shape)}")
        cols = [cell_kbt]
        if self.local.row_fn is not None:
            cols += list(self.local.row_fn(cell_kbt))
        if len(cols) != self.local.n_row:
            raise ValueError(f"{type(self.f_local).__name__}'s row_fn gave {len(cols) - 1} slots after kBT; "
                             f"its LocalSpec declares n_row={self.local.n_row}, so {self.local.n_row - 1}")
        return torch.stack([c.to(torch.float32).expand(ncell) for c in cols], dim=1).contiguous()

    def cell_slots(self, cell_kbt: torch.Tensor) -> torch.Tensor:
        """The chemical potential's slots of every cell at the per-cell kBT ``cell_kbt`` (float32 ``(ncell,)``
        on the kernel's device), ``(ncell, NROW_MU)``: what a call with ``cell_kbt`` builds, to hand to calls
        as ``cell_slots`` (rows ``r0:r1`` for the cells ``r0:r1``)."""
        if not isinstance(cell_kbt, torch.Tensor):
            raise TypeError(f"cell_kbt must be a tensor, got {type(cell_kbt).__name__}")
        if cell_kbt.dim() != 1:
            raise ValueError(f"cell_kbt must have one axis (one kBT per cell), got shape {tuple(cell_kbt.shape)}")
        return self._cell_rows(cell_kbt, int(cell_kbt.shape[0]))

    def _given_slots(self, cell_slots, ncell: int) -> torch.Tensor:
        """``cell_slots`` checked as the ``(ncell, NROW_MU)`` slot array of :meth:`cell_slots` (shapes, dtypes and
        devices only)."""
        if not isinstance(cell_slots, torch.Tensor):
            raise TypeError(f"cell_slots must be a tensor, got {type(cell_slots).__name__}")
        want = (ncell, self.local.n_row)
        if (tuple(cell_slots.shape) != want or cell_slots.dtype != torch.float32
                or cell_slots.device != self.device or not cell_slots.is_contiguous()):
            raise ValueError(f"cell_slots must be a contiguous float32 {want} tensor on {self.device} (the "
                             f"slots of cell_slots(cell_kbt) for these cells); got {tuple(cell_slots.shape)} "
                             f"{cell_slots.dtype} on {cell_slots.device}, contiguous={cell_slots.is_contiguous()}")
        return cell_slots

    def _check_overrides(self) -> None:
        found = instance_overrides(self.f_local,
                                   self.mobility_module if self.has_M else None,
                                   self.model if self.has_M else None, self.clamp_rho)
        if found:
            raise RuntimeError(f"{', '.join(found)} was replaced on the instance after this cell kernel "
                               f"was built; the kernel cannot follow it, so evaluate the module itself")
        hooked = [label for label, mod in self._sites if mod._forward_hooks or mod._forward_pre_hooks]
        if hooked:
            raise RuntimeError(f"a forward hook is registered on {', '.join(hooked)}; this cell kernel "
                               f"would not run it, so evaluate the module itself")
        moved = [name for name, mod in self._slots if self.model._modules.get(name) is not mod]
        if moved:
            raise RuntimeError(f"{type(self.model).__name__}.{', '.join(moved)} holds another module than "
                               f"when this cell kernel was built; call build_cell_fn again")

    def _check(self, rho: torch.Tensor) -> Tuple[int, int]:
        self._check_overrides()
        if not isinstance(rho, torch.Tensor):
            raise TypeError(f"rho must be a tensor, got {type(rho).__name__}")
        if rho.dtype != torch.float32 or rho.device != self.device or not rho.is_contiguous():
            raise ValueError(f"rho must be float32, contiguous and on {self.device}; got {rho.dtype} "
                             f"on {rho.device}, contiguous={rho.is_contiguous()}")
        if rho.dim() < 2 or rho.shape[1] != self.n:
            raise ValueError(f"rho must be (B, {self.n}, *grid), got {tuple(rho.shape)}")
        B = int(rho.shape[0])
        ncell = 1
        for g in rho.shape[2:]:
            ncell *= int(g)
        return B, ncell

    def _out(self, name: str, t, shape: Tuple[int, ...]) -> torch.Tensor:
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"out {name} must be a tensor, got {type(t).__name__}")
        if (tuple(t.shape) != shape or t.dtype != torch.float32 or t.device != self.device
                or not t.is_contiguous()):
            raise ValueError(f"out {name} must be a contiguous float32 {shape} tensor on {self.device}; "
                             f"got {tuple(t.shape)} {t.dtype} on {t.device}, "
                             f"contiguous={t.is_contiguous()}")
        return t

    def _outputs(self, rho: torch.Tensor, out, B: int):
        grid = tuple(rho.shape[2:])
        m_shape = (B, self.n, self.n) + grid
        if out is None:
            mu = torch.empty_like(rho)
            M = (torch.empty(m_shape, dtype=torch.float32, device=rho.device)
                 if self.has_M else None)
            return mu, M
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise TypeError("out must be a pair (mu, M); M may be None")
        mu = self._out("mu", out[0], tuple(rho.shape))
        M = out[1]
        if M is not None:
            if not self.has_M:
                raise ValueError("out M was given but this kernel has no generated mobility")
            M = self._out("M", M, m_shape)
        return mu, M

    def __call__(self, rho: torch.Tensor, kBT: torch.Tensor, T: torch.Tensor,
                 out: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None, *,
                 cell_kbt: Optional[torch.Tensor] = None, cell_slots: Optional[torch.Tensor] = None
                 ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, ncell = self._check(rho)
        if cell_kbt is not None and cell_slots is not None:
            raise ValueError("give cell_kbt or cell_slots (the slots built from it), not both")
        rows = self._rows(kBT, T, B)
        # 0 is the null pointer: the kernel then reads the row's slots.
        if cell_slots is not None:
            cells = self._given_slots(cell_slots, ncell)
        else:
            cells = 0 if cell_kbt is None else self._cell_rows(cell_kbt, ncell)
        mu, M = self._outputs(rho, out, B)
        total = B * ncell
        if total == 0:
            return mu, M
        nblk = (total * self.group + self.block - 1) // self.block
        if self.has_M and M is not None:
            self._f_mu_M.launch((nblk, 1, 1), self.block,
                                [rho, rows, cells, self.weights, mu, M, ncell, total])
        else:
            self._f_mu.launch((nblk, 1, 1), self.block,
                              [rho, rows, cells, self.weights, mu, ncell, total])
        return mu, (M if self.has_M else None)

    def mobility(self, rho: torch.Tensor, T: torch.Tensor,
                 out: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        """``M`` alone (``None`` when the mobility is not generated)."""
        if not self.has_M:
            return None
        B, ncell = self._check(rho)
        T = self._row_input("T", T, B)
        rows = self._row_slots([torch.zeros_like(T)] * self.local.n_row, T, B)
        m_shape = (B, self.n, self.n) + tuple(rho.shape[2:])
        M = (self._out("M", out, m_shape) if out is not None
             else torch.empty(m_shape, dtype=torch.float32, device=rho.device))
        total = B * ncell
        if total:
            self._f_M.launch(((total * self.group + self.block - 1) // self.block, 1, 1), self.block,
                             [rho, rows, self.weights, M, ncell, total])
        return M

    def registers(self) -> Dict[str, int]:
        """Per-thread registers and local (spill) bytes of the fused kernel."""
        return {"registers": self._f_mu_M.attribute("registers"),
                "local_bytes": self._f_mu_M.attribute("local_bytes")}


def _matrix_sizes(local: Optional[LocalSpec], mob: Optional[MobilitySpec]) -> List[int]:
    sizes: List[int] = []

    def net(x):
        if isinstance(x, MLPNet):
            sizes.extend(l.weight.numel() for l in x.layers)
        elif isinstance(x, ICNNNet):
            sizes.append(x.first.weight.numel())
            for A, Wk in x.hidden:
                sizes.extend((A.numel(), Wk.weight.numel()))
    for t in (local.terms if local is not None else []):
        net(t.net)
    if mob is not None and mob.net is not None:
        net(mob.net)
    return sizes


def _net_work(net) -> Tuple[int, int]:
    """One net per cell: ``(multiply-adds of a forward pass, activations a reverse pass keeps)``."""
    if isinstance(net, MLPNet):
        return sum(l.weight.numel() for l in net.layers), sum(l.n_out for l in net.layers[:-1])
    if isinstance(net, ICNNNet):
        macs = net.first.weight.numel() + net.a_out.numel() + net.skip.weight.numel()
        macs += sum(A.numel() + Wk.weight.numel() for A, Wk in net.hidden)
        return macs, net.first.n_out + sum(int(A.shape[0]) for A, _ in net.hidden)
    if isinstance(net, TaylorNet):
        return len(net.exps) * net.n_in, 0
    return 0, 0


def cell_work(local: LocalSpec, mob: Optional[MobilitySpec]) -> Dict[str, int]:
    """What the fused kernel computes per cell, from the structure alone: ``"macs"``, the multiply-adds of
    every excess net forward and back (the analytic reverse pass costs one more forward; a mirrored term runs
    its net twice) plus the mobility net forward; ``"kept"``, the activations the reverse passes keep (the
    widths of the hidden layers, summed over the terms and their mirrors); ``"kept_max"``, the largest of
    them for one term (with its mirror), which is what the model's own functions hold at once, since they
    differentiate one term at a time."""
    macs = kept = kept_max = 0
    for t in local.terms:
        m, k = _net_work(t.net)
        runs = 2 if t.mirror else 1
        macs += 2 * m * runs
        kept += k * runs
        kept_max = max(kept_max, k * runs)
    if mob is not None and mob.net is not None:
        macs += _net_work(mob.net)[0]
    return {"macs": int(macs), "kept": int(kept), "kept_max": int(kept_max)}


def choose_backend(local: LocalSpec, mob: Optional[MobilitySpec], matmul: str = "ieee") -> str:
    """``"thread"`` for ``matmul="ieee"`` (it follows the unfused path's summation order, so it often
    matches it bit for bit), ``"tiled"`` for the reduced-precision modes, which only it implements."""
    return "thread" if matmul == "ieee" else "tiled"


def _cuda_device(device) -> torch.device:
    """``device`` with its index filled in (``"cuda"`` is the current device)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _fp32_on(module, device: torch.device) -> bool:
    """Every floating parameter of ``module`` is float32, and every parameter and buffer is on
    ``device`` (a buffer may be float64: a reference such as ``kBT_ref`` is cast where it is used)."""
    for t in module.parameters():
        if t.is_floating_point() and t.dtype != torch.float32:
            return False
    for t in list(module.parameters()) + list(module.buffers()):
        if _cuda_device(t.device) != device:
            return False
    return True


def build_cell_fn(model, *, clamp_rho: Optional[float], backend: str = "auto",
                  matmul: str = "ieee", block: Optional[int] = None,
                  weights_in: str = "auto", group: Optional[int] = None) -> Optional[CellFn]:
    """The fused per-cell kernel of ``model``, or ``None`` when ``model.f_local`` is not supported;
    its ``M`` is ``None`` when the model's mobility is not a generated form (:func:`describe_mobility`).
    ``clamp_rho``: the floor ``pointwise_guard`` applies before ``mu`` and ``M`` (``None``: no guard).
    ``matmul`` other than ``"ieee"`` is a reduced-precision opt-in (tiled backend only).
    The weights are read now; call :meth:`CellFn.refresh` after they change. ``None`` too for a model
    that is not fp32 on a CUDA device, whose ``mu_pointwise`` is replaced on the instance
    (:func:`instance_overrides`), or that has a forward hook on itself or on a module of ``f_local``
    (:func:`forward_hooks`); a replaced or hooked mobility gives ``M = None``."""
    f_local = getattr(model, "f_local", None)
    if f_local is None or describe_f_local(f_local) is None:
        return None
    mob = getattr(model, "_mobility", None)
    if (describe_mobility(model) is None or instance_overrides(None, mob, model, clamp_rho)
            or forward_hooks(mobility_module=mob)):
        mob = None
    return build_cell_fn_parts(f_local, mob, clamp_rho=clamp_rho, backend=backend, matmul=matmul,
                               block=block, weights_in=weights_in, group=group, model=model)


def build_cell_fn_parts(f_local, mobility_module=None, *, clamp_rho: Optional[float],
                        device=None, backend: str = "auto", matmul: str = "ieee",
                        block: Optional[int] = None, weights_in: str = "auto",
                        group: Optional[int] = None, model=None) -> Optional[CellFn]:
    """:func:`build_cell_fn` from the pieces: an ``f_local`` and a mobility module evaluated on flat
    cells (``M = mobility_module(rho_flat, T_flat)``, ``(P, n, n)``), or ``None`` for no ``M``.
    ``model``: the model these parts belong to, watched for a replaced ``mobility``, for forward hooks
    on itself and for its attributes holding the parts. ``None`` when ``f_local`` is not supported, not
    fp32 on one CUDA device, or has a replaced ``mu_pointwise``, or when ``model`` or a module of
    ``f_local`` has a forward hook; ``M = None`` when the mobility module is not supported, not fp32 on
    that device, replaced, or hooked."""
    if matmul not in MATMUL_MODES:
        raise ValueError(f"matmul={matmul!r} not in {MATMUL_MODES}")
    if backend not in BACKENDS:
        raise ValueError(f"backend={backend!r} not in {BACKENDS}")
    local = describe_f_local(f_local)
    if (local is None or instance_overrides(f_local, None, None, clamp_rho)
            or forward_hooks(model, f_local)):
        return None
    if device is None:
        device = next((t.device for t in f_local.parameters()), torch.device("cuda"))
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    device = _cuda_device(device)
    if not _fp32_on(f_local, device):
        return None
    if mobility_module is not None and (
            describe_mobility_module(mobility_module) is None or not _fp32_on(mobility_module, device)
            or instance_overrides(None, mobility_module, model, clamp_rho)
            or forward_hooks(mobility_module=mobility_module)):
        mobility_module = None
    if backend == "auto":
        mob = describe_mobility_module(mobility_module) if mobility_module is not None else None
        backend = choose_backend(local, mob, matmul)
    if backend == "tiled":
        from aipf.rollout._cell_triton import TiledCellFn
        # Cells per program: 16 measured fastest for fp32 (a 3 x 64 GELU MLP ran 1.4x faster than with 64
        # on an H200); the reduced-precision modes keep 64.
        return TiledCellFn(f_local, mobility_module, clamp_rho, device, matmul=matmul,
                           block=(16 if matmul == "ieee" else 64) if block is None else block,
                           model=model)
    if matmul != "ieee":
        raise ValueError(f"matmul={matmul!r} needs the tiled backend")
    return CellFn(f_local, mobility_module, clamp_rho, device, 128 if block is None else block,
                  weights_in, group, model=model)


def coverage(model) -> Dict[str, object]:
    """What :func:`build_cell_fn` would generate for ``model`` (CPU only, nothing compiled)."""
    f_local = getattr(model, "f_local", None)
    local = None if f_local is None else describe_f_local(f_local)
    mob = describe_mobility(model) if local is not None else None
    out: Dict[str, object] = {"mu": local is not None, "M": mob is not None}
    if local is not None:
        out["ideal"] = local.ideal
        out["terms"] = [type(t.net).__name__ for t in local.terms]
    if mob is not None:
        out["mobility"] = mob.kind if mob.raw is None and mob.net is None else (
            "cholesky_raw" if mob.raw is not None else "cholesky_mlp")
    return out

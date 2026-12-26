"""The tiled backend of the cell kernels: one Triton program per block of cells, every layer a matrix
product over the block (``tl.dot``), for nets too wide for one thread to hold a cell's activations.

The structure is the one :mod:`aipf.rollout.cell_kernels` reads; the generated source is a Python module.
Triton compiles a function from the source text it reads back through ``inspect`` (``linecache``), so
that text is entered in ``linecache`` before the module runs and written to a file in a private (mode
0700) folder of this process, removed at exit; Triton compiles exactly the generated source, whatever
happens to any file afterwards. The kernel cache (:func:`aipf.paths.kernel_cache`) is not used for it;
Triton keeps its compiled kernels in its own cache (``TRITON_CACHE_DIR``). Species,
hidden and output widths are padded to powers of two (at least 16) with zero weights; a zero-padded
term is added after the real ones, so it changes no sum. Math is libdevice (``__nv_expf``, ``__nv_logf``,
...), division and square root correctly rounded, and every step the unfused path rounds on its own
(``mu + kBT * g``) is a separately rounded multiply and add.

``matmul`` selects ``tl.dot``'s arithmetic: ``"ieee"`` (fp32 multiply-add, the default), ``"tf32x3"``
(three TF32 products, round-off level from fp32) or ``"fp16"`` (fp16 operands, fp32 sums; it changes
single trajectories, so it is for stochastic ensemble runs only). Only ``"ieee"`` is fp32 arithmetic; the
others are opt-in."""
from __future__ import annotations

import atexit
import hashlib
import linecache
import math
import os
import shutil
import sys
import tempfile
import threading
import types
from typing import List, Optional, Tuple

import torch

from aipf.rollout import cell_kernels as ck

MATMUL_MODES = ("ieee", "tf32x3", "fp16")


def _p2(v: int) -> int:
    return max(16, 1 << (int(v) - 1).bit_length())


def _flit(v: float) -> str:
    """A Python float literal that rounds to ``float32(v)``: Triton rounds Python floats to fp32."""
    import struct
    return repr(struct.unpack("<f", struct.pack("<f", float(v)))[0])


_HEADER = '''import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def clamp_min_(v, lo):
    return tl.where(v != v, v, tl.where(v < lo, lo, v))


@triton.jit
def clamp_(v, lo, hi):
    return tl.where(v != v, v, tl.where(v < lo, lo, tl.where(v > hi, hi, v)))


@triton.jit
def gelu_f(x):
    return x * 0.5 * (1.0 + libdevice.erf(x * KALPHA))


@triton.jit
def gelu_b(dy, x):
    cdf = 0.5 * (1.0 + libdevice.erf(x * KALPHA))
    pdf = libdevice.exp(-0.5 * x * x) * KBETA
    return dy * (cdf + x * pdf)


@triton.jit
def tanh_f(x):
    return libdevice.tanh(x)


@triton.jit
def tanh_b(dy, x):
    y = libdevice.tanh(x)
    return dy * (1.0 - y * y)


@triton.jit
def silu_f(x):
    return libdevice.div_rn(x, 1.0 + libdevice.exp(-x))


@triton.jit
def silu_b(dy, x):
    s = libdevice.div_rn(tl.full(x.shape, 1.0, tl.float32), 1.0 + libdevice.exp(-x))
    return dy * s * (1.0 + x * (1.0 - s))


@triton.jit
def softplus_f(x, beta: tl.constexpr, thr: tl.constexpr):
    if beta == 1.0:
        return tl.where(x > thr, x, libdevice.log1p(libdevice.exp(x)))
    else:
        xs = x * beta
        return tl.where(xs > thr, x, libdevice.div_rn(libdevice.log1p(libdevice.exp(xs)),
                                                      tl.full(x.shape, beta, tl.float32)))


@triton.jit
def softplus_b(dy, x, beta: tl.constexpr, thr: tl.constexpr):
    z = libdevice.exp(x * beta)
    return tl.where(x * beta > thr, dy, libdevice.div_rn(dy * z, z + 1.0))


@triton.jit
def ipow_(x, e: tl.constexpr):
    if e == 0:
        return tl.full(x.shape, 1.0, tl.float32)
    elif e == 1:
        return x
    elif e == 2:
        return x * x
    elif e == 3:
        return x * x * x
    else:
        return libdevice.pow(x, e * 1.0)

'''


class _Gen:
    """Straight-line Triton source for one structure; tensors are ``[BLOCK, width]`` tiles."""

    def __init__(self, weights: "ck._Weights", matmul: str, nsp: int):
        self.nsp = nsp
        self.w = weights
        self.matmul = matmul
        self.lines: List[str] = []
        self.k = 0

    def name(self, stem: str) -> str:
        self.k += 1
        return f"{stem}{self.k}"

    def emit(self, line: str) -> None:
        self.lines.append("    " + line)

    def slot(self, k: int, name: Optional[str] = None) -> str:
        """Slot ``k`` of the chemical potential: the row's (one value), or with ``CELL_MU`` each cell's
        own (a ``[BLOCK, 1]`` column read at the cell index, the same for every row)."""
        v = name or self.name("s")
        self.emit("if CELL_MU:")
        self.emit(f"    {v} = tl.load(cells + offs.to(tl.int64) * NROW_MU + {k}, mask=cmask, "
                  f"other=0.0)[:, None]")
        self.emit("else:")
        self.emit(f"    {v} = tl.load(rows + b * NROW{f' + {k}' if k else ''})")
        return v

    # ---- weight tiles ----
    def w_t(self, off: int, n: int, k: int, np_: int, kp: int) -> str:
        """``W^T`` as a ``[kp, np]`` tile of the ``(n, k)`` row-major matrix at ``off``."""
        v = self.name("WT")
        self.emit(f"{v} = tl.load(wg + {off} + tl.arange(0, {np_})[None, :] * {k} + tl.arange(0, {kp})[:, None], "
                  f"mask=(tl.arange(0, {kp})[:, None] < {k}) & (tl.arange(0, {np_})[None, :] < {n}), other=0.0)")
        return v

    def w_n(self, off: int, n: int, k: int, np_: int, kp: int) -> str:
        """``W`` as a ``[np, kp]`` tile."""
        v = self.name("W")
        self.emit(f"{v} = tl.load(wg + {off} + tl.arange(0, {np_})[:, None] * {k} + tl.arange(0, {kp})[None, :], "
                  f"mask=(tl.arange(0, {np_})[:, None] < {n}) & (tl.arange(0, {kp})[None, :] < {k}), other=0.0)")
        return v

    def vec(self, off: int, n: int, np_: int) -> str:
        v = self.name("v")
        self.emit(f"{v} = tl.load(wg + {off} + tl.arange(0, {np_}), mask=tl.arange(0, {np_}) < {n}, other=0.0)")
        return v

    def dot(self, a: str, b: str) -> str:
        if self.matmul == "fp16":
            return f"tl.dot({a}.to(tl.float16), {b}.to(tl.float16), out_dtype=tl.float32)"
        return f'tl.dot({a}, {b}, input_precision="{self.matmul}")'

    # ---- layers ----
    def dense(self, d: "ck.Dense", x: str, kp: int) -> Tuple[str, int]:
        """``x W^T + b`` for ``x`` ``[BLOCK, kp]``; returns the ``[BLOCK, np]`` tile and ``np``."""
        np_ = _p2(d.n_out)
        off = self.w.add(d.weight)
        wt = self.w_t(off, d.n_out, d.n_in, np_, kp)
        a = self.name("a")
        self.emit(f"{a} = {self.dot(x, wt)}")
        if d.bias is not None:
            bv = self.vec(self.w.add(d.bias), d.n_out, np_)
            self.emit(f"{a} = libdevice.add_rn({a}, {bv}[None, :])")
        return a, np_

    def back(self, d: "ck.Dense", dy: str, np_: int, kp: int) -> str:
        """``dy W`` for ``dy`` ``[BLOCK, np]``: the input adjoint ``[BLOCK, kp]``."""
        off = self.w.add(d.weight)
        wn = self.w_n(off, d.n_out, d.n_in, np_, kp)
        g = self.name("g")
        self.emit(f"{g} = {self.dot(dy, wn)}")
        return g

    def act(self, net, kind: str, *args) -> str:
        if net.activation == "softplus":
            return (f"softplus_{kind}({', '.join(args)}, {_flit(net.softplus_beta)}, "
                    f"{_flit(net.softplus_threshold)})")
        return f"{net.activation}_{kind}({', '.join(args)})"

    def mlp_grad(self, net: "ck.MLPNet", x: str, kp: int, scale: Optional[str]) -> str:
        layers = net.layers
        pres, widths = [], []
        h, hp = x, kp
        for k, layer in enumerate(layers[:-1]):
            a, np_ = self.dense(layer, h, hp)
            pres.append(a)
            widths.append((hp, np_))
            if k < len(layers) - 2:
                h = self.name("h")
                self.emit(f"{h} = {self.act(net, 'f', a)}")
                hp = np_
        last = layers[-1]
        up = "" if scale is None else f"{scale} * "
        if len(layers) == 1:
            g = self.name("g")
            wl = self.vec(self.w.add(last.weight), last.n_in, kp)
            self.emit(f"{g} = {up}{wl}[None, :] + tl.zeros([BLOCK, {kp}], tl.float32)")
            return g
        wl = self.vec(self.w.add(last.weight), last.n_in, widths[-1][1])
        dy = self.name("dy")
        self.emit(f"{dy} = {up}{wl}[None, :] + tl.zeros([BLOCK, {widths[-1][1]}], tl.float32)")
        for k in range(len(layers) - 2, -1, -1):
            d = self.name("d")
            self.emit(f"{d} = {self.act(net, 'b', dy, pres[k])}")
            dy = self.back(layers[k], d, widths[k][1], widths[k][0])
        return dy

    def mlp_forward(self, net: "ck.MLPNet", x: str, kp: int) -> Tuple[str, int]:
        h, hp = x, kp
        for k, layer in enumerate(net.layers):
            a, np_ = self.dense(layer, h, hp)
            if k == len(net.layers) - 1:
                return a, np_
            h = self.name("h")
            self.emit(f"{h} = {self.act(net, 'f', a)}")
            hp = np_
        raise AssertionError

    def icnn_grad(self, net: "ck.ICNNNet", x: str, kp: int, scale: Optional[str]) -> str:
        sp_f = lambda v: f"softplus_f({v}, 1.0, 20.0)"
        sp_b = lambda dy, v: f"softplus_b({dy}, {v}, 1.0, 20.0)"
        p, wp = self.dense(net.first, x, kp)
        pres, widths = [p], [wp]
        z = self.name("z")
        self.emit(f"{z} = {sp_f(p)}")
        hid = []
        for k, (A, Wk) in enumerate(net.hidden):
            hn = int(A.shape[0])
            hp = _p2(hn)
            ao = self.w.add(A)
            at = self.w_t(ao, hn, int(A.shape[1]), hp, wp)
            q = self.name("q")
            self.emit(f"{q} = {self.dot(z, at)}")
            r, _ = self.dense(Wk, x, kp)
            p = self.name("p")
            self.emit(f"{p} = libdevice.add_rn({q}, {r})")
            pres.append(p)
            hid.append((ao, Wk, hn, int(A.shape[1]), hp, wp))
            if k < len(net.hidden) - 1:
                z = self.name("z")
                self.emit(f"{z} = {sp_f(p)}")
            wp = hp
        up = "" if scale is None else f"{scale} * "
        av = self.vec(self.w.add(net.a_out), int(net.a_out.numel()), wp)
        dz = self.name("dz")
        self.emit(f"{dz} = {up}{av}[None, :] + tl.zeros([BLOCK, {wp}], tl.float32)")
        sv = self.vec(self.w.add(net.skip.weight), net.n_in, kp)
        g = self.name("gx")
        self.emit(f"{g} = {up}{sv}[None, :] + tl.zeros([BLOCK, {kp}], tl.float32)")
        for k in range(len(net.hidden) - 1, -1, -1):
            ao, Wk, hn, hprev, hp, pp = hid[k]
            d = self.name("d")
            self.emit(f"{d} = {sp_b(dz, pres[k + 1])}")
            gw = self.back(Wk, d, hp, kp)
            self.emit(f"{g} = libdevice.add_rn({g}, {gw})")
            an = self.w_n(ao, hn, hprev, hp, pp)
            dz = self.name("dz")
            self.emit(f"{dz} = {self.dot(d, an)}")
        d = self.name("d")
        self.emit(f"{d} = {sp_b(dz, pres[0])}")
        gw = self.back(net.first, d, widths[0], kp)
        self.emit(f"{g} = libdevice.add_rn({g}, {gw})")
        return g

    def col(self, t: str, s: int) -> str:
        """Column ``s`` of a ``[BLOCK, NSP]`` tile as a ``[BLOCK]`` vector (exact: one value plus zeros)."""
        return f"tl.sum(tl.where(cols[None, :] == {s}, {t}, 0.0), axis=1)"

    def taylor_grad(self, net: "ck.TaylorNet", z2: str, n: int) -> str:
        co = self.w.add(net.coefs)
        zs = []
        for s in range(n):
            v = self.name("zs")
            self.emit(f"{v} = {self.col(z2, s)}")
            zs.append(v)
        if net.variable == "ratio":
            P = {}
            for s in range(n):
                P[(0, s)] = None
                prev = None
                for e in range(1, net.degree + 1):
                    v = self.name("P")
                    self.emit(f"{v} = {zs[s]}" if e == 1 else f"{v} = {prev} * {zs[s]}")
                    P[(e, s)] = v
                    prev = v
            pw = lambda s, e: "1.0" if e == 0 else P[(e, s)]
        else:
            pw = lambda s, e: f"ipow_({zs[s]}, {e})"
        gs = []
        for s in range(n):
            g = self.name("gs")
            self.emit(f"{g} = tl.zeros([BLOCK], tl.float32)")
            gs.append(g)
        for t, e in enumerate(net.exps):
            for s in range(n):
                if e[s] == 0:
                    continue
                cv = f"tl.load(wg + {co + t})"
                fac = [cv, f"({float(e[s])} * {pw(s, e[s] - 1)})"]
                fac += [pw(r, e[r]) for r in range(n) if r != s and e[r] != 0]
                self.emit(f"{gs[s]} = libdevice.add_rn({gs[s]}, {' * '.join(fac)})")
        g2 = self.name("g")
        self.emit(f"{g2} = tl.zeros([BLOCK, NSP], tl.float32)")
        for s in range(n):
            self.emit(f"{g2} = tl.where(cols[None, :] == {s}, {gs[s]}[:, None], {g2})")
        return g2

    def net_grad(self, net, x: str, kp: int, scale: Optional[str]) -> str:
        if isinstance(net, ck.MLPNet):
            return self.mlp_grad(net, x, kp, scale)
        if isinstance(net, ck.ICNNNet):
            return self.icnn_grad(net, x, kp, scale)
        raise TypeError(type(net).__name__)


def _emit_local(spec: "ck.LocalSpec", g: _Gen) -> None:
    n = spec.n
    g.slot(0, "kbt")
    if spec.ideal == "gas":
        g.emit(f"rc = clamp_min_(x, {_flit(spec.rho_eps)})")
        g.emit("mu = libdevice.mul_rn(kbt, libdevice.log(rc))")
    elif spec.ideal == "lattice":
        g.emit(f"rc = clamp_(x, {_flit(spec.rho_eps)}, {_flit(1.0 - spec.rho_eps)})")
        g.emit("mu = libdevice.mul_rn(kbt, libdevice.sub_rn(libdevice.log(rc), libdevice.log1p(-rc)))")
    else:
        g.emit("mu = tl.zeros([BLOCK, NSP], tl.float32)")
    for term in spec.terms:
        net = term.net
        n_in = n + (1 if term.t_slot is not None else 0)
        kp = g.nsp
        xin = g.name("xin")
        if term.in_ref is not None:
            rv = g.vec(g.w.add(term.in_ref), n, kp)
            g.emit(f"{xin} = libdevice.sub_rn(libdevice.div_rn(x, tl.where(cols < {n}, {rv}, 1.0)[None, :]), 1.0)")
        else:
            rv = None
            g.emit(f"{xin} = x")
        if term.t_slot is not None:
            t = g.slot(term.t_slot)
            g.emit(f"{xin} = tl.where(cols[None, :] == {n}, {t}, {xin})")
        g.emit(f"{xin} = tl.where(cols[None, :] < {n_in}, {xin}, 0.0)")
        if isinstance(net, ck.TaylorNet):
            ref = g.vec(g.w.add(net.rho_ref), n, kp)
            tz = g.name("tz")
            if net.variable == "ratio":
                g.emit(f"{tz} = libdevice.sub_rn(libdevice.div_rn({xin}, tl.where(cols < {n}, {ref}, 1.0)[None, :]), 1.0)")
            else:
                g.emit(f"{tz} = libdevice.sub_rn({xin}, {ref}[None, :])")
            gr = g.taylor_grad(net, tz, n)
            if net.variable == "ratio":
                g.emit(f"{gr} = libdevice.div_rn({gr}, tl.where(cols < {n}, {ref}, 1.0)[None, :])")
        elif term.mirror:
            ga = g.net_grad(net, xin, kp, "0.5")
            xm = g.name("xm")
            g.emit(f"{xm} = tl.where(cols[None, :] < {n_in}, libdevice.sub_rn(1.0, {xin}), 0.0)")
            gb = g.net_grad(net, xm, kp, "0.5")
            gr = g.name("gm")
            g.emit(f"{gr} = libdevice.sub_rn({ga}, {gb})")
        else:
            gr = g.net_grad(net, xin, kp, None)
        if rv is not None:
            g.emit(f"{gr} = libdevice.div_rn({gr}, tl.where(cols < {n}, {rv}, 1.0)[None, :])")
        if term.grad_shift is not None:
            sv = g.vec(g.w.add(term.grad_shift), n, kp)
            g.emit(f"{gr} = libdevice.sub_rn({gr}, {sv}[None, :])")
        op = "sub_rn" if term.subtract else "add_rn"
        if term.coef is None:
            g.emit(f"mu = libdevice.{op}(mu, {gr})")
        else:
            c = g.slot(term.coef)
            g.emit(f"mu = libdevice.{op}(mu, libdevice.mul_rn({c}, {gr}))")


def _emit_mobility(spec: "ck.MobilitySpec", g: _Gen, n: int, row0: str) -> None:
    if spec.kind == "lattice_scalar":
        g.emit(f"rs = clamp_({g.col('x', 0)}, {_flit(spec.rho_eps)}, {_flit(1.0 - spec.rho_eps)})")
        g.emit(f"m0 = libdevice.mul_rn(libdevice.mul_rn(rs, libdevice.sub_rn(1.0, rs)), tl.load(rows + {row0}))")
        g.emit("tl.store(m_out + (b * NS * NS).to(tl.int64) * ncell + offs, m0, mask=cmask)")
        return
    nchol = n * (n + 1) // 2
    raws = []
    if spec.raw is not None:
        ro = g.w.add(spec.raw)
        raws = [f"(tl.zeros([BLOCK], tl.float32) + tl.load(wg + {ro + k}))" for k in range(nchol)]
    else:
        n_in = n + (1 if spec.with_T else 0)
        kp = g.nsp
        g.emit("xm_in = x")
        if spec.in_ref is not None:
            rv = g.vec(g.w.add(spec.in_ref), n, kp)
            g.emit(f"xm_in = libdevice.sub_rn(libdevice.div_rn(x, tl.where(cols < {n}, {rv}, 1.0)[None, :]), 1.0)")
        if spec.with_T:
            g.emit(f"xm_in = tl.where(cols[None, :] == {n}, tl.load(rows + {row0}), xm_in)")
        g.emit(f"xm_in = tl.where(cols[None, :] < {n_in}, xm_in, 0.0)")
        out, op_ = g.mlp_forward(spec.net, "xm_in", kp)
        for k in range(nchol):
            v = g.name("raw")
            g.emit(f"{v} = tl.sum(tl.where(tl.arange(0, {op_})[None, :] == {k}, {out}, 0.0), axis=1)")
            raws.append(v)
    L = {}
    idx = 0
    for i in range(n):
        for j in range(i + 1):
            v = raws[idx]
            if i == j:
                w = g.name("Ld")
                g.emit(f"{w} = softplus_f({v}, 1.0, 20.0)")
                v = w
            L[(i, j)] = v
            idx += 1
    g.emit("rcm = clamp_min_(x, 0.0)")
    if spec.prefactor == "mole_fraction":
        g.emit("gm = libdevice.mul_rn(rcm, clamp_min_(libdevice.sub_rn(1.0, rcm), 0.0))")
    else:
        g.emit("gm = rcm")
    g.emit("sq2 = libdevice.sqrt_rn(clamp_min_(gm, 0.0))")
    sq = []
    for s in range(n):
        v = g.name("sq")
        g.emit(f"{v} = {g.col('sq2', s)}")
        sq.append(v)
    a_base = 1 if spec.with_T else 0
    for i in range(n):
        for j in range(n):
            acc = g.name("acc")
            g.emit(f"{acc} = {L[(i, 0)]} * {L[(j, 0)]}")
            for k in range(1, min(i, j) + 1):
                g.emit(f"{acc} = libdevice.fma_rn({L[(i, k)]}, {L[(j, k)]}, {acc})")
            g.emit(f"{acc} = libdevice.mul_rn({acc}, libdevice.mul_rn({sq[i]}, {sq[j]}))")
            if spec.arrhenius:
                g.emit(f"{acc} = libdevice.mul_rn({acc}, libdevice.mul_rn(tl.load(rows + {row0} + {a_base + i}), "
                       f"tl.load(rows + {row0} + {a_base + j})))")
            g.emit(f"tl.store(m_out + (b * NS * NS + {i * n + j}).to(tl.int64) * ncell + offs, {acc}, mask=cmask)")


def generate(local: "ck.LocalSpec", mobility: Optional["ck.MobilitySpec"], clamp_rho: Optional[float],
             matmul: str = "ieee", block: int = 64) -> Tuple[str, "ck._Weights"]:
    if matmul not in MATMUL_MODES:
        raise ValueError(f"matmul={matmul!r} not in {MATMUL_MODES}")
    weights = ck._Weights()
    n = local.n
    widest = n + (1 if any(t.t_slot is not None for t in local.terms) else 0)
    if mobility is not None and mobility.with_T:
        widest = max(widest, n + 1)
    nsp = _p2(widest)
    gmu = _Gen(weights, matmul, nsp)
    _emit_local(local, gmu)
    gm = _Gen(weights, matmul, nsp)
    gm.k = 100000   # the mobility's names never meet the chemical potential's
    if mobility is not None:
        _emit_mobility(mobility, gm, n, f"b * NROW + {local.n_row}")
    nrow = local.n_row + (mobility.n_row if mobility is not None else 0)
    head = [
        f"NS = tl.constexpr({n})", f"NSP = tl.constexpr({nsp})", f"NROW = tl.constexpr({nrow})",
        f"NROW_MU = tl.constexpr({local.n_row})",
    ]
    guard = "x" if clamp_rho is None else f"clamp_min_(x, {_flit(clamp_rho)})"
    pro = [
        "pid = tl.program_id(0)",
        "b = tl.program_id(1)",
        "offs = pid * BLOCK + tl.arange(0, BLOCK)",
        "cmask = offs < ncell",
        "cols = tl.arange(0, NSP)",
        "smask = cols < NS",
        "m2 = cmask[:, None] & smask[None, :]",
        "x = tl.load(rho + (b * NS + cols[None, :]).to(tl.int64) * ncell + offs[:, None], mask=m2, other=0.0)",
        f"x = {guard}",
        "x = tl.where(smask[None, :], x, 0.0)",
    ]
    src = _HEADER.replace("KALPHA", _flit(math.sqrt(0.5))).replace(
        "KBETA", _flit((2.0 / math.sqrt(math.pi)) * math.sqrt(0.5) * 0.5))
    src += "\n".join(head) + "\n\n\n"
    body_mu = "\n".join(gmu.lines)
    # rows: (B, NROW), the per-row slots of mu and then of M; cells: (ncell, NROW_MU), the slots of mu per
    # cell, read instead of the row's when CELL_MU is set.
    src += ("@triton.jit\ndef cell_kernel(rho, rows, cells, wg, mu_out, m_out, ncell, BLOCK: tl.constexpr, "
            "WANT_M: tl.constexpr, CELL_MU: tl.constexpr):\n")
    src += "\n".join("    " + l for l in pro) + "\n"
    src += body_mu + "\n"
    src += ("    tl.store(mu_out + (b * NS + cols[None, :]).to(tl.int64) * ncell + offs[:, None], mu, "
            "mask=m2)\n")
    if mobility is not None:
        src += "    if WANT_M:\n"
        src += "\n".join("    " + l for l in gm.lines) + "\n"
    return src, weights


_modules = {}
_private_dir: Optional[str] = None
_dir_lock = threading.Lock()
_load_lock = threading.Lock()


def _source_dir() -> str:
    """A private (mode 0700) folder of this process, removed at exit: where generated source is written."""
    global _private_dir
    with _dir_lock:
        if _private_dir is None:
            _private_dir = tempfile.mkdtemp(prefix="aipf_cell_")
            atexit.register(shutil.rmtree, _private_dir, True)
        return _private_dir


def _load(src: str):
    """The module of the generated source ``src``, run from ``src`` itself (no bytecode file is read or
    written). Triton reads a kernel's source through its code object's file name, via ``linecache``:
    ``src`` is entered there under that name with no modification time, an entry ``linecache`` never
    reloads from disk, and the file (in :func:`_source_dir`) holds the same text for a reader that
    clears ``linecache``."""
    key = hashlib.sha256(src.encode()).hexdigest()[:24]
    with _load_lock:
        mod = _modules.get(key)
        if mod is not None:
            return mod
        path = os.path.join(_source_dir(), f"cell_{key}.py")
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(src)
        os.replace(tmp, path)
        linecache.cache[path] = (len(src), None, src.splitlines(True), path)
        name = f"aipf_cell_{key}"
        mod = types.ModuleType(name)
        mod.__file__ = path
        sys.modules[name] = mod
        exec(compile(src, path, "exec"), mod.__dict__)
        _modules[key] = mod
        return mod


class TiledCellFn(ck.CellFn):
    """:class:`~aipf.rollout.cell_kernels.CellFn` with the tiled (Triton) kernel; same call."""

    def __init__(self, f_local, mobility_module, clamp_rho, device, matmul: str = "ieee",
                 block: int = 64, num_warps: int = 4, model=None):
        self.f_local = f_local
        self.mobility_module = mobility_module
        self.model = model
        self.clamp_rho = None if clamp_rho is None else float(clamp_rho)
        self.device = ck._cuda_device(device)
        self.matmul = matmul
        self.block = int(block)
        self.num_warps = int(num_warps)
        self.local, self.mobility_spec = self._describe()
        if self.local is None:
            raise ValueError(f"{type(f_local).__name__} is not a supported f_local structure")
        self.source, w = generate(self.local, self.mobility_spec, self.clamp_rho, matmul, self.block)
        self.n = self.local.n
        self.has_M = self.mobility_spec is not None
        self._mod = _load(self.source)
        self.structure_key = hashlib.sha256(self.source.encode()).hexdigest()[:16]
        self.weights = w.tensor(self.device)
        self._watch()

    def refresh(self) -> None:
        local, mob = self._describe()
        src, w = generate(local, mob, self.clamp_rho, self.matmul, self.block)
        if src != self.source:
            raise RuntimeError("the model's structure changed; call build_cell_fn again")
        self.local, self.mobility_spec = local, mob
        self.weights.copy_(w.tensor(self.device))
        self._watch(slots=False)

    def _launch(self, rho, rows, mu, M, want_M: bool, cells=None) -> None:
        B, ncell = self._check(rho)
        if B * ncell == 0:
            return
        grid = ((ncell + self.block - 1) // self.block, B)
        # Triton launches on the current device and its current stream, whatever device the tensors are on
        with torch.cuda.device(self.device):
            self._mod.cell_kernel[grid](rho, rows, rows if cells is None else cells, self.weights, mu,
                                        M if M is not None else mu, ncell,
                                        BLOCK=self.block, WANT_M=bool(want_M and M is not None),
                                        CELL_MU=cells is not None, num_warps=self.num_warps)

    def __call__(self, rho, kBT, T, out=None, *, cell_kbt=None, cell_slots=None):
        B, ncell = self._check(rho)
        if cell_kbt is not None and cell_slots is not None:
            raise ValueError("give cell_kbt or cell_slots (the slots built from it), not both")
        rows = self._rows(kBT, T, B)
        if cell_slots is not None:
            cells = self._given_slots(cell_slots, ncell)
        else:
            cells = None if cell_kbt is None else self._cell_rows(cell_kbt, ncell)
        mu, M = self._outputs(rho, out, B)
        self._launch(rho, rows, mu, M, True, cells)
        return mu, (M if self.has_M else None)

    def mobility(self, rho, T, out=None):
        if not self.has_M:
            return None
        mu, M = self(rho, torch.zeros_like(T) if isinstance(T, torch.Tensor) else T, T,
                     out=(torch.empty_like(rho), out) if out is not None else None)
        return M

    def registers(self):
        return {"registers": -1, "local_bytes": -1}

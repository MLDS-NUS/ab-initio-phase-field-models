""":class:`aipf.rollout.speedup.SpeedUpSPDE` left to its own choices (``rhs="auto"``, ``cell_fn="auto"``) on every
kind of model this package runs, each row against :func:`aipf.rollout.imex.rollout_imex` on that row alone.

The models: the three published ones (H/He and Fe/B, two species; Lennard-Jones, one lattice fraction, loaded as
the one-field diagnosis loads it, cast to float32, with its pair kernel's ``W(r)`` transformed radially in place of
the lattice sum, which ``rollout_imex`` does not take); six species, as the two-dimensional toy with a
gradient-dependent mobility (not a :class:`NonlocalKernel`, so it runs on its own right-hand side) and as two local
free energies with an input-convex term on a nonlocal kernel (one network layer of 64, below
:data:`CELL_KERNEL_MAX_WORK`; two of 128, above it); and six synthetic models whose per-cell work lies either side
of the threshold: of the measured synthetic models (MLP energies on an ideal gas, a constant or an MLP mobility),
the three nearest below it and the three nearest above it, rebuilt here with the same structure, so that
:func:`cell_work` gives the work they were measured at.

Each runs a batch of two rows at different ``T`` for six steps; each row is ``rollout_imex`` on that row at
round-off (:func:`_err`, :data:`TOL`), on the CPU and on CUDA. ``info`` records what the rule read and what it
chose: the fused right-hand side exactly for an unmodified :class:`NonlocalKernel`; there the cell kernel exactly
for a float32 state on CUDA whose per-cell work is at most :data:`CELL_KERNEL_MAX_WORK`, else the model's own
functions with the reason (the device and dtype, or the work above the threshold)."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from aipf.functional.nonlocal_kernel import NonlocalKernel
from aipf.mobility import Mobility
from aipf.rollout.imex import rollout_imex
from aipf.rollout.speedup import CELL_KERNEL_MAX_WORK, cell_work, fused_form_refusal, rollout_speedup
from test_rollout_speedup import GRID2, TOL, TOY_KW, _err, _published, _toy, _toy_rows

GRID = (8, 8, 8)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]

#: ``(species, width, hidden layers, mobility)`` of the synthetic models nearest the threshold, with the per-cell
#: multiply-adds they were measured at: the cell kernel computed ``mu_loc`` and ``M`` faster than the model's own
#: functions for the first three and slower for the other three, apart from the first (3.4% slower), on an H200
#: (fp32, 128^3 cells, one box)
NEAR_THRESHOLD = {(2, 64, 3, "constant"): 16_768, (3, 64, 3, "constant"): 16_896,
                  (6, 64, 3, "constant"): 17_280, (2, 64, 4, "constant"): 24_960,
                  (3, 64, 4, "constant"): 25_088, (2, 64, 3, "mlp"): 25_280}


def _gelu_mlp(n_in, width, depth, n_out):
    layers = [nn.Linear(n_in, width), nn.GELU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(width, n_out))


class GasMLPLocal(nn.Module):
    """``f = kBT sum_i (rho_i ln rho_i - rho_i) + h(rho)``, ``h`` a GELU MLP of ``depth`` hidden layers of
    ``width``; opts in to the cell kernel through ``cell_kernel_spec``."""

    def __init__(self, n: int, width: int, depth: int, rho_eps: float = 1e-6):
        super().__init__()
        self.n_species, self.rho_eps = n, rho_eps
        self.h = _gelu_mlp(n, width, depth, 1)

    def f_pointwise(self, rho, kBT):
        r = rho.clamp(min=self.rho_eps)
        return kBT * (r * r.log() - r).sum(-1) + self.h(rho).squeeze(-1)

    def mu_pointwise(self, rho, kBT):
        mu = kBT.unsqueeze(-1) * rho.clamp(min=self.rho_eps).log()
        r = rho.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            dh = torch.autograd.grad(self.h(r).squeeze(-1).sum(), r)[0]
        return mu + dh

    def cell_kernel_spec(self):
        from aipf.rollout import cell_kernels as ck
        return ck.LocalSpec(n=self.n_species, ideal="gas", rho_eps=self.rho_eps,
                            terms=[ck.Term(ck.mlp_from_sequential(self.h))])


def _six_species_local(widths):
    """The cell-kernel tests' six-species local free energy (an MLP energy and an input-convex entropy of
    ``widths``), with the free energy whose second derivative the frozen operator takes."""
    from test_cell_kernels import SixSpeciesLocal

    class Local(SixSpeciesLocal):
        def f_pointwise(self, rho, kBT):
            r = rho.clamp(min=self.rho_eps)
            return self.h(rho).squeeze(-1) - kBT * self.s(rho) + kBT * (r * r.log() - r).sum(-1)
    return Local(6, 64, widths)


def _nonlocal(n):
    return NonlocalKernel(GRID, n, kB=1.0, rho_ref=[0.3] * n, kBT_ref=1.0, h_u=16, h_g=16, R_cut=3.0,
                          kernel_n_quad=17, kernel_n_k_table=17, kernel_k_table_max=8.0, kernel_hidden=8,
                          mobility_prefactor="mole_fraction", mobility_shape="mlp_rho", mobility_t_form="none",
                          mobility_hidden=16, ideal_form="gas", nyquist_mask=True)


def near_threshold_model(n, width, depth, mobility):
    """A nonlocal-kernel model of ``n`` species with :class:`GasMLPLocal` and a partial-density mobility, constant
    or a GELU MLP of the energy's shape."""
    torch.manual_seed(1000 * n + 10 * depth + width)
    model = _nonlocal(n)
    model.f_local = GasMLPLocal(n, width, depth)
    pairs = n * (n + 1) // 2
    if mobility == "constant":
        model._mobility = Mobility(n, "partial_density", "constant", "none", shape_init=torch.full((pairs,), 0.3))
    else:
        model._mobility = Mobility(n, "partial_density", "mlp_rho", "none", hidden=width)
        model._mobility.m_net = _gelu_mlp(n, width, depth, pairs)
    return model.float().eval()


def lj_model():
    """The published Lennard-Jones model (as the one-field diagnosis loads it, cast to float32) with its radial
    ``W(r)`` transformed by :class:`AnalyticRadialTransform` in place of its lattice sum, which has no value at a
    bare ``|k|`` and so is refused by ``rollout_imex``'s frozen operator; the local free energy, the mobility and
    ``W(r)`` are the published ones."""
    from aipf.functional.kernels import AnalyticRadialTransform
    model = _published("lj")
    R_cut = float(model.kernel.radial_set.envelope.R_cut)
    model.kernel.evaluator = AnalyticRadialTransform(R_cut, 256, 513, 16.0)
    return model.float().eval()


def six_species_model(widths):
    torch.manual_seed(5)
    model = _nonlocal(6)
    model.f_local = _six_species_local(widths)
    return model.float().eval()


def _state(mean, amp, grid, seed):
    """One row ``(1, n, half spectrum)``: ``mean`` plus Gaussian fluctuations of ``amp``, floored at 1e-3."""
    g = torch.Generator().manual_seed(seed)
    n = len(mean)
    rho = (torch.tensor(mean).view(1, n, *(1,) * len(grid)) + amp * torch.randn((1, n, *grid), generator=g))
    rho = rho.clamp(min=1e-3)
    return torch.fft.rfftn(rho, dim=tuple(range(-len(grid), 0))) / math.prod(grid)


def _noise(kBT, sigma):
    return {"kBT_noise": kBT, "noise_scale": 1.0, "noise_mode": "gaussian", "sigma_noise": sigma,
            "noise_eval": "ito", "predictor_floor": 1e-4}


def case(name):
    """``(model, rows, box, Ts, dt, kw)`` of model ``name``: two rows ``(1, n, half spectrum)`` at the two
    temperatures ``Ts``, one box ``box`` for both, the step ``dt`` and ``rollout_imex``'s keywords."""
    floor = dict(state_proj="floor", domain=None, mass_restore="shift")
    if name == "toy2d":
        rows = _toy_rows(2)
        return _toy(), rows, torch.tensor([float(g) for g in GRID2]), [0.5, 0.6], 0.05, dict(TOY_KW)
    if name in ("hhe", "feb", "lj"):
        from aipf.system import load
        model = lj_model() if name == "lj" else _published(name)
        kB = float(load(name).constants["kB"])
        mean, amp, dx, T, dt = {"hhe": ((0.40, 0.38), 0.02, 0.7071, 7000.0, 5e-3),
                                "feb": ((0.10, 0.04), 0.004, 1.4, 1800.0, 2e-3),
                                "lj": ((0.5,), 0.02, 0.476, 1.6, 1e-2)}[name]
        clamp = 1e-4 if name == "lj" else 1e-3
        kw = dict(kB=kB, m_stab="mean" if name == "feb" else "max", state_clamp=clamp, clamp_rho=clamp, **floor)
        # Fe-B published no stochastic run; on this small box a filter narrower than Lennard-Jones's
        # coarse-graining width lets its noise through
        kw["noise"] = None if name == "feb" else _noise(kB * T, {"hhe": 2.0, "lj": 0.5}[name])
    else:
        if name.startswith("six_"):
            model = six_species_model({"six_icnn64": (64,), "six_icnn2x128": (128, 128)}[name])
            n = 6
        else:
            key = NEAR_KEYS[name]
            model, n = near_threshold_model(*key), key[0]
        # the step is ten times shorter for the model whose two input-convex layers of 128 drive it fastest
        mean, amp, dx, T, dt = (0.15,) * n, 0.03, 1.0, 1.0, (1e-3 if name == "six_icnn2x128" else 1e-2)
        kw = dict(kB=1.0, m_stab="max", state_clamp=1e-3, clamp_rho=1e-3, noise=_noise(T, 2.0), **floor)
    rows = [_state(mean, amp, GRID, seed) for seed in (5, 6)]
    return model, rows, torch.tensor([dx * g for g in GRID]), [T, 0.95 * T], dt, kw


NEAR_KEYS = {f"n{n}_w{w}_d{d}_{m}": (n, w, d, m) for (n, w, d, m) in NEAR_THRESHOLD}
MODELS = ["hhe", "feb", "lj", "toy2d", "six_icnn64", "six_icnn2x128", *NEAR_KEYS]


def expected_choice(model, device):
    """What ``rhs="auto"`` and ``cell_fn="auto"`` take by their rule for a float32 state on ``device``:
    ``(rhs, cell_fn, why)``, ``why`` a word of the reason ``info["cell_fn_auto"]`` gives where the fused path takes
    the model's own functions."""
    if fused_form_refusal(model) is not None:
        return "model", None, None
    if torch.device(device).type != "cuda":
        return "fused", "model", "CUDA"
    if cell_work(model) > CELL_KERNEL_MAX_WORK:
        return "fused", "model", "CELL_KERNEL_MAX_WORK"
    return "fused", "cell_kernels", None


def test_the_models_reach_both_sides_of_the_rule():
    pytest.importorskip("aipf.rollout.cell_kernels")
    work = {name: cell_work(case(name)[0]) for name in MODELS if name != "toy2d"}
    for name, key in NEAR_KEYS.items():
        assert work[name] == NEAR_THRESHOLD[key], name
    below = sorted(name for name, w in work.items() if w <= CELL_KERNEL_MAX_WORK)
    assert below == sorted(["hhe", "lj", "six_icnn64", "n2_w64_d3_constant", "n3_w64_d3_constant",
                            "n6_w64_d3_constant"])
    assert fused_form_refusal(case("toy2d")[0]) is not None
    assert all(fused_form_refusal(case(name)[0]) is None for name in work)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", MODELS)
def test_auto_choices_follow_the_rule_and_each_row_is_rollout_imex(name, device):
    if name != "toy2d":
        pytest.importorskip("aipf.rollout.cell_kernels")
    model, rows, box, Ts, dt, kw = case(name)
    model = model.to(device)
    rows = [r.to(device) for r in rows]
    noisy = kw["noise"] is not None
    gens = [torch.Generator(device).manual_seed(60 + b) for b in range(2)] if noisy else None
    info = {}
    out = rollout_speedup(model, torch.cat(rows), box, Ts, dt, 6, save_every=2, generator=gens, info=info, **kw)
    rhs, cell_fn, why = expected_choice(model, device)
    assert (info["rhs"], info["cell_fn"]) == (rhs, cell_fn), info
    assert info["graph"] is (device == "cuda")
    if rhs == "fused":
        assert info["cell_work"] == cell_work(model) and info["cell_work_max"] == CELL_KERNEL_MAX_WORK
    if why is None:
        assert "cell_fn_auto" not in info
    else:
        assert why in info["cell_fn_auto"], info["cell_fn_auto"]
    assert bool(torch.isfinite(torch.view_as_real(out)).all())
    errs = []
    for b in range(2):
        g = None if gens is None else torch.Generator(device).manual_seed(60 + b)
        ref = rollout_imex(model, rows[b], box, Ts[b], dt, 6, save_every=2, generator=g, **kw)
        errs.append(_err(out[:, b], ref.to(out.device)))
    assert max(errs) < TOL[torch.float32], errs


class HostReadingLocal(GasMLPLocal):
    """:class:`GasMLPLocal` whose ``mu_pointwise`` reads a buffer back to the host on every call (``.item()``), as a
    model function that reads its parameters with ``.item()`` or ``.tolist()`` does; the value is unchanged."""

    def __init__(self, n, width, depth):
        super().__init__(n, width, depth)
        self.register_buffer("one", torch.ones(()))

    def mu_pointwise(self, rho, kBT):
        return super().mu_pointwise(rho, kBT) * self.one.item()


def host_reading_model():
    model = near_threshold_model(2, 16, 1, "constant")
    model.f_local = HostReadingLocal(2, 16, 1)
    return model.float().eval()


def _host_reading_case():
    _, rows, box, Ts, dt, kw = case("n2_w64_d3_constant")
    return host_reading_model(), rows, box, Ts, dt, kw


@cuda
@pytest.mark.parametrize("name", ["host_reading", "lj"])
def test_cuda_a_step_that_waits_on_the_host_runs_without_a_graph_and_leaves_cuda_usable(name):
    """A model function that reads a tensor back to the host on every call cannot be captured in a CUDA graph. With
    ``cell_fn="model"`` the engine meets that in its last warm-up step, before any capture begins, and steps without
    a graph: ``info`` says why, the run is the uncaptured one bit for bit and each row ``rollout_imex`` at round-off,
    and the generators, the memory pool and the sync debug mode are left as before (a capture that fails part-way
    would leave the first two in capture mode). ``graph=True`` raises, naming the option. The Lennard-Jones model's
    own functions run too, with or without a graph (its Taylor energy reads its exponents with ``.tolist()``)."""
    model, rows, box, Ts, dt, kw = _host_reading_case() if name == "host_reading" else case(name)
    model = model.cuda()
    rows = [r.cuda() for r in rows]

    def run(**opts):
        info = {}
        gens = [torch.Generator("cuda").manual_seed(60 + b) for b in range(2)]
        out = rollout_speedup(model, torch.cat(rows), box, Ts, dt, 6, save_every=2, generator=gens, info=info,
                              rhs="fused", cell_fn="model", **opts, **kw)
        return out, info
    out, info = run()
    assert info["cell_fn"] == "model"
    if name == "host_reading":
        assert info["graph"] is False
        assert "waits on the host" in info["graph_error"], info["graph_error"]
    else:
        assert info["graph"] is True or "waits on the host" in info["graph_error"], info
    plain, info_plain = run(graph=False)
    assert info_plain["graph"] is False and info_plain["graph_error"] is None
    assert torch.equal(out, plain)
    for b in range(2):
        ref = rollout_imex(model, rows[b], box, Ts[b], dt, 6, save_every=2,
                           generator=torch.Generator("cuda").manual_seed(60 + b), **kw)
        assert _err(out[:, b], ref.cpu()) < TOL[torch.float32]
    if name == "host_reading":
        with pytest.raises(RuntimeError, match="graph=True: a step of this model waits on the host"):
            run(graph=True)
    torch.randn(4, device="cuda")
    torch.randn(4, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    torch.cuda.empty_cache()
    assert torch.cuda.get_sync_debug_mode() == 0


#: run in a fresh process (``torch`` warns once per process when the sync debug mode is first set), with every
#: warning an error: a captured run, then a run whose step waits on the host
_FRESH_PROCESS = """
import sys, warnings
import torch
from test_rollout_speedup_generality import _host_reading_case, case
from aipf.rollout.speedup import rollout_speedup
cases = {"toy2d": case("toy2d"), "host_reading": _host_reading_case()}
warnings.simplefilter("error")
for name, (model, rows, box, Ts, dt, kw) in cases.items():
    gens = None if kw["noise"] is None else [torch.Generator("cuda").manual_seed(60 + b) for b in range(2)]
    info = {}
    out = rollout_speedup(model.cuda(), torch.cat(rows).cuda(), box, Ts, dt, 4, save_every=2, generator=gens,
                          info=info, **({"rhs": "fused", "cell_fn": "model"} if name == "host_reading" else {}), **kw)
    assert info["graph"] is (name == "toy2d"), info
    assert torch.cuda.get_sync_debug_mode() == 0
    assert bool(torch.isfinite(torch.view_as_real(out)).all())
    torch.zeros(2, device="cuda").cpu()
print("ok")
"""


@cuda
def test_cuda_the_host_sync_check_gives_no_warning_and_leaves_the_mode_off_with_warnings_as_errors():
    """The check of the last warm-up step sets ``torch``'s sync debug mode, whose first setting in a process gives a
    warning: a run gives none, also with every warning an error (``python -W error``), and leaves the mode off."""
    import os
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(__file__), *sys.path]))
    res = subprocess.run([sys.executable, "-c", _FRESH_PROCESS], capture_output=True, text=True, env=env,
                         timeout=600)
    assert res.returncode == 0 and res.stdout.strip().endswith("ok"), res.stdout + res.stderr

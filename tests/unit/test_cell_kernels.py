"""The generated per-cell kernels: the structure read off each module (CPU), the hand-written reverse mode
of that structure against the module's own autograd (CPU, float64), and the compiled kernel against
the module under the density guard (GPU, skipped without CUDA)."""
from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from aipf.functional.local_forms import FLocal
from aipf.mobility import Mobility
from aipf.rollout import cell_kernels as ck


def _randomize(mod: nn.Module, seed: int, std: float = 0.4) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * std)
    return mod


class SixSpeciesLocal(nn.Module):
    """``f = h(rho) - kBT s(rho) + kBT sum (rho ln rho - rho)``: ``h`` an MLP, ``s`` an input-convex net
    with the given hidden widths. Opts in to the generator through ``cell_kernel_spec``."""

    def __init__(self, n: int = 6, hidden: int = 64, widths=(64,), rho_eps: float = 1e-6):
        super().__init__()
        self.n_species, self.rho_eps = n, rho_eps
        self.h = nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.W = nn.ModuleList([nn.Linear(n, w) for w in widths])
        self.A_raw = nn.ParameterList([nn.Parameter(torch.randn(widths[k], widths[k - 1]))
                                       for k in range(1, len(widths))])
        self.a_raw = nn.Parameter(torch.randn(widths[-1]))
        self.w = nn.Linear(n, 1)

    def s(self, rho):
        z = F.softplus(self.W[0](rho))
        for k in range(1, len(self.W)):
            z = F.softplus(z @ F.softplus(self.A_raw[k - 1]).T + self.W[k](rho))
        return z @ F.softplus(self.a_raw) + self.w(rho).squeeze(-1)

    def mu_pointwise(self, rho, kBT):
        mu = kBT.unsqueeze(-1) * rho.clamp(min=self.rho_eps).log()
        r = rho.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            dh = torch.autograd.grad(self.h(r).squeeze(-1).sum(), r)[0]
        r = rho.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            ds = torch.autograd.grad(self.s(r).sum(), r)[0]
        mu = mu + dh
        return mu - kBT.unsqueeze(-1) * ds

    def cell_kernel_spec(self):
        s = ck.ICNNNet(first=ck._dense(self.W[0]),
                       hidden=[(F.softplus(self.A_raw[k - 1].detach()), ck._dense(self.W[k]))
                               for k in range(1, len(self.W))],
                       a_out=F.softplus(self.a_raw.detach()), skip=ck._dense(self.w))
        return ck.LocalSpec(n=self.n_species, ideal="gas", rho_eps=self.rho_eps,
                            terms=[ck.Term(ck.mlp_from_sequential(self.h)),
                                   ck.Term(s, coef=0, subtract=True)])


class JointWithTHeads(nn.Module):
    """A joint excess net of ``(rho, kBT / kBT_ref)`` plus the split form's ``u``, ``kBT g``, ``T ln T`` and
    ``T^2`` heads on one ideal gas: every kind of slot the chemical potential reads (``kBT`` itself, a net
    input and coefficients) in one kernel. Opts in to the generator through ``cell_kernel_spec``."""

    def __init__(self):
        super().__init__()
        self.n_species = 2
        self.joint = FLocal(2, [0.3, 0.25], 1.2, None, 8, ideal_form="gas", f_exc_form="joint",
                            h_joint=12, joint_depth=2)
        self.split = FLocal(2, [0.4, 0.3], 1.3, 8, 8, ideal_form="gas", u_form="mlp", g_exc_form="mlp",
                            enable_TlnT=True, enable_T2=True, h_g_hat=6, h_g_tilde=6,
                            tbasis_ortho_window=(1.0, 1.6), tbasis_ortho_points=7)

    def mu_pointwise(self, rho, kBT):
        excess = self.split.mu_pointwise(rho, kBT) - self.split._mu_id(rho, kBT)
        return self.joint.mu_pointwise(rho, kBT) + excess

    def cell_kernel_spec(self):
        a, b = ck.describe_f_local(self.joint), ck.describe_f_local(self.split)
        shift = a.n_row - 1          # the split form's coefficient slots follow the joint form's
        terms = list(a.terms) + [dataclasses.replace(t, coef=t.coef + shift if t.coef else t.coef)
                                 for t in b.terms]

        def row_fn(kBT):
            return list(a.row_fn(kBT)) + list(b.row_fn(kBT))
        return ck.LocalSpec(n=2, ideal="gas", rho_eps=a.rho_eps, terms=terms, row_fn=row_fn,
                            n_row=a.n_row + b.n_row - 1)


def _locals():
    """(name, f_local) for every form the generator covers."""
    return [
        ("split icnn/icnn gas", FLocal(3, [0.3, 0.2, 0.1], 1.0, 8, 12, ideal_form="gas",
                                       u_form="icnn", g_exc_form="icnn")),
        ("split mlp gauge/mlp TlnT T2 ortho tanh", FLocal(
            2, [0.4, 0.3], 1.3, 16, 12, ideal_form="gas", u_form="mlp", gauge_fix=True,
            g_exc_form="mlp", enable_TlnT=True, enable_T2=True, h_g_hat=8, h_g_tilde=8,
            tbasis_ortho_window=(1.0, 1.6), tbasis_ortho_points=7, activation="tanh")),
        ("split taylor ratio/icnn mirror lattice", FLocal(
            2, [0.4, 0.5], None, None, 10, ideal_form="lattice", u_form="taylor", u_degree=4,
            u_parity="full", u_variable="ratio", g_exc_form="icnn", g_symmetry="mirror",
            icnn_output_bias=False)),
        ("split taylor difference/mlp silu", FLocal(
            2, [0.4, 0.5], 1.0, None, 10, ideal_form="gas", u_form="taylor", u_degree=5,
            u_parity="full", u_variable="difference", g_exc_form="mlp", activation="silu")),
        ("joint depth 3 silu scaled lattice", FLocal(
            3, [0.2, 0.25, 0.3], 1.2, None, 8, ideal_form="lattice", f_exc_form="joint",
            h_joint=24, joint_depth=3, activation="silu", input_scale=True)),
        ("split mlp/mlp softplus scaled TlnT", FLocal(
            2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas", u_form="mlp", g_exc_form="mlp",
            enable_TlnT=True, h_g_hat=6, activation="softplus", input_scale=True)),
        ("one field taylor even/icnn", FLocal(
            1, [0.5], None, None, 6, ideal_form="lattice", u_form="taylor", u_degree=6,
            u_parity="even", u_variable="difference", g_exc_form="icnn")),
        ("six species h - kBT s, one layer", SixSpeciesLocal(6, 16, (12,))),
        ("six species h - kBT s, two layers", SixSpeciesLocal(6, 16, (12, 10))),
        ("joint with T ln T and T^2 heads", JointWithTHeads()),
    ]


def _local(name: str) -> nn.Module:
    return dict(_locals())[name]


def _mobilities():
    gen = torch.Generator().manual_seed(3)
    return [
        Mobility(3, "partial_density", "mlp_rho_t", "none", hidden=8, activation="tanh",
                 input_ref=[0.3, 0.2, 0.1]),
        Mobility(2, "mole_fraction", "constant", "arrhenius", shape_init=torch.randn(3, generator=gen),
                 t_ref=1.3, activation_energy_init=[0.3, -0.2], kB=1.0),
        Mobility(2, "mole_fraction", "fixed", "none", shape_init=torch.randn(3, generator=gen)),
        Mobility(2, "partial_density", "mlp_rho", "arrhenius", hidden=12, activation="silu",
                 t_ref=1.0, activation_energy_init=[0.1, 0.2], kB=1.0),
        Mobility(3, "mole_fraction", "mlp_rho", "none", hidden=10, activation="softplus"),
        Mobility(1, "mole_fraction", "lattice_scalar", "arrhenius", shape_init=0.3, rho_eps=1e-4,
                 t_ref=1.2, activation_energy_init=0.4, kB=1.0),
    ]


def _cells(n: int, P: int, seed: int, hi: float, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)
    rho = 0.02 + (hi - 0.02) * torch.rand(P, n, generator=gen, dtype=dtype)
    rho[:4] = torch.tensor([0.0, 1e-7, 1e-3, -1e-3], dtype=dtype).view(4, 1)  # below every floor
    kBT = 1.0 + 0.6 * torch.rand(P, generator=gen, dtype=dtype)
    return rho, kBT


# ---- CPU: the structure ----------------------------------------------------------------------------

@pytest.mark.parametrize("name,f_local", _locals(), ids=[c[0] for c in _locals()])
def test_reverse_mode_of_the_structure_matches_autograd(name, f_local):
    f_local = _randomize(f_local, 7).double().eval()
    spec = ck.describe_f_local(f_local)
    assert spec is not None and spec.n == f_local.n_species
    hi = 0.6 / f_local.n_species if getattr(f_local, "ideal_form", "gas") == "lattice" else 0.6
    rho, kBT = _cells(f_local.n_species, 64, 11, hi)
    want = f_local.mu_pointwise(rho, kBT)
    got = ck.reference_mu(spec, rho, kBT)
    torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("k", range(len(_mobilities())))
def test_mobility_structure_matches_module(k):
    mob = _randomize(_mobilities()[k], 5).double().eval()
    spec = ck.describe_mobility_module(mob)
    assert spec is not None
    n = mob.n_species
    rho, T = _cells(n, 64, 13, 0.9 / n)
    torch.testing.assert_close(ck.reference_M(spec, rho, T), mob(rho, T), rtol=1e-12, atol=1e-12)


def test_structure_of_each_form():
    split = ck.describe_f_local(_locals()[1][1])
    assert split.ideal == "gas" and split.n_row == 3        # kBT, c_TlnT, c_T2
    assert [type(t.net).__name__ for t in split.terms] == ["MLPNet"] * 4
    assert split.terms[0].grad_shift is not None and split.terms[1].coef == 0
    assert [l.weight.shape for l in split.terms[0].net.layers] == [(16, 2), (16, 16), (1, 16)]
    assert split.terms[0].net.activation == "tanh"
    joint = ck.describe_f_local(_locals()[4][1])
    assert len(joint.terms) == 1 and joint.terms[0].t_slot == 1 and joint.terms[0].in_ref is not None
    assert len(joint.terms[0].net.layers) == 4 and joint.terms[0].net.n_in == 4
    mirror = ck.describe_f_local(_locals()[2][1])
    assert isinstance(mirror.terms[0].net, ck.TaylorNet) and mirror.terms[1].mirror
    assert mirror.terms[1].net.skip.bias is None
    six = ck.describe_f_local(SixSpeciesLocal())
    assert six.n == 6 and six.terms[1].subtract and six.terms[1].coef == 0
    both = ck.describe_f_local(JointWithTHeads())       # kBT, kBT / kBT_ref, c_TlnT, c_T2
    assert both.n_row == 4 and len(both.row_fn(torch.ones(3))) == 3
    assert [(t.t_slot, t.coef) for t in both.terms] == [(1, None), (None, None), (None, 0), (None, 2),
                                                         (None, 3)]


def test_unsupported_structures_give_none():
    class Custom(nn.Module):
        def mu_pointwise(self, rho, kBT):
            return rho
    assert ck.describe_f_local(Custom()) is None
    deferred = FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas", defer_T_heads=True)
    assert ck.describe_f_local(deferred) is None
    tanh_gelu = FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas", u_form="mlp", g_exc_form="mlp")
    tanh_gelu.g_net.net[1] = nn.GELU(approximate="tanh")
    assert ck.describe_f_local(tanh_gelu) is None
    assert ck.describe_mobility_module(nn.Linear(2, 2)) is None
    assert ck.build_cell_fn(nn.Module(), clamp_rho=1e-3) is None

    class NoMobility(nn.Module):
        def __init__(self):
            super().__init__()
            self.f_local = FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas")
    assert ck.describe_mobility(NoMobility()) is None


def test_backend_choice():
    feb_like = ck.describe_f_local(FLocal(2, [0.3, 0.3], 1.0, None, 8, ideal_form="gas",
                                          f_exc_form="joint", h_joint=64, joint_depth=4))
    small = ck.describe_f_local(FLocal(2, [0.3, 0.3], 1.0, 16, 32, ideal_form="gas"))
    assert ck.choose_backend(feb_like, None) == "thread"
    assert ck.choose_backend(small, None) == "thread"
    assert ck.choose_backend(small, None, "tf32x3") == "tiled"
    assert ck.choose_backend(small, None, "fp16") == "tiled"
    for mode in ("bf16", "tf32"):
        with pytest.raises(ValueError, match="not in"):
            ck.build_cell_fn_parts(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), None,
                                   clamp_rho=None, matmul=mode)


def test_threads_per_cell():
    feb_like = ck.describe_f_local(FLocal(2, [0.3, 0.3], 1.0, None, 8, ideal_form="gas",
                                          f_exc_form="joint", h_joint=64, joint_depth=4))
    small = ck.describe_f_local(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"))
    assert ck.auto_group(feb_like, None) == 2 and ck.auto_group(small, None) == 1
    assert ck.auto_group(ck.describe_f_local(SixSpeciesLocal(6, 64, (128, 128))), None) == 2
    assert ck.auto_group(ck.describe_f_local(SixSpeciesLocal(6, 64, (64,))), None) == 1
    src = ck.generate(feb_like, None, 1e-3, group=4).source
    assert "__shfl_sync" in src and "#define GRP 4" in src
    with pytest.raises(ValueError):
        ck.generate(small, None, 1e-3, group=3)


def test_tiled_source_parses_for_every_form():
    import ast
    from aipf.rollout import _cell_triton
    mobs = _mobilities()
    for _, fl in _locals():
        spec = ck.describe_f_local(fl)
        mob = next((ck.describe_mobility_module(m) for m in mobs if m.n_species == spec.n), None)
        for mode in _cell_triton.MATMUL_MODES:
            src, _ = _cell_triton.generate(spec, mob, 1e-3, mode)
            ast.parse(src)


def test_source_is_generated_per_structure_not_per_weight():
    a = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1)
    b = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 2)
    ga = ck.generate(ck.describe_f_local(a), None, 1e-3)
    gb = ck.generate(ck.describe_f_local(b), None, 1e-3)
    assert ga.source == gb.source
    assert not torch.equal(ga.weights.tensor("cpu"), gb.weights.tensor("cpu"))
    assert "cell_mu_M" in ga.source and "HAS_M 0" in ga.source and not ga.constant
    assert "__ldg" in ga.source
    const = ck.generate(ck.describe_f_local(a), None, 1e-3, weights_in="constant")
    assert const.constant and "__constant__" in const.source
    big = ck.generate(ck.describe_f_local(SixSpeciesLocal(6, 64, (128, 128))), None, None)
    assert "#pragma unroll 1" in big.source


def test_grouped_kernels_need_whole_warps():
    spec = ck.describe_f_local(FLocal(2, [0.3, 0.3], 1.0, 16, 16, ideal_form="gas"))
    with pytest.raises(ValueError, match="multiple of 32"):
        ck.generate(spec, None, 1e-3, block=48, group=2)
    ck.generate(spec, None, 1e-3, block=64, group=2)
    ck.generate(spec, None, 1e-3, block=48, group=1)


class Owner(nn.Module):
    """A model shape the guard and the builder both read: ``f_local``, ``_mobility``, ``mobility``."""

    def __init__(self, f_local, mob):
        super().__init__()
        self.f_local, self._mobility = f_local, mob

    def mobility(self, rho, T):
        return self._mobility(rho, T)


def test_instance_overrides_except_the_guard_with_the_same_floor():
    from aipf.rollout.imex import pointwise_guard
    owner = Owner(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), _mobilities()[2])
    fl, mob = owner.f_local, owner._mobility
    assert ck.instance_overrides(fl, mob, owner, 1e-3) == []
    with pointwise_guard(owner, 1e-3):
        assert ck.instance_overrides(fl, mob, owner, 1e-3) == []
        assert ck.instance_overrides(fl, mob, owner, 1e-4) == ["FLocal.mu_pointwise", "Owner.mobility"]
        assert len(ck.instance_overrides(fl, mob, owner, None)) == 2
    assert ck.instance_overrides(fl, mob, owner, 1e-3) == []
    fl.mu_pointwise = lambda rho, kBT: rho
    assert ck.instance_overrides(fl, None, None, 1e-3) == ["FLocal.mu_pointwise"]
    with pointwise_guard(owner, 1e-3):       # the guard around a replaced method is not the module
        assert "FLocal.mu_pointwise" in ck.instance_overrides(fl, mob, owner, 1e-3)
    del fl.mu_pointwise
    mob.forward = lambda rho, T: rho
    assert ck.instance_overrides(None, mob, owner, 1e-3) == ["Mobility.forward"]


def test_forward_hooks_on_the_model_f_local_and_mobility_are_found():
    owner = Owner(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), _mobilities()[3])
    fl, mob = owner.f_local, owner._mobility
    assert ck.forward_hooks(owner, fl, mob) == []
    handles = [owner.register_forward_hook(lambda m, a, o: o),
               fl.register_forward_pre_hook(lambda m, a: None),
               next(m for m in fl.modules() if isinstance(m, nn.Linear)).register_forward_hook(
                   lambda m, a, o: o),
               mob.register_forward_hook(lambda m, a, o: o, with_kwargs=True)]
    found = ck.forward_hooks(owner, fl, mob)
    assert len(found) == 4 and found[0] == "Owner" and found[1] == "f_local"
    assert found[2].startswith("f_local.") and found[3] == "mobility"
    assert ck.forward_hooks(None, fl, None) == found[1:3]
    owner.kernel = nn.Linear(2, 2)                        # only the model itself, not all its parts
    owner.kernel.register_forward_hook(lambda m, a, o: o)
    assert ck.forward_hooks(owner, None, None) == ["Owner"]
    for h in handles:
        h.remove()
    assert ck.forward_hooks(owner, fl, mob) == []


def test_models_the_kernel_cannot_take_give_none_not_an_error():
    fl = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1)
    assert ck.build_cell_fn_parts(fl, None, clamp_rho=1e-3) is None               # on the CPU
    assert ck.build_cell_fn_parts(fl.double(), None, clamp_rho=1e-3) is None      # float64
    fl.float().mu_pointwise = lambda rho, kBT: rho
    assert ck.build_cell_fn_parts(fl, None, clamp_rho=1e-3) is None               # replaced method


def test_nvrtc_library_names_cover_cuda_12_and_13():
    from aipf.rollout import _nvrtc
    names = _nvrtc._nvrtc_names()
    assert {"libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"} <= set(names)


def test_concurrent_builders_load_a_shared_image_once(monkeypatch):
    """Threads asking at once for the module of one image and device load it once and share it (a
    stand-in for the driver's load, slow enough for the threads to meet)."""
    import threading
    import time
    from aipf.rollout import _nvrtc
    loads = []

    class SlowModule:
        def __init__(self, image, device):
            loads.append((image, device))
            time.sleep(0.05)

    monkeypatch.setattr(_nvrtc, "Module", SlowModule)
    monkeypatch.setattr(_nvrtc, "_shared", {})
    start = threading.Barrier(8)
    got = []

    def build(image):
        start.wait()
        got.append(_nvrtc.shared_module(image, torch.device("cuda", 0)))

    threads = [threading.Thread(target=build, args=(b"one image",)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1 and len(got) == 8 and all(m is got[0] for m in got)
    other = _nvrtc.shared_module(b"another image", torch.device("cuda", 0))
    assert other is not got[0] and len(loads) == 2
    assert _nvrtc.shared_module(b"one image", torch.device("cuda", 1)) is not got[0]


def test_generated_triton_source_is_private_and_is_what_triton_reads(tmp_path, monkeypatch):
    """The generated source goes to this process's private folder, never to the kernel cache, and
    ``inspect`` (through which Triton reads a kernel's source) returns the generated text even after
    the file on disk is changed or removed."""
    import inspect
    import os
    import stat
    from aipf.rollout import _cell_triton
    src = "def value():\n    return 1\n"
    monkeypatch.setattr(_cell_triton, "_modules", {})
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    monkeypatch.setenv("AIPF_KERNEL_CACHE", str(cache))
    mod = _cell_triton._load(src)
    assert mod.value() == 1
    assert not list(cache.iterdir())
    private = _cell_triton._source_dir()
    assert os.path.dirname(mod.__file__) == private
    assert stat.S_IMODE(os.stat(private).st_mode) == 0o700
    assert not os.path.exists(os.path.join(private, "__pycache__"))
    with open(mod.__file__, "w") as fh:                       # a change after the module was run
        fh.write("def value():\n    return 2\n")
    assert inspect.getsource(mod.value) == src
    os.remove(mod.__file__)
    assert inspect.getsource(mod.value) == src
    assert _cell_triton._load(src) is mod


@pytest.mark.parametrize("mode", [0o770, 0o720, 0o707, 0o777])
def test_a_kernel_cache_others_can_write_is_refused(tmp_path, monkeypatch, mode):
    import os
    import stat
    from aipf.rollout import _nvrtc
    monkeypatch.setattr(_nvrtc, "_refused", set())
    folder = tmp_path / "cache"
    monkeypatch.setenv("AIPF_KERNEL_CACHE", str(folder))
    assert _nvrtc.cache_dir() == str(folder)             # not there yet: made private on first write
    _nvrtc._disk_write("k", b"image")
    assert stat.S_IMODE(os.stat(folder).st_mode) == 0o700
    assert _nvrtc._disk_read("k") == b"image"
    os.chmod(folder, mode)
    with pytest.warns(RuntimeWarning, match="writable by its group or by others"):
        assert _nvrtc.cache_dir() is None
    assert _nvrtc._disk_read("k") is None
    _nvrtc._disk_write("k2", b"other")
    assert not (folder / "k2.bin").exists()
    os.chmod(folder, 0o700)
    assert _nvrtc._disk_read("k") == b"image"


def test_a_kernel_cache_of_another_user_is_refused(tmp_path, monkeypatch):
    import os
    from aipf.rollout import _nvrtc
    monkeypatch.setattr(_nvrtc, "_refused", set())
    folder = tmp_path / "cache"
    folder.mkdir(mode=0o700)
    monkeypatch.setenv("AIPF_KERNEL_CACHE", str(folder))
    assert _nvrtc.cache_dir() == str(folder)
    owner = os.stat(folder).st_uid
    monkeypatch.setattr(_nvrtc.os, "getuid", lambda: owner + 1)
    with pytest.warns(RuntimeWarning, match="not by this user"):
        assert _nvrtc.cache_dir() is None
    (tmp_path / "file").write_bytes(b"")
    monkeypatch.setenv("AIPF_KERNEL_CACHE", str(tmp_path / "file"))
    with pytest.warns(RuntimeWarning, match="not a folder"):
        assert _nvrtc.cache_dir() is None


# ---- GPU: the compiled kernel ----------------------------------------------------------------------

def test_a_cache_file_cut_short_or_changed_is_compiled_again(tmp_path, monkeypatch):
    """An image file that is empty, cut short or changed after it was written is not loaded: it is removed, and
    the next write puts a whole one in its place."""
    from aipf.rollout import _nvrtc
    monkeypatch.setattr(_nvrtc, "_refused", set())
    folder = tmp_path / "cache"
    monkeypatch.setenv("AIPF_KERNEL_CACHE", str(folder))
    _nvrtc._disk_write("k", b"an image")
    path = folder / "k.bin"
    whole = path.read_bytes()
    for bad in (b"", whole[:-1], whole[:-1] + b"!", b"an image"):
        path.write_bytes(bad)
        path.chmod(0o600)
        assert _nvrtc._disk_read("k") is None
        assert not path.exists()
        _nvrtc._disk_write("k", b"an image")
        assert _nvrtc._disk_read("k") == b"an image"
    assert not [p for p in folder.iterdir() if p.suffix == ".tmp"]


def test_a_cache_file_is_private_and_one_others_can_write_is_not_loaded(tmp_path, monkeypatch):
    """Image files are written with mode 0600 whatever the umask; a file its group or others can write, or one
    of another user, is not loaded (also in a folder that is itself safe)."""
    import os
    import stat
    from aipf.rollout import _nvrtc
    monkeypatch.setattr(_nvrtc, "_refused", set())
    folder = tmp_path / "cache"
    folder.mkdir(mode=0o755)
    monkeypatch.setenv("AIPF_KERNEL_CACHE", str(folder))
    old = os.umask(0o002)
    try:
        _nvrtc._disk_write("k", b"an image")
    finally:
        os.umask(old)
    path = folder / "k.bin"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert _nvrtc._disk_read("k") == b"an image"
    for mode in (0o620, 0o602, 0o664):
        os.chmod(path, mode)
        assert _nvrtc._disk_read("k") is None
    os.chmod(path, 0o600)
    owner = os.stat(path).st_uid
    real_fstat = os.fstat
    monkeypatch.setattr(_nvrtc.os, "fstat", lambda fd: os.stat_result(
        tuple(real_fstat(fd))[:4] + (owner + 1,) + tuple(real_fstat(fd))[5:]))
    assert _nvrtc._disk_read("k") is None


def test_row_slots_must_have_the_counts_the_specs_declare():
    """The per-row slot array has the stride the kernel was compiled with: a ``row_fn`` that gives another count
    of slots than its spec declares is refused (as with a ``cell_kbt``), for the chemical potential's slots and
    for the mobility's."""
    fn = object.__new__(ck.CellFn)
    fn.f_local, fn.device = object(), torch.device("cpu")
    fn.local = ck.LocalSpec(n=2, ideal="gas", rho_eps=1e-6, terms=[], row_fn=lambda k: [2 * k, 3 * k], n_row=3)
    fn.mobility_spec = ck.MobilitySpec(n=2, kind="raw", row_fn=lambda T: [T, T], n_row=2)
    fn.has_M = True
    kBT, T = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])
    rows = fn._rows(kBT, T, 2)
    assert torch.equal(rows, torch.tensor([[1.0, 2.0, 3.0, 3.0, 3.0], [2.0, 4.0, 6.0, 4.0, 4.0]]))
    fn.local.n_row = 4
    with pytest.raises(ValueError, match="row_fn gave 2 slots after kBT; its LocalSpec declares n_row=4"):
        fn._rows(kBT, T, 2)
    fn.local.n_row = 3
    fn.mobility_spec.n_row = 3
    with pytest.raises(ValueError, match="the mobility's row_fn gave 2 slots; its MobilitySpec declares n_row=3"):
        fn._rows(kBT, T, 2)
    fn.has_M = False
    assert fn._rows(kBT, T, 2).shape == (2, 3)


def _gpu():
    from aipf.rollout import _nvrtc
    reason = _nvrtc.unavailable_reason()
    if reason is not None:
        pytest.skip(f"cell kernels cannot run here: {reason}")
    return torch.device("cuda")


def _close(got, want, rtol=1e-5, floor=1e-6):
    """Every entry within ``rtol`` of itself plus ``floor`` times the largest entry: the rounding of a
    sum whose terms have that size (an entry near zero is such a sum after cancellation). No entry may
    err by more than a millionth of the scale, so a wrong small entry cannot hide behind the largest."""
    assert got.shape == want.shape and torch.isfinite(want).all()
    err = (got - want).abs()
    bound = rtol * want.abs() + floor * want.abs().max()
    worst = float((err / bound.clamp(min=1e-30)).max())
    assert worst <= 1.0, f"worst entry is {worst:.2f} times its bound"


def _module_reference(f_local, mob, rho, kBT, T, floor, cell_kbt=None):
    """``mu`` and ``M`` of the modules on the flat cells of ``rho`` under the density guard; ``mu`` at
    ``cell_kbt`` (one kBT per cell, the same for every row) when it is given."""
    from aipf.rollout.imex import pointwise_guard
    B, n = rho.shape[:2]
    grid = rho.shape[2:]
    P = rho[0, 0].numel()
    rf = rho.reshape(B, n, P).permute(0, 2, 1).reshape(-1, n)
    owner = Owner(f_local, mob)
    kBT_flat = kBT.view(B, 1).expand(B, P).reshape(-1) if cell_kbt is None else cell_kbt.repeat(B)
    with pointwise_guard(owner, floor):
        mu = owner.f_local.mu_pointwise(rf, kBT_flat)
        M = None if mob is None else owner.mobility(rf, T.view(B, 1).expand(B, P).reshape(-1))
    mu = mu.view(B, P, n).permute(0, 2, 1).reshape(rho.shape)
    if M is not None:
        M = M.view(B, P, n, n).permute(0, 2, 3, 1).reshape(B, n, n, *grid)
    return mu, M


def _field(n, B, grid, seed, dev, lattice=False):
    gen = torch.Generator().manual_seed(seed)
    rho = ((0.6 / n if lattice else 0.6) * torch.rand(B, n, *grid, generator=gen)).to(dev)
    flat = rho.view(B, n, -1)
    flat[:, :, :4] = torch.tensor([0.0, 1e-7, 1e-3, -1e-3], device=dev)   # at and below the floor
    return rho


@pytest.mark.parametrize("backend", ["thread", "tiled"])
@pytest.mark.parametrize("k", range(len(_locals())), ids=[c[0] for c in _locals()])
def test_every_local_form_compiles_and_matches_its_module(k, backend):
    dev = _gpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    f_local = _randomize(_locals()[k][1], 7).to(dev).eval()
    n = f_local.n_species
    mob = next((m for m in _mobilities() if m.n_species == n), None)
    mob = None if mob is None else _randomize(mob, 5).to(dev).eval()
    fn = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend=backend)
    B, grid = 2, (5, 6, 7)
    rho = _field(n, B, grid, k, dev, lattice=getattr(f_local, "ideal_form", "gas") == "lattice")
    T = torch.tensor([1.05, 1.45], device=dev)
    mu, M = fn(rho, T.clone(), T)
    mu_ref, M_ref = _module_reference(f_local, mob, rho, T, T, 1e-3)
    _close(mu, mu_ref)
    assert (M is None) == (mob is None)
    if mob is not None:
        _close(M, M_ref)


@pytest.mark.parametrize("backend", ["thread", "tiled"])
@pytest.mark.parametrize("k", range(len(_mobilities())))
def test_kernel_matches_module_under_guard(k, backend):
    dev = _gpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    mob = _randomize(_mobilities()[k], 5).to(dev).eval()
    n = mob.n_species
    f_local = next(fl for _, fl in _locals() if fl.n_species == n)
    f_local = _randomize(f_local, 7).to(dev).eval()
    fn = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend=backend)
    rho = _field(n, 2, (5, 6, 7), k, dev, lattice=True)
    T = torch.tensor([1.1, 1.4], device=dev)
    mu, M = fn(rho, T.clone(), T)
    mu_ref, M_ref = _module_reference(f_local, mob, rho, T, T, 1e-3)
    _close(mu, mu_ref)
    _close(M, M_ref)
    out = (torch.empty_like(mu), torch.empty_like(M))
    fn(rho, T.clone(), T, out=out)
    assert torch.equal(out[0], mu) and torch.equal(out[1], M)
    assert torch.equal(fn.mobility(rho, T), M)


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_bad_inputs_are_refused(backend):
    dev = _gpu()
    f_local = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1).to(dev).eval()
    mob = _randomize(_mobilities()[3], 2).to(dev).eval()
    fn = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend=backend)
    rho = _field(2, 3, (16,), 0, dev)
    kBT = torch.tensor([1.0, 1.2, 1.4], device=dev)
    mu, M = fn(rho, kBT, kBT)
    # one value for every row is broadcast to all of them, not read past its end
    one = torch.tensor([1.2], device=dev)
    mu1, M1 = fn(rho, one, one)
    mu3, M3 = fn(rho, one.expand(3).contiguous(), one.expand(3).contiguous())
    assert torch.equal(mu1, mu3) and torch.equal(M1, M3)
    bad_rows = [kBT[:2], kBT.double(), kBT.cpu(), kBT.view(3, 1), [1.0, 1.0, 1.0]]
    for bad in bad_rows:
        with pytest.raises((ValueError, TypeError)):
            fn(rho, bad, kBT)
        with pytest.raises((ValueError, TypeError)):
            fn(rho, kBT, bad)
    for bad in (rho.cpu(), rho.double(), rho.transpose(0, 2).contiguous().transpose(0, 2)):
        with pytest.raises(ValueError):
            fn(bad, kBT, kBT)
    good = (torch.empty_like(mu), torch.empty_like(M))
    bad_outs = [(mu[:2].clone(), good[1]), (mu.double(), good[1]), (mu.cpu(), good[1]),
                (good[0], M[..., :8].clone()), (good[0], M.transpose(1, 2)), (good[0], M.cpu()),
                (good[0],)]
    for bad in bad_outs:
        with pytest.raises((ValueError, TypeError)):
            fn(rho, kBT, kBT, out=bad)
    with pytest.raises(ValueError):
        fn.mobility(rho, kBT, out=M.double())
    fn(rho, kBT, kBT, out=good)
    assert torch.equal(good[0], mu) and torch.equal(good[1], M)


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_a_method_replaced_after_the_build_stops_the_kernel(backend):
    from aipf.rollout.imex import pointwise_guard
    dev = _gpu()
    f_local = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1).to(dev).eval()
    owner = Owner(f_local, _randomize(_mobilities()[3], 2).to(dev).eval())
    fn = ck.build_cell_fn_parts(f_local, owner._mobility, clamp_rho=1e-3, backend=backend, model=owner)
    rho = _field(2, 2, (16,), 0, dev)
    T = torch.tensor([1.0, 1.3], device=dev)
    mu, M = fn(rho, T, T)
    with pointwise_guard(owner, 1e-3):              # the guard the kernel applies itself
        assert torch.equal(fn(rho, T, T)[0], mu)
    with pointwise_guard(owner, 1e-2):              # another floor
        with pytest.raises(RuntimeError):
            fn(rho, T, T)
    owner.mobility = lambda r, t: 2 * owner._mobility(r, t)
    with pytest.raises(RuntimeError):
        fn(rho, T, T)
    assert ck.build_cell_fn_parts(f_local, owner._mobility, clamp_rho=1e-3, backend=backend,
                                  model=owner).has_M is False
    del owner.mobility
    f_local.mu_pointwise = lambda r, k: r
    with pytest.raises(RuntimeError):
        fn(rho, T, T)
    assert ck.build_cell_fn_parts(f_local, None, clamp_rho=1e-3, backend=backend) is None
    del f_local.mu_pointwise
    assert torch.equal(fn(rho, T, T)[0], mu)


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_a_hook_or_a_reassigned_part_stops_the_kernel(backend):
    """Forward hooks (and pre-hooks) on the model, on ``f_local`` or any of its modules, or on the
    mobility module are code the kernel bypasses: the builder refuses them (``M = None`` for the
    mobility) and a call raises once one is registered; so does a reassigned ``_mobility`` or
    ``f_local``."""
    dev = _gpu()
    f_local = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1).to(dev).eval()
    mob = _randomize(_mobilities()[3], 2).to(dev).eval()
    owner = Owner(f_local, mob)
    rho = _field(2, 2, (16,), 0, dev)
    T = torch.tensor([1.0, 1.3], device=dev)

    def build():
        return ck.build_cell_fn_parts(f_local, owner._mobility, clamp_rho=1e-3, backend=backend,
                                      model=owner)

    fn = build()
    assert fn.has_M
    mu, M = fn(rho, T, T)
    linear = next(m for m in f_local.modules() if isinstance(m, nn.Linear))
    for where, register in ((owner, "register_forward_hook"), (owner, "register_forward_pre_hook"),
                            (f_local, "register_forward_hook"), (linear, "register_forward_pre_hook"),
                            (mob, "register_forward_hook"), (mob.m_net, "register_forward_pre_hook")):
        hook = (lambda m, a: None) if "pre" in register else (lambda m, a, o: o)
        handle = getattr(where, register)(hook)
        with pytest.raises(RuntimeError, match="hook"):
            fn(rho, T, T)
        with pytest.raises(RuntimeError, match="hook"):
            fn.mobility(rho, T)
        again = build()
        if where is mob or where is mob.m_net:
            assert again is not None and again.has_M is False
            assert torch.equal(again(rho, T, T)[0], mu)
        else:
            assert again is None
        handle.remove()
        assert torch.equal(fn(rho, T, T)[0], mu)
    mu_only = ck.build_cell_fn_parts(f_local, None, clamp_rho=1e-3, backend=backend, model=owner)
    handle = mob.register_forward_hook(lambda m, a, o: o)
    assert torch.equal(mu_only(rho, T, T)[0], mu)       # a kernel without M does not read the mobility
    handle.remove()

    other = _randomize(_mobilities()[3], 5).to(dev).eval()
    owner._mobility = other
    with pytest.raises(RuntimeError, match="_mobility"):
        fn(rho, T, T)
    assert torch.equal(mu_only(rho, T, T)[0], mu)
    owner._mobility = mob
    assert torch.equal(fn(rho, T, T)[1], M)
    owner.f_local = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 6).to(dev).eval()
    for kernel in (fn, mu_only):
        with pytest.raises(RuntimeError, match="f_local"):
            kernel(rho, T, T)
    owner.f_local = f_local
    assert torch.equal(fn(rho, T, T)[0], mu)


def test_triton_compiles_the_generated_source_when_the_file_is_swapped(monkeypatch):
    """A writer that changes the source file right after it is written does not change what Triton
    compiles: Triton reads the generated text (the kernel stores 1, the swapped file would store 2)."""
    import os
    pytest.importorskip("triton")
    dev = _gpu()
    from aipf.rollout import _cell_triton
    src = "import triton\nimport triton.language as tl\n\n\n@triton.jit\ndef put(x):\n    tl.store(x, 1.0)\n"
    swapped = src.replace("1.0", "2.0")
    replace = os.replace

    def replace_then_swap(a, b):
        replace(a, b)
        if os.path.basename(str(b)).startswith("cell_"):
            with open(b, "w") as fh:
                fh.write(swapped)

    monkeypatch.setattr(_cell_triton, "_modules", {})
    with monkeypatch.context() as m:
        m.setattr(os, "replace", replace_then_swap)
        mod = _cell_triton._load(src)
    with open(mod.__file__) as fh:
        assert fh.read() == swapped
    assert "1.0" in mod.put.src and "2.0" not in mod.put.src
    x = torch.zeros(1, device=dev)
    mod.put[(1,)](x)
    assert x.item() == 1.0


def test_models_off_fp32_cuda_give_none():
    dev = _gpu()
    fl = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1).to(dev)
    assert ck.build_cell_fn_parts(fl.double(), None, clamp_rho=1e-3) is None
    mob64 = _randomize(_mobilities()[3], 2).to(dev).double()
    fn = ck.build_cell_fn_parts(fl.float(), mob64, clamp_rho=1e-3)
    assert fn is not None and fn.has_M is False


def test_kernels_of_one_structure_share_one_loaded_module():
    dev = _gpu()
    a = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1).to(dev).eval()
    b = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 2).to(dev).eval()
    fa = ck.build_cell_fn_parts(a, None, clamp_rho=1e-3, backend="thread")
    fb = ck.build_cell_fn_parts(b, None, clamp_rho=1e-3, backend="thread")
    assert fa._module is fb._module
    rho = _field(2, 1, (64,), 0, dev)
    kBT = torch.ones(1, device=dev)
    _close(fa(rho, kBT, kBT)[0], _module_reference(a, None, rho, kBT, kBT, 1e-3)[0])
    _close(fb(rho, kBT, kBT)[0], _module_reference(b, None, rho, kBT, kBT, 1e-3)[0])
    ca = ck.CellFn(a, None, 1e-3, dev, weights_in="constant")
    cb = ck.CellFn(b, None, 1e-3, dev, weights_in="constant")
    assert ca._module is not cb._module
    assert torch.equal(ca(rho, kBT, kBT)[0], fa(rho, kBT, kBT)[0])


@pytest.mark.parametrize("unroll_limit", [ck.UNROLL_LIMIT, 16])
def test_grouped_kernel_is_bitwise_the_one_thread_kernel(unroll_limit, monkeypatch):
    """Several threads per cell do the same arithmetic in the same order: identical bits, also with
    the wide-layer loops kept rolled (a small unroll limit forces that on these small nets)."""
    dev = _gpu()
    monkeypatch.setattr(ck, "UNROLL_LIMIT", unroll_limit)
    gen = torch.Generator().manual_seed(4)
    for f_local, mob in ((FLocal(2, [0.3, 0.3], 1.0, 16, 12, ideal_form="gas", u_form="mlp",
                                 g_exc_form="mlp", enable_TlnT=True, h_g_hat=8),
                          _mobilities()[3]),
                         (FLocal(3, [0.3, 0.2, 0.1], 1.0, 8, 12, ideal_form="gas", u_form="icnn",
                                 g_exc_form="icnn"), _mobilities()[0]),
                         (SixSpeciesLocal(6, 16, (16, 8)), None)):
        f_local = _randomize(f_local, 3).to(dev).eval()
        mob = None if mob is None else _randomize(mob, 4).to(dev).eval()
        n = f_local.n_species
        rho = (0.5 / n * torch.rand(2, n, 300, generator=gen)).to(dev)
        T = torch.tensor([1.1, 1.4], device=dev)
        ref = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend="thread", group=1)(rho, T, T)
        for G in (2, 4, 8):
            got = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend="thread", group=G)(rho, T, T)
            assert torch.equal(got[0], ref[0])
            assert (got[1] is None and ref[1] is None) or torch.equal(got[1], ref[1])


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_six_species_kernel_matches_autograd(backend):
    dev = _gpu()
    for widths in ((16,), (12, 10)):
        fl = _randomize(SixSpeciesLocal(6, 16, widths), 9, 0.3).to(dev).eval()
        fn = ck.build_cell_fn_parts(fl, None, clamp_rho=1e-4, backend=backend)
        rho = (0.3 * torch.rand(3, 6, 20, 20, generator=torch.Generator().manual_seed(0))).to(dev)
        kBT = torch.tensor([0.5, 1.0, 1.5], device=dev)
        mu, M = fn(rho, kBT, kBT)
        assert M is None
        _close(mu, _module_reference(fl, None, rho, kBT, kBT, 1e-4)[0])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")
@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_a_kernel_on_another_gpu_than_the_current_one_runs_there(backend):
    """A kernel built for ``cuda:1`` and called while ``cuda:0`` is current launches on ``cuda:1`` (Triton, like
    the driver, launches on the current device unless told otherwise): the same values as with ``cuda:1``
    current, and the module's own."""
    _gpu()
    if backend == "tiled":
        pytest.importorskip("triton")
    dev = torch.device("cuda", 1)
    f_local = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1).to(dev).eval()
    rho = _field(2, 2, (6, 5), 0, dev)
    kBT = torch.tensor([1.0, 1.2], device=dev)
    with torch.cuda.device(1):
        fn = ck.build_cell_fn_parts(f_local, None, clamp_rho=1e-3, backend=backend)
        ref = fn(rho, kBT, kBT)[0].clone()
    with torch.cuda.device(0):
        got = fn(rho, kBT, kBT)[0]
        torch.cuda.synchronize(dev)
    assert torch.equal(got, ref)
    _close(got, _module_reference(f_local, None, rho, kBT, kBT, 1e-3)[0])


# ---- GPU: one kBT per cell ---------------------------------------------------------------------------

#: The forms whose slots depend on kBT in every way: coefficients (``kBT g``, ``T ln T``, ``T^2``), a net
#: input (the joint form's ``kBT / kBT_ref``), all of them at once, and the six-species ``h - kBT s``.
CELL_KBT_FORMS = ("split mlp gauge/mlp TlnT T2 ortho tanh", "joint depth 3 silu scaled lattice",
                  "joint with T ln T and T^2 heads", "six species h - kBT s, one layer",
                  "six species h - kBT s, two layers")


def _cell_kbt(ncell: int, mean: float, seed: int, dev) -> torch.Tensor:
    """One kBT per cell, uniform within +-30% of ``mean``."""
    gen = torch.Generator().manual_seed(seed)
    return (mean * (1.0 + 0.3 * (2.0 * torch.rand(ncell, generator=gen) - 1.0))).to(dev)


@pytest.mark.parametrize("backend", ["thread", "tiled"])
@pytest.mark.parametrize("name", CELL_KBT_FORMS)
def test_cell_kbt_gives_mu_at_each_cells_own_kbt(name, backend):
    """``cell_kbt`` of +-30% around its mean, shared by two rows: ``mu`` is the structure's (float64) and
    the module's at each cell's own kBT; ``M`` is still at each row's ``T``, bit for bit the per-row call's."""
    dev = _gpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    f_local = _randomize(_local(name), 7).to(dev).eval()
    n = f_local.n_species
    mob = next((m for m in _mobilities() if m.n_species == n), None)
    mob = None if mob is None else _randomize(mob, 5).to(dev).eval()
    fn = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend=backend)
    B, grid, P = 2, (5, 6, 7), 210
    rho = _field(n, B, grid, 3, dev, lattice=getattr(f_local, "ideal_form", "gas") == "lattice")
    T = torch.tensor([1.05, 1.45], device=dev)
    kbt = _cell_kbt(P, 1.25, 4, dev)
    mu, M = fn(rho, T.clone(), T, cell_kbt=kbt)
    rf = rho.reshape(B, n, P).permute(0, 2, 1).reshape(-1, n).double().clamp(min=1e-3)
    want = ck.reference_mu(fn.local, rf, kbt.double().repeat(B))
    _close(mu, want.view(B, P, n).permute(0, 2, 1).reshape(rho.shape))
    mu_ref, M_ref = _module_reference(f_local, mob, rho, T, T, 1e-3, cell_kbt=kbt)
    _close(mu, mu_ref)
    mu_row, M_row = fn(rho, T.clone(), T)
    assert not torch.equal(mu, mu_row)
    assert (M is None) == (mob is None)
    if mob is not None:
        assert torch.equal(M, M_row)
        _close(M, M_ref)


@pytest.mark.parametrize("backend,group,matmul", [("thread", 1, "ieee"), ("thread", 2, "ieee"),
                                                  ("tiled", None, "ieee"), ("tiled", None, "tf32x3"),
                                                  ("tiled", None, "fp16")])
def test_cell_kbt_equal_to_the_row_value_is_bitwise_the_row_call(backend, group, matmul):
    """The per-cell slots are the per-row slots' arithmetic: every cell at the row's kBT gives its bits,
    in each matrix-product mode."""
    dev = _gpu()
    for name in ("joint with T ln T and T^2 heads", "split mlp gauge/mlp TlnT T2 ortho tanh",
                 "six species h - kBT s, two layers"):
        f_local = _randomize(_local(name), 2).to(dev).eval()
        n = f_local.n_species
        fn = ck.build_cell_fn_parts(f_local, None, clamp_rho=1e-3, backend=backend, group=group,
                                    matmul=matmul)
        rho = _field(n, 1, (9, 11), 5, dev)
        kBT = torch.tensor([1.3], device=dev)
        want, _ = fn(rho, kBT, kBT)
        got, _ = fn(rho, kBT, kBT, cell_kbt=kBT.expand(99).contiguous())
        assert torch.equal(got, want)


@pytest.mark.parametrize("backend,group", [("thread", 1), ("thread", 2), ("tiled", None)])
def test_rows_share_the_cell_slots_and_read_nothing_past_them(backend, group, monkeypatch):
    """Three rows read one ``(ncell, NROW_MU)`` slot array at their cell index: with NaN right after the
    slots, every row is finite and bit for bit its own one-row call (300 cells fill no block exactly), and
    ``M`` reads each row's own slots."""
    dev = _gpu()
    f_local = _randomize(_local("joint with T ln T and T^2 heads"), 3).to(dev).eval()
    mob = _randomize(_mobilities()[3], 2).to(dev).eval()                  # Arrhenius: per-row slots
    fn = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend=backend, group=group)
    B, ncell = 3, 300
    rho = _field(2, B, (ncell,), 6, dev)
    T = torch.tensor([1.0, 1.2, 1.4], device=dev)
    kbt = _cell_kbt(ncell, 1.2, 7, dev)
    built = fn._cell_rows

    def followed_by_nan(cell_kbt, n_cells):
        slots = built(cell_kbt, n_cells)
        buf = torch.full((B * n_cells + 64, slots.shape[1]), float("nan"), device=dev)
        buf[:n_cells] = slots
        return buf[:n_cells]

    monkeypatch.setattr(fn, "_cell_rows", followed_by_nan)
    mu, M = fn(rho, T, T, cell_kbt=kbt)
    assert torch.isfinite(mu).all() and torch.isfinite(M).all()
    for b in range(B):
        mu_b, M_b = fn(rho[b:b + 1].contiguous(), T[b:b + 1], T[b:b + 1], cell_kbt=kbt)
        assert torch.equal(mu[b], mu_b[0]) and torch.equal(M[b], M_b[0])


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_slots_built_once_are_the_cell_kbt_call_bit_for_bit(backend):
    """``cell_slots(cell_kbt)`` handed to the calls in place of ``cell_kbt``: the same ``mu`` and ``M``, bit for
    bit, on the whole grid and on a run of cells (the run's rows of the slots), at every call."""
    dev = _gpu()
    f_local = _randomize(_local("joint with T ln T and T^2 heads"), 5).to(dev).eval()
    mob = _randomize(_mobilities()[3], 2).to(dev).eval()
    fn = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend=backend)
    B, grid, P = 2, (6, 5, 7), 210
    rho = _field(2, B, grid, 4, dev)
    T = torch.tensor([1.1, 1.35], device=dev)
    kbt = _cell_kbt(P, 1.2, 6, dev)
    slots = fn.cell_slots(kbt)
    assert tuple(slots.shape) == (P, fn.local.n_row)
    want = fn(rho, T, T, cell_kbt=kbt)
    for _ in range(2):
        got = fn(rho, T, T, cell_slots=slots)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    part = rho[:, :, 2:4].contiguous()
    r0, r1 = 2 * 35, 4 * 35
    want = fn(part, T, T, cell_kbt=kbt[r0:r1])
    got = fn(part, T, T, cell_slots=slots[r0:r1])
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_bad_cell_slots_are_refused(backend):
    dev = _gpu()
    f_local = _randomize(_local("joint with T ln T and T^2 heads"), 5).to(dev).eval()
    fn = ck.build_cell_fn_parts(f_local, None, clamp_rho=1e-3, backend=backend)
    rho = _field(2, 2, (4, 4), 0, dev)
    kBT = torch.tensor([1.0, 1.2], device=dev)
    kbt = torch.full((16,), 1.1, device=dev)
    slots = fn.cell_slots(kbt)
    fn(rho, kBT, kBT, cell_slots=slots)
    with pytest.raises(ValueError):
        fn(rho, kBT, kBT, cell_kbt=kbt, cell_slots=slots)
    for bad in (slots[:15], slots[:, :1].contiguous(), slots.t(), slots.double(), slots.cpu(), [1.1] * 16):
        with pytest.raises((ValueError, TypeError)):
            fn(rho, kBT, kBT, cell_slots=bad)
    for bad in (kbt.view(4, 4), kbt.double(), [1.1] * 16):
        with pytest.raises((ValueError, TypeError)):
            fn.cell_slots(bad)


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_bad_cell_kbt_is_refused(backend):
    dev = _gpu()
    f_local = _randomize(FLocal(2, [0.3, 0.3], 1.0, 8, 8, ideal_form="gas"), 1).to(dev).eval()
    fn = ck.build_cell_fn_parts(f_local, None, clamp_rho=1e-3, backend=backend)
    rho = _field(2, 2, (4, 4), 0, dev)
    kBT = torch.tensor([1.0, 1.2], device=dev)
    kbt = torch.full((16,), 1.1, device=dev)
    fn(rho, kBT, kBT, cell_kbt=kbt)
    for bad in (kbt[:15], kbt.view(4, 4), kbt.repeat(2), kbt.double(), kbt.cpu(), [1.1] * 16):
        with pytest.raises((ValueError, TypeError)):
            fn(rho, kBT, kBT, cell_kbt=bad)


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_a_cell_kbt_call_in_a_cuda_graph_reads_cell_kbt_at_each_replay(backend):
    """The slots are built from ``cell_kbt`` inside the call, so a captured call reads its values at each
    replay: a change in place between replays is seen."""
    dev = _gpu()
    f_local = _randomize(_local("joint with T ln T and T^2 heads"), 4).to(dev).eval()
    mob = _randomize(_mobilities()[3], 2).to(dev).eval()
    fn = ck.build_cell_fn_parts(f_local, mob, clamp_rho=1e-3, backend=backend)
    rho = _field(2, 2, (8, 8), 8, dev)
    T = torch.tensor([1.1, 1.3], device=dev)
    kbt = _cell_kbt(64, 1.2, 9, dev)
    out = (torch.empty_like(rho), torch.empty(2, 2, 2, 8, 8, device=dev))
    side = torch.cuda.Stream(dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        fn(rho, T, T, out=out, cell_kbt=kbt)                 # compiles before the capture
    torch.cuda.current_stream(dev).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(rho, T, T, out=out, cell_kbt=kbt)
    kbt.mul_(1.1)
    graph.replay()
    torch.cuda.synchronize(dev)
    mu, M = fn(rho, T, T, cell_kbt=kbt)
    assert torch.equal(out[0], mu) and torch.equal(out[1], M)


@pytest.mark.parametrize("backend", ["thread", "tiled"])
def test_refresh_reads_new_weights_without_recompiling(backend, monkeypatch):
    from aipf.rollout import _cell_triton, _nvrtc
    dev = _gpu()
    fl = _randomize(FLocal(2, [0.3, 0.3], 1.3, 8, 8, ideal_form="gas", u_form="mlp", g_exc_form="mlp",
                           enable_TlnT=True, h_g_hat=6), 1).to(dev).eval()
    mob = _randomize(_mobilities()[3], 2).to(dev).eval()                  # Arrhenius energies
    fn = ck.build_cell_fn_parts(fl, mob, clamp_rho=1e-3, backend=backend)
    rho = _field(2, 2, (64,), 0, dev)
    T = torch.tensor([1.1, 1.5], device=dev)
    mu0, M0 = fn(rho, T, T)
    module = getattr(fn, "_module", None) or getattr(fn, "_mod", None)
    _randomize(fl, 2)
    with torch.no_grad():
        mob._activation_energy_raw.add_(0.5)
        fl.kBT_ref.mul_(1.1)
    # nothing the kernel uses is read live: until refresh the old values hold
    mu_stale, M_stale = fn(rho, T, T)
    assert torch.equal(mu_stale, mu0) and torch.equal(M_stale, M0)

    def no_compile(*a, **k):
        raise AssertionError("refresh compiled")
    monkeypatch.setattr(_nvrtc, "compile_image", no_compile)
    monkeypatch.setattr(_cell_triton, "_load", no_compile)
    fn.refresh()
    assert (getattr(fn, "_module", None) or getattr(fn, "_mod", None)) is module
    mu1, M1 = fn(rho, T, T)
    assert not torch.equal(mu0, mu1) and not torch.equal(M0, M1)
    mu_ref, M_ref = _module_reference(fl, mob, rho, T, T, 1e-3)
    _close(mu1, mu_ref)
    _close(M1, M_ref)

"""The slab decomposition on GPUs: the CUDA noise replica against ``torch.randn``, and two NCCL processes (one
GPU each) against the one-process code. Each test skips, naming what is missing, without a GPU (or a second
GPU, or Triton)."""
import math

import pytest
import torch

import dist_checks

pytestmark = pytest.mark.env

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")


def _replica():
    pytest.importorskip("triton", reason="the slab noise replica needs Triton")
    from aipf.rollout._multigpu import distributed_noise
    return distributed_noise


@cuda
@pytest.mark.parametrize("shape", [(1, 2, 3, 5, 7, 11), (1, 6, 2, 100, 100), (1, 2, 3, 64, 64, 64)])
@pytest.mark.parametrize("seed", [0, 12345, 2**63 + 977, 2**64 - 1])
def test_the_replica_is_torch_randn_bit_for_bit(shape, seed):
    nm = _replica()
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    s, off = nm._generator_offset(g)
    rep = nm.CudaNormalReplica(shape, s, off, dev)
    n = math.prod(shape)
    for _ in range(3):
        ref = torch.randn(shape, generator=g, device=dev).view(-1)
        launches = rep.advance()
        assert torch.equal(rep.fill(launches, 0, torch.empty(n, device=dev)), ref)
        for begin, count in ((n // 3, n // 4), (n - 7, 7), (1, n // 2)):
            got = rep.fill(launches, begin, torch.empty(count, device=dev))
            assert torch.equal(got, ref[begin:begin + count])
    assert nm._generator_offset(g) == (s, rep.offset)


@cuda
def test_a_draw_launched_in_halves_is_torch_randn_bit_for_bit():
    nm = _replica()
    shape = (1, 2, 3, 448, 448, 448)                       # above 2**29 elements: torch launches it in halves
    n = math.prod(shape)
    if torch.cuda.get_device_properties(0).total_memory < 3 * 4 * n:
        pytest.skip("needs room for two draws of 5.4e8 float32 numbers")
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(77)
    s, off = nm._generator_offset(g)
    rep = nm.CudaNormalReplica(shape, s, off, dev)
    assert len(rep.leaves) == 2
    ref = torch.randn(shape, generator=g, device=dev).view(-1)
    got = rep.fill(rep.advance(), 0, torch.empty(n, device=dev))
    assert torch.equal(got, ref)
    assert nm._generator_offset(g) == (s, rep.offset)
    del ref, got
    ref = torch.randn(shape, generator=g, device=dev).view(-1)
    launches = rep.advance()
    mid = n // 2 - 1000
    assert torch.equal(rep.fill(launches, mid, torch.empty(5000, device=dev)), ref[mid:mid + 5000])


@cuda
def test_cell_batches_give_the_whole_batched_call_bit_for_bit(monkeypatch):
    """cuSOLVER's batched eigvalsh refuses more than about a million 2x2 matrices; in batches it runs, and gives
    the numbers the whole call gives where that call runs."""
    from aipf.rollout._multigpu import distributed_physics as dp
    monkeypatch.setattr(dp, "LINALG_BATCH", 1 << 17)
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn((1 << 20, 2, 2), generator=g, device="cuda")
    cells = a @ a.transpose(-1, -2) + 0.1 * torch.eye(2, device="cuda")
    for fn in (torch.linalg.eigvalsh, torch.linalg.cholesky):
        assert torch.equal(dp.in_cell_batches(fn, cells), fn(cells))


@cuda
def test_noise_slabs_on_a_gpu_are_the_whole_draw(tmp_path):
    _replica()
    res = dist_checks.spawn(2, str(tmp_path), names={"noise_cuda"})
    r = res["noise_cuda"]
    assert "error" not in r, r.get("error")
    assert dist_checks.noise_failures(r, "slab") == []


@two_gpus
def test_two_gpus_match_the_one_process_code(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), backend="nccl",
                            names={"transforms", "noise", "rollout_3d", "rollout_2d", "rows", "options",
                                   "failures", "arguments"})
    for name, r in res.items():
        assert "error" not in r, f"{name}: {r.get('error')}"
    assert dist_checks.transform_failures(res["transforms"], "cuda") == []
    assert dist_checks.noise_failures(res["noise"], "slab") == []
    for name in ("rollout_3d", "rollout_2d"):
        assert dist_checks.rollout_failures(res[name], "cuda") == []
    options = dict(res["options"])
    assert options.pop("local_frames_and_grid_input_bitwise") is True
    assert dist_checks.rollout_failures(options, "cuda") == []
    assert all(res["rows"]["bitwise"])
    assert dist_checks.failure_failures(res["failures"]) == []
    assert dist_checks.argument_failures(res["arguments"]) == []

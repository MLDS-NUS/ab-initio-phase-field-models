"""SpeedUpSPDE: the semi-implicit scheme of :func:`aipf.rollout.imex.rollout_imex` for a batch of independent
boxes, with a step that never waits on the host, so that it can be captured in a CUDA graph and replayed.

The scheme is ``rollout_imex``'s, knob for knob: the frozen operator ``A = I + dt k^2 M_s H(k)``, ``m_stab``
(``"mean"``, ``"max"``, ``"bound"`` with ``bound_margin``, or the model's ``stabilizer_mobility``),
``refresh_every``, the conserved noise with its filter and its ``noise_eval`` predictor, the Hermitian
projection, the state projection (``state_proj``, ``state_clamp``, ``domain``, ``mass_restore``), the
``clamp_rho`` guard and the external fields ``v_ext`` and ``kbt_field`` (below); float32 and float64; three and two
dimensions (``depth``). What changes is only how a step is executed:

* **Rows.** ``B`` boxes on one grid and one model advance together. Each row has its own box, temperature,
  step and noise generator, and its own frozen operators, built by ``rollout_imex``'s own setup code on that
  row alone. Row ``b`` is the rollout ``rollout_imex`` gives for that row with the same generator: bit for
  bit for a batch of one where the same kernels run, at round-off for several rows (the per-cell networks
  and the transforms then see a larger batch).
* **No host syncs in the step.** The checks ``rollout_imex`` makes with a host sync (a non-finite mobility,
  ``"bound"``'s finiteness checks, a failed Cholesky factor of the noise, a singular operator) are kept on
  the device and raised at the next saved frame with ``rollout_imex``'s message, naming the row and step.
  The projection's early exit is a per-row mask: a row that is admissible keeps its state bit for bit.
* **The projection's exit.** A step ends after the state projection's first admissibility test, and the host
  reads one flag, whether a row failed that test (one small copy and one wait per step), before it runs the rest
  of the projection (with a graph, a graph of its own), only where a row failed it. As an admissible row keeps its
  state in every pass, skipping the rest changes no bit, and where a row failed the same operations run: the frames
  are those of a step that runs every pass, bit for bit. Where no row fails (every cell inside the trust domain or
  above the floor) the step saves the rest of the projection; where one fails in every step it costs the wait (on
  an H200, 0.8-4.6% of a step for H/He at 24^3 with 1 to 36 rows from a state that leaves the domain in every step).
  ``info["projection_exit"]`` is ``True`` (``None`` without a projection, the floor at ``state_clamp <= 0``) and
  ``info["projection_steps"]`` the number of steps in which a row failed the first test.
* **The bound refresh on the device.** ``m_stab="bound"`` with ``refresh_every`` recomputes, every refresh
  and per row, the largest generalised eigenvalue of every cell's mobility against ``M(rho_bar)``. The
  ``"batched"`` path (``bound_eig``) does this for all rows at once with a Jacobi eigenvalue solve in
  float64 on the GPU (``eig_method``, :func:`largest_eigenvalue`; ``torch.linalg.eigvalsh`` on the CPU), and
  rebuilds the operators batched; its ``M_s`` agrees with ``rollout_imex``'s at round-off (exactly where
  ``r <= 1``). ``"exact"`` calls ``rollout_imex``'s own function per row (with its host syncs) between graph
  replays, and so do the refreshes of ``"mean"`` (which rebuild the local Hessian where the ``k = 0`` mode
  moved, as ``rollout_imex`` does), ``"max"`` and the hook; failures flagged before such a refresh are raised
  first. Batched small-matrix factorisations over every cell run in batches of :data:`CELL_CHUNK`.
* **The stabiliser's options and a row that fails.** ``stabiliser_hessian``, ``bound_present`` (one mask, or one per
  row), ``bound_block_factor`` and ``keep_modes`` are ``rollout_imex``'s. The correction of ``H`` belongs to the setup
  (and to a refresh that rebuilds ``H``); the ratios of the masks are found at every refresh, by the solver of
  ``bound_eig``. With ``on_failure="stop_row"`` a row that fails one of the checks above, or whose state after a step is
  not finite, stops alone: a mask on the device takes it out of the later steps, its frames are NaN from there
  on, and ``info["failures"]`` has the step, the kind and the message. The checks add no host sync to the step.
* **The per-cell matrix products.** The fused path's flux ``M grad(mu)`` and noise field ``amp L w``
  (``L L^T = M + 1e-12 I``) run by :mod:`aipf.rollout.cell_matrix`: on CUDA its generated kernels (one thread per
  cell, the factor in registers, both from one read of ``M``, written into the buffer the transform takes), for
  float32 and float64 up to :data:`~aipf.rollout.cell_matrix.MATRIX_KERNEL_MAX_N` species, chosen by
  :func:`~aipf.rollout.cell_matrix.matrix_ops_rule` from the species, axes, dtype and device alone; elsewhere,
  and always on ``rhs="model"``, the batched ``cholesky_ex`` and ``einsum`` products. The two agree at round-off;
  a failed factor is reported as above, at the same cell. ``info["matrix_ops"]`` (``"kernel"`` or ``"torch"``)
  and ``info["matrix_ops_why"]`` record the choice. A ``kbt_field``'s per-cell factor of the noise draw is
  applied in these products, not as a product of its own.
* **The per-mode products.** On the fused path, the gradient stage in Fourier space (``W h`` and ``i k``) and the
  update ``A_inv (h + dt F + MH h + dt n)`` from the forward transforms of the flux and the noise field (the
  divergences, the noise filter and the ``k = 0`` rule included) run by :mod:`aipf.rollout.mode_update`: on CUDA
  one generated kernel per mode for each, for float32 and float64 up to
  :data:`~aipf.rollout.mode_update.MODE_KERNEL_MAX_N` species, chosen by
  :func:`~aipf.rollout.mode_update.mode_ops_rule` from the species, axes, dtype and device alone, with the
  operators ``A_inv`` and ``MH`` (and ``W``) stored real, half the memory, as their imaginary parts are zero;
  elsewhere, and always on ``rhs="model"``, the torch expressions, bit for bit the step's former ones. The two
  agree at round-off. ``info["mode_ops"]`` and ``info["mode_ops_why"]`` record the choice.
* **The right-hand side.** ``rhs="model"`` calls the model's ``forward`` on the batch. ``rhs="fused"``
  evaluates ``div(M grad(mu_loc + W * rho))`` itself: ``mu_loc`` and ``M`` once per step from one per-cell
  function, ``W(k)`` frozen per row, the FFTs batched over directions and fields, ``M`` reused for the
  noise and the bound. It is for models whose forward is exactly that (:class:`NonlocalKernel`, chosen by
  ``"auto"`` where ``forward``, ``mobility`` and the chemical potential are the class's own, neither overridden
  in a subclass nor replaced on the instance, and no forward hook is registered: :func:`fused_form_refusal`);
  a forced ``"fused"`` is checked against the forward on the initial state. The spectral part
  is :class:`FusedDrift`, which needs only ``rfft`` / ``irfft`` from its operator set.
* **Graphs.** ``graph="auto"`` captures one CUDA graph per kind of step (with and without a batched
  refresh; with the projection's exit two, the step and the rest of the projection) on a CUDA device and replays
  it; a capture that fails is reported in :attr:`SpeedUpSPDE.info`
  and the same step runs uncaptured. A step that waits on the host (a model function that reads a tensor
  back) cannot be captured; the last warm-up step of each kind before the capture runs with ``torch``'s sync
  debug mode set to ``"error"`` (and put back after), so that most such steps are found there, before a failed
  capture could leave the generators and the memory pool in capture mode (``graph=True`` then raises). The
  sync debug mode does not flag every wait (an explicit ``torch.cuda.synchronize()``, for one, passes it); such
  a step is found only when the capture itself fails, so run a model that makes one with ``graph=False``.
  ``info["loop_seconds"]`` is the wall time of the stepping loop (setup and capture excluded; for a box split
  over GPUs or chunked, rank 0's slab loop, which has no warm-up step and so includes the first step's one-time
  costs; for a batch split by rows, the slowest rank's). A run makes the
  state's device the current one, so that streams, capture, the default generator and the Triton kernel act
  on it.
* **Several GPUs.** ``n_gpus`` (default 1: one GPU, exactly the run above). With ``n_gpus > 1`` one box is
  split into slabs, one per GPU, with the same fused step, transforms over the whole box and the noise each
  slab would draw on one GPU, so the result is the one-GPU run's up to round-off; a batch of boxes is spread
  over the GPUs as blocks of rows instead, each block's rows what one GPU gives for that block (at round-off: a
  worker process is fresh, and on CUDA the engine's last bits can depend on what ran before in a process).
  The call starts one worker process per GPU of this node and returns the frames as above; inside a
  ``torchrun`` launch it uses that launch's processes (``n_gpus`` must be their number) and rank 0 returns
  the frames, the others ``None``. The model is sent to the workers with :func:`torch.save`, so it must
  pickle (a class importable by module path). A split box refuses ``rhs="model"``, ``graph=True`` and the
  batched bound refresh. With ``graph="auto"`` an unchunked split box captures each GPU's step up to the state
  projection in a CUDA graph at its second step (the first runs as it is) and replays it for that step and the
  later ones (the projection decides on the host and runs outside the graph); the frames are bit for bit those
  without the graph. ``info["graph"]`` says whether it did and ``info["graph_error"]`` why not.
* **Chunks.** ``cell_chunk="auto"`` (the default) leaves a box whole where it fits in the GPU's memory and otherwise
  evaluates its per-cell functions in chunks of whole ``x`` planes, which lets larger grids run (on one GPU through the
  slab loop in this process). The choice is :func:`auto_cell_chunk`'s: an estimate of the unchunked run's peak memory
  from the grid, the batch, the species and the model's structure, against :data:`AUTO_CHUNK_MEMORY_SHARE` of the GPU's
  total memory (never what is free at the time), so the same call chunks the same way on the same kind of GPU. An int
  sets the chunk (the largest number of cells per evaluation, rounded down to whole ``x`` planes and at least one
  plane), ``None`` never chunks; a batch of several boxes is never chunked. Chunks of 2^20 cells changed no bit of the
  per-cell evaluation (measured on an H200: two published models, the cell kernels and the models' own functions, one
  GPU and two, five steps), nor did single planes with the cell kernels (one of the two models); with the models' own
  functions single planes of 256 cells changed the last bits (the networks' matrix products then see fewer rows), as any
  chunk can on the CPU. A chunked box also transforms the step's flux and noise one channel at a time, which bounds its
  peak memory and on some grids changes the last bits (the transform's rounding can depend on how many channels it takes
  together). On one GPU, though, a chunked box runs the slab loop instead of the engine, which agrees with the engine at
  float32 round-off (the published H/He model at 480^3 cells with both fields, chunks of 2^20 cells, five steps: within
  1.4e-7 of the largest Fourier mode, the ``k = 0`` mode bit for bit). ``info["cell_chunk"]`` is the chunk used and
  ``info["cell_chunk_why"]`` why, with the estimate (``memory_estimate``) and the GPU's ``memory_total``. A box that
  ``"auto"`` would chunk but whose options the slab loop does not run (``rhs="model"``, ``graph=True``,
  ``cell_fn="compile"``, one of :data:`ONE_GPU_OPTIONS`, ``bound_eig="batched"`` or an ``eig_method`` other than
  ``"auto"`` whatever ``m_stab`` is, or a model whose drift the fused right-hand side is not) raises
  :class:`torch.cuda.OutOfMemoryError` before anything runs, naming ``cell_chunk``: change the option, or give
  ``cell_chunk=None`` to run the box whole anyway.

The per-cell function of the fused path is a hook, ``cell_fn(rho, kBT, T) -> (mu_loc, M_or_None)``: ``rho``
``(B, n, *grid)`` real, channel second, contiguous; ``kBT`` and ``T`` ``(B,)``; ``mu_loc`` what
``model.f_local.mu_pointwise`` gives under the ``clamp_rho`` guard, ``(B, n, *grid)``; ``M`` what
``model.mobility(rho, T)`` gives under that guard, ``(B, n, n, *grid)``, or ``None`` (the engine then calls
the guarded ``model.mobility``). Both choices below compute the same scheme; they differ only at round-off
(the kernel's sums run in another order) and in speed. With a ``kbt_field`` either is called with one more
keyword, ``cell_kbt`` ``(ncell,)``, the field's ``kBT`` per cell of the grid shared by every row, which
``mu_loc`` reads in place of each row's ``kBT`` (:func:`model_cell_fn`; the kernel then builds the slots its
``mu_loc`` reads, ``kBT`` and what the model derives from it, per cell, while ``M`` keeps its per-row slots at
the ``T`` the engine hands it, which with a ``kbt_field`` is the field's mean ``kBT / kB`` for every row); a
hook is never handed it.

``cell_fn="auto"`` takes ``aipf.rollout.cell_kernels.build_cell_fn(model, clamp_rho=...)`` for a float32 state
on CUDA when the model's structure has a kernel, its per-cell work (:func:`cell_work`: the multiply-adds of
the local nets forward and back plus the mobility net) is at most :data:`CELL_KERNEL_MAX_WORK`, NVRTC is
available, and the kernel compiles and passes the check below; otherwise the model's own functions. A small
net runs faster in the kernel (one thread per cell, everything in registers); a large one runs faster as the
model's matrix products over all cells. The threshold was measured on an H200 over synthetic and published
models of 1-6 species; on another GPU the crossover may move. The rule reads only the model's structure, the
dtype and the device type, never a timing, so a run's bits depend on its inputs alone. ``cell_fn="kernel"``
forces the kernel (and raises where it cannot be built), ``cell_fn="model"`` the model's functions.
``info["cell_fn"]`` names the function used, ``info["cell_work"]`` and ``info["cell_work_max"]`` what the rule
read, and ``info["cell_fn_auto"]`` why ``"auto"`` did not take the kernel (no kernel for this model, work above
the threshold, NVRTC unavailable, a failed compile, the check).

The check runs the fused right-hand side with the chosen function once on the initial state against the
model's forward, to 1e-4 of the largest drift in float32 (1e-10 in float64). It is a sanity check that
catches a wrong function, not a proof that the scheme is unchanged: a relative change of a few 1e-5 in
``mu`` passes it, and it does not reach the ``clamp_rho`` branch where the initial density lies above the
floor. That the kernel computes the model's functions rests on the cell kernels' own unit tests. Above
:data:`SETUP_CHECK_MAX_CELLS` cells (rows times the cells of a box) the check is bounded in memory, as the
model's forward on the whole batch can take more than the steps do: the chosen function's ``mu_loc`` and ``M``
against the model's own ``f_local.mu_pointwise`` and ``mobility`` on every cell of the initial state, in runs of
whole ``x`` planes of at most that many cells, each run handed its cells of the fields, to the same relative
tolerance per output (skipped for the model's own functions, which it would compare with themselves); then the
fused right-hand side against the forward on a crop of the initial state, its first :data:`SETUP_CHECK_CROP`
cells along each axis (the whole axis where it is shorter) at the same spacing, every row, with the crop of each
field. ``info["setup_check"]`` is ``"whole"`` or ``"cells+crop"`` (``None`` on the model's right-hand side,
which has no check).

``precision`` sets the arithmetic of the per-cell matrix products (:data:`PRECISION_MODES`). The default
``"fp32"`` is IEEE multiply-add at the run's dtype and leaves everything above unchanged. The dtype is not an
option: it follows the inputs, as in ``rollout_imex`` (a float64 run is a float64 model and state, as
:func:`aipf.solve.precision.cast_pair` makes them). ``"tf32x3"`` and ``"fp16"`` are an opt-in for
tensor-core products in the cell kernel:

- ``"tf32x3"`` (three TF32 products per float32 product) differs from float32 at round-off level.
- ``"fp16"`` (half-precision operands, float32 sums) is for stochastic ensemble runs only, where results are
  compared as ensemble statistics, and is refused for a run without noise. Wherever single trajectories
  matter it moves the trajectory by tens of percent of the fluctuation amplitude and can change the
  morphology of spinodal decomposition.

Either mode is faster only where the per-cell networks (the local free energy and mobility nets) take most
of the step; where the step is dominated by the Fourier transforms and the rest, they bring no gain. Plain TF32
products are not offered: for some models they shift ensemble statistics by more than a tenth of the spread
between noise seeds. Both modes need the fused path and the kernel (``cell_fn`` ``"auto"`` or ``"kernel"``,
a float32 state on CUDA). On the initial state the model's own functions pass the drift check above, and the
kernel's ``mu_loc`` and ``M`` must agree with theirs within :data:`PRECISION_CHECK_RTOL` of that mode
(relative to the largest value), compared on the whole initial state, or above :data:`SETUP_CHECK_MAX_CELLS`
on the drift check's crop. ``info["precision"]`` records the mode, ``info["dtype"]`` the run's dtype
(``"fp32"`` or ``"fp64"``), ``info["cell_fn_check"]`` that agreement.

Whatever ``precision``, TF32 is off for the run: the products left to cuBLAS and cuDNN (the model's networks
on its own path, the mobility and noise contractions, the solve with the frozen operator) run in IEEE
arithmetic at the run's dtype. A run sets each of torch's TF32 settings (``torch.backends.fp32_precision`` and
its children) to ``"ieee"``, or with a torch older than 2.9, which has none, the float32 matrix-product precision
to ``"highest"`` and ``torch.backends.cudnn.allow_tf32`` to ``False``, and puts them back as they were when it
returns or raises, so the caller's TF32 flags change no bit of the result; ``info["tf32_caller"]`` records them
(``"matmul"`` and ``"cudnn"``, TF32 in CUDA matrix products and in cuDNN, and with the newer settings
``"fp32_precision"``, each of them as the caller left it) (:func:`tf32_off`).

``v_ext`` and ``kbt_field`` are ``rollout_imex``'s static potential ``(n, *grid)`` and per-cell ``kBT``
``(*grid)``, one field for every row of a batch, checked with ``rollout_imex``'s messages before anything runs.
As there, the pointwise ``mu`` reads ``kbt_field`` in place of ``kB T`` and adds ``v_ext``
(:func:`aipf.rollout.imex.pointwise_fields`); the frozen operator, the mobilities and the local Hessian are taken
at the field's mean ``kBT`` (summed in float64), one value for every row; and each raw noise draw is scaled per
cell by ``sqrt(kbt_field / (kB T))`` with the row's own ``T``, which is the only place a row's ``T`` enters, so
row ``b`` is ``rollout_imex`` at ``T_b`` with the same fields. Both right-hand sides read them.
``rhs="model"`` installs :func:`~aipf.rollout.imex.pointwise_fields` around the model once per run, tiled over
the rows. The fused path patches nothing: its per-cell function, the model's or the cell kernel, is handed the
per-cell ``kBT`` (``cell_kbt``) and ``v_ext`` is added to its ``mu_loc`` out of place, the same separately
rounded add; only the forward of the initial check runs under ``pointwise_fields``. ``cell_fn="auto"`` reads
the model's structure only, so it chooses as without the fields, and ``precision``'s kernels take them too
(their comparison with the model's functions is made at the per-cell ``kBT``). A per-cell hook (a callable
``cell_fn``, or ``"compile"``) is handed one ``kBT`` per row and refuses both fields. ``info["fields"]`` names
the fields given. With ``n_gpus > 1`` the fields are checked in the calling process, before any worker starts,
and kept whole on the CPU: a box split into slabs hands each slab's per-cell function its cells of the fields in
the same way and scales its slab of the noise draw, and each GPU moves only its slab to its memory, so the
field's mean ``kBT`` is there the sum of every slab's float64 sum, which agrees with the one-GPU mean at float64
round-off; a block of rows reads them as one GPU does. A chunked box on one GPU checks them on the state's device
and hands each run of planes its cells of them, in the same way.

Not supported, and refused by name: ``stabiliser_log``."""
from __future__ import annotations

import logging
import math
import numbers
import time
import warnings
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch

from aipf.solve.declare import UNDECLARED
from aipf.solve.noise import build_noise_filter, check_depth
from aipf.solve.precision import working_dtypes
from aipf.solve.projection import STATE_PROJ_ITERS, check_state_projection
from aipf.solve.trust_domain import in_domain, nearest_in_domain
from aipf.spectral import (CHANNEL_LAST, CHANNEL_SECOND, DC, FLUX_EINSUM, MATRIX_LAST,
                           exact_mode_indices, half_spectrum_grid, k_squared, model_ndim)

from . import cell_matrix
from . import imex as _imex
from . import mode_update
from .noise import NOISE_EVAL_FRAC, check_noise_eval

__all__ = ["SpeedUpSPDE", "FusedDrift", "rollout_speedup", "RHS_MODES", "BOUND_EIG_MODES", "CELL_FN_MODES",
           "EIG_METHODS", "ON_FAILURE_MODES", "ONE_GPU_OPTIONS", "CELL_KERNEL_MAX_WORK", "cell_work",
           "largest_eigenvalue", "jacobi_largest", "CELL_CHUNK_MODES",
           "AUTO_CHUNK_MEMORY_SHARE", "CHUNKED_WARN_SHARE", "AUTO_CELL_CHUNK", "RUN_BYTES_PER_CELL", "auto_cell_chunk",
           "PRECISION_MODES", "SETUP_CHECK_MAX_CELLS", "SETUP_CHECK_CROP"]

_LOG = logging.getLogger(__name__)

#: How the drift is evaluated: ``"model"`` (the model's forward on the batch), ``"fused"`` (the restructured
#: ``div(M grad mu)``), ``"auto"`` (``"fused"`` for an unmodified :class:`NonlocalKernel`, else ``"model"``).
RHS_MODES = ("auto", "model", "fused")

#: How a ``"bound"`` refresh finds the cells' largest generalised eigenvalue (``"auto"``: ``"batched"``).
BOUND_EIG_MODES = ("auto", "batched", "exact")

#: What a failed row does: ``"raise"`` (an error for the whole batch) or ``"stop_row"`` (that row stops alone).
ON_FAILURE_MODES = ("raise", "stop_row")

#: How the batched ``"bound"`` refresh solves the cells' eigenvalue problems (:func:`largest_eigenvalue`).
EIG_METHODS = ("auto", "kernel", "torch", "eigvalsh")

#: The fused path's per-cell function: ``"auto"`` (the cell kernel for a float32 state on CUDA where the model
#: has one and its per-cell work is at most :data:`CELL_KERNEL_MAX_WORK`, else ``"model"``), ``"kernel"``
#: (``build_cell_fn``, raising where it cannot be built), ``"model"`` (the model's own functions),
#: ``"compile"`` (the same under ``torch.compile``), or a callable.
CELL_FN_MODES = ("auto", "kernel", "model", "compile")

#: ``cell_fn="auto"`` takes the cell kernel only up to this many multiply-adds per cell (:func:`cell_work`);
#: above it the model's own functions, whose network layers run as matrix products over all cells at once,
#: were faster. Measured on an H200 (fp32, 128^3 cells, one box) over 120 synthetic models (2, 3 and 6
#: species; MLP energies of width 8-128 and 1-4 hidden layers; a constant mobility or an MLP mobility of the
#: same shape) and five others (the three published models, two six-species models with ICNN terms), timing the
#: per-cell function alone (``mu_loc`` and, where the kernel computes it, ``M``; median of ten calls): the
#: kernel was faster up to 17,280 multiply-adds per cell and slower from 24,960 on, apart from two models
#: within 3.5% of break-even. Whole steps of one box, every other option at its default, agree: the function
#: this rule takes needed 8-29% less time per step than the other for the published H/He and Fe/B models and
#: the two six-species ones at 128^3, and for H/He (the kernel) and Fe/B (the model's functions) at 384^3 to
#: 512^3; for the synthetic models nearest the threshold it was at most 4.1% slower. On another GPU the
#: crossover may lie elsewhere.
CELL_KERNEL_MAX_WORK = 20_000

#: Arithmetic of the per-cell matrix products: ``"fp32"`` (IEEE at the run's dtype, the default) and the
#: tensor-core opt-ins of the cell kernel ``"tf32x3"`` (round-off level) and ``"fp16"`` (stochastic ensemble
#: runs only; see the module text). The dtype itself follows the inputs.
PRECISION_MODES = ("fp32", "tf32x3", "fp16")

#: Relative agreement a tensor-core kernel's ``mu_loc`` and ``M`` must reach with the model's own
#: functions on the initial state, per mode (largest difference over the largest value).
PRECISION_CHECK_RTOL = {"tf32x3": 1e-4, "fp16": 5e-2}

#: The cell kernel's ``matmul`` for each ``precision``.
_KERNEL_MATMUL = {"fp32": "ieee", "tf32x3": "tf32x3", "fp16": "fp16"}

#: Relative agreement the fused right-hand side must reach with the model's forward on the initial state (one
#: evaluation, relative to the largest drift): a sanity check that catches a wrong per-cell function.
FUSED_CHECK_RTOL = {torch.float32: 1e-4, torch.float64: 1e-10}

#: Above this many cells (rows times the cells of a box) the check of the fused right-hand side is bounded in
#: memory: the per-cell function against the model's own functions on every cell, in runs of whole ``x`` planes
#: of at most this many cells, and the drift against the model's forward on a crop (:data:`SETUP_CHECK_CROP`).
#: At or below it the drift is checked on the whole batch.
SETUP_CHECK_MAX_CELLS = 2 ** 23

#: The crop of the bounded drift check: the first this many cells along each axis (the whole axis where it is
#: shorter), at the box's spacing.
SETUP_CHECK_CROP = 32

#: Test hook: ``True`` or ``False`` forces the state projection's exit on or off where the run has a projection
#: (``None``: on).
_FORCE_PROJECTION_EXIT: Optional[bool] = None

#: Jacobi sweeps of the batched eigenvalue solve, per matrix size (``n = 2`` is exact after one rotation).
_JACOBI_SWEEPS = {1: 0, 2: 1}
_JACOBI_SWEEPS_DEFAULT = 10

#: A Jacobi result is refused when its remaining off-diagonal norm exceeds this times its largest diagonal.
_JACOBI_RES_TOL = 1e-12

#: The device-side checks, in the order ``rollout_imex`` would meet them within a step.
_CHECKS = ("dc_moved", "cells_nonfinite", "ratio_nonfinite", "ms_nonfinite", "eig_unconverged",
           "inv_singular", "chol", "chol_pred")

#: What else stops a row with ``on_failure="stop_row"``: ``M_s`` refused at a refresh on the host, and a step whose
#: result is not finite.
_STOP_CHECKS = ("refused", "state_nonfinite")

#: The options that a box split into slabs (over GPUs or chunked) and a batch spread over GPUs do not take, with the
#: value that is off.
ONE_GPU_OPTIONS = {"stabiliser_hessian": None, "bound_present": None, "bound_block_factor": False, "keep_modes": None,
                   "on_failure": "raise"}


#: The entries of :attr:`SpeedUpSPDE.info` with one value per row (``None``: the option is off).
ROW_INFO = ("n_clipped", "min_eig", "r_present_max", "r_block_max", "failures")


def one_gpu_options_given(knobs: dict) -> List[str]:
    """The names in :data:`ONE_GPU_OPTIONS` that ``knobs`` sets to something else than their default."""
    return [k for k, off in ONE_GPU_OPTIONS.items()
            if isinstance(knobs.get(k, off), torch.Tensor) or knobs.get(k, off) != off]


def noise_factor_message(cell: int, code: int, row: int, step: int, predictor: bool) -> str:
    """The message of a failed Cholesky factor of the noise, ``M + 1e-12 I`` at ``cell`` (C order of the row's whole
    grid) not positive definite (``code``: the order of the leading minor that is not positive), in ``row`` at
    ``step``; ``predictor``: the mobility of the predicted state of a ``noise_eval`` predictor. Worded as
    ``torch.linalg.cholesky`` words it, with the place appended; the engine and a box split into slabs raise it
    alike."""
    return (f"linalg.cholesky: (Batch element {cell}): The factorization could not be completed because the input "
            f"is not positive-definite (the leading minor of order {code} is not positive)."
            + (" (the predictor's mobility)" if predictor else "") + f" [SpeedUpSPDE: row {row}, step {step}]")


# ---------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------

def _per_row(value, B: int, name: str) -> List[float]:
    """``value`` as ``B`` Python floats: a number (a 0-d tensor among them) for every row, or one per row."""
    if isinstance(value, torch.Tensor):
        value = value.detach()
        value = value.item() if value.dim() == 0 else value.reshape(-1).tolist()
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return [float(value)] * B
    out = [float(v) for v in value]
    if len(out) != B:
        raise ValueError(f"{name} has {len(out)} entries for a batch of {B} rows")
    return out


class _HostSyncError(RuntimeError):
    """A step waited on the host, which a CUDA graph cannot capture."""


def _set_sync_debug_mode(mode) -> None:
    """``torch.cuda.set_sync_debug_mode(mode)`` without the warning ``torch`` gives on its first call in a process
    (that the mode is a prototype), which says nothing about the run and, as an error, would leave the mode set."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Synchronization debug mode")
        torch.cuda.set_sync_debug_mode(mode)


@contextmanager
def _host_syncs_raise():
    """``torch``'s CUDA sync debug mode ``"error"`` inside the block (an operation that waits on the host raises
    :class:`_HostSyncError`), put back as it was on exit, also if setting it raised."""
    mode = torch.cuda.get_sync_debug_mode()
    try:
        _set_sync_debug_mode("error")
        try:
            yield
        except RuntimeError as exc:
            if "synchronizing CUDA operation" not in str(exc):
                raise
            raise _HostSyncError(f"a step of this model waits on the host ({exc}), which a CUDA graph cannot "
                                 f"capture") from exc
    finally:
        _set_sync_debug_mode(mode)


#: The settings of torch's newer TF32 interface (``torch.backends.fp32_precision`` and its children, torch 2.9 and
#: later), parents before children: setting a parent can set its children, so they are put back in this order.
_FP32_PRECISION_SETTINGS = ("", "cuda.matmul", "cudnn", "cudnn.conv", "cudnn.rnn", "mkldnn", "mkldnn.matmul",
                            "mkldnn.conv", "mkldnn.rnn")


def _fp32_precision_settings() -> Dict[str, object]:
    """``{name: the object holding its fp32_precision}`` for the settings this torch has."""
    found = {}
    for name in _FP32_PRECISION_SETTINGS:
        obj = torch.backends
        for part in filter(None, name.split(".")):
            obj = getattr(obj, part, None)
        if obj is not None and hasattr(obj, "fp32_precision"):
            found[name or "global"] = obj
    return found


@contextmanager
def tf32_off():
    """TF32 off inside the block, put back as it was on exit, also when the block raises. With torch's newer TF32
    settings (``torch.backends.fp32_precision`` and its children, torch 2.9 and later): every one of them
    ``"ieee"``, each put back by name, parents first (torch refuses reads of its older flags once these are
    set). With an older torch: the float32 matrix-product precision ``"highest"`` (which is
    ``torch.backends.cuda.matmul.allow_tf32 = False``) and ``torch.backends.cudnn.allow_tf32`` ``False``, both put
    back by name (so a caller's ``"medium"`` stays ``"medium"``). Yields the caller's flags, ``{"matmul": TF32 in
    CUDA matrix products, "cudnn": TF32 in cuDNN}`` (``torch.backends.cuda.matmul.allow_tf32`` and
    ``torch.backends.cudnn.allow_tf32``; with the newer settings ``"tf32"`` in
    ``torch.backends.cuda.matmul.fp32_precision`` and in ``torch.backends.cudnn.conv`` or ``rnn``'s), and with
    the newer settings also ``"fp32_precision"``, each of them as the caller left it."""
    settings = _fp32_precision_settings()
    if not settings:
        matmul_precision = torch.get_float32_matmul_precision()
        caller = {"matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                  "cudnn": bool(torch.backends.cudnn.allow_tf32)}
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        try:
            yield caller
        finally:
            torch.set_float32_matmul_precision(matmul_precision)
            torch.backends.cudnn.allow_tf32 = caller["cudnn"]
        return
    saved = {name: obj.fp32_precision for name, obj in settings.items()}
    caller = {"matmul": saved.get("cuda.matmul") == "tf32",
              "cudnn": "tf32" in (saved.get("cudnn.conv"), saved.get("cudnn.rnn")),
              "fp32_precision": dict(saved)}
    for obj in settings.values():          # a child set on its own keeps its value when its parent is set
        obj.fp32_precision = "ieee"
    try:
        yield caller
    finally:
        for name, obj in settings.items():
            obj.fp32_precision = saved[name]


def _row_tensor(values: Sequence[float], B: int, nd: int, dtype, device):
    """The per-row numbers as a Python float when every row has the same one, else a ``(B, 1, ..., 1)``
    tensor of ``nd`` trailing ones (``fl(value)`` in ``dtype``, the rounding a Python scalar gets)."""
    if all(v == values[0] for v in values):
        return float(values[0])
    return torch.tensor(list(values), dtype=dtype, device=device).view(B, *(1,) * nd)


def _cat_keep_layout(ts: Sequence[torch.Tensor]) -> torch.Tensor:
    """``torch.cat(ts)`` along the leading (row) axis, laid out in memory as ``ts[0]`` is (the same order of
    strides); a single tensor is returned as it is."""
    if len(ts) == 1:
        return ts[0]
    x = torch.cat(list(ts))
    t = ts[0]
    order = sorted(range(1, t.dim()), key=lambda d: -t.stride(d))
    perm = [0] + order
    inv = [perm.index(d) for d in range(t.dim())]
    return x.permute(*perm).contiguous().permute(*inv)


def _dc_mask(half, ndim: int, device) -> torch.Tensor:
    """``True`` at the ``k = 0`` entry of a half spectrum ``(1, 1, *half)``."""
    m = torch.zeros((1, 1) + tuple(int(s) for s in half), dtype=torch.bool)
    m[DC[ndim]] = True
    return m.to(device)


# ---------------------------------------------------------------------------------------------------------
# the largest eigenvalue of many small symmetric matrices, without a host sync
# ---------------------------------------------------------------------------------------------------------

_JACOBI_KERNELS: Dict[tuple, object] = {}


def _jacobi_source(n: int, sweeps: int) -> str:
    """A Triton kernel, one lane per matrix, that runs ``sweeps`` cyclic Jacobi sweeps on a symmetric
    ``(n, n)`` float64 matrix held in registers and stores its largest diagonal entry and the remaining
    off-diagonal norm relative to the largest diagonal magnitude."""
    out = []
    w = out.append

    def a(r, c):
        return f"a{min(r, c)}_{max(r, c)}"

    w("@triton.jit")
    w("def _jacobi_lam_max(C, OUT, RES, P, BLOCK: tl.constexpr):")
    w("    pid = tl.program_id(0)")
    w("    i = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)")
    w("    m = i < P")
    w(f"    base = i * {n * n}")
    w("    one = tl.full((BLOCK,), 1.0, tl.float64)")
    w("    zero = tl.zeros((BLOCK,), tl.float64)")
    for r in range(n):
        for c in range(r, n):
            w(f"    {a(r, c)} = tl.load(C + base + {r * n + c}, mask=m, other=0.0).to(tl.float64)")
    for _ in range(sweeps):
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq, app, aqq = a(p, q), a(p, p), a(q, q)
                w(f"    nz = {apq} != 0.0")
                w(f"    th = libdevice.div_rn({aqq} - {app}, tl.where(nz, 2.0 * {apq}, one))")
                w("    sg = tl.where(th >= 0.0, one, -one)")
                w("    t = libdevice.div_rn(sg, tl.abs(th) + libdevice.sqrt_rn(th * th + 1.0))")
                w("    t = tl.where(nz, t, zero)")
                w("    c = libdevice.div_rn(one, libdevice.sqrt_rn(t * t + 1.0))")
                w("    s = t * c")
                w("    tau = libdevice.div_rn(s, c + 1.0)")
                w(f"    h = t * {apq}")
                w(f"    {app} = {app} - h")
                w(f"    {aqq} = {aqq} + h")
                w(f"    {apq} = zero")
                for r in range(n):
                    if r in (p, q):
                        continue
                    arp, arq = a(r, p), a(r, q)
                    w(f"    g = {arp}")
                    w(f"    hq = {arq}")
                    w(f"    {arp} = g - s * (hq + tau * g)")
                    w(f"    {arq} = hq + s * (g - tau * hq)")
    w(f"    lam = {a(0, 0)}")
    w(f"    dmax = tl.abs({a(0, 0)})")
    for r in range(1, n):
        w(f"    lam = tl.where(({a(r, r)} > lam) | ({a(r, r)} != {a(r, r)}), {a(r, r)}, lam)")
        w(f"    dmax = tl.maximum(dmax, tl.abs({a(r, r)}))")
    w("    off = zero")
    for r in range(n):
        for c in range(r + 1, n):
            w(f"    off = off + {a(r, c)} * {a(r, c)}")
    w("    res = tl.where(off == 0.0, zero, libdevice.div_rn(libdevice.sqrt_rn(2.0 * off), dmax))")
    w("    tl.store(OUT + i, lam, mask=m)")
    w("    tl.store(RES + i, res, mask=m)")
    return "\n".join(out) + "\n"


def _jacobi_kernel(n: int, sweeps: int):
    key = (n, sweeps)
    kern = _JACOBI_KERNELS.get(key)
    if kern is not None:
        return kern
    import linecache

    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    src = _jacobi_source(n, sweeps)
    name = f"<aipf-speedup-jacobi-n{n}-s{sweeps}>"
    # triton.jit reads the kernel's source back through inspect, which finds it in linecache
    linecache.cache[name] = (len(src), None, src.splitlines(True), name)
    ns = {"triton": triton, "tl": tl, "libdevice": libdevice}
    exec(compile(src, name, "exec"), ns)  # noqa: S102 - generated from integers only
    kern = ns["_jacobi_lam_max"]
    _JACOBI_KERNELS[key] = kern
    return kern


def jacobi_largest(C: torch.Tensor, sweeps: Optional[int] = None):
    """The Jacobi solve of :func:`largest_eigenvalue` in plain tensor operations (the same rotations, in the
    same order, as the CUDA kernel), batched over every leading index; no host sync on any device. Autograd
    passes through it, unlike the kernel."""
    n = int(C.shape[-1])
    if sweeps is None:
        sweeps = _JACOBI_SWEEPS.get(n, _JACOBI_SWEEPS_DEFAULT)
    a = {(r, c): C[..., r, c] for r in range(n) for c in range(r, n)}

    def at(r, c):
        return (min(r, c), max(r, c))

    one = torch.ones_like(a[(0, 0)])
    zero = torch.zeros_like(one)
    for _ in range(sweeps):
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[(p, q)]
                nz = apq != 0.0
                th = (a[(q, q)] - a[(p, p)]) / torch.where(nz, 2.0 * apq, one)
                sg = torch.where(th >= 0.0, one, -one)
                t = sg / (th.abs() + torch.sqrt(th * th + 1.0))
                t = torch.where(nz, t, zero)
                c = 1.0 / torch.sqrt(t * t + 1.0)
                s = t * c
                tau = s / (c + 1.0)
                h = t * apq
                a[(p, p)] = a[(p, p)] - h
                a[(q, q)] = a[(q, q)] + h
                a[(p, q)] = zero
                for r in range(n):
                    if r in (p, q):
                        continue
                    g, hq = a[at(r, p)], a[at(r, q)]
                    a[at(r, p)] = g - s * (hq + tau * g)
                    a[at(r, q)] = hq + s * (g - tau * hq)
    lam = a[(0, 0)]
    dmax = a[(0, 0)].abs()
    for r in range(1, n):
        d = a[(r, r)]
        lam = torch.where((d > lam) | (d != d), d, lam)
        dmax = torch.maximum(dmax, d.abs())
    off = zero
    for r in range(n):
        for c in range(r + 1, n):
            off = off + a[(r, c)] * a[(r, c)]
    res = torch.where(off == 0.0, zero, torch.sqrt(2.0 * off) / dmax)
    return lam, res


#: Matrices per call when a batched factorisation runs over every cell: CUDA's batched small-matrix solvers
#: refuse batches above about 2**20, and a split into batches of this size gives the same result per matrix.
CELL_CHUNK = 2 ** 19


def _chunked(fn, X: torch.Tensor, *, chunk: int = CELL_CHUNK):
    """``fn`` over the leading axis of ``X`` in pieces of ``chunk`` matrices, outputs concatenated; one call
    when ``X`` is small enough."""
    P = int(X.shape[0])
    if P <= chunk:
        return fn(X)
    edges = list(range(0, P, chunk)) + [P]
    if edges[-1] - edges[-2] == 1:
        del edges[-2]                     # a batch of one matrix takes another code path: join it to the last
    parts = [fn(X[a:b]) for a, b in zip(edges[:-1], edges[1:])]
    if isinstance(parts[0], tuple):
        return tuple(torch.cat([p[j] for p in parts]) for j in range(len(parts[0])))
    return torch.cat(parts)


def largest_eigenvalue(C: torch.Tensor, method: str = "auto"):
    """``(lam_max, residual)`` of the symmetric matrices ``C`` ``(..., n, n)`` float64, without a host sync.
    ``method="kernel"`` (CUDA): a Triton kernel, one Jacobi solve per matrix in registers (fixed sweeps, IEEE
    float64); ``"torch"``: the same rotations as tensor operations (:func:`jacobi_largest`); ``"eigvalsh"``:
    ``torch.linalg.eigvalsh`` in batches of :data:`CELL_CHUNK` (it syncs on CUDA, where it checks its result;
    the CPU has nothing to wait for), ``residual`` zero. ``"auto"``: ``"eigvalsh"`` on the CPU, ``"kernel"``
    on CUDA when Triton is importable, else ``"torch"``. A Jacobi ``residual`` is the remaining off-diagonal
    norm over the largest diagonal magnitude; the engine refuses one above ``1e-12``."""
    n = int(C.shape[-1])
    lead = C.shape[:-2]
    if method == "auto":
        if C.device.type != "cuda":
            method = "eigvalsh"
        else:
            method = "kernel" if _triton_available() else "torch"
    flat = C.reshape(-1, n, n).to(torch.float64)
    if method == "eigvalsh":
        # a non-finite matrix makes eigvalsh raise; it gets a non-finite eigenvalue instead, as the Jacobi
        # solve gives it, and the caller's flags report it
        bad = ~torch.isfinite(flat).flatten(1).all(-1)
        safe = torch.where(bad.view(-1, 1, 1), torch.zeros((), dtype=flat.dtype, device=flat.device), flat)
        lam = _chunked(lambda X: torch.linalg.eigvalsh(X)[..., -1], safe)
        lam = torch.where(bad, torch.full((), float("nan"), dtype=lam.dtype, device=lam.device), lam)
        return lam.view(lead), torch.zeros_like(lam).view(lead)
    if method == "torch":
        lam, res = jacobi_largest(flat)
        return lam.view(lead), res.view(lead)
    if method != "kernel":
        raise ValueError(f"method must be 'auto', 'kernel', 'torch' or 'eigvalsh', got {method!r}")
    flat = flat.contiguous()
    P = int(flat.shape[0])
    lam = torch.empty(P, dtype=torch.float64, device=C.device)
    res = torch.empty(P, dtype=torch.float64, device=C.device)
    if P:
        block = 128
        kern = _jacobi_kernel(n, _JACOBI_SWEEPS.get(n, _JACOBI_SWEEPS_DEFAULT))
        with torch.cuda.device(C.device):              # Triton launches on the current device
            kern[((P + block - 1) // block,)](flat, lam, res, P, BLOCK=block)
    return lam.view(lead), res.view(lead)


def _has_forward_hooks(model) -> bool:
    """Whether a forward hook (global, or on the model or any submodule) could change what ``forward``
    returns; the fused right-hand side would not run it."""
    from torch.nn.modules import module as _nn_module
    if any(getattr(_nn_module, name, None) for name in ("_global_forward_hooks", "_global_forward_pre_hooks")):
        return True
    return any(mod._forward_hooks or mod._forward_pre_hooks for mod in model.modules())


def fused_form_refusal(model) -> Optional[str]:
    """``None`` where the fused right-hand side is the model's drift (a :class:`NonlocalKernel` whose ``forward``,
    ``mobility`` and chemical potential are the class's own, with nothing replaced on the instance and no forward
    hook), else why not: the rule of ``rhs="auto"``."""
    from aipf.functional.nonlocal_kernel import NonlocalKernel
    if not isinstance(model, NonlocalKernel):
        return f"{type(model).__name__} is not a NonlocalKernel"
    if model._chemical_potential_is_overridden():
        return "its chemical_potential is overridden"
    changed = [m for m in ("forward", "mobility") if getattr(type(model), m) is not getattr(NonlocalKernel, m)]
    if changed:
        return f"its class overrides {', '.join(changed)}"
    replaced = sorted({"forward", "mobility"} & set(vars(model)))
    if replaced:
        return f"{', '.join(replaced)} is replaced on the instance"
    if _has_forward_hooks(model):
        return "a forward hook is registered"
    return None


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
        from triton.language.extra import libdevice  # noqa: F401
    except Exception:
        return False
    return True


# ---------------------------------------------------------------------------------------------------------
# the per-cell hook
# ---------------------------------------------------------------------------------------------------------

def cell_work(model) -> Optional[int]:
    """The multiply-adds per cell of the model's cell kernel, from its structure alone
    (:func:`aipf.rollout.cell_kernels.cell_work`: the excess nets forward and back, plus the mobility net where
    the kernel computes the mobility); ``None`` where there is no kernel for the model's structure."""
    try:
        from aipf.rollout import cell_kernels
    except ModuleNotFoundError as exc:
        if exc.name == "aipf.rollout.cell_kernels":
            return None
        raise
    f_local = getattr(model, "f_local", None)
    local = None if f_local is None else cell_kernels.describe_f_local(f_local)
    if local is None:
        return None
    return cell_kernels.cell_work(local, cell_kernels.describe_mobility(model))["macs"]


def cell_fn_rule(model) -> dict:
    """What ``cell_fn="auto"``'s rule reads, for :attr:`SpeedUpSPDE.info`: the model's per-cell work
    (:func:`cell_work`, ``None`` without a kernel) and the threshold :data:`CELL_KERNEL_MAX_WORK`."""
    return {"cell_work": cell_work(model), "cell_work_max": CELL_KERNEL_MAX_WORK}


#: ``cell_chunk`` as a word: ``"auto"`` (the default, :func:`auto_cell_chunk`); otherwise an int (the largest
#: number of cells per evaluation, in whole ``x`` planes, at least one) or ``None`` (never chunked).
CELL_CHUNK_MODES = ("auto",)

#: Peak bytes per cell of one process's run in float32 (twice that in float64), ``a + b n + c n^2 + d K`` for
#: ``n`` species and ``K`` the activations the model's largest local net keeps for its reverse pass
#: (:func:`cell_activations`): ``"engine"`` for the one-GPU engine unchunked (per box of its batch), ``"slab"``
#: for one GPU's slab of a box split over several, unchunked; ``"chunked"`` for the slab loop with the per-cell
#: functions in chunks, where ``a + b n + c n^2`` counts the arrays over the whole box (or slab) and ``d K`` the
#: activations of one chunk, per cell of the chunk. Fitted to the peak above what was allocated before the call
#: that PyTorch's allocator reported on an H200 (fp32, one box, the model's own per-cell functions) over ten
#: synthetic models of 1-6 species with nets of width 16-128, noise on. ``"engine"``: the engine at 192^3 cells
#: (every toy within 0.4%; at 320^3 they took up to 29% less). ``"slab"``: the slab loop on one GPU in one chunk,
#: a stand-in for one GPU's slab of a split box, at 192^3 and 320^3 cells (every toy within 0.4%). Split over two
#: H200s at 192^3, the ranks of most toys took 0.3-8.5% less than this; those with nets of width 16 took more (628
#: and 665 bytes per cell of the rank's slab against 398 and 505), from about 2.2 GB per GPU that
#: ``m_stab="max"`` takes at setup whatever the slab (the mobility's eigenvalues, in batches of 2^19 cells),
#: which weighs little on a larger slab: at 256^3 and 320^3 the two took 1.3% and 3.5% less than this. The
#: published two-species models (H/He with noise, Fe/B deterministic with ``m_stab="mean"``) took 0.6-12% less
#: than ``"engine"`` and ``"slab"``. ``"chunked"``: the toys at 320^3 cells with one ``x`` plane per chunk (its
#: whole-box part 0.3-25% above their peaks) and the published H/He model at 832^3 on one GPU and at 1000^3 and
#: 1056^3 on two, with and without a per-cell kBT and an external potential (its whole-box part 0.1-25% above; a
#: rank of the box on two GPUs held 9-10% more per cell than the box on one, counting the rank's state, which
#: the one-GPU figures leave out, and 4-5% more without it). Smaller boxes held more per cell (fixed costs, and
#: the engine's setup check covers the whole box up to :data:`SETUP_CHECK_MAX_CELLS`), but they are far from a
#: GPU's memory. The cell kernels take less on the engine and on an unchunked split box (the published H/He
#: model took 185-241 bytes per cell above the state on one GPU and 688-712 per cell of a rank's slab on two), so
#: the estimates are upper bounds there.
RUN_BYTES_PER_CELL = {"engine": (17, 49, 20, 10), "slab": (15, 41, 22, 10), "chunked": (1, 91, 5, 10)}

#: ``cell_chunk="auto"`` leaves a box unchunked while the estimated peak of one process's run
#: (:data:`RUN_BYTES_PER_CELL`) is at most this share of the GPU's total memory, and chunks it above. The
#: share leaves room for what the estimate does not count: the allocator's cached blocks and the CUDA
#: context. On H200s the chunked slab loop of the published H/He model with both fields finished at 832^3 cells
#: on one GPU and at 1056^3 on two, with 0.75-0.8 of each GPU's memory allocated at the peak (0.96-0.98
#: reserved), and ran out of memory at 864^3 on one and at 1080^3 on two.
AUTO_CHUNK_MEMORY_SHARE = 0.7

#: A chunked run whose estimate (``RUN_BYTES_PER_CELL["chunked"]``) is above this share of the GPU's total memory
#: is chunked with a :class:`RuntimeWarning` that it may run out of memory. On H200s the chunked slab loop of the
#: published H/He model with both fields finished at estimates of 0.82 (832^3 cells on one GPU) and 0.83 (1056^3 on
#: two) of a GPU's memory and ran out of memory at 0.91 (864^3 on one) and 0.89 (1080^3 on two); without fields it
#: finished at up to 0.95 and ran out at 1.01.
CHUNKED_WARN_SHARE = 0.85

#: The largest chunk ``cell_chunk="auto"`` takes (cells per evaluation of the per-cell functions); smaller,
#: in powers of two, where the activations of a chunk would exceed :data:`AUTO_CHUNK_NET_SHARE` of the memory.
AUTO_CELL_CHUNK = 2 ** 23

#: The share of the GPU's total memory the activations of one chunk may take (``d K`` bytes per cell of
#: ``RUN_BYTES_PER_CELL["chunked"]``).
AUTO_CHUNK_NET_SHARE = 1 / 16


def cell_activations(model) -> int:
    """Activations per cell the model's largest local net keeps for its reverse pass (``"kept_max"`` of
    :func:`aipf.rollout.cell_kernels.cell_work`: the widths of its hidden layers; the model's own functions
    differentiate one term at a time). For a structure the cell kernels do not read, the output widths of
    every linear layer of ``model.f_local`` summed (of the model where it has none), which bounds it."""
    f_local = getattr(model, "f_local", None)
    try:
        from aipf.rollout import cell_kernels
    except ModuleNotFoundError as exc:
        if exc.name != "aipf.rollout.cell_kernels":
            raise
        cell_kernels = None
    local = None if cell_kernels is None or f_local is None else cell_kernels.describe_f_local(f_local)
    if local is not None:
        return cell_kernels.cell_work(local, None)["kept_max"]
    mod = f_local if isinstance(f_local, torch.nn.Module) else model
    if not isinstance(mod, torch.nn.Module):
        return 0
    return sum(int(m.out_features) for m in mod.modules() if isinstance(m, torch.nn.Linear))


def run_bytes_per_cell(where: str, n: int, activations: int, itemsize: int = 4) -> float:
    """The estimated peak bytes per cell of :data:`RUN_BYTES_PER_CELL` (``where`` ``"engine"``, ``"slab"`` or
    ``"chunked"``) for ``n`` species, ``activations`` (:func:`cell_activations`) and a state of ``itemsize`` bytes
    per real."""
    a, b, c, d = RUN_BYTES_PER_CELL[where]
    return (a + b * n + c * n * n + d * activations) * itemsize / 4


def device_total_memory(devices) -> Optional[int]:
    """The smallest ``torch.cuda.get_device_properties(d).total_memory`` of ``devices`` (a property of the
    GPU, not of what is free at the time), ``None`` unless every one is a CUDA device."""
    devices = [torch.device(d) for d in devices]
    if not devices or any(d.type != "cuda" for d in devices):
        return None
    return min(int(torch.cuda.get_device_properties(d).total_memory) for d in devices)


def auto_cell_chunk(model, grid: Sequence[int], n: int, B: int, n_gpus: int, total_memory: Optional[int],
                    itemsize: int = 4, refusal: Optional[str] = None):
    """``cell_chunk="auto"``: ``(chunk, record)``, ``chunk`` ``None`` (unchunked) or the cells per evaluation of
    the per-cell functions, from the grid, the batch, the species, the model's structure
    (:func:`cell_activations`) and the GPU's total memory only, so that the same call chunks the same way on
    the same GPU model whatever else runs on it. A box stays unchunked while the estimated peak of one
    process's unchunked run (:func:`run_bytes_per_cell` times its cells: the whole batch on one GPU, a slab
    of the box on each of ``n_gpus``, a block of rows of a batch on each) is at most
    :data:`AUTO_CHUNK_MEMORY_SHARE` of ``total_memory``. Above it one box is chunked, in
    :data:`AUTO_CELL_CHUNK` cells or fewer (:data:`AUTO_CHUNK_NET_SHARE`); a batch of several boxes is not
    (its rows run unchunked); a run whose options a chunked box does not take (``refusal``, why) raises
    :class:`torch.cuda.OutOfMemoryError`, which names the option and ``cell_chunk=None``, the way to run the box
    whole anyway. Off a CUDA device (``total_memory`` ``None``) nothing is chunked. Chunks bound only the
    networks' activations: where the chunked run's own estimate (the slab loop's whole-box arrays and one chunk's
    activations by ``RUN_BYTES_PER_CELL["chunked"]``, ``memory_estimate_chunked``) is above the share too, the box
    is still chunked, with a :class:`RuntimeWarning` and a note in the reason that names an ``n_gpus`` to split it
    over. ``record`` holds ``cell_chunk``, the reason (``cell_chunk_why``), the estimate in bytes
    (``memory_estimate``), ``memory_total``, ``memory_share`` and ``cell_activations``."""
    rec = {"memory_estimate": None, "memory_total": total_memory, "memory_share": AUTO_CHUNK_MEMORY_SHARE}
    if total_memory is None:
        return None, {"cell_chunk": None, "cell_chunk_why": "auto: not on CUDA devices, nothing chunked", **rec}
    K = int(cell_activations(model))
    rows = -(-int(B) // int(n_gpus))
    if B == 1 and n_gpus > 1:
        where, cells = "slab", -(-int(grid[0]) // int(n_gpus)) * math.prod(int(g) for g in grid[1:])
    else:
        where, cells = "engine", rows * math.prod(int(g) for g in grid)
    est = int(cells * run_bytes_per_cell(where, n, K, itemsize))
    limit = AUTO_CHUNK_MEMORY_SHARE * total_memory
    rec.update(memory_estimate=est, cell_activations=K)
    size = (f"the unchunked run's estimate, {est / 1e9:.1f} GB per GPU, is {est / total_memory:.2f} of the "
            f"GPU's {total_memory / 1e9:.1f} GB")
    if est <= limit:
        return None, {"cell_chunk": None, "cell_chunk_why": f"auto: {size}, within {AUTO_CHUNK_MEMORY_SHARE}",
                      **rec}
    if B > 1:
        return None, {"cell_chunk": None, "cell_chunk_why": (
            f"auto: {size}, above {AUTO_CHUNK_MEMORY_SHARE}, but a batch of boxes is not chunked (each "
            f"GPU runs its rows whole): run fewer boxes per call, or one box with n_gpus"), **rec}
    if refusal is not None:
        raise torch.cuda.OutOfMemoryError(
            f"cell_chunk='auto': {size}, above {AUTO_CHUNK_MEMORY_SHARE}, so the box would run in chunks, but this "
            f"run cannot be chunked: {refusal}. Change that option, or give cell_chunk=None to run the box whole "
            f"anyway (it may run out of memory)")
    chunk = AUTO_CELL_CHUNK
    per_chunk_cell = RUN_BYTES_PER_CELL["chunked"][3] * max(K, 1) * itemsize / 4
    while chunk > 1 and chunk * per_chunk_cell > AUTO_CHUNK_NET_SHARE * total_memory:
        chunk //= 2
    why = (f"auto: {size}, above {AUTO_CHUNK_MEMORY_SHARE}: the per-cell functions run in chunks of {chunk} "
           f"cells")
    # chunks bound the networks' activations only: the slab loop's whole-box arrays stay
    chunked = int(cells * run_bytes_per_cell("chunked", n, 0, itemsize) + min(chunk, cells) * per_chunk_cell)
    rec["memory_estimate_chunked"] = chunked
    warn_at = CHUNKED_WARN_SHARE * total_memory
    if chunked > warn_at:
        more = max(2, math.ceil(chunked * max(int(n_gpus), 1) / warn_at))
        note = (f"; even chunked the run's estimate, {chunked / 1e9:.1f} GB per GPU, is "
                f"{chunked / total_memory:.2f} of the GPU's memory, above {CHUNKED_WARN_SHARE}, so it may "
                f"run out of memory (the estimate is an upper bound); if it does, split the box over more GPUs "
                f"(n_gpus={more} or more)")
        warnings.warn("cell_chunk='auto'" + note, RuntimeWarning, stacklevel=3)
        why += note
    return chunk, {"cell_chunk": chunk, "cell_chunk_why": why, **rec}


def auto_cell_kernel(model, clamp_rho):
    """``(kernel, None)``, or ``(None, why)`` where ``cell_fn="auto"`` does not take the cell kernel: no kernel
    for this model's structure (or ``aipf.rollout.cell_kernels`` is not installed), a per-cell work above
    :data:`CELL_KERNEL_MAX_WORK`, NVRTC unavailable, or a failed compile. Reads no timing, only the model's
    structure; the caller still checks the kernel."""
    try:
        from aipf.rollout import _nvrtc, cell_kernels
    except ModuleNotFoundError as exc:
        if exc.name in ("aipf.rollout.cell_kernels", "aipf.rollout._nvrtc"):
            return None, "no cell kernel for this model (aipf.rollout.cell_kernels is not installed)"
        raise
    f_local = getattr(model, "f_local", None)
    if f_local is None or cell_kernels.describe_f_local(f_local) is None:
        return None, "no cell kernel for this model"
    work = cell_work(model)
    if work > CELL_KERNEL_MAX_WORK:
        return None, (f"{work} multiply-adds per cell, above CELL_KERNEL_MAX_WORK = {CELL_KERNEL_MAX_WORK}: "
                      f"the model's own functions are the faster choice")
    reason = _nvrtc.unavailable_reason()
    if reason is not None:
        return None, f"NVRTC unavailable: {reason}"
    try:
        kern = cell_kernels.build_cell_fn(model, clamp_rho=clamp_rho)
    except (RuntimeError, OSError) as exc:
        return None, f"compile failed: {type(exc).__name__}: {exc}"
    except (ValueError, NotImplementedError, TypeError) as exc:
        return None, f"no cell kernel for this model: {type(exc).__name__}: {exc}"
    if kern is None:
        return None, "no cell kernel for this model (its structure, dtype or device)"
    return kern, None


def _external_cell_fn(model, clamp_rho, matmul: str = "ieee"):
    """``aipf.rollout.cell_kernels.build_cell_fn(model, clamp_rho=..., matmul=...)`` when that module exists,
    else ``None`` (also ``None`` when the model's structure has no kernel); an import error inside the module,
    and whatever ``build_cell_fn`` raises, is raised, not hidden."""
    try:
        from aipf.rollout.cell_kernels import build_cell_fn
    except ModuleNotFoundError as exc:
        if exc.name in ("aipf.rollout.cell_kernels",):
            return None
        raise
    return build_cell_fn(model, clamp_rho=clamp_rho, matmul=matmul)


def kernel_refusal(model, device, dtype) -> str:
    """Why :func:`_external_cell_fn` gives no cell kernel for ``model`` and a state of ``dtype`` on ``device``
    (the message of a refused ``cell_fn="kernel"``)."""
    device = torch.device(device)
    if device.type != "cuda" or dtype != torch.float32:
        name = {torch.float32: "float32", torch.float64: "float64"}.get(dtype, str(dtype))
        return f"the cell kernels run float32 states on CUDA only, and this run is {name} on {device.type}"
    try:
        from aipf.rollout import cell_kernels
    except ModuleNotFoundError as exc:
        if exc.name in ("aipf.rollout.cell_kernels",):
            return "aipf.rollout.cell_kernels is not installed"
        raise
    f_local = getattr(model, "f_local", None)
    if f_local is None or cell_kernels.describe_f_local(f_local) is None:
        return "its local free energy has no generated form"
    if not all(p.dtype == torch.float32 and p.is_cuda for p in f_local.parameters()):
        return "its local free energy is not float32 on CUDA"
    return ("its f_local.mu_pointwise is replaced on the instance, or a forward hook is registered on the model "
            "or on a module of its f_local")


def model_cell_fn(model, ndim: int, *, mobility: bool = True) -> Callable:
    """The default per-cell function: the model's ``f_local.mu_pointwise`` and ``mobility`` as they are
    bound when it is called (inside the engine, under the ``clamp_rho`` guard). ``mobility=False``: ``M`` is
    ``None``, for a caller that evaluates the mobility itself (on a slab, say). Called as
    ``cell_fn(rho, kBT, T, cell_kbt=None)``: ``cell_kbt`` ``(ncell,)``, a ``kBT`` per cell of the grid (C order)
    shared by every row, is what the pointwise ``mu`` reads in place of each row's ``kBT``, tiled over the rows
    as :func:`aipf.rollout.imex.pointwise_fields` tiles a ``kbt_field``; the mobility keeps the rows' ``T``."""
    def cell_fn(rho, kBT, T, *, cell_kbt=None):
        B, n = int(rho.shape[0]), int(rho.shape[1])
        grid = tuple(int(g) for g in rho.shape[-ndim:])
        flat = rho.permute(*CHANNEL_LAST[ndim]).reshape(-1, n)
        if cell_kbt is None:
            kBT_flat = kBT.view(B, *(1,) * ndim).expand(B, *grid).reshape(-1)
        else:
            if tuple(cell_kbt.shape) != (math.prod(grid),):
                raise ValueError(f"cell_kbt must have shape {(math.prod(grid),)} (one kBT per cell of the grid "
                                 f"{grid}), got {tuple(cell_kbt.shape)}")
            kBT_flat = cell_kbt if B == 1 else cell_kbt.repeat(B)
        mu_flat = model.f_local.mu_pointwise(flat, kBT_flat)
        mu = mu_flat.view(B, *grid, n).permute(*CHANNEL_SECOND[ndim])
        return mu, (model.mobility(rho, T) if mobility else None)
    return cell_fn


#: The largest leading dimension cuBLAS's batched products take (a 32-bit integer).
BLAS_LD_MAX = 2 ** 31 - 1


def apply_mobility(M: torch.Tensor, g: torch.Tensor, ndim: int) -> torch.Tensor:
    """``(M g)_i = sum_j M_ij g_j`` per cell (``FLUX_EINSUM``), ``M`` ``(B, n, n, *grid)``, ``g`` ``(B, n, *grid)``.
    ``g`` is one direction of a stacked gradient, so its species stride is ``ndim`` times the number of cells;
    cuBLAS refuses that as a leading dimension above :data:`BLAS_LD_MAX` (from about 716 million cells per
    process in three dimensions), and ``g`` is then copied contiguous first. Below that size the product runs on
    the slice as it always did, bit for bit."""
    if g.stride(1) > BLAS_LD_MAX:
        g = g.contiguous()
    return torch.einsum(FLUX_EINSUM[ndim], M, g)


def noise_output(M: torch.Tensor, w: torch.Tensor, amp, matrix_ops: str) -> torch.Tensor:
    """An empty output for :func:`aipf.rollout.cell_matrix.cell_noise` of ``M`` ``(B, n, n, *grid)``, ``w``
    ``(B, n, ndim, *grid)`` and ``amp`` (a number, or a ``(B, 1, ..., 1)`` tensor): contiguous for the kernels; for
    the torch products laid out in memory as their ``amp * einsum(L, w)`` always was (worked out on the meta
    device, which allocates nothing), so that the transforms that read the noise field see the layout they always
    saw (a transform may round differently for another layout)."""
    if matrix_ops != "torch":
        return torch.empty(w.shape, dtype=w.dtype, device=w.device)
    B, n, ndim = int(M.shape[0]), int(M.shape[1]), M.dim() - 3
    grid = tuple(int(s) for s in M.shape[3:])
    meta = {"dtype": w.dtype, "device": "meta"}
    w_meta = torch.empty_strided(tuple(w.shape), w.stride(), **meta)
    if B == 1:
        z = torch.einsum(cell_matrix._ZETA_EINSUM_ONE[ndim], torch.empty(*grid, n, n, **meta), w_meta)
    else:
        z = torch.einsum(cell_matrix._ZETA_EINSUM_ROWS[ndim], torch.empty(B, *grid, n, n, **meta), w_meta)
    z = (torch.empty(tuple(amp.shape), **meta) if isinstance(amp, torch.Tensor) else amp) * z
    return torch.empty_strided(tuple(z.shape), z.stride(), dtype=w.dtype, device=w.device)


def real_if_real(A: torch.Tensor) -> torch.Tensor:
    """``A`` stored real (:func:`aipf.rollout.mode_update.real_operator`, half the memory) where its imaginary part
    is zero, else ``A`` as it is; reads ``A`` on the host, so call it when the operator is built."""
    try:
        return mode_update.real_operator(A)
    except ValueError:
        return A


class FusedDrift:
    """The fused right-hand side's spectral part, ``F_hat = i k . FFT[M grad(mu_loc + W * rho)]``, apart from
    the per-cell evaluation (``cell_fn``) and from the semi-implicit update, so that the same object can run on
    any operator set with ``rfft`` / ``irfft`` over the last axes (a whole grid, or one process's slab of it,
    given that slab's wavenumbers). ``W`` ``(B, *half, n, n)`` complex, the kernel at each row's modes as the
    model's ``forward`` builds it; ``km`` per axis ``(B, 1, *half)``, the wavenumber times the axis's
    odd-order Nyquist mask; ``centre`` the model's ``kernel_centre`` (taken off the ``k = 0`` mode) or
    ``None``; ``dc_mask`` ``True`` at ``k = 0``. Operation for operation :class:`NonlocalKernel`'s ``forward``,
    except that the transforms of the gradient directions (and of the flux directions) are one batched call.

    The per-cell products ``M grad(mu)`` (and the noise ``amp L w`` of :meth:`flux_and_noise`) run by
    :mod:`aipf.rollout.cell_matrix` with ``matrix_ops`` (``"kernel"``: the generated kernels; ``"torch"``: the
    batched ``einsum`` and ``cholesky_ex`` products), which the caller takes from
    :func:`~aipf.rollout.cell_matrix.matrix_ops_rule`. The gradient stage in Fourier space (``W h`` and
    ``i k``) runs by :func:`aipf.rollout.mode_update.grad_mu_hat` with ``mode_ops`` (``"kernel"``: one generated
    kernel per mode, ``W`` stored real where its imaginary part is zero; ``"torch"``: the expressions above), which
    the caller takes from :func:`~aipf.rollout.mode_update.mode_ops_rule`. ``per_direction``: the inverse transform
    of the gradient one direction at a time into one buffer, so that the transform's copy of its input and its work
    space hold one direction rather than all of them (less memory at the step's peak, one more pass over the
    gradient; the slab loop takes it)."""

    def __init__(self, ops, W: torch.Tensor, km: List[torch.Tensor], centre: Optional[torch.Tensor],
                 dc_mask: torch.Tensor, matrix_ops: str = "torch", mode_ops: str = "torch",
                 per_direction: bool = False):
        if matrix_ops not in cell_matrix.MATRIX_OPS_MODES:
            raise ValueError(f"matrix_ops must be one of {list(cell_matrix.MATRIX_OPS_MODES)}, got {matrix_ops!r}")
        if mode_ops not in mode_update.MODES:
            raise ValueError(f"mode_ops must be one of {list(mode_update.MODES)}, got {mode_ops!r}")
        if mode_ops == "kernel":
            W = real_if_real(W)
        self.ops, self.W, self.km, self.centre, self.dc_mask = ops, W, km, centre, dc_mask
        self.matrix_ops, self.mode_ops = matrix_ops, mode_ops
        self.per_direction = bool(per_direction)
        self.ndim = len(km)
        self.N = math.prod(ops.grid)

    def flux(self, h: torch.Tensor, mu: torch.Tensor, M: torch.Tensor,
             out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``J = M grad(mu_loc + W * rho)`` ``(B, n, ndim, *grid)`` from the state ``h``, ``mu_loc``
        ``(B, n, *grid)`` and ``M`` ``(B, n, n, *grid)``; written into ``out`` where it is given (any strides, such
        as a slice of a wider buffer), which is returned."""
        grad_mu = self._grad_mu(h, mu)
        if out is None:
            out = torch.empty(grad_mu.shape, dtype=grad_mu.dtype, device=grad_mu.device)
        return cell_matrix.cell_flux(M, grad_mu, out, self.matrix_ops)

    def flux_and_noise(self, h: torch.Tensor, mu: torch.Tensor, M: torch.Tensor, w: torch.Tensor, amp,
                       out: Optional[torch.Tensor], fail: Optional["cell_matrix.CellFailures"],
                       scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The flux of :meth:`flux` into ``out[:, :, :ndim]`` and the noise field ``amp L w``, ``L L^T = M + 1e-12
        I`` per cell, into ``out[:, :, ndim:]`` (``out`` ``(B, n, 2 ndim, *grid)``, the buffer one transform then
        takes; ``None``: a new contiguous one, allocated once the gradient is built, so that the two are not held
        together with the gradient's spectrum), from one read of ``M``
        (:func:`~aipf.rollout.cell_matrix.cell_flux_noise`); ``w`` the raw draw ``(B, n, ndim, *grid)``, times
        ``scale`` (``(B, 1, 1, *grid)``, a ``kbt_field``'s factor) where given, ``amp`` a number or one per row, the
        factor's failures into ``fail``. Returns ``out``."""
        grad_mu = self._grad_mu(h, mu)
        if out is None:
            B, n, ndim = grad_mu.shape[:3]
            out = torch.empty((B, n, 2 * ndim, *grad_mu.shape[3:]), dtype=grad_mu.dtype, device=grad_mu.device)
        return cell_matrix.cell_flux_noise(M, grad_mu, w, amp, out, fail, self.matrix_ops, scale=scale)

    def _grad_mu(self, h: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """``grad(mu_loc + W * rho)`` ``(B, n, ndim, *grid)``: the transform of ``i k (mu_hat / N + W h') N``
        (:func:`~aipf.rollout.mode_update.grad_mu_hat`)."""
        gh = mode_update.grad_mu_hat(self.ops.rfft(mu), h, self.W, self.km, self.centre, self.dc_mask, self.N,
                                     None, self.mode_ops)                     # (B, n, ndim, *half)
        if not self.per_direction:
            return self.ops.irfft(gh)                                          # (B, n, ndim, *grid)
        first = self.ops.irfft(gh[:, :, 0])
        out = torch.empty((*gh.shape[:3], *first.shape[2:]), dtype=first.dtype, device=first.device)
        out[:, :, 0] = first
        del first
        for d in range(1, self.ndim):
            out[:, :, d] = self.ops.irfft(gh[:, :, d])
        return out

    def div(self, J_hat: torch.Tensor) -> torch.Tensor:
        """``i k . J_hat`` with ``J_hat`` ``(B, n, ndim, *half)``, as ``ops.div_hat`` sums it."""
        km = self.km
        acc = km[0] * J_hat[:, :, 0]
        for d in range(1, self.ndim):
            acc = acc + km[d] * J_hat[:, :, d]
        return 1j * acc


# ---------------------------------------------------------------------------------------------------------
# the external fields
# ---------------------------------------------------------------------------------------------------------

#: The external fields, by keyword, in the order :attr:`SpeedUpSPDE.info` lists them.
FIELD_NAMES = ("v_ext", "kbt_field")


@dataclass
class _Fields:
    """What a run reads of ``v_ext`` and ``kbt_field``, built once before the steps (and before graph capture),
    each entry ``None`` where its field is not given. ``kbt`` ``(*grid)`` and ``v`` ``(n, *grid)``: the fields in
    the run's real dtype on the state's device. ``kbt_cells`` ``(ncell,)``: ``kbt`` per cell in C order, shared by
    every row. ``v_rows`` ``(B * ncell, n)``: ``v`` cells by species, one copy per row (contiguous), as the
    model's pointwise ``mu`` lays out a batch. ``w_scale`` ``(B, 1, 1, *grid)``: per row, the factor
    ``sqrt(kbt / (kB T_b))`` of the raw noise draw, ``T_b`` the row's ``T`` (noisy runs only). ``kBT_mean``: the
    mean of ``kbt`` (summed in float64), the one ``kBT`` of the operator, the mobility and the Hessian in every row.
    ``checksum``: ``{"kbt": ..., "v": ...}``, each given field's float64 sum."""
    kbt: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None
    kbt_cells: Optional[torch.Tensor] = None
    v_rows: Optional[torch.Tensor] = None
    w_scale: Optional[torch.Tensor] = None
    kBT_mean: Optional[float] = None
    checksum: Dict[str, float] = field(default_factory=dict)


@dataclass
class _StepGraphs:
    """The CUDA graphs of one kind of step. ``head``: the whole step, or with the projection's exit the step up to
    the state projection's first test; then ``flag``, the 0-dim tensor ``head`` writes (``True`` where a row failed
    the test), ``tail``, the rest of the projection, and ``pending``, the tensors ``head`` writes and ``tail`` reads
    (kept alive for the graphs' addresses)."""
    head: "torch.cuda.CUDAGraph"
    flag: Optional[torch.Tensor] = None
    tail: Optional["torch.cuda.CUDAGraph"] = None
    pending: Optional[tuple] = None


# ---------------------------------------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------------------------------------

class SpeedUpSPDE:
    """``rollout_imex``'s scheme for a batch of independent boxes::

        eng = SpeedUpSPDE(model, kB=..., m_stab=..., state_proj=..., state_clamp=..., domain=...,
                          mass_restore=..., clamp_rho=..., noise=..., ...)
        traj = eng.run(rho_hat0, boxes, T, dt, n_steps, save_every=..., generators=[g_0, ..., g_B-1])

    ``rho_hat0`` ``(B, n, Gx, Gy, Gzr)`` (``(B, n, Gx, Gyr)`` in two dimensions); ``boxes`` ``(B, 3)``
    (``(B, 2)``), each row in the dtype ``rollout_imex`` would be given its box; ``T`` and ``dt`` a number or
    one per row; ``generators`` one ``torch.Generator`` per row (``None`` entries: the default generator), as
    ``rollout_imex``'s ``generator``. Returns the saved states ``(n_saved, B, n, ...)`` on the CPU, saved as
    ``rollout_imex`` saves them. The knobs are ``rollout_imex``'s, declared the same way; ``noise`` is its
    dict, whose ``kBT_noise`` may be one number per row; ``v_ext`` and ``kbt_field`` are one field each, shared
    by every row (see the module docstring). ``bound_present`` is ``(n,)`` or ``(B, n)``; ``stabiliser_hessian``,
    ``bound_block_factor`` and ``keep_modes`` are one value for every row.

    ``on_failure`` (:data:`ON_FAILURE_MODES`): ``"raise"``, or ``"stop_row"``: a row that fails stops alone.

    Execution options: ``rhs`` (:data:`RHS_MODES`), ``cell_fn`` (:data:`CELL_FN_MODES` or a callable),
    ``precision`` (:data:`PRECISION_MODES`: ``"fp32"``, IEEE products at the inputs' dtype, the default;
    ``"tf32x3"`` round-off level; ``"fp16"`` for noisy ensemble runs only, as it changes single trajectories),
    ``graph`` (``"auto"``: a CUDA graph on a CUDA device, else none; ``True`` / ``False``), ``bound_eig``
    (:data:`BOUND_EIG_MODES`), ``n_gpus`` (the GPUs of this node to run on; see the module docstring) and
    ``cell_chunk`` (``"auto"``: chunk one box only where it would not fit in the GPU's memory whole; an int:
    the largest number of cells per evaluation of the per-cell functions, rounded down to whole ``x`` planes
    and at least one plane; ``None``: never). After :meth:`run`, :attr:`info` records
    what ran."""

    def __init__(self, model, *, kB: float, m_stab=UNDECLARED, state_proj=UNDECLARED,
                 state_clamp=UNDECLARED, domain=None, mass_restore=UNDECLARED, clamp_rho=UNDECLARED,
                 noise: Optional[dict] = None, depth: Optional[float] = None,
                 bound_margin: Optional[float] = None, refresh_every: Optional[int] = None,
                 v_ext=None, kbt_field=None, stabiliser_log=None,
                 stabiliser_hessian: Optional[str] = None, bound_present: Optional[torch.Tensor] = None,
                 bound_block_factor: bool = False, keep_modes: Optional[torch.Tensor] = None,
                 on_failure: str = "raise", rhs: str = "auto", cell_fn="auto", graph="auto", bound_eig: str = "auto",
                 eig_method: str = "auto", n_gpus: int = 1, cell_chunk="auto",
                 precision: str = "fp32"):
        # the declared knobs as given: a run on several GPUs builds its engines (or slab physics) from them
        self._knobs = dict(kB=kB, m_stab=m_stab, state_proj=state_proj, state_clamp=state_clamp, domain=domain,
                           mass_restore=mass_restore, clamp_rho=clamp_rho, noise=noise, depth=depth,
                           bound_margin=bound_margin, refresh_every=refresh_every, rhs=rhs, cell_fn=cell_fn,
                           graph=graph, bound_eig=bound_eig, eig_method=eig_method,
                           precision=precision, stabiliser_hessian=stabiliser_hessian, bound_present=bound_present,
                           bound_block_factor=bound_block_factor, keep_modes=keep_modes, on_failure=on_failure)
        if isinstance(n_gpus, bool) or not isinstance(n_gpus, numbers.Integral) or int(n_gpus) < 1:
            raise ValueError(f"n_gpus must be an int >= 1, got {n_gpus!r}")
        self.n_gpus = int(n_gpus)
        if isinstance(cell_chunk, str):
            if cell_chunk not in CELL_CHUNK_MODES:
                raise ValueError(f"cell_chunk must be 'auto', None or an int >= 1, got {cell_chunk!r}")
        elif cell_chunk is not None and (isinstance(cell_chunk, bool) or not isinstance(cell_chunk, numbers.Integral)
                                         or int(cell_chunk) < 1):
            raise ValueError(f"cell_chunk must be 'auto', None or an int >= 1, got {cell_chunk!r}")
        self.cell_chunk = cell_chunk if cell_chunk is None or isinstance(cell_chunk, str) else int(cell_chunk)
        _imex._require_pair_kernel(model)
        self.hook = _imex._stabilizer_hook(model, m_stab)
        self.bound_margin = _imex._check_bound_margin(m_stab, bound_margin, self.hook)
        self.refresh_every = _imex._check_refresh_every(refresh_every)
        if stabiliser_log is not None:
            raise NotImplementedError(
                "SpeedUpSPDE does not write a stabiliser_log; roll the row out with "
                "aipf.rollout.imex.rollout_imex to log every freeze of M_s")
        self.stabiliser_hessian = _imex._check_stabiliser_hessian(stabiliser_hessian)
        _imex._check_bound_blocks(bound_present, bound_block_factor, m_stab)
        self.bound_present, self.bound_block_factor = bound_present, bound_block_factor
        if keep_modes is not None:
            _imex._check_bool_mask(keep_modes, "keep_modes", "the mode is kept")
        self.keep_modes = keep_modes
        if on_failure not in ON_FAILURE_MODES:
            raise ValueError(f"on_failure must be one of {list(ON_FAILURE_MODES)}, got {on_failure!r}")
        self.stops = on_failure == "stop_row"
        given = one_gpu_options_given(self._knobs)
        if given and self.n_gpus > 1:
            raise NotImplementedError(f"{', '.join(given)}: on one GPU only, and n_gpus={self.n_gpus}")
        _imex._check_projection(state_proj, state_clamp, domain, mass_restore)
        if clamp_rho is UNDECLARED:
            raise ValueError(
                "clamp_rho must be declared: the floor the pointwise mu and the "
                "mobility read the density at, or None for no guard")
        self._field_args = {"v_ext": v_ext, "kbt_field": kbt_field}
        self._field_names = tuple(k for k in FIELD_NAMES if self._field_args[k] is not None)
        if self._field_names:
            which = " and ".join(self._field_names)
            if callable(cell_fn) or cell_fn == "compile":
                raise ValueError(
                    f"cell_fn={cell_fn!r} with {which}: a per-cell hook is handed one kBT per row, not the "
                    f"field; use cell_fn='auto', 'kernel' or 'model'")
        if noise is not None:
            noise = dict(noise)
            check_noise_eval(noise["noise_eval"])
            if not _noisy_any(noise):
                noise = None
        self.ndim = model_ndim(model)
        if self.ndim == 2 or depth is not None:
            depth = check_depth(depth, self.ndim, noise is not None)
        if rhs not in RHS_MODES:
            raise ValueError(f"rhs must be one of {list(RHS_MODES)}, got {rhs!r}")
        if bound_eig not in BOUND_EIG_MODES:
            raise ValueError(f"bound_eig must be one of {list(BOUND_EIG_MODES)}, got {bound_eig!r}")
        if not (callable(cell_fn) or cell_fn in CELL_FN_MODES):
            raise ValueError(f"cell_fn must be a callable or one of {list(CELL_FN_MODES)}, got "
                             f"{cell_fn!r}")
        if not isinstance(precision, str) or precision not in PRECISION_MODES:
            raise ValueError(
                f"precision must be one of {list(PRECISION_MODES)}, got {precision!r}: it sets the arithmetic "
                f"of the per-cell products, while the dtype follows the inputs, as in rollout_imex. For a "
                f"float64 run give a float64 model and state, e.g. "
                f"aipf.solve.precision.cast_pair(model, rho_hat, 'fp64')")
        if precision != "fp32" and (callable(cell_fn) or cell_fn not in ("auto", "kernel")):
            raise ValueError(f"precision={precision!r} sets the cell kernel's arithmetic; it needs "
                             f"cell_fn='auto' or 'kernel', got {cell_fn!r}")
        if precision == "fp16" and noise is None:
            raise ValueError(
                "precision='fp16' is for stochastic ensemble runs only: it moves a single trajectory by tens of "
                "percent of the fluctuation amplitude, and this run has no noise. Use precision='fp32' or "
                "'tf32x3'")
        self.precision = precision
        if eig_method not in EIG_METHODS:
            raise ValueError(f"eig_method must be one of {list(EIG_METHODS)}, got {eig_method!r}")
        self.eig_method = eig_method
        if graph not in ("auto", True, False):
            raise ValueError(f"graph must be 'auto', True or False, got {graph!r}")
        self.model = model
        self.kB = float(kB)
        self.m_stab = m_stab
        self.state_proj, self.state_clamp = state_proj, state_clamp
        self.domain, self.mass_restore = domain, mass_restore
        self.clamp_rho = clamp_rho
        self.noise = noise
        self.depth = depth
        self.rhs_req, self.cell_fn_req = rhs, cell_fn
        self.graph_req, self.bound_eig_req = graph, bound_eig
        self.info: dict = {}

    # ----------------------------------------------------------------------------------------- setup ----

    def _source(self) -> str:
        if self.hook is not None:
            return "hook"
        return str(self.m_stab)

    def _resolve_rhs(self) -> str:
        if self.rhs_req != "auto":
            return self.rhs_req
        return "fused" if fused_form_refusal(self.model) is None else "model"

    def _row_setup(self, h0, box, T: float, dt: float, kBT_noise: Optional[float],
                   kBT_mean: Optional[float] = None, present: Optional[torch.Tensor] = None) -> dict:
        """What ``rollout_imex`` builds before its time loop, for one row, by its own code; ``kBT_mean``, the mean
        of a ``kbt_field``, takes the place of ``kB T`` (and ``kBT_mean / kB`` of ``T``), as there. ``present``
        ``(n,)``: the row's ``bound_present``."""
        model, ndim = self.model, self.ndim
        real, cplx, fp64 = self.real, self.cplx, self.fp64
        device = h0.device
        if fp64:
            boxes = box.to(device=device, dtype=real).unsqueeze(0)
        else:
            boxes = box.unsqueeze(0).to(device)
        n = int(h0.shape[1])
        rho_bar = _imex._mean_density(h0, ndim)
        kBT = self.kB * float(T)
        t_kw = {"dtype": real} if fp64 else {}
        T_t = torch.tensor([float(T)], device=device, **t_kw)
        if kBT_mean is not None:
            kBT = kBT_mean
            T_t = torch.tensor([kBT / self.kB], device=device, **t_kw)
        ops = _imex._scheme_ops(model, h0, n, ndim, real, device)
        N = math.prod(ops.grid)
        ks = ops.k_axes(boxes)
        kmag = torch.sqrt(k_squared(ks))[:, 0]
        k2 = (kmag * kmag).unsqueeze(-1).unsqueeze(-1)
        W_k = model.kernel.w_hat(kmag)
        if self.stabiliser_hessian == "psd_local":
            _imex._check_kernel_psd(W_k)
        H_k, hessian = _imex._frozen_hessian(model, W_k, rho_bar, kBT, self.stabiliser_hessian)
        blocks = None if present is None else (present, self.bound_block_factor)
        ratios = {}
        M_s = _imex._frozen_mobility(model, h0, ops, T_t, rho_bar, n, ndim, self.m_stab, self.hook,
                                     self.bound_margin, None, 0, blocks, ratios)
        frac = filt = None
        amp = amp_floor = None
        if kBT_noise is not None:
            noise = self.noise
            filt = build_noise_filter(ops, boxes, noise["noise_mode"], noise["sigma_noise"])
            dV = float(boxes[0].prod()) / N
            if ndim == 2:
                dV = dV * self.depth
            amp = float(noise["noise_scale"]) * math.sqrt(2.0 * float(kBT_noise) / (dV * dt))
            frac = NOISE_EVAL_FRAC.get(noise["noise_eval"])
            if frac is not None:
                amp_floor = float(noise["predictor_floor"])
        A_inv, MH, A_pred_inv, MH_pred = _imex._operators(M_s, H_k, k2, dt, n, device, real, cplx, frac)
        row = dict(boxes=boxes, rho_bar=rho_bar, T_t=T_t, kBT=kBT, ks=ks, k2=k2, H_k=H_k, W_k=W_k,
                   hessian=hessian, blocks=blocks, ratios=ratios, M_s=M_s, filt=filt, amp=amp, frac=frac,
                   amp_floor=amp_floor, A_inv=A_inv, MH=MH, A_pred_inv=A_pred_inv, MH_pred=MH_pred, ops=ops)
        if self.source == _imex.BOUND:
            M_bar = _imex._mean_mobility(model, rho_bar, T_t, n, ndim)
            lam, lam_floored, V = _imex._floored_eigh(M_bar)
            row["W_white"] = (V * lam_floored.rsqrt()) @ V.T
            floored = not torch.equal(lam_floored, lam)
            if floored:
                M_f = (V * lam_floored) @ V.T
                row["M_ref"] = 0.5 * (M_f + M_f.T)
            else:
                row["M_ref"] = M_bar.to(torch.float64)
            row["floored"] = floored
            if present is not None:
                base = 0.5 * (row["M_ref"] + row["M_ref"].T)
                row["M_sym"], row["W_present"] = base, _imex._present_whitening(base[None], present[None])[0]
            row["M_bar"] = M_bar
        if self.rhs == "fused":
            row["W_fwd"], row["km"] = self._fused_row(h0, boxes)
        if kBT_noise is not None:
            masks = (ops.MX_ODD, ops.MY_ODD, getattr(ops, "MZ_ODD", None))[:ndim]
            row["km_noise"] = [k * msk for k, msk in zip(ks, masks)]
        return row

    def _fused_row(self, h0, boxes) -> tuple:
        """``(W, km)`` of :class:`FusedDrift` for one row ``h0`` ``(1, n, *half)`` in ``boxes`` ``(1, ndim)``: the
        kernel at the row's modes as the model's ``forward`` builds it (complex), and per axis the wavenumber times
        the axis's odd-order Nyquist mask."""
        model, ndim = self.model, self.ndim
        mops = model._cache.ops_for(h0.shape, h0.device)
        mks = mops.k_axes(boxes)
        mkmag = torch.sqrt(k_squared(mks))[:, 0]
        from aipf.functional.nonlocal_kernel import NonlocalKernel
        if isinstance(model, NonlocalKernel):
            Wm = model.kernel.w_hat(mkmag, grid=mops.grid, boxes=boxes)
        else:
            Wm = model.kernel.w_hat(mkmag)
        masks = (mops.MX_ODD, mops.MY_ODD, getattr(mops, "MZ_ODD", None))[:ndim]
        return Wm.to(self.cplx), [k * msk for k, msk in zip(mks, masks)]

    def _setup(self, rho_hat0, boxes, T, dt, generators):
        model, ndim = self.model, self.ndim
        B, n = int(rho_hat0.shape[0]), int(rho_hat0.shape[1])
        self.B, self.n = B, n
        self.device = rho_hat0.device
        Ts = _per_row(T, B, "T")
        dts = _per_row(dt, B, "dt")
        for v in dts:
            if not (v > 0.0 and math.isfinite(v)):
                raise ValueError(f"dt must be positive and finite in every row, got {dts}")
        noise = self.noise
        kBT_noise = [None] * B
        if noise is not None:
            kn = _per_row(noise["kBT_noise"], B, "noise['kBT_noise']")
            amp0 = [k * float(noise["noise_scale"]) for k in kn]
            zero = [a == 0.0 for a in amp0]
            if all(zero):
                noise = None
            elif any(zero):
                raise ValueError(
                    "SpeedUpSPDE: some rows have zero noise amplitude (kBT_noise * noise_scale = 0) and "
                    "others not; rollout_imex runs those rows deterministically, so give them a batch of "
                    "their own")
            else:
                kBT_noise = kn
        self.noisy = noise is not None
        if self.ndim == 2 and self.noisy and self.depth is None:
            check_depth(None, 2, True)
        if isinstance(boxes, torch.Tensor):
            box_rows = [boxes[b] for b in range(B)] if boxes.dim() == 2 else [boxes] * B
        else:
            box_rows = [torch.as_tensor(b) for b in boxes]
        if len(box_rows) != B:
            raise ValueError(f"boxes has {len(box_rows)} rows for a batch of {B}")
        if generators is None:
            generators = [None] * B
        generators = list(generators)
        if len(generators) != B:
            raise ValueError(f"generators has {len(generators)} entries for a batch of {B} rows")
        if self.noisy and B > 1 and any(g is None for g in generators):
            raise ValueError(
                "a noisy batch needs one torch.Generator per row: rows drawing from the one default "
                "generator would not see the stream rollout_imex gives each of them")
        if self.noisy and len({id(g) for g in generators if g is not None}) < \
                sum(g is not None for g in generators):
            raise ValueError(
                "a noisy batch needs a different torch.Generator in every row: rows sharing one would "
                "draw from it in turn, not see the stream rollout_imex gives each of them")
        self.gens = generators
        # the projection's lower bound as a device scalar (aipf.solve.projection reads it the same way)
        self.lo_t = torch.as_tensor(float(self.state_clamp), dtype=self.real, device=self.device)
        if self.state_proj == "domain":
            in_domain(torch.zeros(1, n, dtype=self.real), self.domain)    # raises as the projection would
            dom = self.domain
            kw = dict(dtype=self.real, device=self.device)
            self.dom_inner = torch.as_tensor(dom.inner, **kw)
            self.dom_outer = torch.as_tensor(dom.outer, **kw)
            if n == 2:                                                # the corners of the edge loop's trapezoid
                (inner_h, inner_k), (outer_h, outer_k) = dom.inner, dom.outer
                self.dom_verts = torch.tensor([(inner_h, 0.0), (outer_h, 0.0), (0.0, outer_k), (0.0, inner_k)], **kw)
                self.dom_verts_next = self.dom_verts.roll(-1, dims=0)
            if self.mass_restore == "headroom":
                check_state_projection("domain", UNDECLARED, self.domain, lo=float(self.state_clamp))
        elif self.state_proj == "floor" and self.mass_restore == "headroom":
            # rollout_imex's projection checks its floor on entry (aipf.solve.project_state)
            check_state_projection("floor", self.state_clamp, None)

        present = _imex._check_bound_present(self.bound_present, self.bound_block_factor, self.m_stab, n, B,
                                             self.device)
        self._keep = _imex._check_keep_modes(self.keep_modes, rho_hat0, model)
        self._fields = self._build_fields(Ts)
        rows = [self._row_setup(rho_hat0[b:b + 1], box_rows[b], Ts[b], dts[b], kBT_noise[b],
                                self._fields.kBT_mean, None if present is None else present[b])
                for b in range(B)]
        self.rows = rows
        r0 = rows[0]
        self.ops = r0["ops"]
        self.grid = tuple(int(g) for g in self.ops.grid)
        self.N = math.prod(self.grid)
        dev, real = self.device, self.real

        def cat(key):
            return torch.cat([r[key] for r in rows])

        self.boxes = cat("boxes")
        self.T_t = cat("T_t")
        self.kBT_t = model.kB * self.T_t if hasattr(model, "kB") else self.kB * self.T_t
        self.rho_bar = torch.stack([r["rho_bar"] for r in rows])          # (B, n)
        self.H_k = cat("H_k")
        self.dts = dts
        self.dt = _row_tensor(dts, B, ndim + 2, real, dev)                # for (B, *half, n, 1)
        self.dtk2 = (torch.cat([float(d) * r["k2"] for d, r in zip(dts, rows)]))
        self.M_s = torch.stack([r["M_s"] for r in rows])                  # (B, n, n)
        # the operators keep the memory layout rollout_imex's own have (torch.linalg.inv returns its matrices
        # column-major): a batched matrix product picks its kernel, and so its rounding, by the layout
        self.A_inv, self.MH = _cat_keep_layout([r["A_inv"] for r in rows]), _cat_keep_layout([r["MH"] for r in rows])
        self.frac = r0["frac"]
        if self.frac is not None:
            self.A_pred_inv = _cat_keep_layout([r["A_pred_inv"] for r in rows])
            self.MH_pred = _cat_keep_layout([r["MH_pred"] for r in rows])
            self.fdt = _row_tensor([self.frac * d for d in dts], B, ndim + 2, real, dev)
            self.fdt_c = _row_tensor([self.frac * d for d in dts], B, ndim + 1, real, dev)
            self.amp_floor = r0["amp_floor"]
        if self.noisy:
            self.filt = None if r0["filt"] is None else cat("filt")
            amps = [r["amp"] for r in rows]
            self.amp = _row_tensor(amps, B, ndim + 2, real, dev)
            self.km_noise = [torch.cat([r["km_noise"][d] for r in rows]) for d in range(ndim)]
        if self.source == _imex.BOUND:
            self.W_white = torch.stack([r["W_white"] for r in rows])      # (B, n, n) float64
            self.M_ref = torch.stack([r["M_ref"] for r in rows])          # (B, n, n) float64
            for b, r in enumerate(rows):
                if r["floored"]:
                    _LOG.warning("m_stab='bound', row %d: M(rho_bar) has its eigenvalues floored; M_s is "
                                 "built from the floored matrix at every refresh", b)
        self._present = present                                           # (B, n) or None
        if present is not None:
            self._all_present = present.all(-1)
            self._M_sym = torch.stack([r["M_sym"] for r in rows])         # (B, n, n) float64, both
            self._W_present = torch.stack([r["W_present"] for r in rows])
        self.dc_mask = _dc_mask(rho_hat0.shape[-ndim:], ndim, dev)
        # the per-cell flux and noise products and the per-mode products of the update: the generated kernels
        # where the rules take them (fused path only; the model's right-hand side keeps the batched products and
        # the update's torch expressions, its noise and its steps bit for bit rollout_imex's)
        if self.rhs == "fused":
            self.matrix_ops, self.matrix_ops_why = cell_matrix.matrix_ops_rule(n, ndim, real, dev)
            self.mode_ops, self.mode_ops_why = mode_update.mode_ops_rule(n, ndim, real, dev)
        else:
            self.matrix_ops, self.matrix_ops_why = "torch", (
                "rhs='model': the noise factor keeps the batched cholesky_ex and einsum products of rollout_imex")
            self.mode_ops, self.mode_ops_why = "torch", (
                "rhs='model': the update keeps the torch expressions of rollout_imex")
        # the kernels read the operators stored real (half the memory): each is built from a real dtL, so its
        # imaginary part is zero, which real_operator checks once here
        self.real_ops = False
        if self.mode_ops == "kernel":
            names = ["A_inv", "MH"] + (["A_pred_inv", "MH_pred"] if self.frac is not None else [])
            stored = {k: real_if_real(getattr(self, k)) for k in names}
            if not any(t.is_complex() for t in stored.values()):
                self.real_ops = True
                for k, t in stored.items():
                    setattr(self, k, t)
            del stored
        self._noise_fail = cell_matrix.CellFailures.empty(B, dev)
        self._cell_slots = None
        if self.rhs == "fused":
            centre = getattr(model, "kernel_centre", None)
            self.drift = FusedDrift(self.ops, cat("W_fwd"),
                                    [torch.cat([r["km"][d] for r in rows]) for d in range(ndim)],
                                    None if centre is None else centre.to(device=dev, dtype=real),
                                    self.dc_mask, self.matrix_ops, self.mode_ops)
            if self.noisy and all(torch.equal(a, b) for a, b in zip(self.km_noise, self.drift.km)):
                # the noise's wavenumbers are the drift's (both the scheme's grid): one copy
                self.km_noise = self.drift.km
        # what the rows' setup built and the batch now holds concatenated (the per-row operators, kernels and
        # wavenumbers) is not kept twice; a row keeps what rollout_imex's own refresh reads
        for r in rows:
            for k in ("A_inv", "MH", "A_pred_inv", "MH_pred", "W_fwd", "km", "km_noise", "filt", "boxes",
                      "ks", "M_s", "W_white", "M_ref", "M_bar", "M_sym", "W_present"):
                r.pop(k, None)
        # device-side checks: the first step (1-based; 0 = never) at which each one failed, per row, and
        # what the message needs
        self._kinds = _CHECKS + (_STOP_CHECKS if self.stops else ())
        self.fail_step = {k: torch.zeros(B, dtype=torch.int64, device=dev) for k in self._kinds}
        self.fail_val = {k: torch.zeros(B, 2, dtype=torch.float64, device=dev) for k in self._kinds}
        self.stopped = torch.zeros(B, dtype=torch.bool, device=dev) if self.stops else None
        self._refusals: Dict[int, str] = {}
        self.step_t = torch.zeros((), dtype=torch.int64, device=dev)
        self.r_used_max = torch.zeros(B, dtype=torch.float64, device=dev)
        # bound_present: the largest ratio of the present species and the largest factor, the setup's freeze included
        self.r_present_max = self.r_block_max = None
        if present is not None:
            self.r_present_max = torch.tensor([r["ratios"]["r_present"] for r in rows], dtype=torch.float64, device=dev)
            if self.bound_block_factor:
                self.r_block_max = torch.tensor([r["ratios"]["r_block"] for r in rows], dtype=torch.float64,
                                                device=dev)

    def _keep_for_refresh(self, eager: bool, batched: bool) -> None:
        """Free what no refresh of this run reads: the batched refresh reads ``H_k`` and ``dt k^2``, rollout_imex's
        own refresh (``eager``) each row's ``H_k``, ``W(k)`` and ``k^2``."""
        if not batched:
            self.H_k = self.dtk2 = None
        if not eager:
            for r in self.rows:
                for k in ("H_k", "W_k", "k2"):
                    r.pop(k, None)

    def _build_fields(self, Ts: Sequence[float]) -> _Fields:
        """The run's :class:`_Fields` from the validated fields, in ``rollout_imex``'s order: per row the noise's
        scale ``sqrt(kbt / (kB T_b))`` at the row's own ``T`` (noisy runs), then the mean ``kBT``."""
        kbt, V = self._field_inputs
        out = _Fields(kbt=kbt, v=V)
        B, n, ndim = self.B, self.n, self.ndim
        if kbt is not None:
            if self.noisy:
                out.w_scale = torch.stack([torch.sqrt(kbt / (self.kB * float(T))) for T in Ts]) \
                    .view(B, 1, 1, *kbt.shape)
            out.kBT_mean = float(kbt.mean(dtype=torch.float64))
            out.kbt_cells = kbt.reshape(-1).contiguous()
            out.checksum["kbt"] = float(kbt.sum(dtype=torch.float64))
        if V is not None:
            v_cells = V.permute(*range(1, ndim + 1), 0).reshape(-1, n)        # as pointwise_fields lays it out
            out.v_rows = (v_cells if B == 1 else v_cells.repeat(B, 1)).contiguous()
            out.checksum["v"] = float(V.sum(dtype=torch.float64))
        return out

    # ------------------------------------------------------------------------------------ the checks ----

    def _flag(self, kind: str, bad: torch.Tensor, v0=None, v1=None) -> None:
        """Record ``bad`` ``(B,)`` at the current step for rows that have not failed ``kind`` yet; a row that has
        stopped is ignored."""
        if self.stops:
            bad = bad & ~self.stopped
        new = bad & (self.fail_step[kind] == 0)
        self.fail_step[kind].copy_(torch.where(new, self.step_t, self.fail_step[kind]))
        vals = []
        for v in (v0, v1):
            if v is None:
                vals.append(torch.zeros(self.B, dtype=torch.float64, device=self.device))
            else:
                vals.append(v.to(torch.float64).reshape(self.B))
        v = torch.stack(vals, -1)
        self.fail_val[kind].copy_(torch.where(new.unsqueeze(-1), v, self.fail_val[kind]))

    def _stop_failed(self, h: torch.Tensor) -> torch.Tensor:
        """``on_failure="stop_row"``, after a step gave ``h``: a row that failed a check of this step, or whose ``h`` is
        not finite, stops and keeps the state from before the step, as does every row that has stopped earlier."""
        self._flag("state_nonfinite", ~torch.isfinite(h).flatten(1).all(-1))
        self.stopped.copy_(torch.stack([s > 0 for s in self.fail_step.values()]).any(0))
        return torch.where(self.stopped.view((self.B,) + (1,) * (self.ndim + 1)), self.state, h)

    def _projected(self, h: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        """The state after the projection took ``h`` to ``new``. With ``on_failure="stop_row"`` a row whose ``new`` is
        not finite (the density of a finite ``h`` can overflow) stops and keeps ``h``, not the state before the step."""
        if not self.stops:
            return new
        bad = ~torch.isfinite(new).flatten(1).all(-1)
        self._flag("state_nonfinite", bad)
        self.stopped.logical_or_(bad)
        return torch.where(bad.view((self.B,) + (1,) * (self.ndim + 1)), h, new)

    def _stop_on_host(self, b: int, kind: str, step: int, message: str) -> None:
        """Stop row ``b``, which failed ``kind`` on the host before ``step`` ran."""
        self.fail_step[kind][b] = step
        self.stopped[b] = True
        self._refusals[b] = message

    def _failures(self) -> List[tuple]:
        """``(step, order of the check, row, kind, v0, v1)`` of everything recorded so far, earliest step first, then
        ``rollout_imex``'s order within a step, then the row (one host sync where nothing was recorded)."""
        steps = torch.stack([self.fail_step[k] for k in self._kinds])          # (K, B)
        if not bool((steps > 0).any()):
            return []
        steps = steps.tolist()
        vals = [self.fail_val[k].tolist() for k in self._kinds]
        return sorted((steps[i][b], i, b, kind, *vals[i][b])
                      for i, kind in enumerate(self._kinds) for b in range(self.B) if steps[i][b] > 0)

    def _raise_failures(self) -> None:
        """Raise the first recorded failure; with ``on_failure="stop_row"`` only one that is no result of its row: an
        eigenvalue solve that did not converge, or a finite ``k = 0`` mode that moved."""
        for s, _, b, kind, v0, v1 in self._failures():
            if not self.stops or kind == "eig_unconverged" or (kind == "dc_moved" and v0 == 0.0):
                raise self._failure(s, b, kind, v0, v1)

    def _row_failures(self) -> List[Optional[dict]]:
        """``info["failures"]``: per row ``None``, or the step, the kind and the message of what stopped it."""
        out: List[Optional[dict]] = [None] * self.B
        for s, _, b, kind, v0, v1 in self._failures():
            if out[b] is None:
                out[b] = {"step": s, "kind": kind, "message": str(self._failure(s, b, kind, v0, v1))}
        return out

    def _failure(self, s: int, b: int, kind: str, v0: float, v1: float) -> Exception:
        """The error of a failed check ``kind`` in row ``b`` at step ``s``, with ``rollout_imex``'s message."""
        where = f" [SpeedUpSPDE: row {b}, step {s}]"
        if b in self._refusals:
            return ValueError(self._refusals[b] + where)
        if kind == "state_nonfinite":
            return ValueError("the state after the step is non-finite" + where)
        if kind == "dc_moved" and v0 != 0.0:
            return ValueError(
                "m_stab='bound': M(rho_bar), the mobility at the mean density, is non-finite: the state's "
                "k = 0 mode is" + " non-finite" + where)
        if kind == "dc_moved":
            return NotImplementedError(
                "SpeedUpSPDE: the k = 0 mode moved, where rollout_imex would rebuild the local Hessian at "
                "the new rho_bar before refreshing M_s; roll this run out with rollout_imex" + where)
        if kind == "cells_nonfinite":
            return ValueError(
                f"m_stab='bound': the mobility is non-finite at {int(v0)} of {self.N} cells (a "
                f"non-finite state, or a mobility undefined there); r cannot bound it" + where)
        if kind == "ratio_nonfinite":
            return ValueError(
                f"m_stab='bound': r, the cells' largest generalised eigenvalue against M(rho_bar), is "
                f"non-finite (max {v0!r})" + where)
        if kind == "ms_nonfinite":
            return ValueError(
                f"m_stab='bound': M_s = {self.bound_margin!r} * {v0!r} * M(rho_bar) is non-finite in "
                f"{self.real}" + where)
        if kind == "eig_unconverged":
            return RuntimeError(
                f"SpeedUpSPDE: the batched Jacobi eigenvalue solve of m_stab='bound' left an off-diagonal "
                f"residual {v0!r} (relative) at a cell; use bound_eig='exact'" + where)
        if kind == "inv_singular":
            return torch.linalg.LinAlgError(
                f"linalg.inv: (Batch element {int(v0)}): The diagonal element {int(v1)} is zero, the "
                f"inversion could not be completed because the input matrix is singular." + where)
        return torch.linalg.LinAlgError(noise_factor_message(int(v0), int(v1), b, s, kind == "chol_pred"))

    # ---------------------------------------------------------------------------------- the pieces ----

    def _mobility(self, rho):
        return self.model.mobility(rho, self.T_t)

    def _operators(self, M_s):
        """``rollout_imex``'s ``_operators`` for every row at once; ``M_s`` ``(B, n, n)``."""
        n, real, cplx = self.n, self.real, self.cplx
        if self.B == 1:
            E = torch.einsum("ij,...jk->...ik", M_s[0], self.H_k)
        else:
            E = torch.einsum("bij,b...jk->b...ik", M_s, self.H_k)
        dtL = self.dtk2 * E
        eye = _imex._identity(n, self.device, real)
        # stored as the engine keeps them: real for the per-mode kernels (dtL is real), else complex
        store = (lambda t: t) if self.real_ops else (lambda t: t.to(cplx))
        A_inv = store(self._inverse(eye + dtL))
        MH = store(dtL)
        if self.frac is None:
            return A_inv, MH, None, None
        A_pred_inv = store(self._inverse(eye + self.frac * dtL))
        return A_inv, MH, A_pred_inv, store(self.frac * dtL)

    def _inverse(self, A):
        if A.shape[-1] == 2:
            return _imex._inverse(A)
        n = int(A.shape[-1])
        if A.numel() // (n * n) <= CELL_CHUNK:
            inv, info = torch.linalg.inv_ex(A)            # rollout_imex's call on rollout_imex's input layout
        else:
            inv, info = _chunked(torch.linalg.inv_ex, A.reshape(-1, n, n))
            inv = inv.view(A.shape)
        bad = (info != 0).view(self.B, -1)
        first = torch.argmax(bad.to(torch.int32), -1)
        code = torch.gather(info.view(self.B, -1), 1, first.unsqueeze(1)).squeeze(1)
        self._flag("inv_singular", bad.any(-1), first, code)
        return inv

    def _bound_from_cells(self, M):
        """``M_s`` of ``m_stab="bound"`` for every row from the cells' mobility ``M`` ``(B, n, n, *grid)``;
        the checks of ``_bound_stabiliser`` go to the device flags."""
        B, n, ndim = self.B, self.n, self.ndim
        cells = M.permute(*MATRIX_LAST[ndim]).reshape(B, -1, n, n)
        finite = torch.isfinite(cells).flatten(2).all(-1)                      # (B, N)
        nbad = (~finite).sum(-1)
        self._flag("cells_nonfinite", nbad > 0, nbad)
        cells64 = cells.detach().to(torch.float64)
        if B == 1:
            # rollout_imex's own expression: (n, n) @ (N, n, n) @ (n, n), whose second product folds the cells
            # into one matrix product
            W0 = self.W_white[0]
            C = (W0 @ cells64[0] @ W0).unsqueeze(0)
        else:
            W = self.W_white                                                   # (B, n, n)
            C = (W.unsqueeze(1) @ cells64).reshape(B, -1, n) @ W
            C = C.view(B, -1, n, n)
        lam, res = largest_eigenvalue(0.5 * (C + C.transpose(-1, -2)), self.eig_method)  # (B, N)
        r_raw = lam.amax(-1)
        rfin = torch.isfinite(lam).all(-1)
        self._flag("ratio_nonfinite", ~rfin & (nbad == 0), r_raw)
        self._flag("eig_unconverged", (res > _JACOBI_RES_TOL).any(-1) & rfin, res.amax(-1))
        r_used = r_raw.clamp(min=1.0)
        if not self.stops:
            self.r_used_max.copy_(torch.maximum(self.r_used_max, r_used))
        M_s = ((self.bound_margin * r_used).view(B, 1, 1) * self.M_ref).to(self.real)
        blocks = []
        if self._present is not None:
            M_blocks, blocks = self._bound_blocks(cells64, r_used, rfin)
            M_s = torch.where(self._all_present.view(B, 1, 1), M_s, M_blocks)
        msfin = torch.isfinite(M_s).flatten(1).all(-1)
        if self.stops:
            self._record_max(self.r_used_max, r_used, msfin)
        for largest, value in blocks:
            self._record_max(largest, value, msfin)
        self._flag("ms_nonfinite", ~msfin & rfin & (nbad == 0), r_used)
        return M_s

    def _bound_blocks(self, cells64, r_used, rfin) -> tuple:
        """``M_s`` of ``bound_present`` for every row (:func:`aipf.rollout.imex._block_ratios`), and what the largest
        ratios are updated with: ``[(buffer, value (B,)), ...]``."""
        B, n = self.B, self.n

        def ratios(W, cells):
            if B == 1:                                                     # rollout_imex's expression, for its bits
                C = W[:, None] @ cells @ W[:, None]
            else:                                                          # W C W, transposed: one product per row
                C = (cells.reshape(B, -1, n) @ W).view(B, -1, n, n)
                C = (C.transpose(-1, -2).reshape(B, -1, n) @ W).view(B, -1, n, n)
            lam, res = largest_eigenvalue(0.5 * (C + C.transpose(-1, -2)), self.eig_method)
            self._flag("eig_unconverged", (res > _JACOBI_RES_TOL).any(-1) & rfin, res.amax(-1))
            return lam

        r_p, M_b, factor = _imex._block_ratios(self._M_sym, self.W_white, cells64, r_used, self._present,
                                               self.bound_block_factor, self._W_present, ratios)
        out = [(self.r_present_max, torch.where(self._all_present, r_used, r_p))]
        scale = self.bound_margin
        if factor is not None:
            scale = (self.bound_margin * factor).view(B, 1, 1)
            out.append((self.r_block_max, torch.where(self._all_present, torch.ones_like(factor), factor)))
        return (scale * M_b).to(self.real), out

    def _record_max(self, largest, value, good) -> None:
        """``largest = max(largest, value)`` in the rows ``good`` that have not stopped."""
        if self.stops:
            good = good & ~self.stopped
        largest.copy_(torch.where(good, torch.maximum(largest, value), largest))

    def _refresh_batched(self, M):
        """Re-freeze ``M_s`` for every row from the cells' mobility and rebuild the operators in place."""
        dc = self.state[DC[self.ndim]].real                                    # (B, n)
        moved = (dc != self.rho_bar).any(-1)
        self._flag("dc_moved", moved, (~torch.isfinite(dc)).any(-1))
        M_s = self._bound_from_cells(M)
        A_inv, MH, A_pred_inv, MH_pred = self._operators(M_s)
        self.M_s.copy_(M_s)
        self.A_inv.copy_(A_inv)
        self.MH.copy_(MH)
        if self.frac is not None:
            self.A_pred_inv.copy_(A_pred_inv)
            self.MH_pred.copy_(MH_pred)

    def _refresh_eager(self, step: int) -> None:
        """``rollout_imex``'s refresh for every row, by its own functions (host syncs allowed). With
        ``on_failure="stop_row"`` a stopped row is skipped, and a refusal stops its row."""
        model, ndim, n = self.model, self.ndim, self.n
        stopped = self.stopped.tolist() if self.stops else [False] * self.B
        for b, row in enumerate(self.rows):
            if stopped[b]:
                continue
            h = self.state[b:b + 1]
            now = _imex._mean_density(h, ndim)
            if not torch.equal(now, row["rho_bar"]):
                row["rho_bar"] = now
                row["H_k"], row["hessian"] = _imex._frozen_hessian(model, row["W_k"], now, row["kBT"],
                                                                   self.stabiliser_hessian)
                if self.H_k is not None:
                    self.H_k[b:b + 1].copy_(row["H_k"])
                self.rho_bar[b].copy_(now)
            ratios = {}
            try:
                M_s = _imex._frozen_mobility(model, h, row["ops"], row["T_t"], row["rho_bar"], n, ndim,
                                             self.m_stab, self.hook, self.bound_margin, None, step, row["blocks"],
                                             ratios)
            except _imex.StabiliserRefused as exc:
                if not self.stops:
                    raise
                self._stop_on_host(b, "refused", step + 1, str(exc))
                continue
            except torch.linalg.LinAlgError as exc:            # on the CPU, a solve handed a non-finite matrix raises
                if not self.stops or self._solvable(row, h):
                    raise
                self._stop_on_host(b, "refused", step + 1, f"M_s from {self.source!r}: the mobility, or its ratio to "
                                                           f"M(rho_bar), is non-finite ({exc})")
                continue
            try:
                A_inv, MH, A_pred_inv, MH_pred = _imex._operators(
                    M_s, row["H_k"], row["k2"], self.dts[b], n, self.device, self.real, self.cplx, self.frac)
            except torch.linalg.LinAlgError as exc:            # a singular operator, which has no inverse
                if not self.stops:
                    raise
                self._stop_on_host(b, "inv_singular", step + 1, str(exc))
                continue
            for largest, key in ((self.r_present_max, "r_present"), (self.r_block_max, "r_block")):
                if largest is not None:
                    largest[b].clamp_(min=ratios[key])
            if self.real_ops:
                # rollout_imex's operators are a real dtL made complex: their real parts are the operators
                A_inv, MH = A_inv.real, MH.real
                if self.frac is not None:
                    A_pred_inv, MH_pred = A_pred_inv.real, MH_pred.real
            self.M_s[b].copy_(M_s)
            self.A_inv[b:b + 1].copy_(A_inv)
            self.MH[b:b + 1].copy_(MH)
            if self.frac is not None:
                self.A_pred_inv[b:b + 1].copy_(A_pred_inv)
                self.MH_pred[b:b + 1].copy_(MH_pred)

    def _solvable(self, row: dict, h) -> bool:
        """Whether the matrices that a freeze of ``M_s`` from the row's state ``h`` takes eigenvalues of are finite: the
        cells' mobility, for ``"bound"`` whitened with ``M(rho_bar)``."""
        n, ndim = self.n, self.ndim
        cells = self.model.mobility(row["ops"].irfft(h * self.N), row["T_t"]).permute(*MATRIX_LAST[ndim])
        if self.source == _imex.BOUND:
            M_bar = _imex._mean_mobility(self.model, row["rho_bar"], row["T_t"], n, ndim)
            _, lam, V = _imex._floored_eigh(M_bar)
            W = (V * lam.rsqrt()) @ V.T
            cells = W @ cells.to(torch.float64) @ W
            cells = 0.5 * (cells + cells.transpose(-1, -2))                # as the solver gets it: the sum can overflow
        return bool(torch.isfinite(cells).all())

    def _draw(self):
        ws = [torch.randn((1, self.n, self.ndim, *self.grid), generator=g, device=self.device,
                          dtype=self.real) for g in self.gens]
        return ws[0] if self.B == 1 else torch.cat(ws)

    def _zeta(self, M, w, kind: str):
        """``amp L w``, ``L L^T = M + 1e-12 I`` per cell, ``w`` the raw draw times a ``kbt_field``'s per-cell factor
        where one is given (in the products, as rollout_imex scales its draw); ``M`` ``(B, n, n, *grid)``; a failed
        factor flagged as ``kind``."""
        out = noise_output(M, w, self.amp, self.matrix_ops)
        cell_matrix.cell_noise(M, w, self.amp, out, self._noise_fail, self.matrix_ops, scale=self._fields.w_scale)
        self._flag_noise_factor(kind)
        return out

    def _flag_noise_factor(self, kind: str) -> None:
        """Record what the last noise factor reported (:attr:`_noise_fail`) as check ``kind``."""
        fail = self._noise_fail
        self._flag(kind, fail.first >= 0, fail.first, fail.code)

    def _noise_div_hat(self, zeta):
        """``aipf.rollout.noise.noise_div_hat`` for every row, out of place."""
        ops, N, ndim = self.ops, self.N, self.ndim
        z_hat = [ops.rfft(zeta[:, :, d]) / N for d in range(ndim)]
        return self._noise_div_from_hat(z_hat)

    def _noise_div_from_hat(self, z_hat):
        km = self.km_noise
        acc = km[0] * z_hat[0]
        for d in range(1, self.ndim):
            acc = acc + km[d] * z_hat[d]
        n_hat = 1j * acc
        if self.filt is not None:
            n_hat = n_hat * self.filt
        return torch.where(self.dc_mask, torch.zeros((), dtype=n_hat.dtype, device=n_hat.device), n_hat)

    def _hermitianize(self, h):
        ops, N = self.ops, self.N
        dc = h[DC[self.ndim]].real.to(h.dtype)                                 # (B, n), Im = 0
        out = ops.rfft(ops.irfft(h * N)).div_(N)
        return torch.where(self.dc_mask, dc.view(self.B, self.n, *(1,) * self.ndim), out)

    def _nearest_on_domain(self, p):
        """``project_trust_domain``'s projection of every row of ``p`` ``(B, C, n)``: its edge loop for two species,
        same formulas, and :func:`aipf.solve.trust_domain.nearest_in_domain`, the function it calls, otherwise."""
        if self.n != 2:
            return nearest_in_domain(p, self.dom_inner, self.dom_outer)
        a, b = self.dom_verts, self.dom_verts_next
        best_d = best_q = None
        for i in range(4):
            ai, bi = a[i], b[i]
            ab = bi - ai
            t = ((p - ai) @ ab / (ab @ ab)).clamp(0.0, 1.0)
            q = ai + t.unsqueeze(-1) * ab
            d = ((p - q) ** 2).sum(-1)
            if best_d is None:
                best_d, best_q = d, q
            else:
                better = d < best_d
                best_d = torch.where(better, d, best_d)
                best_q = torch.where(better.unsqueeze(-1), q, best_q)
        return best_q

    def _in_domain(self, rho):
        """:func:`aipf.solve.trust_domain.in_domain` (no ``T_range``: the projection runs at fixed ``T``) with
        the corners on the device already, so that nothing is copied from the host inside a step."""
        nonneg = (rho >= 0.0).all(dim=-1)
        inside_inner_edge = (rho / self.dom_inner).sum(dim=-1) >= 1.0
        inside_outer_edge = (rho / self.dom_outer).sum(dim=-1) <= 1.0
        return nonneg & inside_inner_edge & inside_outer_edge

    def _projects(self) -> bool:
        """Whether the run has a state projection (the floor at ``state_clamp <= 0`` has none)."""
        return not (self.state_proj == "floor" and float(self.state_clamp) <= 0.0)

    def _project(self, h):
        """``rollout_imex``'s state projection for every row, the early exit a per-row mask."""
        if not self._projects():
            return h
        return self._project_rest(h, [self._project_test(h)])

    def _project_test(self, h):
        """One pass's admissibility test of the state projection on ``h``: ``(rho_r, flat, inside, ok)``, the real
        state, for the domain projection its cells by species and which of them lie inside the domain (else
        ``None``), and ``ok`` ``(B,)``, the rows that pass."""
        sp, mr, ndim, B, n = self.state_proj, self.mass_restore, self.ndim, self.B, self.n
        rho_r = self.ops.irfft(h * self.N)
        flat = inside = None
        if sp == "domain":
            flat = rho_r.permute(*CHANNEL_LAST[ndim]).reshape(B, -1, n)
            inside = self._in_domain(flat)                                      # (B, C)
            ok = inside.all(-1)
            if mr == "headroom":
                ok = ok & (rho_r >= self.lo_t).flatten(1).all(-1)
        elif mr == "shift":
            ok = (rho_r >= float(self.state_clamp)).flatten(1).all(-1)
        else:
            ok = (rho_r >= self.lo_t).flatten(1).all(-1)
        if self.stops:
            ok = ok | self.stopped
        return rho_r, flat, inside, ok

    def _project_rest(self, h, test: list):
        """The state projection of ``h`` after its first pass's test (:meth:`_project_test`), handed over in the
        one-entry list ``test``, which this empties (so that the caller keeps no reference to the test's tensors):
        the first pass's projected state, then the other passes. A row that passed a test keeps its state from then
        on, bit for bit."""
        mr, ndim, B, n, N = self.mass_restore, self.ndim, self.B, self.n, self.N
        ops, grid = self.ops, self.grid
        cell = (B,) + (1,) * (ndim + 1)
        dc = h[DC[ndim]]                                                       # (B, n)
        dc_full = dc.view(B, n, *(1,) * ndim)
        target = dc.real
        active = torch.ones(B, dtype=torch.bool, device=h.device)
        lo = float(self.state_clamp)
        for i in range(STATE_PROJ_ITERS):
            rho_r, flat, inside, ok = test.pop() if i == 0 else self._project_test(h)
            if self.state_proj == "domain":
                p = torch.where(inside.unsqueeze(-1), flat, self._nearest_on_domain(flat))
                p = p.reshape(B, *grid, n).permute(*CHANNEL_SECOND[ndim])
                if mr == "headroom":
                    p = p.clamp(min=self.lo_t)
            elif mr == "shift":
                p = rho_r.clamp(min=lo)
            else:
                p = rho_r.clamp(min=self.lo_t)
            if mr == "headroom":
                p = self._restore_mass(p, target, self.lo_t)
            active = active & ~ok
            new = ops.rfft(p) / N
            new = torch.where(self.dc_mask, dc_full, new)
            h = torch.where(active.view(cell), new, h)
            rho_r = flat = inside = ok = p = new = None   # this pass's tensors go before the next test
        return h

    def _restore_mass(self, rho_r, target, lo):
        """:func:`aipf.solve.projection.restore_mass` with every row's means taken on that row alone."""
        ndim = self.ndim
        dims = (-3, -2, -1) if ndim == 3 else (-2, -1)
        cell = (Ellipsis,) + (None,) * ndim
        mean = torch.cat([rho_r[b:b + 1].mean(dim=dims) for b in range(self.B)])
        d = target - mean
        head = (rho_r - lo).clamp(min=0.0)
        head_mean = torch.cat([head[b:b + 1].mean(dim=dims) for b in range(self.B)])
        tiny = torch.finfo(rho_r.dtype).tiny
        frac = (d.clamp(max=0.0) / head_mean.clamp(min=tiny)).clamp(min=-1.0)
        return rho_r + d.clamp(min=0.0)[cell] + frac[cell] * head

    def _cell_kw(self) -> dict:
        """The keywords a per-cell function is called with besides ``(rho, kBT, T)``: ``cell_kbt``, the per-cell
        ``kBT`` of a ``kbt_field`` (:attr:`_Fields.kbt_cells`), only where one is given, so that a function
        without that keyword is called as before."""
        k = self._fields.kbt_cells
        return {} if k is None else {"cell_kbt": k}

    def _run_cell_slots(self) -> Optional[torch.Tensor]:
        """The per-cell slots of a ``kbt_field`` built once for the run, where the step's per-cell function takes
        them (``cell_slots``, :meth:`aipf.rollout.cell_kernels.CellFn.cell_slots`): the field is the same at every
        step, so its slots are too. ``None`` otherwise (the function is handed ``cell_kbt``)."""
        k = self._fields.kbt_cells
        build = getattr(self.cell_fn, "cell_slots", None)
        if k is None or self.rhs != "fused" or not callable(build):
            return None
        return build(k)

    def _cells(self, cell_fn, rho):
        """``(mu_loc, M)`` of the fused path's per-cell function on ``rho`` with the fields, as ``rollout_imex``'s
        pointwise ``mu`` reads them: the per-cell ``kBT`` handed to it as ``cell_kbt`` (:meth:`_cell_kw`; the
        model's functions and the cell kernel take it alike), or the run's slots of it
        (:meth:`_run_cell_slots`) to the step's function where it takes them, then ``v_ext`` added to its
        ``mu_loc`` out of place, a separately rounded add."""
        f = self._fields
        slots = self._cell_slots
        kw = {"cell_slots": slots} if slots is not None and cell_fn is self.cell_fn else self._cell_kw()
        mu, M = cell_fn(rho, self.kBT_t, self.T_t, **kw)
        if f.v_rows is not None:
            # (B * ncell, n) cells by species, seen as (B, n, *grid): the layout of the model's own mu_loc
            mu = mu + f.v_rows.view(self.B, *self.grid, self.n).permute(*CHANNEL_SECOND[self.ndim])
        return mu, M

    def _forward_fields(self):
        """The context the model's forward reads the fields in, as on ``rhs="model"`` (a no-op without fields)."""
        if not self._field_names:
            return nullcontext()
        return _imex.pointwise_fields(self.model, self.state, *self._field_inputs, self.real, rows=self.B)

    def _step(self, refresh: bool) -> torch.Tensor:
        """One step from ``self.state`` up to the state projection (Hermitian already); ``refresh``: re-freeze
        ``M_s`` (batched bound) first."""
        if self.rhs != "fused":
            return self._step_model(refresh)
        ops, N, ndim, drift, mode = self.ops, self.N, self.ndim, self.drift, self.mode_ops
        h = self.state
        rho = ops.irfft(h * N)
        mu, M = self._cells(self.cell_fn, rho)
        if M is None:
            M = self._mobility(rho)
        del rho
        if refresh:
            self._refresh_batched(M)
        # the update A_inv (h + dt F + MH h + dt n) from the forward transforms of the flux (and of the noise
        # field), each divided by N in place (mode_update.imex_update: one kernel per mode, or the torch
        # expressions)
        if not self.noisy:
            fh = ops.rfft(drift.flux(h, mu, M)).div_(N)
            del mu, M
            new = mode_update.imex_update(h, fh, drift.km, None, None, self.dc_mask, self.MH, self.A_inv, self.dt,
                                          None, mode, noise=False)
            return self._hermitianize(new)
        w = self._draw()
        if self.frac is None:
            # Ito: the flux and the noise field written into one buffer (the generated kernels read M once for
            # both), which one transform takes
            JZ = drift.flux_and_noise(h, mu, M, w, self.amp, None, self._noise_fail, scale=self._fields.w_scale)
            del mu, M, w
            self._flag_noise_factor("chol")
            fh = ops.rfft(JZ)
            del JZ
            fh.div_(N)
        else:
            # a noise_eval predictor: the flux's transform, the predicted state from it and the noise at the start
            # of the step, the noise field at the predicted state's mobility; both transforms into one buffer
            fh = torch.empty((self.B, self.n, 2 * ndim, *h.shape[2:]), dtype=self.cplx, device=self.device)
            torch.div(ops.rfft(drift.flux(h, mu, M)), N, out=fh[:, :, :ndim])
            del mu
            zeta0 = self._zeta(M, w, "chol")
            del M
            n0_hat = self._noise_div_hat(zeta0)
            del zeta0
            star = mode_update.imex_update(h, fh, drift.km, None, None, self.dc_mask, self.MH_pred, self.A_pred_inv,
                                           self.fdt, None, mode, noise=False)
            rho_amp = ops.irfft((star + self.fdt_c * n0_hat) * N)
            del star, n0_hat
            M_amp = self._mobility(rho_amp.clamp(min=self.amp_floor))
            del rho_amp
            zeta = self._zeta(M_amp, w, "chol_pred")
            del M_amp, w
            for d in range(ndim):
                torch.div(ops.rfft(zeta[:, :, d]), N, out=fh[:, :, ndim + d])
            del zeta
        new = mode_update.imex_update(h, fh, drift.km, self.km_noise, self.filt, self.dc_mask, self.MH, self.A_inv,
                                      self.dt, None, mode, noise=True)
        del fh
        return self._hermitianize(new)

    def _step_model(self, refresh: bool) -> torch.Tensor:
        """:meth:`_step` on the model's right-hand side: its forward, rollout_imex's noise and update."""
        ops, N, ndim = self.ops, self.N, self.ndim
        h = self.state
        rho = None
        M = None
        if refresh or self.noisy:
            rho = ops.irfft(h * N)
            M = self._mobility(rho)
        if refresh:
            self._refresh_batched(M)
        F_hat = self.model(h, self.boxes, self.T_t)
        to_last, to_second = CHANNEL_LAST[ndim], CHANNEL_SECOND[ndim]
        rh = h.permute(*to_last).unsqueeze(-1)
        w = self._draw() if self.noisy else None
        Fh = F_hat.permute(*to_last).unsqueeze(-1)
        if not self.noisy:
            rhs = rh + self.dt * Fh + self.MH @ rh
        else:
            if self.frac is not None:
                zeta0 = self._zeta(M, w, "chol")
                n0_hat = self._noise_div_hat(zeta0)
                star = (self.A_pred_inv @ (rh + self.fdt * Fh + self.MH_pred @ rh)) \
                    .squeeze(-1).permute(*to_second)
                rho_amp = ops.irfft((star + self.fdt_c * n0_hat) * N)
                M_amp = self._mobility(rho_amp.clamp(min=self.amp_floor))
                zeta = self._zeta(M_amp, w, "chol_pred")
                n_hat = self._noise_div_hat(zeta)
            else:
                zeta = self._zeta(M, w, "chol")
                n_hat = self._noise_div_hat(zeta)
            nh = n_hat.permute(*to_last).unsqueeze(-1)
            rhs = rh + self.dt * Fh + self.MH @ rh + self.dt * nh
        new = (self.A_inv @ rhs).squeeze(-1).permute(*to_second)
        return self._hermitianize(new)

    def _step_result(self, refresh: bool) -> torch.Tensor:
        """:meth:`_step`, then the modes outside ``keep_modes`` set to zero and the failed rows stopped: what the state
        projection takes."""
        h = self._step(refresh)
        if self._keep is not None:
            h = _imex._keep_only(h, self._keep)
        return self._stop_failed(h) if self.stops else h

    def _advance(self, refresh: bool) -> None:
        """One step, every pass of the state projection in it."""
        self.step_t.add_(1)
        h = self._step_result(refresh)
        self.state.copy_(self._projected(h, self._project(h)))

    def _advance_head(self, refresh: bool) -> torch.Tensor:
        """A step up to the state projection's first test (the projection's exit): the state takes the step's
        result, which a row that passes the test keeps; the result and the test are kept for
        :meth:`_advance_tail`. Returns ``True`` (a 0-dim tensor on the device) where a row failed the test."""
        self.step_t.add_(1)
        h = self._step_result(refresh)
        test = self._project_test(h)
        self.state.copy_(h)
        self._pending = (h, test)
        return ~test[3].all()

    def _advance_tail(self) -> None:
        """The rest of the state projection of the step :meth:`_advance_head` ran, into the state: what
        :meth:`_advance` would have given, bit for bit."""
        h, test = self._pending[0], [self._pending[1]]
        self._pending = None
        self.state.copy_(self._projected(h, self._project_rest(h, test)))

    # ----------------------------------------------------------------------------------------- graph ----

    def _mutable(self) -> List[torch.Tensor]:
        out = [self.state, self.step_t, self.r_used_max, self.M_s, self.A_inv, self.MH]
        if self.frac is not None:
            out += [self.A_pred_inv, self.MH_pred]
        out += [t for t in (self.stopped, self.r_present_max, self.r_block_max) if t is not None]
        out += list(self.fail_step.values()) + list(self.fail_val.values())
        return out

    def _capture(self, kinds: Sequence[bool], proj_exit: bool) -> dict:
        """The CUDA graphs (:class:`_StepGraphs`) of each refresh kind in ``kinds``, captured after a warm-up on a
        side stream; with ``proj_exit`` (the projection's exit) two per kind, the step up to the state projection's
        first test and the rest of the projection. Every buffer and generator is put back to what it was."""
        saved = [t.clone() for t in self._mutable()]
        gens = [g for g in dict.fromkeys(g for g in self.gens if g is not None)]
        gstates = [g.get_state() for g in gens]

        def restore():
            for t, s in zip(self._mutable(), saved):
                t.copy_(s)
            for g, s in zip(gens, gstates):
                g.set_state(s)

        def restore_buffers():
            torch.cuda.synchronize(dev)
            for t, s in zip(self._mutable(), saved):
                t.copy_(s)

        dev = self.device
        default_state = torch.cuda.get_rng_state(dev) if any(g is None for g in self.gens) else None
        try:
            side = torch.cuda.Stream(dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for kind in kinds:
                    for i in range(3):
                        # the first steps of a kind fill what a first call fills (operator sets, plans); the last,
                        # the one the capture repeats, must not wait on the host (a model function reading a tensor
                        # back, say): a capture that fails part-way leaves the generators and the memory pool in
                        # capture mode, so such a step raises here, before any capture begins
                        with _host_syncs_raise() if i == 2 else nullcontext():
                            if proj_exit:
                                self._advance_head(kind)
                                self._advance_tail()
                            else:
                                self._advance(kind)
            torch.cuda.current_stream(dev).wait_stream(side)
            torch.cuda.synchronize(dev)
            restore()
            if default_state is not None:
                torch.cuda.set_rng_state(default_state, dev)
            graphs = {}
            pool = None
            for kind in kinds:
                g = torch.cuda.CUDAGraph()
                for gen in gens:
                    g.register_generator_state(gen)
                # on the state's device: torch.cuda.graph's default capture stream is made once per process,
                # on whichever device was current at the first capture
                with torch.cuda.graph(g, pool=pool, stream=side):
                    flag = self._advance_head(kind) if proj_exit else self._advance(kind)
                pool = g.pool()
                restore_buffers()
                graphs[kind] = step = _StepGraphs(g)
                if proj_exit:
                    # the rest of the projection reads what the head left in the shared pool (it draws no noise)
                    step.flag, step.pending = flag, self._pending
                    step.tail = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(step.tail, pool=pool, stream=side):
                        self._advance_tail()
                    restore_buffers()
        except Exception:
            torch.cuda.synchronize(dev)
            self._pending = None
            restore()
            if default_state is not None:
                torch.cuda.set_rng_state(default_state, dev)
            raise
        return graphs

    # ------------------------------------------------------------------------------------------- run ----

    def _resolve_cell_chunk(self, rho_hat0: torch.Tensor, devices):
        """``(chunk, record)`` for a run of ``rho_hat0`` on ``devices`` (one per process): ``cell_chunk`` as
        given, or for ``"auto"`` :func:`auto_cell_chunk` on the grid, the batch, the species, the model and the
        smallest total memory of ``devices``; ``record`` goes into :attr:`info`."""
        req = self.cell_chunk
        if req != "auto":
            why = "given" if req is not None else "given: None, never chunked"
            return req, {"cell_chunk": req, "cell_chunk_why": why}
        B, n = int(rho_hat0.shape[0]), int(rho_hat0.shape[1])
        half = tuple(int(g) for g in rho_hat0.shape[2:])
        grid = (*half[:-1], 2 * (half[-1] - 1))           # an even last axis, as the half spectrum's lookups take
        itemsize = 8 if rho_hat0.dtype in (torch.complex128, torch.float64) else 4
        total = device_total_memory(devices)
        refusal = None
        if total is not None and B == 1:
            refusal = fused_form_refusal(self.model)
            if refusal is None:
                from ._multigpu.launch import slab_options
                try:
                    slab_options(self._knobs, self.model)
                except (NotImplementedError, ValueError) as exc:
                    refusal = str(exc)
        return auto_cell_chunk(self.model, grid, n, B, self.n_gpus, total, itemsize, refusal)

    @torch.no_grad()
    def run(self, rho_hat0: torch.Tensor, boxes, T, dt, n_steps: int, *, save_every: int = 1,
            generators: Optional[Sequence[Optional[torch.Generator]]] = None) -> torch.Tensor:
        """Advance every row ``n_steps`` steps; returns ``(n_saved, B, n, ...)`` on the CPU (with ``n_gpus > 1``
        under torchrun: on rank 0, ``None`` on the others). TF32 is off for the run (:func:`tf32_off`), and the
        caller's flags are back when it returns or raises."""
        with tf32_off() as caller:
            out = self._run(rho_hat0, boxes, T, dt, n_steps, save_every=save_every, generators=generators)
        self.info["tf32_caller"] = caller
        self.info.setdefault("precision", self.precision)
        for key in ROW_INFO:                                               # None: a box in slabs takes no such option
            self.info.setdefault(key, None)
        self.info.setdefault("dtype", "fp64" if rho_hat0.dtype in (torch.complex128, torch.float64) else "fp32")
        return out

    def _run(self, rho_hat0: torch.Tensor, boxes, T, dt, n_steps: int, *, save_every: int,
             generators: Optional[Sequence[Optional[torch.Generator]]]) -> torch.Tensor:
        model = self.model
        if rho_hat0.dim() != self.ndim + 2:
            raise ValueError(f"rho_hat0 must be (B, n, half spectrum of {self.ndim} axes), got shape "
                             f"{tuple(rho_hat0.shape)}")
        self.real, self.cplx = working_dtypes(model, rho_hat0, "SpeedUpSPDE")
        self.fp64 = self.real == torch.float64
        # rollout_imex's checks of the fields, on the whole field and before any split: one field for every row,
        # kept on the CPU for a run over several GPUs (each GPU then takes only what it reads)
        self._field_inputs = _imex._check_fields(rho_hat0[:1], self._field_args["kbt_field"],
                                                 self._field_args["v_ext"], self.real, model,
                                                 device="cpu" if self.n_gpus > 1 else None)
        if self.n_gpus > 1:
            from ._multigpu.launch import run_split
            return run_split(self, rho_hat0, boxes, T, dt, n_steps, save_every=save_every, generators=generators)
        chunk = self._resolve_cell_chunk(rho_hat0, [rho_hat0.device])
        if chunk[0] is not None:
            from ._multigpu.launch import run_split
            return run_split(self, rho_hat0, boxes, T, dt, n_steps, save_every=save_every, generators=generators,
                             chunk=chunk)
        n_steps, save_every = int(n_steps), int(save_every)
        self.source = self._source()
        self.rhs = self._resolve_rhs()
        self._graph_error = None
        model.eval()
        with ExitStack() as stack:
            if rho_hat0.device.type == "cuda":
                # streams, graph capture, the default generator and Triton launches all act on the current
                # device: make it the state's
                stack.enter_context(torch.cuda.device(rho_hat0.device))
            if self.fp64:
                stack.enter_context(exact_mode_indices(model))
            stack.enter_context(_imex.pointwise_guard(model, self.clamp_rho))
            if self._field_names and self.rhs == "model":
                # the model's forward reads the fields through its pointwise mu, a full-grid call per batch:
                # installed once, its checks and host syncs before capture
                stack.enter_context(_imex.pointwise_fields(model, rho_hat0, *self._field_inputs, self.real,
                                                           rows=int(rho_hat0.shape[0])))
            self._setup(rho_hat0, boxes, T, dt, generators)
            self.state = rho_hat0.clone()
            self.cell_fn, cell_kind = self._resolve_cell_fn()
            self._cell_slots = self._run_cell_slots()
            refresh = self.refresh_every
            # "mean" changes only where a projection moved k = 0, which rollout_imex checks on the host
            eager_refresh = refresh is not None and (
                self.source in ("hook", "max", "mean") or
                (self.source == _imex.BOUND and self.bound_eig_req == "exact"))
            batched_refresh = refresh is not None and self.source == _imex.BOUND and not eager_refresh
            self._keep_for_refresh(eager_refresh, batched_refresh)
            use_graph = (self.device.type == "cuda") if self.graph_req == "auto" else bool(self.graph_req)
            if use_graph and self.device.type != "cuda":
                raise ValueError("graph=True needs a CUDA device")
            # the projection's exit, wherever the run has a projection
            proj_exit = None if not self._projects() else (
                True if _FORCE_PROJECTION_EXIT is None else bool(_FORCE_PROJECTION_EXIT))
            self._pending = None
            graphs = {}
            if use_graph:
                try:
                    graphs = self._capture([False, True] if batched_refresh else [False], bool(proj_exit))
                except Exception as exc:
                    if self.graph_req is True:
                        if isinstance(exc, _HostSyncError):
                            raise _HostSyncError(f"graph=True: {exc}; graph='auto' or graph=False steps without "
                                                 f"a graph") from exc
                        raise
                    # the same step runs uncaptured: identical results, launch overhead kept
                    _LOG.warning("SpeedUpSPDE: CUDA graph capture failed (%s: %s); stepping without a graph",
                                 type(exc).__name__, exc)
                    self._graph_error = f"{type(exc).__name__}: {exc}"
                    use_graph = False
            self.info = {"engine": "SpeedUpSPDE", "B": self.B, "rhs": self.rhs, "cell_fn": cell_kind,
                         "graph": use_graph, "m_stab": self.source, "refresh_every": refresh,
                         "bound_eig": ("exact" if eager_refresh and self.source == _imex.BOUND
                                       else "batched" if batched_refresh else None),
                         "dtype": "fp64" if self.fp64 else "fp32", "precision": self.precision,
                         "eig_method": self.eig_method, "graph_error": self._graph_error,
                         "fields": self._field_names, "matrix_ops": self.matrix_ops,
                         "matrix_ops_why": self.matrix_ops_why, "mode_ops": self.mode_ops,
                         "mode_ops_why": self.mode_ops_why, "setup_check": self._setup_check,
                         "projection_exit": proj_exit, **self._cell_fn_info, **chunk[1]}
            traj = [self._frame()]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            proj_steps = 0 if proj_exit else None
            t0 = time.perf_counter()
            for step in range(1, n_steps + 1):
                due = refresh is not None and step > 1 and (step - 1) % refresh == 0
                if due and eager_refresh:
                    self._raise_failures()          # a failure before this refresh is raised first
                    self._refresh_eager(step - 1)
                kind = bool(due and batched_refresh)
                if use_graph:
                    g = graphs[kind]
                    g.head.replay()
                    # the projection's exit: one flag read per step, the rest of the projection only where a row
                    # failed its first test
                    if g.tail is not None and bool(g.flag):
                        g.tail.replay()
                        proj_steps += 1
                elif proj_exit:
                    if bool(self._advance_head(kind)):
                        self._advance_tail()
                        proj_steps += 1
                    self._pending = None
                else:
                    self._advance(kind)
                if step % save_every == 0 or step == n_steps:
                    self._raise_failures()
                    traj.append(self._frame())
            self._raise_failures()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            # wall time of the stepping loop, saved frames and checks included (setup and capture are not)
            self.info["loop_seconds"] = time.perf_counter() - t0
            self.info["projection_steps"] = proj_steps
            self.info.update(self._row_info())
            if self.source == _imex.BOUND and refresh is not None:
                r_rows = self.r_used_max.masked_fill(self.stopped, 0.0) if self.stops else self.r_used_max
                r_max, absent = float(r_rows.max()), False
                if self._present is not None:
                    absent = not bool(self._all_present[torch.argmax(r_rows)])
                if r_max > _imex._BOUND_WARN_R:
                    _LOG.warning("m_stab='bound': r reached %r; M_s is that multiple of M(rho_bar)%s, so the "
                                 "frozen operator damps strongly along its weak directions", r_max,
                                 " for an absent species" if absent else "")
            del graphs
        out = torch.stack(traj)                                               # (S, B, n, ...)
        return out

    def _frame(self) -> torch.Tensor:
        """The state on the CPU, NaN in the rows that have stopped."""
        frame = self.state.to("cpu", copy=True)
        if self.stops:
            frame[self.stopped.cpu()] = complex("nan+nanj")
        return frame

    def _row_info(self) -> dict:
        """What :attr:`info` says per row about the stabiliser's options and ``on_failure``, ``None`` for an option
        that is off."""
        hessian = self.stabiliser_hessian is not None
        return {"n_clipped": [r["hessian"]["n_clipped"] for r in self.rows] if hessian else None,
                "min_eig": [r["hessian"]["min_eig"] for r in self.rows] if hessian else None,
                "r_present_max": None if self.r_present_max is None else self.r_present_max.tolist(),
                "r_block_max": None if self.r_block_max is None else self.r_block_max.tolist(),
                "failures": self._row_failures() if self.stops else None}

    def _resolve_cell_fn(self):
        """The fused path's per-cell function, checked once against the model's forward on the initial state;
        ``(fn, kind)``, and ``self._cell_fn_info`` why ``"auto"`` took the model's functions."""
        req = self.cell_fn_req
        self._cell_fn_info = {}
        self._setup_check = None
        # the model's own functions: the per-cell check of a large box does not compare them with themselves
        self._model_fn = model_fn = model_cell_fn(self.model, self.ndim)
        if self.precision != "fp32":
            return self._reduced_cell_fn()
        if self.rhs != "fused":
            return None, None
        self._cell_fn_info = cell_fn_rule(self.model)
        if callable(req):
            self._check_fused(req)
            return req, "callable"
        if req == "kernel":
            fn = None
            if self.device.type == "cuda" and self.real == torch.float32:
                fn = _external_cell_fn(self.model, self.clamp_rho)
            if fn is None:
                raise ValueError(f"cell_fn='kernel': no cell kernel for {type(self.model).__name__}: "
                                 f"{kernel_refusal(self.model, self.device, self.real)}; use cell_fn='model'")
            self._check_fused(fn)
            return fn, "cell_kernels"
        if req == "compile":
            fn = torch.compile(model_fn, dynamic=False)
            self._check_fused(fn)
            return fn, "compile"
        self._check_fused(model_fn)
        if req == "model":
            return model_fn, "model"
        # "auto": the kernel wherever it is built for (float32 on CUDA) and builds; no timing, so the choice,
        # and with it the run's bits, depends on the inputs alone
        if self.device.type != "cuda" or self.real != torch.float32:
            self._cell_fn_info["cell_fn_auto"] = "the cell kernels run float32 states on CUDA only"
            return model_fn, "model"
        kern, why = auto_cell_kernel(self.model, self.clamp_rho)
        if kern is not None:
            try:
                self._check_fused(kern)
            except ValueError as exc:
                kern, why = None, f"the cell kernel failed the check: {exc}"
            except (RuntimeError, OSError) as exc:
                kern, why = None, f"the cell kernel failed to run: {type(exc).__name__}: {exc}"
        if kern is None:
            self._cell_fn_info["cell_fn_auto"] = why
            _LOG.warning("SpeedUpSPDE: cell_fn='auto' takes the model's own functions (%s)", why)
            return model_fn, "model"
        return kern, "cell_kernels"

    def _reduced_cell_fn(self):
        """The cell kernel with ``precision``'s reduced-precision products. The model's own functions must
        pass the drift check, and the kernel's ``mu_loc`` and ``M`` must agree with theirs on the initial
        state (above :data:`SETUP_CHECK_MAX_CELLS` cells, on the drift check's crop) within that mode's
        tolerance; raises where it cannot run, never falls back to float32."""
        mode = self.precision
        if self.rhs != "fused":
            raise ValueError(f"precision={mode!r} needs the fused right-hand side; rhs resolved to "
                             f"{self.rhs!r}")
        if self.device.type != "cuda" or self.real != torch.float32:
            raise ValueError(f"precision={mode!r} needs a float32 state on CUDA")
        fn = _external_cell_fn(self.model, self.clamp_rho, _KERNEL_MATMUL[mode])
        if fn is None:
            raise ValueError(f"precision={mode!r}: aipf.rollout.cell_kernels has no kernel for "
                             f"{type(self.model).__name__} (or is not installed)")
        model_fn = self._model_fn
        self._check_fused(model_fn)
        rho = self.ops.irfft(self.state * self.N)
        if self._bounded_check():
            crop = self._crop(rho)
            rho = crop["rho"]
            kw = {} if crop["kbt"] is None else {"cell_kbt": crop["kbt"].reshape(-1)}
        else:
            kw = self._cell_kw()            # both at each cell's kBT where a kbt_field is given
        got, ref = fn(rho, self.kBT_t, self.T_t, **kw), model_fn(rho, self.kBT_t, self.T_t, **kw)
        tiny = torch.finfo(self.real).tiny
        errs = {name: float((a - b).abs().max()) / max(float(b.abs().max()), tiny)
                for name, a, b in zip(("mu", "M"), got, ref) if a is not None}
        tol = PRECISION_CHECK_RTOL[mode]
        if not max(errs.values()) <= tol:
            raise ValueError(f"precision={mode!r}: the cell kernel differs from the model's functions on the "
                             f"initial state by {errs} (largest difference over the largest value), beyond "
                             f"{tol}")
        self._cell_fn_info = {"cell_fn_check": max(errs.values())}
        return fn, "cell_kernels"

    def _bounded_check(self) -> bool:
        """Whether the setup checks are bounded in memory (rows times cells above :data:`SETUP_CHECK_MAX_CELLS`)."""
        return self.B * self.N > SETUP_CHECK_MAX_CELLS

    def _check_fused(self, cell_fn) -> None:
        """The fused right-hand side with ``cell_fn`` must agree with the model's forward on the initial state to
        :data:`FUSED_CHECK_RTOL` of the largest drift: one evaluation, a sanity check, not a proof. Above
        :data:`SETUP_CHECK_MAX_CELLS` cells: ``cell_fn`` against the model's own functions on every cell
        (:meth:`_check_cells`, not for those functions themselves), then the drift on a crop (:meth:`_crop`)."""
        ops, N = self.ops, self.N
        h = self.state
        rho = ops.irfft(h * N)
        if not self._bounded_check():
            self._setup_check = "whole"
            mu, M = self._cells(cell_fn, rho)
            if M is None:
                M = self._mobility(rho)
            J = self.drift.flux(h, mu, M)
            F_fused = self.drift.div(ops.rfft(J) / N)
            with self._forward_fields():     # only the reference forward reads the fields through its pointwise mu
                F_model = self.model(h, self.boxes, self.T_t)
            where = "on the initial state"
        else:
            self._setup_check = "cells+crop"
            if cell_fn is not self._model_fn:
                self._check_cells(cell_fn, rho)
            c = self._crop(rho)
            del rho
            mu, M = cell_fn(c["rho"], self.kBT_t, self.T_t,
                            **({} if c["kbt"] is None else {"cell_kbt": c["kbt"].reshape(-1)}))
            if c["v"] is not None:
                mu = mu + c["v"].unsqueeze(0)
            if M is None:
                M = self._mobility(c["rho"])
            drift = c["drift"]
            F_fused = drift.div(c["ops"].rfft(drift.flux(c["h"], mu, M)) / math.prod(c["grid"]))
            del mu, M
            fields = (_imex.pointwise_fields(self.model, c["h"], c["kbt"], c["v"], self.real, rows=self.B)
                      if self._field_names else nullcontext())
            with fields:
                F_model = self.model(c["h"], c["boxes"], self.T_t)
            where = f"on a crop of the initial state, its first {c['grid']} cells"
        scale = float(F_model.abs().max())
        diff = float((F_fused - F_model).abs().max())
        tol = FUSED_CHECK_RTOL[self.real]
        if not (diff <= tol * max(scale, torch.finfo(self.real).tiny)):
            raise ValueError(
                f"rhs='fused' does not reproduce {type(self.model).__name__}.forward {where} "
                f"(max |difference| {diff!r} against max |F| {scale!r}, tolerance {tol} relative): its "
                f"drift is not div(M grad(mu_loc + W * rho)) with M = model.mobility. Use rhs='model'")

    def _check_cells(self, cell_fn, rho) -> None:
        """``cell_fn``'s ``mu_loc`` and ``M`` against the model's own ``f_local.mu_pointwise`` and ``mobility`` (under
        the run's ``clamp_rho`` guard) on every cell of ``rho``, the initial state ``(B, n, *grid)``, in runs of whole
        ``x`` planes of at most :data:`SETUP_CHECK_MAX_CELLS` cells (rows times cells; at least one plane), each run
        handed its cells of the fields as the steps hand them (its ``kBT`` as ``cell_kbt``, its ``v_ext`` added to
        ``mu_loc``). Each output's largest difference over its largest value must be within
        :data:`FUSED_CHECK_RTOL`; ``M`` is compared only where ``cell_fn`` gives one (else the steps call the
        model's ``mobility`` too)."""
        B, grid = self.B, self.grid
        ref_fn = model_cell_fn(self.model, self.ndim, mobility=False)
        kbt, V = self._fields.kbt, self._fields.v
        planes = max(1, SETUP_CHECK_MAX_CELLS // (B * math.prod(grid[1:])))
        zero = torch.zeros((), dtype=torch.float64, device=self.device)
        diff, scale = {}, {}
        for i0 in range(0, grid[0], planes):
            i1 = min(i0 + planes, grid[0])
            r = rho[:, :, i0:i1].contiguous()
            kw = {} if kbt is None else {"cell_kbt": kbt[i0:i1].reshape(-1)}
            mu, M = cell_fn(r, self.kBT_t, self.T_t, **kw)
            pairs = [("mu", mu, ref_fn(r, self.kBT_t, self.T_t, **kw)[0])]
            if V is not None:
                v = V[:, i0:i1].unsqueeze(0)
                pairs = [("mu", mu + v, pairs[0][2] + v)]
            if M is not None:
                pairs.append(("M", M, self._mobility(r)))
            for name, a, b in pairs:
                diff[name] = torch.maximum(diff.get(name, zero), (a - b).abs().max().to(torch.float64))
                scale[name] = torch.maximum(scale.get(name, zero), b.abs().max().to(torch.float64))
            del r, mu, M, pairs
        tiny = torch.finfo(self.real).tiny
        errs = {name: float(diff[name]) / max(float(scale[name]), tiny) for name in diff}
        tol = FUSED_CHECK_RTOL[self.real]
        bad = [name for name, e in errs.items() if not e <= tol]
        if bad:
            raise ValueError(
                f"rhs='fused': the per-cell function does not reproduce {type(self.model).__name__}'s "
                f"f_local.mu_pointwise and mobility on the initial state, checked on every cell in runs of at most "
                f"{SETUP_CHECK_MAX_CELLS} cells: {', '.join(repr(k) for k in bad)} off by more than {tol} of the "
                f"largest value (largest difference over the largest value: {errs})")

    def _crop(self, rho) -> dict:
        """The crop the bounded drift check runs on: the first :data:`SETUP_CHECK_CROP` cells of ``rho``
        ``(B, n, *grid)`` along each axis (the whole axis where it is shorter; in two dimensions the last axis
        shortened until the model reads the crop's half spectrum on the crop's length), every row, as a box of
        its own at the same spacing. A dict: ``grid``; the crop's spectrum ``h`` and ``rho`` ``(B, n, *crop)``, its
        inverse transform (what the forward reads); ``boxes``; the crops ``kbt`` and ``v`` of the fields (``None``
        where not given); the operator set ``ops`` and the :class:`FusedDrift` ``drift`` of the crop, built per row
        as :meth:`_row_setup` builds them."""
        model, ndim, grid, dev = self.model, self.ndim, self.grid, self.device
        crop = [min(SETUP_CHECK_CROP, g) for g in grid]
        while crop[-1] > 1 and self._half_grid(crop) != tuple(crop):
            crop[-1] -= 1
        if self._half_grid(crop) != tuple(crop):
            crop = list(grid)                 # no length reads back (a last axis of one cell): the whole box
        crop = tuple(crop)
        cells = tuple(slice(0, c) for c in crop)
        h = torch.fft.rfftn(rho[(slice(None), slice(None)) + cells], dim=tuple(range(-ndim, 0))) / math.prod(crop)
        ops = _imex._scheme_ops(model, h, self.n, ndim, self.real, dev)
        # the density the forward reads, the crop's spectrum transformed back: the raw crop of ``rho`` differs from
        # it at round-off, which on a near-uniform state is a sizeable share of the small drift
        r = ops.irfft(h * math.prod(crop))
        scale = torch.tensor([c / g for c, g in zip(crop, grid)], dtype=self.boxes.dtype, device=self.boxes.device)
        boxes = self.boxes * scale
        rows = [self._fused_row(h[b:b + 1], boxes[b:b + 1]) for b in range(self.B)]
        drift = FusedDrift(ops, torch.cat([w for w, _ in rows]),
                           [torch.cat([km[d] for _, km in rows]) for d in range(ndim)], self.drift.centre,
                           _dc_mask(h.shape[-ndim:], ndim, dev), self.drift.matrix_ops, self.drift.mode_ops)
        kbt, V = self._fields.kbt, self._fields.v
        return {"grid": crop, "rho": r, "h": h, "boxes": boxes, "ops": ops, "drift": drift,
                "kbt": None if kbt is None else kbt[cells].contiguous(),
                "v": None if V is None else V[(slice(None),) + cells].contiguous()}

    def _half_grid(self, grid) -> tuple:
        """The grid the model reads a half spectrum of ``grid`` on (:func:`aipf.spectral.half_spectrum_grid` in two
        dimensions, an even last axis in three)."""
        half = (*grid[:-1], grid[-1] // 2 + 1)
        if self.ndim == 2:
            return half_spectrum_grid(half, self.model.ops.grid)
        return (*half[:-1], 2 * (half[-1] - 1))


def _noisy_any(noise) -> bool:
    k = noise["kBT_noise"]
    vals = k.reshape(-1).tolist() if isinstance(k, torch.Tensor) else (
        [k] if isinstance(k, numbers.Real) else list(k))
    return any(float(v) * float(noise["noise_scale"]) != 0.0 for v in vals)


def rollout_speedup(model, rho_hat0: torch.Tensor, box: torch.Tensor, T, dt, n_steps: int, *,
                    save_every: int = 1, generator=None, info: Optional[dict] = None,
                    **knobs) -> Optional[torch.Tensor]:
    """``rollout_imex``'s scheme run by :class:`SpeedUpSPDE`, called as :func:`aipf.rollout.imex.rollout_imex`
    is: one field ``rho_hat0`` ``(1, n, ...)`` in a box ``(3,)`` (``(2,)`` in two dimensions) at one ``T`` and
    ``dt`` returns the saved states ``(n_saved, n, ...)`` on the CPU.

    A batch of independent boxes ``rho_hat0`` ``(B, n, ...)`` returns ``(n_saved, B, n, ...)``. ``box`` is one box
    for every row, ``(3,)``, or one per row, ``(B, 3)``; ``T`` and ``dt`` are a number for every row or ``B``
    numbers; ``generator`` is ``None`` or a sequence of ``B`` generators. A noisy batch needs one per row, all
    different: row ``b`` draws the noise ``rollout_imex`` draws from ``generator[b]``. Each row is ``rollout_imex``
    on that row alone at round-off (its per-cell functions and transforms see the whole batch).

    ``knobs`` are the engine's keywords: the scheme's, ``v_ext`` and ``kbt_field`` among them (one field each for
    every row), and the execution options, ``n_gpus`` among them (``n_gpus=2`` splits one box over two GPUs, or a
    batch into blocks of rows; under ``torchrun`` the ranks other than 0 return ``None``). ``info``, a dict,
    receives the engine's :attr:`SpeedUpSPDE.info` (what ran and why) after the run."""
    B = int(rho_hat0.shape[0])
    eng = SpeedUpSPDE(model, **knobs)
    if not isinstance(box, torch.Tensor):
        raise TypeError(f"box must be a tensor, got {type(box).__name__}")
    nd = eng.ndim
    if tuple(box.shape) not in ((nd,), (B, nd)):
        raise ValueError(f"box must be ({nd},), one box for every row, or ({B}, {nd}), one per row; got shape "
                         f"{tuple(box.shape)}")
    if generator is None or isinstance(generator, torch.Generator):
        if generator is not None and B > 1:
            raise ValueError(
                f"generator: a batch of {B} rows takes {B} torch.Generators, one per row and all different (each "
                f"row draws the noise rollout_imex draws from its own), or None for a run without noise")
        gens = [generator] * B
    else:
        gens = list(generator)
        if len(gens) != B:
            raise ValueError(f"generator has {len(gens)} entries for a batch of {B} rows")
    out = eng.run(rho_hat0, box, T, dt, n_steps, save_every=save_every, generators=gens)
    if info is not None:
        info.update(eng.info)
    if out is None or B > 1:
        return out
    return out[:, 0]

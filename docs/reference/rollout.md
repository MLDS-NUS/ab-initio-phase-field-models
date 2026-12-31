# Rollouts

`aipf rollout` integrates a trained functional from frame 0 of an archived MD run and compares the
two. Two drivers, `aipf.rollout.spinodal.spinodal` and `aipf.rollout.slab.slab`:

| driver | from | compares |
|---|---|---|
| `spinodal` | a homogeneous cube quenched into the unstable region | `Phi(t)`, the density-weighted variance of `c = rho_x / sum rho`; the radially binned `S_cc(k, t)` on integer wavenumbers; the domain size `L(t) = L_box / k1` |
| `slab` | a phase-separated slab | the profile `c(z)` along the declared axis, its two plateaus, the 10-90 interface width, `Phi(t)` |

Both sides go through one reconstruction: the archived modes are scattered onto the declared grid
and filtered by `exp(-k^2 sigma^2 / 2)` with `defaults["sigma"]`.

    spinodal(system, ckpt, *, run, seeds, t_end, dt, save_ps, device, out=None, declaration=None,
             precision="fp32") -> Path
    slab(system, ckpt, *, run, seeds, t_end, dt, save_ps, device, out=None, declaration=None,
         precision="fp32") -> Path

| argument | meaning |
|---|---|
| `ckpt` | `"published"` (the system's checkpoint, digest-checked) or a path; a file `aipf train` wrote (tagged `config_schema`) loads from its `model_state_dict` |
| `run` | the archived run's directory under the driver's `modes_tree` |
| `seeds` | one noisy rollout per seed; empty: one deterministic rollout |
| `t_end`, `dt`, `save_ps` | the simulated time, the step and the saving interval, in ps |
| `device` | a torch device |
| `out` | the output root; `None` is `<data>/<system>/rollout/` |
| `declaration` | a block of the shape of `defaults["rollout"]` that replaces it |
| `precision` | `"fp32"` (the default, the published rollouts) or `"fp64"` ([Precision](#precision)) |

The output directory is `<out>/<md5[:12]>/`, the digest of the driver, the checkpoint's md5 and the
whole request, so a repeated request lands in the same place. `precision` enters the request only when
it is not `fp32`: an fp32 run keeps the directory and manifest it always had, an fp64 run gets its own.

## The declaration

`defaults["rollout"]` has three parts; each must carry exactly its keys.

`solver`:

| key | admissible | meaning |
|---|---|---|
| `clamp_rho` | float | the floor under the density `mu` and `M` are evaluated at |
| `state_proj` | `floor`, `domain` | project the state onto `rho >= state_clamp`, or onto the system's trust domain, for any number of species |
| `state_clamp` | float | the floor of `floor`; the lower bound under `domain` with `headroom` |
| `mass_restore` | `shift`, `headroom` | after the projection, write the `k = 0` mode back by a uniform shift, or restore it without taking a cell below the bound (`aipf.solve.project_state`) |
| `noise_eval` | `ito`, `midpoint`, `kinetic` | where the noise amplitude is evaluated: at `rho^n`, or at a predictor advanced by half or all of the step |
| `noise_scale` | float | multiplies the noise amplitude |
| `predictor_floor` | float | the floor of that predictor's density |

`archive` (how the mode archive spells its keys): `file_name`, `amplitudes`,
`amplitudes_channel_axis`, `labels`, `box`, `temperature`, `frame_interval`, `quality_file`,
`quality_key`. A quality file, when present, gives the last valid frame under `quality_key`.

`spinodal`: `modes_tree` (relative to the raw root), `grid` (three ints), `field_stride` (frames
between stored fields). `slab`: the same plus `profile_axis` (0, 1 or 2).

The noise comes from `System.noise` (`mode` and `m_stab`, [system.md](system.md#noise)), with
amplitude `kB T`; the density edges from `System.trust_domain`. A system that declares no
`rollout` block, no noise or no trust domain is refused, the message listing every missing key.

## The scheme

`aipf.rollout.imex.rollout_imex` is a semi-implicit step with a frozen operator
`A = I + dt k^2 M_s H(k)`, `H = Hess f_loc(rho_bar) + W(k)`, `M_s` the mobility at the mean density
(`m_stab = "mean"`) or at the initial field's largest-norm cell (`"max"`):

    rho^{n+1} = A^-1 (rho^n + dt F(rho^n) + dt k^2 M_s H rho^n + dt n_hat)

then the Nyquist modes are made Hermitian and the state is projected. A model with a
`stabilizer_mobility(rho, T)` method sets `M_s` itself: it is called once, on the real-space field at
`t = 0` `(1, n, Gx, Gy, Gz)`, unclamped, and `T` `(1,)`, and its `(n, n)` return is refused unless finite,
symmetric and positive semi-definite to a relative `1e-6`. `m_stab` is then left undeclared, and a
declared one is refused, so the drivers that pass the system's `Noise.m_stab` refuse such a model.
`aipf.rollout.imex` logs which source set `M_s`: the hook at `INFO`, `mean`, `max` and `bound` at `DEBUG`. The conserved noise is
`n_hat = G(k) i k . zeta_hat`, `zeta = noise_scale sqrt(2 kB T / (dV dt)) L w`, `L L^T = M`, `w`
standard normal per cell, direction and channel, with
`G(k) = exp(-k^2 sigma^2 / 2)` (`gaussian`) or 1 (`none`). It reads the model's `kernel.w_hat` and
`f_local`, so it runs pair-kernel functionals only. `aipf.solve` holds the explicit integrators
(`euler`, `heun`, `sde`) for any functional, and their state projection
`aipf.solve.project_state(rho_hat, ops, floor, *, state_proj, domain=None, lo, hi)`, which keeps the
`k = 0` mode exactly. Its `state_proj` is one of `aipf.solve.STATE_PROJ_MODES`:

| `state_proj` | projects onto | needs |
|---|---|---|
| `floor` | `rho >= floor` per cell (`floor <= 0`: no projection) | `floor` |
| `box` | `lo <= rho <= hi` per cell | `lo`, `hi` |
| `domain` | the system's trust domain, each cell to its nearest point | a `TrustDomain` and `lo > 0` for the mass restore |

The semi-implicit scheme above takes `floor` and `domain` only.

The trust domain is `rho_i >= 0`, `sum_i rho_i / inner_i >= 1`, `sum_i rho_i / outer_i <= 1`
([system.md](system.md#trustdomain)). The projection is the Euclidean one, exact for any number of species: the
nearest of the trapezoid's edges for two species, and otherwise `max(rho + s / c, 0)` with `c` the intercepts of
the plane that `max(rho, 0)` fails (never both, as `inner_i < outer_i`) and `s` the number that puts the cell on
that plane (`aipf.solve.trust_domain.nearest_in_domain`). A cell below the inner plane gains density in every
species, one that is absent from the box (exactly zero) included. `headroom` takes that away again, as the
species' mean, zero, is below `state_clamp`; under `shift` it stays as a field of zero mean, negative in some
cells, so use `headroom` where a species is absent and the density can fall below the inner plane. Under both, the
part of the move that went into the absent species is missing from the others, so the cell ends farther below the
plane than with a domain of the present species alone: a binary system run in a three-species model with this
projection is not the run of the two-species model.

Both schemes run a two-dimensional model (`model.ops.ndim == 2`): `rho_hat` `(1, n, Gx, Gy//2+1)` in a
box `(2,)` for the semi-implicit one, `(B, 2)` boxes for the explicit ones, `kbt_field` `(Gx, Gy)`,
`v_ext` `(n, Gx, Gy)`, the noise drawn `(B, n, 2, Gx, Gy)` and `stabilizer_mobility` handed
`(1, n, Gx, Gy)`. Under noise the call declares `depth`, the cell's extent along the averaged axis
(`dV = dA * depth`; 1.0 for areal densities, `Lz` for volumetric ones), and a three-dimensional call
declares none. See [functional.md](functional.md#two-dimensions).

### The stabiliser: `m_stab="bound"`, refreshes and the log

These keyword arguments of `rollout_imex` extend how `M_s` and `H` are frozen, and `keep_modes` what is kept after a
step. Each is off by default, and a call that leaves them off is the scheme above, bit for bit. They are rollout
options: `rollout_imex` and `rollout_imex_diff` take all of them, and `rollout_speedup` all but `stabiliser_log`
([its form of them](#the-stabilisers-options-and-a-row-that-fails)). `Noise.m_stab` still declares `mean` or `max` (and its refusal names those two), and the
drivers and the CLI pass neither these arguments nor `"bound"`.

| `M_s` source | frozen at |
|---|---|
| `m_stab="mean"` | `M(rho_bar)`, the mobility at the state's `k = 0` mode |
| `m_stab="max"` | the cell whose mobility has the largest eigenvalue |
| `m_stab="bound"` | `bound_margin * max(r, 1) * M(rho_bar)`, an upper bound of every cell's mobility |
| `stabilizer_mobility` hook | whatever the model returns (`m_stab` undeclared) |

**Why a bound.** In the stiff limit (`dt k^2 M H` much larger than 1 at the grid scale), a mode of a cell where
the mobility is `M_loc` and the Hessian `H_loc` is advanced by the frozen-coefficient amplification
`G -> I - (M_s H_bar)^-1 M_loc H_loc`. At the grid scale the kernel dominates the Hessian, so `H_loc ~ H_bar`
and `G ~ I - M_s^-1 M_loc`: a mode the PDE damps is over-corrected (an eigenvalue of `G` below -1, a grid-scale
blow-up the explicit scheme does not show) wherever the largest generalised eigenvalue of `M_s^-1 M_loc`
exceeds 2.
With a composition-dependent mobility, `M(rho_bar)` can sit below a cell's mobility by more than that, and
`"max"` picks the cell with the largest mobility in norm, not the one whose ratio against `M_s` is largest.

**`"bound"`.** `r` is the largest, over the grid cells, of `lambda_max(M_bar^-1/2 M(rho(x)) M_bar^-1/2)`, with
`M_bar = M(rho_bar)` built exactly as `"mean"` builds it and `M(rho(x))` the model's `mobility` on the real field
(the field the hook and `"max"` read; under `clamp_rho`, clamped as they are). It is computed in float64 whatever
the run's precision: `eigh` of the symmetrised `M_bar`, its eigenvalues floored at `1e-12` times the largest,
`W = V diag(lambda^-1/2) V^T`, and `eigvalsh` of the symmetrised `W M(rho(x)) W` per cell. `r` is clamped at 1
from below, so `"bound"` is never less damped than `"mean"` in any direction, and when every cell is below
`M_bar` the run is the `"mean"` run. When the floor raises an eigenvalue of `M_bar` (a singular or very
ill-conditioned `M_bar`), `M_s` is built from the floored matrix `V diag(lambda_floored) V^T`, so the bound holds
along `M_bar`'s null directions as well; otherwise `M_s` is `bound_margin * max(r, 1)` times the very `M_bar`
`"mean"` uses, the product taken in float64 and cast back to the run's dtype. Every cell then satisfies
`M(rho(x)) <= M_s / bound_margin` in the Loewner order, so the stiff-limit ratio is at most `1 / bound_margin`
(to the rounding of `M_s` in a float32 run). `bound_margin` is `None` (1.0) or a finite number `>= 1`, and is
refused with any other source. A non-finite `M_bar`, cell mobility, `r` or `M_s` is refused, naming which, and
so is an `M_bar` with no positive eigenvalue or an indefinite one (an eigenvalue below `-1e-6` times the
largest, the hook's positive semi-definiteness tolerance). When the floor acts, or `r` exceeds `1e6`, the
module logger warns, naming the condition number and `r`, with or without a `stabiliser_log`. A model with a `stabilizer_mobility` hook refuses `"bound"`, as it
refuses any declared `m_stab`.

The bound is only as good as `model.mobility`: it holds when `model.mobility(rho)` bounds, in the Loewner order,
the mobility the model's forward pass applies. A model whose drift uses a different mobility (for example a
gradient-dependent one) must make `mobility(rho)` an upper bound of it for `"bound"` to mean what it says.

**`refresh_every`.** `None` freezes `M_s` once, at `t = 0`. An int `N >= 1` re-freezes it from the current state
after steps `N, 2N, ...` (before the next step is taken), from the same source (hook, `mean`, `max` or `bound`),
and rebuilds `A^-1`, `M_s H` and, under noise, the predictor's pair exactly as a new call would. The local
Hessian at `rho_bar` stays frozen, as `rho_bar` is conserved; it is rebuilt only if the state's `k = 0` mode has
moved in its last bit. The operator set, the box, the noise filter and amplitude, `kbt_field`, `v_ext` and the
random stream carry on. A run with `refresh_every=N` is, bit for bit, `ceil(n_steps / N)` calls of `N` steps,
each from the previous call's last state with the same generator, keeping the steps the single call's
`save_every` saves. A `"mean"` refresh rebuilds the same operators. On a two-dimensional grid the cost of a
refresh is dominated by the operator setup (`A^-1` over the spectrum); at three-dimensional sizes the per-cell
eigenproblem is comparable to it, and it runs twice when a `stabiliser_log` is passed (once more for
`ratio_after`). It holds a few float64 `(N, n, n)` arrays at once, about 1 GB at `100^3` cells and 7 species.
When `r` grows slowly, refreshing every few steps with a margin somewhat above 1 (for example
`refresh_every=5`, `bound_margin=1.25`) is a reasonable economy.

**`stabiliser_log`.** A list passed here receives one dict per freeze: `step` (the steps taken when it froze) and
`source` (`"hook"`, `"mean"`, `"max"` or `"bound"`); for `"bound"` also `r_raw`, `r_used` (`max(r_raw, 1)`),
`margin`, `cell` (the grid index of the largest ratio), `ratio_min`, `ratio_mean`, `ratio_max` (the cells'
ratios against `M_bar`), `cond` (`M_bar`'s condition number, `inf` if it is not positive definite), `floored`
and `ratio_after` (the cells' largest ratio against `M_s`, `r_raw / (bound_margin * r_used)` up to rounding).
With `None` nothing extra is computed.

`aipf.rollout.bound_ratio(model, rho_hat, T, *, clamp_rho=None)` computes the same quantities of `"bound"` from one state
without rolling out: `r_raw`, `r_used`, `cell`, `ratios` (float64 on the grid), `M_bar`, `cond`, `floored` and
`M_s` at `bound_margin = 1`. A caller can check the states of a `"mean"` run with it: where `r_raw > 2` at a stiff
`dt`, `"mean"` over-corrects. `aipf.rollout.imex.generalised_ratios(M_bar, cells)` is the per-cell ratio.
`tests/unit/test_rollout_bound_stabiliser.py` checks `r` against `scipy.linalg.eigh(M_cell, M_bar)`, a singular
`M_bar`, the refresh against the chained calls and a stiff case where `"mean"` blows up and `"bound"` does not.

**`stabiliser_hessian`.** `H(k) = Hess f_loc(rho_bar) + W(k)` has negative eigenvalues where the uniform state at
`rho_bar` is unstable. An eigenvalue of `dt k^2 M_s H` can then come close to -1, `A` is nearly singular, and the
increment of that mode is multiplied by a large number in every step. A smaller `dt` only moves the resonance to
another `k`. `stabiliser_hessian` replaces `H` by a matrix without negative eigenvalues, in `A` and in the explicit
term alike. Every eigenvalue of `A` is then at least 1 up to round-off. The step can be written
`rho + dt A^-1 F(rho)`, so the drift and the states where it vanishes do not change. An unstable mode still grows; where
`M_s` is a multiple of `M(rho_bar)` (`"mean"` and `"bound"`), at the rate of the explicit scheme or slower.

| `stabiliser_hessian` | the negative eigenvalues set to zero | use it when |
|---|---|---|
| `None` | none | |
| `"psd_local"` | those of `Hess f_loc(rho_bar)`, one matrix | `W(k)` has no negative eigenvalue, as for a square gradient `kappa k^2`; a kernel with one is refused |
| `"psd_total"` | those of `Hess f_loc(rho_bar) + W(k)`, at every `k` | any pair kernel |

The two give different operators: `"psd_local"` damps an unstable mode by its gradient energy, `"psd_total"` treats
it explicitly. The eigenvalues are taken in float64, and a matrix that has no negative one is left as it is, bit for
bit. The `stabiliser_log` then also has `n_clipped` (the matrices changed: 0 or 1 for `"psd_local"`, the number of
half-spectrum modes for `"psd_total"`) and `min_eig` (the smallest eigenvalue before the change).

**`bound_present`, a ratio per block of species.** `"bound"` has one ratio `r` for all species. A species that is
absent has a mean near zero, small ripples in its field make `r` very large, and then every species is slowed: a mode
whose explicit rate is `x = dt k^2 eig(M_bar H)` moves by `x / (1 + r x) < 1 / r` per step. `bound_present`, a bool
mask `(n,)`, says which species are present and gives them a ratio of their own:

    r_p = max(1, max over cells of lambda_max(M_bar_pp^-1/2 M_pp(rho(x)) M_bar_pp^-1/2))       the present block p
    B   = S^1/2 M_bar S^1/2,    S = diag(r_p for a present species, r for an absent one)
    M_s = bound_margin * B

The caller decides which species are present; no threshold is set here. The mask is fixed for the call, at least one
species must be present, and `r_p <= r`. A mask that is true everywhere is `"bound"` as above, bit for bit.

`B` alone is not a bound when the two blocks are coupled. With `c` the norm of
`M_bar_pp^-1/2 M_bar_pa M_bar_aa^-1/2`, below 1, a cell can reach `2 / (1 - c)` times `B`, and above a ratio of 2 a
stiff mode is over-corrected. `bound_block_factor=True` multiplies `B` by

    r' = max(1, max over cells of lambda_max(B^-1/2 M(rho(x)) B^-1/2))

the smallest factor with which `M(rho(x)) <= M_s / bound_margin` holds again in every cell. It is a switch of its own
because it costs accuracy: a larger `M_s` slows the present species as well and makes the error of a given `dt` larger,
so compare with a smaller `dt` when it is on. With `bound_present` the `stabiliser_log` also has `r_present` (`r_p`),
`r_block` (`r'`, also when it is not applied, so a run shows by how much it misses the bound) and `block_factor` (the
switch). `r_raw`, `r_used` and `ratio_after` mean what they do above; without the factor `ratio_after` is
`r_block / bound_margin` wherever `r_block > 1`.

With a mask `M_s` is no longer a multiple of `M_bar`, and then an unstable mode can grow faster than in the explicit
scheme, with `stabiliser_hessian` and with the factor too. For two species with one nearly absent it was up to 1.6
times faster per step at a coupling `c` up to 0.6, and 2.7 times up to 0.8; near `c = 1` it can be far more. A smaller
`dt` brings it back to the explicit rate.

**`keep_modes`.** A bool mask of the half spectrum, `rho_hat0.shape[2:]`, one for all species. After every step the
modes outside it are set to zero, before the state projection. It is for a model that was fitted on the modes up to
some `k_max` and does not damp the ones beyond. The modes up to `k_max` in a reference box are

    keep = model.ops.band_mask(box0[None], k_max)[0, 0]        # 0 < |k| <= k_max
    keep[0, 0] = True                                          # k = 0; keep[0, 0, 0] in three dimensions

The mask does not follow the box, so no mode enters or leaves at the edge when the box changes. Refused: a mask of
another shape, one without `k = 0`, and one that keeps a mode and not its complex conjugate, where the half spectrum
holds both. The start state is not changed. The projection acts last, so a state it had to change has small amplitudes
outside the mask until the next step.

## Gradients through a rollout: `rollout_imex_diff`

`aipf.rollout.rollout_imex_diff` takes the deterministic step above for `B` fields at once and keeps the graph, for
training on short rollouts. `rollout_imex`, `rollout_speedup` and `aipf train` do not call it.

    out = rollout_imex_diff(model, rho_hat0, boxes, T, dt, n_steps, kB=kB, m_stab="bound", refresh_every=1)
    last = out.states[out.steps_ok, torch.arange(len(out.steps_ok))]        # each row's own last state (save_every=1)
    loss = compare(last[out.fail_kind == 0], ...)
    loss.backward()

| argument | meaning |
|---|---|
| `rho_hat0` | `(B, n, *half spectrum)`, two or three dimensions; its dtype and the model's set the precision |
| `boxes` | `(B, ndim)`, or `(B, n_steps, ndim)`: entry `i` is the box at the start of step `i + 1`. The mode indices do not change with the box |
| `T`, `dt` | one number, or one per row |
| `m_stab`, `bound_margin`, `refresh_every`, `stabiliser_hessian` | as above; `m_stab` is required |
| `bound_present`, `bound_block_factor` | as above; the mask is `(n,)`, or `(B, n)` with one per row |
| `row_steps` | `(B,)`: a row stops after that many steps. With `save_every > 1` each must be a saved step |
| `density_scale` | `(B, n_steps)`, or `(B, n_steps + 1)` with a `state_floor`: see below |
| `keep_modes` | as above, one mask for all rows |
| `state_floor` | the lowest density of the state after each step; 0 is off. See below |
| `save_every` | the start state and every `save_every`-th step are returned, and the last |
| `checkpoint` | take each step again in the backward pass: the graph then holds the states alone, for 1.5 to 2 times the time. See below |
| `stabiliser_log` | a list that gets the dict above for every `M_s` computed, with the row's index as `row` |
| `record_stabiliser`, `frozen_stabiliser` | return what the gradient treats as constant, and use such a record |

It returns a `DiffRollout`: `states` `(n_saved, B, n, *half spectrum)` on the start state's device, `steps_ok` `(B,)`,
`fail_kind` `(B,)` and `stabiliser`. For one row in a constant box the states are those of
`rollout_imex(state_proj="floor", state_clamp=0., mass_restore="shift", clamp_rho=None)` bit for bit; several rows
agree with the rows run alone to round-off. (On CUDA the first evaluation of a Hessian in a process can differ in its
last bit from the next, for either function.)

**What the gradient contains.** It flows through the drift, `W(k)` and `Hess f_loc`, to the parameters and to
`rho_hat0`. `M_s` is a constant, and so is what `stabiliser_hessian` adds to `H`. They enter through `A^-1` alone, so
they set how fast a stiff mode follows, not where it settles. A finite difference of the loss that lets them move
measures something else: record it with
`record_stabiliser=True` and pass the record as `frozen_stabiliser` to the shifted runs.

**The chemical potential.** `f_local.mu_pointwise` differentiates its nets on a detached copy of the density, which is
all that a loss on one drift needs. Through several steps the state depends on the parameters, and
`d mu / d rho` is then part of the gradient; with the detached potential it is wrong, and nothing shows it. The
function therefore reads `f_local.mu_pointwise_diff(rho, kBT)`, which has the same values and keeps the dependence. A
model whose `f_local` has no such method is refused, and so is a model whose two methods differ on the start state (a
subclass that overrides one of them) or whose `forward` does not read `f_local.mu_pointwise`.

**A box per step.** `k^2` and `W(k)` are rebuilt when the box changes. With `density_scale` `s`, the step from `rho`
runs on `s rho`, its result is divided by `s`, and the `k = 0` mode is written back exactly. Use it when the state is
kept per volume of a reference cell while the model reads the density in the actual one, for example with
`s = V_ref / V`. `Hess f_loc` is rebuilt when `s` changes. `M_s` follows `refresh_every` alone, so use
`refresh_every=1` when the box or the scale changes much.

**A density floor.** `state_floor` is `rollout_imex`'s `state_proj="floor"`, `state_clamp=state_floor`,
`mass_restore="headroom"`: the density is raised to the floor where it is below, and every species' mean is kept. It
acts last, after `keep_modes`, on the density that the next step reads. A species whose mean is itself below the floor
becomes uniform at its mean, below the floor, in `rollout_imex` too. With a `density_scale` that is `s[:, i + 1]`
times the state after step `i + 1`, so the scale needs one more entry for the state after the last step. A row that is
nowhere below the floor does not change by a bit when another row is.

**A row that fails** ends there and the others go on. `fail_kind` is 0 for a row that took all its steps, 1 where
`M_s` was refused (where `rollout_imex` raises) or is not finite, 2 where a step gave a state that is not finite or
that has diverged: the sum of its modes' moduli is above `finfo.max ** 0.2` times that of the start state (5e7 in
float32, 4e61 in float64). `rollout_imex` goes on from such a state; here its derivative could overflow and make the
gradient of the parameters, which all rows share, NaN. The limit is relative, so it needs a start state that is a
density: a field with zero mean and only round-off in it can grow past it and still be small. No warning is given for a large `r`; it is in the log.
`steps_ok` counts the steps before that. Its states up to there are kept, the later ones are zero and carry no
gradient, and no infinite number of its last step enters the graph.

**An absent species.** The mobility has the factor `sqrt(rho)`, whose derivative at a density of exactly zero is
infinite; it is taken as 0 there, so the gradient is finite. It need not be useful: round-off moves such a density away
from zero (with `"bound"` to 1e-7 in six steps in a test, with a long step farther), and the derivative at the tiny
densities it passes is very large. Use a `state_floor` above 0, which makes the species uniform again after every step,
or a small positive mean.

**`checkpoint=True`** gives first derivatives only, with respect to the start state and `model.parameters()`. The model
must not change between the call and the backward pass. A parameter, trained or frozen, that was changed in place,
another set of parameters (`torch.func.functional_call`) and a trainable tensor that is not a registered parameter are
errors in the backward pass; a changed buffer is not noticed.

There is no noise, `clamp_rho`, `v_ext` or `kbt_field`, and a model with a `stabilizer_mobility` hook is refused.
`tests/unit/test_rollout_imex_diff.py` and `tests/unit/test_rollout_stabiliser_options.py` check all of this, the
gradient against central differences included.

## Precision

Both precisions run the same scheme; which one is chosen by the dtype of the state and the model
(`aipf.solve.precision.working_dtypes`), never by a separate argument of `rollout_imex`:

| state | model | runs |
|---|---|---|
| `complex64` | float32 | the float32 scheme the published rollouts ran, bit for bit (`tests/golden`) |
| `complex128` | float64 (`model.double()`) | float64 / complex128 end to end |
| `complex128` | float32 | refused: cast the model with `model.double()`, or the state with `rho_hat.to(torch.complex64)` |
| `complex64` | float64 | refused: cast the state with `rho_hat.to(torch.complex128)`, or the model with `model.float()` |

A model's precision is that of its parameters and of its operator set's mode buffer `ops.NX` (other
buffers are not read; a float32 model may carry a float64 constant). On the float64 path every tensor
the scheme makes is float64 or complex128: the operator set and its wavenumbers, `k^2`, `A^-1`, `M_s H`
and the predictor's pair, the local Hessian, `M_s` (hook, `mean`, `max` or `bound`, refreshed or not), `T`,
the box, `kbt_field` and `v_ext` (cast from whatever they are given in; give the box in float64 when its lengths are not
float32 numbers), the noise filter, draws and divergence, the Hermitian repair and the projections.
`tests/unit/test_rollout_float64.py` checks it against an independent float64 numpy step to `1e-12`
and audits every tensor a torch function returns during the rollout.

The wavenumbers come from exact integer mode indices. The float32 buffer `NX = fftfreq(G) * G` is an
integer only to about `4e-8 G` (`3.8e-6` at `G = 100`, `3e-5` at `G = 1000`), and `model.double()` is a
plain cast that keeps that error. `SpectralOps(..., dtype=torch.float64)` (and `SpectralOps2D`,
`make_ops`) builds every buffer in float64 with `NX` rounded to integers; the scheme builds its own
operator set that way, and for the duration of the call `aipf.spectral.exact_mode_indices(model)` has
the model's float64 operator sets read their `NX`, `NY`, `NZ` rounded and its `OpsCache` build other grids
in float64. Everything is put back on exit: the model, its state dict and its cache are the ones it had.
A float32 set is never touched, and a float64 set has the float32 one's state-dict keys and shapes.

A float64 noisy run draws float64 normals: the same seed is not the float32 run's random stream, and the
two noisy trajectories are not comparable draw for draw.

The explicit integrators (`aipf.solve`) are unchanged by this option: they take no precision and run
exactly as before for every dtype, with their own float32 operator sets.

The drivers take `precision="fp64"` (and `aipf rollout --precision fp64`): the solver is handed a float64
copy of the model (`copy.deepcopy`, then cast; the caller's model keeps its dtype, so a later fp32 call
with it runs as before), and the initial state and box are cast to float64. The
initial state is the archive's modes as read (scattered `complex64`, then filtered), cast; only the
rollout itself is float64.
`aipf.rollout.fdt.run_one` takes it too, on a float64 copy of the model, and builds its homogeneous
state and `H(k)` in float64; `hessian_of_k` on its own evaluates in float32 unless told otherwise.

## The faster solver: `rollout_speedup`

`aipf.rollout.rollout_speedup` runs `rollout_imex`'s scheme knob for knob, `v_ext` and `kbt_field` included, with
the same precision rule, and takes options on how a step is executed. It also steps a batch of independent boxes
together and runs on several GPUs of one node.

    frames = rollout_speedup(model, rho_hat0, box, T, dt, n_steps, save_every=1, generator=None, info=None,
                             kB=..., m_stab=..., state_proj=..., ...,       # rollout_imex's knobs
                             rhs="auto", cell_fn="auto", precision="fp32", n_gpus=1)

| argument | one box | a batch of `B` boxes |
|---|---|---|
| `rho_hat0` | `(1, n, ...)`, as `rollout_imex` | `(B, n, ...)` |
| `box` | `(3,)` (`(2,)` in two dimensions) | `(3,)` for every row, or `(B, 3)` |
| `T`, `dt` | numbers | numbers, or `B` values |
| `generator` | `None` or a `torch.Generator` | `None`, or `B` different generators: a noisy batch needs one per row, and row `b` draws the noise `rollout_imex` draws from `generator[b]` |
| `v_ext`, `kbt_field` | as `rollout_imex` | one field each, shared by every row |
| returns | `(n_saved, n, ...)` on the CPU | `(n_saved, B, n, ...)` on the CPU |

Every option runs the same scheme: it changes the speed, and the result at most at round-off
([What is bit for bit](#what-is-bit-for-bit)). The defaults are chosen per run from the model's structure, the
dtype, the device type and the grid, never from a timing or from the memory free at the time, so the same call
makes the same choices on the same kind of GPU.

| option | values | what it does |
|---|---|---|
| `rhs` | `"auto"`, `"fused"`, `"model"` | `"fused"` evaluates the drift `div(M grad(mu_loc + W * rho))` itself in one pass, `mu_loc` and `M` once per cell and step; `"model"` calls the model's forward. `"auto"` takes `"fused"` for a `NonlocalKernel` whose `forward`, `mobility` and chemical potential are the class's own (not overridden in a subclass and not replaced on the instance) and that has no forward hook. The fused drift is checked against the forward on the initial state |
| `cell_fn` | `"auto"`, `"kernel"`, `"model"`, `"compile"`, a callable | the fused pass's per-cell `mu_loc` and `M`: a GPU kernel generated for the model (`"kernel"`), the model's own functions (`"model"`), those under `torch.compile`, or a hook `cell_fn(rho, kBT, T) -> (mu_loc, M or None)`. `"auto"` takes the kernel for a float32 state on CUDA when the model's per-cell work is at most `CELL_KERNEL_MAX_WORK` multiply-adds, else the model's functions. A hook and `"compile"` refuse `v_ext` and `kbt_field` |
| `precision` | `"fp32"`, `"tf32x3"`, `"fp16"` | the products of the cell kernel: IEEE at the run's dtype (the default); three TF32 products per float32 product, which differ from float32 at round-off; half-precision operands with float32 sums, for noisy ensembles only (refused without noise). The last two need the fused path and the kernel, on CUDA in float32 |
| `on_failure` | `"raise"`, `"stop_row"` | a row that fails raises for the whole batch, or stops alone ([below](#the-stabilisers-options-and-a-row-that-fails)) |
| `n_gpus` | an int `>= 1` | the GPUs of this node to run on ([Several GPUs](#several-gpus-n_gpus)) |
| `info` | a dict | receives what ran and why (below) |

Advanced options, which no run needs to set:

| option | values | what it does |
|---|---|---|
| `cell_chunk` | `"auto"`, an int, `None` | `"auto"` evaluates the per-cell functions of a box in chunks of whole planes of cells only where the box would not fit in the GPU's memory whole ([Large boxes](#large-boxes)); an int is the largest number of cells per evaluation, rounded down to whole planes and at least one plane, `None` never chunks. A batch is never chunked |
| `graph` | `"auto"`, `True`, `False` | capture each kind of step in a CUDA graph and replay it; `"auto"` does so on CUDA and steps without a graph where the capture fails, `True` raises there. A box split over GPUs captures its step up to the state projection where its memory allows, and refuses `True` ([Several GPUs](#several-gpus-n_gpus)) |
| `bound_eig` | `"auto"`, `"batched"`, `"exact"` | how `m_stab="bound"` with `refresh_every` recomputes its bound: on the GPU for every row at once (`"batched"`, which `"auto"` takes), or with `rollout_imex`'s own function row by row (`"exact"`) |
| `eig_method` | `"auto"`, `"kernel"`, `"torch"`, `"eigvalsh"` | the eigenvalue solve of `"batched"` |

The dtype is not an option: it follows the inputs, as in `rollout_imex` ([Precision](#precision)), and
`precision="fp64"` is refused with a pointer to `aipf.solve.precision.cast_pair`. Whatever `precision`, TF32 is off
for the run (in the worker processes of `n_gpus` too) and the caller's flags are put back afterwards, so they
change no bit. `stabiliser_log` is refused. `aipf.rollout.SpeedUpSPDE`, the engine behind `rollout_speedup`,
takes the same options and runs a batch through `.run(rho_hat0, boxes, T, dt, n_steps, save_every=...,
generators=...)`.

`info` receives `rhs`; `cell_fn` (`"cell_kernels"`, `"model"`, `"compile"` or `"callable"`, and `None` where `rhs`
is `"model"`), `cell_work` and `cell_work_max` (what the rule read) and `cell_fn_auto` (why `"auto"` took the
model's functions); `matrix_ops` and `mode_ops` (`"kernel"` or `"torch"`), with `matrix_ops_why` and
`mode_ops_why` ([The per-cell and per-mode products](#the-per-cell-and-per-mode-products));
`setup_check` (`"whole"`, `"cells+crop"` or `None`, [The check](#the-check-of-the-per-cell-function));
`projection_exit` and `projection_steps` ([The projection's exit](#the-projections-exit)); `graph` and
`graph_error`; `cell_chunk` and `cell_chunk_why`, with `memory_estimate`, `memory_total`, `memory_share` and
`cell_activations` (and, where a box is chunked, `memory_estimate_chunked`); `precision`, `dtype`, `cell_fn_check`
(the reduced-precision kernel's agreement with the model's functions) and `tf32_caller` (the caller's TF32 flags);
`fields` (the fields given); `n_clipped`, `min_eig`, `r_present_max`, `r_block_max` and `failures`
([one entry per row](#the-stabilisers-options-and-a-row-that-fails)); `loop_seconds`, the wall time of the stepping loop with setup and capture excluded (on
several GPUs rank 0's, and for a batch split by rows the slowest GPU's; a box split over GPUs or chunked has no
warm-up step before its loop, so there it includes the first steps' one-time costs, the graph's capture among
them, and a speed per step is best taken from the difference of two runs, as in the speed table below); and on
several GPUs `n_gpus`, `split` (`"box"` or `"rows"`), `launch`, `tf32_workers` (spawned workers) and, for a box,
`group_size` (the processes it is split over) and `projection_passes` (the state projection's passes, which a
split box counts besides `projection_steps`) or, for rows, each GPU's own record under `ranks`. `setup_check` and
`projection_exit` are recorded by the one-process engine only: a box split over GPUs or chunked on one GPU runs
the slab loop, which checks a per-cell function other than the model's own by the drift on its slab and ends its
projection when every rank's cells are admissible, and records neither key.

The `cell_fn` rule reads only the model's structure, never a timing. Its threshold, 20,000 multiply-adds per cell
(the local nets forward and back plus the mobility net), was measured on an H200 over 120 synthetic models of 2,
3 and 6 species (MLPs of width 8-128, 1-4 hidden layers, with and without a mobility net) and the published
models: below it the kernel was faster, above it the model's matrix products; two models within 3.5% of
break-even fell on the other side. On another GPU the crossover may move; force a side with `cell_fn`.

### The per-cell and per-mode products

On the fused path two more parts of the step run as kernels generated for the run:

- the per-cell matrix products, the flux `M grad(mu)` and the noise field `amp L w` (`L L^T = M + 1e-12 I`): one
  thread per cell, the Cholesky factor held in registers, both products from one read of `M`. A cell whose
  factor fails (a mobility that is not positive definite) is reported with `rollout_imex`'s message, at the same
  cell, and a `kbt_field`'s per-cell factor of the noise is applied in these products;
- the per-mode products, the gradient stage in Fourier space (`W h` and `i k`) and the update
  `A^-1 (h + dt F + dt k^2 M_s H h + dt n_hat)` from the forward transforms of the flux and the noise field (the
  divergences, the noise filter and the `k = 0` rule included): one thread per mode. The frozen operators
  `A^-1` and `dt k^2 M_s H` (and `W`) are then stored as real arrays, half the memory, since their imaginary
  parts are zero.

Each is taken on a CUDA device with run-time compilation (NVRTC), for a float32 or float64 state on two or three
axes with at most 8 species (`aipf.rollout.cell_matrix.MATRIX_KERNEL_MAX_N`,
`aipf.rollout.mode_update.MODE_KERNEL_MAX_N`), by a rule that reads the species, the axes, the dtype and the
device only (`cell_matrix.matrix_ops_rule`, `mode_update.mode_ops_rule`), once its kernels have compiled and
loaded (on a split box, on every rank). Otherwise, and always with
`rhs="model"`, the step runs torch's batched `cholesky_ex` and `einsum` products and the update's torch
expressions. The two agree at round-off. `info["matrix_ops"]` and `info["mode_ops"]` record which ran
(`"kernel"` or `"torch"`), `info["matrix_ops_why"]` and `info["mode_ops_why"]` why.

### The projection's exit

The state projection (`state_proj`) repeats a pass until every cell is admissible. The engine ends a step after
the projection's first admissibility test and reads one flag on the host, whether any row failed it (one small
copy and one wait per step); only where one did does it run the rest of the projection (with a graph, a graph of
its own). An admissible row keeps its state in every pass, so skipping the rest changes no bit, and where a row
failed, the same operations run as before: the frames are bit for bit those of a step that runs every pass. A run
whose state stays inside the trust domain (or above the floor) saves the rest of the projection in every step; a
run that leaves the domain in every step pays the wait (on an H200, 0.8-4.6% of a step for H/He at 24^3 with 1 to
36 rows). `info["projection_exit"]` is `True` (`None` for a run without a projection: the floor at
`state_clamp <= 0`) and `info["projection_steps"]` counts the steps in which a row failed the first test.

What the whole trust-domain projection costs in a step in which it runs does not depend on the model. For boxes of
32^3 cells with three species in float32 on an A100 it is 1.6 ms (`shift`) or 2.5 ms (`headroom`) for 16 boxes, and
0.45 ms or 0.6 ms for one. Its share of the step depends on the model: with a local net of about 25,000
multiply-adds per cell it adds 11% or 17% to a step of 16 boxes (14.3 ms) and 39% or 52% to a step of one (1.2 ms).

### The check of the per-cell function

The fused right-hand side with the chosen per-cell function is checked once on the initial state against the
model's forward, to `1e-4` of the largest drift in float32 (`1e-10` in float64). Up to `SETUP_CHECK_MAX_CELLS`
(2^23) cells, rows times the cells of a box, the check runs on the whole batch (`info["setup_check"]` is
`"whole"`). Above it, where the model's forward on the whole batch could take more memory than the steps do, the
check is bounded: the chosen function's `mu_loc` and `M` are compared with the model's own `f_local.mu_pointwise`
and `mobility` on every cell of the initial state, in runs of whole planes of at most 2^23 cells (skipped for the
model's own functions, which would be compared with themselves), and the fused right-hand side is compared with
the forward on a crop of the initial state, its first `SETUP_CHECK_CROP` (32) cells along each axis at the same
spacing, every row, with the crop of each field (`"cells+crop"`). Each comparison takes the same relative
tolerance. With `rhs="model"` there is no check (`None`). With `cell_fn="compile"` the compiled function is
compiled again at the shapes of those runs and of the crop, which slows the setup only.

### The stabiliser's options and a row that fails

`stabiliser_hessian`, `bound_present`, `bound_block_factor` and `keep_modes` mean what they mean in `rollout_imex`
([above](#the-stabiliser-m_stabbound-refreshes-and-the-log)), with either `rhs` and either `bound_eig`, inside the CUDA
graph too. `bound_present` is `(n,)` for every row or `(B, n)`, one mask per row; the others are one value for the
batch. In place of a `stabiliser_log`, `info` has one entry per row, or `None` for an option that is off:

| `info` key | per row |
|---|---|
| `n_clipped`, `min_eig` | with `stabiliser_hessian`: the number of matrices with a negative eigenvalue and the smallest eigenvalue, of the last `H` that was built (the setup's, unless a refresh found that `rho_bar` had moved) |
| `r_present_max` | with `bound_present`: the largest ratio of the present species over all freezes of `M_s`, the setup's included |
| `r_block_max` | with `bound_block_factor=True`: the largest factor, likewise |
| `failures` | with `on_failure="stop_row"`: `None`, or `{"step", "kind", "message"}` of what stopped the row |

With `"batched"`, each of `bound_present` and `bound_block_factor` adds one more eigenvalue solve per cell and refresh.

**`on_failure`.** By default an error in one row raises for the whole batch, at the next saved frame at the latest,
and a state that turns non-finite is an error only where a check of `M_s` or of the noise meets it. With
`on_failure="stop_row"` a row that fails stops alone. Its saved frames are NaN from the step that failed, and the other
rows run on as if it had not failed. The result of every step is checked as well, so a non-finite state is always a
failure, on the last step too. `kind` is

| `kind` | what failed |
|---|---|
| `state_nonfinite` | the state after the step |
| `cells_nonfinite`, `ratio_nonfinite`, `ms_nonfinite` | the cells' mobility, `r`, or `M_s` at a `"batched"` refresh |
| `refused` | `M_s` at a refresh on the host: `bound_eig="exact"`, `m_stab="max"` or the hook |
| `inv_singular` | the inverse of the frozen operator |
| `chol`, `chol_pred` | the Cholesky factor of the noise, at the state or at the predicted state |

The same failure can have another `kind` with another `bound_eig` or on another device: on CUDA a NaN mobility passes
the eigenvalue solve of `"max"` and the Cholesky factor, and is met in the state, at the same step. `step` is the step
that could not be done, counted from 1, so the last good state is that of `step - 1`. A stopped row still takes its
share of the time. Three failures are not the result of one row and raise in both modes: a refusal at the setup, an
eigenvalue solve that did not converge, and with `"batched"` a finite `k = 0` mode that moved (`"exact"` rebuilds `H`
there).

These options and `on_failure="stop_row"` run on one GPU with the box whole: with `n_gpus > 1` or a chunked box they are
refused.

### Graphs

On a CUDA device each kind of step is captured once in a CUDA graph and replayed. A model whose per-cell
functions read a tensor back to the host (`.item()`, `.tolist()`) cannot be captured: its run steps without
a graph, with the same frames, and `info["graph_error"]` says why. The engine remembers nothing between calls, so
with `graph="auto"` every call with such a model runs its setup, a warm-up step and the failed capture again;
give `graph=False` to skip the attempt.

The first call in a process compiles the kernels it runs (the cell kernels, the per-cell and per-mode matrix
kernels, and Triton's kernels), which can take minutes. The NVRTC kernels are kept between processes in
`AIPF_KERNEL_CACHE` and Triton's in `TRITON_CACHE_DIR` ([cli.md](cli.md#locations-aipfpaths)); without
`AIPF_KERNEL_CACHE` each process compiles its own.

### Large boxes

Large boxes need no option. A box whose run would not fit in the GPU's memory whole has its per-cell
functions evaluated in chunks of whole planes of cells, at most `AUTO_CELL_CHUNK` (2^23) cells per evaluation
and fewer where one chunk's network activations would take more than a sixteenth of the GPU's memory (on one GPU
through the same loop a split box runs). The choice compares an estimate of the unchunked run's peak memory, from
the grid, the batch, the species and the model's structure (`RUN_BYTES_PER_CELL`: bytes per cell
`a + b n + c n^2 + d K` for `n` species and `K` activations per cell of the model's largest local net, one set of
constants for the one-GPU engine and one for a GPU's slab of a split box), with 0.7 of the GPU's total memory
(`AUTO_CHUNK_MEMORY_SHARE`), never with what is free at the time, so the same call chunks the same way on the same
kind of GPU; `info["cell_chunk"]` and `info["cell_chunk_why"]` record the chunk and why, `info["memory_estimate"]`
and `info["memory_total"]` the estimate and the GPU's memory. The estimates were fitted to the peaks measured on an
H200 over synthetic models of 1-6 species and checked on the published ones. For the published H/He model they
keep a box whole up to 501^3 cells on one H200 and up to 633^3 on two, and chunk it above.

Chunks bound only the networks' activations, not the arrays over the whole box. A chunked run has its own
estimate (`RUN_BYTES_PER_CELL["chunked"]`: the slab loop's arrays over the whole box or slab plus one chunk's
activations), recorded as `info["memory_estimate_chunked"]`. Where even that is above 0.85 of the GPU's memory
(`CHUNKED_WARN_SHARE`), the box is still chunked, with a `RuntimeWarning` that it may run out of memory, and
`info["cell_chunk_why"]` names an `n_gpus` to split it over if it does. For the published H/He model that is from
845^3 cells on one H200 and from 1064^3 on two: the largest boxes that ran with both fields were 832^3 and 1056^3,
and 864^3 and 1080^3 ran out of memory ([Memory](#memory)).

The engine's estimate counts the models' own per-cell functions, which take more memory than the cell kernels, so
for the published H/He model `"auto"` chunks boxes from 502^3 to 704^3 cells on one GPU that run whole with
`cell_chunk=None` (the largest whole run with both fields, [Memory](#memory)). Those boxes take the chunked loop,
which runs without a CUDA graph and agrees with the engine at round-off (below); give `cell_chunk=None` to keep
the engine there.

A box that `"auto"` would chunk but whose options the chunked loop does not run (`rhs="model"`, `graph=True`,
`cell_fn="compile"`, the stabiliser's options, `keep_modes`, `on_failure="stop_row"`, `bound_eig="batched"` or an `eig_method` other than `"auto"`, whatever `m_stab` is, or a
model whose drift the fused right-hand side is not) raises
`torch.cuda.OutOfMemoryError` before anything runs, naming `cell_chunk`: change that option, or give
`cell_chunk=None` to run the box whole anyway (it may then run out of memory).

Chunks of 2^20 cells changed no bit of the per-cell evaluation (measured: the published H/He and Fe/B models,
cell kernels and the models' own functions, one GPU and two, five steps), nor did single planes with the cell
kernels (H/He); with the models' own functions single planes of 256 cells changed the last bits (the networks'
matrix products then see fewer rows). A chunked box also transforms the step's flux and noise field one channel
at a time, which bounds its peak memory and on some grids changes the last bits against the unchunked box (the
transform's rounding can depend on how many channels it takes together). On one GPU a chunked box runs that loop
instead of the engine, which agrees with the engine at float32 round-off (H/He 480^3 with both fields and noise, chunks of 2^20 cells, five
steps: within `1.4e-7` of the largest Fourier mode, as the split box, the `k = 0` mode bit for bit). A batch of several boxes is
never chunked.

### What is bit for bit

"Bit for bit" means `torch.equal` on every saved frame; "round-off" means the frames agree to float32 (or
float64) rounding carried through the steps, which the tests bound by `2e-4` (float32) and `1e-11` (float64) of
each frame's scale, the `k = 0` mode and the fluctuations measured separately. On the full rain column
(192 x 192 x 256 cells, near uniform: its fluctuations are about 1e-4 of the density) the float32 bound is `4e-4`
for the per-mode kernels and for `precision="tf32x3"`, as one ulp of the density is then a larger share of the
fluctuations.

| comparison | agreement | why |
|---|---|---|
| one box, `rhs="model"`, `state_proj="floor"`, against `rollout_imex`: with and without `v_ext` and `kbt_field`, every `noise_eval` and `m_stab`, the stabiliser's options and `keep_modes`, refreshed or not, float32 and float64, CPU and CUDA (with the graph), except the next line | bit for bit | the same kernels in the same order |
| the same with `m_stab="bound"` refreshed by `bound_eig="batched"` (the default) on CUDA | round-off (in float32 often no bit, as `M_s` is rounded to it) | the eigenvalues come from another solver than `rollout_imex`'s; `bound_eig="exact"` keeps the bits |
| one box, `rhs="model"`, `state_proj="domain"`, against `rollout_imex` | round-off | the engine projects every cell (a graph cannot skip cells), `rollout_imex` only the cells outside the domain, and for two species the distances to its edges then round differently |
| `rhs="fused"`, with either `cell_fn`, against `rollout_imex` | round-off | the drift's sums run in another order (in the kernel, in registers per cell) |
| the other rows of a batch in which one row stops (`on_failure="stop_row"`) against the batch in which it does not fail | bit for bit | no operation mixes rows |
| a row of a batch against its one-box run | round-off | the networks' matrix products and the transforms see a larger batch |
| CUDA graph against no graph; `refresh_every` against chained calls; the caller's TF32 flags on against off | bit for bit | the same operations |
| the per-cell and per-mode kernels (`matrix_ops`, `mode_ops` `"kernel"`) against torch's products | round-off | the kernels add in another order (per cell or per mode, in registers) |
| the projection's exit against a step that runs every pass | bit for bit | an admissible row keeps its state in every pass |
| `n_gpus=2`, one box split, against one GPU | round-off: within `1e-5` relative in the tests (`1e-12` in float64); on H/He 480^3 and Fe/B 512^3 with both fields, five steps without noise, the densities within `4e-6` of their largest value, as close to a float64 run as the one-GPU run (`3e-6` against `3e-6` for H/He, `6e-6` against `7e-6` for Fe/B); in the timed runs (H/He and the rain column with noise, Fe/B without), within `1.4e-7` of the largest Fourier mode, the `k = 0` mode bit for bit | the transforms over slabs add in another order, one channel at a time |
| `n_gpus=2`, one box split, with its CUDA graph against without | bit for bit | the same kernels |
| `n_gpus=2`, rows, against the same block of rows on one GPU | round-off, bit for bit where both run in processes with the same history | a spawned worker is a fresh process, and on CUDA a run's last bits can depend on what ran before it in the process |
| a chunked box against the same box unchunked, both through the slab loop | round-off on grids where the transform one channel at a time and the batched one differ (on CUDA, measured: 12x10, 16x16x24, 24^3, 32^3, 128^3, 192x192x256), bit for bit on others (16^3); the per-cell evaluation bit for bit with chunks of 2^20 cells, round-off with small chunks of the models' own functions | a chunked box transforms its flux and noise field one channel at a time, and the transform's rounding can depend on how many channels it takes together; a matrix product over fewer rows rounds differently |
| a chunked box on one GPU against the engine | round-off | the slab loop's transforms |
| `precision="tf32x3"` against `"fp32"` | round-off | three TF32 products per float32 product |
| `precision="fp16"` against `"fp32"` | not round-off: compare ensemble statistics only | half-precision operands move a trajectory by tens of percent of the fluctuation amplitude |

The local Hessian of the frozen operator, an autograd Hessian, can round its last bit differently on the first
calls in a process on CUDA; bit-for-bit comparisons warm it up first or share it between the two runs.

### Speed

Simulated nanoseconds per wall-clock day for one box (`86400 dt / (seconds per step)`), measured on H200 GPUs in
float32, every option not named at its default. The seconds per step come from the stepping loop's timer
(`info["loop_seconds"]`; for `rollout_imex`, which reports none, the wall time of the call): the difference
between a run of `10 + D` steps and one of 10, with `D` steps taking at least 5 s, median of three such pairs.
A batch of `B` boxes advances every box by one step per step, so it gives `B` times the figure per box.

| system, grid | `B` | `rollout_imex` | `rollout_speedup` | `cell_fn="model"` | `n_gpus=2` |
|---|---|---|---|---|---|
| H/He 24^3 | 1 | 59.3 | 743 | 577 | 75.6 |
| H/He 24^3 | 8 | 59.3 | 4,394 (549 each) | 2,511 (314 each) | 5,026 (628 each) |
| H/He 24^3 | 36 | 59.3 | 8,866 (246 each) | 4,411 (123 each) | 13,148 (365 each) |
| Fe/B 32^3 | 1 | 49.5 | 384 | 383 | 157 |
| Fe/B 32^3 | 8 | 49.5 | 755 (94.4 each) | 753 (94.2 each) | 1,306 (163 each) |
| Fe/B 32^3 | 36 | 49.5 | 863 (24.0 each) | 863 (24.0 each) | 1,666 (46.3 each) |
| H/He 240^3 | 1 | 2.13 | 14.0 | 5.61 | 23.4 |
| H/He 480^3 | 1 | 0.266 | 1.75 | 0.691 | 3.39 |
| Fe/B 512^3 | 1 | out of memory | 0.207 | 0.207 | 0.391 |
| rain column 192 x 192 x 256, both fields | 1 | 3.23 | 27.0 | 10.2 | 34.2 |

The runs: the published H/He model with noise (Itô, amplitude `kB T` at 7000 K, filter width 2), `m_stab="max"` and
the solver block of its declaration (trust-domain projection), `dt` 5 fs, `T` 7000 K (the rows of a batch at 7000,
6500 and 7500 K in turn); the published Fe/B model without noise, `m_stab="mean"`, trust-domain projection, `dt`
2 fs, `T` 1800 K (rows at 1800, 1700 and 1900 K); both from mean densities with small random fluctuations. The rain
column is `experiments/hhe/column.py`'s walled column at its declared settings, with its `v_ext` and a
`kbt_field` rising linearly from 3700 K at the top to 3900 K at the bottom, `dt` 5 fs. `rollout_imex` steps one box
at a time, so `B` boxes in turn give its `B = 1` figure in total. For Fe/B the default `cell_fn` is the model's
own functions (its per-cell work is above the threshold), so the two middle columns run the same configuration;
at 512^3 the default chunks its per-cell functions (2^21 cells per evaluation), on one GPU and on two, and
`rollout_imex` does not fit on one H200. The H/He state leaves the trust domain in every step, so its projection
runs every pass; the rain column's projection acts in a growing share of the steps (in about half of the first 450
and three quarters of the first 800), so its figures depend somewhat on how long the timed runs are.

For one box, the default run on one GPU was 6.6 to 12.5 times faster than `rollout_imex`. Splitting one box over
two GPUs gave 1.7 to 1.9 times one GPU on the boxes of 240^3 cells and more and 1.3 times on the rain column, and
batches gain from two GPUs, which take a block of rows each (1.1 to 1.9 times per box). One small box split over two
GPUs is slower than on one, though faster than `rollout_imex`: a split step exchanges slabs between the GPUs several
times per step, which a box of some ten thousand cells does not amortise.

Two more runs, the same protocol. H/He 480^3 from a state that stays inside the trust domain, where the
projection's exit skips the rest of the projection in every step (mean densities 0.354 and 0.354, fluctuations of
amplitude 0.01, a cell of 0.70711, against 0.40 and 0.38, 0.02 and 0.7071 for the H/He runs above): 3.07 ns/day on
one GPU, 4.64 on two. Fe/B 320^3
with noise (Itô, amplitude `kB T`, filter width 2, `m_stab="max"`, trust-domain projection, `clamp_rho` 1e-3, `dt`
5 fs, `T` 1800 K, mean densities 0.0525 and 0.0525 with fluctuations of amplitude 0.01, cell 1.0009), the model's
own functions by default: 1.80 ns/day on one GPU.

**Precision modes.** `precision="tf32x3"` and `"fp16"` against the default `"fp32"`, the same protocol, ns/day:

| run | GPUs | `"fp32"` | `"tf32x3"` | `"fp16"` |
|---|---|---|---|---|
| H/He 480^3, the speed table's run | 1 | 1.75 | 1.62 | 2.02 |
| H/He 480^3, from the state inside the trust domain | 1 | 3.07 | 2.68 | 3.97 |
| H/He 480^3, from the state inside the trust domain | 2 | 4.64 | 4.19 | 5.65 |
| rain column, both fields | 1 | 27.0 | 24.7 | 30.1 |
| rain column, both fields | 2 | 34.2 | 31.8 | 36.6 |
| Fe/B 320^3 with noise (above), `cell_fn="kernel"` | 1 | 1.48 | 2.84 | 4.25 |
| H/He 24^3, `B` = 1 | 1 | 743 | 745 | 751 |
| H/He 24^3, `B` = 36, per box | 1 | 246 | 231 | 266 |
| Fe/B 32^3 (the speed table's run, no noise), `cell_fn="kernel"`, `B` = 36, per box | 1 | 18.3 | 39.4 | refused |
| Fe/B 32^3 with noise (as Fe/B 320^3 above), `cell_fn="kernel"`, `B` = 36, per box | 1 | 42.6 | 73.1 | 116 |

Both modes need the cell kernel. For H/He, whose per-cell networks are small (3,792 multiply-adds per cell),
`"tf32x3"` is slower than `"fp32"` or no faster, and `"fp16"` gains up to 1.3 times. For Fe/B, whose per-cell work is
above the kernel threshold, the default is the model's own functions (1.80 ns/day at 320^3, 24.0 per box at 32^3
with `B` = 36); the kernel with reduced products is faster than that (`"tf32x3"` 1.6 times at both sizes, `"fp16"`
2.4 times at 320^3). `"fp16"` is for noisy ensembles only ([What is bit for bit](#what-is-bit-for-bit)).

### Memory

The published H/He model on H200s (150.1 GB each), five steps with noise, `m_stab="max"`, the cell kernels and the
per-mode kernels, from the state inside the trust domain above: the largest boxes that ran and the peak that
PyTorch's allocator reported per GPU (`torch.cuda.max_memory_allocated`), per cell of the box on one GPU (above the
state, which was on the GPU before the call) and per cell of the GPU's slab on two.

| run | GPUs | with both fields | bytes per cell | without fields | bytes per cell |
|---|---|---|---|---|---|
| chunked (`cell_chunk="auto"` above its threshold) | 1 | 832^3 | 187 | 864^3 | 163 |
| chunked | 2 | 1056^3 | 203 | 1104^3 | 179 |
| whole (`cell_chunk=None`) | 1 | 704^3 | 241 | 832^3 | 185 |
| whole | 2 | 720^3 | 712 | 720^3 | 688 |

The chunked runs ran out of memory at 864^3 with fields and 896^3 without on one GPU, and at 1080^3 with fields on
two. A box split over two GPUs whole is bound by the check of its per-cell function on the whole slab (the model's
own functions with autograd), not by the step. At 480^3 the default run took 24.4 GB on one GPU.

### Known limitations

- A small box (the 24^3 and 32^3 boxes above) is slower split over GPUs than on one; give `n_gpus > 1` large
  boxes or batches.
- A pair kernel evaluated by a lattice sum (the published Lennard-Jones model's) has no value at a bare `|k|` and
  is refused by `rollout_imex`'s frozen operator, and so by `rollout_speedup`.
- A model whose per-cell functions read a tensor back to the host (a Taylor local energy with
  `u_variable="difference"` reads its exponents with `.tolist()`) steps without a CUDA graph, which costs most
  on small boxes.
- On a box split over GPUs, the graph's first two steps (the warm-up and the capture) run their exchanges
  between the GPUs without the failure check: an error on one GPU there is not passed to the others, which
  wait until the process group's timeout (ten minutes) and the run then fails without that error's message.
  `graph=False` keeps the check in every step.
- Triton compiles the noise draw of a split box (and the tiled cell kernels and the batched eigenvalue kernel)
  into its cache, `TRITON_CACHE_DIR` (by default under the home directory), a new entry whenever the sizes and
  offsets it is called with fall into a new pattern (Triton specialises on their divisibility by 16). On a
  network file system, processes that write the same entry at the same moment can
  fail to read it back: with 8 processes compiling the same kernel together, 40 of 200 compiles raised
  `FileNotFoundError` or, in a new folder, an `ImportError` of Triton's own `cuda_utils.so` on an NFS folder,
  none of 200 on a node-local disk. On a split box this fails one GPU's run, and in the graph's first two steps
  the others then wait for the timeout (above). Keep `TRITON_CACHE_DIR` on a local disk.
- `stabiliser_log` is refused.

### Several GPUs: `n_gpus`

`n_gpus=2` splits one box over two GPUs: each GPU holds a slab of the box, the transforms run over the whole
box, and the noise is the one-GPU draw, so the frames differ from a one-GPU run only at round-off. A batch of
boxes is spread over the GPUs by rows instead, each block of rows run as one batch on one GPU. The call starts
one worker process per GPU and returns the frames as before; the model must pickle (its class importable by
module path), and a script that calls it must start from `if __name__ == "__main__":`. `v_ext` and `kbt_field`
are checked in the calling process before any worker starts, and each GPU moves only its slab of them to its
memory. The frames come back through a file in the temporary directory (`TMPDIR`), one copy of the trajectory.
A box split over GPUs refuses `rhs="model"`, `graph=True`, `cell_fn="compile"`, the batched bound refresh
(`bound_eig` and `eig_method` stay `"auto"`, and a refresh runs `rollout_imex`'s exact eigenvalues) and a model
whose drift the fused right-hand side is not (the rule of `rhs="auto"`), all before any worker starts. With
`graph="auto"` an unchunked split box captures each GPU's step up to the state projection in a CUDA graph: its
first step runs as it is (a warm-up), its second is captured and replayed, and the later ones are replayed; the
state projection, which decides on the host whether to act, runs outside the graph. The frames are bit for bit
those without the graph. The graph keeps the step's memory in a pool of its own, so it is taken only where a
GPU's estimated peak with it, the slab estimate above plus `GRAPH_BYTES_PER_CELL_SPECIES` (125) bytes per cell and
species, is within 0.7 of the GPU's total memory (the smallest GPU the process sees, so that the ranks of one
machine decide alike); that allowance was measured with the published H/He model and checked with the Fe/B model.
A chunked box, split or on one GPU, steps without a graph. `info["graph"]` says whether the steps were replayed and
`info["graph_error"]` why not. A per-row `noise["kBT_noise"]` reaches each block of rows cut to its rows. Each
worker runs with TF32 off and records the settings it ran with in `info["tf32_workers"]`.

Under `torchrun --nproc_per_node=N`, run the same script with `n_gpus=N`: the launch's processes are used,
each on its local GPU, and rank 0 returns the frames while the others return `None`. A split box gathers each
saved frame on rank 0 only. A batch split by rows meets, once every block is done, in a CPU (gloo) group of its
own that waits up to a week for the slowest block, so ranks with shorter blocks (or none, when `B < N`) do not run
into the default group's timeout; rank 0 then collects the frames one saved frame at a time on the CPU, and every
rank's generators of every row end where a one-GPU run leaves them.

## Outputs

`spinodal_<run>_<det|s<seed>>.npz`: `t_model`, `Phi_model`, `L_model`, `Sk_model`, `t_md`, `Phi_md`,
`L_md`, `Sk_md`, `box_L`, `T_K`, `t_fields`, `c_model`, `c_md` (fields every `field_stride` frames),
`rho_hat_final`.

`<run>_<det|s<seed>>.npz` (slab): `t_model`, `t_md`, `prof_model`, `prof_md`, `x_poor_model`,
`x_rich_model`, `x_poor_md`, `x_rich_md`, `width_model`, `width_md`, `Phi_model`, `Phi_md`, `box_L`,
`T_K`, `t_fields`, `c_model`, `c_md`, `rho_hat_final`.

`MANIFEST.json`: system, driver, checkpoint and md5, the noise declaration, the request (with the
declaration used, and `precision` for an fp64 run) and the files written. An fp64 run's
`rho_hat_final` is `complex128`.

## Example

    aipf rollout spinodal --system hhe --ckpt published --run cube_x0.50_T07000 --seeds \
        --t-end 0.2 --dt 1e-4 --save-ps 0.02 --device cuda --out data

needs the H/He raw root (`fields/modes_800GPa/cube_x0.50_T07000/modes.npz`) and writes
`spinodal_cube_x0.50_T07000_det.npz` and `MANIFEST.json`.

## The H/He rain column

`experiments/hhe/column.py` is a system-specific driver: a column of H/He under gravity, with walls
(`walled`) or a mirror plane (`mirror`), declared in `defaults["column"]` (its own `Noise`, the
gravity masses, the trained temperature window, the solver block). Every flag is required:

    python -m experiments.hhe.column --ckpt published --geometry {walled,mirror} --T T --x-he X
        --rho-tot RHO --dx DX --bond BOND --wall-width W --ic-noise A --t-end T --dt DT --save-ps S
        --grid GX,GY,GZ --seed N --field-stride K --noisy {yes,no} --device DEV --out DIR
        [--wall-amp A] [--t-profile linear,T_top,T_bottom | step,T_flat,T_hot,frac,width]
        [--allow-t-edge] [--resume-from FILE] [--chunk N]

run from the repository root; `--help` describes each flag.

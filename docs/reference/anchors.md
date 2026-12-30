# Measuring the anchor tables

An anchor is a number measured in molecular dynamics (MD) at one state (composition, temperature,
pressure) that the training holds the model to. `aipf.pipeline.structure_factor` measures the anchors of
a uniform mixture of two or more species and collects them in two tables, one row per state:

- the **mobility table**: the mobility matrix at zero wavenumber, for the loss term `L_M`;
- the **structure table**: the structure factor `S_ab(k)`, for `L_S`, and its concentration part at zero
  wavenumber, `S_cc(0)`, for `L_bulk`.

The training reads them with `AnchorTables.load` ([training.md](training.md#anchor-tables)). The method
is fixed. A system chooses the numbers of one `AnchorProcedure`, never the method.

> **Look at `S_cc(k)` before you trust a new system, and choose `structure_order` by it.** `S_cc(0)` comes from a fit
> to the shells below `structure_k_max`, and the fitted curve must follow them.
>
> - **Order 1** can only fall with `k`. If `S_cc(k)` rises from `k = 0`, as it can when unlike neighbours are
>   preferred, the fit gives no error: it returns `L = 0` and a flat average, with `S_cc(0)` too high and `gamma` too
>   low. So **in order 1, `L` at zero together with a rising curve means that `S_cc(0)` is not measured.** `L` is the
>   column `Scc0_L`; for three or more species, look for an eigenvalue at zero. The solver ends at a very small
>   number, not at an exact zero. `L` at zero alone is no fault: an ideal mixture has a flat curve, and about half of
>   its noisy fits give it.
> - **Order 2** has one more term, `k^4 Q`, and `L` and `Q` may have either sign. It can rise or fall from `k = 0`, and
>   `L` at zero says nothing about the fit. The price is noise: `gamma` of a single run scatters more.
>
> Order 1 can also be wrong for a curve that falls, if its shape is another one. Draw both fitted curves, from the
> `A`, `L` and `Q` that `fit_concentration_zero` returns, over the measured points and their scatter between runs.
> Choose the order from `S_cc(k)` alone, never by how well `gamma` agrees with other data.

## The procedure

The input of a run is its Fourier amplitudes `rho_a(k)`: for each frame, the sum of `exp(-i k r)` over the
atoms of species `a`, at the wavevectors `k = 2 pi n / L` of the box ([data.md](data.md#modes)).

1. **Window.** Drop the fraction `window_start` of the frames from the start of the run. The rest is the
   equilibrium window, and every average below is over its frames.
2. **Structure factor.** A shell is the set of modes with equal `|k|`. Average over the frames and over the
   modes of each shell:

   $$
   S_{ab}(k) = \frac{1}{V} \left\langle \mathrm{Re}\, \rho_a(k)\, \rho_b(k)^* \right\rangle
   $$

   The mean amplitude is not subtracted. `V` and `k` are those of the
   [reference box](data.md#the-reference-cell); under the rule `time_mean` this is the mean box of the window.
   The mode `k = 0` is not used.
3. **Concentration part.** With the total density `rho_tot` and the species present,

   $$
   S_{cc}(k) = \frac{Z\, S(k)\, Z^T}{\rho_{tot}}, \qquad
   S_{id} = Z\, \mathrm{diag}(x)\, Z^T .
   $$

   `x` are the mole fractions and `S_id` is the value for an ideal mixture. `m` is one less than the number of
   species present, and `Z` has one row for each of the first `m` present species `i`:

   $$
   Z_{ij} = \delta_{ij} - x_i \ \mathrm{for\ a\ present}\ j, \qquad Z_{ij} = 0 \ \mathrm{for\ an\ absent}\ j .
   $$

   Two species have `Z = (x_1, -x_0)`, so `S_cc` is one number and `S_id = x (1 - x)`. With more species, `S_cc`
   is an `(m, m)` matrix.
4. **Fit to zero wavenumber.** Over the shells `0 < k < structure_k_max` (the limit itself is left out), fit

   $$
   S_{fit}(k) = \left[ A + k^2 L \right]^{-1} \ (\mathrm{order\ 1}) \quad \mathrm{or} \quad
   \left[ A + k^2 L + k^4 Q \right]^{-1} \ (\mathrm{order\ 2}), \qquad S_{cc}(0) = A^{-1} .
   $$

   All matrices are symmetric. In order 1, `A` is positive definite (all its eigenvalues are above zero) and `L` is
   positive semi-definite (its eigenvalues are zero or above). In order 2, the eigenvalues of `A`, `L` and `Q` may have
   either sign, but the fitted inverse must be positive definite at every shell of the fit. The fit is least squares
   in `S_cc`, not in its inverse. The residual of a shell with `n_s` modes is

   $$
   n_s\, R \left( S_{cc}(k) - S_{fit}(k) \right) R, \qquad R = S_{id}^{-1/2},
   $$

   and its squares are summed over all matrix elements. For two species, order 1 is the fit of `a / (1 + b k^2)`
   with `a, b >= 0`. The misfit of order 2 is never above that of order 1.

   In order 2 the best `A` may have an eigenvalue at or below zero. Then `S_cc(0)` is infinite. This is a result and
   no failed fit: the smallest `gamma` of the next step is set to 0, so the run is unstable.
5. **Class of a run.** The stability of the mixture is measured by

   $$
   \gamma = \mathrm{eigenvalues\ of}\ S_{id}^{1/2}\, S_{cc}(0)^{-1}\, S_{id}^{1/2}, \quad \mathrm{ascending},
   $$

   which is `x (1 - x) / S_cc(0)` for two species. It is 1 for an ideal mixture and 0 where the uniform
   mixture becomes unstable (the spinodal). The smallest value, `gamma_1`, decides: the run is **mixed** if
   `gamma_1 >= mixed_min`, **unstable** if `gamma_1 <= unstable_max`, else **unsure**. A run whose fit failed
   is unsure, and is listed.
6. **Mobility of a run.** `run_mobility` in `aipf.pipeline.anchors` compares frames a time `dt` apart:

   $$
   M_{ab}(k; dt) = \frac{\left\langle \mathrm{Re}\, \delta\rho_a(k)\, \delta\rho_b(k)^* \right\rangle}
   {2\, k_B T\, k^2\, V\, dt}, \qquad \delta\rho = \rho(t + dt) - \rho(t) .
   $$

   `k_B T` is the thermal energy: the Boltzmann constant times the temperature, in the energy unit of the model.
   In each shell a straight line in `dt`, over the `lags` with `dt >= min_lag`, gives the value at `dt = 0`.
   A straight line in `k^2` through these values, over the shells `k <= extrapolation_k_max`, gives the value
   at `k = 0`: `M_zero_wavenumber`. Both lines are plain least squares: every lag has the same weight, and so has
   every shell. (The shells of this step are bins as wide as the smallest wavenumber.)
7. **Class of a state.** A state is mixed if at least the fraction `agreement` of its runs is mixed and none is
   unstable. It is unstable if at least that fraction is unstable and none is mixed. Else it is unsure.
8. **One row per state.** `S_ab(k)` is averaged over all runs of the state with equal weight, and steps 3 and 4
   are done once on the average: this gives the `S_cc(0)` of the table. `M_zero_wavenumber` is averaged over the
   same runs. Only the rows of mixed states can anchor a training. Being mixed is necessary, not sufficient: the
   loader also drops every row at or below the temperature that `anchor_rules.T_min_by_pressure` gives for the
   pressure.

**Why the residual is scaled by `R`.** The matrix `S_cc` leaves out the last species, so its elements depend
on the order in which the species are named. The scaling removes this: another order only rotates (or
mirrors) the scaled matrix, and the sum of squares over all its elements stays the same. So the best fit, and
with it `gamma`, does not depend on the order. For two species `R` is one number and changes nothing.

**Why all runs of a mixed state are kept.** The `gamma_1` of a run is noisy. Leaving out the runs with a low
value would leave out the runs whose `S_cc` came out high by chance, and the average would be too low. So
runs are never dropped one by one: the state is used with all its runs, or not at all.

## The numbers a system chooses

All fields of `AnchorProcedure` are required; none has a default. Use one `AnchorProcedure` for all states of a
system. The tables do not store it, so record it beside them.

| field | meaning | unit | step | example |
|---|---|---|---|---|
| `window_start` | fraction of the frames dropped from the start | none | 1 | 0.5 |
| `structure_order` | 1 or 2: the fitted inverse goes up to `k^2` or `k^4` | none | 4 | 2 |
| `structure_k_max` | the fit of `S_cc(0)` reads the shells below it | 1/length | 4, 8 | 0.9 1/Angstrom |
| `mixed_min` | a run is mixed from this `gamma_1` up | none | 5 | 0.15 |
| `unstable_max` | a run is unstable from this `gamma_1` down | none | 5 | 0.05 |
| `lags` | the time differences `dt`, three or more, increasing | frames | 6 | 1 to 10 |
| `min_lag` | shorter lags are not used in the line in `dt` | time | 6 | 0.06 ps |
| `extrapolation_k_max` | the line in `k^2` reads the shells up to it | 1/length | 6 | 1.5 1/Angstrom |
| `agreement` | fraction of the runs that must have the class of the state | none | 7 | 0.8 |

The last column is an example for liquid metals, not a default. Checks before you use your numbers:

- **The time between frames.** `lags` are in frames: the example values belong to a frame interval of 0.02 ps.
  All runs measured with one `AnchorProcedure` need the same frame interval.
- **Shells below `structure_k_max`.** The fit needs at least three in order 1 and five in order 2, and should have
  ten or more. A noisy curve with few shells (about four in order 1, up to eight in order 2) can have two minima, and
  `gamma` then depends on where the solver starts. In order 2 such a curve can also give an infinite `S_cc(0)` for a
  stable mixture. A larger box has more shells.
- **Three or more species: a composition change that hardly occurs.** Compare the eigenvalues of
  `S_id^(-1/2) S_cc(k) S_id^(-1/2)` at one `k`. If the smallest is a hundred times below the largest or less, as strong
  order between two of the species can make it, a noisy curve is easily overfitted and the smallest `gamma` of a run
  can be far off, in both orders. More frames and more shells help.
- **`min_lag` against the time between frames.** If it leaves fewer than three lags, `run_mobility` uses all lags
  and gives no message.

## Example

`states` holds the measured input: for each state the temperature, the atom numbers in the order of `species`,
and the runs. A run is its amplitudes `(frames, species, modes)`, its box edges `(frames, 3)` and its integer
mode labels `(modes, 3)`.

```python
import pprint

import numpy as np

from aipf.pipeline import (AnchorProcedure, anchor_columns, anchor_tables, mode_covariance, run_mobility,
                           shell_structure_factor, state_anchor)

species = ("A", "B")
kB = 8.617333262e-5            # eV/K
frame_interval = 0.02          # ps between frames
reference_rule = "time_mean"   # the rule the mode labels were chosen under
procedure = AnchorProcedure(
    window_start=0.5, structure_order=2, structure_k_max=0.9, mixed_min=0.15, unstable_max=0.05, agreement=0.8,
    lags=tuple(range(1, 11)), min_lag=0.06, extrapolation_k_max=1.5)

anchors = []
for temperature, counts, runs in states:
    structures, mobilities = [], []
    for amplitudes, boxes, labels in runs:
        window = procedure.window(len(amplitudes))
        rho, box = amplitudes[window], boxes[window]
        structures.append(shell_structure_factor(
            mode_covariance(rho), box, labels, reference_rule=reference_rule))
        mobilities.append(run_mobility(
            rho, box, labels, temperature=temperature, thermal_energy=kB * temperature,
            frame_interval=frame_interval, band=(0.0, 1.5), reference_rule=reference_rule,
            **procedure.mobility()).M_zero_wavenumber)
    anchor = state_anchor(structures, mobilities, counts=counts, temperature=temperature, procedure=procedure)
    print(temperature, anchor.state, anchor.run_gamma.round(3), anchor.failed_runs)
    anchors.append(anchor)

m_table, s_table = anchor_tables(anchors, species)
np.savez("M_table.npz", **m_table)
np.savez("S_table.npz", **s_table)
pprint.pprint(anchor_columns(species, x_channel=1), sort_dicts=False)
```

`anchor_tables` returns two dictionaries of arrays; `np.savez` writes them to files. The last line prints the
`columns` block to declare in `defaults["training"]["tables"]`:

```python
{'phase': {'mobility': 'single_phase', 'structure': 'anchor_eligible'},
 'temperature': 'T_K',
 'densities': ('rho_A', 'rho_B'),
 'composition': 'x_B',
 'mobility': 'M_k0',
 'shells': 'k_shells',
 'structure': 'S_k',
 'bulk_target': 'Scc0',
 'bulk_sigma': None,
 'bulk_ok': None}
```

Declare `row_weight` as `None` in the same `tables` block. [training.md](training.md#anchor-tables) lists its
other keys.

- **Order of the species.** `counts`, the channels of the amplitudes, the mobilities and `species` must all have the
  same order. A swap of two species that are both present cannot be detected.
- **From an archive.** `record = ModesRecord.load(directory)` reads a run that `aipf modes` wrote. Its amplitudes are
  `(frames, modes, species)`, so pass `record.amplitudes.transpose(0, 2, 1)`, with `record.boxes` and
  `record.labels`. `record.dt_frame` is the time between frames, and `recorded_reference(directory)` the
  reference rule. Both names are in `aipf.pipeline.modes`. The archive must hold one channel per species
  (`mode_fields` `"per_type"`), and its `k_cut` must reach the largest of `structure_k_max`,
  `extrapolation_k_max` and the training's `defaults["k_fit_stat"]`.
- **`x_channel`.** Two species must pass the system's own `table_keys["x_channel"]`, 0 or 1: it says which species
  the composition column belongs to. Three or more species must not pass it; their block names one fraction per
  species and the column `active`.
- **`band`.** `run_mobility` requires it and raises an error if no shell lies in it, but only its other result
  `M_window` uses it. No table here does.
- **Pressure.** One pair of tables holds the states of one pressure, and no column names it. Write one pair per
  pressure.
- **Another function has a similar name.** `anchor_table` in `aipf.pipeline.anchors` collects the mobility of a
  campaign, one row per run. `anchor_tables` returns the two tables of this page, one row per state.

## What is refused or reported

- **A failed fit** is never silent. For a run, a warning is logged, `StateAnchor.failed_runs` holds its index and the
  reason, and the column `n_failed_fits` counts it. If the fit of the average fails, `Scc0`, `Scc0_sigma`, `Scc0_L`,
  `Scc0_Q` and `gamma` of the row are `NaN`, `Scc0_converged` is false, and a warning names the row. If that state is
  mixed, the row still anchors `L_M` and `L_S`, but not `L_bulk`.
- **An infinite `S_cc(0)`** (order 2) is not counted as a failed fit. A run that has one is unstable, its value in
  `StateAnchor.run_gamma` is 0, and there is no message. If the average of the runs has one, `Scc0` and
  `Scc0_sigma` of the row are `NaN`, `gamma` starts with 0, `Scc0_converged` is true, and a warning names the row. The
  row does not anchor `L_bulk`.
- **A fit that is infinite between the shells** (order 2) is reported, not refused: the fitted inverse is positive
  definite at the shells, but not everywhere between `k = 0` and the last shell. A warning names the state and the
  runs. If it is the fit of the average, `Scc0_positive` is false, and a mixed row still anchors `L_bulk`. Look at its
  `S_cc(k)`, and leave the row out if the fit is wrong.
- **Impossible input** is refused, with the first bad entry in the message: mode labels that are not whole numbers
  (wavevectors, for example), a covariance that no amplitudes can have, a zero count for a species whose `S_ab(k)`
  is not zero, and an `S_cc(k)` below `structure_k_max` with a negative eigenvalue. In order 2, a curve that is
  singular to round-off at a shell is a failed fit.
- **A mobility with a negative eigenvalue** is reported, not refused. If the average over the runs has one on the
  species present, a warning gives the temperature and the eigenvalue, and the row keeps the matrix.
- **Runs with different shells.** The average uses the leading shells that all runs have. It is refused if a
  shell has different numbers of modes in two runs, or wavenumbers more than 1 % apart (`POOL_K_RTOL`).
- **Unequal box edges.** Modes are one shell only if their `|k|` agree to a relative `1e-6` (`SHELL_RTOL`). If the
  edges of a cubic box differ by more, its shells split into smaller ones, and the runs of a state may then be
  refused as above. Keep the three edges equal in the MD, or choose the labels of all runs on one stated
  [reference cell](data.md#the-reference-cell). The stated cell must have equal edges too, or the shells split.
- **A state with one species** has no concentration part and is refused.
- **Shells beyond `structure_k_max`** are not an error. Pass all of them: they do not enter `S_cc(0)`, but the
  table keeps them, and `L_S` reads the shells up to its own limit, `defaults["k_fit_stat"]`.

## The columns

`n` is the number of species in the tables. Length, time and energy are in the units of your input: the box edges,
`frame_interval` and `thermal_energy`. A dash means that the column has no unit.

| table | column | shape | unit | meaning |
|---|---|---|---|---|
| both | `T_K` | `(rows,)` | kelvin | temperature |
| both | `x_<species>` | `(rows,)` | - | mole fraction, one column per species |
| both | `rho_<species>` | `(rows,)` | 1/length^3 | number density, one column per species |
| both | `active` | `(rows, n)` bool | - | the species present |
| both | `state_class` | `(rows,)` | - | `mixed`, `unsure` or `unstable` |
| both | `n_runs`, `n_failed_fits` | `(rows,)` | - | the runs of the state, and those whose own fit failed |
| mobility; structure | `single_phase`; `anchor_eligible` | `(rows,)` bool | - | a mixed state: the row can anchor |
| mobility | `M_k0` | `(rows, n, n)` | 1/(energy x length x time) | the average `M_zero_wavenumber` |
| structure | `k_shells` | `(rows, shells)` | 1/length | wavenumber of each shell |
| structure | `n_modes` | `(rows, shells)` | - | number of modes of each shell in one run |
| structure | `S_k` | `(rows, shells, n, n)` | 1/length^3 | the average `S_ab(k)`, for every shell that all runs have |
| structure | `Scc0`, `Scc0_sigma` | `(rows,)`; `(rows, n-1, n-1)` if `n > 2` | - | `S_cc(0)` and the error of its fit |
| structure | `Scc0_L` | as `Scc0` | length^2 | the fitted `L`; order 1: at zero, look at the curve (page top) |
| structure | `Scc0_Q` | as `Scc0` | length^4 | the fitted `Q`; zero in order 1 |
| structure | `gamma` | `(rows, n-1)` | - | `gamma` of the average, ascending |
| structure | `Scc0_n_shells`, `Scc0_converged` | `(rows,)` | - | the shells fitted, and whether the fit succeeded |
| structure | `Scc0_positive` | `(rows,)` bool | - | false if the fit failed, or is infinite somewhere |

States of every class have a row. Unused places are `NaN`: the shell columns beyond the last shell of a row, and
`Scc0`, `Scc0_sigma`, `Scc0_L`, `Scc0_Q` and `gamma` beyond the species present. Take care with two columns:

- **`Scc0_sigma` is the error of the fit alone**, and no training weight. It assumes that the noise of a shell
  goes as `1 / n_s`. It is smaller than the scatter between independent runs, most of all near the instability:
  about half of it or less at `gamma = 0.03`. `anchor_columns` therefore declares `bulk_sigma` as `None`.
- **`Scc0` of an unstable state** and its error can be finite numbers but mean nothing. Only the class counts.

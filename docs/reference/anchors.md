# Measuring the anchor tables

An anchor is a number measured in molecular dynamics (MD) at one state (composition, temperature,
pressure) that the training holds the model to. `aipf.pipeline.structure_factor` measures the anchors of
a uniform mixture of two or more species and writes two tables, one row per state:

- the **mobility table**: the mobility matrix at zero wavenumber, for the loss term `L_M`;
- the **structure table**: the structure factor `S_ab(k)`, for `L_S`, and its concentration part at zero
  wavenumber, `S_cc(0)`, for `L_bulk`.

The training reads them with `AnchorTables.load` ([training.md](training.md#anchor-tables)). The method
is fixed. A system chooses the numbers of one `AnchorProcedure`, never the method.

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

   `x` are the mole fractions and `S_id` is the value for an ideal mixture. `Z` has one row for each present
   species but the last: 1 at species `i`, minus `x_i` at every present species. Two species have
   `Z = (x_1, -x_0)`, so `S_cc` is one number and `S_id = x (1 - x)`. With more species, `S_cc` is an `(m, m)`
   matrix, `m` one less than the number of species present.
4. **Fit to zero wavenumber.** Over the shells `0 < k < structure_k_max` (the limit itself is left out), fit

   $$
   S_{cc}(k) = \left[ A + k^2 L \right]^{-1}, \qquad S_{cc}(0) = A^{-1},
   $$

   with `A` positive definite and `L` positive semi-definite. The fit is least squares in `S_cc`, not in
   its inverse. The residual of a shell with `n_s` modes is

   $$
   n_s\, R \left( S_{cc}(k) - \left[ A + k^2 L \right]^{-1} \right) R, \qquad R = S_{id}^{-1/2},
   $$

   and its squares are summed over all matrix elements. For two species this is the fit of
   `a / (1 + b k^2)` with `a, b >= 0`.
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

   In each shell a straight line in `dt`, over the `lags` with `dt >= min_lag`, gives the value at `dt = 0`.
   A straight line in `k^2` through these values, over the shells `k <= extrapolation_k_max`, gives the value
   at `k = 0`: `M_zero_wavenumber`. (The shells of this step are bins as wide as the smallest wavenumber.)
7. **Class of a state.** A state is mixed if at least the fraction `agreement` of its runs is mixed and none is
   unstable. It is unstable if at least that fraction is unstable and none is mixed. Else it is unsure.
8. **One row per state.** `S_ab(k)` is averaged over all runs of the state with equal weight, and steps 3 and 4
   are done once on the average: this gives the `S_cc(0)` of the table. `M_zero_wavenumber` is averaged over the
   same runs. Only the rows of mixed states anchor a training.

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
| `structure_k_max` | the fit of `S_cc(0)` reads the shells below it | 1/length | 4, 8 | 0.9 1/Angstrom |
| `mixed_min` | a run is mixed from this `gamma_1` up | none | 5 | 0.15 |
| `unstable_max` | a run is unstable from this `gamma_1` down | none | 5 | 0.05 |
| `lags` | the time differences `dt`, three or more, increasing | frames | 6 | 1 to 10 |
| `min_lag` | shorter lags are not used in the line in `dt` | time | 6 | 0.06 ps |
| `extrapolation_k_max` | the line in `k^2` reads the shells up to it | 1/length | 6 | 1.5 1/Angstrom |
| `agreement` | fraction of the runs that must have the class of the state | none | 7 | 0.8 |

The last column is an example for liquid metals, not a default. Two checks before you use your numbers:

- **Shells below `structure_k_max`.** The fit needs at least three and should have ten or more. A noisy curve
  with about four shells can have two minima, and `gamma` then depends on where the solver starts. A larger
  box has more shells.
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
    window_start=0.5, structure_k_max=0.9, mixed_min=0.15, unstable_max=0.05, agreement=0.8,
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

The last line prints the `columns` block to declare in `defaults["training"]["tables"]`:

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

- **From an archive.** `record = ModesRecord.load(directory)` reads a run that `aipf modes` wrote. Its amplitudes are
  `(frames, modes, species)`, so pass `record.amplitudes.transpose(0, 2, 1)`, with `record.boxes` and
  `record.labels`. `record.dt_frame` is the time between frames, and `recorded_reference(directory)` the
  reference rule. Both names are in `aipf.pipeline.modes`. The archive must hold one channel per species
  (`mode_fields` `"per_type"`).
- **`x_channel`.** Two species must pass the system's own `table_keys["x_channel"]`, 0 or 1: it says which species
  the composition column belongs to. Three or more species must not pass it; their block names one fraction per
  species and the column `active`.
- **`band`.** `run_mobility` requires it, but only its other result `M_window` uses it. No table here does.
- **Pressure.** One pair of tables holds the states of one pressure, and no column names it. Write one pair per
  pressure.
- **Another function has a similar name.** `anchor_table` in `aipf.pipeline.anchors` collects the mobility of a
  campaign, one row per run. `anchor_tables` writes the two tables of this page, one row per state.

## What is refused or reported

- **A failed fit** is never silent. The run counts as unsure, a warning is logged, `StateAnchor.failed_runs` holds
  its index and the reason, and the column `n_failed_fits` counts such runs. If the fit of the average fails, the
  row keeps `NaN` in `Scc0`, `Scc0_converged` is false, and a warning names the row. If that state is mixed, the
  row still anchors `L_M` and `L_S`, but not `L_bulk`.
- **Runs with different shells.** The average uses the leading shells that all runs have. It is refused if a
  shell has different numbers of modes in two runs, or wavenumbers more than 1 % apart (`POOL_K_RTOL`).
- **Unequal box edges.** Modes are one shell only if their `|k|` agree to a relative `1e-6` (`SHELL_RTOL`). If the
  edges of a cubic box differ by more, its shells split into smaller ones, and the runs of a state may then be
  refused as above. Keep the three edges equal in the MD, or choose the labels of all runs on one stated
  [reference cell](data.md#the-reference-cell).
- **A state with one species** has no concentration part and is refused.
- **Shells beyond `structure_k_max`** are not an error. Pass all of them: they do not enter `S_cc(0)`, but the
  table keeps them, and `L_S` reads the shells up to its own limit, `defaults["k_fit_stat"]`.

## The columns

`n` is the number of species in the tables.

| table | column | shape | meaning |
|---|---|---|---|
| both | `T_K` | `(rows,)` | temperature |
| both | `x_<species>`, `rho_<species>` | `(rows,)` | mole fraction and number density, one column each per species |
| both | `active` | `(rows, n)` bool | the species present |
| both | `state_class` | `(rows,)` | `mixed`, `unsure` or `unstable` |
| both | `n_runs`, `n_failed_fits` | `(rows,)` | the runs of the state, and those whose own fit failed |
| mobility | `single_phase` | `(rows,)` bool | the state is mixed: the row anchors |
| mobility | `M_k0` | `(rows, n, n)` | the average `M_zero_wavenumber` |
| structure | `anchor_eligible` | `(rows,)` bool | the same flag as `single_phase` |
| structure | `k_shells`, `n_modes` | `(rows, shells)` | wavenumber of each shell, and its number of modes in one run |
| structure | `S_k` | `(rows, shells, n, n)` | the average `S_ab(k)`, for every shell that all runs have |
| structure | `Scc0`, `Scc0_sigma` | `(rows,)`; `(rows, n-1, n-1)` for three or more species | `S_cc(0)` and the error of its fit |
| structure | `gamma` | `(rows, n-1)` | `gamma` of the average, ascending |
| structure | `Scc0_n_shells`, `Scc0_converged` | `(rows,)` | the shells fitted, and whether the fit succeeded |

States of every class have a row. Unused places are `NaN`: the shell columns beyond the last shell of a row, and
`Scc0`, `Scc0_sigma` and `gamma` beyond the species present. Take care with two columns:

- **`Scc0_sigma` is the error of the fit alone**, and no training weight. It assumes that the noise of a shell
  goes as `1 / n_s`. It is smaller than the scatter between independent runs, most of all near the instability:
  about half of it or less at `gamma = 0.03`. `anchor_columns` therefore declares `bulk_sigma` as `None`.
- **`Scc0` of an unstable state** and its error can be finite numbers but mean nothing. Only the class counts.

"""``aipf.rollout``: the two basic checks every system runs on a trained functional (spinodal
decomposition from a cube, coexistence from a slab), the semi-implicit scheme the published runs used,
and its conserved noise under the system's declared ``Noise``; :func:`rollout_speedup` runs that scheme faster,
for one box or a batch of boxes, on one GPU or on ``n_gpus`` (its engine, :class:`SpeedUpSPDE`, is public too);
:func:`rollout_imex_diff` takes its deterministic steps with gradients, for training on short rollouts."""
from __future__ import annotations

from .imex import MASS_RESTORES, bound_ratio, rollout_imex
from .imex_diff import DiffRollout, StabiliserRecord, rollout_imex_diff
from .noise import NOISE_EVAL_MODES
from .speedup import SpeedUpSPDE, rollout_speedup
# The drivers share names with their modules and are not re-exported:
# ``aipf.rollout.spinodal.spinodal``, ``aipf.rollout.slab.slab``.

__all__ = ["MASS_RESTORES", "NOISE_EVAL_MODES", "DiffRollout", "SpeedUpSPDE", "StabiliserRecord", "bound_ratio",
           "rollout_imex", "rollout_imex_diff", "rollout_speedup"]

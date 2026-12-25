"""Internal: how :class:`aipf.rollout.speedup.SpeedUpSPDE` runs with ``n_gpus > 1``. Not a public interface;
call :func:`aipf.rollout.speedup.rollout_speedup` (or the engine) with ``n_gpus`` instead.

One box (``B = 1``) is split into slabs, one per GPU: :mod:`.distributed` (the slab layout and the distributed
transforms), :mod:`.distributed_noise` (the conserved noise drawn slab by slab, as one process would draw it),
:mod:`.distributed_imex` (the time loop, which calls a slab physics for the drift), :mod:`.distributed_physics`
(the slab-physics interface) and :mod:`.speedup_slab` (the engine's fused right-hand side on a slab). A batch
of boxes (``B > 1``) is split by rows instead (:mod:`.distributed_rows`). :mod:`.launch` starts the processes
(or joins a ``torchrun`` group) and gathers the saved frames."""

"""Published CUDA vs. CPU numerical reproducibility noise floor for Rosetta beta2016 scoring.

Upstream ``tmol``'s GPU beta2016 kernels accumulate scatter-based score terms (Cartesian bonded
terms, hydrogen bonds, Lazaridis-Karplus ball/bridge solvation, Dunbrack rotamers, Ramachandran,
omega, and disulfide geometry) via floating-point atomic adds whose warp summation order varies
between launches. On CPU, all 25 beta2016 terms are bit-exact (``0.000e+00``) at every system size.
On CUDA, run-to-run total-energy spread scales with atom count and residue/disulfide composition.
Empirically calibrated on RTX 3090 (``sm_86``) over 200-1,000 repeats across crystal fixtures:

- ``2PTC`` (4,112 atoms, disulfide-rich, N=1,000): ``sigma_draw = 8.76e-05 REU/1K``
  (chi-square 95% CI ``[8.40e-05, 9.17e-05]``, 99% UCB ``9.24e-05``,
  ``6*sqrt(2)*UCB99 = 7.84e-04 REU/1K``), observed 1,000-draw max-min range
  ``5.94e-04 REU/1K`` (``2.44e-03 REU`` total).
- ``1MEL`` (7,596 atoms, N=200): ``sigma_draw = 8.23e-05 REU/1K``
  (95% CI ``[7.49e-05, 9.12e-05]``, 99% UCB ``9.31e-05``,
  ``6*sqrt(2)*UCB99 = 7.90e-04 REU/1K``), observed range ``4.50e-04 REU/1K``
  (``3.42e-03 REU``).
- ``1BRS`` (9,343 atoms, N=200): ``sigma_draw = 6.48e-05 REU/1K``
  (95% CI ``[5.90e-05, 7.18e-05]``, 99% UCB ``7.33e-05``),
  observed range ``3.40e-04 REU/1K`` (``3.17e-03 REU``).
- ``1UBQ`` (1,231 atoms, N=200): ``sigma_draw = 3.67e-05 REU/1K``
  (95% CI ``[3.34e-05, 4.07e-05]``, 99% UCB ``4.15e-05``),
  observed range ``1.98e-04 REU/1K`` (``2.44e-04 REU``).

Multi-pose ranking ``ICC(1,1) = 0.999999999999``. All 7 veto-bearing geometry/surface metrics,
sealed oracle digests (CPU-canonicalized), ``OpenMMScoreFunction``, and ``MLIPScoreFunction`` are
bit-exact (``0.000e+00``) on CUDA. Exact GPU scatter spread depends modestly on disulfide/bonded
composition and GPU SM architecture.

Keep this module pure-Python (zero ``torch``/``tmol`` imports) so Layer 7 tooling (e.g., MCP
deduplication) can consume the published noise floor without breaking lazy startup.
"""

from __future__ import annotations

CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS: float = 1.0e-03
"""Conservative run-to-run beta2016 total-energy drift bound on CUDA, per 1,000 atoms (REU).

Calibrated to >= 6 sigma pairwise coverage (expected pairwise exceedance < 1e-8) from the
chi-square 99% upper confidence bound on ``sigma_draw`` across all 8 crystal fixtures including
disulfide-rich ``2PTC`` (4,112 atoms, N=1,000: ``sigma_draw = 8.76e-05 REU/1K``, 95% CI
``[8.40e-05, 9.17e-05]``, 99% UCB ``9.24e-05``; ``1MEL`` 99% UCB ``9.31e-05``,
``6*sqrt(2)*UCB99 = 7.90e-04 REU/1K``), with >= 26% additional headroom to absorb modest
run-to-run GPU thermal/occupancy variation across independent batches. Treat single-draw CUDA
energy differences below ``cuda_score_noise_floor_reu(n_atoms)`` as hardware-indistinguishable;
use ``cuda_interface_noise_floor_reu`` (or ``InterfaceAnalyzer.noise_floor_reu``) for
``dG_separated = E(AB) - E(A) - E(B)``, use ``score_ensemble`` or ``interface_score_ensemble``
for decisions near a threshold, or score on CPU for bit-exact ``0.000e+00`` totals.
"""

CUDA_SCATTER_NONDETERMINISTIC_TERMS: frozenset[str] = frozenset(
    {
        "cart_angles",
        "cart_hxltorsions",
        "cart_impropers",
        "cart_lengths",
        "cart_torsions",
        "disulfide",
        "dunbrack_rot",
        "dunbrack_rotdev",
        "dunbrack_semirot",
        "hbond",
        "lk_ball",
        "lk_ball_iso",
        "lk_bridge",
        "lk_bridge_uncpl",
        "omega",
        "rama",
    }
)
"""Beta2016 score terms empirically observed to drift under CUDA scatter accumulation."""


def cuda_score_noise_floor_reu(n_atoms: int, *, device: str = "cuda") -> float:
    """Return the published conservative run-to-run beta2016 total-energy drift bound (in REU).

    Returns exact ``0.0`` for ``device="cpu"``, and scales linearly with system size
    (``CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS * max(1.0, n_atoms / 1000.0)``) on CUDA
    (>= 6 sigma pairwise coverage on RTX 3090 crystal calibration).
    """
    if isinstance(n_atoms, bool) or not isinstance(n_atoms, int) or n_atoms <= 0:
        raise ValueError(f"n_atoms must be a positive integer, got {n_atoms!r}.")
    dev = str(device).strip().lower()
    if dev == "cpu":
        return 0.0
    return CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS * max(1.0, n_atoms / 1000.0)


def cuda_interface_noise_floor_reu(
    n_atoms_complex: int,
    n_atoms_a: int,
    n_atoms_b: int,
    *,
    device: str = "cuda",
) -> float:
    """Return the conservative CUDA drift bound (in REU) for rigid ``dG_separated = E(AB) - E(A) - E(B)``.

    Applies triangle-inequality propagation across the three independent beta2016 evaluations
    without assuming statistical independence across kernel launches:

    ``cuda_score_noise_floor_reu(n_atoms_complex) + cuda_score_noise_floor_reu(n_atoms_a) + cuda_score_noise_floor_reu(n_atoms_b)``

    Returns exact ``0.0`` on ``device="cpu"``. Empirically verified over 500 rigid CUDA draws
    on RTX 3090 (``2PTC E_I`` observed range ``2.50e-03`` vs ``8.33e-03`` floor; ``1MEL A_B``
    ``2.08e-03`` vs ``7.52e-03``; ``1BRS A_D`` ``1.34e-03`` vs ``6.21e-03``). Note that this
    bounds **rigid** ``dG_separated`` (``pack_separated=False``, ``pack_input=False``); stochastic
    rotamer packing adds sampling variance quantified by ``interface_score_ensemble``.
    """
    return (
        cuda_score_noise_floor_reu(n_atoms_complex, device=device)
        + cuda_score_noise_floor_reu(n_atoms_a, device=device)
        + cuda_score_noise_floor_reu(n_atoms_b, device=device)
    )


__all__ = [
    "CUDA_SCATTER_NONDETERMINISTIC_TERMS",
    "CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS",
    "cuda_interface_noise_floor_reu",
    "cuda_score_noise_floor_reu",
]

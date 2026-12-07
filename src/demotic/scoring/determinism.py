"""Published CUDA vs. CPU numerical reproducibility noise floor for Rosetta beta2016 scoring.

Upstream ``tmol``'s GPU beta2016 kernels accumulate scatter-based score terms (Cartesian bonded
terms, hydrogen bonds, Lazaridis-Karplus ball/bridge solvation, Dunbrack rotamers, Ramachandran,
omega, and disulfide geometry) via floating-point atomic adds whose warp summation order varies
between launches. On CPU, all 25 beta2016 terms are bit-exact (``0.000e+00``) at every system size.
On CUDA, run-to-run total-energy spread scales with atom count (empirically measured on RTX 3090
over 10 repeats across all 8 crystal fixtures: ``1.53e-04 REU`` on 1UBQ [1,231 atoms] to
``2.44e-03 REU`` on 1MEL [7,596 atoms]; worst ``3.21e-04 REU / 1K atoms``; multi-pose ranking
``ICC(1,1) = 0.999999999999``). All 7 veto-bearing geometry/surface metrics, sealed oracle digests
(CPU-canonicalized), ``OpenMMScoreFunction``, and ``MLIPScoreFunction`` are bit-exact on CUDA.

Keep this module pure-Python (zero ``torch``/``tmol`` imports) so Layer 7 tooling (e.g., MCP
deduplication) can consume the published noise floor without breaking lazy startup.
"""

from __future__ import annotations

CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS: float = 5.0e-04
"""Conservative run-to-run beta2016 total-energy drift bound on CUDA, per 1,000 atoms (REU).

Empirically calibrated with >= 1.5x headroom above the worst measured crystal drift
(``3.21e-04 REU / 1K atoms`` on 1MEL [7,596 atoms]; ``2.97e-04`` on 2PTC [4,112 atoms]).
Treat single-draw CUDA energy differences below ``cuda_score_noise_floor_reu(n_atoms)`` as
hardware-indistinguishable; use ``score_ensemble`` or ``interface_score_ensemble`` for decisions
near a threshold, or score on CPU for bit-exact ``0.000e+00`` totals.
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
    (``CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS * max(1.0, n_atoms / 1000.0)``) on CUDA.
    """
    if isinstance(n_atoms, bool) or not isinstance(n_atoms, int) or n_atoms <= 0:
        raise ValueError(f"n_atoms must be a positive integer, got {n_atoms!r}.")
    dev = str(device).strip().lower()
    if dev == "cpu":
        return 0.0
    return CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS * max(1.0, n_atoms / 1000.0)


__all__ = [
    "CUDA_SCATTER_NONDETERMINISTIC_TERMS",
    "CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS",
    "cuda_score_noise_floor_reu",
]

"""Structure-to-Structure Causal Diff Explainer (`explain_diff`).

Answers 'WHY did score/binding change between pose_a and pose_b?' by decomposing
the delta across energy terms, individual residues, local CA displacements,
clash counts, SASA, and gained vs. lost hydrogen bonds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from demotic.analysis.interactions import find_hbonds
from demotic.analysis.metrics import compute_clashscore, compute_rmsd
from demotic.analysis.surface import compute_sasa
from demotic.core.pose import Pose
from demotic.scoring.score_function import ScoreFunction


@dataclass(frozen=True)
class DiffReport:
    """Explainable biophysical diff from ``pose_before`` -> ``pose_after``."""

    name_before: str
    name_after: str
    delta_total_score: float
    delta_terms: dict[str, float]  # sorted by absolute magnitude
    ca_rmsd_A: float | None
    delta_clashes: int
    delta_clashscore: float
    delta_sasa_A2: float
    n_hbonds_before: int
    n_hbonds_after: int
    hbonds_gained: list[str]
    hbonds_lost: list[str]
    mutated_residues: list[str]
    top_improved_residues: list[tuple[str, float, str]]  # (label, dE, main_term)
    top_degraded_residues: list[tuple[str, float, str]]  # (label, dE, main_term)

    def to_dict(self) -> dict[str, object]:
        return {
            "name_before": self.name_before,
            "name_after": self.name_after,
            "delta_total_score": round(self.delta_total_score, 3),
            "delta_terms": {k: round(v, 3) for k, v in self.delta_terms.items()},
            "ca_rmsd_A": round(self.ca_rmsd_A, 4) if self.ca_rmsd_A is not None else None,
            "delta_clashes": self.delta_clashes,
            "delta_clashscore": round(self.delta_clashscore, 3),
            "delta_sasa_A2": round(self.delta_sasa_A2, 2),
            "n_hbonds_before": self.n_hbonds_before,
            "n_hbonds_after": self.n_hbonds_after,
            "hbonds_gained": self.hbonds_gained,
            "hbonds_lost": self.hbonds_lost,
            "mutated_residues": self.mutated_residues,
            "top_improved_residues": [
                {"residue": lbl, "delta_E": round(de, 3), "driver": drv}
                for lbl, de, drv in self.top_improved_residues
            ],
            "top_degraded_residues": [
                {"residue": lbl, "delta_E": round(de, 3), "driver": drv}
                for lbl, de, drv in self.top_degraded_residues
            ],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Biophysical Diff: `{self.name_before}` -> `{self.name_after}`",
            "",
            f"- **Total Score Change:** `{self.delta_total_score:+.2f} REU`",
            f"- **CA RMSD:** `{f'{self.ca_rmsd_A:.3f} A' if self.ca_rmsd_A is not None else 'N/A'}`",
            f"- **Clashscore Change:** `{self.delta_clashscore:+.2f}` ({self.delta_clashes:+d} clashes)",
            f"- **SASA Change:** `{self.delta_sasa_A2:+.1f} A^2`",
            f"- **H-bonds:** `{self.n_hbonds_before} -> {self.n_hbonds_after}` "
            f"(+{len(self.hbonds_gained)} gained, -{len(self.hbonds_lost)} lost)",
        ]
        if self.mutated_residues:
            lines.append(f"- **Mutations:** `{', '.join(self.mutated_residues)}`")
        lines.extend(["", "## Top Energy Term Drivers", ""])
        for term, val in list(self.delta_terms.items())[:8]:
            lines.append(f"- `{term}`: `{val:+.2f} REU`")
        if self.top_improved_residues:
            lines.extend(["", "## Top Improved Residues", ""])
            for lbl, de, drv in self.top_improved_residues[:5]:
                lines.append(f"- `{lbl}`: `{de:+.2f} REU` (driven by `{drv}`)")
        if self.top_degraded_residues:
            lines.extend(["", "## Top Degraded Residues", ""])
            for lbl, de, drv in self.top_degraded_residues[:5]:
                lines.append(f"- `{lbl}`: `{de:+.2f} REU` (driven by `{drv}`)")
        return "\n".join(lines)


def _hbond_signature_set(pose: Pose) -> set[str]:
    residues = pose.residues
    hbs = find_hbonds(pose)
    return {
        f"{residues[hb.donor_res].pdb_label}:{hb.donor_atom_name}"
        f"->{residues[hb.acceptor_res].pdb_label}:{hb.acceptor_atom_name}"
        for hb in hbs
    }


def explain_diff(
    pose_before: Pose,
    pose_after: Pose,
    *,
    scorefxn: ScoreFunction | None = None,
) -> DiffReport:
    """Compute a complete causal biophysical diff between ``pose_before`` and ``pose_after``."""
    sfxn = scorefxn or ScoreFunction.beta2016(
        device=pose_before.device, param_db=pose_before.param_db
    )

    bd0 = sfxn.score_breakdown(pose_before)
    bd1 = sfxn.score_breakdown(pose_after)
    delta_total = bd1.total - bd0.total

    all_terms = set(bd0.terms) | set(bd1.terms)
    raw_delta_terms = {
        t: bd1.terms.get(t, 0.0) - bd0.terms.get(t, 0.0)
        for t in all_terms
        if abs(bd1.terms.get(t, 0.0) - bd0.terms.get(t, 0.0)) > 1e-4
    }
    delta_terms = dict(sorted(raw_delta_terms.items(), key=lambda kv: abs(kv[1]), reverse=True))

    # Residue-level energy delta attribution (matched by PDB label)
    tm0 = sfxn.residue_pair_energies_by_term(pose_before)
    tm1 = sfxn.residue_pair_energies_by_term(pose_after)
    res0 = pose_before.residues
    res1 = pose_after.residues
    map0 = {r.pdb_label: r for r in res0}
    map1 = {r.pdb_label: r for r in res1}
    shared_labels = [r.pdb_label for r in res0 if r.pdb_label in map1]

    def _per_res_terms(tm: dict[str, np.ndarray], n_res: int) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname, mat in tm.items():
            diag = np.diag(mat)
            out[tname] = diag + 0.5 * (mat.sum(axis=1) - diag)
        return out

    pr0 = _per_res_terms(tm0, len(res0))
    pr1 = _per_res_terms(tm1, len(res1))

    mutated: list[str] = []
    res_deltas: list[tuple[str, float, str]] = []
    for lbl in shared_labels:
        r0 = map0[lbl]
        r1 = map1[lbl]
        if r0.aa1 != r1.aa1:
            mutated.append(f"{lbl}:{r0.aa1}->{r1.aa1}")
        term_diffs: dict[str, float] = {}
        total_de = 0.0
        for t in all_terms:
            v0 = float(pr0[t][r0.index]) if t in pr0 else 0.0
            v1 = float(pr1[t][r1.index]) if t in pr1 else 0.0
            dv = v1 - v0
            total_de += dv
            if t != "ref":
                term_diffs[t] = dv
        if abs(total_de) > 0.1:
            main_drv = (
                max(term_diffs.items(), key=lambda kv: abs(kv[1]))[0] if term_diffs else "total"
            )
            res_deltas.append((lbl, total_de, main_drv))

    improved = sorted((x for x in res_deltas if x[1] < -0.1), key=lambda x: x[1])[:8]
    degraded = sorted((x for x in res_deltas if x[1] > 0.1), key=lambda x: x[1], reverse=True)[:8]

    # Geometry, clashes, SASA, H-bonds
    ca_rmsd: float | None = None
    try:
        ca_rmsd = compute_rmsd(pose_after, pose_before, atom_names=("CA",), superimpose=True)
    except ValueError:
        ca_rmsd = None

    c0 = compute_clashscore(pose_before)
    c1 = compute_clashscore(pose_after)
    s0 = compute_sasa(pose_before)
    s1 = compute_sasa(pose_after)
    hb0 = _hbond_signature_set(pose_before)
    hb1 = _hbond_signature_set(pose_after)

    return DiffReport(
        name_before=pose_before.name,
        name_after=pose_after.name,
        delta_total_score=delta_total,
        delta_terms=delta_terms,
        ca_rmsd_A=ca_rmsd,
        delta_clashes=c1.n_clashes - c0.n_clashes,
        delta_clashscore=c1.clashscore - c0.clashscore,
        delta_sasa_A2=s1.total - s0.total,
        n_hbonds_before=len(hb0),
        n_hbonds_after=len(hb1),
        hbonds_gained=sorted(hb1 - hb0),
        hbonds_lost=sorted(hb0 - hb1),
        mutated_residues=mutated,
        top_improved_residues=improved,
        top_degraded_residues=degraded,
    )

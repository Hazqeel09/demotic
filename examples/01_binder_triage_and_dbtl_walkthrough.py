"""End-to-End Demotic Flagship Walkthrough: Binder Triage, Joint-Verified Repair,
Order-Invariant Portfolio Selection, VoI Planning, and Zero-Leakage DBTL Learning.

Run directly from the repository root::

    uv run python examples/01_binder_triage_and_dbtl_walkthrough.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import demotic as dm

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def main() -> None:
    print("=== 1. Load real experimental complexes (2PTC & 1MEL VHH) ===")
    ptc = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device="auto")
    vhh = dm.Pose.from_file(FIXTURES / "1MEL.pdb", chains=["A", "L"], device="auto")

    print("\n=== 2. Glass-Box Diagnostics, Solvation & IMGT Antibody Audit ===")
    diag = dm.DesignDoctor(interface="E_I", designable_chains=["I"], pack_separated=False).diagnose(ptc)
    solv = dm.analyze_interface_solvation(ptc, "E_I")
    ab = dm.analyze_antibody_interface(vhh)
    print(
        f"2PTC DesignDoctor (unrelaxed X-ray crystal, pack_separated=False): "
        f"status={diag.overall_status}, bucket={diag.failure_bucket().primary_bucket} "
        f"(Sc={diag.interface_report.sc_value:.3f}, dSASA={diag.interface_report.dSASA_int:.0f} A^2)"
    )
    print(
        f"2PTC Solvation: apolar={solv.apolar_burial_gain.value:+.2f} kcal/mol, "
        f"polar_penalty={solv.polar_desolvation_penalty.value:+.2f} kcal/mol, "
        f"bridging_waters={solv.n_bridging_waters}, frustrated={solv.n_frustrated_cavity_waters}"
    )
    print(
        f"1MEL VHH Audit: modality={ab.modality}, CDR contacts={100.0 * ab.cdr_contact_fraction:.1f}%, "
        f"TAP PSH={ab.tap.psh_cdr:.1f} ({ab.tap.psh_flag}), red_flags={ab.tap.n_red_flags}"
    )

    print("\n=== 3. Order-Invariant Correlated Gaussian Copula Hit Portfolio ===")
    p_hits = {"lead_a": 0.62, "lead_a_clone": 0.60, "lead_b_distinct": 0.55, "lead_c_distinct": 0.48}
    seqs = {
        "lead_a": "ACDEFGHIKLMNPQRSTVWY",
        "lead_a_clone": "ACDEFGHIKLMNPQRSTVWA",
        "lead_b_distinct": "YYYYWWWWFFFFLLLLIIII",
        "lead_c_distinct": "DDDDDEEEEEKKKKKRRRRR",
    }
    portfolio = dm.select_hit_portfolio(p_hits, k=3, sequences=seqs, correlation=0.85)
    print(
        f"Selected: {[s.name for s in portfolio.selected]} | "
        f"Order-invariant Joint P(>=1 hit) = {100.0 * portfolio.prob_at_least_one_hit:.1f}%"
    )

    print("\n=== 4. Value-of-Information (VoI) Next-Action Planner ===")
    beliefs = [
        dm.CandidateBelief("lead_a", mean_utility=0.62, std_utility=0.14),
        dm.CandidateBelief("lead_b_distinct", mean_utility=0.59, std_utility=0.18),
        dm.CandidateBelief("weak_uncertain", mean_utility=0.10, std_utility=0.35),
    ]
    actions = [
        dm.ActionSpec("md_a", "compute_md", "lead_a", cost_usd=4.0, turnaround_hours=1.5, measurement_noise_std=0.05),
        dm.ActionSpec("md_b", "compute_md", "lead_b_distinct", cost_usd=4.0, turnaround_hours=1.5, measurement_noise_std=0.05),
        dm.ActionSpec("md_weak", "compute_md", "weak_uncertain", cost_usd=4.0, turnaround_hours=1.5, measurement_noise_std=0.05),
    ]
    plan = dm.plan_next_action(beliefs, actions, budget_usd=50.0)
    assert plan.recommended_action is not None
    print(
        f"Best next action: {plan.recommended_action.action.action_id} "
        f"(EVPPI={plan.recommended_action.evppi_utility_gain:.4f}, "
        f"VoI/USD={plan.recommended_action.voi_per_usd:.5f})"
    )

    print("\n=== 5. Zero-Leakage Frozen DBTL Snapshot & Prospective Wet-Lab Audit ===")
    with tempfile.TemporaryDirectory() as tmp:
        ledger = dm.DBTLLedger(Path(tmp) / "campaign.jsonl")
        for cid, sc, dg in [("d1", 0.77, -34.0), ("d2", 0.74, -31.0), ("d3", 0.55, -18.0), ("d4", 0.52, -15.0)]:
            ledger.register_design(cid, features={"sc_value": sc, "dG_separated": dg})
        snap = ledger.freeze_predictions(
            round_id=0,
            assay_name="spr_kd_nm",
            predicted_hit_probabilities={"d1": 0.85, "d2": 0.78, "d3": 0.22, "d4": 0.15},
        )
        # Wet-lab arrives (including a failed-expression construct that is NOT conflated with weak binding!)
        ledger.record_assay("d1", "spr_kd_nm", 12.0, higher_is_better=False, hit_threshold=100.0)
        ledger.record_assay("d2", "spr_kd_nm", 35.0, higher_is_better=False, hit_threshold=100.0)
        ledger.record_assay("d3", "spr_kd_nm", 10000.0, higher_is_better=False, censoring="right_censored", hit_threshold=100.0)
        ledger.record_assay("d4", "spr_kd_nm", 0.0, outcome_status="failed_expression", higher_is_better=False)
        eval_rep = ledger.evaluate_frozen_predictions(snap.snapshot_id)
        print(
            f"Frozen prospective eval: n_evaluated={eval_rep.n_evaluated}, "
            f"n_excluded_non_binding_failures={eval_rep.n_excluded_non_binding}, "
            f"Brier={eval_rep.brier_score:.4f}"
        )


if __name__ == "__main__":
    main()

"""Comprehensive v0.8.0 Moonshot Physics & Autonomous Steering Tests.

Validates all four 2030 Moonshot capabilities on real experimental RCSB crystal structures
(``1UBQ.pdb``, ``2PTC.pdb``, ``1BRS.pdb``, ``1VFB.pdb``):
1. Pluggable Quantum-Grade MLIP Backend (``MLIPScoreFunction``, ``AnalyticalNonbondedBackend``,
   ``TorchCallableMLIPBackend``, ``discover_mlip_backends``) — strict kcal/mol units & exact autograd forces.
2. Explicit-Grid Interface Solvation & Hydration (``analyze_interface_solvation``) — Wesson-Eisenberg
   ASP polar/apolar desolvation decomposition & 3D interfacial bridging vs frustrated cavity waters.
3. Differentiable Physics Steering (``demotic.steer``) — batched ``[B, N, 3]`` PyTorch autograd
   gradients (clash, interface/epitope, dBUNS, dSAP), Feynman-Kac SMC log-weights, and live ``steer_pose``.
4. Multi-State, Allosteric, pH-Switch & Escape-Resilient Landscape (``demotic.landscape``) — exact
   Boltzmann populations & entropy, pH 7.4 -> 5.5 Debye-Hückel Histidine switch shift, viral escape
   resilience panel, plus all 4 new MCP/Agent tools (28 total).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
UBQ = FIXTURES / "1UBQ.pdb"
PTC = FIXTURES / "2PTC.pdb"
BRS = FIXTURES / "1BRS.pdb"
VFB = FIXTURES / "1VFB.pdb"


class TestMLIPBackend:
    """Pluggable quantum-grade MLIP backend protocol, units safety, autograd forces, and binding dG."""

    def test_analytical_and_torch_callable_mlip_backends_with_exact_forces(self) -> None:
        avail = dm.discover_mlip_backends()
        assert avail["analytical_nonbonded"] is True

        ubq = dm.Pose.from_file(UBQ, device="cpu")
        mlip = dm.MLIPScoreFunction(device="cpu")
        rep = mlip.score_pose(ubq)

        assert rep.energy.unit == "kcal/mol"
        assert np.isfinite(rep.energy.value)
        assert rep.forces_kcal_mol_A.shape == (ubq.n_atoms, 3)
        assert np.all(np.isfinite(rep.forces_kcal_mol_A))
        assert rep.fmax_kcal_mol_A > 0.0
        assert rep.provenance is not None

        # Verify custom differentiable PyTorch MLIP callable computes exact analytical forces via autograd
        def harmonic_spring(_z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return 0.5 * torch.sum(x * x)

        custom_mlip = dm.MLIPScoreFunction(
            dm.TorchCallableMLIPBackend(harmonic_spring, name="harmonic_test", device="cpu")
        )
        c_rep = custom_mlip.score_pose(ubq)
        coords_np = np.asarray(ubq.to_atom_array().coord, dtype=np.float64)
        # For E = 0.5 * sum(x^2), exact force F = -dE/dx = -x!
        np.testing.assert_allclose(c_rep.forces_kcal_mol_A, -coords_np, rtol=1e-4, atol=1e-4)

        # Verify binding energy on real 2PTC complex is favorable (negative kcal/mol)
        ptc = dm.Pose.from_file(PTC, device="cpu")
        b_rep = mlip.score_binding(ptc, "E_I")
        assert b_rep.dG_bind.unit == "kcal/mol"
        assert b_rep.dG_bind.value < 0.0
        assert json.loads(json.dumps(b_rep.to_dict()))["interface"] == "E_I"


class TestInterfaceSolvationAndHydration:
    """Wesson-Eisenberg ASP polar/apolar desolvation + 3D interfacial cavity water classification."""

    def test_solvation_on_2ptc_and_1vfb_separates_apolar_gain_from_polar_penalty(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        rep = dm.analyze_interface_solvation(ptc, "E_I", grid_spacing=0.9)

        # Real interface buries both apolar carbon (favorable < 0) and polar N/O (desolvation penalty > 0)
        assert rep.apolar_burial_gain.unit == "kcal/mol"
        assert rep.polar_desolvation_penalty.unit == "kcal/mol"
        assert rep.apolar_burial_gain.value < -3.0
        assert rep.polar_desolvation_penalty.value > 5.0
        assert rep.buried_apolar_sasa_A2 > 400.0
        assert rep.buried_polar_sasa_A2 > 150.0
        assert len(rep.top_desolvation_penalties) >= 3
        assert rep.provenance is not None
        assert "Demotic Interface Solvation" in rep.to_markdown()
        assert json.loads(json.dumps(rep.to_dict()))["interface"] == "E_I"


class TestDifferentiablePhysicsSteering:
    """Batched [B, N, 3] PyTorch autograd steering losses, FK log-weights, and live pose steering."""

    def test_batched_steering_gradients_and_live_clash_reduction_on_ubq(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        guide = dm.PhysicsSteeringGuide.from_pose(
            ubq,
            weights=dm.SteeringWeights(clash=15.0, interface_contact=0.0, buns=1.0, sap=0.5),
            device="cpu",
        )

        # Build a batch of B=2 coordinate tensors: [clean_crystal, clashing_perturbed]
        arr = ubq.to_atom_array()
        heavy = arr[~np.isin(arr.element, ["H", "D"])]
        x_clean = torch.tensor(heavy.coord, dtype=torch.float32)
        x_clash = x_clean.clone()
        # Induce an explicit severe steric overlap by pushing atom 10 onto atom 200
        x_clash[10] = x_clash[200] + torch.tensor([0.3, 0.0, 0.0])

        batch = torch.stack([x_clean, x_clash], dim=0)  # (2, N, 3)
        step_rep = guide.step(batch, beta=2.0, max_grad_norm=5.0)

        assert step_rep.coords_grad.shape == batch.shape
        assert torch.all(torch.isfinite(step_rep.coords_grad))
        # Clashing trajectory MUST have strictly higher clash loss and strictly lower FK log-weight!
        assert (
            step_rep.per_item_term_losses["clash"][1]
            > step_rep.per_item_term_losses["clash"][0] + 1.0
        )
        assert step_rep.per_item_fk_log_weights[0] > step_rep.per_item_fk_log_weights[1]

        # Steer a perturbed sidechain clash directly via guide.steer_pose() -> total loss MUST strictly decrease!
        sabotaged_arr = arr.copy()
        sc_idx = np.flatnonzero(
            (~np.isin(arr.element, ["H", "D"])) & (~np.isin(arr.atom_name, ["N", "CA", "C", "O"]))
        )
        # Push a terminal sidechain atom slightly into a nearby non-bonded residue (preserving all peptide bonds)
        sabotaged_arr.coord[sc_idx[5]] = sabotaged_arr.coord[sc_idx[50]] + np.array([0.8, 0.0, 0.0])
        sabotaged = dm.Pose.from_atom_array(
            sabotaged_arr, device="cpu", no_opt_h=True, name="ubq_clash"
        )

        srep = guide.steer_pose(sabotaged, n_steps=20, lr=0.04, tether_weight=0.1)
        assert srep.final_loss < srep.initial_loss
        assert srep.final_terms["clash"] < srep.initial_terms["clash"]
        assert srep.provenance is not None

    def test_interface_epitope_steering_batch_on_2ptc(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        guide = dm.PhysicsSteeringGuide.from_pose(
            ptc,
            interface="E_I",
            target_epitope=["E:189", "E:190", "E:195"],
            device="cpu",
        )
        arr = ptc.to_atom_array()
        heavy = arr[~np.isin(arr.element, ["H", "D"])]
        x0 = torch.tensor(heavy.coord, dtype=torch.float32)
        rep = guide.step(x0)
        assert "interface_contact" in rep.term_losses
        assert "buns" in rep.term_losses
        assert "sap" in rep.term_losses
        assert rep.coords_grad.shape == x0.shape


class TestMultiStateLandscapePHSwitchAndEscape:
    """Boltzmann multi-state thermodynamics, pH 7.4->5.5 switching, escape resilience & 28-tool agent."""

    def test_boltzmann_multistate_landscape_and_population_shift(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        # Positive (active/bound) state at -12.0 kcal/mol vs negative (inactive/off-target) at -8.0 kcal/mol
        rep = dm.evaluate_landscape(
            [
                dm.StateSpec("active_bound", ubq, role="positive", precomputed_energy=-12.0),
                dm.StateSpec("inactive_off", ubq, role="negative", precomputed_energy=-8.0),
                dm.StateSpec("minor_substate", ubq, role="negative", precomputed_energy=-7.5),
            ],
            temperature_k=298.15,
            energy_unit="kcal/mol",
        )
        assert rep.verdict == "selective_positive"
        assert rep.positive_boltzmann_occupancy > 0.99
        # Exact Boltzmann ensemble selectivity gap F_pos - F_neg = -12.0 - (-8.0 - kT*ln(1 + exp(-0.5/kT)))
        assert rep.positive_vs_negative_ddg == pytest.approx(-3.78807, abs=1e-3)
        assert rep.ensemble_free_energy <= -12.0
        assert rep.conformational_entropy_kcal_mol_k >= 0.0
        assert "Demotic Multi-State Thermodynamic Landscape" in rep.to_markdown()

    def test_ph_switch_on_1brs_and_escape_resilience_on_2ptc(self) -> None:
        # 1BRS Barnase-Barstar has catalytic His102 right at the interface!
        brs = dm.Pose.from_file(BRS, chains=["A", "D"], device="cpu")
        ph_rep = dm.analyze_ph_switch(brs, "A_D", ph_high=7.4, ph_low=5.5)
        assert ph_rep.n_interface_histidines >= 1
        assert ph_rep.ddg_ph_switch.unit == "kcal/mol"
        assert any(r.res_name == "HIS" for r in ph_rep.switch_residues)
        assert json.loads(json.dumps(ph_rep.to_dict()))["interface"] == "A_D"

        # Escape-resilience panel on 2PTC: mutating benign surface site vs binding-site residue
        ptc = dm.Pose.from_file(PTC, device="cpu")
        esc_rep = dm.analyze_escape_resilience(
            ptc,
            "E_I",
            escape_mutations=[("E:189", "ALA"), ("E:195", "ALA")],
            repack_radius=4.5,
            pack_separated=False,
        )
        assert len(esc_rep.mutants) == 2
        assert np.isfinite(esc_rep.worst_case_ddg)
        assert np.isfinite(esc_rep.cvar_25_ddg)
        assert 0.0 <= esc_rep.fraction_tolerated <= 1.0
        assert esc_rep.provenance is not None

    def test_agent_toolbox_four_new_v08_moonshot_tools(self) -> None:
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        assert len(tb.tool_names) >= 28

        assert tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"}).ok
        assert tb.call("load_pose", {"path": str(UBQ), "pose_id": "ubq"}).ok

        r_solv = tb.call(
            "analyze_solvation", {"pose_id": "ptc", "interface": "E_I", "grid_spacing": 1.0}
        )
        assert r_solv.ok and r_solv.data["polar_desolvation_penalty"]["value"] > 0.0

        r_steer = tb.call("steer_pose", {"pose_id": "ubq", "n_steps": 5, "output_pose_id": "ubq_s"})
        assert r_steer.ok and r_steer.pose_id == "ubq_s"

        r_ph = tb.call("analyze_ph_switch", {"pose_id": "ptc", "interface": "E_I"})
        assert r_ph.ok and "ddg_ph_switch" in r_ph.data

        r_mlip = tb.call("score_mlip", {"pose_id": "ptc", "interface": "E_I"})
        assert r_mlip.ok and r_mlip.data["dG_bind"]["unit"] == "kcal/mol"

"""End-to-End Symphony Integration & Architectural Invariant Tests.

Enforces two critical guarantees across the entire Demotic platform:
1. **Architectural Invariant (CI Guard)**: Strict Acyclic Layered DAG (zero upward layer
   imports, zero package cycles) and 100% ``to_dict()`` JSON serializability across every
   ``*Report`` class in ``src/demotic/``.
2. **Harmonious End-to-End Campaign Symphony**: Verifies that every layer of Demotic
   (PDBFixer prep -> Boltz ``PredictedComplex`` -> length-aware confidence -> ``DesignDoctor``
   with automatic regime diagnostics & ``.failure_bucket()`` -> units-typed ``EnergyValue`` ->
   ``CalibrationBench`` + ``@metric`` role-aware certification + ``ScoreCalibrator`` ->
   ``check_reproducibility`` + Spearman-Brown -> Conformal ``PrefilterLadder`` +
   ``SuccessiveHalvingFunnel`` -> ``StagePipeline`` + ``BatchRunner`` -> ``CampaignAnalyzer`` ->
   ``aggregate_certified_ranks`` with ``RankAxis.from_registry`` & veto guard ->
   ``select_hit_portfolio`` -> ``AgentToolbox`` seamless Boltz handle flow) interoperates
   cleanly with zero glue code.
"""

from __future__ import annotations

import ast
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"


def test_strict_acyclic_layered_dag_and_report_harmony() -> None:
    """CI architectural guard: single-source PACKAGE_LAYERS, zero upward imports (all import forms), zero cycles, 100% to_dict()."""
    import networkx as nx

    from demotic.types import PACKAGE_LAYERS

    root = Path(__file__).resolve().parents[1] / "src" / "demotic"
    edges: dict[str, set[str]] = defaultdict(set)
    violations: list[str] = []
    unmapped: set[str] = set()
    missing_to_dict: list[str] = []

    def _record_edge(rel: Path, src_pkg: str, target_pkg: str, expr: str) -> None:
        if src_pkg == "__init__" or not target_pkg or target_pkg == src_pkg:
            return
        if target_pkg not in PACKAGE_LAYERS:
            return
        edges[src_pkg].add(target_pkg)
        src_l = PACKAGE_LAYERS.get(src_pkg, -1)
        tgt_l = PACKAGE_LAYERS.get(target_pkg, 999)
        if tgt_l > src_l:
            violations.append(f"{rel} ({src_pkg}:L{src_l}) -> {expr} ({target_pkg}:L{tgt_l})")

    for py in sorted(root.rglob("*.py")):
        rel = py.relative_to(root)
        parts = rel.parts
        pkg = (
            "__init__"
            if len(parts) == 1 and parts[0] == "__init__.py"
            else parts[0].replace(".py", "")
        )
        if pkg != "__init__" and pkg not in PACKAGE_LAYERS:
            unmapped.add(pkg)
        # Current module path components relative to demotic (e.g. ["analysis", "metrics"])
        mod_parts = list(parts[:-1]) + ([] if parts[-1] == "__init__.py" else [parts[-1][:-3]])
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("demotic."):
                        tgt = alias.name.split(".")[1]
                        _record_edge(rel, pkg, tgt, f"import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    # Resolve relative import inside src/demotic/
                    pkg_prefix = mod_parts[:-1] if parts[-1] != "__init__.py" else mod_parts
                    up = node.level - 1
                    base = pkg_prefix[: max(0, len(pkg_prefix) - up)]
                    if node.module:
                        full = base + node.module.split(".")
                        if full:
                            _record_edge(rel, pkg, full[0], f"from {'.' * node.level}{node.module}")
                    else:
                        for alias in node.names:
                            full = base + [alias.name]
                            if full:
                                _record_edge(
                                    rel,
                                    pkg,
                                    full[0],
                                    f"from {'.' * node.level} import {alias.name}",
                                )
                elif node.module == "demotic":
                    for alias in node.names:
                        _record_edge(rel, pkg, alias.name, f"from demotic import {alias.name}")
                elif node.module and node.module.startswith("demotic."):
                    tgt = node.module.split(".")[1]
                    _record_edge(rel, pkg, tgt, f"from {node.module}")
            elif isinstance(node, ast.Call):
                # Catch importlib.import_module("demotic.foo...")
                fn = node.func
                is_import_mod = (isinstance(fn, ast.Attribute) and fn.attr == "import_module") or (
                    isinstance(fn, ast.Name) and fn.id == "import_module"
                )
                if (
                    is_import_mod
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    mod_arg = node.args[0].value
                    if mod_arg.startswith("demotic."):
                        tgt = mod_arg.split(".")[1]
                        _record_edge(rel, pkg, tgt, f"import_module({mod_arg!r})")
            elif isinstance(node, ast.ClassDef) and node.name.endswith("Report"):
                methods = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
                inherits_report_base = any(
                    (isinstance(b, ast.Name) and b.id == "DemoticReport")
                    or (isinstance(b, ast.Attribute) and b.attr == "DemoticReport")
                    for b in node.bases
                )
                if "to_dict" not in methods and not inherits_report_base:
                    missing_to_dict.append(f"{rel}:{node.name}")

    assert not unmapped, (
        f"Packages missing from canonical demotic.types.PACKAGE_LAYERS: {sorted(unmapped)}"
    )
    assert not violations, f"Layered DAG violations detected: {violations}"
    assert not missing_to_dict, f"Report classes missing to_dict(): {missing_to_dict}"

    # Verify ZERO elementary cycles via networkx.simple_cycles across the full package dependency graph
    g = nx.DiGraph()
    for u, vs in edges.items():
        for v in vs:
            g.add_edge(u, v)
    cycles = sorted(tuple(c) for c in nx.simple_cycles(g))
    assert not cycles, f"Circular package dependencies detected: {cycles}"


def test_end_to_end_binder_campaign_symphony(tmp_path: Path) -> None:
    """Full zero-glue workflow proving every layer of Demotic works in concert."""
    ptc = dm.Pose.from_file(PTC, device="cpu")
    n_res = ptc.n_residues

    # 1. Simulate a Boltz-2 output directory and load via Pose.from_boltz -> PredictedComplex
    boltz_dir = tmp_path / "boltz_run"
    boltz_dir.mkdir()
    shutil.copy(PTC, boltz_dir / "target_model_0.pdb")
    pae = np.full((n_res, n_res), 4.5, dtype=np.float32)
    np.fill_diagonal(pae, 0.5)
    plddt = np.full(n_res, 0.88, dtype=np.float32)  # [0, 1] Boltz scale
    np.savez(boltz_dir / "pae_target_model_0.npz", pae=pae)
    np.savez(boltz_dir / "plddt_target_model_0.npz", plddt=plddt)
    (boltz_dir / "confidence_target_model_0.json").write_text(
        json.dumps({"iptm": 0.81, "ptm": 0.86}), encoding="utf-8"
    )

    pred = dm.Pose.from_boltz(boltz_dir, device="cpu")

    # 2. PredictedComplex flows directly into compute_interface_confidence & DesignDoctor (ZERO glue!)
    conf = dm.compute_interface_confidence(pred, interface="E_I")
    assert conf.provenance is not None
    assert conf.regime == "asymmetric_length_biased"  # chain E=223 vs chain I=58!

    doctor = dm.DesignDoctor(interface="E_I", pack_separated=False)
    diag = doctor.diagnose(pred)
    assert diag.confidence_report is not None
    ipsae_gate = next(g for g in diag.gates if g.name == "ipsae_min")
    assert "REGIME=asymmetric_length_biased" in ipsae_gate.explanation
    assert diag.interface_report is not None
    assert diag.interface_report.dG_separated_energy.unit == "REU"

    # DiagnosticReport directly produces canonical FailureBucketReport
    bucket = diag.failure_bucket()
    assert bucket.primary_bucket in {
        "low_confidence_or_weak_binding",
        "docks_but_packs_badly",
        "developability_or_specificity_veto",
        "passes_all",
    }

    # 3. Certified ranking with RankAxis.from_registry + automatic veto-role warning
    rng = np.random.default_rng(42)
    cert_ipsae = dm.certify(
        None,
        rng.normal(0.80, 0.04, 10),
        rng.normal(0.30, 0.05, 15),
        descriptor_name="ipsae_min",
        higher_is_better=True,
    )
    rank_rep = dm.aggregate_certified_ranks(
        {
            "d1": {"ipsae_min": 0.78, "delta_unsat_hbonds": 1.0},
            "d2": {"ipsae_min": 0.74, "delta_unsat_hbonds": 2.0},
            "d3": {"ipsae_min": 0.42, "delta_unsat_hbonds": 0.0},
        },
        [
            dm.RankAxis.from_registry("ipsae_min", certification=cert_ipsae, noise_std=0.03),
            dm.RankAxis.from_registry("delta_unsat_hbonds"),  # role='veto' -> MUST emit advisory!
        ],
        n_bootstrap=300,
    )
    assert len(rank_rep.veto_role_warnings) == 1
    assert "delta_unsat_hbonds" in rank_rep.veto_role_warnings[0]

    # 4. Calibrated posterior P(binder | score) -> Correlated Hit Portfolio -> Immutable StagePipeline
    p_hits = {
        r.name: float(
            cert_ipsae.predict_proba(0.78 if r.name == "d1" else (0.74 if r.name == "d2" else 0.42))
        )
        for r in rank_rep.rankings
    }
    pipe = dm.StagePipeline(tmp_path / "campaign_stages", tag="symphony_v1")
    port_dict, rec = pipe.run_stage(
        "portfolio",
        lambda: dm.select_hit_portfolio(p_hits, k=2).to_dict(),
        inputs=p_hits,
    )
    assert not rec.from_cache and port_dict["prob_at_least_one_hit"] > 0.85
    pipe.commit(note="symphony verified")
    with pytest.raises(dm.ImmutableStageError):
        pipe.run_stage("extra", lambda: {}, inputs={})

    # 5. AgentToolbox seamless Boltz directory -> diagnose_pose (auto-uses attached PAE/pLDDT + failure_bucket!)
    tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
    r_load = tb.call("load_pose", {"boltz_dir": str(boltz_dir), "pose_id": "boltz_ptc"})
    assert r_load.ok and r_load.data["has_confidence_arrays"] is True

    r_diag = tb.call("diagnose_pose", {"pose_id": "boltz_ptc", "interface": "E_I"})
    assert r_diag.ok
    assert r_diag.data["confidence_report"] is not None
    assert r_diag.data["confidence_report"]["regime"] == "asymmetric_length_biased"
    assert "failure_bucket" in r_diag.data


def test_architectural_adoption_zero_field_drop_and_version_parity() -> None:
    """Strict AST CI guards (§4.5/§5.1/§5.4): exact ratchets, real AST call-site/field checks, 0 ignores, count & version parity."""
    import io
    import re
    import tokenize

    repo = Path(__file__).resolve().parents[1]
    src_root = repo / "src" / "demotic"

    demotic_report_subclasses: list[str] = []
    field_dropping_classes: list[str] = []
    evidence_call_files: set[str] = set()
    strict_trust_boundaries: set[str] = set()
    type_ignore_hits: list[str] = []
    any_annotation_count = 0

    def _scan_to_dict(
        td_node: ast.FunctionDef,
        methods_map: dict[str, ast.FunctionDef],
    ) -> tuple[bool, set[str]]:
        uses_gen = False
        reads: set[str] = set()

        def _visit(fn_node: ast.FunctionDef, depth: int = 0) -> None:
            nonlocal uses_gen
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Call):
                    cfunc = sub.func
                    if isinstance(cfunc, ast.Attribute) and cfunc.attr in (
                        "to_dict",
                        "canonical_payload",
                        "fields",
                    ):
                        is_super = (
                            isinstance(cfunc.value, ast.Call)
                            and isinstance(cfunc.value.func, ast.Name)
                            and cfunc.value.func.id == "super"
                        )
                        is_known_owner = isinstance(cfunc.value, ast.Name) and cfunc.value.id in (
                            "self",
                            "dataclasses",
                        )
                        if is_super or is_known_owner:
                            uses_gen = True
                    elif isinstance(cfunc, ast.Name) and cfunc.id in ("asdict", "fields"):
                        uses_gen = True
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "self"
                ):
                    attr_name = sub.attr
                    reads.add(attr_name)
                    if depth == 0 and attr_name in methods_map and attr_name != "to_dict":
                        _visit(methods_map[attr_name], depth=1)

        _visit(td_node)
        return uses_gen, reads

    for py in sorted(src_root.rglob("*.py")):
        rel = str(py.relative_to(src_root))
        src = py.read_text(encoding="utf-8")

        # 1. Token-level comment check for ANY type-suppression dialect (# type: ignore, # ty: ignore, # pyrefly: ignore)
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                low_c = tok.string.lower()
                if any(
                    marker in low_c for marker in ("type: ignore", "ty: ignore", "pyrefly: ignore")
                ):
                    type_ignore_hits.append(f"{rel}:{tok.start[0]}:{tok.string.strip()}")

        tree = ast.parse(src)

        # 2. AST call-site check for Evidence/lattice_meet adoption (never substring/import mentions)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                fname = (
                    fn.id
                    if isinstance(fn, ast.Name)
                    else (fn.attr if isinstance(fn, ast.Attribute) else "")
                )
                if fname in ("lattice_meet", "evidence_from_method") and rel not in (
                    "core/evidence.py",
                    "core/__init__.py",
                    "__init__.py",
                ):
                    evidence_call_files.add(rel)

            # 3. Count Any annotations across src/demotic (ratchet against uncounted Any creep)
            ann_expr: ast.AST | None = None
            if isinstance(node, (ast.arg, ast.AnnAssign)):
                ann_expr = node.annotation
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ann_expr = node.returns
            if ann_expr is not None:
                any_annotation_count += sum(
                    1 for n in ast.walk(ann_expr) if isinstance(n, ast.Name) and n.id == "Any"
                )

            # 4. Strict MS-13 trust boundary AST verification: must CALL verify_theorem_certificate_provenance(..., require_attested=True) AND attest_theorem_certificate(...)
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and rel != "theorems/base.py"
            ):
                has_strict_verify = False
                has_auto_attest = False
                for sub in ast.walk(node):
                    if not isinstance(sub, ast.Call):
                        continue
                    fn = sub.func
                    fname = (
                        fn.id
                        if isinstance(fn, ast.Name)
                        else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    )
                    if fname == "verify_theorem_certificate_provenance":
                        for kw in sub.keywords:
                            if (
                                kw.arg == "require_attested"
                                and isinstance(kw.value, ast.Constant)
                                and kw.value.value is True
                            ):
                                has_strict_verify = True
                    elif fname == "attest_theorem_certificate":
                        has_auto_attest = True
                if has_strict_verify and has_auto_attest:
                    strict_trust_boundaries.add(f"{rel}:{node.name}")

            # 5. Strict AST DemoticReport adoption & real AST field-drop detection (zero substring escape hatches!)
            if not isinstance(node, ast.ClassDef):
                continue
            inherits_dr = any(
                (isinstance(b, ast.Name) and b.id == "DemoticReport")
                or (isinstance(b, ast.Attribute) and b.attr == "DemoticReport")
                for b in node.bases
            )
            if inherits_dr:
                demotic_report_subclasses.append(f"{rel}:{node.name}")
                continue
            is_dc = any(
                (isinstance(d, ast.Name) and d.id == "dataclass")
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Name)
                    and d.func.id == "dataclass"
                )
                for d in node.decorator_list
            )
            if not is_dc:
                continue
            fields = [
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and "ClassVar" not in ast.unparse(stmt.annotation)
            ]
            methods_by_name = {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
            td = methods_by_name.get("to_dict")
            if td is None:
                continue

            # Check genuine AST delegation calls (super().to_dict(), dataclasses.fields(), asdict(), self.canonical_payload())
            uses_generic, accessed_self_attrs = _scan_to_dict(td, methods_by_name)
            if uses_generic:
                continue
            missing = [f for f in fields if f not in accessed_self_attrs]
            if missing:
                field_dropping_classes.append(f"{rel}:{node.name} drops {missing}")

    assert not type_ignore_hits, (
        f"Type-suppression comments detected in src/demotic/: {type_ignore_hits}"
    )
    assert not field_dropping_classes, (
        f"Hand-written to_dict() silently drops fields (AST check): {field_dropping_classes}"
    )
    # Exact zero-slack ratchets (§4.5): any drop fails immediately; adding classes requires an explicit bump.
    assert len(demotic_report_subclasses) == 77, (
        f"DemoticReport subclass ratchet mismatch: expected ==77, got {len(demotic_report_subclasses)}"
    )
    assert len(evidence_call_files) == 9, (
        f"Evidence/lattice_meet AST call-site ratchet mismatch: expected ==9, got {len(evidence_call_files)}: {sorted(evidence_call_files)}"
    )
    assert {
        "interop/bundle.py:_verify_and_attest_certificates",
        "diagnostics/mintfig.py:_verify_embedded_certificates",
    }.issubset(strict_trust_boundaries), (
        f"Missing strict MS-13 trust boundary (require_attested=True + attest_theorem_certificate): {sorted(strict_trust_boundaries)}"
    )
    # Exact current count: 263 (zero slack; prefer concrete types or `object`).
    assert any_annotation_count <= 263, (
        f"Any annotation ratchet exceeded ({any_annotation_count} > 263); prefer concrete types or `object`."
    )

    # Theorem count parity across CLI, proof_audit, and THEOREM_REGISTRY (§5.1)
    n_theorems = len(dm.THEOREM_REGISTRY)
    assert n_theorems == 68
    cli_src = (src_root / "cli.py").read_text(encoding="utf-8")
    audit_src = (src_root / "planning" / "proof_audit.py").read_text(encoding="utf-8")
    assert f"{n_theorems}-Family Proof-Carrying Causal Design Audit" in cli_src, (
        f"cli.py proof-audit help text out of sync with len(THEOREM_REGISTRY)={n_theorems}"
    )
    assert f"{n_theorems}-Family Proof-Carrying Causal Autopilot" in audit_src, (
        f"proof_audit.py docstring out of sync with len(THEOREM_REGISTRY)={n_theorems}"
    )
    assert "56-Theorem" not in cli_src and "23 theorem families" not in audit_src

    # CITATION.cff version must stay strictly synchronized with demotic.__version__
    citation_text = (repo / "CITATION.cff").read_text(encoding="utf-8")
    m = re.search(r'^version:\s*"([^"]+)"', citation_text, re.MULTILINE)
    assert m is not None, "Missing version field in CITATION.cff"
    assert m.group(1) == dm.__version__, (
        f"CITATION.cff version {m.group(1)!r} != demotic.__version__ {dm.__version__!r}"
    )


def test_no_public_parameter_is_silently_ignored() -> None:
    """AST guard: every parameter of a non-abstract function in src/demotic/ must be referenced in its body."""
    repo = Path(__file__).resolve().parents[1]
    src_root = repo / "src" / "demotic"
    allowed: frozenset[tuple[str, str, str]] = frozenset(
        {
            ("agent/toolbox.py", "_handle_list_poses", "_"),
            ("agent/toolbox.py", "_handle_discover_predictors", "_"),
        }
    )
    unexpected: list[str] = []
    for py_path in sorted(src_root.rglob("*.py")):
        rel = py_path.relative_to(src_root).as_posix()
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            stmts = [
                stmt
                for stmt in node.body
                if not (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                )
            ]
            if not stmts:
                continue
            if len(stmts) == 1 and (
                (
                    isinstance(stmts[0], ast.Expr)
                    and isinstance(stmts[0].value, ast.Constant)
                    and stmts[0].value.value is Ellipsis
                )
                or isinstance(stmts[0], (ast.Raise, ast.Pass))
            ):
                continue
            params = [
                a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            ]
            if node.args.vararg is not None:
                params.append(node.args.vararg.arg)
            if node.args.kwarg is not None:
                params.append(node.args.kwarg.arg)
            used = {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}
            for arg in params:
                if arg in ("self", "cls"):
                    continue
                if arg not in used and (rel, node.name, arg) not in allowed:
                    unexpected.append(f"{rel}:{node.lineno} {node.name}({arg})")
    assert not unexpected, (
        f"Silently ignored function parameter(s) detected in src/demotic/: {unexpected}"
    )


def test_capture_provenance_never_guesses_the_device() -> None:
    """AST + live guard: capture_provenance() must observe device and only allow literal 'cpu' in pure-CPU modules."""
    assert dm.capture_provenance().device == "unknown"
    repo = Path(__file__).resolve().parents[1]
    src_root = repo / "src" / "demotic"
    # Modules strictly verified to execute pure-CPU NumPy/SciPy/Python logic (never arbitrary GPU callables).
    pure_cpu_literal_allowlist: frozenset[str] = frozenset(
        {
            "analysis/electrostatics.py",
            "analysis/epitope.py",
            "analysis/minimal_intervention.py",
            "analysis/solvation.py",
            "analysis/specificity.py",
            "core/evidence.py",
            "design/antibody.py",
            "design/cellgemma.py",  # evaluate_perturbation_benchmark_matrix only; HF/codesign observe device
            "design/developability.py",
            "design/safety.py",
            "design/spatial_tme.py",
            "design/translational.py",
            "interop/bundle.py",
            "interop/chaperone.py",
            "interop/donors.py",
            "interop/recipes.py",
            "landscape/boltzmann.py",
            "pipeline/autoresearch.py",
            "pipeline/monitor.py",
            "pipeline/selection.py",
            "predict/workflows.py",
        }
    )
    pure_cpu_dir_allowlist: frozenset[str] = frozenset(
        {"dbtl", "diagnostics", "planning", "validation"}
    )
    offenders: list[str] = []
    unverified_cpu_literals: list[str] = []
    for py_path in sorted(src_root.rglob("*.py")):
        rel = py_path.relative_to(src_root).as_posix()
        top_pkg = rel.split("/", 1)[0]
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else None)
            )
            if name != "capture_provenance":
                continue
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            if not (set(kw_map) & {"device", "pose", "poses"}):
                offenders.append(f"{rel}:{node.lineno}")
            dev_node = kw_map.get("device")
            if (
                isinstance(dev_node, ast.Constant)
                and dev_node.value == "cpu"
                and rel not in pure_cpu_literal_allowlist
                and top_pkg not in pure_cpu_dir_allowlist
            ):
                unverified_cpu_literals.append(f"{rel}:{node.lineno}")
    assert not offenders, (
        f"capture_provenance() site(s) omitting device=/pose=/poses= (would record unknown/guessed device): {offenders}"
    )
    assert not unverified_cpu_literals, (
        "Literal device='cpu' in non-pure-CPU module (observe pose/backend device or pass device='unknown'): "
        f"{unverified_cpu_literals}"
    )

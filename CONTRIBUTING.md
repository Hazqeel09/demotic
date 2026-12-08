# Contributing to Demotic

Thank you for contributing to Demotic. Every change must uphold Demotic's core engineering and epistemic guarantees.

## Local Development Setup

```bash
git clone https://github.com/Hazqeel09/demotic.git
cd demotic
uv sync --extra cu13 --group dev   # or: uv sync --group dev (CPU)
```

## Required Pre-Commit Checks (Local CI Gate)

Run the local verification suite before opening a pull request (Demotic runs CI locally via `scripts/verify_ci_local.py` with zero cloud quota dependency):

```bash
python scripts/verify_ci_local.py
```

This checks:
1. `ruff check` and `ruff format --check` across `src`, `tests`, `hatch_build.py`, `scripts/verify_ci_local.py`, and benchmarks (zero lint or formatting errors).
2. Strict Astral `ty check --output-format concise src/demotic` (0 errors, 0 warnings) and Meta `pyrefly check --min-severity error src/demotic` (0 errors).
3. PEP 562 lazy startup time (`<5 ms`), exact 44-method self-applied Glass-Box method provenance audit (`audit_demotic_self_provenance()`), cryptographic SHA-256 verification of all 68 vendored Lean 4 (`v4.34.1`) theorem families across 77 `.lean` files (`verify_all_vendored_lean_proofs()`, 693 theorems / 949 declarations from `Hazqeel09/solved@fd7aec0`), and fail-closed live Lean 4.34.1 kernel + `#print axioms` verification of all 26 local invariants (`verify_local_lean_invariants(require_lean=True)`).
4. Strict Acyclic Layered DAG invariant (`demotic.types.PACKAGE_LAYERS`, zero upward imports, zero elementary package cycles) plus zero-slack AST guards for `DemoticReport` adoption (77 subclasses), zero field drops, zero `# type: ignore` comments, MS-13 attestation enforcement, theorem-count parity, and `CITATION.cff` version parity.
5. `v0.17.2` + `v0.17.3` + `v0.18.0` + `v0.18.1` deep verification, audit hardening, property/falsification guards, MS-21..MS-35 moonshots, and 14-module per-module coverage floors (`>= 80%`).
6. External oracle, MS-7 metamorphic contract, security, epistemic lattice, and moonshot verification (`tests/test_v0171_moonshot_and_oracles.py`).
7. Self-certifying Glass-Box & property invariant suites (`tests/test_v016_self_certifying_glassbox.py`, `tests/test_v017_property_invariants.py`).
8. Full gentle single-threaded `pytest` across experimental crystal fixtures (`tests/fixtures/`).

### Running Coverage Locally

When running `coverage.py` alongside `pytest`, disable the `jaxtyping` import-hook plugin (`-p no:jaxtyping`) and pass the source directory path (`--source=src/demotic`) so `jaxtyping`'s AST rewriter does not conflict with `coverage.py` tracing:

```bash
python -m coverage run --source=src/demotic -m pytest -p no:jaxtyping tests/test_v0180_tmol_chaperone_moonshots.py tests/test_v0181_audit_hardening_and_properties.py
python -m coverage report -m
```

## Engineering & Epistemic Rules

- **No placeholders or mock physics**: compute every biophysical score on experimental crystal structures (`2PTC`, `1UBQ`, `1BRS`, `1STP`).
- **Honest `MethodProvenance`**: every new biophysical or ML method must register a `MethodProvenance` entry in `src/demotic/core/evidence.py` with explicit `fidelity` (`faithful | approximate | inspired_by | rank_ordinal`), `known_approximations`, and published `reference_anchors` (mandatory for `faithful`).
- **Strict Acyclic Layering**: never import upward across `demotic.types.PACKAGE_LAYERS`.
- **Fail loud**: never silently swallow missing chains, invalid parameters, colliding artifact keys, or missing optional backends.
- **License**: Demotic is source-available under the Modified MIT License in [LICENSE](LICENSE) (free for everyone, with public attribution required of organizations above $100,000 USD/month revenue; no fees, royalties, or revenue share).

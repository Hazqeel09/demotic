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
1. `ruff check src tests hatch_build.py scripts/verify_ci_local.py benchmarks/benchmark_v017_speedups.py` (zero lint errors).
2. Astral `ty check --exit-zero-on-warning src/demotic` (0 static type errors; `pyrefly` also configured in `pyproject.toml`).
3. PEP 562 lazy startup time (`<5 ms`), self-applied Glass-Box method provenance audit (`audit_demotic_self_provenance()`, 32 methods), cryptographic SHA-256 verification of all 68 vendored Lean 4 (`v4.34.1`) theorem families across 77 `.lean` files (`verify_all_vendored_lean_proofs()`, 693 theorems / 949 declarations from `Hazqeel09/solved@fd7aec0`), and live Lean 4.34.1 kernel + `#print axioms` verification of all 20 local invariants (`verify_local_lean_invariants()`).
4. Strict Acyclic Layered DAG invariant (`demotic.types.PACKAGE_LAYERS`, zero upward imports, zero elementary package cycles, and `to_dict()` on every `*Report` class).
5. External oracle, MS-7 metamorphic contract, security, epistemic lattice, and moonshot verification (`tests/test_v0171_moonshot_and_oracles.py`).
6. Self-certifying Glass-Box & property invariant suites (`tests/test_v016_self_certifying_glassbox.py`, `tests/test_v017_property_invariants.py`).
7. Full gentle single-threaded `pytest` across experimental crystal fixtures (`tests/fixtures/`).

## Engineering & Epistemic Rules

- **No placeholders or mock physics**: compute every biophysical score on experimental crystal structures (`2PTC`, `1UBQ`, `1BRS`, `1STP`).
- **Honest `MethodProvenance`**: every new biophysical or ML method must register a `MethodProvenance` entry in `src/demotic/core/evidence.py` with explicit `fidelity` (`faithful | approximate | inspired_by | rank_ordinal`), `known_approximations`, and published `reference_anchors` (mandatory for `faithful`).
- **Strict Acyclic Layering**: never import upward across `demotic.types.PACKAGE_LAYERS`.
- **Fail loud**: never silently swallow missing chains, invalid parameters, colliding artifact keys, or missing optional backends.
- **License**: Demotic is source-available under the Modified MIT License in [LICENSE](LICENSE) (free for academic, personal, and commercial organizations with monthly revenue up to $100,000 USD).

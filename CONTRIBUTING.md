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
1. `ruff check src tests` (zero lint errors).
2. Strict Acyclic Layered DAG invariant (`demotic.types.PACKAGE_LAYERS`, zero upward imports, zero elementary package cycles, and `to_dict()` on every `*Report` class).
3. Cryptographic SHA-256 verification of all 56 vendored Lean 4 (`v4.8.0`) theorem source files (`verify_all_vendored_lean_proofs()`).
4. Self-applied Glass-Box method provenance audit (`audit_demotic_self_provenance()`).
5. PEP 562 lazy startup time and zero eager loading of `torch`/`tmol`/`openmm`/`freesasa` on pure-Python paths.
6. Gentle single-threaded `pytest` across experimental crystal fixtures (`tests/fixtures/`).

## Engineering & Epistemic Rules

- **No placeholders or mock physics**: compute every biophysical score on experimental crystal structures (`2PTC`, `1UBQ`, `1BRS`, `1STP`).
- **Honest `MethodProvenance`**: every new biophysical or ML method must register a `MethodProvenance` entry in `src/demotic/core/evidence.py` with explicit `fidelity` (`faithful | approximate | inspired_by | rank_ordinal`), `known_approximations`, and published `reference_anchors` (mandatory for `faithful`).
- **Strict Acyclic Layering**: never import upward across `demotic.types.PACKAGE_LAYERS`.
- **Fail loud**: never silently swallow missing chains, invalid parameters, colliding artifact keys, or missing optional backends.
- **License**: Demotic is source-available under the Modified MIT License in [LICENSE](LICENSE) (free for academic, personal, and commercial organizations with monthly revenue up to $100,000 USD).

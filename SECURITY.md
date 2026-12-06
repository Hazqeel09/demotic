# Security Policy

## Reporting a Vulnerability

If you discover a security issue in Demotic (such as unsafe deserialization, path traversal in RO-Crate or workspace snapshots, command injection in `CommandStage`, or integrity bypasses in `verify_minted_figure` / `verify_proven_claim_bundle` / `verify_all_vendored_lean_proofs`), please report it privately via GitHub Security Advisories at:

https://github.com/Hazqeel09/demotic/security/advisories/new

Please include:
- Demotic version (`python -c "import demotic; print(demotic.__version__)"`)
- Reproduction steps or proof-of-concept
- Expected vs. actual security boundary behavior

## Security Design Guarantees

- **No `pickle` deserialization**: workspaces, RO-Crates, ARAH recipes, Stage-2 expression decoders (`.npz`/`.json`), and figure sidecars use JSON, NumPy (`allow_pickle=False`), or safetensors only.
- **Tamper-evident provenance**: `verify_minted_figure`, `verify_proven_claim_bundle`, `verify_reproduction_package`, and `verify_all_vendored_lean_proofs` recompute full SHA-256 digests over artifacts and vendored Lean 4 source files.
- **Atomic file writes**: state snapshots and sidecar JSONs write via temporary files and atomic `os.replace`.
- **Subprocess isolation**: `CommandStage` executes explicit argument vectors (no `shell=True`) with wall-clock and memory guards via `ResourceBudget`.

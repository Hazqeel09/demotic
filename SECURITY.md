# Security Policy

## Reporting a Vulnerability

If you discover a security issue in Demotic (such as unsafe deserialization, path traversal in RO-Crate, figure sidecars, claim bundles, or workspace snapshots, C++ memory safety or DoS issues, command injection in `CommandStage`, or integrity bypasses in `verify_minted_figure` / `verify_proven_claim_bundle` / `verify_reproduction_package` / `verify_all_vendored_lean_proofs`), please report it privately via GitHub Security Advisories at:

https://github.com/Hazqeel09/demotic/security/advisories/new

Please include:
- Demotic version (`python -c "import demotic; print(demotic.__version__)"`)
- Reproduction steps or proof-of-concept
- Expected vs. actual security boundary behavior

## Security Design Guarantees & Threat Model Boundaries

- **No `pickle` deserialization**: workspaces, RO-Crates, ARAH recipes, Stage-2 expression decoders (`.npz`/`.json`), confidence arrays (`np.load(..., allow_pickle=False)`), and figure sidecars use JSON, NumPy without pickle, or safetensors only.
- **Explicit Tri-State Verification, Ed25519 DSSE & Mandatory Domain-Separated HMAC (`demotic.core.crypto`)**:
  - Artifacts (`mintfig`, `pipeline/repro`, `interop/bundle`, `MerkleExposureLedger`) report an explicit tri-state `VerificationStatus = Literal["attested", "integrity_only", "failed"]`:
    - `integrity_only` (`integrity_only_unkeyed_sha256`): detects accidental corruption and drift, not adversarial re-hashing by an attacker with write access.
    - `attested`: either asymmetric pure-Python **RFC 8032 Ed25519** inside a **DSSE** PAE + in-toto v1 envelope (`attested_ed25519`, verified against IETF RFC 8032 §7.1 vectors) or constant-time verified **domain-separated HMAC-SHA256** (`authenticated_hmac_sha256`, with fail-closed rejection on empty `DEMOTIC_SIGNING_KEY=""` and per-artifact-type HKDF-style domain key derivation so cross-artifact HMAC replay is impossible).
    - `failed`: any hash, signature, extra-file, or schema violation.
  - `verify_all_vendored_lean_proofs` verifies all 68 vendored Lean 4.34.1 theorem families across 77 `.lean` files (`693` theorems / `949` declarations from `Hazqeel09/solved@fd7aec0`) against `lean_manifest.json` whose digest is pinned in code (`LEAN_MANIFEST_SHA256`) with hardened comment/string/escape-token scanning (`decide +native`, `opaque`, `import Lean`, `@[extern]`), and `verify_local_lean_invariants()` runs the local Lean 4.34.1 kernel plus `#print axioms` auditing (`['Quot.sound', 'propext']`) on all 20 invariants in `DemoticInvariants.lean`.
  - 4-state `VerificationStatus` (`attested_asymmetric`, `authenticated_symmetric`, `integrity_only`, `failed`) prevents conflating shared-secret HMAC with third-party Ed25519 DSSE signatures, and MS-13 trust boundaries reject tampered `TheoremCertificate`s inside `DemoticReport.to_dict()`, `mintfig`, `interop/bundle`, and `DefectAttestation`.
- **Sandboxed agent filesystem, tamper-evident snapshots & path containment**: `demotic mcp` defaults to sandboxing filesystem access to the current working directory (override via `--sandbox-root` or `DEMOTIC_SANDBOX_ROOT`; `--no-sandbox` requires explicit opt-in). `AgentWorkspace.save_snapshot` refuses overwriting non-empty non-snapshot directories or `sandbox_root` itself and writes a mandatory SHA-256 hash-chained ledger (`ledger_head_sha256`, `ledger_chain_sha256`) plus per-pose/prediction `file_sha256`; `load_snapshot(verify_hashes=True)` rejects missing or tampered hashes with zero legacy bypass. `verify_minted_figure`, `verify_proven_claim_bundle`, and `verify_reproduction_package` enforce strict directory containment, mandatory `ro_crate_sha256`, and reject any unexpected extra file anywhere inside the artifact directory.
- **Native C++ & JIT cache hardening**: `_demotic_geom.cpp` validates all array lengths, finite coordinates/radii, `mol_ids` domain `{0, 1}`, probe/cutoff bounds, and canonicalizes unsorted CSR exclusion lists inside C++ and Python (`try/catch`, `int64_t` offsets, clamped `SpatialGrid::query_radius`). Runtime JIT cache keys include compiler version and ABI flags, enforce owner-only `0o700` permissions, and reject symlinks or foreign-owned files via `lstat` before `dlopen`.
- **Input & DoS bounds**: `.pdb.gz`/`.cif.gz`/FASTA loaders stream-read with bounded byte caps (`read_gzip_bytes_bounded`, 256 MiB), `to_fraction` guards scientific-notation exponent DoS, all `AgentToolbox` Pydantic schemas enforce `extra="forbid"`, `allow_inf_nan=False`, and recursive string/list/dict resource caps, and `DemoticMCPServer.serve_stdio` enforces a streaming `max_message_bytes` limit (16 MiB) plus strict JSON parsing rejecting `NaN`/`Infinity`, extreme nesting, and huge-integer DoS cleanly with JSON-RPC `-32700`.
- **Atomic file writes**: snapshots, PDB/mmCIF exports, PNGs, and sidecar JSONs write via temporary files, `fsync`, `os.replace`, and parent-directory `fsync`; `AgentWorkspace.save_snapshot` swaps snapshot directories atomically so stale poses cannot linger.
- **Subprocess isolation & privacy**: `CommandStage` executes explicit argument vectors (no `shell=True`), enforces Linux `RLIMIT_AS` memory caps and default timeouts via `ResourceBudget`, and strips `DEMOTIC_SIGNING_KEY` from child environments. `capture_provenance()` redacts `hostname` by default (`include_hostname=False`) and isolates wheel installs from enclosing user git repositories.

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
- **Explicit Integrity vs. Keyed Authenticity (`demotic.core.crypto`)**:
  - Without a signing key, `verify_minted_figure`, `verify_proven_claim_bundle`, and `verify_reproduction_package` report `integrity_mode="integrity_only_unkeyed_sha256"`: unkeyed SHA-256 detects accidental corruption and drift, not adversarial re-hashing by an attacker with write access to the artifact directory.
  - When a secret key is supplied (`signing_key=` or `DEMOTIC_SIGNING_KEY`), artifacts carry constant-time verified keyed **HMAC-SHA256** tags (`integrity_mode="authenticated_hmac_sha256"`, with optional `require_authenticated=True`) that reject forged re-hashed artifacts.
  - `verify_all_vendored_lean_proofs` verifies all 56 vendored `.lean` files against `lean_manifest.json` whose digest is pinned in code (`LEAN_MANIFEST_SHA256`), and `verify_local_lean_invariants()` runs the local Lean 4.34.1 kernel on `DemoticInvariants.lean`.
- **Sandboxed agent filesystem & path containment**: `AgentWorkspace(sandbox_root=...)` (or `DEMOTIC_SANDBOX_ROOT`) confines tool reads/writes, `load_snapshot` checks containment and per-pose `file_sha256`, `figure_id` rejects path separators/`..`, and `verify_minted_figure` / `verify_proven_claim_bundle` / `verify_reproduction_package` enforce strict directory containment and detect extra unverified input files.
- **Native C++ & JIT cache hardening**: `_demotic_geom.cpp` validates all array lengths, finite coordinates/radii, and parameter bounds inside C++ and Python (`try/catch`, `int64_t` offsets, clamped `SpatialGrid::query_radius`). Runtime JIT cache directories enforce owner-only `0o700` permissions and reject symlinks or foreign-owned files via `lstat` before `dlopen`.
- **Input & DoS bounds**: `.pdb.gz`/`.cif.gz` loaders stream-decompress with a 256 MiB cap (`read_gzip_bytes_bounded`), all 106 `AgentToolbox` Pydantic schemas enforce `extra="forbid"`, `allow_inf_nan=False`, and string/list/sequence caps, and `DemoticMCPServer.serve_stdio` enforces a streaming `max_message_bytes` limit (default 16 MiB) without buffering oversized lines.
- **Atomic file writes**: snapshots, PDB/mmCIF exports, PNGs, and sidecar JSONs write via temporary files, `fsync`, `os.replace`, and parent-directory `fsync`; `AgentWorkspace.save_snapshot` swaps snapshot directories atomically so stale poses cannot linger.
- **Subprocess isolation & privacy**: `CommandStage` executes explicit argument vectors (no `shell=True`), enforces Linux `RLIMIT_AS` memory caps and default timeouts via `ResourceBudget`, and strips `DEMOTIC_SIGNING_KEY` from child environments. `capture_provenance()` redacts `hostname` by default (`include_hostname=False`) and isolates wheel installs from enclosing user git repositories.

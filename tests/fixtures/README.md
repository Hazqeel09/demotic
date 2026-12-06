# Experimental Structure Test Fixtures (`tests/fixtures/`)

All coordinate files in this directory originate from the **RCSB Protein Data Bank (PDB)**, which distributes experimental macromolecular structure files under **CC0 1.0 Universal (Public Domain Dedication)**.

| File | PDB ID | System | Chains / Ligands | Experimental Method & Role in Demotic Tests |
|---|---|---|---|---|
| `1UBQ.pdb` / `1UBQ.cif` | `1UBQ` | Human Ubiquitin (76 aa) | Chain A | X-ray (1.8 Å); monomer stability, P-SEA SS, Ramachandran, MLIP conservative-force audit, PDB vs mmCIF parity |
| `2PTC.pdb` | `2PTC` | Bovine β-trypsin – BPTI complex | Chains E, I | X-ray (1.9 Å); Lawrence & Colman (1993) Connolly $S_c$ anchor (`0.7657` vs published `0.76`), interface analysis, DockQ, solvation |
| `1BRS.pdb` | `1BRS` | Barnase – Barstar complex | Chains A–F (A_D primary) | X-ray (2.0 Å); Schreiber & Fersht (1995) alanine-scan hotspot anchor, electrostatics, covalent exclusion & thread-determinism tests |
| `1VFB.pdb` | `1VFB` | Mouse Fv D1.3 – Hen Egg Lysozyme | Chains A, B, C | X-ray (1.8 Å); IMGT antibody Fv/CDR audit, cis-Pro indexing (`Ser7-Pro8`, `Thr94-Pro95`). **Provenance note:** contains 677 explicit hydrogens added post-download (`3,456` ATOM/HETATM lines vs original `MASTER numCoord = 2779`). |
| `1MEL.pdb` | `1MEL` | Camelid VHH cAb-Lys3 – Lysozyme | Chains A, L | X-ray (2.5 Å); nanobody/VHH IMGT CDR numbering & TAP developability audit |
| `1STP.cif` | `1STP` | Streptavidin – Biotin complex | Chain A + `BTN` | X-ray (2.6 Å); high-affinity protein-ligand Connolly $S_c$ and small-molecule interface analysis |
| `1HSG.cif` | `1HSG` | HIV-1 Protease – Indinavir (`MK1`) | Chains A, B + `MK1` | X-ray (2.0 Å); homodimer + clinical drug-ligand interface & PoseBusters tests |

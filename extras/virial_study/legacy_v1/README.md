# LEGACY v1 (superseded by the term-by-term package in the parent directory)
First version of the atomic-vs-molecular strain-virial study (18 Nov 2026, 5 terms, no ML/bonded/kinetic, no splits). Kept for the record with two corrections:
* `table.csv` / `results.json`: the old column `dP` (= P_atomic - P_molecular) is renamed `dP_at_minus_mol`; `dP_mol_minus_at` (= P_mol - P_at) is added explicitly. `per_frame_terms.csv` always held mol - at (column renamed `dP_mol_minus_at_atm`).
* **DCM rows are wrong in the taper width** (4.5 A used, production 5.0 A); acetone rows are unaffected. `frames/` holds the raw per-frame files of this version (they were missing from the first push).

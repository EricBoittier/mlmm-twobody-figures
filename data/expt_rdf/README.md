# Reference (diffraction-derived) partial RDFs for Figs. 1(b) and 3(b)

Optional inputs. If the CSV files below exist, `scripts/make_figs_dcm_aco.py` draws them as black dotted traces in panel (b)
of Fig. 1 (DCM) and Fig. 3 (acetone), with the same vertical offsets as the simulation curves, adds a legend entry and adds the
first-maximum position/height to the text block right of the panel. If they are absent the figures are unchanged (pixel-identical).
No file in this directory is invented: every file must be a digitisation of a published figure or a table supplied by the authors.

These are **not raw experiment**. Site-site partials are not measurable directly; they come from RMC (or EPSR) models fitted to
the neutron and X-ray structure factors. Call them "RMC (neutron+X-ray) reference partials" in text and captions, never "experiment".

## Files and curves to digitise

| file | curve | source |
|---|---|---|
| `dcm_cc.csv`   | intermolecular C-C   | Pothoczki, Kohara, Pusztai, J. Mol. Liq. 153, 112 (2010), doi:10.1016/j.molliq.2010.01.011; CH2Cl2. Fig. 4(a). Fig. 1 is F(Q), not the partials. |
| `dcm_clcl.csv` | intermolecular Cl-Cl | same paper, Fig. 4(f) |
| `dcm_hcl.csv`  | intermolecular H-Cl  | same paper, Fig. 4(d) (H sites around Cl) |
| `aco_cc.csv`   | intermolecular C(O)-C(O) (carbonyl C - carbonyl C) | acetone reference, to be decided (candidate: McLain, Soper, Luzar, J. Chem. Phys. 124, 074502 (2006), doi:10.1063/1.2170077, neutron + EPSR) |
| `aco_oh.csv`   | intermolecular O-H(methyl) (H sites around the carbonyl O) | same |

Use only the intermolecular part of each partial (the simulation curves are intermolecular). If the paper shows the total partial
including the intramolecular peak, digitise only r above the intramolecular range, or the intermolecular partial if given.

## Exact CSV format

```
# source: Pothoczki, Kohara, Pusztai, J. Mol. Liq. 153, 112 (2010), Fig. 4(a), CH2Cl2 C-C
# doi: 10.1016/j.molliq.2010.01.011
# method: RMC/NX fit to neutron + X-ray structure factors; digitised by <name>, <date>, tool <tool>
# label: RMC (neutron+X-ray), Ref.        <- optional; overrides the default legend text
r_A,g
2.00,0.000
2.10,0.012
...
```

- Header: one or more lines starting with `#` (source, DOI, method; mandatory in content, free in wording). Then exactly `r_A,g`.
- `r_A` in Angstrom, strictly increasing, within [0, 15]; `g` dimensionless, >= 0. Comma separated, no spaces, `.` decimal.
- The figure script plots 2–12 Å. Do not pad with zeros to fill that window. C–C in Fig. 4 runs to 12 Å and the intermolecular curve starts near 3.3 Å (below the closest approach g = 0). H–Cl and Cl–Cl axes end at 8 Å, so those files end there.

## Digitisation guide

1. Take the figure from the vector PDF if possible (extract the paths), else a raster at >= 300 dpi. Do not use a screenshot.
2. Calibrate with the axis ticks: at least two x ticks and two y ticks far apart (e.g. r = 2 and 10 A; g = 0 and 3). Note whether the
   paper offsets the curves; subtract the offset so that g -> 1 at large r.
3. Use a digitiser (WebPlotDigitizer, or `plot-digitizer` automatic colour extraction). Sample every 0.05-0.1 A (finer, 0.02 A, across
   the first peak) so that the first maximum is resolved to better than 0.02 A; about 150-250 points over 2-12 A.
4. Do not smooth. Keep the digitised points; the figure script draws straight segments. Any smoothing used must be written in the
   `# method:` header (a 3-point running mean is the most that should be applied, and then peak heights must be re-read from raw points).
5. Digitisation uncertainty is about 0.02 in g (about 1 px at the usual figure size) and about 0.02-0.05 A in r. Quote reference
   first-maximum positions to 0.05 A and heights to 0.05, not more. RMC statistical noise is larger than this and is not included.
6. Check: g -> 1 for r > 10 A; the first-maximum position and the C-C coordination number (`compare_to_ref.py`) agree with the paper's
   text (C-C coordination number 12.9, first minimum 7.0 A for CH2Cl2).

## Citation requirements

The caption and Methods must cite the original paper (and its method, RMC), state that the curves are digitised from the paper's
figure (or supplied by the authors as tables), and call them model-derived partials. Keep the `# source:` / `# doi:` header lines.
Check the publisher's reuse terms for digitised data (reproduction of data points is normally fine with citation; do not copy the figure).

## Test

`python tests/check_expt_rdf.py` checks every present file (monotonic r in [0, 15] A, g >= 0, header comment, columns) and passes when none exist.

## Provenance of the shipped files (status as of 19 Nov 2026)

`dcm_cc.csv`, `dcm_clcl.csv` and `dcm_hcl.csv` are RMC/NX partials of liquid CH2Cl2 digitised on 18 Nov 2026 from the embedded Fig. 4 JPEG of the source paper
(the header lines carry the citation) by stroke tracing, with no smoothing. Their `# method:` header names a script, `digitize_pusztai2010.py`.
**That script is not in this repository and could not be found on the authors' working machine on 19 Nov 2026** (searched the manuscript repo, the analysis tree and the scratch directories).
It is therefore not possible to regenerate the three CSVs from the figure here; they must be taken as shipped. The digitisation was not independently repeated here.
No raw tables from the authors of the paper were used. The tracing script and the source JPEG are still to be added if they are recovered.

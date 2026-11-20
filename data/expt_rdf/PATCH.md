# PATCH (proposed, not applied) — v0.tex, Figs. fig:dcm / fig:aco and the DCM structure paragraph

Status 20 Nov 2026. Nothing in v0.tex has been edited. Regenerated figure: `out/fig05_dcm.pdf` (preview `out/fig05_dcm_preview.png`).

## What changed in the data

- `dcm_cc.csv`, `dcm_clcl.csv`, `dcm_hcl.csv` were re-digitised reproducibly (`scripts/digitise_pothoczki2010_fig4.py`) from
  Pothoczki, Kohara, Pusztai, J. Mol. Liq. 153, 112 (2010), Fig. 4(a,f,d). The publisher caption says "Solid line: HS; dashed line: RMC/NX".
  Only the dashed RMC/NX stroke is now traced. Error estimate: about 1 px for points where the dashed stroke is resolved ('sep'), so 0.085 Å (C–C) / 0.05 Å (Cl–Cl, H–Cl) in r and 0.013–0.015 in g.
  For 'merged' points (strokes coincide) it is up to about 2.5 px, i.e. up to about 0.035 in g. These are 84/106 (C–C), 57/88 (H–Cl) and 34/74 (Cl–Cl) of the points, mostly the long-range tails.
  Quote peaks to 0.05 Å / 0.05 (README rule). The C–C coordination number to 7.0 Å is 12.86 (paper: 12.9). The digitised C–C minimum is flat (argmin 7.47 Å, noisy; the paper gives 7.0 Å).
  The C–C height 1.67 comes from a 3-px peak tip, using the outer-edge rule documented in the script; it is 1.57 if the run centre is used instead.
  Supporting the stroke assignment: the solid curves jump vertically at exactly the RMC/HS cut-offs (Cl–Cl 3.2 Å, H–Cl 2.5 Å), as a hard-sphere contact value does. The dashed curves rise smoothly.
- The 18 Nov files (moved to `superseded_18Nov/`) were partly traced on the **HS** stroke. Several numbers in v0.tex come from them and change:

| quantity | v0.tex now (18 Nov digitisation) | new (RMC/NX dashed stroke) |
|---|---|---|
| C–C first max | 4.49 Å, 1.57 | 4.66 Å, 1.67 (quote 4.65 Å, 1.65) |
| Cl–Cl first max | 3.43 Å, 1.39 (this is the HS contact peak at the 3.2 Å cut-off) | 3.65 Å, 1.53 (quote 3.65 Å, 1.55) |
| H–Cl first max (window 2.2–3.6 Å) | 3.04 Å, 0.98 (SI); main text: "no resolved contact peak" | 3.06 Å, 0.97 (small bump after the 2.5 Å cut-off; the largest intermolecular max is 5.44 Å, 1.15) |
| C–C coordination number to 7.0 Å, digitised curve | 12.94 / 12.99 | 12.86 |

Consequence for the text: ML/MM and CGenFF Cl–Cl maxima (3.79 Å) are now 0.14 Å from the RMC/NX maximum (3.65 Å), within about 3 px of the source image. "The earlier Cl–Cl maximum of the reverse Monte Carlo model is not reproduced by either force field" no longer holds as stated. ML/MM C–C (4.51 Å) is now 0.15 Å inside the RMC/NX maximum (4.66 Å), which is under 2 px of the source (0.085 Å/px), so the two agree within the digitisation. That is still much closer than CGenFF (5.23 Å, 0.57 Å out).

Minor oddity to note, not changed. The paper's text says the HS reference "overestimated the closest carbon–carbon distance". In Fig. 4(a), though, the dashed (RMC/NX) C–C curve starts rising slightly *later* (about 3.35 Å) than the solid HS curve (about 3.25 Å). The difference is at the 1–2 px level. The caption is taken as authoritative.

## Proposed caption text

### fig:dcm, panel (b). Replace the sentence starting "dotted black curves are ..." with:

> dotted black curves: intermolecular partials of the reverse Monte Carlo (RMC) model fitted jointly to neutron and X-ray structure factors of liquid CH$_2$Cl$_2$ by Pothoczki et al.\cite{pusztai:2010}. These are model-derived partials, not a direct measurement. They were digitised from the dashed RMC curves of their Fig.~4 (uncertainty about 0.05--0.09~\AA\ in $r$ and 0.015--0.035 in $g$);

### Main-text paragraph (line ~553). Sentences to replace

- "against 4.49~\AA\ (1.57) for the reverse Monte Carlo fit; for $g_{\rm ClCl}$ the maxima are at 3.43~\AA\ (1.39, reverse Monte Carlo), 3.79 ..." becomes
  "against 4.66~\AA\ (1.67) for the reverse Monte Carlo fit; for $g_{\rm ClCl}$ the maxima are at 3.65~\AA\ (1.53, reverse Monte Carlo), 3.79~\AA\ (1.50, ML/MM) and 3.79~\AA\ (1.46, CGenFF), and for $g_{\rm HCl}$ at 3.06~\AA\ (0.97, reverse Monte Carlo), 3.01~\AA\ (1.05, ML/MM) and 3.11~\AA\ (1.01, CGenFF)."
- Delete "The H--Cl partial of the diffraction-based fit has no resolved intermolecular contact peak." Replace it with: "The H--Cl partial of the diffraction-based fit shows only a weak maximum (0.97) at 3.06~\AA."
- "...whereas the earlier Cl--Cl maximum of the reverse Monte Carlo model is not reproduced by either force field." becomes
  "...and both force fields place the Cl--Cl maximum 0.14~\AA\ beyond that of the reverse Monte Carlo model, about three pixels of the source figure."
- "Where solid (ML/MM) and dashed (reverse Monte Carlo) strokes of the source figure could not be separated, the shared stroke was kept, so heights carry the digitisation error." The current sentence is wrong: the solid stroke in the source is the hard-sphere reference, not ML/MM. It becomes
  "In the source figure the RMC curves are dashed and the hard-sphere reference curves solid. Only the dashed curves were digitised. Where the two coincide, the shared stroke was used."
- "which integrates to 12.99 to 7.0~\AA\ at 0.00939 molecules\,\AA$^{-3}$" becomes "which integrates to 12.86 to 7.0~\AA\ at 0.00936 molecules\,\AA$^{-3}$". The number density is the paper's 0.0468 atoms Å$^{-3}$ divided by 5. Re-check it if you used 0.00939 deliberately.

### SI paragraph for fig:dcm (line ~986)

"RMC fits: 4.49\,\AA/1.57, 3.43\,\AA/1.39, 3.04\,\AA/0.98" becomes "RMC fits: 4.66\,\AA/1.67, 3.65\,\AA/1.53, 3.06\,\AA/0.97".

### Optional, not done: F(Q) inset in fig:dcm

The F(Q) points of Pothoczki Fig. 1 (`dcm_fq_*.csv`) are the only directly measured DCM structure data, and they already appear in SI Fig. si:fig:fq. Panel (b) and the legend column are full, so an inset would cost legibility. A one-line pointer in the caption is recommended instead: "Measured total structure factors are compared in SI Figure~\ref{si:fig:fq}."

### fig:aco: no change

No acetone reference curve was added. McLain, Soper and Luzar, J. Chem. Phys. 124, 074502 (2006), doi:10.1063/1.2170077, is titled "Orientational correlations in liquid acetone and dimethyl sulfoxide: a comparative study". The full text could not be retrieved: AIP's PDF link returns HTTP 500, the VCU Scholars Compass copy is behind a Cloudflare challenge (403), and the Wayback Machine is unreachable from here. It is still unverified which acetone partials the paper shows, and whether they are EPSR. To proceed, put the PDF at `data/expt_rdf/source/mclain2006_jcp124_074502.pdf`. A browser download from https://scholarscompass.vcu.edu/cgi/viewcontent.cgi?article=1024&context=chem_pubs should work. Once the PDF is there, the figure script already picks up `aco_cc.csv` / `aco_oh.csv`. Any such curves are EPSR model output fitted to neutron data and should be captioned that way.

Legend label used in the figure: "RMC fit to neutron+X-ray F(Q) (Pothoczki 2010)". "exp." was dropped on purpose, because README.md says never to call the partials "experiment" and the legend already has a black "experiment" entry, for density and B2.

## Not touched

- The manuscript repo has its own `data/expt_rdf/dcm_{cc,clcl,hcl}.csv`, which are copies of the superseded 18 Nov files, and its own `make_figs_dcm_aco.py`. `figures/main/fig05_dcm.pdf` there has not been updated. Copy `out/fig05_dcm.pdf` and the three CSVs across when the text is updated.
- `source/` holds the publisher JPEG of Fig. 4. Keep it untracked if the repo is public.

- `tests/check_expt_rdf.py` fails on `dcm_fq_neutron.csv` and `dcm_fq_xray.csv`, which are F(Q) files with `Q_invA,F` columns that the RDF checker does not expect. This failure predates this change, and the three RDF files pass.
- The `(a)`/`1.350` overlap reported by `make_figs_dcm_aco.py` for fig05 also predates this change: it is the same with the original script, and it sits in panel (a).

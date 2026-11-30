"""Main-text Fig. 3 (fig:dmc): holes in the ML pair potential of DCM and their repair (DMC work), out/fig03_dmc.pdf.
Origin: <manuscript>/figdata/dmc/make_fig_dmc_holes_v2.py (manuscript commit 8471148). Review round 1 (20 Nov 2026) changed panel d
(repaired RI-MP2-transfer models of DCM and acetone only, renders as overlays), the panel-c key (coloured text) and text sizes.
Data (provenance: extract/fig03_figS_fq_embedded/build_figdata.py):
  data/figdata/dmc_holes/transfer_path.json          H2-elimination path scan, RI-MP2 / PET student / repaired model (panel b)
  data/figdata/dmc_holes/preds_holetest_{pet,repaired}.npz   held-out walker energies E, E_ref (RI-MP2), group, name (panels a, c)
  data/figdata/dmc_holes/dmc_conv_table_19Nov.csv    DMC table (panel d): monomer E0 (20k walkers) and dimer D0 (column D0_mono20k,
                                                     i.e. with the 20k-walker monomer, as in the manuscript) of the repaired
                                                     RI-MP2-transfer models, DCM and acetone, 2e4 and 1e6 walkers
  data/figdata/dmc_holes/zpe_d0_refs_fig3d.json      harmonic / empirical-anharmonic ZPE, De, harmonic D0 (manuscript values)
  (review round 1, 20 Nov 2026: panel d simplified to the repaired RI-MP2-transfer models only, acetone added, renders as overlays;
   s9_dmc_zpe_dcm.json / repaired_mono_zpe_runs.json (old-model ZPEs) are no longer plotted)
  data/renders/dmc_holes/*.png, render_info.json     POV-Ray renders (raster, not regenerated here; extract/fig03_figS_fq_embedded/render_gallery.py;
                                                     {dcm,aco}_{mono,dimer}.png: render_fig3d_provenance.py.txt)
"""
import csv, json, sys, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import ROLE
D = REPO / "data/figdata/dmc_holes"
REND = REPO / "data/renders/dmc_holes"
RINFO = json.load(open(REND / "render_info.json"))
PXA = 110.0                                                      # render px per Angstrom (render_gallery.PX_PER_A)

# ---- house palette (figstyle.ROLE) -----------------------------------------------------------------
INK, INK2, GRID = ROLE["ink"], ROLE["ink2"], ROLE["grid"]
OLD, NEW, PLUM = ROLE["mlmm"], ROLE["mp2"], ROLE["ink2"]   # PET student = ML colour; repaired RI-MP2-transfer model = MP2 indigo
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.2, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300, "mathtext.default": "regular",
})
KC = 349.755                                                       # cm-1 per kcal/mol (si.tex)


def letter(ax, s, x=-0.02, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def load_rgba(name):
    im = Image.open(REND / f"{name}.png").convert("RGBA")
    bb = im.getchannel("A").point(lambda a: 255 if a > 12 else 0).getbbox()
    return im.crop(bb), ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)


def put_image(ax, name, cx, cy, in_per_A):
    """Draw render `name` centred at (cx, cy) in ax data units that are INCHES, at in_per_A inches per Angstrom."""
    im, _ = load_rgba(name)
    w, h = im.size[0] / PXA * in_per_A, im.size[1] / PXA * in_per_A
    ax.imshow(np.asarray(im), extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), interpolation="lanczos", zorder=2)
    return w, h


# ---------------------------------------------------------------------------------------------------
FW, FH = 7.1, 6.8
fig = plt.figure(figsize=(FW, FH))
gs = GridSpec(2, 2, figure=fig, left=0.085, right=0.985, top=0.97, bottom=0.075, wspace=0.20, hspace=0.30,
              width_ratios=[0.47, 0.53], height_ratios=[1.12, 0.92])

# ============================================ (a) gallery ==========================================
ev = json.load(open(D / "transfer_path.json")); tp = ev["transfer_path"]
po, pn = np.load(D / "preds_holetest_pet.npz"), np.load(D / "preds_holetest_repaired.npz")
ga = fig.add_subplot(gs[0, 0]); ga.axis("off")
posA = ga.get_position(); Wa, Ha = posA.width * 7.1, posA.height * 6.8          # inches
ga.set_xlim(0, Wa); ga.set_ylim(0, Ha); ga.set_position(posA)
ga.set_axis_on(); [s.set_visible(False) for s in ga.spines.values()]; ga.set_xticks([]); ga.set_yticks([])
letter(ga, "a", x=-0.02, y=1.0)
cells = [  # name, title, pet, rep, mp2, idx
    ("ordinary", "ordinary walker", 25), ("monohole", "monomer hole walker", 21),
    ("dimerhole", "dimer hole walker", 0), ("repaired_walker", "repaired-model walker", None)]
TOP = 0.0
cw, ch = Wa / 2, (Ha - 0.32) / 2
IPA_MONO, IPA_DIM = 0.20, 0.085                                 # inches / Angstrom (monomers share one scale, the dimer another)
for k, (key, title, idx) in enumerate(cells):
    col, row = k % 2, k // 2
    x0, ytop = col * cw + (0.06 if col else 0.0), Ha - TOP - row * ch
    xr = x0 + cw - 0.14
    ga.text(x0 + 0.02, ytop, title, fontsize=8, fontweight="bold", va="top", ha="left")
    ipa = IPA_DIM if key == "dimerhole" else IPA_MONO
    put_image(ga, key, x0 + cw * 0.5 + 0.12, ytop - 0.47, ipa)
    hh_ = RINFO[key]["hh"]
    ty = ytop - 0.78
    rows_ = [("H···H", f"{hh_:.2f} Å", PLUM)]
    if idx is not None:
        rows_ += [("PET student", f"{po['E'][idx]:.1f}", OLD), ("repaired", f"{pn['E'][idx]:.1f}", NEW), ("RI-MP2", f"{po['E_ref'][idx]:.1f}", INK)]
    else:
        rows_ += [("repaired", f"{RINFO['repaired_walker']['V_kcal']:.1f}", NEW), ("RI-MP2", "n/a", INK2)]
    for j, (l_, v_, c_) in enumerate(rows_):
        ga.text(x0 + 0.05, ty - j * 0.125, l_, fontsize=7.5, color=c_, ha="left", va="top")
        ga.text(xr, ty - j * 0.125, v_, fontsize=7.5, color=c_, ha="right", va="top")
ga.plot([0.04, 0.04 + 1.0 * IPA_MONO], [Ha - 0.40] * 2, color=INK, lw=0.8, solid_capstyle="butt")
ga.text(0.04 + IPA_MONO + 0.03, Ha - 0.40, "1 Å", fontsize=7, ha="left", va="center")
ga.plot([cw + 0.10, cw + 0.10 + 2 * IPA_DIM], [Ha - 0.40 - ch] * 2, color=INK, lw=0.8, solid_capstyle="butt")
ga.text(cw + 0.10 + 2 * IPA_DIM + 0.03, Ha - 0.40 - ch, "2 Å", fontsize=7, ha="left", va="center")
ga.text(0.0, 0.0, "kcal mol$^{-1}$ above the model minimum\nn/a: no RI-MP2 label on disk", fontsize=7, color=INK2, ha="left", va="bottom")

# ============================================ (b) scan =============================================
sb = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.27, 1.0], hspace=0.03)
gi, gb = fig.add_subplot(sb[0]), fig.add_subplot(sb[1])
hh = np.array(tp["hh"]); mp2 = np.array(tp["mp2_kcal"]); pet = np.array(tp["pet"]); rep = np.array(tp["hole_transfer_o1c150_lr5e-4"])
gb.fill_between(hh, pet, mp2, color=OLD, alpha=0.13, lw=0)
gb.plot(hh, mp2, color=INK, lw=1.8, zorder=3, solid_capstyle="round")
gb.plot(hh, mp2, "o", color="white", mec=INK, mew=0.7, ms=3.2, zorder=4)
gb.plot(hh, pet, color=OLD, lw=1.4, zorder=5)
gb.plot(hh, rep, color=NEW, lw=1.1, zorder=6, ls=(0, (3, 1.2)))
gb.set_xlim(1.96, 0.56); gb.set_xticks([1.8, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6]); gb.set_ylim(-22, 132)
gb.set_xlabel("H$\\cdots$H distance on the H$_2$-elimination path (Å)"); gb.set_ylabel("E − E$_{min}$ (kcal mol$^{-1}$)")
gb.axhline(0, color=INK2, lw=0.4, zorder=1)
gb.grid(True, color=GRID, lw=0.5); gb.set_axisbelow(True)
gb.text(1.28, 92, "RI-MP2", color=INK, fontsize=8, ha="center", va="center", fontweight="bold")
gb.text(1.28, 78, "repaired model", color=NEW, fontsize=8, ha="center", va="center", fontweight="bold")
gb.text(1.52, -15, "PET student (before repair)", color=OLD, fontsize=8, ha="center", va="center", fontweight="bold")
# gap bracket at the right end
gx = 0.625
gb.annotate("", xy=(gx, mp2[-1]), xytext=(gx, pet[-1]), arrowprops=dict(arrowstyle="<->", color=OLD, lw=0.8, shrinkA=0, shrinkB=0))
gb.text(gx - 0.04, 55, f"error {mp2[-1]-pet[-1]:.0f} kcal mol$^{{-1}}$", color=OLD, fontsize=7, ha="center", va="center", rotation=90)
# inset strip (renders aligned in x with their path points)
gi.set_xlim(gb.get_xlim()); gi.set_ylim(0, 1); gi.axis("off")
IPA_I = 0.19
for k, lab in ((0, "equilibrium"), (12, "H$_2$ forming"), (22, "collapsed")):
    x = tp["hh"][k]; xi = x if k != 22 else x + 0.02
    im, _ = load_rgba(f"scan{k}")
    # image axes in inches -> map to data x via axes width
    posb = gb.get_position(); wax = posb.width * 7.1; xr = abs(gb.get_xlim()[1] - gb.get_xlim()[0])
    w_in = im.size[0] / PXA * IPA_I; h_in = im.size[1] / PXA * IPA_I
    w_d = w_in / wax * xr; hax = gi.get_position().height * 6.8; h_d = h_in / hax
    xc = xi
    gi.imshow(np.asarray(im), extent=(xc + w_d / 2, xc - w_d / 2, 0.40 - h_d / 2, 0.40 + h_d / 2), aspect="auto", zorder=2, interpolation="lanczos", clip_on=False)
    gi.text(xc, 1.0, lab, fontsize=7, ha="center", va="top", color=INK2)
    gi.plot([x, x], [0, -0.02], color=INK2, lw=0.5, clip_on=False)
    gb.plot([x, x], [-7, mp2[k]], color=INK2, lw=0.5, ls=(0, (1, 1.5)), zorder=2)
    gb.plot([x], [pet[k]], "o", color=OLD, ms=3.4, zorder=7, mec="white", mew=0.5)
    gb.plot([x], [mp2[k]], "o", color="white", mec=INK, mew=1.0, ms=5.0, zorder=7)
gi.set_xlim(gb.get_xlim()); gi.set_ylim(0, 1)
letter(gi, "b", x=-0.12, y=0.55)

# ============================================ (c) walker validity ==================================
gc = fig.add_subplot(gs[1, 0])
w = np.array(po["group"]) == "walker"
nm = np.array([str(x) for x in po["name"]])
mono = np.array(["_mono_" in x for x in nm])
Eo, En, Er = po["E"], pn["E"], po["E_ref"]
for sel, mk, ms in ((w & mono, "o", 12), (w & ~mono, "s", 11)):
    for a, b, r in zip(Eo[sel], En[sel], Er[sel]):
        gc.plot([a, b], [r, r], color=INK2, lw=0.3, alpha=0.35, zorder=1)
gc.plot([-80, 540], [-80, 540], color=INK, lw=0.8, zorder=2)
for sel, mk, ms in ((w & mono, "o", 13), (w & ~mono, "s", 12)):
    gc.scatter(Eo[sel], Er[sel], s=ms, marker=mk, facecolor="white", edgecolor=OLD, linewidth=0.8, zorder=4)
    gc.scatter(En[sel], Er[sel], s=ms, marker=mk, facecolor=NEW, edgecolor="white", linewidth=0.3, zorder=5, alpha=0.95)
gc.set_xlim(-55, 400); gc.set_ylim(-15, 530)
gc.set_xlabel("model energy (kcal mol$^{-1}$)"); gc.set_ylabel("RI-MP2 energy (kcal mol$^{-1}$)")
gc.grid(True, color=GRID, lw=0.5); gc.set_axisbelow(True)
mae = lambda e, sel: np.abs(e[sel] - Er[sel]).mean()
st = {k: (mae(Eo, s_), mae(En, s_)) for k, s_ in (("all", w), ("mono", w & mono), ("dimer", w & ~mono))}
gc.text(392, 330, "y = x", color=INK, fontsize=7, ha="right", va="top")
gc.text(398, 2, f"MAE, {int(w.sum())} held-out walkers (kcal mol$^{{-1}}$)\nmonomers {st['mono'][0]:.0f} → {st['mono'][1]:.0f}\ndimers {st['dimer'][0]:.0f} → {st['dimer'][1]:.0f}",
        fontsize=7, ha="right", va="bottom", linespacing=1.3, color=INK)
# key as coloured text (series identity by colour; marker shape = monomer / dimer)
for j, (t_, c_) in enumerate((("PET student (open)", OLD), ("repaired (filled)", NEW))):
    gc.text(392, 518 - j * 24, t_, color=c_, fontsize=7.5, ha="right", va="top", fontweight="bold")
gc.text(392, 470, "○ monomer   □ dimer", color=INK, fontsize=7.5, ha="right", va="top")
letter(gc, "c", x=-0.2, y=1.0)
gc.set_title("held-out DMC walkers from the old-model runs (DCM)", fontsize=7.5, loc="left", pad=3, color=INK)

# ============================================ (d) ZPE and D0, repaired RI-MP2-transfer models =========
# DCM and acetone; monomer ZPE (left) and dimer D0 (right); faint POV-Ray renders of the monomer / dimer minimum behind each column.
REF = json.load(open(D / "zpe_d0_refs_fig3d.json"))
rows = list(csv.DictReader(open(D / "dmc_conv_table_19Nov.csv")))
def pick(mol, system, N, runs=None, warm=None):
    out = [r for r in rows if r["mol"] == mol and r["system"] == system and int(float(r["N"])) == N and float(r["dt"]) == 5.0
           and (runs is None or any(r["run"].endswith(x) for x in runs)) and (warm is None or (r["warm"] == "True") == warm)]
    return out
MOL = [("dcm", "DCM", "dcm", "hole_transfer_o1c150_lr5e-4"), ("acetone", "acetone", "aco", "refined_o1c300lr5e-4")]
mono, dim20, dim1m = {}, {}, {}
for key, _, m, tag in MOL:
    mr = pick(m, "mono", 20000, runs=[f"{tag}_w20k_dt5_s{i}" for i in range(3)])
    z = np.array([float(r["E0"]) for r in mr]); se = np.array([float(r["se"]) for r in mr])
    mono[key] = (z.mean(), np.sqrt((se ** 2).sum()) / len(se))                 # mean of seeds, combined block SE
    dim20[key] = [(float(r["D0_mono20k"]), float(r["D0_se"])) for r in pick(m, "dimer", 20000, runs=[f"{tag}_w20k_dt5_s0", f"{tag}_w20k_dt5_s1"])]
    dim1m[key] = [(float(r["D0_mono20k"]), float(r["D0_se"])) for r in pick(m, "dimer", 1000000)]
print("mono ZPE", mono); print("D0 2e4", dim20); print("D0 1e6", dim1m)

sd = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.0, 1.0], wspace=0.42)
gz, gd = fig.add_subplot(sd[0]), fig.add_subplot(sd[1])

def overlay(ax, name, xc, yc, ipa, alpha=0.30):
    """Faint render centred at data (xc, yc), ipa inches per Angstrom, drawn behind the data."""
    im, _ = load_rgba(name); a = np.asarray(im).astype(float) / 255.0; a[..., 3] *= alpha
    pos = ax.get_position(); x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    wd = im.size[0] / PXA * ipa / (pos.width * FW) * (x1 - x0); hd = im.size[1] / PXA * ipa / (pos.height * FH) * (y1 - y0)
    ax.imshow(a, extent=(xc - wd / 2, xc + wd / 2, yc - hd / 2, yc + hd / 2), aspect="auto", interpolation="lanczos", zorder=0.5)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

def ref_seg(ax, x, v, ls, lw=0.9, hw=0.30):
    ax.plot([x - hw, x + hw], [v, v], color=INK, lw=lw, ls=ls, zorder=3, solid_capstyle="butt")

# ---- monomer ZPE, relative to the model's harmonic ZPE (the two ZPEs differ threefold) ----
XL = (-0.50, 2.40); HW = 0.24
gz.set_xlim(*XL); gz.set_ylim(-400, 185)
for x, (key, lab, _, _) in enumerate(MOL):
    overlay(gz, "dcm_mono" if key == "dcm" else "aco_mono", x, 100, 0.12, alpha=0.6)
for x, (key, lab, _, _) in enumerate(MOL):
    h, e = REF[key]["zpe_harm_cm"], REF[key]["zpe_emp_cm"]; z, se = mono[key]
    ref_seg(gz, x, 0.0, (0, (1, 1.2)), hw=HW); ref_seg(gz, x, e - h, (0, (4, 2)), hw=HW)
    gz.errorbar(x, z - h, yerr=se, fmt="o", ms=5.0, mfc=NEW, mec="white", mew=0.5, ecolor=NEW, elinewidth=0.9, capsize=1.8, zorder=6)
    gz.text(x, z - h - 22, f"{z:.0f}", color=NEW, fontsize=8, ha="center", va="top", zorder=7)
gz.text(1 + HW + 0.05, 0.0, "harmonic", fontsize=7.5, ha="left", va="center")
gz.text(1 + HW + 0.05, REF["acetone"]["zpe_emp_cm"] - REF["acetone"]["zpe_harm_cm"], "empirical\nanharm.", fontsize=7.5, ha="left", va="center", linespacing=1.0)
gz.text(1 + HW + 0.05, mono["acetone"][0] - REF["acetone"]["zpe_harm_cm"], "DMC", color=NEW, fontsize=7, ha="left", va="center", fontweight="bold")
gz.set_xticks([0, 1]); gz.set_xticklabels([m[1] for m in MOL], fontsize=7.5)
gz.set_yticks([0, -100, -200, -300, -400])
gz.set_ylabel("ZPE − harmonic ZPE (cm$^{-1}$)")
gz.grid(True, axis="y", color=GRID, lw=0.5); gz.set_axisbelow(True)
gz.set_title("monomer ZPE (cm$^{-1}$)", fontsize=7.5, fontweight="bold", loc="left", pad=3)
letter(gz, "d", x=-0.50, y=1.02)

# ---- dimer D0 ----
gd.set_xlim(*XL); gd.set_ylim(0, 6.0)
for x, (key, lab, _, _) in enumerate(MOL):
    overlay(gd, "dcm_dimer" if key == "dcm" else "aco_dimer", x, 1.0, 0.078, alpha=0.6)
for x, (key, lab, _, _) in enumerate(MOL):
    ref_seg(gd, x, REF[key]["De_kcal"], "-", hw=HW); ref_seg(gd, x, REF[key]["D0_harm_kcal"], (0, (1, 1.2)), hw=HW)
    for j, (v, e) in enumerate(dim20[key]):
        gd.errorbar(x - 0.11 + (j - 0.5) * 0.09, v, yerr=e, fmt="o", ms=4.0, mfc="white", mec=NEW, mew=0.9, ecolor=NEW, elinewidth=0.8, capsize=1.3, zorder=6)
    for j, (v, e) in enumerate(dim1m[key]):
        gd.errorbar(x + 0.12 + (j - (len(dim1m[key]) - 1) / 2) * 0.07, v, yerr=e, fmt="o", ms=4.0, mfc=NEW, mec="white", mew=0.4, ecolor=NEW, elinewidth=0.8, capsize=1.3, zorder=6)
    m1 = np.array([v for v, _ in dim1m[key]])
    s1 = m1.std(ddof=1) / np.sqrt(len(m1)) if len(m1) > 1 else dim1m[key][0][1]
    print(key, "D0 1e6 mean", m1.mean(), "+-", s1)
lo = np.mean([v for v, _ in dim20["acetone"]]); hi = np.mean([v for v, _ in dim1m["acetone"]])
gd.text(1.0, hi + 0.22, f"{hi:.2f} (10$^6$ walkers)", color=NEW, fontsize=7.5, ha="center", va="bottom")
gd.text(1.0, lo - 0.25, f"{lo:.1f} (2×10$^4$)", color=NEW, fontsize=7.5, ha="center", va="top")
gd.text(0.25, 2.80, f"{dim1m['dcm'][0][0]:.2f} (10$^6$)", color=NEW, fontsize=7.5, ha="center", va="top")
gd.text(1 + HW + 0.05, REF["acetone"]["De_kcal"], "$D_e$", fontsize=7.5, ha="left", va="center")
gd.text(1 + HW + 0.05, REF["acetone"]["D0_harm_kcal"], "harm.\n$D_0$", fontsize=7.5, ha="left", va="center", linespacing=1.0)
gd.set_xticks([0, 1]); gd.set_xticklabels([m[1] for m in MOL], fontsize=7.5)
gd.set_ylabel("$D_0$ (kcal mol$^{-1}$)")
gd.grid(True, axis="y", color=GRID, lw=0.5); gd.set_axisbelow(True)
gd.set_title("dimer $D_0$ (kcal mol$^{-1}$)", fontsize=7.5, fontweight="bold", loc="left", pad=3)

# ---- save ----------------------------------------------------------------------------------------
def overlaps(fig):
    import matplotlib.text
    fig.canvas.draw(); r = fig.canvas.get_renderer(); items = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        bb = t.get_window_extent(r)
        if bb.width < 2: continue
        items.append((t.get_text().replace("\n", " "), bb))
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5: out.append((items[i][0], items[j][0]))
    return out

ov = overlaps(fig)
print("text-overlap pairs:", ov if ov else "none")
os.makedirs(REPO / "out", exist_ok=True)
fig.savefig(REPO / "out/fig03_dmc.pdf")
print(st)

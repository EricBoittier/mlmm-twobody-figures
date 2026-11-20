"""Main-text Fig. 3 (fig:dmc): holes in the ML pair potential of DCM and their repair (DMC work), out/fig03_dmc.pdf.
Source: <manuscript>/figdata/dmc/make_fig_dmc_holes_v2.py (manuscript commit 8471148; the committed figures/main/fig03_dmc.pdf is
byte-identical to that script's fig_dmc_holes_v2.pdf). Only the input paths (now data/), the output (out/), the palette import
(figstyle.ROLE, same hex values as before) and the dropped PNG/PROOF/numbers_used.json side outputs differ.
Data (provenance: extract/fig03_figS_fq_embedded/build_figdata.py):
  data/figdata/dmc_holes/transfer_path.json          H2-elimination path scan, RI-MP2 / PET student / repaired model (panel b)
  data/figdata/dmc_holes/preds_holetest_{pet,repaired}.npz   held-out walker energies E, E_ref (RI-MP2), group, name (panels a, c)
  data/figdata/dmc_holes/s9_dmc_zpe_dcm.json         DCM monomer DMC ZPE of the old models and references (panel d, left)
  data/figdata/dmc_holes/repaired_mono_zpe_runs.json repaired-model monomer ZPE runs (5k walkers x 3 seeds, 20k walkers)
  data/figdata/dmc_holes/dmc_conv_table_19Nov.csv    dimer D0 table (panel d, right; incl. the DCM 1e6-walker D0 = 3.10 kcal/mol)
  data/renders/dmc_holes/*.png, render_info.json     POV-Ray renders (raster, not regenerated here; extract/fig03_figS_fq_embedded/render_gallery.py)
"""
import csv, json, sys, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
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
OLD, NEW, PLUM = ROLE["mlmm"], ROLE["cgenff"], ROLE["acetone"]   # old (PET student) = caramel, repaired = teal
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
fig = plt.figure(figsize=(7.1, 6.8))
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
    ga.text(x0 + 0.02, ytop, title, fontsize=7.5, fontweight="bold", va="top", ha="left")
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
        ga.text(x0 + 0.05, ty - j * 0.108, l_, fontsize=7, color=c_, ha="left", va="top")
        ga.text(xr, ty - j * 0.108, v_, fontsize=7, color=c_, ha="right", va="top")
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
gb.text(1.28, 92, "RI-MP2", color=INK, fontsize=7.5, ha="center", va="center", fontweight="bold")
gb.text(1.28, 78, "repaired model", color=NEW, fontsize=7.5, ha="center", va="center", fontweight="bold")
gb.text(1.52, -15, "PET student (before repair)", color=OLD, fontsize=7.5, ha="center", va="center", fontweight="bold")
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
hnd = [Line2D([], [], marker="o", ls="", mfc="white", mec=OLD, mew=0.9, ms=4, label="PET student"),
       Line2D([], [], marker="o", ls="", mfc=NEW, mec=NEW, ms=4, label="repaired"),
       Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2, ms=3.5, label="monomer"), Line2D([], [], marker="s", ls="", mfc=INK2, mec=INK2, ms=3.3, label="dimer")]
gc.legend(handles=hnd, loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.3, bbox_to_anchor=(1.0, 1.0))
letter(gc, "c", x=-0.2, y=1.0)
gc.set_title("held-out DMC walkers from the old-model runs (DCM)", fontsize=7.5, loc="left", pad=3, color=INK)

# ============================================ (d) ZPE and D0 =======================================
sd = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.75, 0.95], wspace=0.60)
gz, gd = fig.add_subplot(sd[0]), fig.add_subplot(sd[1])
s9 = json.load(open(D / "s9_dmc_zpe_dcm.json")); dz = s9["zpe"]["dcm"]
cats = [("pet", "PET"), ("transfer", "MP2-\ntransfer"), ("scratch", "MP2-\nscratch")]
for xi, (key, lab) in enumerate(cats):
    runs = [r for r in dz["models"][key]["runs"] if "_dt5_" in r["tag"]]
    for j, r in enumerate(runs):
        x = xi + (j - (len(runs) - 1) / 2) * 0.16
        clean = r["clean"]
        gz.errorbar(x, r["zpe"], yerr=r["se"], fmt="o", ms=4.0, mfc=(OLD if clean else "white"), mec=OLD, mew=0.9, ecolor=OLD, elinewidth=0.8, capsize=1.5, zorder=5)
RR = json.load(open(D / "repaired_mono_zpe_runs.json"))
reps = [(r["zpe_cm"], r["zpe_block_se_cm"]) for k, r in sorted(RR.items()) if k.startswith("mono/") and "_dt5_s" in k]
for j, (z, e) in enumerate(reps):
    gz.errorbar(3 + (j - 1) * 0.16, z, yerr=e, fmt="o", ms=4.0, mfc=NEW, mec=NEW, ecolor=NEW, elinewidth=0.8, capsize=1.5, zorder=5)
r20 = RR["mono_w/hole_transfer_o1c150_lr5e-4_w20k_dt5_s0"]
gz.errorbar(3.0, r20["zpe_cm"], yerr=r20["zpe_block_se_cm"], fmt="D", ms=4.2, mfc="white", mec=NEW, mew=1.0, ecolor=NEW, capsize=1.5, elinewidth=0.8, zorder=6, ls="")
refs = [(dz["mp2_lit"]["def2-TZVPP"]["zpe_harm_cm"], "MP2 harmonic", (0, (1, 1.5))),
        (dz["zpe_empirical_cm"], "empirical anharmonic", (0, (4, 2))),
        (dz["exp_half_sum_nu_cm"], "expt. ½ $\\Sigma\\nu$", "-")]
for v, lab, ls in refs:
    gz.axhline(v, color=INK, lw=0.7, ls=ls, zorder=2)
for v, t_ in ((refs[0][0], "harm."), (refs[1][0], "emp."), (refs[2][0], "expt.")):
    gz.text(3.62, v, f"{t_} {v:.0f}", fontsize=7, ha="left", va="center", color=INK)
gz.set_xlim(-0.5, 3.6); gz.set_ylim(4900, 6760)
gz.set_xticks([0, 1, 2, 3]); gz.set_xticklabels([c[1] for c in cats] + ["repaired"], fontsize=7)
gz.set_ylabel("DCM monomer ZPE, DMC (cm$^{-1}$)")
gz.grid(True, axis="y", color=GRID, lw=0.5); gz.set_axisbelow(True)
gz.text(-0.20, 5600, "run with holes", color=OLD, fontsize=7, ha="left", va="center")
gz.plot([-0.34], [5600], "o", ms=4, mfc="white", mec=OLD, mew=0.9, clip_on=False)
gz.text(-0.20, 5440, "hole-free run", color=OLD, fontsize=7, ha="left", va="center")
gz.plot([-0.34], [5440], "o", ms=4, mfc=OLD, mec=OLD, mew=0.9, clip_on=False)
letter(gz, "d", x=-0.36, y=1.0)

# D0 panel
rows = list(csv.DictReader(open(D / "dmc_conv_table_19Nov.csv")))
def d0(mol, N, warm=None):
    out = [(float(r["D0"]), float(r["D0_se"])) for r in rows if r["mol"] == mol and r["system"] == "dimer" and int(float(r["N"])) == N
           and float(r["dt"]) == 5.0 and "refined" in r["run"] and (warm is None or (r["warm"] == "True") == warm)]
    return out
dcm20 = [(float(r["D0"]), float(r["D0_se"])) for r in rows if r["mol"] == "dcm" and r["system"] == "dimer" and int(float(r["N"])) == 20000 and float(r["dt"]) == 5.0]
aco20 = d0("aco", 20000, warm=False); aco1m = d0("aco", 1000000)
dcm1m = [(float(r["D0"]), float(r["D0_se"])) for r in rows if r["mol"] == "dcm" and r["system"] == "dimer" and int(float(r["N"])) == 1000000 and float(r["dt"]) == 5.0]
print("dcm1m", dcm1m)
col = [("DCM", 0, dcm20, 3.09, 3.5621), ("DCM", 1, dcm1m, 3.09, 3.5621), ("acetone", 2, aco20, 4.40, 5.6435), ("acetone", 3, aco1m, 4.40, 5.6435)]
for nm_, x, vals, harm, de in col:
    for j, (v, e) in enumerate(vals):
        gd.errorbar(x + (j - (len(vals) - 1) / 2) * 0.17, v, yerr=e, fmt="o", ms=4.0, mfc=NEW, mec=NEW, ecolor=NEW, elinewidth=0.8, capsize=1.5, zorder=5)
    gd.plot([x - 0.3, x + 0.3], [harm, harm], color=INK, lw=0.9, ls=(0, (1, 1.2)), zorder=3)
    gd.plot([x - 0.3, x + 0.3], [de, de], color=INK, lw=0.9, zorder=3)
gd.set_xlim(-0.55, 3.55)
gd.set_xticks([0, 1, 2, 3]); gd.set_xticklabels(["DCM\n2e4", "DCM\n1e6", "ace\n2e4", "ace\n1e6"], fontsize=5.6)
gd.set_ylabel("dimer $D_0$ (kcal mol$^{-1}$)")
gd.grid(True, axis="y", color=GRID, lw=0.5); gd.set_axisbelow(True)
gd.legend(handles=[Line2D([], [], color=INK, lw=0.9, label="$D_e$ (model)"), Line2D([], [], color=INK, lw=0.9, ls=(0, (1, 1.2)), label="harmonic $D_0$")],
          loc="upper left", frameon=False, handlelength=1.5, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25, bbox_to_anchor=(0.03, 1.03))
gd.text(0.02, 0.02, "old DCM\nmodels: no\nvalid $D_0$", color=OLD, fontsize=7, ha="left", va="bottom", linespacing=1.15, transform=gd.transAxes)
gd.set_ylim(0, 7.3)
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

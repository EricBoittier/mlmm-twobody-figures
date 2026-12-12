"""Fig. 5 (liquid DCM) and Fig. 6 (liquid acetone), v1: final RI-MP2 ML/MM models.  Run via make_fig05_dcm_v1.py or make_fig06_acetone_v1.py.
(a) NpT density vs time (upper: ML/MM run length; lower: full 10 ns OpenMM CGenFF traces, stock and CHARMM force switch, alongside the CHARMM trace) (replicas thin, mean, +-1 SD and +-SE bands, hatched discarded equilibration) vs CGenFF and experiment
(b) intermolecular RDFs vs RMC (DCM) / EPSR (acetone) fits, labels = first-maximum position and height
(c) B2(T): ML/MM, with the untruncated LJ tail (dotted), CGenFF, experiment.  The lambda_eps-scaled series of the final models are NOT drawn (refit running).
(d) periodic box of the final-model NpT run (POV-Ray render, scale bar).
Reads ONLY data/figdata/v1_fig05/ (DCM) and v1_fig06/ (acetone), cut by extract/v1/fig05_06_build_figdata.py (+ compute/povray/render_fig05_06_boxes.py);
glyph pictograms from data/glyphs.  Output: out/fig05_dcm_v1.pdf, out/fig06_acetone_v1.pdf."""
import csv, json, os, re, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette, repeats_band, equil_span, repeats_legend_handles, role_mk
import figstyle as _fst
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.6, 'ytick.labelsize': 6.6, 'legend.fontsize': 6.8,
                     'lines.linewidth': 0.8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
_fst.apply_scientific()
ML, MM, LAM, K = ROLE['mlmm'], ROLE['cgenff'], ROLE['lam'], ROLE['ref']
OM, CH, FS = ROLE['cgenff'], ROLE['q_ft3'], ROLE['lam']   # panel (a): OpenMM (primary) = CGenFF teal, CHARMM = plum, OpenMM + CHARMM force switch = amber
OUT = str(REPO / 'out') + '/'; os.makedirs(OUT, exist_ok=True)
FS_BLK = 6.8
# greyscale: every series keeps its colour and line style and also carries a marker shape (ML/MM filled circle, CGenFF open square, force switch open triangle, CHARMM filled diamond)
MK = lambda role, every=0.22, phase=0.0, ms=2.4: role_mk(role, every, phase, ms)


def mark(ax, x, y, role, color, every=0.3, phase=0.1, ms=3.4, n=None):
    """Markers alone, above the noisy density traces of panel (a): about 1/every of them, evenly spaced in x (the traces are too noisy for
    spacing along the path); all shapes get a dark rim."""
    x = np.asarray(x); k = n or max(2, int(round(1 / every))); xs = x[0] + (x[-1] - x[0]) * (phase + np.arange(k)) / k
    idx = sorted(set(int(np.argmin(np.abs(x - v))) for v in xs)); kw = role_mk(role, None, ms=ms)
    kw.update(mec='0.1', mew=0.6)   # dark rim: the pale force-switch trace would otherwise lose its marker in grey
    ax.plot(x[idx], np.asarray(y)[idx], color=color, ls='none', zorder=9, **kw)


def load(fd, name):
    return list(csv.DictReader(l for l in open(fd / name) if not l.startswith('#')))


def col(R, k, sel=lambda r: True):
    return np.array([float(r[k]) if r[k] != '' else np.nan for r in R if sel(r)])


def smooth_full(y, w):
    y = np.asarray(y, float); n = len(y); h = w // 2; c = np.concatenate([[0.0], np.cumsum(y)]); out = np.empty(n)
    for i in range(n):
        k = min(h, i, n - 1 - i); out[i] = (c[i + k + 1] - c[i - k]) / (2 * k + 1)
    return out


def grid(ax): ax.grid(True, alpha=0.2, lw=0.4)
def tag(ax, s): ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight='bold', ha='right', va='bottom')


def block(ax, x, y, lines, ha='left', va='top', coords='data', fs=FS_BLK, lh=1.25, box=False, in_layout=True):
    n = len(lines); step = fs * lh; y0 = {'top': 0.0, 'center': (n - 1) * step / 2, 'bottom': (n - 1) * step}[va]
    bb = dict(fc='white', ec='none', alpha=0.92, pad=0.2) if box else None
    xyc = ax.transAxes if coords == 'axes' else 'data'
    return [ax.annotate(re.sub(r'(?<![0-9A-Za-z])-(?=[0-9])', '−', t), (x, y), xycoords=xyc, xytext=(0, y0 - i * step), textcoords='offset points',
                        ha=ha, va='center', fontsize=fs, color=c, bbox=bb, zorder=6, annotation_clip=False, in_layout=in_layout) for i, (t, c) in enumerate(lines)]


CFG = {
    'dcm': dict(fd=REPO / 'data/figdata/v1_fig05', name='fig05_dcm_v1', box='dcm439_box', ylim=None, ylo=1.05, yhi=0.03,
                pairs=[('g_CC', 'C–C', 0.0, 'rmc_g_CC'), ('g_ClCl', 'Cl–Cl', 2.4, 'rmc_g_ClCl'), ('g_HCl', 'H–Cl', 4.8, 'rmc_g_HCl')],
                glyph={'g_CC': 'dcm_gCC.png', 'g_ClCl': 'dcm_gClCl.png', 'g_HCl': 'dcm_gHCl.png'}, xlim=(2, 12), ref='RMC fit (Pusztai 2010)', refshort='RMC'),
    'aco': dict(fd=REPO / 'data/figdata/v1_fig06', name='fig06_acetone_v1', box='aco379_box', ylim=None, ylo=0.64, yhi=0.03,
                pairs=[('CC', 'C(O)–C(O)', 0.0, 'epsr_CC'), ('OH', 'O–H(methyl)', 2.4, 'epsr_OH'), ('OO', 'O–O', 4.8, 'epsr_OO')],
                glyph={'CC': 'aco_COCO.png', 'OH': 'aco_OHmethyl.png', 'OO': 'aco_OO.png'}, xlim=(1.5, 12), ref='EPSR fit (McLain 2006)', refshort='EPSR'),
}


def panel_a(ax, c, ax2, axt):
    """ax: density vs time over the ML/MM run length (ML/MM replicas, OpenMM stock CGenFF, CHARMM CGenFF, OpenMM force switch); ax2: the full 10 ns OpenMM traces with
    the CHARMM trace, zoomed to the CGenFF band; axt: text column with the mean +- SE labels (no text on data)."""
    fd = c['fd']; meta = {r['key']: float(r['value']) for r in load(fd, 'density_meta.csv')}; exp = meta['exp_g_cm3']; disc = meta['discard_ps']
    R = load(fd, 'density_ml.csv'); reps = sorted(set(r['replica'] for r in R)); ser = []; means = []
    for rep in reps:
        sel = lambda r, rep=rep: r['replica'] == rep
        t = col(R, 't_ps', sel); y = col(R, 'rho_g_cm3', sel); o = np.argsort(t); t, y = t[o], y[o]
        ser.append((t, smooth_full(y, max(3, int(round(0.025 * t[-1])) | 1)))); means.append(y[t > disc].mean())
    tmax = min(t[-1] for t, _ in ser)
    rb = repeats_band(ax, ser, ML, label=None, smooth=1)
    mark(ax, rb['grid'], rb['mean'], 'mlmm', ML, 0.2, 0.08)
    equil_span(ax, 0, disc)
    G = load(fd, 'density_cgenff.csv'); t = col(G, 't_ps'); y = col(G, 'rho_g_cm3'); sy = smooth_full(y, 15)   # CHARMM, one replica
    om_meta = {r['key']: r['value'] for r in load(fd, 'density_openmm_meta.csv')}; odisc = float(om_meta['discard_ps'])

    def traces(fn):
        Rr = load(fd, fn); out = []
        for rep in sorted(set(r['replica'] for r in Rr)):
            sel = lambda r, rep=rep: r['replica'] == rep
            tt = col(Rr, 't_ps', sel); yy = col(Rr, 'rho_g_cm3', sel); oo = np.argsort(tt); out.append((tt[oo], yy[oo]))
        return out
    oser = traces('density_cgenff_openmm.csv'); fser = traces('density_cgenff_openmm_fswitch.csv') if (fd / 'density_cgenff_openmm_fswitch.csv').exists() else []
    wmain = max(3, int(round(0.025 * tmax)) | 1)
    ax.plot(t, sy, color=CH, ls='--', lw=0.8, zorder=4); mark(ax, t, sy, 'charmm', CH, 0.3, 0.2)
    for i, (to, yo) in enumerate(oser):
        k = to <= tmax; ax.plot(to[k], smooth_full(yo, wmain)[k], color=OM, ls='-', lw=0.7, alpha=0.85, zorder=3)
        if i == 0: mark(ax, to[k], smooth_full(yo, wmain)[k], 'cgenff', OM, 0.3, 0.05)
    for i, (tf, yf) in enumerate(fser):
        k = tf <= tmax; ax.plot(tf[k], smooth_full(yf, wmain)[k], color=FS, ls=(0, (4, 1, 1, 1)), lw=0.7, alpha=0.9, zorder=2)
        if i == 0: mark(ax, tf[k], smooth_full(yf, wmain)[k], 'lam', FS, 0.3, 0.15)
    ax.axhline(exp, color=K, lw=0.8)
    d = lambda v: 100 * (v - exp) / exp
    m = np.mean(means); se = np.std(means, ddof=1) / np.sqrt(len(means))
    if 'label_mlmm_rho' in meta: m, se = meta['label_mlmm_rho'], meta['label_mlmm_rho_se']   # table value (values_v1.tex: segment means corrected to zero kinetic-temperature difference; traces are uncorrected)
    mc = y.mean(); sc = np.std([b.mean() for b in np.array_split(y, 5)], ddof=1) / np.sqrt(5)
    omeans = [yo[to > odisc].mean() for to, yo in oser]; mo = np.mean(omeans); so = np.std(omeans, ddof=1) / np.sqrt(len(omeans))
    fmeans = [yf[tf > odisc].mean() for tf, yf in fser]
    ax.axhspan(mc - sc, mc + sc, xmin=0, xmax=min(1, t[-1] / tmax), color=CH, alpha=0.2, lw=0)
    lo = min(np.nanmin(sy), min(s.min() for _, s in ser), *[np.nanmin(smooth_full(yy, wmain)[tt <= tmax]) for tt, yy in oser + fser])
    ax.set_xlim(0, tmax); ax.set_ylim(lo - 0.025, max(exp, max(s.max() for _, s in ser)) + 0.02)
    ax.set_xlabel('t (ps)'); ax.set_ylabel(r'$\rho$ (g cm$^{-3}$)'); grid(ax)
    # strip: full OpenMM length, zoomed to the CGenFF band (ML/MM and experiment are in the upper axes)
    tend = max(to[-1] for to, _ in oser); w2 = max(3, int(round(0.0125 * tend)) | 1)
    equil_span(ax2, 0, odisc)
    ax2.plot(t, sy, color=CH, ls='--', lw=0.8, zorder=2); mark(ax2, t, sy, 'charmm', CH, phase=0.5, n=1)
    for i, (tf, yf) in enumerate(fser):
        ax2.plot(tf, smooth_full(yf, w2), color=FS, ls=(0, (4, 1, 1, 1)), lw=0.7, alpha=0.95)
        if i == 0: mark(ax2, tf, smooth_full(yf, w2), 'lam', FS, 0.3, 0.2)
    for i, (to, yo) in enumerate(oser):
        ax2.plot(to, smooth_full(yo, w2), color=OM, ls='-', lw=0.7, alpha=0.95, zorder=3)
        if i == 0: mark(ax2, to, smooth_full(yo, w2), 'cgenff', OM, 0.3, 0.1)
    vals = np.concatenate([smooth_full(yy, w2) for _, yy in oser + fser] + [sy]); ax2.set_xlim(0, tend); pad = 0.12 * (np.percentile(vals, 99.5) - np.percentile(vals, 0.5))
    ax2.set_ylim(np.percentile(vals, 0.5) - pad, np.percentile(vals, 99.5) + pad)
    ax2.set_xlabel('t (ps)'); ax2.set_ylabel(r'$\rho$ (g cm$^{-3}$)'); grid(ax2)
    # text column
    # the marker of each trace precedes its name (greyscale: the labels are tied to the traces by shape, not only by colour)
    axt.set_axis_off(); ent = [('\u25cf ML/MM', ML, m, se, meta.get('label_mlmm_dev')), ('\u25a1 CGenFF OpenMM', OM, mo, so, None)]
    if fser: ent.append(('\u25b3 OpenMM force sw.', FS, np.mean(fmeans), np.std(fmeans, ddof=1) / np.sqrt(len(fmeans)), None))
    ent.append(('\u25c6 CGenFF CHARMM', CH, mc, sc, None))
    y0 = 0.97
    for nm, cl, v, e, dv in ent:
        axt.text(0.0, y0, nm, color=cl, fontsize=6.3, va='top', transform=axt.transAxes); axt.text(0.0, y0 - 0.085, f'{v:.4f} $\\pm$ {e:.4f} ({(d(v) if dv is None else dv):+.1f}%)', color=cl, fontsize=6.0, va='top', transform=axt.transAxes); y0 -= 0.2
    axt.text(0.0, y0, f'expt {exp:.4f}', color=K, fontsize=6.3, va='top', transform=axt.transAxes)
    print('density', c['name'], 'ML/MM', round(m, 4), round(se, 4), 'CHARMM', round(mc, 4), round(sc, 4), 'OpenMM', np.round(omeans, 4), round(mo, 4), round(so, 4), 'fsw', np.round(fmeans, 4), 'expt', exp)


def panel_b(ax, c, kind):
    fd = c['fd']; R = load(fd, 'rdf.csv'); P = load(fd, 'peaks.csv'); REF = load(fd, 'rdf_ref.csv')
    # CGenFF curves, maxima and labels are the OpenMM stock runs (rdf_openmm.csv / peaks_openmm.csv; the old CHARMM curves stay in rdf.csv / peaks.csv)
    R = [r for r in R if not r['model'].startswith('cgenff')] + [dict(r, model=r['model'].replace('openmm', 'cgenff')) for r in load(fd, 'rdf_openmm.csv')]
    P = [r for r in P if not r['series'].startswith('cgenff')] + [dict(r, series=r['series'].replace('openmm', 'cgenff')) for r in load(fd, 'peaks_openmm.csv')]
    pk = {(r['series'], r['pair']): (float(r['r1_A']) if r['r1_A'] != '' else None, float(r['g1']) if r['g1'] != '' else None) for r in P}
    for k, nm, o, rk in c['pairs']:
        for mdl, cl, ls, lw, mk in (('mlmm_nvt', ML, '-', 0.7, MK('mlmm', 0.16, 0.02, 2.0)), ('cgenff_nvt', MM, '-', 0.7, MK('cgenff', 0.16, 0.10, 2.0))):
            sel = lambda x, mdl=mdl: x['model'] == mdl; r = col(R, 'r_A', sel); y = col(R, k, sel); e = col(R, 'se_' + k.replace('g_', ''), sel)
            ax.plot(r, y + o, color=cl, ls=ls, lw=lw, **mk); ax.fill_between(r, y + o - e, y + o + e, color=cl, alpha=0.25, lw=0)
            if kind != 'dcm':
                p = pk[(mdl, k)]; ax.plot([p[0]], [p[1] + o], 'v', color=cl, ms=2.5, mew=0)
        if kind == 'dcm':
            for mdl, cl in (('mlmm_npt', ML), ('cgenff_npt', MM)):
                sel = lambda x, mdl=mdl: x['model'] == mdl; ax.plot(col(R, 'r_A', sel), col(R, k, sel) + o, color=cl, ls=(0, (1, 1.2)), lw=0.6, alpha=0.85, zorder=1)
                p = pk[(mdl, k)]; ax.plot([p[0]], [p[1] + o], 'v', color=cl, ms=2.5, mew=0, zorder=6)   # DCM labels/markers: NpT (as the text)
        ax.axhline(1 + o, color='0.7', lw=0.4)
        rr = np.array([float(x['r_A']) for x in REF if x['series'] == rk]); gg = np.array([float(x['g']) for x in REF if x['series'] == rk])
        ax.plot(rr, gg + o, color=K, ls=(0, (1.5, 1.5)), lw=0.9, zorder=5)
        rp = pk[(('rmc' if kind == 'dcm' else 'epsr'), k)]
        if rp[0] is not None: ax.plot([rp[0]], [rp[1] + o], 'v', color=K, ms=2.5, mew=0, zorder=6)
        if kind == 'dcm':
            pass
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    for k, nm, o, rk in c['pairs']:
        fn = REPO / 'data/glyphs' / c['glyph'][k]
        if fn.is_file():
            im = mpimg.imread(fn); ab = AnnotationBbox(OffsetImage(im, zoom=20.0 / im.shape[1], interpolation='lanczos'), (10.6, o + 1.78), xycoords='data',
                                                       box_alignment=(0.5, 0.5), frameon=False, pad=0.0, zorder=7); ax.add_artist(ab)
    ax.set_xlim(*c['xlim']); ax.set_ylim(-0.1, 4.8 + 3.4 if kind == 'aco' else 7.6); ax.set_xlabel('r (Å)'); ax.set_ylabel('g(r) + offset'); grid(ax)
    for k, nm, o, rk in c['pairs']:
        ens = 'npt' if kind == 'dcm' else 'nvt'; pm = pk[('mlmm_' + ens, k)]; pc = pk[('cgenff_' + ens, k)]; rp = pk[(('rmc' if kind == 'dcm' else 'epsr'), k)]
        refl = (f"{c['refshort']} {rp[0]:.2f} \u00c5, {rp[1]:.2f}" if rp[0] is not None else f"{c['refshort']} shoulder only")
        block(ax, 12.2, o + 1.0, [(nm, '0.1'), (f'ML/MM {pm[0]:.2f} Å, {pm[1]:.2f}', ML), (f'CGenFF {pc[0]:.2f} Å, {pc[1]:.2f}', MM), (refl, K)], va='center', fs=6.0, lh=1.42)
    print('rdf peaks', {k: v for k, v in pk.items()})


def panel_c(ax, c, kind):
    fd = c['fd']; R = load(fd, 'b2.csv'); st = [('mlmm', ML, '-', 'ML/MM'), ('mlmm_untrunc', ML, ':', 'ML/MM + LJ tail'), ('cgenff', MM, '--', 'CGenFF')]
    ylo, yhi = np.inf, -np.inf; vals = {}
    for s, cl, ls, lab in st:
        sel = lambda r, s=s: r['series'] == s; T = col(R, 'T_K', sel); y = col(R, 'B2_cm3mol', sel); e = col(R, 'B2_se', sel); o = np.argsort(T)
        ax.plot(T[o], y[o], color=cl, ls=ls, **({} if s == 'mlmm_untrunc' else MK(s, 0.2, 0.05 if s == 'mlmm' else 0.12))); ax.fill_between(T[o], (y - e)[o], (y + e)[o], color=cl, alpha=0.25, lw=0)
        ylo, yhi = min(ylo, np.nanmin(y - e)), max(yhi, np.nanmax(y + e)); vals[s] = y[T == 300][0]
    ex = [('exp_NagahamaHirata1970_corr', '-')] if kind == 'dcm' else [('exp_LemmonSpan2006_EOS', '-'), ('exp_NagahamaHirata1970_corr', (0, (4, 1.5)))]
    for s, ls in ex:
        sel = lambda r, s=s: r['series'] == s; T = col(R, 'T_K', sel); y = col(R, 'B2_cm3mol', sel); o = np.argsort(T)
        ax.plot(T[o], y[o], color=K, lw=0.8, ls=ls); ylo, yhi = min(ylo, np.nanmin(y)), max(yhi, np.nanmax(y)); vals[s] = y[T == 300][0]
    ax.axvline(300, color='0.6', lw=0.4, ls=':'); span = yhi - ylo
    ax.set_xlim(250, 500); ax.set_ylim(ylo - 0.03 * span, yhi + 0.05 * span); ax.set_xlabel('T (K)'); ax.set_ylabel(r'$B_2$ (cm$^3$ mol$^{-1}$)'); grid(ax)
    print('B2(300 K)', {k: round(v, 1) for k, v in vals.items()})


def render_panel(ax, fd, name):
    im = mpimg.imread(fd / (name + '.png')); ax.imshow(im); ax.set_axis_off()
    L = json.load(open(fd / (name + '.json')))['box_length_A']
    opaque = (im[..., 3] > 0.5) if im.shape[2] == 4 else (im[..., :3].min(2) < 0.95)
    xs = np.where(opaque.any(0))[0]; ys = np.where(opaque.any(1))[0]
    pxA = (xs[-1] - xs[0]) / (L * (np.cos(np.radians(10)) + np.sin(np.radians(10)))); h, w = im.shape[:2]; bar = 10 * pxA
    y0 = float(ys[-1]) + 0.028 * h
    if y0 > h * 0.955: y0 = float(ys[0]) - 0.035 * h
    ax.set_ylim(max(float(ys[-1]), y0) + 0.045 * h, min(float(ys[0]), y0) - 0.045 * h); ax.set_xlim(float(xs[0]) - 0.02 * w, float(xs[-1]) + 0.02 * w)
    x0 = float(xs[0]); ax.plot([x0, x0 + bar], [y0, y0], color='k', lw=1.6, solid_capstyle='butt', zorder=5)
    ax.text(x0 + bar + 0.012 * w, y0, '10 Å', ha='left', va='center', fontsize=FS_BLK, color='k', zorder=5)


def hide_offview_ticklabels(f):
    for ax in f.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval()); tol = 1e-9 * max(abs(hi - lo), 1e-12)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if tk.get_loc() is None or not (lo - tol <= tk.get_loc() <= hi + tol):
                    tk.label1.set_visible(False); tk.label2.set_visible(False)


def build(kind):
    c = CFG[kind]; fd = c['fd']
    f = plt.figure(figsize=(7, 4.5), constrained_layout=True); f.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01, hspace=0.02)
    g = GridSpec(2, 1, figure=f, height_ratios=[1.2, 0.95]); top = g[0].subgridspec(1, 2, width_ratios=[1.35, 1]); bot = g[1].subgridspec(1, 3, width_ratios=[1.15, 1.05, 0.95])
    inner = top[0, 0].subgridspec(2, 2, height_ratios=[2.1, 1.0], width_ratios=[1.0, 0.36], hspace=0.08, wspace=0.03)
    a = f.add_subplot(inner[0, 0]); a2 = f.add_subplot(inner[1, 0]); at = f.add_subplot(inner[:, 1]); b = f.add_subplot(top[0, 1]); cc = f.add_subplot(bot[0, 0]); d = f.add_subplot(bot[0, 1]); lg = f.add_subplot(bot[0, 2])
    panel_a(a, c, a2, at); panel_b(b, c, kind); panel_c(cc, c, kind); render_panel(d, fd, c['box']); d.set_anchor('W')
    for ax, s in zip((a, b, cc, d), 'abcd'): tag(ax, '(' + s + ')')
    refl = {'dcm': 'RMC fit (Pusztai 2010)', 'aco': 'EPSR fit (McLain 2006)'}[kind]
    hm = lambda role: MK(role, None, ms=3.0)
    hh = [Line2D([], [], color=ML, lw=1.4, **hm('mlmm')), Line2D([], [], color=OM, lw=1.2, ls='-', **hm('cgenff')), Line2D([], [], color=MM, lw=0.9, ls='--', **hm('cgenff')), Line2D([], [], color=CH, lw=0.9, ls='--', **hm('charmm')), Line2D([], [], color=FS, lw=0.9, ls=(0, (4, 1, 1, 1)), mec='0.1', **hm('lam')), Line2D([], [], color=K, lw=0.9),
          Line2D([], [], color=K, lw=0.9, ls=(0, (1.5, 1.5))), Line2D([], [], color=ML, lw=0.9, ls=':')]
    ll = ['ML/MM', 'CGenFF (OpenMM)', r'CGenFF, $B_2$ (c)', 'CHARMM (a)', 'OpenMM force switch (a)', 'experiment', refl.replace(' (', '\n('), 'ML/MM + LJ tail']
    if kind == 'dcm': hh.append(Line2D([], [], color='0.45', lw=0.9, ls=(0, (1, 1.2)))); ll.append('NpT (b)')
    if kind == 'aco': hh.insert(7, Line2D([], [], color=K, lw=0.8, ls=(0, (4, 1.5)))); ll.insert(7, 'Nagahama–Hirata')
    rh, rl = repeats_legend_handles(ROLE['ink2']); hh += rh; ll += ['replica', 'replica mean', r'$\pm$1 SD', r'$\pm$SE of mean', 'equilibration']
    if len(ll) % 2: hh.append(Patch(fc='none', ec='none', lw=0)); ll.append('')
    lg.set_axis_off()
    leg = lg.legend(hh, ll, loc='center', ncol=2, frameon=False, handlelength=2.6, columnspacing=0.8, handletextpad=0.5, labelspacing=0.55, borderaxespad=0.0, fontsize=7.0)
    for hd, tx in zip(leg.legend_handles, leg.get_texts()):
        try: cl = hd.get_color() if hasattr(hd, 'get_color') else hd.get_facecolor()
        except Exception: cl = K
        if hasattr(hd, 'get_hatch') and hd.get_hatch(): cl = '0.4'
        if not isinstance(cl, str): cl = tuple(cl[:3]) if len(cl) else K
        tx.set_color(cl)
    return f


def main(kind):
    f = build(kind); name = CFG[kind]['name']
    f.canvas.draw(); hide_offview_ticklabels(f); ov = find_overlapping_text(f); print(name, 'overlaps:', ov)
    f.savefig(OUT + name + '.pdf'); plt.close(f); return ov


if __name__ == '__main__':
    main('dcm')

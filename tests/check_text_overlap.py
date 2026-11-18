#!/usr/bin/env python
"""Hard no-text-overlap check for the manuscript figures.

For every figure written to out/*.pdf by the figure scripts, the figure is drawn (the savefig call is intercepted, the PDF is still
written as usual) and the window extent of every visible Text artist (titles, axis labels, tick labels that are actually shown,
tick-label groups, annotations, legend entries), of every legend frame, and of every embedded pictogram (AnnotationBbox / OffsetImage)
is collected.  Rules
  ERROR    two text items overlap (intersection > TOL pt on both axes); text overlaps a legend frame it is not part of;
           text or pictogram outside the figure canvas; text anchored inside its axes that runs out of the axes;
           pictogram overlaps text or a data line / fill / legend / another pictogram.
  WARNING  text lies over a data curve or filled band (annotation on top of data); text/pictogram closer than MARGIN pt to the canvas edge.
Exit status 1 if any ERROR (warnings are listed only).

Usage:
  python tests/check_text_overlap.py                 # all figures: runs every job of reproduce_all.py in a subprocess
  python tests/check_text_overlap.py fig05_dcm fig06_acetone   # only the jobs that write these figures
Worker mode (internal): python tests/check_text_overlap.py --worker <script> [args]
"""
import json, os, runpy, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
TOL = 0.5      # pt: overlaps smaller than this on either axis are ignored (glyph side-bearings)
MARGIN = 1.0   # pt: warn when closer than this to the canvas edge


def _boxes(fig):
    import matplotlib.text as mt
    from matplotlib.offsetbox import AnnotationBbox
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D
    from matplotlib.collections import PolyCollection
    fig.canvas.draw()
    r = fig.canvas.get_renderer(); k = 72.0 / fig.dpi          # px -> pt
    pt = lambda bb: (bb.x0 * k, bb.y0 * k, bb.x1 * k, bb.y1 * k)
    texts, legends, icons, lines, fills = [], [], [], [], []
    axes = [a for a in fig.axes]
    # --- texts that are drawn: tick labels only for ticks inside the view interval
    shown_tick = set()
    for ax in axes:
        for axis in (getattr(ax, "xaxis", None), getattr(ax, "yaxis", None)):
            if axis is None or not ax.axison: continue   # axis('off') panels draw no tick labels
            try:
                v0, v1 = sorted(axis.get_view_interval()); grp = []
                for t in axis.get_major_ticks() + axis.get_minor_ticks():
                    loc = t.get_loc()
                    if not (v0 - 1e-9 <= loc <= v1 + 1e-9): continue
                    for lab in (t.label1, t.label2):
                        if lab.get_visible() and lab.get_text().strip():
                            shown_tick.add(id(lab)); grp.append(lab)
                if grp: texts.append(dict(kind="ticklabels-group", s=f"{ax.get_label() or 'ax'}:{'x' if axis is ax.xaxis else 'y'} ticks", bb=pt(_union([l.get_window_extent(r) for l in grp])), ax=ax, group=True))
                for lab in grp:
                    texts.append(dict(kind="tick", s=lab.get_text(), bb=pt(lab.get_window_extent(r)), ax=ax))
                ol = axis.get_offset_text()
                if ol.get_visible() and ol.get_text().strip():
                    texts.append(dict(kind="tick", s=ol.get_text(), bb=pt(ol.get_window_extent(r)), ax=ax))
                lb = axis.get_label()
                if lb.get_visible() and lb.get_text().strip():
                    texts.append(dict(kind="label", s=lb.get_text(), bb=pt(lb.get_window_extent(r)), ax=ax))
            except Exception:
                pass
    # legends first so their texts can be marked as belonging to it
    leg_txt = {}
    for lg in fig.findobj(Legend):
        if not lg.get_visible(): continue
        bb = pt(lg.get_window_extent(r)); legends.append(dict(kind="legend", s="legend[" + "|".join(t.get_text() for t in lg.get_texts())[:50] + "]", bb=bb, obj=lg))
        for t in lg.get_texts() + ([lg.get_title()] if lg.get_title().get_text() else []):
            leg_txt[id(t)] = lg
    for t in fig.findobj(mt.Text):
        if id(t) in shown_tick or not t.get_visible() or not t.get_text().strip(): continue
        if any(t is ax.xaxis.get_label() or t is ax.yaxis.get_label() or t is ax.xaxis.get_offset_text() or t is ax.yaxis.get_offset_text() for ax in axes): continue
        if isinstance(t, mt.Annotation) and t.get_text() == "": continue
        # tick labels of ticks outside the view are not drawn: skip any Text that is a tick label object
        if any(t in ax.xaxis.get_ticklabels(which="both") or t in ax.yaxis.get_ticklabels(which="both") for ax in axes): continue
        try: bb = t.get_window_extent(r)
        except Exception: continue
        if not (bb.width > 0 and bb.height > 0) or not all(map(_finite, (bb.x0, bb.y0, bb.x1, bb.y1))): continue
        ax = t.axes
        inside_anchor = None
        if ax is not None and not isinstance(t, mt.Annotation) or (ax is not None and isinstance(t, mt.Annotation)):
            try:
                x, y = t.get_transform().transform(t.get_position()); a = ax.get_window_extent(r)
                inside_anchor = a.x0 <= x <= a.x1 and a.y0 <= y <= a.y1
            except Exception: pass
        texts.append(dict(kind="legend-text" if id(t) in leg_txt else "text", s=t.get_text().replace("\n", " / ")[:60], bb=pt(bb), ax=ax,
                          legend=leg_txt.get(id(t)), inside_anchor=inside_anchor, bbox_patch=t.get_bbox_patch() is not None))
    for ab in fig.findobj(AnnotationBbox):
        if ab.get_visible():
            icons.append(dict(kind="pictogram", s="pictogram@" + (ab.axes.get_label() if ab.axes else "fig"), bb=pt(ab.get_window_extent(r)), ax=ab.axes))
    # data lines / fills in axes (for text-over-data warnings and pictogram-over-data errors)
    for ax in axes:
        a = ax.get_window_extent(r)
        for ln in ax.get_lines():
            if not ln.get_visible() or len(ln.get_xdata()) < 2: continue
            lab = ln.get_label()
            try: P = ln.get_transform().transform(ln.get_xydata())
            except Exception: continue
            lines.append(dict(label=lab, xy=_dense(P) * k, ax=ax, ls=ln.get_linestyle(), lw=ln.get_linewidth()))
        for c in ax.collections:
            if isinstance(c, PolyCollection) and c.get_visible():
                for p in c.get_paths():
                    P = c.get_transform().transform(p.vertices) if not c.get_offsets().size else c.get_transform().transform(p.vertices)
                    fills.append(dict(xy=P * k, ax=ax))
    return texts, legends, icons, lines, fills, (fig.bbox.x1 * k, fig.bbox.y1 * k), {id(a): tuple(v * k for v in (a.get_window_extent(r).x0, a.get_window_extent(r).y0, a.get_window_extent(r).x1, a.get_window_extent(r).y1)) for a in axes}


def _finite(v): return v == v and abs(v) != float("inf")

def _union(bbs):
    from matplotlib.transforms import Bbox
    return Bbox.union(bbs)

def _dense(P, step=1.0):
    import numpy as np
    P = P[np.isfinite(P).all(1)]
    if len(P) < 2: return P
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(int(np.hypot(*(b - a)) / step), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)

def _inter(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])

def _ov(a, b, tol=TOL):
    w, h = _inter(a, b); return w > tol and h > tol

def _hit(poly_xy, bb, ax_bb):
    """True if sampled data points fall inside bb (and inside the data axes)."""
    import numpy as np
    x, y = poly_xy[:, 0], poly_xy[:, 1]
    return bool(((x >= bb[0]) & (x <= bb[2]) & (y >= bb[1]) & (y <= bb[3])).any())

def _inside_fill(xy, bb):
    """fill polygon covers bb centre or any bb corner (rough but adequate for bands)"""
    from matplotlib.path import Path as P
    try: p = P(xy)
    except Exception: return False
    pts = [((bb[0]+bb[2])/2, (bb[1]+bb[3])/2), (bb[0], bb[1]), (bb[2], bb[3]), (bb[0], bb[3]), (bb[2], bb[1])]
    return any(p.contains_point(q) for q in pts)

def analyse(fig, name, tight=False):
    texts, legends, icons, lines, fills, (W, H), axbb = _boxes(fig)
    err, warn = [], []
    items = [t for t in texts if not t.get("group")]
    # 1. pairwise text overlap (tick-label group vs other text, too)
    allt = items + [t for t in texts if t.get("group")]
    for i in range(len(allt)):
        for j in range(i + 1, len(allt)):
            a, b = allt[i], allt[j]
            if a.get("group") and b.get("group"): continue
            if a.get("group") and (b["kind"] == "tick" and b["ax"] is a["ax"]): continue
            if b.get("group") and (a["kind"] == "tick" and a["ax"] is b["ax"]): continue
            if a["kind"] == "legend-text" and b["kind"] == "legend-text" and a.get("legend") is b.get("legend"): pass
            if _ov(a["bb"], b["bb"]):
                err.append(f"text/text   '{a['s']}' <-> '{b['s']}'  ({_fmt(_inter(a['bb'], b['bb']))})")
    # 2. text vs legend frames (own legend entries excluded)
    for lg in legends:
        for t in items:
            if t["kind"] == "legend-text" and t.get("legend") is lg["obj"]: continue
            if _ov(t["bb"], lg["bb"]): err.append(f"text/legend '{t['s']}' <-> {lg['s']}")
        for lg2 in legends:
            if lg2 is not lg and id(lg2) > id(lg) and _ov(lg["bb"], lg2["bb"]): err.append(f"legend/legend {lg['s']} <-> {lg2['s']}")
    # 3. pictograms vs everything
    for ic in icons:
        for t in items:
            if _ov(ic["bb"], t["bb"], 0.0): err.append(f"pictogram/text '{t['s']}' over {ic['s']}")
        for lg in legends:
            if _ov(ic["bb"], lg["bb"], 0.0): err.append(f"pictogram/legend {lg['s']} over {ic['s']}")
        for ic2 in icons:
            if ic2 is not ic and id(ic2) > id(ic) and _ov(ic["bb"], ic2["bb"], 0.0): err.append(f"pictogram/pictogram {ic['s']} <-> {ic2['s']}")
        for ln in lines:
            if ln["ax"] is ic["ax"] and _hit(ln["xy"], ic["bb"], None):
                err.append(f"pictogram/data  line '{ln['label']}' passes under {ic['s']}"); break
        for fl in fills:
            if fl["ax"] is ic["ax"] and _inside_fill(fl["xy"], ic["bb"]): err.append(f"pictogram/data  filled band under {ic['s']}"); break
    # 4. canvas / axes clearance (bbox_inches='tight' saves crop to the artists, so the canvas test does not apply to them)
    for t in items + icons:
        x0, y0, x1, y1 = t["bb"]
        if tight: pass
        elif x0 < -TOL or y0 < -TOL or x1 > W + TOL or y1 > H + TOL: err.append(f"outside figure  '{t['s']}' bbox=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) canvas=({W:.0f},{H:.0f})")
        elif min(x0, y0, W - x1, H - y1) < MARGIN: warn.append(f"edge clearance <{MARGIN}pt '{t['s']}'")
        if t["kind"] == "text" and t.get("inside_anchor") and t.get("ax") is not None:
            a = axbb.get(id(t["ax"]))
            if a and (x0 < a[0] - TOL or x1 > a[2] + TOL or y0 < a[1] - TOL or y1 > a[3] + TOL):
                (warn if not t["ax"].axison else err).append(f"clipped/out of axes  '{t['s']}' starts inside axes but runs out" + ("  (axis-off image panel)" if not t["ax"].axison else ""))
    # 5. text over data (warning)
    for t in items:
        if t["kind"] != "text" or t.get("ax") is None: continue
        a = axbb.get(id(t["ax"]))
        if a is None or _inter(t["bb"], a)[0] <= 0: continue
        for ln in lines:
            if ln["ax"] is t["ax"] and _hit(ln["xy"], t["bb"], a):
                warn.append(f"text over data  '{t['s']}' covers line '{ln['label']}'" + ("  (white bbox hides it)" if t.get("bbox_patch") else "")); break
        else:
            for fl in fills:
                if fl["ax"] is t["ax"] and _inside_fill(fl["xy"], t["bb"]):
                    warn.append(f"text over data  '{t['s']}' covers a filled band" + ("  (white bbox)" if t.get("bbox_patch") else "")); break
    return err, warn, len(items), len(icons)

def _fmt(wh): return f"{wh[0]:.1f} x {wh[1]:.1f} pt"


def worker(script, args):
    import matplotlib; matplotlib.use("Agg")
    from matplotlib.figure import Figure
    orig = Figure.savefig; res = {}
    def patched(self, fname, *a, **k):
        out = orig(self, fname, *a, **k)
        if str(fname).lower().endswith(".pdf"):
            nm = Path(str(fname)).stem
            if nm not in res:
                try: tight = (k.get('bbox_inches') or __import__('matplotlib').rcParams['savefig.bbox']) == 'tight'; e, w, nt, ni = analyse(self, nm, tight); res[nm] = dict(errors=e, warnings=w, n_text=nt, n_pictograms=ni)
                except Exception as ex: res[nm] = dict(errors=[f"checker crashed: {ex!r}"], warnings=[], n_text=0, n_pictograms=0)
        return out
    Figure.savefig = patched
    sys.argv = [script] + list(args); sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO))
    runpy.run_path(str(REPO / "scripts" / script), run_name="__main__")
    return res


def main(argv):
    if argv and argv[0] == "--worker":
        res = worker(argv[1], argv[2:]); print("@@RESULT@@" + json.dumps(res)); return 0
    sys.path.insert(0, str(REPO)); import importlib.util
    spec = importlib.util.spec_from_file_location("reproduce_all", REPO / "reproduce_all.py"); ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)
    want = [a for a in argv if not a.startswith("--")]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0"); allres = {}
    for script, args in ra.JOBS:
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", script] + args, cwd=REPO, env=env, capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("@@RESULT@@")]
        if r.returncode or not line:
            print(f"!! {script} {' '.join(args)} failed:\n{r.stdout[-800:]}{r.stderr[-800:]}"); allres[script + ":failed"] = dict(errors=["script failed"], warnings=[], n_text=0, n_pictograms=0); continue
        for nm, v in json.loads(line[0][len("@@RESULT@@"):]).items():
            if not want or nm in want: allres[nm] = v
    nerr = 0
    for nm in sorted(allres):
        v = allres[nm]; nerr += len(v["errors"])
        print(f"{nm:34s} {len(v['errors']):3d} errors {len(v['warnings']):3d} warnings   ({v['n_text']} text items, {v['n_pictograms']} pictograms)")
        for e in v["errors"]: print("   ERROR  ", e)
        for w in v["warnings"]: print("   warning", w)
    off = [nm for nm, v in sorted(allres.items()) if v["errors"]]
    print(f"\n{len(allres)} figures checked; offenders (errors): {off if off else 'none'}")
    return 1 if nerr else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

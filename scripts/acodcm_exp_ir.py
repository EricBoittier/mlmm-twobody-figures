"""Experimental NIST IR spectra (JCAMP-DX) loader, vendored from the original analysis directory (exp_ir.py).
Files: data/analysis/acodcm_store/exp_ir/ (selection.json picks one spectrum per molecule and phase)."""
import json
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent.parent / "data" / "analysis" / "acodcm_store" / "exp_ir"


def read_jcamp(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Plain AFFN (X++(Y..Y)) JCAMP-DX, as the WebBook serves IR spectra."""
    head, xs, ys, in_data = {}, [], [], False
    for line in Path(path).read_text(errors="ignore").splitlines():
        if line.startswith("##"):
            key, _, val = line[2:].partition("=")
            head[key.strip().upper()] = val.strip()
            in_data = key.strip().upper() == "XYDATA"
            continue
        if in_data and line.strip():
            vals = line.replace(",", " ").split()
            x0 = float(vals[0])
            yv = [float(v) for v in vals[1:]]
            xs.append(x0)
            ys.append(yv)
    xf, yf = float(head.get("XFACTOR", 1)), float(head.get("YFACTOR", 1))
    dx = float(head["DELTAX"]) if "DELTAX" in head else None
    x, y = [], []
    for x0, yv in zip(xs, ys):
        for k, v in enumerate(yv):
            x.append(x0 * xf + (k * dx if dx is not None else 0.0))
            y.append(v * yf)
    return head, np.asarray(x), np.asarray(y)


def to_absorbance(head: dict, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xu, yu = head.get("XUNITS", "").upper(), head.get("YUNITS", "").upper()
    if "MICROM" in xu:
        x = 1e4 / x
    if "TRANSMIT" in yu:
        t = np.clip(y / (100.0 if np.nanmax(y) > 1.5 else 1.0), 1e-3, None)
        y = -np.log10(t)
    o = np.argsort(x)
    return x[o], y[o]


def load_exp(mol: str, phase: str, norm_range=(450.0, 3400.0)):
    """(wn, A_norm, label, meta) or None when no spectrum is selected for this molecule/phase."""
    sel_file = DIR / "selection.json"
    if not sel_file.exists():
        return None
    sel = json.loads(sel_file.read_text()).get(mol, {}).get(phase)
    if not sel or not (DIR / sel["file"]).exists():
        return None
    head, x, y = read_jcamp(DIR / sel["file"])
    x, y = to_absorbance(head, x, y)
    y = y - np.percentile(y, 2)  # flat baseline offset
    m = (x >= norm_range[0]) & (x <= norm_range[1])
    for lo, hi in sel.get("mask", []):  # solvent windows
        y[(x >= lo) & (x <= hi)] = np.nan
    y = y / np.nanmax(y[m])
    meta = {k: head.get(k, "") for k in ("TITLE", "STATE", "ORIGIN", "$NIST SOURCE", "RESOLUTION", "OWNER")}
    return x, y, sel["label"], dict(meta, file=sel["file"], mask=sel.get("mask", []))

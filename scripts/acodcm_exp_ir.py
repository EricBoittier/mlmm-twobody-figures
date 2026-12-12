"""Experimental infrared spectra (normalised absorbance) used in the IR figures.
The curves in data/analysis/acodcm_store/exp_ir/ are normalised from NIST Chemistry WebBook spectra; see DATA_SOURCES.md."""
import json
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent.parent / "data" / "analysis" / "acodcm_store" / "exp_ir"


def load_exp(mol: str, phase: str):
    """(wavenumber, normalised absorbance, label, meta) or None when there is no spectrum for this molecule and phase."""
    sel = json.loads((DIR / "selection.json").read_text()).get(mol, {}).get(phase)
    if not sel:
        return None
    x, y = np.genfromtxt(DIR / sel["file"], delimiter=",", skip_header=1, unpack=True)
    return x, y, sel["label"], dict(file=sel["file"], source=sel["source"])

#!/usr/bin/env python
"""Format check for the optional reference RDFs in data/expt_rdf/*.csv (see data/expt_rdf/README.md). Passes if no files exist."""
import sys, csv
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data" / "expt_rdf"
NAMES = {"dcm_cc", "dcm_clcl", "dcm_hcl", "aco_cc", "aco_oh"}
def check(p):
    errs = []
    lines = p.read_text().splitlines()
    hdr = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if l.strip() and not l.startswith("#")]
    if not hdr: errs.append("no '#' header comment (source/DOI/method)")
    if not any("doi" in l.lower() or "source" in l.lower() for l in hdr): errs.append("header lacks source/DOI")
    if not body or body[0].strip() != "r_A,g": errs.append("column line must be exactly 'r_A,g'"); return errs
    try: R = [(float(a), float(b)) for a, b in csv.reader(body[1:])]
    except ValueError as e: return errs + [f"unparsable row: {e}"]
    if len(R) < 10: errs.append("fewer than 10 points")
    r = [x[0] for x in R]; g = [x[1] for x in R]
    if any(b <= a for a, b in zip(r, r[1:])): errs.append("r not strictly increasing")
    if r and (min(r) < 0 or max(r) > 15): errs.append("r outside [0, 15] A")
    if r and (min(r) > 2.0 or max(r) < 12.0): errs.append("must cover at least 2-12 A (the plotted window)")
    if g and min(g) < 0: errs.append("g < 0")
    return errs
def main():
    fs = sorted(D.glob("*.csv")); bad = 0
    for p in fs:
        e = check(p) + ([] if p.stem in NAMES else [f"unexpected file name (expected one of {sorted(NAMES)})"])
        print(("FAIL " if e else "ok   ") + p.name + ("" if not e else ": " + "; ".join(e))); bad += bool(e)
    print(f"{len(fs)} reference file(s) checked" if fs else "no reference files present (nothing to check)")
    return 1 if bad else 0
if __name__ == "__main__": sys.exit(main())

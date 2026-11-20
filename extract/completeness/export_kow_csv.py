#!/usr/bin/env python3
"""kow_results_multiframe.json -> reproducer table data/figdata/mwo_kow_lj/kowlj_ab_chains_frame0.csv (one row per COMPLETE frame x box x direction;
the file name is historic: it now holds every complete frame).   usage: export_kow_csv.py <kow_results_multiframe.json> <out.csv>"""
import json, sys, csv
js = json.load(open(sys.argv[1])); rows = []
for fr in sorted(int(k) for k in js["frames_complete"]):
    ch = js["per_frame"][str(fr)]["chains"]
    for box, bn in (("water", "water40"), ("wetoct", "wetoct40")):
        for d in ("fwd", "rev"):
            c = ch[f"{box}_{d}"]
            rows.append([fr, bn, d, c["dG"], c["err"], c["BAR"]["dG"], c["BAR"]["err"], c["dG_TI_cubic"], c["S1"], c["S2"], c["min_overlap"]])
with open(sys.argv[2], "w", newline="") as f:
    f.write("# columns: frame, box (water40=methanol in water; wetoct40=methanol in wet octanol), direction (fwd|rev), dG_MBAR, dG_MBAR_err, dG_BAR, dG_BAR_err, dG_TI_cubic, dF_S1, dF_S2 (kcal/mol; dG=-(S1+S2)), min_overlap. T=%.2f K. Complete frames: %s. Source: kow_results_multiframe.json (tag %s)\n" % (js["T"], js["frames_complete"], js["tag"]))
    w = csv.writer(f, lineterminator="\n"); w.writerow("frame,box,direction,dG_MBAR,dG_MBAR_err,dG_BAR,dG_BAR_err,dG_TI_cubic,dF_S1,dF_S2,min_overlap".split(",")); w.writerows(rows)
print("wrote", sys.argv[2], len(rows), "rows, frames", js["frames_complete"])

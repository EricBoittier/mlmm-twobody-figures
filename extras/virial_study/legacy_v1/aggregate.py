import json, glob, csv, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
terms = ["coul_ewald", "coul_taper", "tail_ewald_minus_taper", "coul_prodweight", "lj_prodweight"]
rows = []; res = {}; fd = {}
for mol in ("aco", "dcm"):
    fr = sorted(sum([json.load(open(f)) for f in glob.glob(f"frames_{mol}_*.json")], []), key=lambda r: r["frame"])
    n = len(fr)
    for t in terms:
        d = {}
        for mode in ("at", "mol"):
            for suf in ("P_atm", "P_fd_atm"):
                if t.startswith("tail"):
                    d[mode, suf] = np.array([r[f"coul_ewald.{mode}.{suf}"] - r[f"coul_taper.{mode}.{suf}"] for r in fr])
                else:
                    d[mode, suf] = np.array([r[f"{t}.{mode}.{suf}"] for r in fr])
        dP = d["at", "P_atm"] - d["mol", "P_atm"]
        se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x)))
        row = dict(term=t, liquid=mol, P_at=d["at","P_atm"].mean(), SE_P_at=se(d["at","P_atm"]), P_mol=d["mol","P_atm"].mean(), SE_P_mol=se(d["mol","P_atm"]),
                   dP=dP.mean(), SE_dP=se(dP), n_frames=n, dP_min=dP.min(), dP_max=dP.max())
        rows.append(row)
        # FD check: max abs / relative deviation of AD vs central FD in pressure units
        dev = max(np.abs(d[m,"P_atm"] - d[m,"P_fd_atm"]).max() for m in ("at","mol"))
        scale = max(np.abs(d[m,"P_atm"]).max() for m in ("at","mol"))
        fd[f"{mol}.{t}"] = dict(max_abs_dev_atm=float(dev), max_abs_P_atm=float(scale), max_rel=float(dev/scale))
    for f in fr[:0]: pass
    res[mol] = [dict(frame=r["frame"], **{k: v for k, v in r.items() if k.endswith("P_atm")}) for r in fr]
json.dump(dict(summary=rows, fd_check=fd, per_frame=res), open("results.json", "w"), indent=1)
with open("table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, mol in zip(axs, ("aco", "dcm")):
    rr = [r for r in rows if r["liquid"] == mol]; x = np.arange(len(rr)); wd = 0.27
    ax.bar(x - wd, [r["P_at"] for r in rr], wd, yerr=[r["SE_P_at"] for r in rr], label="P_at (atomic strain)")
    ax.bar(x, [r["P_mol"] for r in rr], wd, yerr=[r["SE_P_mol"] for r in rr], label="P_mol (centroid strain)")
    ax.bar(x + wd, [r["dP"] for r in rr], wd, yerr=[r["SE_dP"] for r in rr], label="dP = P_at - P_mol")
    ax.set_xticks(x); ax.set_xticklabels([r["term"].replace("_", "\n") for r in rr], fontsize=8); ax.set_title(f"{mol.upper()}  (n={rr[0]['n_frames']} frames, mean +- SE)")
    ax.axhline(0, color="k", lw=0.5)
axs[0].set_ylabel("pressure contribution (atm)"); axs[0].legend(fontsize=8); plt.tight_layout(); plt.savefig("virial_terms.png", dpi=130)
for r in rows: print({k: (round(v,2) if isinstance(v,float) else v) for k,v in r.items()})
print(json.dumps(fd, indent=1))

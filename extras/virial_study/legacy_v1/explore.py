# LEGACY v1: dP column renamed dP_mol_minus_at_atm (it was always mol - atomic in this file)
"""Local explorer for the atomic- vs molecular-virial pressure study (18 Nov 2026).
Usage: python explore.py            -> shows 3 figures (needs numpy, pandas, matplotlib)
       python explore.py --save     -> writes PNGs next to this file
Data: per_frame_terms.csv (20 frames per liquid; per energy term: atomic/molecular strain derivative,
finite-difference check, pressure in atm). Tail correction = coul_ewald - coul_taper (computed here)."""
import sys, pandas as pd, numpy as np, matplotlib.pyplot as plt
d = pd.read_csv('per_frame_terms.csv')
wide = d.pivot_table(index=['mol', 'frame'], columns='term', values=['at_P_atm', 'mol_P_atm'])
tail = pd.DataFrame({
    'P_at': wide['at_P_atm']['coul_ewald'] - wide['at_P_atm']['coul_taper'],
    'P_mol': wide['mol_P_atm']['coul_ewald'] - wide['mol_P_atm']['coul_taper']}).reset_index()
fig1, ax = plt.subplots(1, 2, figsize=(9, 4))
for mol, c in (('aco', 'C0'), ('dcm', 'C3')):
    t = tail[tail.mol == mol]
    ax[0].scatter(t['P_at'], t['P_mol'], c=c, label=f'{mol} (n={len(t)})')
    print(mol, 'tail P atomic %.1f +- %.1f  molecular %.1f +- %.1f atm' % (
        t['P_at'].mean(), t['P_at'].std()/np.sqrt(len(t)), t['P_mol'].mean(), t['P_mol'].std()/np.sqrt(len(t))))
lim = [tail[['P_at', 'P_mol']].min().min() - 10, tail[['P_at', 'P_mol']].max().max() + 10]
ax[0].plot(lim, lim, 'k:'); ax[0].set_xlabel('P_tail atomic virial / atm'); ax[0].set_ylabel('P_tail molecular virial / atm')
ax[0].legend(); ax[0].set_title('Ewald minus taper, per frame')
tb = pd.read_csv('table.csv')
x = np.arange(len(tb)); ax[1].bar(x-0.2, tb.P_at, 0.4, yerr=tb.SE_P_at, label='atomic')
ax[1].bar(x+0.2, tb.P_mol, 0.4, yerr=tb.SE_P_mol, label='molecular')
ax[1].set_xticks(x); ax[1].set_xticklabels(tb.term + '\n' + tb.liquid, rotation=60, fontsize=7); ax[1].legend()
ax[1].set_ylabel('P / atm'); ax[1].set_title('Mean pressure per term (20 frames)')
fig1.tight_layout()
fig2, a2 = plt.subplots(figsize=(6, 4))
for term in d.term.unique():
    s = d[d.term == term]; a2.scatter(s.frame + (s.mol == 'dcm') * 0.0, s.dP_mol_minus_at_atm, s=14, label=term)
a2.set_xlabel('frame'); a2.set_ylabel('P_mol - P_at / atm'); a2.legend(fontsize=7); a2.set_title('Molecular minus atomic, per frame')
fig2.tight_layout()
fd = (d.at_P_atm - d.at_P_fd_atm).abs().max(); fdm = (d.mol_P_atm - d.mol_P_fd_atm).abs().max()
print('max |analytic - finite-difference| pressure: atomic %.2e, molecular %.2e atm' % (fd, fdm))
if '--save' in sys.argv:
    fig1.savefig('explore_tail.png', dpi=150); fig2.savefig('explore_dP.png', dpi=150)
else:
    plt.show()

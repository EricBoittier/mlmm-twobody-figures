"""Step 3: stored-frame extraction for the local-mode scatter. Reads the 30 frames of results/epi/localk_prod_v2_best.json from the stored NVE DCD (215032),
makes molecules whole, keeps all 266 molecules (positions) + the per-molecule k_i / r_CO of the 16 sampled molecules -> data/localk_frames.npz."""
import json, numpy as np, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from MDAnalysis.coordinates.DCD import DCDReader
R = Path('/mmhome/boittier/home/metatomic-runs'); L = 32.0; APM = 10; NM = 266
J = json.load(open(R/'analysis/ir300_replicas_2026-11-18/results/epi/localk_prod_v2_best.json'))
rd = DCDReader(str(R/'student_md/acodcm/ir2/aco/nve_liquid_300K_heat40_v2/nve.dcd'))
P = []; frames = []; mols = []; ki = []; rco = []
for r in J['rows']:
    pos = np.asarray(rd[int(r['frame'])].positions, np.float64).reshape(NM, APM, 3)
    pos = pos[:, :1] + (pos - pos[:, :1] - L*np.round((pos - pos[:, :1])/L))
    P.append(pos.astype(np.float32)); frames.append(r['frame']); mols.append(r['mols']); ki.append(r['k_i_forces']); rco.append(r['r_CO'])
np.savez_compressed(Path(__file__).resolve().parents[1]/'data/localk_frames.npz', pos=np.array(P), frame=np.array(frames), mols=np.array(mols), k_i=np.array(ki), r_CO=np.array(rco),
                    k_gas_mean=J['k_gas_mean_eV_A2'], nu_gas_local=J['nu_gas_local'], nu_liq_local=J['nu_liq_local_forces'], shift_local=J['shift_local_forces'], mu_red=J['mu'])
print(np.array(P).shape, len(frames), J['nu_gas_local'], J['shift_local_forces'])

# Provenance copy (not run by reproduce_all.py); machine paths replaced by <MLMM_ROOT> (original analysis tree) and <home>.
"""Embedded-shell far-field scales for acetone (inputs: dcmnet_rescore/v2). Run with python3 -I from any dir."""
import numpy as np, json, sys
V2='<MLMM_ROOT>/analysis/dcmnet_rescore/v2/'
K=332.0637
C=np.load(V2+'charges_120.npz'); S=np.load(V2+'embed_summary.npz'); M=np.load(V2+'moments.npz')
def esp(q,pos,g): 
    d=np.linalg.norm(g[:,None]-pos[None],axis=2); return K*(q[None]/d).sum(1)
out={}
rows={k:[] for k in ['cgenff','ft_n3','ft_n4','released_n3']}
for i in range(120):
    e=np.load(V2+f'qm_embed/emb_{i:04d}.npz'); g=e['grid_ang']; r=e['r_com']; m=r>=6.0
    Ve=e['esp']*627.5095
    for k,(q,p) in {'cgenff':(C['q_fixed'],C['R'][i]),'ft_n3':(C['q_n3_cgenff'][i],C['p_n3_cgenff'][i]),
                    'ft_n4':(C['q_n4_qm'][i],C['p_n4_qm'][i]),'released_n3':(C['q_released_n3'][i],C['p_released_n3'][i])}.items():
        Vm=esp(q,p,g); rows[k].append((Vm[m]@Ve[m])/(Ve[m]@Ve[m]))   # LS scale of model ESP onto embedded QM ESP, r>=6 A
res={k:dict(mean=float(np.mean(v)),se=float(np.std(v,ddof=1)/np.sqrt(len(v))),sd=float(np.std(v,ddof=1))) for k,v in rows.items()}
n=lambda x:np.linalg.norm(x,axis=1)
res['dipole_gas_D']=float(n(S['mug']).mean()); res['dipole_emb_D']=float(n(S['mue']).mean())
ra=n(S['mue'])/n(S['mug']); res['emb_over_gas']=dict(mean=float(ra.mean()),se=float(ra.std(ddof=1)/np.sqrt(120)),sd=float(ra.std(ddof=1)),min=float(ra.min()),max=float(ra.max()))
for k in ['mu_fixed','mu_n3_cgenff','mu_n4_qm','mu_released_n3']:
    res['dipole_norm_ratio_to_emb_'+k]=float((n(M[k])/n(S['mue'])).mean()); res['dipole_D_'+k]=float(n(M[k]).mean())
json.dump(res,open(sys.argv[1] if len(sys.argv)>1 else 'embedded_scales.json','w'),indent=1)
print(json.dumps(res,indent=1))

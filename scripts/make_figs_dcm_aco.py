"""Fig. 1 (DCM) and Fig. 4 (acetone): quantitative redraw. Own script; data from data/figdata/dcm_aco/ -> out/fig05_dcm.pdf, out/fig06_acetone.pdf. mmml 'nature' style."""
import sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
DATA = str(REPO / 'data') + '/'; OUTD = str(REPO / 'out') + '/'
os.makedirs(OUTD, exist_ok=True)
import sys,csv,os,glob
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette, repeats_band, equil_span, repeats_legend_handles
apply_plot_style("nature")
apply_palette()
# sizes chosen for the final print width (7 in canvas -> 6.5 in text width, x0.93): >= 6 pt after scaling
plt.rcParams.update({'font.size':7,'axes.labelsize':7.5,'xtick.labelsize':6.6,'ytick.labelsize':6.6,'legend.fontsize':6.8,'lines.linewidth':0.8,'axes.linewidth':0.6,'pdf.fonttype':42})
ML,MM,LAM,K=ROLE['mlmm'],ROLE['cgenff'],ROLE['lam'],ROLE['ref']
JX,IP=ROLE['jaxmd'],ROLE.get('ipi','#7B2D5B')   # moss (JAX-MD engine) / aubergine (i-PI); i-PI classical dotted
FD=DATA+'figdata/dcm_aco/'; OUT=OUTD
def load(f): return list(csv.DictReader(l for l in open(FD+f) if not l.startswith('#')))
def col(R,k,sel=None): return np.array([float(r[k]) if r[k]!='' else np.nan for r in R if (sel is None or sel(r))])
def smooth(y,w=15): return np.convolve(y,np.ones(w)/w,mode='valid')
def smooth_full(y,w=15):
    """Centred running mean that keeps the full time range: the window shrinks symmetrically at the ends (first/last point = raw value)."""
    y=np.asarray(y,float); n=len(y); h=w//2; c=np.concatenate([[0.0],np.cumsum(y)]); out=np.empty(n)
    for i in range(n):
        k=min(h,i,n-1-i); out[i]=(c[i+k+1]-c[i-k])/(2*k+1)
    return out
def grid(ax): ax.grid(True,alpha=0.2,lw=0.4)
def tag(ax,s): ax.text(-0.13,1.04,s,transform=ax.transAxes,fontsize=8,fontweight='bold',ha='right',va='bottom')

FS_BLK=6.8   # text-block size (pt)
def block(ax,x,y,lines,ha='left',va='top',coords='data',fs=FS_BLK,lh=1.25,box=False,clip_on=False,in_layout=True):
    """Multi-line text block, one artist per line so each line can carry the colour of the series it names (colour = identity).
    lines: [(text, colour)]; (x,y) anchors the first line (va='top'), the block centre (va='center') or the last line (va='bottom')."""
    n=len(lines); step=fs*lh
    y0={'top':0.0,'center':(n-1)*step/2,'bottom':(n-1)*step}[va]
    bb=dict(fc='white',ec='none',alpha=0.92,pad=0.2) if box else None
    xyc=ax.transAxes if coords=='axes' else 'data'
    return [ax.annotate(t,(x,y),xycoords=xyc,xytext=(0,y0-i*step),textcoords='offset points',ha=ha,va='center',fontsize=fs,color=c,
                        bbox=bb,zorder=6,annotation_clip=False,clip_on=clip_on,in_layout=in_layout) for i,(t,c) in enumerate(lines)]

def iat_se(y,nblk=10):
    """SE of the mean of a correlated series: larger of batch-means (10 blocks) and Sokal integrated-autocorrelation estimates."""
    y=np.asarray(y,float); n=len(y)
    if n<20: return np.nan
    z=y-y.mean(); f=np.fft.rfft(z,2*n); ac=np.fft.irfft(f*np.conj(f))[:n]; ac/=ac[0]; tau=1.0
    for M in range(1,n//2):
        tau=1+2*ac[1:M+1].sum()
        if M>=5*tau: break
    b=n//nblk; bm=y[:b*nblk].reshape(nblk,b).mean(1)
    return max(y.std(ddof=1)*np.sqrt(max(tau,1.0)/n), bm.std(ddof=1)/np.sqrt(nblk))

def extra_engine(ax,f,model,color,ls,label,exp,disc=100.0,slot=3,minlen=50.0):
    """Other engines on the same panel (optional CSV): JAX-MD N1 replicas, i-PI runs. Mean +- SE (larger of 10-block and Sokal) over t>=disc ps per replica;
    text block stacked top-right (slot 0 = top). Replicas with <minlen ps after the discard are shown as the last value only."""
    if not os.path.exists(FD+f): return None
    R=load(f); reps=sorted(set(r['replica'] for r in R if r['model']==model))
    if not reps: return None
    parts=[]; tmax=0
    for i,rep in enumerate(reps):
        sel=lambda r,rep=rep:r['model']==model and r['replica']==rep
        t=col(R,'t_ps',sel); y=col(R,'rho_g_cm3',sel); s=smooth(y,5); ax.plot(t[2:2+len(s)],s,color=color,ls=ls,lw=0.7,alpha=0.9,label=label if i==0 else None)
        tmax=max(tmax,t.max()); m=t>=disc
        parts.append((rep,y[m].mean(),iat_se(y[m]),m.sum(),y[-20:].mean()) if m.sum()>=20 and t.max()>=disc+minlen else (rep,np.nan,np.nan,0,y[-20:].mean()))
    if model=='jaxmd':
        ok=[p for p in parts if p[3]>0]
        txt=(f'{label} {np.mean([p[1] for p in ok]):.4f} $\\pm$ {np.sqrt(np.sum([p[2]**2 for p in ok]))/len(ok):.4f} (n={len(ok)})' if ok else f'{label} in progress: {tmax:.0f} ps, last {np.mean([p[4] for p in parts]):.3f}')
    else:
        txt=f'{label}: '+', '.join(f'{p[0]} {p[1]:.3f}$\\pm${p[2]:.3f}' if p[3]>0 else f'{p[0]} {p[4]:.3f}' for p in parts)+f' (>{disc:.0f} ps)'
    box=dict(fc='white', ec='none', alpha=0.92, pad=0.25)
    ax.text(0.98, 0.97-slot*0.075, txt, transform=ax.transAxes, ha='right', va='top', fontsize=5.8, color=color, bbox=box, zorder=6)
    return dict(parts=parts,tmax=tmax,label=label)

# JAX-MD fast-path ML/MM NpT replicas (3 independent starts per liquid; DCM 500/1000/1000 ps, acetone 3 x 500 ps; 100 ps segments).
# Primary source: the exported snapshot data/figdata/dcm_aco/<kind>_a_density_jaxmd_fast.csv (1 ps records; excluded/FLAG_DRIFT
# runs already dropped by the exporter). Fallback only if that CSV is absent: read the run directories live (0.1 ps records).
FX=os.environ.get('FIG_FASTPATH_RUNS',os.path.expanduser('~/6af46c5b96bf2904683cc45b/analysis/fastpath_extensions_2026-11-20/runs/'))
def load_fastpath(kind):
    fc=FD+f'{kind}_a_density_jaxmd_fast.csv'
    if os.path.exists(fc):
        R=load(os.path.basename(fc)); out=[]
        for rep in sorted(set(r['replica'] for r in R)):
            rr=[r for r in R if r['replica']==rep]; t=np.array([float(r['t_ps']) for r in rr]); y=np.array([float(r['rho_g_cm3']) for r in rr])
            o=np.argsort(t); out.append((rep,t[o],y[o]))
        return out
    import h5py
    out=[]
    for rd in sorted(glob.glob(FX+kind+'_r[0-9]*')):
        if os.path.exists(rd+'/EXCLUDE'): continue    # defective start (reason inside the file)
        if glob.glob(rd+'/FLAG_DRIFT*')+glob.glob(rd+'/*/FLAG_DRIFT*'):
            print('fastpath: FLAG_DRIFT, replica not used:',rd); continue
        T=[]; Y=[]; t0=0.0
        for sd in sorted(glob.glob(rd+'/seg[0-9][0-9][0-9]')):
            try:
                with h5py.File(sd+'/pbc_npt_jaxmd_npt.h5','r') as h: t=np.array(h['time_ps'][:],float); y=np.array(h['density_g_cm3'][:],float)
            except Exception as e:
                print('fastpath: unreadable, stop at',sd,e); break
            n=min(len(t),len(y)); t,y=t[:n],y[:n]; ok=np.isfinite(t)&np.isfinite(y)&(y>0)&(t>0); t,y=t[ok],y[ok]
            if len(t)<2: break
            T.append(t0+t); Y.append(y); t0+=t[-1]
            if t[-1]<99.95: break            # segment still running: nothing after it exists yet
        if T: out.append((os.path.basename(rd),np.concatenate(T),np.concatenate(Y)))
    return out

def density_jaxmd(ax,kind,exp,disc):
    """JAX-MD ML/MM replicas on their own sub-axis: x-range = shortest replica available at build time (every trace spans it);
    repeats_band convention as the CHARMM/MLpot replicas; text = mean of per-replica means (t >= disc) +- SE between replicas."""
    reps=load_fastpath(kind)
    if not reps: ax.text(0.5,0.5,'JAX-MD: no data',transform=ax.transAxes,ha='center',fontsize=FS_BLK); return None
    tshow=max(t[-1] for _,t,_ in reps)   # longest replica: shorter replicas end inside the panel; band where >= 2 replicas overlap
    dt=np.median(np.diff(reps[0][1])); w=max(3,int(round(0.025*tshow/dt))|1)   # centred window = 2.5% of the axis span, as CHARMM (15 x 0.25 ps on 150 ps): DCM 25 ps, acetone 13 ps
    ser=[(t,smooth_full(y,w)) for _,t,y in reps]
    repeats_band(ax,ser,JX,label=None,smooth=1)
    equil_span(ax,0,min(disc,tshow))
    ax.axhline(exp,color=K,lw=0.8)
    means=[y[t>=disc].mean() for _,t,y in reps if (t>=disc).sum()>=20]
    d=lambda v:100*(v-exp)/exp
    if len(means)>=2:
        m=np.mean(means); se=np.std(means,ddof=1)/np.sqrt(len(means)); txt=f'ML/MM ({d(m):+.1f}%' + ('' if len(means)==len(reps) else f', n={len(means)}') + f')\n{m:.4f} $\\pm$ {se:.4f}'   # engine named in the sub-axis title
    elif means:
        m=means[0]; se=np.nan; txt=f'JAX-MD ({d(m):+.1f}%, n=1)\n{m:.4f}'
    else:
        m=se=np.nan; txt=f'JAX-MD\nmean after {disc:.0f} ps: pending'
    ax.set_xlim(0,tshow)
    print('density jaxmd',kind,[(r,round(t[-1],1)) for r,t,_ in reps],'tshow',round(tshow,1),'replica means',np.round(means,4),'mean',m,'se',se)
    return dict(m=m,se=se,means=means,tshow=tshow,txt=txt,reps=[(r,float(t[-1])) for r,t,_ in reps])

def density(ax,f,exp,exp_lab,disc,ylim):
    """ML/MM: one thin line per replica (n=3); text/band = mean of whole-run replica means +- SE between replicas (n=3).
    CGenFF: single replica, whole-run mean +- 5-block SE (n=1 replica; drawn over the shortest ML/MM replica's range only)."""
    R=load(f); reps=sorted(set(r['replica'] for r in R if r['model']=='mlmm'))
    means=[]
    ser=[]
    for i,rep in enumerate(reps):
        sel=lambda r,rep=rep:r['model']=='mlmm' and r['replica']==rep
        t=col(R,'t_ps',sel); y=col(R,'rho_g_cm3',sel); ser.append((t,y))
        means.append(y[t>=disc].mean())   # ML/MM: discard first `disc` ps (table convention: 50 ps DCM, 20 ps acetone)
    # Shown time range = length of the shortest ML/MM replica, so every drawn trace spans the whole axis (DCM 150 ps, acetone 300 ps).
    # Only the drawing is cut: replica means (t >= disc) and the CGenFF mean/SE below use the full runs.
    tshow=min(t[-1] for t,_ in ser)
    # repeats convention (figstyle.repeats_band): thin replicas (15-point centred running mean, window shrinking at the ends so the
    # lines reach both axis ends), bold mean (all replicas run over the shown range), +-1 SD and +-SE bands
    ser_show=[(t[t<=tshow],smooth_full(y)[t<=tshow]) for t,y in ser]
    rb=repeats_band(ax,ser_show,ML,label=None,smooth=1)
    equil_span(ax,0,disc)
    sel=lambda r:r['model']=='cgenff'; t=col(R,'t_ps',sel); y=col(R,'rho_g_cm3',sel); s=smooth_full(y)
    w=t<=tshow+np.median(np.diff(t))   # CGenFF drawn over the same range (one point past the end; clipped by xlim)
    ax.plot(t[w],s[w],color=MM,ls='--',lw=0.8,label='CGenFF')
    ax.axhline(exp,color=K,lw=0.8,label=exp_lab)
    m=np.mean(means); se=np.std(means,ddof=1)/np.sqrt(len(means))
    bl=[b.mean() for b in np.array_split(y,5)]; mc=y.mean(); sc=np.std(bl,ddof=1)/np.sqrt(5)
    ax.axhspan(mc-sc,mc+sc,color=MM,alpha=0.25,lw=0)   # CGenFF: one replica, whole-run mean +- 5-block SE
    d=lambda v:100*(v-exp)/exp
    ax.set_xlim(0,tshow); ax.set_xlabel('t (ps)'); ax.set_ylabel(r'$\rho$ (g cm$^{-3}$)'); ax.set_ylim(*ylim); grid(ax)
    # stacked in the empty band under the lowest trace (the old paragraph covered CGenFF)
    box=dict(fc='white', ec='none', alpha=0.92, pad=0.25)
    block(ax,0.97,0.03,[(f'ML/MM ({d(m):+.1f}%)',ML),(f'{m:.4f} $\\pm$ {se:.4f}',ML),
                        (f'CGenFF ({d(mc):+.1f}%)',MM),(f'{mc:.4f} $\\pm$ {sc:.4f}',MM),(f'expt {exp:.4f}',K)],
          ha='right',va='bottom',coords='axes',box=True,lh=1.2,in_layout=False)
    xe={}
    # FIG_SHOW_ENGINES=1 adds the JAX-MD N1 and classical i-PI density lines (default 0: validated lines only; JAX-MD N1 is not stationary). No PIGLET line: i-PI PIGLET (P=4,6,8) crashes by H dissociation from the ML monomer potential and is unusable with this model.
    if f=='dcm_a_density.csv' and os.environ.get('FIG_SHOW_ENGINES','0')=='1':
        xe['jaxmd']=extra_engine(ax,'dcm_a_density_jaxmd.csv','jaxmd',JX,'-','JAX-MD',exp,slot=0)
        xe['ipi_cl']=extra_engine(ax,'dcm_a_density_ipi.csv','ipi_cl',IP,':','i-PI cl.',exp,disc=50.0,slot=1,minlen=30.0)
        ax.set_ylim(ylim[0],max(ylim[1],1.46,(max(max(p[4] for p in xe['jaxmd']['parts']),1.0) if xe.get('jaxmd') else 0)+0.04))
    print('extra engines',xe)
    print('density',f,'replica means',np.round(means,4),'ML/MM',round(m,4),round(se,4),'CGenFF',round(mc,4),round(sc,4),'n pts',len(y))
    return dict(ml=(m,se,d(m),means,reps),cg=(mc,sc,d(mc)))

PUR=ROLE['acetone']   # purple (#8E3578): RI-MP2 transfer model
RED=ROLE['charmm']   # red (#811206): contact-repaired DCM model
B2_EXTRA=[('mlmm_untrunc',ML,':','ML/MM, LJ tail'),('mlmm_lam_eps_untrunc',LAM,':',r'$\lambda_\epsilon$-scaled, LJ tail'),
          ('mlmm_mp2_lam_eps_untrunc',PUR,'-.',r'$\lambda_\epsilon$-scaled RI-MP2, LJ tail'),('mlmm_contact_repaired',RED,(0,(5,1.5,1,1.5,1,1.5)),'contact-repaired ML/MM')]
def b2(ax,f,exp_series,exp_lab,exp_val_series,exp2=None):
    R=load(f); fx=f.replace('.csv','_extra.csv')
    if os.path.exists(FD+fx): R+= [r for r in load(fx) if r['series'] not in {x['series'] for x in R}]   # extra series (B2_table.csv rows)
    have={r['series'] for r in R}
    st=[('mlmm',ML,'-','ML/MM'),('mlmm_lam_eps',LAM,'-.',r'$\lambda_\epsilon$-scaled'),('cgenff',MM,'--','CGenFF')]+[x for x in B2_EXTRA if x[0] in have]
    out={}; ylo,yhi=np.inf,-np.inf
    for s,c,ls,lab in st:
        sel=lambda r,s=s:r['series']==s; T_=col(R,'T_K',sel); y=col(R,'B2_cm3mol',sel); e=col(R,'B2_se',sel); o=np.argsort(T_)
        ax.plot(T_[o],y[o],color=c,ls=ls,label=lab); ax.fill_between(T_[o],(y-e)[o],(y+e)[o],color=c,alpha=0.25,lw=0)
        ylo,yhi=min(ylo,np.nanmin(y-e)),max(yhi,np.nanmax(y+e))
    sel=lambda r:r['series']==exp_series; T_=col(R,'T_K',sel); y=col(R,'B2_cm3mol',sel); o=np.argsort(T_)
    ax.plot(T_[o],y[o],color=K,lw=0.8,label=exp_lab)
    ylo,yhi=min(ylo,np.nanmin(y)),max(yhi,np.nanmax(y))
    if exp2 and exp2[0] in have:   # second evaluated correlation (black dashed)
        sel=lambda r:r['series']==exp2[0]; T2=col(R,'T_K',sel); y2=col(R,'B2_cm3mol',sel); o2=np.argsort(T2)
        ax.plot(T2[o2],y2[o2],color=K,lw=0.8,ls=(0,(4,1.5)),label=exp2[1]); ylo,yhi=min(ylo,np.nanmin(y2)),max(yhi,np.nanmax(y2))
    g=lambda s:float(col(R,'B2_cm3mol',lambda r:r['series']==s and float(r['T_K'])==300)[0])
    ex=g(exp_series); vals={s:g(s) for s,_,_,_ in st}
    BLAB={'mlmm_untrunc':'ML/MM + tail','mlmm_lam_eps_untrunc':r'$\lambda_\epsilon$ + tail','mlmm_mp2_lam_eps_untrunc':r'$\lambda_\epsilon$ MP2 + tail','mlmm_contact_repaired':'contact-rep.'}
    blk=[(f'$B_2$(300 K), cm$^3$ mol$^{{-1}}$','0.1')]+[(f'{BLAB.get(s,lab)} {vals[s]:.0f} ({100*(vals[s]-ex)/ex:+.0f}%)',c) for s,c,_,lab in st]+[(f'expt {ex:.0f}',K)]+([(f'{exp2[2]} {g(exp2[0]):.0f}',K)] if exp2 and exp2[0] in have else [])
    ax.axvline(300,color='0.6',lw=0.4,ls=':')
    # upper left is empty (low T is the most negative); the old lower-right block sat on the curves
    # xlim/ylim also drop the corner ticks that collided (200 with −2000)
    span=yhi-ylo
    ax.set_xlim(250,500); ax.set_ylim(ylo-0.03*span, yhi+0.05*span)
    # high T is near zero, so the lower right is empty; the block stays under the curves
    block(ax,0.98,0.03,blk,ha='right',va='bottom',coords='axes',box=True)   # each line in its series colour
    ax.set_xlabel('T (K)'); ax.set_ylabel(r'$B_2$ (cm$^3$ mol$^{-1}$)'); grid(ax)
    return vals,ex

EXPT=DATA+'expt_rdf/'
def load_ref(fn):
    """Optional reference (RMC/EPSR-derived, digitised) partial RDF from data/expt_rdf/<fn>; None if absent.
    Format: '#' header lines (source/DOI/method; optional '# label: ...'), then 'r_A,g'. See data/expt_rdf/README.md."""
    p=EXPT+fn
    if not os.path.isfile(p): return None
    meta=[l[1:].strip() for l in open(p) if l.startswith('#')]
    R=list(csv.DictReader(l for l in open(p) if not l.startswith('#') and l.strip()))
    r=np.array([float(x['r_A']) for x in R]); g=np.array([float(x['g']) for x in R])
    assert len(r)>3 and np.all(np.diff(r)>0) and g.min()>=0, p+': r must increase strictly and g>=0'
    lab=[m.split(':',1)[1].strip() for m in meta if m.lower().startswith('label:')]
    return r,g,(lab[0] if lab else None)
REF_LAB={'dcm':'RMC (neutron+X-ray), Ref.','aco':'Ref. (neutron diffraction + model), Ref.'}
def draw_ref(b,kind,fn,o,lo,hi,info,key):
    ref=load_ref(fn)
    if ref is None: return None
    r,g,lab=ref; lab=lab or REF_LAB[kind]
    b.plot(r,g+o,color=K,ls=(0,(1.5,1.5)),lw=0.9,zorder=5,label=lab if not info.get('ref_drawn') else None); info['ref_drawn']=True
    p=first_peak(r,g,lo,hi)
    m=(r>=lo)&(r<=hi); rin=r[m]
    if p[0]>=rin[-2] or p[0]<=rin[1]:            # maximum sits on the window edge: no first peak in [lo, hi] (shoulder only)
        info.setdefault('ref_pk',{})[key]=(None,hi); return ref
    b.plot([p[0]],[p[1]+o],'v',color=K,ms=2.5,mew=0,zorder=6)
    info.setdefault('ref_pk',{})[key]=p
    return p

# Atom-pair pictograms (POV-Ray renders of the CGenFF-minimised dimer, pair ringed, other atoms ghosted): data/glyphs/<tag>_<pair>.png
# DCM: active.  Acetone: prepared, inactive until the reference/RDF panel is final (set FIG_GLYPHS_ACO=1 to draw them).
GLYPH_ON={'dcm':True,'aco':os.environ.get('FIG_GLYPHS_ACO','1')=='1'}   # acetone pictograms on by default since review round 1
GLYPH_W_PT={'dcm':26.0,'aco':26.0}     # drawn width of one pictogram (pt, aspect kept); acetone has the free band above each plateau
def draw_glyph(ax,tag,pair,x,y):
    from matplotlib.offsetbox import OffsetImage,AnnotationBbox
    fn=DATA+'glyphs/'+tag+'_'+''.join(c for c in pair if c.isalnum())+'.png'
    if not GLYPH_ON.get(tag) or not os.path.isfile(fn): return None
    im=mpimg.imread(fn); oi=OffsetImage(im,zoom=GLYPH_W_PT[tag]/im.shape[1],interpolation='lanczos')
    ab=AnnotationBbox(oi,(x,y),xycoords='data',box_alignment=(0.5,0.5),frameon=False,pad=0.0,zorder=7); ax.add_artist(ab); return ab

def first_peak(r,g,lo,hi):
    m=(r>=lo)&(r<=hi); i=np.argmax(g[m]); return r[m][i],g[m][i]

def render_panel(ax,pat):
    import json
    fs=sorted(glob.glob(DATA+'renders/'+pat))
    if not fs: return False
    im=mpimg.imread(fs[0]); ax.imshow(im); ax.set_axis_off()
    # scale: projected cube width = L(cos10+sin10) (rotation -70x,10y); measure opaque bbox width
    try:
        L=json.load(open(fs[0][:-4]+'.json'))['box_length_A']
        opaque=(im[...,3]>0.5) if im.shape[2]==4 else (im[...,:3].min(2)<0.95)
        xs=np.where(opaque.any(0))[0]; ys=np.where(opaque.any(1))[0]
        pxA=(xs[-1]-xs[0])/(L*(np.cos(np.radians(10))+np.sin(np.radians(10))))
        h,w=im.shape[:2]; bar=10*pxA
        # imshow y grows downward. Put the bar in the white margin under the box, label to its right.
        y0=float(ys[-1])+0.028*h
        if y0>h*0.955: y0=float(ys[0])-0.035*h
        # crop to the box + scale bar (review round 1: less white space around (d)); margin keeps the bar+label inside the axes
        ax.set_ylim(max(float(ys[-1]),y0)+0.045*h,min(float(ys[0]),y0)-0.045*h); ax.set_xlim(float(xs[0])-0.02*w,float(xs[-1])+0.02*w)
        x0=float(xs[0])
        ax.plot([x0,x0+bar],[y0,y0],color='k',lw=1.6,solid_capstyle='butt',zorder=5)
        ax.text(x0+bar+0.012*w,y0,'10 \u00c5',ha='left',va='center',fontsize=FS_BLK,color='k',zorder=5)
    except Exception as e: print('no scale bar:',e)
    return im.shape,fs[0]

BOT_W=[1.12,0.95,0.93]   # width ratios of the bottom row: (c), (d) render, legend
def hide_offview_ticklabels(f):
    """Hide labels of tick objects outside the view interval (never drawn, but matplotlib keeps them visible with stale
    positions, which the text-overlap check would report, e.g. '1.350' above a 1.33 y-limit)."""
    for ax in f.axes:
        for axis in (ax.xaxis,ax.yaxis):
            lo,hi=sorted(axis.get_view_interval()); tol=1e-9*max(abs(hi-lo),1e-12)
            for tk in axis.get_major_ticks()+axis.get_minor_ticks():
                if tk.get_loc() is None or not (lo-tol<=tk.get_loc()<=hi+tol):
                    tk.label1.set_visible(False); tk.label2.set_visible(False)
def finish(f,name):
    f.canvas.draw(); hide_offview_ticklabels(f); ov=find_overlapping_text(f); print(name,'overlaps:',ov)
    f.savefig(OUT+name+'.pdf')
    if os.environ.get('FIG_PNG_DIR'): f.savefig(os.environ['FIG_PNG_DIR']+'/'+name+'.png',dpi=220)
    plt.close(f); return ov

def fig(kind):
    dcm=kind=='dcm'
    # review round 1: no legend strip under the figure; bottom row = (c) | (d) render, moved left | two-column legend in the freed space
    f=plt.figure(figsize=(7,4.75),constrained_layout=True); g=GridSpec(2,1,figure=f,height_ratios=[1,0.98])
    top=g[0].subgridspec(1,2,width_ratios=[1.3,1]); bot=g[1].subgridspec(1,3,width_ratios=BOT_W)
    have=bool(glob.glob(DATA+'renders/*'+('dcm' if dcm else 'aco')+'*box*.png'))
    d_anchor='W'
    ta=top[0,0].subgridspec(1,2,wspace=0.08,width_ratios=[1,1.25]); a=f.add_subplot(ta[0,0]); aj=f.add_subplot(ta[0,1],sharey=a)   # (a): CHARMM/MLpot | JAX-MD
    b=f.add_subplot(top[0,1]); c=f.add_subplot(bot[0,0] if have else bot[0,:2]); d=f.add_subplot(bot[0,1]); lg=f.add_subplot(bot[0,2])
    info={}
    if dcm:
        info['dens']=density(a,'dcm_a_density.csv',1.316,'experiment',50,(1.10,1.345)); info['dens_jx']=density_jaxmd(aj,'dcm',1.316,100)   # JAX-MD: 100 ps discarded (slower initial densification)
        R=load('dcm_b_rdf.csv'); off={'g_CC':0,'g_ClCl':2.4,'g_HCl':4.8}; lab={'g_CC':'C--C','g_ClCl':'Cl--Cl','g_HCl':'H--Cl'}; pk={}
        for k,o in off.items():
            for m,cl,ls,nm in (('mlmm_nvt',ML,'-','ML/MM'),('cgenff_nvt',MM,'--','CGenFF')):
                sel=lambda x:x['model']==m; r=col(R,'r_A',sel); y=col(R,k,sel); e=col(R,'se_'+k[2:],sel)
                b.plot(r,y+o,color=cl,ls=ls,lw=0.7,label=nm if k=='g_CC' else None); b.fill_between(r,y+o-e,y+o+e,color=cl,alpha=0.25,lw=0)
                lo,hi=(3.0,6.0) if k=='g_CC' else ((3.0,5.0) if k=='g_ClCl' else (2.2,3.6))
                p=first_peak(r,y,lo,hi); pk[(k,nm)]=p; b.plot(*[p[0]],p[1]+o,'v',color=cl,ms=2.5,mew=0)
            for m,cl,lab_ in (('mlmm_npt_s2',ML,'ML/MM (NpT)'),('cgenff_npt',MM,'CGenFF (NpT)')):   # NpT RDFs (one replica each): extra traces
                sel=lambda x,m=m:x['model']==m; r=col(R,'r_A',sel); y=col(R,k,sel)
                if len(r): b.plot(r,y+o,color=cl,ls=(0,(1,1.2)),lw=0.6,alpha=0.85,label=lab_ if k=='g_CC' else None,zorder=1)
            b.axhline(1+o,color='0.7',lw=0.4)
            info.setdefault('pk',{})[k]=(pk[(k,'ML/MM')],pk[(k,'CGenFF')])
            draw_ref(b,'dcm',{'g_CC':'dcm_cc.csv','g_ClCl':'dcm_clcl.csv','g_HCl':'dcm_hcl.csv'}[k],o,*((3.0,6.0) if k=='g_CC' else ((3.0,5.0) if k=='g_ClCl' else (2.2,3.6))),info,k)
        for k,o in off.items(): draw_glyph(b,'dcm',k,10.6,o+1.78)
        b.set_xlim(2,12); b.set_ylim(-0.1,7.6); b.set_xlabel('r (Å)'); b.set_ylabel('g(r) + offset'); grid(b)
        for k,o in off.items():
            (rm,gm),(rc,gc)=info['pk'][k]
            # in the gap to the right of the plateau, not across the peak
            rp=info.get('ref_pk',{}).get(k); rl=f"\nRMC Ref. {rp[0]:.2f} Å, {rp[1]:.2f}" if rp else ''
            block(b,12.2,o+1.0,[(lab[k],'0.1'),(f'ML/MM {rm:.2f} Å, {gm:.2f}',ML),(f'CGenFF {rc:.2f} Å, {gc:.2f}',MM)]
                  +([(f'RMC Ref. {rp[0]:.2f} Å, {rp[1]:.2f}',K)] if rp else []),va='center',fs=FS_BLK)
        info['b2']=b2(c,'dcm_c_B2.csv','exp_NagahamaHirata1970_corr','experiment',None)
        rr=render_panel(d,'*dcm*box*.png')
    else:
        info['dens']=density(a,'aco_a_density.csv',0.7847,'experiment',20,(0.68,0.845)); info['dens_jx']=density_jaxmd(aj,'aco',0.7847,20)
        ACO_PAIRS=[('C(O)-C(O)','C(O)--C(O)',0.0,3.0,6.0),('O-H(methyl)','O--H(methyl)',2.4,1.8,3.6),('O-O','O--O',4.8,3.0,6.5)]
        ML_=np.load(DATA+'analysis/figure_uq_audit/data/rdf_blocks_ml.npz'); CG_=np.load(DATA+'analysis/figure_uq_audit/data/rdf_blocks_cg.npz')
        for k,nm,o,lo,hi in ACO_PAIRS:
            if f'ml_ACO_{k}_g' not in ML_.files or f'cg_ACO_{k}_g' not in CG_.files: continue
            for D_,tg,cl,ls,mn in ((ML_,'ml',ML,'-','ML/MM'),(CG_,'cg',MM,'--','CGenFF')):
                r=D_[f'{tg}_ACO_r']; y=D_[f'{tg}_ACO_{k}_g']; e=D_[f'{tg}_ACO_{k}_se']
                b.plot(r,y+o,color=cl,ls=ls,lw=0.7,label=mn if k=='C(O)-C(O)' else None); b.fill_between(r,y+o-e,y+o+e,color=cl,alpha=0.25,lw=0)
                p=first_peak(r,y,lo,hi); i=np.argmin(abs(r-p[0])); info.setdefault('pk',{})[(k,mn)]=(p[0],p[1],e[i])
                b.plot([p[0]],[p[1]+o],'v',color=cl,ms=2.5,mew=0)
            b.axhline(1+o,color='0.7',lw=0.4)
            pm=info['pk'][(k,'ML/MM')]; pc=info['pk'][(k,'CGenFF')]
            draw_ref(b,'aco',{'C(O)-C(O)':'aco_cc.csv','O-H(methyl)':'aco_oh.csv','O-O':'aco_oo.csv'}[k],o,lo,hi,info,k)
        # pictogram + peak block inside the panel, in the empty band above each trace's long-range plateau (r >= 6 A)
        for k,_,o,_,_ in ACO_PAIRS: draw_glyph(b,'aco',k,10.6,o+1.78)   # as DCM: above the plateau, right end
        print('aco rdf peaks',info['pk'])
        b.set_xlabel('r (Å)'); b.set_ylabel('g(r) + offset'); b.set_xlim(1.5,12); b.set_ylim(-0.1,ACO_PAIRS[-1][2]+3.4); grid(b)
        for k,nm,o,lo,hi in ACO_PAIRS:
            pm=info['pk'][(k,'ML/MM')]; pc=info['pk'][(k,'CGenFF')]
            rp=info.get('ref_pk',{}).get(k); rl=''
            # block centred in the gap between this pair's plateau (o+1) and the next pair's plateau (o+2.4+1)
            block(b,12.2,o+1.0,[(nm,'0.1'),(f'ML/MM {pm[0]:.2f} Å, {pm[1]:.2f}',ML),(f'CGenFF {pc[0]:.2f} Å, {pc[1]:.2f}',MM)]
                  +([((f'Ref. {rp[0]:.2f} Å, {rp[1]:.2f}' if rp[0] is not None else f'Ref. no max. < {rp[1]:.1f} Å'),K)] if rp else []),va='center',fs=FS_BLK)   # outside the axes, as DCM
        info['b2']=b2(c,'aco_c_B2.csv','exp_LemmonSpan2006_EOS','experiment',None,exp2=('exp_NagahamaHirata1970_corr','Nagahama–Hirata corr.','NH corr.'))
        rr=render_panel(d,'*aco*box*.png')
    for ax,s in zip((a,b,c),'abc'): tag(ax,'('+s+')')
    # (a) right sub-axis: JAX-MD. Shared y; own x-range; engine names as sub-axis titles; mean +- SE block bottom right
    plt.setp(aj.get_yticklabels(),visible=False); aj.set_xlabel('t (ps)'); grid(aj)
    from matplotlib.ticker import FuncFormatter,MaxNLocator
    from matplotlib.ticker import MultipleLocator
    st_=250 if dcm else 200; aj.xaxis.set_major_locator(MultipleLocator(st_)); aj.xaxis.set_minor_locator(MultipleLocator(st_/(5 if dcm else 2))); aj.xaxis.set_major_formatter(FuncFormatter(lambda v,p:'' if abs(v)<1e-9 else f'{v:g}'))   # '0' would touch the left sub-axis' last label
    jx=info.get('dens_jx')
    for ax_,t_,c_ in ((a,'CHARMM/MLpot',ML),(aj,'JAX-MD',JX)): ax_.set_title(t_,fontsize=FS_BLK,color=c_,pad=2.5)   # engine per sub-axis
    if jx:
        block(aj,0.97,0.03,[(l_,JX) for l_ in jx['txt'].split('\n')]+[(f'expt {(1.316 if dcm else 0.7847):.4f}',K)],ha='right',va='bottom',coords='axes',box=True,lh=1.2,in_layout=False)
        aj.plot([],[],color=JX,lw=1.4,label='ML/MM, JAX-MD')
    if rr:
        d.set_anchor(d_anchor); tag(d,'(d)'); sh=rr[0]; px=sh[1]   # render hugs (c)
        info['render']=rr[1]
    else:
        d.set_axis_off()
    h,l=a.get_legend_handles_labels(); h2,l2=c.get_legend_handles_labels(); hj,lj=aj.get_legend_handles_labels(); h=h+hj; l=l+lj
    hh=[];ll=[]
    for x,y in list(zip(h,l))+list(zip(h2,l2))+list(zip(*b.get_legend_handles_labels())):
        y='ML/MM' if y=='ML/MM pyCHARMM' else y   # legend keeps the short engine name (text blocks say pyCHARMM)
        if y not in ll: hh.append(x); ll.append(y)
    rh,rl=repeats_legend_handles(ML)   # explains the bands of panel (a)
    hh+=rh; ll+=['(a) replicas','(a) replica mean',r'(a) $\pm$1 SD',r'(a) $\pm$SE of mean','(a) equilibration']
    ll=[{'RMC (neutron+X-ray), Ref.':'RMC fit\n(neutron+X-ray)','RMC fit to neutron+X-ray F(Q), Pothoczki 2010':'RMC fit to\nneutron+X-ray F(Q)\n(Pothoczki 2010)','Ref. (neutron diffraction + model), Ref.':'Ref. (diffr.\n+ model)','EPSR fit to neutron data (McLain 2006)':'EPSR fit to\nneutron data\n(McLain 2006)'}.get(x,x) for x in ll]
    # column 1 = series, column 2 = the (a) conventions (legend fills column-wise); pad column 1 with blank entries if shorter
    from matplotlib.patches import Patch
    # column-wise fill, balanced: the series run on into column 2 above the (a) conventions when column 1 is full
    nr=(len(ll)+1)//2; blank=Patch(fc='none',ec='none',lw=0)
    if len(ll)%2: hh.append(blank); ll.append('')
    lg.set_axis_off()
    leg=lg.legend(hh,ll,loc='center',ncol=2,frameon=False,handlelength=1.8,columnspacing=0.8,handletextpad=0.5,labelspacing=0.55,borderaxespad=0.0,fontsize=7.4)
    for hd,tx in zip(leg.legend_handles,leg.get_texts()):   # label text in the colour of its series (identity by colour)
        try: col_=hd.get_color() if hasattr(hd,'get_color') else hd.get_facecolor()
        except Exception: col_=K
        if hasattr(hd,'get_hatch') and hd.get_hatch(): col_='0.4'
        if not isinstance(col_,str):
            col_=tuple(col_[:3]) if len(col_) else K
        tx.set_color(col_)
    return f,info
if __name__=='__main__':
    for kind,name in (('dcm','fig05_dcm'),('aco','fig06_acetone')):
        f,info=fig(kind); finish(f,name); print(kind,info)

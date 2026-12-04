"""Controlled extension of Perdomo et al. (2020); see README for scope.
Run with a Python containing numpy/scipy/pandas/matplotlib, or pass
--packages path/to/local/packages. Raw credit CSV is supplied separately.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import argparse, sys, json, time, hashlib
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--data',required=True)
parser.add_argument('--packages')
parser.add_argument('--out',default=str(Path(__file__).parent))
parser.add_argument('--seeds',type=int,default=3)
parser.add_argument('--rounds',type=int,default=80)
parser.add_argument('--penalize-bias',action='store_true',help='Regularize intercept as in the displayed full-vector paper objective')
args=parser.parse_args()
if args.packages: sys.path.insert(0,args.packages)
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize._numdiff import approx_derivative
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
S=np.array([0,5,7])

def response(X,theta,eps):
    z=X.copy()
    e=np.broadcast_to(np.asarray(eps),(len(X),))
    z[:,S]-=e[:,None]*theta[S]
    return z

def fg(theta,X,y,lam):
    scores=X@theta
    reg=theta.copy()
    if not args.penalize_bias: reg[-1]=0
    f=np.mean(np.logaddexp(0,scores)-y*scores)+lam/2*(reg@reg)
    g=X.T@(expit(scores)-y)/len(y)+lam*reg
    return f,g

def fit(X,y,lam,start=None):
    theta=np.zeros(X.shape[1]) if start is None else start.copy()
    reg=np.ones(X.shape[1])
    if not args.penalize_bias: reg[-1]=0
    for k in range(200):
        f,g=fg(theta,X,y,lam)
        if not np.isfinite(f) or not np.all(np.isfinite(g)):
            raise RuntimeError('Nonfinite objective or gradient')
        if np.max(np.abs(g))<1e-11: break
        p=expit(X@theta)
        h=X.T@((p*(1-p))[:,None]*X)/len(y)+lam*np.diag(reg)
        step=np.linalg.solve(h,g)
        # Near the solution, objective differences reach floating-point noise.
        # A gradient-improving Newton correction avoids Armijo stagnation.
        if np.max(np.abs(g))<1e-6:
            candidate=theta-step
            f_new,g_new=fg(candidate,X,y,lam)
            if f_new<=f+1e-12 and np.max(np.abs(g_new))<np.max(np.abs(g)):
                theta=candidate
                continue
        rate=1.
        while rate>1e-12:
            new=theta-rate*step
            if fg(new,X,y,lam)[0]<=f-1e-4*rate*(g@step): break
            rate*=.5
        if rate<=1e-12: break
        theta=new
    f,g=fg(theta,X,y,lam)
    if not np.isfinite(f) or not np.all(np.isfinite(theta)) or not np.all(np.isfinite(g)):
        raise RuntimeError('Nonfinite optimizer result')
    if np.max(np.abs(g))>1e-9:
        raise RuntimeError(f'Inner optimization inaccurate: {np.max(np.abs(g))}')
    return theta,float(np.max(np.abs(g)))

raw=pd.read_csv(args.data,index_col=0)
assert raw.shape==(150000,11),raw.shape
assert set(raw.SeriousDlqin2yrs.unique())=={0,1}
clean=raw.dropna()
features=clean.drop(columns='SeriousDlqin2yrs')
A=features.to_numpy(dtype=float)
# Exactly the upstream order: standardize complete cases before balancing.
A=(A-A.mean(axis=0))/A.std(axis=0)
A=np.column_stack([A,np.ones(len(A))])
yall=clean.SeriousDlqin2yrs.to_numpy(dtype=float)
idx=np.r_[np.flatnonzero(yall==1),np.flatnonzero(yall==0)[:10000]]
idx=idx[np.random.RandomState(0).permutation(len(idx))]
X=A[idx]; y=yall[idx]; n=len(y)
# Paper appendix G uses 1000/n; released notebook uses 1/n. Use paper value.
lam=1000/n
base,base_grad=fit(X,y,lam)
probe=base*.7
numeric=approx_derivative(lambda t:fg(t,X,y,lam)[0],probe,method='3-point').ravel()
gradient_error=float(np.max(np.abs(numeric-fg(probe,X,y,lam)[1])))
assert gradient_error<1e-7,gradient_error
assert np.array_equal(response(X,base,1.),response(X,base,np.ones(n)))
# Check directly against authors' unmodified response routine, if available.
upstream=Path(args.data).parent
upstream_response_error=None
if (upstream/'strategic.py').exists():
    sys.path.insert(0,str(upstream))
    from strategic import best_response
    upstream_response_error=float(np.max(np.abs(response(X,base,1.)-best_response(X,base,1.,S))))
    assert upstream_response_error==0
again,grad=fit(X,y,lam,base)
assert np.linalg.norm(again-base)<1e-8

checks={'rows_raw':len(raw),'complete_cases':len(clean),'population_n':n,
        'positives':int(y.sum()),'strategic_features':[features.columns[i] for i in S],
        'lambda':lam,'gradient_max_error':gradient_error,'upstream_response_max_error':upstream_response_error,
        'zero_response_retraining_gap':float(np.linalg.norm(again-base)),
        'baseline_loss':float(fg(base,X,y,0)[0]),'baseline_accuracy':float(np.mean((X@base>0)==y)),
        'data_sha256':hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        'rounds':args.rounds,'seeds':args.seeds,'penalize_bias':args.penalize_bias}
(out/'checks.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks),flush=True)
records=[]; summary=[]; maxgrad=0.; begin=time.time()
for seed in range(args.seeds):
    perm=np.random.default_rng(seed+2026).permutation(n)
    for epsilon in [0.,.01,1.,10.,30.,100.,300.,1000.]:
        for fraction in [1.,.5,.25]:
            mask=np.zeros(n,dtype=bool); mask[perm[:round(n*fraction)]]=True
            eps=np.zeros(n); eps[mask]=epsilon/mask.mean()
            assert abs(eps.mean()-epsilon)<1e-9
            theta=base.copy(); traj=[]
            for t in range(args.rounds+1):
                Z=response(X,theta,eps)
                scores=Z@theta
                losses=np.logaddexp(0,scores)-y*scores
                new,g=fit(Z,y,lam,theta); maxgrad=max(maxgrad,g)
                gap=float(np.linalg.norm(new-theta))
                row={'seed':seed,'epsilon':epsilon,'fraction':fraction,'round':t,
                     'gap':gap,'loss':float(losses.mean()),'accuracy':float(np.mean((scores>0)==y)),
                     'active_loss':float(losses[mask].mean()),
                     'inactive_loss':float(losses[~mask].mean()) if (~mask).any() else float('nan'),
                     'theta_norm':float(np.linalg.norm(theta)),'inner_gradient':g}
                records.append(row); traj.append(row)
                theta=new
            last=traj[-1].copy(); last['tail_max_gap']=max(z['gap'] for z in traj[-10:])
            last['converged']=last['tail_max_gap']<1e-6
            summary.append(last)
            print(f'seed={seed} eps={epsilon:g} p={fraction:g} loss={last["loss"]:.5f} gap={gap:.2g} time={time.time()-begin:.1f}s',flush=True)
    # Intermediate save survives interruption.
    pd.DataFrame(records).to_csv(out/'trajectories.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)

df=pd.DataFrame(records); end=pd.DataFrame(summary)
checks['max_inner_gradient']=maxgrad
(out/'checks.json').write_text(json.dumps(checks,indent=2))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={1.:'#2563eb',.5:'#e87924',.25:'#15966c'}
fig,axs=plt.subplots(1,3,figsize=(13,3.7),layout='constrained')
for ax,e in zip(axs,[1.,30.,300.]):
    for p in colors:
        d=df[(df.epsilon==e)&(df.fraction==p)].groupby('round').gap.mean()
        ax.semilogy(d.index,np.maximum(d.to_numpy(),1e-12),color=colors[p],label=f'{p:.0%} respond')
    ax.set(title=f'Mean response = {e:g}',xlabel='Retraining round',ylabel='Fixed-point residual ||G(theta)-theta||')
axs[0].legend(); fig.suptitle('Same mean response, different response concentration')
fig.savefig(out/'convergence.png',dpi=180); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for p in colors:
    d=end[end.fraction==p].groupby('epsilon')
    for ax,col in zip(axs,['loss','accuracy']):
        avg=d[col].mean(); sd=d[col].std().fillna(0)
        ax.plot(avg.index,avg,'o-',color=colors[p],label=f'{p:.0%} respond')
        ax.fill_between(avg.index,avg-sd,avg+sd,color=colors[p],alpha=.15)
        ax.set_xscale('symlog',linthresh=1)
        ax.set(xlabel='Mean response strength',ylabel='Log loss' if col=='loss' else 'Accuracy')
axs[0].legend();fig.suptitle('Deployed performance at final round (bands: assignment-seed SD)')
fig.savefig(out/'performance.png',dpi=180);plt.close(fig)
agg=end.groupby(['epsilon','fraction']).agg(loss=('loss','mean'),loss_sd=('loss','std'),
accuracy=('accuracy','mean'),tail_max_gap=('tail_max_gap','max'),converged_runs=('converged','sum')).reset_index()
agg.to_csv(out/'aggregate.csv',index=False)
print(agg.to_string(index=False),flush=True)

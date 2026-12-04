import os,sys,ast,json,hashlib
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
home=Path(__file__).resolve().parent.parent;work=home.parent.parent/'work/heterogeneity';dest=home/'extension/validation';dest.mkdir(exist_ok=True)
sys.path.insert(0,str(work/'packages'))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import root,minimize
raw=pd.read_csv(work/'cs-training.csv',index_col=0).dropna();f=raw.drop(columns='SeriousDlqin2yrs')
x=f.to_numpy(float);yall=raw.SeriousDlqin2yrs.to_numpy(float);x=(x-x.mean(0))/x.std(0)
ix=np.r_[np.flatnonzero(yall==1),np.flatnonzero(yall==0)[:10000]];ix=ix[np.random.RandomState(0).permutation(len(ix))]
X=np.column_stack([x[ix],np.ones(len(ix))]);y=yall[ix];n,d=X.shape;lam=1000/n;S=[0,5,7]
ns=dict(np=np,expit=expit,root=root,minimize=minimize,X=X,y=y,n=n,d=d,lam=lam,S=S,calls=0,maxgrad=0.)
tree=ast.parse((home/'audit_experiments.py').read_text())
exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'independent','exec'),ns)
base=ns['solve_logit'](X,np.zeros(d));margin=X@base
k=round(.25*n);k1=round(k*y.mean());k0=k-k1
pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
masks={}
for name,high in [('high_risk_within_label',True),('low_risk_within_label',False)]:
 mask=np.zeros(n,dtype=bool)
 for ids,kc in [(pos,k1),(neg,k0)]:
  order=ids[np.argsort(margin[ids],kind='stable')]
  if high:order=order[::-1]
  mask[order[:kc]]=True
 masks[name]=mask
for seed in range(12):
 rng=np.random.default_rng(2026+seed);mask=np.zeros(n,dtype=bool)
 mask[np.r_[rng.permutation(pos)[:k1],rng.permutation(neg)[:k0]]]=True
 masks[f'stratified_random_{seed}']=mask
folder=home/'extension/label_matched';summary=pd.read_csv(folder/'summary.csv');tr=pd.read_csv(folder/'trajectories.csv')
assert len(summary)==98
assert not summary.duplicated(['assignment','mu']).any()
assert summary.assignment.nunique()==14
assert set(summary.mu)=={0,1,2,5,10,20,30}
rows=[]
for rec in summary.itertuples():
 mask=masks[rec.assignment]
 assert mask.sum()==4589 and y[mask].sum()==2089
 ei=mask*rec.mu/(mask.mean())
 assert abs(ei.mean()-rec.mu)<1e-12
 assert abs(np.mean(ei**2)-rec.coefficient_m2)<1e-10
 assert abs(np.mean(ei*y)-rec.coefficient_label_moment)<1e-12
 assert hashlib.sha256(np.sort(ei).tobytes()).hexdigest()==rec.histogram_sha256
 expected_joint=str((int(sum(mask&(y==1))),int(sum(mask&(y==0))),int(sum(~mask&(y==1))),int(sum(~mask&(y==0)))))
 assert expected_joint==rec.joint_counts
 path=tr[(tr.assignment==rec.assignment)&(tr.mu==rec.mu)].sort_values('round')
 assert len(path)==rec.updates
 assert abs(path.gap.iloc[-10:].max()-rec.tail_gap)<1e-12
 assert abs(path.loss.iloc[-10:].mean()-rec.tail_loss)<1e-12
 endpoint=np.load(folder/f'endpoint_{rec.assignment}_{rec.mu:g}.npz')
 t=endpoint['theta'];prev=endpoint['theta_prev'];fp=endpoint['fixed_point']
 assert np.isfinite(t).all() and np.isfinite(prev).all()
 # Independent loss-equation optimizer, one-step checks only, not a full rerun.
 nextt=ns['solve_logit'](ns['shift'](t,ei),np.zeros(d))
 nextprev=ns['solve_logit'](ns['shift'](prev,ei),np.zeros(d))
 fixed_err=float(np.linalg.norm(nextt-t));cycle_err=float(np.linalg.norm(nextt-prev))
 replay_previous=float(np.linalg.norm(nextprev-t))
 if rec.outcome=='fixed':assert fixed_err<1e-6
 if rec.outcome=='two_cycle':assert cycle_err<1e-7
 assert replay_previous<1e-7
 if rec.mu==0:assert max(np.linalg.norm(t-base),np.linalg.norm(prev-base))<1e-10
 z={'assignment':rec.assignment,'mu':rec.mu,'outcome':rec.outcome,'fixed_residual_independent':fixed_err,
    'two_cycle_residual_independent':cycle_err,'previous_to_current_independent':replay_previous}
 rows.append(z)
pd.DataFrame(rows).to_csv(dest/'label_matched_audit.csv',index=False)
print('All 98 joint-histogram, count, endpoint, zero-response and saved-tail checks passed.')
print(pd.DataFrame(rows)[pd.DataFrame(rows).mu==2].to_string(index=False))
print('Final outcome counts:',summary.groupby(['mu','outcome']).size().to_string())

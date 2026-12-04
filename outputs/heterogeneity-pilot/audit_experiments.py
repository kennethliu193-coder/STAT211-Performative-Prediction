"""Independent audit implementation. Does not import the pilot solver or response.
Snapshots hashes; reads original CSV independently; uses scipy root on convex
logistic score equations and cross-checks against sklearn L-BFGS. Writes only
audit/ outputs, preserving earlier evidence. See audit/report.html.
"""
import os,sys,json,hashlib,time
from pathlib import Path
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
home=Path(__file__).resolve().parent
work=home.parent.parent/'work'/'heterogeneity'
sys.path.insert(0,str(work/'packages'))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import root, minimize
from sklearn.linear_model import LogisticRegression
out=home/'audit';out.mkdir(exist_ok=True)
manifest={str(p.relative_to(home)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in home.rglob('*') if p.is_file() and 'audit' not in p.parts and
          '__pycache__' not in p.parts and p.suffix in ['.py','.csv','.json','.html','.tex','.txt']}
if not (out/'pre_audit_manifest.json').exists():
    (out/'pre_audit_manifest.json').write_text(json.dumps(manifest,indent=2))
rawpath=work/'cs-training.csv'
sha=hashlib.sha256(rawpath.read_bytes()).hexdigest()
assert sha==json.loads((home/'upstream/data-source.json').read_text())['sha256']
raw=pd.read_csv(rawpath,index_col=0)
data=raw.loc[raw.notna().all(axis=1)]
col=[c for c in data if c!='SeriousDlqin2yrs']
xx=data[col].to_numpy(float);labels=data['SeriousDlqin2yrs'].to_numpy(float)
xx=(xx-xx.mean(0))/xx.std(0,ddof=0)
idx=np.concatenate((np.flatnonzero(labels==1),np.flatnonzero(labels==0)[:10000]))
idx=idx[np.random.RandomState(0).permutation(len(idx))]
X=np.column_stack((xx[idx],np.ones(len(idx))));y=labels[idx]
n,d=X.shape;lam=1000/n;S=[0,5,7]

def shift(t,e):
    # Independently construct the full shift using a padded strategic vector.
    v=np.zeros(d);v[S]=t[S]
    return X-np.outer(e,v)

calls=0;maxgrad=0.
def solve_logit(Z,start,penalty_bias=True,reference=False):
    global calls,maxgrad
    original=Z
    if not penalty_bias:
        # Exact reparameterization for the free intercept removes conditioning
        # caused by large common feature translations; it changes no objective.
        center=Z[:,:-1].mean(axis=0)
        Z=Z.copy();Z[:,:-1]-=center
        start=start.copy();start[-1]+=center@start[:-1]
    penalty=np.ones(d);penalty[-1]=1. if penalty_bias else 0.
    def equations(t):return Z.T@(expit(Z@t)-y)/n+lam*penalty*t
    def hessian(t):
        p=expit(Z@t)
        return (Z.T*(p*(1-p)))@Z/n+np.diag(lam*penalty)
    sol=root(equations,start,jac=hessian,method='hybr',options={'xtol':1e-10})
    t=sol.x;g=float(max(abs(equations(t))))
    if g>1e-9:
        def objective(t):return np.mean(np.logaddexp(0,Z@t)-y*(Z@t))+lam/2*np.sum(penalty*t*t)
        sol2=minimize(objective,start,jac=equations,hess=hessian,method='trust-exact',
                      options={'gtol':1e-11,'maxiter':1000})
        t=sol2.x;g=float(max(abs(equations(t))))
    for _ in range(5):
        if g<1e-12:break
        candidate=t-np.linalg.solve(hessian(t),equations(t))
        newg=float(max(abs(equations(candidate))))
        if newg>=g:break
        t=candidate;g=newg
    if not penalty_bias:
        t=t.copy();t[-1]-=center@t[:-1]
        g=float(max(abs(original.T@(expit(original@t)-y)/n+lam*penalty*t)))
    if g>1e-9:raise RuntimeError(('independent fit not accurate',g,sol.message))
    maxgrad=max(maxgrad,g);calls+=1
    return t

def assign(seed,p,mu):
    active=np.zeros(n,dtype=bool)
    active[np.random.default_rng(2026+seed).permutation(n)[:round(n*p)]]=True
    return active*mu/active.mean()

base=solve_logit(X,np.zeros(d));baseline_loss=float(np.mean(np.logaddexp(0,X@base)-y*(X@base)))
assert abs(baseline_loss-json.loads((home/'paper-setting/checks.json').read_text())['baseline_loss'])<1e-8
# Strong independent reference: sklearn solves a full-vector L2 logistic model
# by treating the intercept column as an ordinary penalized feature.
references=[]
for mu,p in [(0.,1.),(30.,1.),(30.,.25),(100.,.25)]:
    Z=shift(base,assign(0,p,mu));candidate=solve_logit(Z,base)
    ref=LogisticRegression(C=1/(n*lam),fit_intercept=False,solver='lbfgs',tol=1e-11,max_iter=3000)
    ref.fit(Z,y);t=ref.coef_[0]
    def value(t):return float(np.mean(np.logaddexp(0,Z@t)-y*(Z@t))+lam/2*(t@t))
    err=abs(value(t)-value(candidate))
    references.append({'mu':mu,'p':p,'objective_difference':err,'parameter_difference':float(np.linalg.norm(t-candidate))})
    assert err<1e-9
(out/'reference_solver_checks.json').write_text(json.dumps(references,indent=2))
print('Independent baseline and sklearn checks passed',flush=True)

# Matched replay of every pilot trajectory for 100 updates, then compare only
# jointly saved rounds 0..100 (the saved last row includes one diagnostic update).
pilot_checks=[];starttime=time.time()
existing=out/'pilot_replay_comparison.csv'
if existing.exists():pilot_checks=pd.read_csv(existing).to_dict('records')
completed={(z['setting'],int(z['seed']),float(z['mu']),float(z['p'])) for z in pilot_checks}
for setting,penalty_bias in [('paper-setting',True),('code-setting',False)]:
    saved=pd.read_csv(home/setting/'trajectories.csv')
    baseline=solve_logit(X,np.zeros(d),penalty_bias)
    for seed in range(3):
        for mu in [0.,.01,1.,10.,30.,100.,300.,1000.]:
            for p in [1.,.5,.25]:
                if (setting,seed,mu,p) in completed:continue
                ei=assign(seed,p,mu);t=baseline.copy();records=[]
                for k in range(101):
                    Z=shift(t,ei);scores=Z@t
                    new=solve_logit(Z,t,penalty_bias)
                    records.append([float(np.linalg.norm(new-t)),float(np.mean(np.logaddexp(0,scores)-y*scores)),float(np.mean((scores>0)==y))])
                    t=new
                old=saved[(saved.seed==seed)&(saved.epsilon==mu)&(saved.fraction==p)].sort_values('round')
                vals=old[['gap','loss','accuracy']].to_numpy()
                diff=np.max(abs(np.array(records)-vals),axis=0)
                pilot_checks.append({'setting':setting,'seed':seed,'mu':mu,'p':p,
                    'max_gap_difference':diff[0],'max_loss_difference':diff[1],'max_accuracy_difference':diff[2],
                    'tail_loss_difference':float(abs(np.mean(np.array(records)[-10:,1])-vals[-10:,1].mean()))})
        print(f'Pilot replay {setting} seed {seed}; elapsed {time.time()-starttime:.1f}s',flush=True)
        pd.DataFrame(pilot_checks).to_csv(out/'pilot_replay_comparison.csv',index=False)

# Phase 2: independently replay ALL 36 conditions at mu=30, plus near-boundary
# and strong-feedback controls at seeds 0,5,11. Uncertain remains uncertain.
old=pd.read_csv(home/'phase2/robustness.csv');comp=[]
conditions=[(s,p,30.) for s in range(12) for p in [1.,.5,.25]]
conditions += [(s,p,mu) for s in [0,5,11] for p in [1.,.5,.25] for mu in [15.,20.,25.,40.,60.,100.]]
for seed,p,mu in conditions:
    ei=assign(seed,p,mu);t=base.copy();history=[t.copy()];gaps=[];twogaps=[];outcome='budget'
    for k in range(300):
        tnew=solve_logit(shift(t,ei),t)
        gaps.append(float(np.linalg.norm(tnew-t)))
        twogaps.append(float(np.linalg.norm(tnew-history[-2])) if len(history)>1 else np.nan)
        history.append(tnew.copy());t=tnew
        if k>=25 and max(gaps[-10:])<1e-6:outcome='fixed';break
        if k>=40 and min(gaps[-10:])>1e-4 and max(twogaps[-10:])<1e-7:outcome='two_cycle';break
    row=old[(old.seed==seed)&(old.p==p)&(old.epsilon==mu)].iloc[0]
    comp.append({'seed':seed,'p':p,'mu':mu,'old_outcome':row.outcome,'new_outcome':outcome,
                 'old_updates':int(row.updates),'new_updates':k+1,'tail_max_gap':max(gaps[-10:]),
                 'tail_max_two_gap':max(twogaps[-10:]),'saved_rho':row.rho})
    if len(comp)%9==0:
        print(f'Phase-2 independent replay {len(comp)}/{len(conditions)}; elapsed {time.time()-starttime:.1f}s',flush=True)
        pd.DataFrame(comp).to_csv(out/'phase2_replay_comparison.csv',index=False)
pd.DataFrame(comp).to_csv(out/'phase2_replay_comparison.csv',index=False)

# Independent finite-difference map derivative at fixed points, with several h.
deriv=[];thresholds=[]
P=np.diag(np.isin(np.arange(d),S).astype(float))
def fixed_root(e,initial):
    def F(t):
        Z=shift(t,e);return Z.T@(expit(Z@t)-y)/n+lam*t
    sol=root(F,initial,method='hybr',options={'xtol':1e-10})
    if max(abs(F(sol.x)))>1e-9:raise RuntimeError('Fixed point root failed')
    return sol.x
def analytic_J(t,e):
    Z=shift(t,e);pr=expit(Z@t);r=pr-y;w=pr*(1-pr)
    H=(Z.T*w)@Z/n+lam*np.eye(d)
    B=-np.mean(e*r)*P-np.outer(Z.T@(e*w)/n,P@t)
    return -np.linalg.solve(H,B)
for seed,p,mu in [(0,.25,20.),(0,.5,30.),(5,.25,40.),(11,1.,100.)]:
    ei=assign(seed,p,mu);t=fixed_root(ei,base);J=analytic_J(t,ei)
    for h in [1e-3,1e-4,1e-5]:
        Jnum=np.empty((d,d))
        for j in range(d):
            delta=np.zeros(d);delta[j]=h
            plus=solve_logit(shift(t+delta,ei),t);minus=solve_logit(shift(t-delta,ei),t)
            Jnum[:,j]=(plus-minus)/(2*h)
        deriv.append({'seed':seed,'p':p,'mu':mu,'h':h,'max_element_error':float(np.max(abs(Jnum-J))),
                       'rho_numeric':float(max(abs(np.linalg.eigvals(Jnum)))),'rho_analytic':float(max(abs(np.linalg.eigvals(J))))})
# Validate every saved boundary bracket, independently solving its endpoints.
for row in pd.read_csv(home/'phase2/threshold_brackets.csv').itertuples():
    if row.status!='crossing_bracketed':continue
    vals=[]
    for mu in [row.threshold_lower,row.threshold_upper]:
        ei=assign(row.seed,row.p,mu);t=fixed_root(ei,base);J=analytic_J(t,ei)
        vals.append(float(max(abs(np.linalg.eigvals(J)))))
    thresholds.append({'seed':row.seed,'p':row.p,'rho_lower':vals[0],'rho_upper':vals[1],
                       'bracket_valid':bool(vals[0]<1<vals[1])})
    assert vals[0]<1<vals[1]
pd.DataFrame(deriv).to_csv(out/'independent_jacobian_checks.csv',index=False)
pd.DataFrame(thresholds).to_csv(out/'independent_threshold_checks.csv',index=False)
summary={'data_sha256':sha,'rows_raw':len(raw),'rows_complete':len(data),'population_n':n,
         'baseline_loss':baseline_loss,'independent_inner_solves':calls,'max_inner_gradient':maxgrad,
         'pilot_trajectories_replayed':len(pilot_checks),'phase2_conditions_replayed':len(comp),
         'threshold_brackets_verified':len(thresholds),'elapsed_seconds':time.time()-starttime}
(out/'independent_rerun_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)

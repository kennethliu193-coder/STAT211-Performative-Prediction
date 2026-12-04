"""Extend independent replay to all 396 phase-2 conditions; retain old labels."""
import os,sys,ast,json
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
home=Path(__file__).resolve().parent;work=home.parent.parent/'work'/'heterogeneity';out=home/'audit'
sys.path.insert(0,str(work/'packages'))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import root,minimize
raw=pd.read_csv(work/'cs-training.csv',index_col=0).dropna()
feat=raw.drop(columns='SeriousDlqin2yrs').to_numpy(float);yall=raw.SeriousDlqin2yrs.to_numpy(float)
feat=(feat-feat.mean(0))/feat.std(0)
indices=np.r_[np.flatnonzero(yall==1),np.flatnonzero(yall==0)[:10000]]
indices=indices[np.random.RandomState(0).permutation(len(indices))]
X=np.column_stack([feat[indices],np.ones(len(indices))]);y=yall[indices];n,d=X.shape;lam=1000/n;S=[0,5,7]
namespace=dict(np=np,expit=expit,root=root,minimize=minimize,X=X,y=y,n=n,d=d,lam=lam,S=S,calls=0,maxgrad=0.)
tree=ast.parse((home/'audit_experiments.py').read_text())
exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'audit', 'exec'),namespace)
solve,shift,assign=[namespace[k] for k in ['solve_logit','shift','assign']]
base=solve(X,np.zeros(d));old=pd.read_csv(home/'phase2/robustness.csv')
comparison=pd.read_csv(out/'phase2_replay_comparison.csv').to_dict('records')
done={(int(z['seed']),float(z['p']),float(z['mu'])) for z in comparison}
for seed in range(12):
    for p in [1.,.5,.25]:
        for mu in [0.,5.,10.,15.,20.,25.,30.,40.,60.,80.,100.]:
            if (seed,p,mu) in done:continue
            ei=assign(seed,p,mu);theta=base.copy();history=[theta.copy()];gaps=[];gaps2=[];label='budget'
            for t in range(300):
                updated=solve(shift(theta,ei),theta)
                gaps.append(float(np.linalg.norm(updated-theta)))
                gaps2.append(float(np.linalg.norm(updated-history[-2])) if len(history)>1 else float('nan'))
                history.append(updated.copy());theta=updated
                if t>=25 and max(gaps[-10:])<1e-6:label='fixed';break
                if t>=40 and min(gaps[-10:])>1e-4 and max(gaps2[-10:])<1e-7:label='two_cycle';break
            row=old[(old.seed==seed)&(old.p==p)&(old.epsilon==mu)].iloc[0]
            comparison.append({'seed':seed,'p':p,'mu':mu,'old_outcome':row.outcome,'new_outcome':label,
                               'old_updates':int(row.updates),'new_updates':t+1,'tail_max_gap':max(gaps[-10:]),
                               'tail_max_two_gap':max(gaps2[-10:]),'saved_rho':row.rho})
    pd.DataFrame(comparison).to_csv(out/'phase2_replay_comparison.csv',index=False)
    print(f'Completed assignment {seed}; replayed {len(comparison)}/396 total',flush=True)
df=pd.DataFrame(comparison)
assert len(df)==396 and not df.duplicated(['seed','p','mu']).any()
summary={'conditions':len(df),'old_counts':df.old_outcome.value_counts().to_dict(),
         'audited_counts':df.new_outcome.value_counts().to_dict(),'classification_changes':int((df.old_outcome!=df.new_outcome).sum()),
         'new_inner_solves':namespace['calls'],'max_gradient_additional':namespace['maxgrad']}
(out/'full_phase2_rerun_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)

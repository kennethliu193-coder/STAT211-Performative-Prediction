"""Longer, tighter solves for prespecified unresolved strong-feedback examples.
Seeds 0 (original assignment) and 5 (largest observed p=.5 crossing among
the first six assignments) are diagnostics, not another random-sample estimate.
"""
import os,sys,ast,types,json
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
out=Path(__file__).resolve().parent;work=out.parent.parent.parent/'work'/'heterogeneity'
sys.path.insert(0,str(work/'packages'));sys.path.insert(0,str(work))
import numpy as np
from scipy.special import expit
from data_prep import load_data
np.random.seed(0);X,y,_=load_data(str(work/'cs-training.csv'));n,d=X.shape;lam=1000/n
ns={'np':np,'expit':expit,'args':types.SimpleNamespace(penalize_bias=True),'S':np.array([0,5,7])}
tree=ast.parse((out.parent/'run_pilot.py').read_text())
exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'pilot','exec'),ns)
fit,response,fg=[ns[k] for k in ['fit','response','fg']]
def precise_fit(Z,start):
    th,_=fit(Z,y,lam,start)
    before=fg(th,Z,y,lam)[0]
    for _ in range(4):
        f,g=fg(th,Z,y,lam)
        if max(abs(g))<1e-12:break
        pr=expit(Z@th);H=Z.T@((pr*(1-pr))[:,None]*Z)/n+lam*np.eye(d)
        th-=np.linalg.solve(H,g)
    f,g=fg(th,Z,y,lam)
    assert f<=before+1e-12
    assert max(abs(g))<1e-10
    return th,float(max(abs(g)))
base,_=precise_fit(X,np.zeros(d));results=[]
for seed in [0,5]:
    perm=np.random.default_rng(2026+seed).permutation(n)
    for p in [.5,.25]:
        mask=np.zeros(n,dtype=bool);mask[perm[:round(n*p)]]=True;ei=100*mask/mask.mean()
        th=base.copy();hist=[th.copy()];gaps=[];gaps2=[];maxgrad=0
        for k in range(1000):
            new,g=precise_fit(response(X,th,ei),th);maxgrad=max(maxgrad,g)
            gaps.append(float(np.linalg.norm(new-th)))
            gaps2.append(float(np.linalg.norm(new-hist[-2])) if len(hist)>1 else float('nan'))
            hist.append(new.copy());th=new
        z={'seed':seed,'p':p,'epsilon':100,'updates':1000,
           'tail20_min_single_step':min(gaps[-20:]),'tail20_max_single_step':max(gaps[-20:]),
           'tail20_max_two_step':max(gaps2[-20:]),'max_inner_gradient':maxgrad}
        results.append(z);print(json.dumps(z),flush=True)
        (out/'longrun_precision_checks.json').write_text(json.dumps(results,indent=2))

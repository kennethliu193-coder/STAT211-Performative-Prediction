"""Independent optimizer/preprocessing checks and long-run diagnostic."""
import os,sys,json,ast,types
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
root=Path(__file__).resolve().parent
work=root.parent.parent/'work'/'heterogeneity'
sys.path.insert(0,str(work/'packages'))
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
sys.path.insert(0,str(work))
from data_prep import load_data
np.random.seed(0)
X,y,_=load_data(str(work/'cs-training.csv'))
ns={'np':np,'expit':expit,'args':types.SimpleNamespace(penalize_bias=True),'S':np.array([0,5,7])}
tree=ast.parse((root/'run_pilot.py').read_text())
functions=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[])
exec(compile(functions,'run_pilot.py','exec'),ns)
fit,response,fg=[ns[k] for k in ['fit','response','fg']]
lam=1000/len(y)
theta,_=fit(X,y,lam)
other=minimize(lambda t:fg(t,X,y,lam),np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',
               options={'gtol':1e-10,'ftol':1e-14,'maxiter':1000})
check={'independent_optimizer_loss_difference':float(abs(fg(theta,X,y,lam)[0]-other.fun)),
       'independent_optimizer_parameter_difference':float(np.linalg.norm(theta-other.x)),
       'upstream_preprocessing_n':len(y),'lbfgs_success':bool(other.success)}
assert check['independent_optimizer_loss_difference']<1e-9
# Use upstream-preprocessed X to verify equality with the pilot's baseline metrics.
pilot=json.loads((root/'paper-setting'/'checks.json').read_text())
check['upstream_preprocessing_baseline_loss_difference']=float(abs(fg(theta,X,y,0)[0]-pilot['baseline_loss']))
assert check['upstream_preprocessing_baseline_loss_difference']<1e-10
perm=np.random.default_rng(2026).permutation(len(y))
long=[]
for eps,p in [(30.,.25),(100.,.5)]:
    mask=np.zeros(len(y),dtype=bool);mask[perm[:round(len(y)*p)]]=True
    ei=mask*eps/mask.mean()
    state=theta.copy();history=[state.copy()];gaps=[];losses=[]
    for t in range(501):
        z=response(X,state,ei)
        losses.append(fg(state,z,y,0)[0])
        new,_=fit(z,y,lam,state)
        gaps.append(float(np.linalg.norm(new-state)));history.append(new.copy());state=new
    result={'epsilon':eps,'fraction':p,'rounds':500,'tail20_min_residual':min(gaps[-20:]),
            'tail20_max_residual':max(gaps[-20:]),
            'tail20_max_two_step_distance':max(float(np.linalg.norm(history[k]-history[k-2])) for k in range(len(history)-20,len(history))),
            'tail20_mean_loss':float(np.mean(losses[-20:]))}
    long.append(result);print(json.dumps(result),flush=True)
check['long_run_diagnostics']=long
(root/'validation.json').write_text(json.dumps(check,indent=2))
print(json.dumps(check),flush=True)

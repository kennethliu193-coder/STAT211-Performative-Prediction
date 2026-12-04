"""Cold-start fixed point validation, corrected-solver comparison, toy checks."""
import os,sys,ast,types,json
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
home=Path(__file__).resolve().parent;work=home.parent.parent/'work'/'heterogeneity';out=home/'audit'
sys.path.insert(0,str(work/'packages'))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import root,minimize
raw=pd.read_csv(work/'cs-training.csv',index_col=0).dropna()
features=raw.drop(columns='SeriousDlqin2yrs').to_numpy(float);labels=raw.SeriousDlqin2yrs.to_numpy(float)
features=(features-features.mean(0))/features.std(0)
indices=np.r_[np.flatnonzero(labels==1),np.flatnonzero(labels==0)[:10000]]
indices=indices[np.random.RandomState(0).permutation(len(indices))]
X=np.column_stack([features[indices],np.ones(len(indices))]);y=labels[indices];n,d=X.shape;lam=1000/n;S=[0,5,7]
ns=dict(np=np,expit=expit,root=root,minimize=minimize,X=X,y=y,n=n,d=d,lam=lam,S=S,
        P=np.diag(np.isin(np.arange(d),S).astype(float)),calls=0,maxgrad=0.)
tree=ast.parse((home/'audit_experiments.py').read_text())
exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'audit', 'exec'),ns)
solve,shift,assign,fixed,Jfun=[ns[k] for k in ['solve_logit','shift','assign','fixed_root','analytic_J']]
base=solve(X,np.zeros(d));rows=[]
prod=dict(np=np,expit=expit,args=types.SimpleNamespace(penalize_bias=True),S=np.array(S))
tree=ast.parse((home/'run_pilot.py').read_text())
exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'production', 'exec'),prod)
for seed in [0,5,11]:
    for p in [1.,.5,.25]:
        for mu in [30.,100.]:
            e=assign(seed,p,mu);t=fixed(e,base);Z=shift(t,e)
            stationarity=float(max(abs(Z.T@(expit(Z@t)-y)/n+lam*t)))
            cold=solve(Z,np.zeros(d))
            cold_res=float(np.linalg.norm(cold-t))
            prodcold,g=prod['fit'](Z,y,lam,np.zeros(d))
            production_diff=float(np.linalg.norm(prodcold-cold))
            rows.append({'seed':seed,'p':p,'mu':mu,'stationarity_inf':stationarity,
                         'independent_cold_start_residual':cold_res,'corrected_production_parameter_difference':production_diff,
                         'production_gradient':g})
            assert cold_res<1e-7 and production_diff<1e-7 and stationarity<1e-9
pd.DataFrame(rows).to_csv(out/'cold_start_and_corrected_solver_checks.csv',index=False)
# Independent scalar checks without calling the saved toy functions.
from scipy.optimize import brentq
toy=[]
for A in [1.,1.1,2.]:
    for beta in [.5,2.,4.]:
        critical=4*A**3/beta**2
        for factor in [.25,.8,1.2,4.]:
            m=factor*critical;fixed_scalar=brentq(lambda t:A*t+m*t**3-beta,0,beta/A)
            deriv=-2*m*fixed_scalar**2/(A+m*fixed_scalar**2)
            assert (abs(deriv)<1)==(factor<1)
            cycle_error=None
            if factor>1:
                delta=np.sqrt(beta**2/A**2-4*A/m)
                lo,hi=(beta/A-delta)/2,(beta/A+delta)/2
                G=lambda t:beta/(A+m*t*t)
                cycle_error=max(abs(G(lo)-hi),abs(G(hi)-lo))
                assert cycle_error<1e-10
                numerical_multiplier=(-2*beta*m*lo/(A+m*lo*lo)**2)*(-2*beta*m*hi/(A+m*hi*hi)**2)
                assert abs(numerical_multiplier-4*A**3/(m*beta**2))<1e-10
            toy.append({'A':A,'beta':beta,'relative_second_moment':factor,'fixed_derivative':deriv,'cycle_error':cycle_error})
(out/'independent_toy_grid.json').write_text(json.dumps(toy,indent=2))
print('18 cold-start/production checks and 36 independent scalar parameter checks passed.',flush=True)
from sklearn.linear_model import LogisticRegression
free=[]
prod['args'].penalize_bias=False
for mu,p in [(0.,1.),(30.,1.),(30.,.25),(100.,.25),(1000.,1.),(1000.,.25)]:
    e=assign(0,p,mu);Z=shift(base,e)
    t=solve(Z,np.zeros(d),False)
    model=LogisticRegression(C=1/(n*lam),fit_intercept=True,solver='lbfgs',tol=1e-11,max_iter=3000)
    model.fit(Z[:,:-1],y);r=np.r_[model.coef_[0],model.intercept_[0]]
    objective=lambda v:float(np.mean(np.logaddexp(0,Z@v)-y*(Z@v))+lam/2*(v[:-1]@v[:-1]))
    err=abs(objective(t)-objective(r))
    assert err<1e-8
    fixed_prod,pg=prod['fit'](Z,y,lam,np.zeros(d))
    prod_lossdiff=abs(objective(fixed_prod)-objective(t))
    assert prod_lossdiff<1e-9
    free.append({'mu':mu,'p':p,'objective_difference':err,'parameter_difference':float(np.linalg.norm(t-r)),
                 'production_objective_difference':prod_lossdiff,'production_gradient':pg})
(out/'free_intercept_sklearn_checks.json').write_text(json.dumps(free,indent=2))
print('Six free-intercept sklearn and corrected-production checks passed.',flush=True)

"""Phase 2: fixed-population assignment robustness and local stability analysis.
Uses the checked pilot loss/optimizer, and upstream data preprocessing.
No network or raw-data redistribution. See phase2/README.txt.
"""
import os,sys,json,ast,types,time,argparse
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
parser=argparse.ArgumentParser()
parser.add_argument('--seeds',type=int,default=12)
parser.add_argument('--rounds',type=int,default=300)
args=parser.parse_args()
root=Path(__file__).resolve().parent
work=root.parent.parent/'work'/'heterogeneity'
out=root/'phase2';out.mkdir(exist_ok=True)
sys.path.insert(0,str(work/'packages'));sys.path.insert(0,str(work))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import root as find_root
from scipy.optimize._numdiff import approx_derivative
from data_prep import load_data
np.random.seed(0);X,y,_=load_data(str(work/'cs-training.csv'))
n,d=X.shape;lam=1000/n;S=np.array([0,5,7]);P=np.diag(np.isin(np.arange(d),S).astype(float))
ns={'np':np,'expit':expit,'args':types.SimpleNamespace(penalize_bias=True),'S':S}
tree=ast.parse((root/'run_pilot.py').read_text())
exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'pilot','exec'),ns)
fit,response,fg=[ns[k] for k in ['fit','response','fg']]
base,_=fit(X,y,lam)

def quantities(theta,ei):
    Z=response(X,theta,ei);pr=expit(Z@theta);r=pr-y;weight=pr*(1-pr)
    F=Z.T@r/n+lam*theta
    H=Z.T@(weight[:,None]*Z)/n+lam*np.eye(d)
    # Cross derivative of training gradient wrt deployed model, holding candidate fixed.
    B=-np.mean(ei*r)*P-np.outer(Z.T@(ei*weight)/n,P@theta)
    return F,H,B

def solve_fixed(ei,start):
    cache={}
    def get(t):
        key=t.tobytes()
        if cache.get('key')!=key:cache.update(key=key,q=quantities(t,ei))
        return cache['q']
    sol=find_root(lambda t:get(t)[0],start,jac=lambda t:get(t)[1]+get(t)[2],tol=1e-10)
    F,H,B=quantities(sol.x,ei)
    if np.max(abs(F))>1e-8:raise RuntimeError(('fixed root inaccurate',sol.message,np.max(abs(F))))
    J=-np.linalg.solve(H,B);ev=np.linalg.eigvals(J);lead=ev[np.argmax(abs(ev))]
    # Cold-start retraining avoids a tautological zero from warm-start tolerance.
    fitted,grad=fit(response(X,sol.x,ei),y,lam,np.zeros(d))
    residual=float(np.linalg.norm(fitted-sol.x))
    if residual>1e-6:raise RuntimeError(('root not fixed',residual))
    return sol.x,J,lead,residual

checks={};rows=[];traces=[];boundaries=[];starttime=time.time();maxgrad=0
grid=[0.,5.,10.,15.,20.,25.,30.,40.,60.,80.,100.]
for seed in range(args.seeds):
    perm=np.random.default_rng(2026+seed).permutation(n)
    for p in [1.,.5,.25]:
        mask=np.zeros(n,dtype=bool);mask[perm[:round(n*p)]]=True
        unit=mask.astype(float)/mask.mean()
        fp=base.copy();previous=None;first_unstable=None
        for eps in grid:
            ei=eps*unit
            fp,J,lead,fp_residual=solve_fixed(ei,fp)
            rho=float(abs(lead))
            if seed==0 and eps==20. and p==.25:
                F,H,B=quantities(fp,ei)
                numerical_F=approx_derivative(lambda t:quantities(t,ei)[0],fp,method='3-point')
                numerical_G=approx_derivative(lambda t:fit(response(X,t,ei),y,lam,fp)[0],fp,method='3-point',abs_step=1e-4)
                checks['stationarity_jacobian_max_error']=float(np.max(abs(numerical_F-(H+B))))
                checks['retraining_jacobian_max_error']=float(np.max(abs(numerical_G-J)))
                assert checks['stationarity_jacobian_max_error']<1e-6
                assert checks['retraining_jacobian_max_error']<1e-4
            state=base.copy();hist=[state.copy()];stat=[];stop='budget'
            for t in range(args.rounds):
                Z=response(X,state,ei);loss=fg(state,Z,y,0)[0]
                new,g=fit(Z,y,lam,state);maxgrad=max(maxgrad,g)
                gap=float(np.linalg.norm(new-state));gap2=float(np.linalg.norm(new-hist[-2])) if len(hist)>1 else float('nan')
                z={'round':t,'gap':gap,'gap2':gap2,'loss':float(loss),'distance_to_root':float(np.linalg.norm(state-fp))}
                stat.append(z)
                if seed==0 and eps in [20.,30.,100.]:traces.append({'seed':seed,'p':p,'epsilon':eps,**z})
                hist.append(new.copy());state=new
                if t>=25 and max(z['gap'] for z in stat[-10:])<1e-6:
                    stop='fixed';break
                if t>=40 and min(z['gap'] for z in stat[-10:])>1e-4 and max(z['gap2'] for z in stat[-10:])<1e-7:
                    stop='two_cycle';break
            last=stat[-10:]
            row={'seed':seed,'p':p,'epsilon':eps,'rho':rho,'leading_real':float(lead.real),
                 'leading_imag':float(lead.imag),'root_residual':fp_residual,
                 'stationarity_inf':float(np.max(np.abs(quantities(fp,ei)[0]))),
                 'outcome':stop,'updates':len(stat),
                 'tail_max_gap':max(z['gap'] for z in last),'tail_mean_loss':float(np.mean([z['loss'] for z in last])),
                 'tail_max_gap2':max(z['gap2'] for z in last),'root_norm':float(np.linalg.norm(fp))}
            rows.append(row)
            if rho>1 and first_unstable is None and previous is not None:
                first_unstable=(previous[0],eps,previous[1].copy(),fp.copy())
            previous=(eps,fp.copy())
        if first_unstable is not None:
            lo,hi,lowfp,highfp=first_unstable
            for k in range(12):
                mid=(lo+hi)/2
                midfp,mJ,mlead,mres=solve_fixed(mid*unit,(lowfp+highfp)/2)
                if abs(mlead)<1:lo,lowfp=mid,midfp
                else:hi,highfp=mid,midfp
            _,_,upperlead,_=solve_fixed(hi*unit,highfp)
            boundaries.append({'seed':seed,'p':p,'threshold_lower':lo,'threshold_upper':hi,
                               'leading_real_at_upper':float(upperlead.real),'leading_imag_at_upper':float(upperlead.imag),
                               'status':'crossing_bracketed'})
        else:boundaries.append({'seed':seed,'p':p,'threshold_lower':100.,'threshold_upper':float('nan'),
                                 'status':'no_crossing_in_grid'})
        print(f'seed={seed} p={p} finished; elapsed {time.time()-starttime:.1f}s',flush=True)
        pd.DataFrame(rows).to_csv(out/'robustness.csv',index=False)
        pd.DataFrame(boundaries).to_csv(out/'thresholds.csv',index=False)
        pd.DataFrame(traces).to_csv(out/'representative_trajectories.csv',index=False)
checks.update(seeds=args.seeds,round_budget=args.rounds,mean_response_grid=grid,
              population_n=n,lambda_value=lam,penalize_intercept=True,max_inner_gradient=maxgrad,
              n_trajectories=len(rows),elapsed_seconds=time.time()-starttime)
(out/'checks.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks),flush=True)
print(pd.DataFrame(boundaries).groupby('p').threshold_lower.agg(['min','median','max']).to_string(),flush=True)

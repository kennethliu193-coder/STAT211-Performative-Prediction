"""Shared numerical core for the fixed-histogram response-assignment extension.
Full L2 penalty including the intercept; matches the audited primary variant.
"""
import os,sys
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
HOME=Path(__file__).resolve().parent.parent
WORK=HOME.parent.parent/'work'/'heterogeneity'
sys.path.insert(0,str(WORK/'packages'))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import root,minimize
S=np.array([0,5,7])

def load_population():
    data=pd.read_csv(WORK/'cs-training.csv',index_col=0).dropna()
    a=data.drop(columns='SeriousDlqin2yrs').to_numpy(float)
    y=data.SeriousDlqin2yrs.to_numpy(float)
    a=(a-a.mean(0))/a.std(0)
    indices=np.r_[np.flatnonzero(y==1),np.flatnonzero(y==0)[:10000]]
    indices=indices[np.random.RandomState(0).permutation(len(indices))]
    return np.column_stack([a[indices],np.ones(len(indices))]),y[indices]

def response(X,theta,e):
    v=np.zeros(X.shape[1]);v[S]=theta[S]
    return X-np.outer(e,v)

def fit(Z,y,lam,start):
    n,d=Z.shape
    def g(t):return Z.T@(expit(Z@t)-y)/n+lam*t
    def h(t):
        pr=expit(Z@t)
        return (Z.T*(pr*(1-pr)))@Z/n+lam*np.eye(d)
    sol=root(g,start,jac=h,method='hybr',options={'xtol':1e-10})
    t=sol.x;err=float(max(abs(g(t))))
    if not np.isfinite(t).all() or err>1e-7:
        def f(v):
            score=Z@v
            return np.mean(np.logaddexp(0,score)-y*score)+lam/2*(v@v)
        opt=minimize(f,start,jac=g,method='L-BFGS-B',options={'gtol':1e-11,'ftol':1e-14,'maxiter':3000})
        t=opt.x;err=float(max(abs(g(t))))
    for _ in range(6):
        if err<1e-12:break
        new=t-np.linalg.solve(h(t),g(t));ne=float(max(abs(g(new))))
        if ne>=err:break
        t=new;err=ne
    if not np.isfinite(t).all() or err>1e-9:raise RuntimeError(('Inner root inaccurate',err))
    return t,err

def stationarity(theta,X,y,e,lam):
    Z=response(X,theta,e);pr=expit(Z@theta);w=pr*(1-pr);n,d=X.shape
    F=Z.T@(pr-y)/n+lam*theta
    H=(Z.T*w)@Z/n+lam*np.eye(d)
    P=np.diag(np.isin(np.arange(d),S).astype(float))
    B=-np.mean(e*(pr-y))*P-np.outer(Z.T@(e*w)/n,P@theta)
    return F,H,B

def fixed_point(X,y,e,lam,start):
    cache={}
    def get(t):
        if cache.get('key')!=t.tobytes():cache.update(key=t.tobytes(),q=stationarity(t,X,y,e,lam))
        return cache['q']
    sol=root(lambda t:get(t)[0],start,jac=lambda t:get(t)[1]+get(t)[2],options={'xtol':1e-10})
    F,H,B=stationarity(sol.x,X,y,e,lam)
    error=float(max(abs(F)))
    if error>1e-9:return None,None,None,error
    J=-np.linalg.solve(H,B);ev=np.linalg.eigvals(J);lead=ev[np.argmax(abs(ev))]
    cold,_=fit(response(X,sol.x,e),y,lam,np.zeros(X.shape[1]))
    if np.linalg.norm(cold-sol.x)>1e-7:raise RuntimeError('Cold-start fixed-point check failed')
    return sol.x,J,lead,error

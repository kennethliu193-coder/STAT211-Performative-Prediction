import os,sys,ast,json
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
cwd=Path.cwd();work=cwd/'work'/'heterogeneity';dest=cwd/'work'/'innovation_diagnostics'
sys.path.insert(0,str(work/'packages'))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import root,minimize
from scipy.stats import spearmanr,pearsonr
raw=pd.read_csv(work/'cs-training.csv',index_col=0).dropna()
f=raw.drop(columns='SeriousDlqin2yrs');x=f.to_numpy(float);yall=raw.SeriousDlqin2yrs.to_numpy(float)
x=(x-x.mean(0))/x.std(0)
ix=np.r_[np.flatnonzero(yall==1),np.flatnonzero(yall==0)[:10000]]
ix=ix[np.random.RandomState(0).permutation(len(ix))]
X=np.column_stack([x[ix],np.ones(len(ix))]);y=yall[ix];n,d=X.shape;S=[0,5,7];lam=1000/n
ns=dict(np=np,expit=expit,root=root,minimize=minimize,X=X,y=y,n=n,d=d,S=S,lam=lam,calls=0,maxgrad=0.)
tree=ast.parse((cwd/'outputs/heterogeneity-pilot/audit_experiments.py').read_text())
exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'audited','exec'),ns)
t=ns['solve_logit'](X,np.zeros(d));prob=expit(X@t);res=prob-y;w=prob*(1-prob)
H=X.T@(w[:,None]*X)/n+lam*np.eye(d)
lev=w*np.einsum('ij,ij->i',X@np.linalg.inv(H),X)
strategic_norm=np.sum(X[:,S]**2,axis=1)
scores={
 'label':y,'predicted_default':prob,'margin':X@t,'abs_margin':np.abs(X@t),
 'residual':res,'abs_residual':np.abs(res),'curvature':w,
 'strategic_norm2':strategic_norm,'curvature_strategic_norm2':w*strategic_norm,
 'leverage':lev,'revolving_utilization':X[:,0],'credit_lines':X[:,5],'real_estate_loans':X[:,7],
 'feature_norm2':np.sum(X[:,:-1]**2,axis=1)}
th=pd.read_csv(cwd/'outputs/heterogeneity-pilot/phase2/threshold_brackets.csv')
rows=[];P=np.diag(np.isin(np.arange(d),S).astype(float))
for seed in range(12):
 perm=np.random.default_rng(2026+seed).permutation(n)
 for p in [.25,.5]:
  mask=np.zeros(n,dtype=bool);mask[perm[:round(n*p)]]=True
  threshold=th[(th.seed==seed)&(th.p==p)].iloc[0]
  row={'seed':seed,'p':p,'threshold':(threshold.threshold_lower+threshold.threshold_upper)/2}
  for key,val in scores.items():row[key]=val[mask].mean()
  row['residual_label_balance']=float(res[mask].mean())
  # Linear-in-mu retraining Jacobian evaluated at baseline; not a certified bound.
  gain=np.linalg.solve(H,res[mask].mean()*P+np.outer(np.mean((w[:,None]*X)[mask],axis=0),P@t))
  row['baseline_small_feedback_gain']=float(max(abs(np.linalg.eigvals(gain))))
  rows.append(row)
df=pd.DataFrame(rows);df.to_csv(dest/'assignment_metrics.csv',index=False)
corr=[]
for p in [.25,.5]:
 z=df[df.p==p]
 for key in list(scores)+['baseline_small_feedback_gain']:
  s=spearmanr(z[key],z.threshold);r=pearsonr(z[key],z.threshold)
  corr.append({'p':p,'metric':key,'spearman_rho':float(s.statistic),'spearman_p_unadjusted':float(s.pvalue),'pearson_r':float(r.statistic)})
c=pd.DataFrame(corr);c.to_csv(dest/'correlations_descriptive.csv',index=False)
for p in [.25,.5]:
 print('\np=',p)
 print(c[c.p==p].assign(abs=lambda z:abs(z.spearman_rho)).sort_values('abs',ascending=False).head(8).to_string(index=False))
print('baseline',t.tolist())
print('feature names',[f.columns[j] for j in S])
print('metric ranges',df.groupby('p')[['label','residual','curvature','strategic_norm2','leverage','baseline_small_feedback_gain']].agg(['min','max']).to_string())
controls=[]
for p in [.25,.5]:
 k=round(n*p);k1=round(k*y.mean());k0=k-k1
 for seed in range(12):
  rng=np.random.default_rng(2026+seed)
  masks={}
  for mode in ['stratified_random','within_label_high_risk','within_label_low_risk']:
   mask=np.zeros(n,dtype=bool)
   for label,kc in [(0,k0),(1,k1)]:
    eligible=np.flatnonzero(y==label)
    if mode=='stratified_random':chosen=rng.permutation(eligible)[:kc]
    elif mode=='within_label_high_risk':chosen=eligible[np.argsort(prob[eligible],kind='stable')[-kc:]]
    else:chosen=eligible[np.argsort(prob[eligible],kind='stable')[:kc]]
    mask[chosen]=True
   row={'p':p,'seed':seed,'mode':mode,'responders':int(mask.sum()),'responding_label1':int(y[mask].sum()),
        'residual_mean':float(res[mask].mean()),'probability_mean':float(prob[mask].mean())}
   controls.append(row)
pd.DataFrame(controls).to_csv(dest/'proposed_control_metrics.csv',index=False)
print('Stratified control residual ranges:',pd.DataFrame(controls).groupby(['p','mode']).residual_mean.agg(['min','max']).to_string())

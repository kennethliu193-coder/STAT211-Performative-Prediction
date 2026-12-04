"""Prespecified screen: change only WHO receives a fixed susceptibility list.
No labels are used directly to sort groups. Baseline margin uses the fitted
baseline model; this is not an externally validated policy or causal claim.
"""
from alignment_core import *
import json,time,hashlib
out=Path(__file__).resolve().parent/'screen';out.mkdir(exist_ok=True)
X,y=load_population();n,d=X.shape;lam=1000/n
base,_=fit(X,y,lam,np.zeros(d));margin=X@base
p=.25;count=round(n*p);actual_p=count/n
ordering={
 'high_baseline_score':np.argsort(margin,kind='stable')[::-1],
 'low_baseline_score':np.argsort(margin,kind='stable'),
 'near_boundary':np.argsort(abs(margin),kind='stable'),
 'far_from_boundary':np.argsort(abs(margin),kind='stable')[::-1]}
for seed in range(6):ordering[f'random_{seed}']=np.random.default_rng(2026+seed).permutation(n)
plan={'question':'Does response-data assignment change RRM stability when the entire susceptibility histogram is fixed?',
      'p':p,'actual_p':actual_p,'responders':count,'n':n,'means':[0.,10.,20.,30.,60.,100.],
      'assignments':list(ordering),'round_budget':300,'lambda':lam,
      'scores_fixed_before_screen':True,'note':'Exploratory screen; not a public preregistration. All assignments and strengths retained.'}
(out/'analysis_plan.json').write_text(json.dumps(plan,indent=2))
traces=[];summary=[];maxg=0.;begin=time.time()
for name,order in ordering.items():
    mask=np.zeros(n,dtype=bool);mask[order[:count]]=True
    previous_root=base.copy()
    for mu in plan['means']:
        e=mask*mu/actual_p
        assert abs(e.mean()-mu)<1e-10
        assert abs(np.mean(e*e)-mu*mu/actual_p)<1e-8
        hist=np.sort(e)
        histogram_hash=hashlib.sha256(hist.tobytes()).hexdigest()
        theta=base.copy();path=[theta.copy()];gaps=[];twogaps=[];label='budget';losses=[]
        for t in range(300):
            Z=response(X,theta,e);scores=Z@theta
            loss=float(np.mean(np.logaddexp(0,scores)-y*scores));losses.append(loss)
            new,g=fit(Z,y,lam,theta);maxg=max(maxg,g)
            gap=float(np.linalg.norm(new-theta));gap2=float(np.linalg.norm(new-path[-2])) if len(path)>1 else np.nan
            gaps.append(gap);twogaps.append(gap2)
            traces.append({'assignment':name,'mu':mu,'round':t,'gap':gap,'gap2':gap2,'loss':loss})
            path.append(new.copy());theta=new
            if t>=25 and max(gaps[-10:])<1e-6:label='fixed';break
            if t>=40 and min(gaps[-10:])>1e-4 and max(twogaps[-10:])<1e-7:label='two_cycle';break
        fp,J,lead,err=fixed_point(X,y,e,lam,previous_root)
        if fp is not None:previous_root=fp
        z={'assignment':name,'mu':mu,'outcome':label,'updates':t+1,'tail_gap':max(gaps[-10:]),
           'tail_gap2':max(twogaps[-10:]),'mean_e':e.mean(),'second_moment_e':np.mean(e*e),
           'histogram_sha256':histogram_hash,'cov_e_margin':float(np.mean((e-mu)*(margin-margin.mean()))),
           'responder_margin_mean':float(margin[mask].mean()),'responder_positive_rate':float(y[mask].mean()),
           'traced_branch_rho_not_necessarily_attractor':float(abs(lead)) if fp is not None else np.nan,
           'leading_real':float(lead.real) if fp is not None else np.nan,'root_gradient':err,
           'tail_loss':float(np.mean(losses[-10:]))}
        summary.append(z)
        pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
        pd.DataFrame(traces).to_csv(out/'trajectories.csv',index=False)
        print(f'{name} mu={mu:g} {label} gap={z["tail_gap"]:.3g} traced_rho={z["traced_branch_rho_not_necessarily_attractor"]:.3g} elapsed={time.time()-begin:.1f}s',flush=True)
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(traces).to_csv(out/'trajectories.csv',index=False)
df=pd.DataFrame(summary)
assert df.groupby('mu').histogram_sha256.nunique().max()==1
(out/'checks.json').write_text(json.dumps({'n':n,'conditions':len(df),'max_inner_gradient':maxg,
    'every_mu_has_identical_full_coefficient_histogram':True,'elapsed_seconds':time.time()-begin},indent=2))

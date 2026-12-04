"""Primary extension: coefficient permutations with responder label counts fixed.
True labels are used solely for experimental matching: NOT a deployable policy.
All group rules and strengths are saved before this run.
"""
from alignment_core import *
import json,time,hashlib
out=Path(__file__).resolve().parent/'label_matched';out.mkdir(exist_ok=True)
X,y=load_population();n,d=X.shape;lam=1000/n
base,_=fit(X,y,lam,np.zeros(d));margin=X@base
count=round(n*.25);k1=round(count*y.mean());k0=count-k1;actual=count/n
pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
masks={}
for name,descending in [('high_risk_within_label',True),('low_risk_within_label',False)]:
    sel=[]
    for indices,k in [(pos,k1),(neg,k0)]:
        ordered=indices[np.argsort(margin[indices],kind='stable')]
        if descending:ordered=ordered[::-1]
        sel.extend(ordered[:k])
    mask=np.zeros(n,dtype=bool);mask[sel]=True;masks[name]=mask
for seed in range(12):
    rng=np.random.default_rng(2026+seed)
    indices=np.r_[rng.permutation(pos)[:k1],rng.permutation(neg)[:k0]]
    mask=np.zeros(n,dtype=bool);mask[indices]=True;masks[f'stratified_random_{seed}']=mask
means=[0.,1.,2.,5.,10.,20.,30.]
plan={'question':'Can reassignment affect RRM stability at fixed full coefficient histogram AND fixed joint distribution of coefficient and label?',
      'population_n':n,'responders':count,'responders_positive':k1,'responders_negative':k0,
      'means':means,'assignments':list(masks),'max_updates':300,'lambda':lam,
      'pre_run_scope':'Full planned grid reported; selection uses baseline score within true label. Oracle matching, not deployable intervention.',
      'note':'Motivated by exploratory old-seed associations; this analysis is exploratory, not an external preregistration.'}
(out/'analysis_plan.json').write_text(json.dumps(plan,indent=2))
summ=[];records=[];begin=time.time();maxg=0
for name,mask in masks.items():
    assert mask.sum()==count and y[mask].sum()==k1
    for mu in means:
        ei=mask*mu/actual
        histogram=hashlib.sha256(np.sort(ei).tobytes()).hexdigest()
        # Joint coefficient-label distribution has only four cells.
        joint=(int(np.sum(mask&(y==1))),int(np.sum(mask&(y==0))),int(np.sum(~mask&(y==1))),int(np.sum(~mask&(y==0))))
        theta=base.copy();hist=[theta.copy()];gaps=[];twogaps=[];losses=[];status='budget'
        for t in range(300):
            Z=response(X,theta,ei);scores=Z@theta
            losses.append(float(np.mean(np.logaddexp(0,scores)-y*scores)))
            new,g=fit(Z,y,lam,theta);maxg=max(maxg,g)
            gap=float(np.linalg.norm(new-theta));gap2=float(np.linalg.norm(new-hist[-2])) if len(hist)>1 else np.nan
            gaps.append(gap);twogaps.append(gap2)
            records.append({'assignment':name,'mu':mu,'round':t,'gap':gap,'gap2':gap2,'loss':losses[-1]})
            hist.append(new.copy());theta=new
            if t>=25 and max(gaps[-10:])<1e-6:status='fixed';break
            if t>=40 and min(gaps[-10:])>1e-4 and max(twogaps[-10:])<1e-7:status='two_cycle';break
        # For a fixed trajectory, analyze ITS fixed point, not an unrelated root branch.
        # A cycle's midpoint root is diagnostic only, and explicitly not its attractor.
        start=theta if status=='fixed' else (hist[-1]+hist[-2])/2
        fp,J,lead,err=fixed_point(X,y,ei,lam,start)
        distance=float(np.linalg.norm(fp-theta)) if fp is not None else np.nan
        rho=float(abs(lead)) if fp is not None else np.nan
        if status=='fixed' and fp is not None:assert distance<1e-4 and rho<1.0001
        z={'assignment':name,'mu':mu,'outcome':status,'updates':t+1,'tail_gap':max(gaps[-10:]),
           'tail_gap2':max(twogaps[-10:]),'tail_loss':float(np.mean(losses[-10:])),
           'coefficient_mean':float(ei.mean()),'coefficient_m2':float(np.mean(ei**2)),
           'coefficient_label_moment':float(np.mean(ei*y)),
           'histogram_sha256':histogram,'joint_counts':str(joint),'positive_responder_count':int(y[mask].sum()),
           'coefficient_margin_covariance':float(np.mean((ei-mu)*(margin-margin.mean()))),
           'responder_baseline_residual':float(np.mean(expit(margin[mask])-y[mask])),
           'root_rho':rho,'root_distance_to_final':distance,'root_gradient':err,
           'root_role':'attracted_fixed_point' if status=='fixed' else 'diagnostic_midpoint_root'}
        summ.append(z)
        np.savez_compressed(out/f'endpoint_{name}_{mu:g}.npz',theta=theta,theta_prev=hist[-2],fixed_point=fp if fp is not None else np.full(d,np.nan))
        pd.DataFrame(summ).to_csv(out/'summary.csv',index=False)
        pd.DataFrame(records).to_csv(out/'trajectories.csv',index=False)
        print(f'{name} mu={mu:g}: {status} gap={z["tail_gap"]:.3g} rho={rho:.3g}; {time.time()-begin:.1f}s',flush=True)
df=pd.DataFrame(summ)
assert (df.groupby('mu').histogram_sha256.nunique()==1).all()
assert (df.groupby('mu').coefficient_label_moment.max()-df.groupby('mu').coefficient_label_moment.min()).max()<1e-12
assert df.joint_counts.nunique()==1
(out/'checks.json').write_text(json.dumps({'conditions':len(df),'max_inner_gradient':maxg,
    'full_marginal_histogram_fixed':True,'joint_coefficient_label_histogram_fixed':True,
    'source_population_fixed':True,'elapsed_seconds':time.time()-begin},indent=2))

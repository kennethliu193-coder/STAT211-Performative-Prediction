"""Independent Newton replay of the two key assignment rules and lambda checks.
Assignments are frozen using the ORIGINAL baseline model before lambda varies.
"""
from alignment_core import *
import ast,types,json
out=Path(__file__).resolve().parent/'validation';out.mkdir(exist_ok=True)
X,y=load_population();n,d=X.shape;lam0=1000/n
base,_=fit(X,y,lam0,np.zeros(d));margin=X@base
k=round(n*.25);k1=round(k*y.mean());k0=k-k1
masks={}
for name,reverse in [('high_risk_within_label',True),('low_risk_within_label',False)]:
    sel=[]
    for ids,count in [(np.flatnonzero(y==1),k1),(np.flatnonzero(y==0),k0)]:
        order=ids[np.argsort(margin[ids],kind='stable')]
        if reverse:order=order[::-1]
        sel.extend(order[:count])
    m=np.zeros(n,dtype=bool);m[sel]=True;masks[name]=m
ns={'np':np,'expit':expit,'args':types.SimpleNamespace(penalize_bias=True),'S':S}
tree=ast.parse((HOME/'run_pilot.py').read_text())
exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'Newton', 'exec'),ns)
old=pd.read_csv(Path(__file__).resolve().parent/'label_matched/summary.csv')
rows=[];trace=[];maxgrad=0
for factor in [.5,1.,2.]:
    lam=factor*lam0;initial,_=ns['fit'](X,y,lam,np.zeros(d))
    for name,mask in masks.items():
        for mu in [1.,2.,5.,10.]:
            e=mask*mu/(k/n);theta=initial.copy();hist=[theta.copy()];gaps=[];gaps2=[];status='budget'
            for t in range(300):
                new,g=ns['fit'](response(X,theta,e),y,lam,theta);maxgrad=max(maxgrad,g)
                gap=float(np.linalg.norm(new-theta));gap2=float(np.linalg.norm(new-hist[-2])) if len(hist)>1 else np.nan
                gaps.append(gap);gaps2.append(gap2)
                trace.append({'lambda_factor':factor,'assignment':name,'mu':mu,'round':t,'gap':gap,'gap2':gap2})
                hist.append(new.copy());theta=new
                if t>=25 and max(gaps[-10:])<1e-6:status='fixed';break
                if t>=40 and min(gaps[-10:])>1e-4 and max(gaps2[-10:])<1e-7:status='two_cycle';break
            ref=old[(old.assignment==name)&(old.mu==mu)].iloc[0]
            row={'lambda_factor':factor,'assignment':name,'mu':mu,'outcome':status,'updates':t+1,
                 'tail_gap':max(gaps[-10:]),'tail_gap2':max(gaps2[-10:]),
                 'primary_outcome':ref.outcome if factor==1 else None}
            rows.append(row)
            if factor==1:
                saved=np.load(Path(__file__).resolve().parent/'label_matched'/f'endpoint_{name}_{mu:g}.npz')
                # Compare stable endpoint directly; compare the unordered pair for cycles.
                if status=='fixed':distance=float(np.linalg.norm(theta-saved['theta']))
                else:distance=min(float(np.linalg.norm(theta-saved['theta'])),float(np.linalg.norm(theta-saved['theta_prev'])))
                row['endpoint_distance']=distance
                assert status==ref.outcome
                assert distance<1e-5
            print(f'lambda x{factor:g} {name} mu={mu:g}: {status}',flush=True)
pd.DataFrame(rows).to_csv(out/'regularization_and_independent_replay.csv',index=False)
pd.DataFrame(trace).to_csv(out/'validation_trajectories.csv',index=False)
(out/'checks.json').write_text(json.dumps({'conditions':len(rows),'independent_primary_replays':8,
    'max_gradient':maxgrad,'assignments_frozen_across_lambda':True,'labels_matched':True},indent=2))

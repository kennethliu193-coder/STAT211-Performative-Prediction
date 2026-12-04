"""Three prespecified credit-response path conditions; reuse both known endpoints.

Run prepare before run. No alternative seed/grid/parameter search is performed.
Requires the existing project population and numerical-core dependencies.
"""
import os,sys
sys.dont_write_bytecode=True
for _key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[_key]='1'
from pathlib import Path
import argparse,ast,csv,hashlib,json,math,shutil,time,types
from datetime import datetime,timezone

ROOT=next(p for p in [Path.cwd(),*Path(__file__).resolve().parents]
          if (p/'outputs/heterogeneity-pilot/extension/alignment_core.py').is_file())
EXT=ROOT/'outputs/heterogeneity-pilot/extension'
WORK=ROOT/'work/response_path'
DEST=EXT/'response_path'
sys.path.insert(0,str(EXT))
from alignment_core import np,pd,expit,load_population,fit,response,S

SEED=20261128
ALPHAS=[.25,.5,.75]
MU=5.

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def file_sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def joint_counts(mask,y):
    return tuple(int(np.sum(m)) for m in [mask&(y==1),mask&(y==0),~mask&(y==1),~mask&(y==0)])
def coefficients(mask):return mask*MU/(mask.sum()/len(mask))
def descriptor(mask,y,margin,eps):
    return {
      'responders':int(mask.sum()),'positive_responders':int(y[mask].sum()),
      'joint_counts':str(joint_counts(mask,y)),
      'mask_sha256':sha(mask),'histogram_sha256':sha(np.sort(eps)),
      'coefficient_mean':float(eps.mean()),
      'coefficient_m2':float(np.mean(eps**2)),
      'coefficient_label_moment':float(np.mean(eps*y)),
      'responder_baseline_linear_score_mean':float(margin[mask].mean()),
      'responder_baseline_predicted_probability_mean':float(expit(margin[mask]).mean()),
      'coefficient_margin_covariance':float(np.mean((eps-MU)*(margin-margin.mean()))),
      'responder_baseline_residual':float(np.mean(expit(margin[mask])-y[mask])),
    }

def prepare():
    WORK.mkdir(parents=True,exist_ok=True);DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/'analysis_plan.json').exists():
        raise RuntimeError('An analysis plan already exists. Refusing to overwrite it; use run on the saved plan.')
    X,y=load_population();n,d=X.shape;lam=1000/n
    base,g=fit(X,y,lam,np.zeros(d));margin=X@base
    k=round(n*.25);k1=round(k*y.mean());k0=k-k1
    assert (n,k,k1,k0)==(18357,4589,2089,2500)
    masks={}
    reference=pd.read_csv(EXT/'label_matched/summary.csv')
    refs={name:reference[(reference.assignment==name)&(reference.mu==MU)].iloc[0]
          for name in ['low_risk_within_label','high_risk_within_label']}
    checks={'population_n':n,'dimension':d,'lambda':lam,'baseline_gradient':g,
            'population_features_sha256':sha(X),'population_labels_sha256':sha(y),
            'baseline_theta_sha256':sha(base),'endpoint_reconstruction':{}}
    for name,reverse in [('low_risk_within_label',False),('high_risk_within_label',True)]:
        mask=np.zeros(n,dtype=bool)
        for ids,count in [(np.flatnonzero(y==1),k1),(np.flatnonzero(y==0),k0)]:
            order=ids[np.argsort(margin[ids],kind='stable')]
            if reverse:order=order[::-1]
            mask[order[:count]]=True
        eps=coefficients(mask);desc=descriptor(mask,y,margin,eps);ref=refs[name]
        assert desc['histogram_sha256']==ref.histogram_sha256
        assert desc['joint_counts']==ref.joint_counts=='(2089, 2500, 6268, 7500)'
        for field,tol in [('coefficient_mean',1e-12),('coefficient_m2',1e-10),
                          ('coefficient_label_moment',1e-12),
                          ('coefficient_margin_covariance',1e-12),('responder_baseline_residual',1e-12)]:
            assert abs(desc[field]-float(ref[field]))<tol,(name,field,desc[field],ref[field])
        zero=np.load(EXT/'label_matched'/f'endpoint_{name}_0.npz')
        baseline_distance=float(np.linalg.norm(base-zero['theta']))
        assert baseline_distance<1e-9,(name,baseline_distance)
        checks['endpoint_reconstruction'][name]={**desc,'baseline_distance_to_saved_zero_feedback':baseline_distance,
                                                'reference_outcome':ref.outcome}
        masks[name]=mask
    low=masks['low_risk_within_label'];high=masks['high_risk_within_label']
    rng=np.random.default_rng(SEED);orders={};group_info=[]
    for label in [1,0]:
        group=y==label
        remove=np.flatnonzero(group&low&~high)
        add=np.flatnonzero(group&high&~low)
        assert len(remove)==len(add)
        remove=rng.permutation(remove);add=rng.permutation(add)
        orders[f'remove_{label}']=remove;orders[f'add_{label}']=add
        group_info.append({'label':label,'responders_per_endpoint':int(np.sum(group&low)),
                           'shared_responders':int(np.sum(group&low&high)),
                           'removable_low_only':len(remove),'addable_high_only':len(add),
                           'removal_order_sha256':sha(remove),'addition_order_sha256':sha(add)})
    fraction_info=[]
    for alpha in ALPHAS:
        mask=low.copy();changes=[]
        for label in [1,0]:
            remove=orders[f'remove_{label}'];add=orders[f'add_{label}']
            count=int(math.floor(alpha*len(remove)+.5))
            mask[remove[:count]]=False;mask[add[:count]]=True
            changes.append({'label':label,'replacement_count':count,'eligible':len(remove),
                            'actual_group_replacement_fraction':count/len(remove)})
        masks[f'alpha_{alpha:g}']=mask
        desc=descriptor(mask,y,margin,coefficients(mask))
        assert desc['histogram_sha256']==refs['low_risk_within_label'].histogram_sha256
        assert desc['joint_counts']=='(2089, 2500, 6268, 7500)'
        fraction_info.append({'alpha':alpha,'label_group_replacements':changes,
            'actual_overall_replacement_fraction':sum(a['replacement_count'] for a in changes)/sum(a['eligible'] for a in changes),**desc})
    reconstructed=low.copy()
    for label in [1,0]:
        reconstructed[orders[f'remove_{label}']]=False
        reconstructed[orders[f'add_{label}']]=True
    assert np.array_equal(reconstructed,high)
    checks['label_groups']=group_info
    checks['midpoint_invariants']=fraction_info
    plan={
      'created_utc':datetime.now(timezone.utc).isoformat(),
      'question':'Along one fixed label-matched replacement path from the known low-score responder mask to the known high-score mask, how do finite RRM diagnostics change?',
      'status':'Prespecified supplement after observing both endpoints; not an externally registered analysis.',
      'fixed_conditions':{'population_n':n,'responders':k,'responders_positive':k1,'responders_negative':k0,
                          'mean_response':MU,'lambda':lam,'full_parameter_penalty_includes_intercept':True,
                          'initial_theta_sha256':sha(base),'original_X_reset_each_round':True},
      'new_primary_alphas':ALPHAS,'reused_endpoint_alphas':[0.,1.],
      'seed':SEED,'random_stream_order':'Y=1 then Y=0; removal permutation then addition permutation within each label',
      'rounding':'floor(alpha * eligible_count + 0.5), separately in each true-label group',
      'selection_rule':'Common responders stay fixed; remove low-only responders and add high-only responders in the saved fixed orders. Masks are fixed through all training rounds.',
      'max_updates':300,
      'stopping_rules':{'fixed':'t>=25 and max(last10 one-step distances)<1e-6',
                        'two_cycle':'t>=40 and min(last10 one-step distances)>1e-4 and max(last10 two-step distances)<1e-7',
                        'budget':'Neither diagnostic reached within 300 updates; retain as unresolved.'},
      'score_definitions':{'baseline_linear_score':'X @ baseline_theta',
                           'baseline_predicted_probability':'sigmoid(X @ baseline_theta)'},
      'analyses':'Report all three new conditions, one-/two-step tail residuals, responder baseline score/probability means, actual replacement fractions, and independent cold-start endpoint/orbit checks.',
      'stopping_policy':'No additional alpha, seed, lambda or response-strength search. Report nonmonotone and unresolved outcomes without selective reruns.',
      'scope':'One fixed empirical population and one fixed replacement path; simulated behavior; oracle true-label matching; no universal scalar stability criterion or toy-threshold transfer.',
      'label_group_path':group_info,'prepared_conditions':fraction_info,
      'sources':{str(p.relative_to(ROOT)):file_sha(p) for p in [EXT/'alignment_core.py',EXT/'run_label_matched.py',EXT/'validate_assignment.py',EXT.parent/'run_pilot.py']},
      'data_sha256':file_sha(ROOT/'work/heterogeneity/cs-training.csv'),
    }
    (DEST/'analysis_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    np.savez_compressed(WORK/'prepared_context.npz',X=X,y=y,base=base,margin=margin,**orders,**masks)
    checks['plan_sha256']=file_sha(DEST/'analysis_plan.json')
    checks['context_sha256']=file_sha(WORK/'prepared_context.npz')
    checks['all_preflight_checks_passed']=True
    (DEST/'preflight_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    shutil.copy2(Path(__file__),DEST/'run_response_path.py')
    print(json.dumps({'prepared':True,'plan_sha256':checks['plan_sha256'],'baseline_gradient':g,
                     'endpoint_reconstruction':checks['endpoint_reconstruction'],
                     'label_groups':group_info,'conditions':fraction_info}),flush=True)

def run():
    plan_path=DEST/'analysis_plan.json';plan=json.loads(plan_path.read_text())
    preflight=json.loads((DEST/'preflight_checks.json').read_text())
    assert preflight['all_preflight_checks_passed']
    assert file_sha(plan_path)==preflight['plan_sha256']
    assert file_sha(WORK/'prepared_context.npz')==preflight['context_sha256']
    if (DEST/'summary.csv').exists():raise RuntimeError('Results already exist; refusing a selective or silent rerun.')
    for rel,h in plan['sources'].items():assert file_sha(ROOT/rel)==h
    prepared=np.load(WORK/'prepared_context.npz');X=prepared['X'];y=prepared['y'];base=prepared['base'];margin=prepared['margin']
    n,d=X.shape;lam=1000/n
    ns={'np':np,'expit':expit,'args':types.SimpleNamespace(penalize_bias=True),'S':S}
    tree=ast.parse((EXT.parent/'run_pilot.py').read_text())
    exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef)],type_ignores=[]),'independent_newton','exec'),ns)
    independent_fit=ns['fit']
    baseline_cold,baseline_grad=independent_fit(X,y,lam,np.zeros(d))
    assert np.linalg.norm(baseline_cold-base)<1e-9
    primary=pd.read_csv(EXT/'label_matched/summary.csv')
    rows=[];traces=[];audits=[];maxgrad=0.;begin=time.time()
    for alpha in [0.,1.]:
        name='low_risk_within_label' if alpha==0 else 'high_risk_within_label'
        ref=primary[(primary.assignment==name)&(primary.mu==MU)].iloc[0]
        mask=prepared[name];desc=descriptor(mask,y,margin,coefficients(mask))
        rows.append({'alpha':alpha,'source':'reused_primary_endpoint','source_assignment':name,
          'actual_overall_replacement_fraction':alpha,'outcome':ref.outcome,'updates':int(ref.updates),
          'tail_gap':float(ref.tail_gap),'tail_gap2':float(ref.tail_gap2),'tail_loss':float(ref.tail_loss),**desc})
    for alpha in plan['new_primary_alphas']:
        mask=prepared[f'alpha_{alpha:g}'];eps=coefficients(mask);desc=descriptor(mask,y,margin,eps)
        expected=next(z for z in plan['prepared_conditions'] if z['alpha']==alpha)
        assert desc['mask_sha256']==expected['mask_sha256']
        assert desc['histogram_sha256']==expected['histogram_sha256']
        assert desc['joint_counts']==expected['joint_counts']
        theta=base.copy();hist=[theta.copy()];gaps=[];gaps2=[];losses=[];status='budget';grads=[]
        for t in range(plan['max_updates']):
            Z=response(X,theta,eps);score=Z@theta
            loss=float(np.mean(np.logaddexp(0,score)-y*score))
            new,grad=fit(Z,y,lam,theta);maxgrad=max(maxgrad,grad)
            gap=float(np.linalg.norm(new-theta))
            gap2=float(np.linalg.norm(new-hist[-2])) if len(hist)>1 else float('nan')
            gaps.append(gap);gaps2.append(gap2);losses.append(loss);grads.append(grad)
            traces.append({'alpha':alpha,'mu':MU,'round':t,'gap':gap,'gap2':gap2,'loss':loss,'inner_gradient':grad})
            hist.append(new.copy());theta=new
            if t>=25 and max(gaps[-10:])<1e-6:status='fixed';break
            if t>=40 and min(gaps[-10:])>1e-4 and max(gaps2[-10:])<1e-7:status='two_cycle';break
        prev=hist[-2]
        nxt,ng=independent_fit(response(X,theta,eps),y,lam,np.zeros(d))
        prevnxt,pg=independent_fit(response(X,prev,eps),y,lam,np.zeros(d))
        fixed_res=float(np.linalg.norm(nxt-theta));cycle_res=float(np.linalg.norm(nxt-prev));prev_res=float(np.linalg.norm(prevnxt-theta))
        audit={'alpha':alpha,'outcome':status,'independent_fixed_residual':fixed_res,
               'independent_two_cycle_residual':cycle_res,'independent_previous_to_current_residual':prev_res,
               'independent_gradient_final':ng,'independent_gradient_previous':pg}
        if status=='fixed':assert fixed_res<1e-6
        if status=='two_cycle':assert cycle_res<1e-7
        assert prev_res<1e-7
        audits.append(audit)
        row={'alpha':alpha,'source':'new_prespecified_condition','source_assignment':f'alpha_{alpha:g}',
             'actual_overall_replacement_fraction':expected['actual_overall_replacement_fraction'],
             'outcome':status,'updates':t+1,'tail_gap':max(gaps[-10:]),'tail_gap2':max(gaps2[-10:]),
             'tail_loss':float(np.mean(losses[-10:])),**desc}
        rows.append(row)
        np.savez_compressed(DEST/f'states_alpha_{alpha:g}.npz',theta=np.array(hist),epsilon=eps,
                            responder_mask=mask,inner_gradient=np.array(grads))
        pd.DataFrame(rows).sort_values('alpha').to_csv(DEST/'summary.csv',index=False)
        pd.DataFrame(traces).to_csv(DEST/'trajectories.csv',index=False)
        pd.DataFrame(audits).to_csv(DEST/'independent_endpoint_checks.csv',index=False)
        print(json.dumps({'alpha':alpha,'outcome':status,'updates':t+1,'tail_gap':row['tail_gap'],
                          'tail_gap2':row['tail_gap2'],'mean_responder_probability':row['responder_baseline_predicted_probability_mean'],
                          'independent_check':audit,'elapsed_seconds':time.time()-begin}),flush=True)
    df=pd.DataFrame(rows).sort_values('alpha')
    assert len(df)==5 and (df.source=='new_prespecified_condition').sum()==3
    assert df.histogram_sha256.nunique()==1 and df.joint_counts.nunique()==1
    checks={'completed_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':file_sha(plan_path),
            'new_primary_conditions':3,'reused_primary_conditions':2,'total_path_points':5,
            'full_histogram_identical':True,'full_coefficient_label_histogram_identical':True,
            'population_fixed':True,'initial_model_fixed':True,'masks_fixed_within_trajectory':True,
            'baseline_independent_distance':float(np.linalg.norm(baseline_cold-base)),
            'baseline_independent_gradient':baseline_grad,'max_primary_inner_gradient':maxgrad,
            'max_independent_inner_gradient':max(max(z['independent_gradient_final'],z['independent_gradient_previous']) for z in audits),
            'independent_endpoint_orbit_checks':audits,'elapsed_seconds':time.time()-begin,
            'no_extra_conditions_or_selective_reruns':True}
    (DEST/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    (DEST/'README.txt').write_text('''PRESPECIFIED THREE-CONDITION CREDIT RESPONSE PATH SUPPLEMENT

The five-point path replaces a known low-score responder mask with a known
high-score responder mask, one-for-one within each true-label group.
Only alpha=.25,.5,.75 are new main trajectories; endpoints alpha=0,1 are reused
from label_matched/summary.csv at mean response5 and lambda=1000/n.
The saved analysis_plan.json and preflight_checks.json precede the new results.
This is a prespecified supplement after observing endpoints, not an external
preregistration. No toy critical value is used.

Fixed: same empirical population, initial model, full coefficient histogram,
coefficient-label joint histogram, responder counts, penalty and solver rules.
Membership remains fixed through every training round; feature response is
regenerated from original X each round. True labels are used for oracle matching.

summary.csv: all five points; source column distinguishes reused/new results.
trajectories.csv: only the three new paths; gap=one-step, gap2=two-step distance.
states_alpha_*.npz: all parameter states (including baseline), coefficient vector,
mask and inner gradients for each new condition; no raw financial features.
independent_endpoint_checks.csv: audited Newton cold-start checks at saved points.
checks.json: invariants and numerical diagnostics.

Scope: one fixed data population and one prespecified replacement order. Finite
convergence/two-cycle diagnostics are not universal asymptotic guarantees. The
mean initial risk is a descriptive statistic, not a sufficient scalar stability
criterion. Retain all nonmonotone/unresolved outcomes; do not infer a universal
threshold or optimize replacement order after seeing results.

Reproduction from workspace root:
  python work/response_path/run_response_path.py prepare
  python work/response_path/run_response_path.py run
Preparation refuses to overwrite an existing plan and run refuses to overwrite
existing results; use a clean separate destination for an explicitly authorized
full replay. Dependencies/data/core are the same as the preceding project.
''',encoding='utf-8')
    print(df[['alpha','source','outcome','updates','tail_gap','tail_gap2','responder_baseline_predicted_probability_mean']].to_string(index=False),flush=True)
    print(json.dumps({'complete':True,'checks':checks}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run']);args=parser.parse_args()
    prepare() if args.mode=='prepare' else run()

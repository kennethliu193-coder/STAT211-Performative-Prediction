"""Prediction differences between already-saved adjacent model states.

No fitting, new RRM trajectory, resampling, threshold selection or policy claim.
Compares fixed original features separately from each state's induced features.
"""
import os,sys
sys.dont_write_bytecode=True
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
ROOT=next(p for p in [Path.cwd(),*Path(__file__).resolve().parents]
          if (p/'outputs/heterogeneity-pilot/extension/alignment_core.py').is_file())
EXT=ROOT/'outputs/heterogeneity-pilot/extension'
DEST=ROOT/'work/mechanism_check'
sys.path.insert(0,str(EXT))
from alignment_core import np,pd,expit,load_population,response,S

def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def file_sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(p_prev,p_curr,selection):
    a=p_prev[selection];b=p_curr[selection];delta=np.abs(b-a)
    pred_a=a>.5;pred_b=b>.5;flips=pred_a!=pred_b;n=len(a)
    quant=np.quantile(delta,[.5,.9,.99])
    return {'count':n,
      'mean_probability_previous':float(a.mean()),'mean_probability_current':float(b.mean()),
      'mean_signed_probability_change':float((b-a).mean()),
      'mean_absolute_probability_change':float(delta.mean()),
      'median_absolute_probability_change':float(quant[0]),
      'p90_absolute_probability_change':float(quant[1]),
      'p99_absolute_probability_change':float(quant[2]),
      'max_absolute_probability_change':float(delta.max()),
      'absolute_change_cutoffs':{
        str(th):{'count':int(np.sum(delta>=th)),'fraction':float(np.mean(delta>=th))}
        for th in [.01,.05,.1]},
      'diagnostic_threshold_0_5':{'flip_count':int(flips.sum()),'flip_fraction':float(flips.mean()),
        'negative_to_positive_count':int(np.sum(~pred_a&pred_b)),
        'positive_to_negative_count':int(np.sum(pred_a&~pred_b)),
        'previous_positive_count':int(pred_a.sum()),'current_positive_count':int(pred_b.sum())}}

def grouped_metrics(p_prev,p_curr,y):
    return {'overall':metrics(p_prev,p_curr,np.ones(len(y),dtype=bool)),
            'historical_label_1':metrics(p_prev,p_curr,y==1),
            'historical_label_0':metrics(p_prev,p_curr,y==0)}

X,y=load_population();n,d=X.shape
context_path=ROOT/'work/response_path/prepared_context.npz'
preflight_path=EXT/'response_path/preflight_checks.json'
preflight=json.loads(preflight_path.read_text())
assert array_sha(X)==preflight['population_features_sha256']
assert array_sha(y)==preflight['population_labels_sha256']
context=np.load(context_path)
base=context['base']
assert array_sha(base)==preflight['baseline_theta_sha256']
margin=X@base
summary_path=EXT/'label_matched/summary.csv'
trajectory_path=EXT/'label_matched/trajectories.csv'
summary=pd.read_csv(summary_path);summary=summary[summary.mu==5].copy()
trajectory=pd.read_csv(trajectory_path);trajectory=trajectory[trajectory.mu==5].copy()
assert len(summary)==14 and summary.assignment.nunique()==14
k=round(n*.25);k1=round(k*y.mean());k0=k-k1
assert (n,k,k1,k0)==(18357,4589,2089,2500)
pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
masks={}
for name,reverse in [('high_risk_within_label',True),('low_risk_within_label',False)]:
    mask=np.zeros(n,dtype=bool)
    for ids,count in [(pos,k1),(neg,k0)]:
        order=ids[np.argsort(margin[ids],kind='stable')]
        if reverse:order=order[::-1]
        mask[order[:count]]=True
    masks[name]=mask
    assert array_sha(mask)==preflight['endpoint_reconstruction'][name]['mask_sha256']
for seed in range(12):
    rng=np.random.default_rng(2026+seed)
    chosen=np.r_[rng.permutation(pos)[:k1],rng.permutation(neg)[:k0]]
    mask=np.zeros(n,dtype=bool);mask[chosen]=True
    masks[f'stratified_random_{seed}']=mask

reports=[];state_sources=[]
for rec in summary.itertuples(index=False):
    name=rec.assignment;mask=masks[name];eps=mask*5/(k/n)
    joint=tuple(int(v.sum()) for v in [mask&(y==1),mask&(y==0),~mask&(y==1),~mask&(y==0)])
    assert str(joint)==rec.joint_counts=='(2089, 2500, 6268, 7500)'
    assert array_sha(np.sort(eps))==rec.histogram_sha256
    assert abs(eps.mean()-5)<1e-12
    assert abs(np.mean((eps-5)*(margin-margin.mean()))-rec.coefficient_margin_covariance)<1e-12
    assert abs(np.mean(expit(margin[mask])-y[mask])-rec.responder_baseline_residual)<1e-12
    ep_path=EXT/'label_matched'/f'endpoint_{name}_5.npz'
    ep=np.load(ep_path);curr=ep['theta'];prev=ep['theta_prev']
    assert curr.shape==prev.shape==(d,) and np.isfinite(curr).all() and np.isfinite(prev).all()
    path=trajectory[trajectory.assignment==name].sort_values('round')
    assert len(path)==rec.updates
    observed_gap=float(np.linalg.norm(curr-prev))
    assert abs(observed_gap-float(path.gap.iloc[-1]))<1e-12
    assert abs(float(path.gap.iloc[-10:].max())-rec.tail_gap)<1e-12
    assert abs(float(path.gap2.iloc[-10:].max())-rec.tail_gap2)<1e-12
    if rec.outcome=='two_cycle':
        assert path.gap.iloc[-10:].min()>1e-4 and path.gap2.iloc[-10:].max()<1e-7
    if rec.outcome=='fixed':assert path.gap.iloc[-10:].max()<1e-6
    # Comparison 1: hold each original financial profile fixed between states.
    fixed_prev=expit(X@prev);fixed_curr=expit(X@curr)
    # Comparison 2: evaluate each state on its own induced response features.
    joint_prev=expit(response(X,prev,eps)@prev)
    joint_curr=expit(response(X,curr,eps)@curr)
    reports.append({'assignment':name,'mean_response':5.,'outcome':rec.outcome,
      'saved_updates':int(rec.updates),'phase_order':'theta_prev -> theta (arbitrary endpoint phase for a cycle)',
      'saved_state_parameter_distance':observed_gap,
      'summary_tail_gap':float(rec.tail_gap),'summary_tail_gap2':float(rec.tail_gap2),
      'responders':k,'positive_responders':k1,'negative_responders':k0,
      'coefficient_histogram_sha256':rec.histogram_sha256,'joint_counts':str(joint),
      'fixed_original_features':grouped_metrics(fixed_prev,fixed_curr,y),
      'each_state_induced_features':grouped_metrics(joint_prev,joint_curr,y),
      'stored_trajectory_gap_check_passed':True})
    state_sources.append({'path':str(ep_path.relative_to(ROOT)).replace('\\','/'),'sha256':file_sha(ep_path)})

randoms=[r for r in reports if r['assignment'].startswith('stratified_random_')]
assert len(randoms)==12 and all(r['outcome']=='fixed' for r in randoms)
random_summary={}
for comparison in ['fixed_original_features','each_state_induced_features']:
    maes=[r[comparison]['overall']['mean_absolute_probability_change'] for r in randoms]
    maximums=[r[comparison]['overall']['max_absolute_probability_change'] for r in randoms]
    flips=[r[comparison]['overall']['diagnostic_threshold_0_5']['flip_fraction'] for r in randoms]
    random_summary[comparison]={'list_count':12,'mean_absolute_change_range':[min(maes),max(maes)],
      'mean_absolute_change_median_across_lists':float(np.median(maes)),
      'max_individual_absolute_change_across_all_lists':max(maximums),
      'diagnostic_flip_fraction_range':[min(flips),max(flips)],
      'note':'Descriptive range over 12 response lists on the same dataset, not a sampling confidence interval.'}

source_data=ROOT/'work/heterogeneity/cs-training.csv'
columns=list(pd.read_csv(source_data,index_col=0,nrows=0).drop(columns='SeriousDlqin2yrs').columns)
result={'created_utc':datetime.now(timezone.utc).isoformat(),
 'purpose':'Describe prediction differences between already saved neighboring model states; no new RRM experiment.',
 'additional_RRM_conditions':0,'additional_fits':0,'population_n':n,'parameter_dimension':d,
 'historical_label_counts':{'1':int(y.sum()),'0':int((y==0).sum())},
 'feature_columns':columns,'strategic_feature_indices':S.tolist(),
 'strategic_feature_names':[columns[int(i)] for i in S],
 'shared_conditions':{'mean_response':5,'lambda':1000/n,'responders':k,'positive_responders':k1,'negative_responders':k0,
   'joint_counts':'(2089, 2500, 6268, 7500)','histogram_sha256':reports[0]['coefficient_histogram_sha256']},
 'metric_definitions':{
   'probability':'sigmoid of the fitted linear score; model-predicted probability, not measured true risk.',
   'fixed_original_features':'Compare sigmoid(X @ theta_prev) and sigmoid(X @ theta) on the identical original feature rows. Isolates changes in the model rule at fixed input.',
   'each_state_induced_features':'Compare sigmoid(response(X,theta_prev,epsilon) @ theta_prev) with sigmoid(response(X,theta,epsilon) @ theta). Includes model changes and simulated input responses together.',
   'absolute_change_cutoffs':[.01,.05,.1],
   'cutoff_units':'Absolute predicted probability; .01 is one percentage point.',
   'classification':'Positive iff predicted probability > .5, matching the original score>0 diagnostic. .5 is prespecified solely for a descriptive diagnostic, not an inferred banking approval rule.',
   'label_strata':'Fixed historical outcomes Y=0/1; not demographic or protected-group strata.',
   'quantiles':'NumPy quantile with its default linear method; computed on absolute probability differences.',
   'phase':'Cycles have arbitrary previous/current phase. Directional changes must not be interpreted as a permanent improvement or deterioration.'},
 'scope':['All metrics are in-sample descriptions on one fixed empirical credit population.',
          'Applicant behavior is simulated; no observed causal behavior response is estimated.',
          'Threshold classification changes are not loan rejection, profit, welfare or real-world risk changes.',
          'Adjacent saved states for converged runs measure terminal numerical changes; cycle pairs measure their late alternating states.',
          'No threshold scan, sample change, new training trajectory or optimizer call was used.'],
 'sources':{'summary':{'path':str(summary_path.relative_to(ROOT)).replace('\\','/'),'sha256':file_sha(summary_path)},
            'trajectory':{'path':str(trajectory_path.relative_to(ROOT)).replace('\\','/'),'sha256':file_sha(trajectory_path)},
            'baseline_context':{'path':str(context_path.relative_to(ROOT)).replace('\\','/'),'baseline_sha256':array_sha(base)},
            'population_features_sha256':array_sha(X),'population_labels_sha256':array_sha(y),
            'saved_states':state_sources},
 'all_endpoint_gaps_and_shared_condition_checks_passed':True,
 'assignments':reports,'random_list_descriptive_summary':random_summary}
assert len({r['coefficient_histogram_sha256'] for r in reports})==1
DEST.mkdir(parents=True,exist_ok=True)
(DEST/'prediction_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
for name in ['high_risk_within_label','low_risk_within_label']:
    r=next(z for z in reports if z['assignment']==name)
    print(json.dumps({'assignment':name,'outcome':r['outcome'],'parameter_distance':r['saved_state_parameter_distance'],
      'fixed_original_features':r['fixed_original_features'],
      'each_state_induced_features':r['each_state_induced_features']},ensure_ascii=False),flush=True)
print(json.dumps({'random_summary':random_summary,'all_checks_passed':True,'additional_RRM_conditions':0,'additional_fits':0},ensure_ascii=False),flush=True)

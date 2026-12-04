import csv,json,math,statistics,collections,hashlib
from pathlib import Path
root=Path('outputs/heterogeneity-pilot')
issues=[];stats={}
def read(path):
 return list(csv.DictReader(path.open(encoding='utf-8')))
def val(r,k):return float(r[k])
def close(a,b,tol=2e-12):
 if abs(a-b)>tol:raise AssertionError((a,b,abs(a-b)))
for setting in ['paper-setting','code-setting']:
 p=root/setting;r=read(p/'trajectories.csv');s=read(p/'summary.csv');a=read(p/'aggregate.csv');tail=read(p/'tail_aggregate.csv')
 groups=collections.defaultdict(list)
 for z in r:groups[(z['seed'],z['epsilon'],z['fraction'])].append(z)
 assert len(r)==7272 and len(groups)==72 and len(s)==72
 assert len({(z['seed'],z['epsilon'],z['fraction'],z['round']) for z in r})==len(r)
 for k,g in groups.items():assert sorted(int(x['round']) for x in g)==list(range(101))
 for z in s:
  g=groups[(z['seed'],z['epsilon'],z['fraction'])];g.sort(key=lambda q:int(q['round']))
  close(val(z,'loss'),val(g[-1],'loss'));close(val(z,'tail_max_gap'),max(val(q,'gap') for q in g[-10:]))
  assert (z['converged']=='True')==(val(z,'tail_max_gap')<1e-6)
 for z in a:
  sg=[q for q in s if q['epsilon']==z['epsilon'] and q['fraction']==z['fraction']]
  close(val(z,'loss'),statistics.mean(val(q,'loss') for q in sg))
  close(val(z,'loss_sd'),statistics.stdev(val(q,'loss') for q in sg))
 for z in tail:
  sg=[g for k,g in groups.items() if k[1]==z['epsilon'] and k[2]==z['fraction']]
  means=[statistics.mean(val(q,'loss') for q in g if int(q['round'])>=91) for g in sg]
  close(val(z,'loss'),statistics.mean(means));close(val(z,'assignment_sd'),statistics.stdev(means))
 stats[setting]={'rows':len(r),'conditions':len(groups),'max_inner_gradient':max(val(z,'inner_gradient') for z in r)}
p=root/'phase2';r=read(p/'robustness.csv');assert len(r)==396
assert len({(z['seed'],z['epsilon'],z['p']) for z in r})==396
assert set(z['seed'] for z in r)==set(map(str,range(12)))
for z in r:
 if z['outcome']=='fixed':assert val(z,'tail_max_gap')<1e-6
 if z['outcome']=='two_cycle':assert val(z,'tail_max_gap2')<1e-7 and val(z,'tail_max_gap')>1e-4
 if z['outcome']=='budget':assert int(z['updates'])==300
 assert val(z,'rho')>=0
 close(val(z,'rho'),math.hypot(val(z,'leading_real'),val(z,'leading_imag')))
d=json.load((p/'diagnostics.json').open());cnt=collections.Counter(z['outcome'] for z in r)
assert d['fixed']==cnt['fixed'] and d['near_two_cycle']==cnt['two_cycle'] and d['unresolved_at_budget']==cnt['budget']
counts=read(p/'outcome_counts.csv')
for z in counts:
 c=collections.Counter(q['outcome'] for q in r if q['p']==z['p'] and q['epsilon']==z['epsilon'])
 for name in ['fixed','two_cycle','budget']:assert int(z.get(name,0))==c[name]
thresholds=read(p/'thresholds.csv');br=read(p/'threshold_brackets.csv')
assert len(thresholds)==len(br)==36
bad_aux=[]
for a,b in zip(thresholds,br):
 for k in ['seed','p','status','threshold_lower','threshold_upper']:assert a[k]==b[k],(k,a[k],b[k])
 if a['status']=='crossing_bracketed':
  assert val(a,'threshold_upper')>val(a,'threshold_lower')
  if math.hypot(val(a,'leading_real_at_upper'),val(a,'leading_imag_at_upper'))<1:bad_aux.append((a['seed'],a['p']))
summary=read(p/'threshold_summary.csv')
for z in summary:
 mids=[(val(q,'threshold_lower')+val(q,'threshold_upper'))/2 for q in br if q['p']==z['p']]
 close(val(z,'min'),min(mids));close(val(z,'median'),statistics.median(mids));close(val(z,'max'),max(mids))
rep=read(p/'representative_trajectories.csv');rg=collections.defaultdict(list)
for z in rep:rg[(z['seed'],z['p'],z['epsilon'])].append(z)
for k,g in rg.items():
 end=next(z for z in r if (z['seed'],z['p'],z['epsilon'])==k)
 assert len(g)==int(end['updates'])
 close(max(val(z,'gap') for z in g[-10:]),val(end,'tail_max_gap'))
 close(max(val(z,'gap2') for z in g[-10:]),val(end,'tail_max_gap2'))
# Repeated uniform-condition results must be identical, since no random group remains.
for eps in set(z['epsilon'] for z in r):
 g=[z for z in r if z['epsilon']==eps and z['p']=='1.0']
 for key in ['rho','leading_real','outcome','updates','tail_max_gap','tail_mean_loss']:assert len({z[key] for z in g})==1,(eps,key)
stats['phase2']={'conditions':len(r),'counts':dict(cnt),'aux_upper_eigenvalue_below_one_count':len(bad_aux),'aux_bad_cases':bad_aux,
 'representative_groups_checked':len(rg),'at_epsilon_30':{p:dict(collections.Counter(z['outcome'] for z in r if z['epsilon']=='30.0' and z['p']==p)) for p in ['1.0','0.5','0.25']}}
# Verify raw data provenance.
raw=Path('work/heterogeneity/cs-training.csv').read_bytes()
sha=hashlib.sha256(raw).hexdigest()
assert sha==json.load((root/'upstream/data-source.json').open())['sha256']
stats['data_sha256']=sha
Path('work/audit_records/results.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))

from pathlib import Path
import json
import numpy as np

out=Path(__file__).resolve().parent
x=np.array([1.,1.,1.,1.,-1.,-1.,-1.,-1.])
y=np.array([1.,1.,1.,-1.,1.,-1.,-1.,-1.])*15/2
high=np.array([1,0,0,1,0,0,0,0],dtype=float)
low=np.array([0,0,0,0,1,1,0,0],dtype=float)
lam=.75;A=1.75;B=3.75
critical=np.sqrt(7)/2-15/14
results=[]
for q in np.linspace(0,1,11):
    # Independent finite joint-distribution representation with each original
    # record retaining mass 1/8 and E taking only values 0 and 2.
    response_probability=q*high+(1-q)*low
    xx=np.repeat(x,2);yy=np.repeat(y,2);ee=np.tile([2.,0.],8)
    weights=np.column_stack([response_probability,1-response_probability]).ravel()/8
    c=float(weights@(xx*ee))
    assert abs(c-(q-.5))<1e-14
    assert abs(weights@ee-.5)<1e-14
    assert abs(weights@(ee*ee)-1)<1e-14
    assert abs(weights@(ee*yy))<1e-14
    for label in [-15/2,15/2]:
        assert abs(weights[(yy==label)&(ee==2)].sum()-1/8)<1e-14
    def direct(t):
        z=xx-ee*t
        return np.sum(weights*z*yy)/(np.sum(weights*z*z)+lam)
    G=lambda t:15/(7-8*c*t+4*t*t)
    assert max(abs(direct(t)-G(t)) for t in np.linspace(-3,5,41))<1e-12
    rr=np.roots([1.,-2*c,A,-B]);r=float([z.real for z in rr if abs(z.imag)<1e-10][0])
    assert abs(G(r)-r)<1e-12
    exact=-2*r*(r-c)/(A-2*c*r+r*r)
    h=1e-5;numerical=(direct(r+h)-direct(r-h))/(2*h)
    assert abs(exact-numerical)<1e-8
    assert (abs(exact)<1)==(c<critical)
    seq=[];t=15/7
    for k in range(3000):seq.append(t);t=direct(t)
    check={'q':float(q),'mixed_EX':c,'fixed_point':r,'fixed_derivative':exact,
           'numerical_derivative':numerical,'tail':seq[-4:]}
    if c>critical:
        S=15/7+2*c
        u,v=(S-np.sqrt(S*S-7))/2,(S+np.sqrt(S*S-7))/2
        gp=lambda t:-15*(-8*c+8*t)/(7-8*c*t+4*t*t)**2
        multiplier=196/225*(7/4-15*c/7-c*c)
        assert abs(G(u)-v)<1e-12 and abs(G(v)-u)<1e-12
        assert abs(gp(u)*gp(v)-multiplier)<1e-12
        assert 0<multiplier<1
        assert min(abs(seq[-1]-u),abs(seq[-1]-v))<1e-8
        check.update(cycle_low=u,cycle_high=v,cycle_multiplier=multiplier)
    results.append(check)

assert abs(results[0]['fixed_point']-1)<1e-12
assert abs(results[0]['fixed_derivative']+4/5)<1e-12
assert abs(results[-1]['fixed_point']-1.5)<1e-12
assert abs(results[-1]['fixed_derivative']+6/5)<1e-12
assert abs(results[-1]['cycle_multiplier']-28/75)<1e-12
(out/'label_matched_checks.json').write_text(json.dumps({'critical_mixed_EX':critical,'critical_mixture_q':critical+.5,'grid':results},indent=2))
print(json.dumps({'critical_mixed_EX':critical,'critical_mixture_q':critical+.5,'low':results[0],'high':results[-1]},indent=2))

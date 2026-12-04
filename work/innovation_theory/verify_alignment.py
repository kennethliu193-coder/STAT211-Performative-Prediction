from pathlib import Path
import json
import numpy as np

out=Path(__file__).resolve().parent
lam=7/25
results=[]
for rho in np.linspace(-1,1,9):
    x=np.array([1.,1.,-1.,-1.])
    e=np.array([6/5,0.,6/5,0.])
    y=2*x
    w=np.array([1+rho,1-rho,1-rho,1+rho])/4
    def raw_retrain(t):
        z=x-e*t
        return np.sum(w*z*y)/(np.sum(w*z*z)+lam)
    def formula(t):return (50-30*rho*t)/(32-30*rho*t+18*t*t)
    assert abs(w.sum()-1)<1e-14
    assert abs(w@e-3/5)<1e-14
    assert abs(w@(e*e)-18/25)<1e-14
    assert abs(w@(e*x)-3*rho/5)<1e-14
    assert abs(raw_retrain(1)-1)<1e-14
    assert max(abs(raw_retrain(t)-formula(t)) for t in np.linspace(-3,3,31))<1e-12
    h=1e-5
    finite=(raw_retrain(1+h)-raw_retrain(1-h))/(2*h)
    exact=-18/(25-15*rho)
    assert abs(finite-exact)<1e-8
    t=25/16;history=[]
    for i in range(2000):history.append(t);t=raw_retrain(t)
    results.append({'rho':float(rho),'mean_e':float(w@e),'second_e':float(w@(e*e)),
                    'mixed_EX':float(w@(e*x)),'fixed_point':1.,'exact_derivative':exact,
                    'finite_derivative':finite,'tail':history[-4:]})

u,v=(5-np.sqrt(21))/6,(5+np.sqrt(21))/6
G=lambda t:(50-30*t)/(32-30*t+18*t*t)
gp=lambda t:(-30*(32-30*t+18*t*t)-(50-30*t)*(-30+36*t))/(32-30*t+18*t*t)**2
assert abs(G(u)-v)<1e-14 and abs(G(v)-u)<1e-14
mult=gp(u)*gp(v)
assert abs(mult+37/75)<1e-14
(out/'alignment_checks.json').write_text(json.dumps({'grid':results,'cycle':{'u':u,'v':v,'multiplier':mult}},indent=2))
print(json.dumps({'minus_derivative':-9/20,'plus_derivative':-9/5,'cycle_low':u,'cycle_high':v,'cycle_multiplier':mult},indent=2))

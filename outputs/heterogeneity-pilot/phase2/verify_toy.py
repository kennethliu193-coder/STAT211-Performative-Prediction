"""Verify the scalar derivation numerically and generate its figure."""
import os,sys,json
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent.parent.parent/'work'/'heterogeneity'/'packages'))
import numpy as np
from scipy.optimize import brentq,minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
beta=2.;lam=.1;A=1+lam;mu=.8
results=[];fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
for p,c in [(1.,'#2563eb'),(.25,'#15966c')]:
    m=mu**2/p
    G=lambda t:beta/(A+m*t*t)
    r=brentq(lambda t:A*t+m*t**3-beta,0,beta/A)
    derivative=-2*m*r*r/(A+m*r*r)
    threshold=2*A**1.5*np.sqrt(p)/beta
    seq=[beta/A]
    for i in range(300):seq.append(G(seq[-1]))
    result={'p':p,'mean':mu,'second_moment':m,'fixed_point':r,'fixed_point_derivative':derivative,
            'mean_threshold':threshold,'tail_values':seq[-2:]}
    # Direct finite population with exact independent X and E, verify ridge optimum.
    xx=np.array([-1.,1.]);ee=np.array([0.,mu/p]);weights=np.outer([.5,.5],[1-p,p]).ravel()
    xv=np.repeat(xx,2);ev=np.tile(ee,2);yv=beta*xv;t=.7
    opt=minimize_scalar(lambda s:.5*np.sum(weights*(s*(xv-ev*t)-yv)**2)+lam*s*s/2)
    result['closed_form_optimizer_error']=abs(opt.x-G(t))
    assert result['closed_form_optimizer_error']<1e-7
    # Check the free-intercept analytical remark independently by normal equations.
    design=np.column_stack([xv-ev*t,np.ones(len(xv))])
    direct=np.linalg.solve(design.T@(weights[:,None]*design)+np.diag([lam,0]),design.T@(weights*yv))
    variance=m-mu**2
    slope=beta/(A+variance*t*t)
    analytical=np.array([slope,mu*t*slope])
    result['free_intercept_normal_equation_error']=float(np.max(abs(direct-analytical)))
    assert result['free_intercept_normal_equation_error']<1e-12
    if m>4*A**3/beta**2:
        disc=np.sqrt(beta**2/A**2-4*A/m)
        u,v=(beta/A-disc)/2,(beta/A+disc)/2
        cycle_error=max(abs(G(u)-v),abs(G(v)-u))
        result.update(cycle_low=u,cycle_high=v,cycle_equation_error=cycle_error,
                      cycle_multiplier=4*A**3/(m*beta**2))
        assert cycle_error<1e-12
        assert min(abs(seq[-1]-u),abs(seq[-1]-v))<1e-9
    else:assert abs(seq[-1]-r)<1e-9
    axs[0].plot(seq[:61],color=c,label=f'{p:.0%} respond')
    results.append(result)
ps=np.linspace(.05,1,200);threshold=2*A**1.5*np.sqrt(ps)/beta
axs[1].plot(ps,threshold,color='#2563eb')
axs[1].axhline(mu,color='#e87924',linestyle='--',label='Same mean response = 0.8')
axs[1].fill_between(ps,threshold,1.3,color='#fee2e2',alpha=.6,label='Locally attracting two-cycle')
axs[1].fill_between(ps,0,threshold,color='#dcfce7',alpha=.6,label='Locally attracting fixed point')
axs[1].set_ylim(0,1.3)
axs[0].set(xlabel='Retraining round',ylabel='Model parameter',title='Exact scalar model: equal mean, different dynamics')
axs[1].set(xlabel='Responder fraction p',ylabel='Mean response strength',title='Analytical boundary proportional to sqrt(p)')
for ax in axs:ax.legend(fontsize=8);ax.spines[['top','right']].set_visible(False)
fig.savefig(out/'toy_mechanism.png',dpi=180)
(out/'toy_checks.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))

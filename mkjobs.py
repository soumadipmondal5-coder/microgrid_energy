"""Write the job lists of the final runs from the frozen settings. usage: python mkjobs.py   -> jobs_site.json (every household site), jobs_smpc.json, jobs_rye.json (development case)"""
import json
c=json.load(open('settings.json')); M=['rule','pso','dmpc_std','dmpc','prop']; p=c['prop']; n=lambda drop=(),**k:{a:b for a,b in dict(p,**k).items() if a not in drop}
B=[dict(name=k,cfg=c[k]) for k in M]; w,k=p['pwt']
B+=[dict(name='perfect',cfg=n(fc='perfect')),dict(name='abl_const',cfg=n(('pwt',),pw=w)),dict(name='abl_fulltariff',cfg=n(('pwt',),pw=1.)),dict(name='abl_median',cfg=n(('kappa',))),dict(name='abl_uncal',cfg=n(fcs='agg')),dict(name='abl_gbm',cfg=n(fcs='gbm')),dict(name='abl_lstm',cfg=n(fcs='lstm')),dict(name='abl_naive',cfg=n(fcs='naive'))]
R=[dict(name=f'sens_w{int(1000*x)}',cfg=n(pwt=[x,k])) for x in(.02,.1)]+[dict(name=f'sens_k{x}',cfg=n(pwt=[w,x])) for x in(5,20)]+[dict(name=f'sens_mu{int(100*x)}',cfg=n(mu=x)) for x in(.8,1.,1.6)]
S=[dict(name=f'prop_s{s}',cfg=n(fcs=f'cal_s{s}')) for s in(0,1,2)]+[dict(name=f'pso_s{s}',cfg=dict(c['pso'],seed=s)) for s in(1,2)]
E=[dict(name=k,cfg=c[k],case=e) for e in('highren','price','err10','err20','err30','outage','export') for k in M]

json.dump(B,open('jobs_base.json','w')); json.dump(R+S,open('jobs_sens.json','w')); json.dump(E,open('jobs_stress.json','w'))
json.dump([dict(name='smpc',cfg=c['smpc'])],open('jobs_smpc.json','w')); json.dump(B,open('jobs_rye.json','w')); print(len(B+R+S+E),'jobs per site')

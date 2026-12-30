"""usage: python experiments.py forecasts | val JOB... | test JOB...   (each JOB is a name in JOBS)"""
import sys,os,json,numpy as np,pandas as pd,data,simulate as sm,hybrid,models,ems
OUT=os.environ.get('MG_OUT','out'); Q=models.Q
VAL=('2020-03-01','2020-06-01'); TEST=('2020-06-01','2020-12-30 12:00')
if data.CASE=='nec': TEST=('2024-05-01','2024-09-29 12:00')
def base(): return data.load_case()
SIZING=[(.6,.25),(.8,.25),(1.,.25),(.6,.5),(.8,.5),(1.,.5)]      # household sites: renewable energy per unit of demand and PV share of it, fixed before the controllers were run
def sizing(d):
    """Factors for load, PV and wind that give a household site the mean demand of Case A (19.4 kW) and the energy ratio and PV share listed in SIZING."""
    if data.CASE!='nec': return np.ones(3)
    e=d.loc[TEST[0]:TEST[1]].iloc[:-1]; r,s=SIZING[int(os.environ.get('MG_SITE','0'))]; return np.array([19.4/e.load.mean(),19.4*r*s/e.pv.mean(),19.4*r*(1-s)/e.wind.mean()])
def month_mask(D,a,b): o=D['idx'][D['org']]; return (o>=pd.Timestamp(a))&(o<pd.Timestamp(b))
ENAMES=dict(gbm='LightGBM',atcn='Attention TCN',tcn='TCN',lstm='LSTM'); ESETS={k:k.split('+') for k in('gbm+atcn','gbm+tcn','gbm+lstm','gbm+lstm+tcn','gbm+lstm+atcn','gbm+atcn+tcn','gbm+lstm+tcn+atcn')}
def experts(names=('gbm','lstm')): return np.stack([np.load(f'{OUT}/fc_{k}.npy').mean(0) for k in names])      # mean of the quantiles over seeds
def make_forecasts():
    """Choose the expert set, the learning rate and the calibration step on the validation months by the summed pinball loss (kW)."""
    d,D=base(); Y=D['Y']; v=month_mask(D,*VAL); best=None; rows=[]
    pl=lambda F,m:(models.np_pinball(F[m],Y[m]).mean((0,1,3))*data.SC)
    for es,names in ESETS.items():
        E=experts(names)
        for eta in(.05,.1,.3):
            F,W=hybrid.aggregate(E,D['org'],Y,eta=eta); s=float(pl(F,v).sum()); rows.append(dict(stage='aggregate',experts=es,eta=eta,score=s)); print(rows[-1],flush=True)
            if best is None or s<best[0]: best=(s,eta,F,W,es)
    _,eta,F,W,es=best; cb=None
    for gm in(.0005,.001,.002,.005,.01):
        C=hybrid.conformal(F,D['org'],Y,gm); s=float(pl(C,v).sum()); rows.append(dict(stage='conformal',gamma=gm,score=s)); print(rows[-1])
        if cb is None or s<cb[0]: cb=(s,gm,C)
    g=experts(['gbm'])[0]
    np.savez_compressed(f'{OUT}/fc_hybrid.npz',agg=F,cal=cb[2],w=W,gcal=hybrid.conformal(g,D['org'],Y,cb[1])); json.dump(dict(grid=rows,experts=es,eta=eta,gamma=cb[1]),open(f'{OUT}/tune_hybrid.json','w'),indent=1)
    print('chosen',es,eta,cb[1])
    for n,X in dict(gbm=g,atcn=experts(['atcn'])[0],tcn=experts(['tcn'])[0],lstm=experts(['lstm'])[0],agg=F,cal=cb[2]).items(): print('val',n,pl(X,v).round(3))
def make_forecasts_fixed():
    """Case B: the expert set and learning rates chosen on the Rye validation months are reused unchanged."""
    c=json.load(open(f"{os.environ['MG_CFG']}/tune_hybrid.json")); d,D=base(); Y=D['Y']; E=experts(ESETS[c['experts']]); F,W=hybrid.aggregate(E,D['org'],Y,eta=c['eta'])
    np.savez_compressed(f'{OUT}/fc_hybrid.npz',agg=F,cal=hybrid.conformal(F,D['org'],Y,c['gamma']),w=W,gcal=hybrid.conformal(E[0],D['org'],Y,c['gamma'])); print('saved')
def fc_set(k):
    if k.startswith('cal_s'):                          # hybrid built from one network seed only
        c=json.load(open(f"{os.environ.get('MG_CFG',OUT)}/tune_hybrid.json")); d,D=base(); E=np.stack([np.load(f'{OUT}/fc_{n}.npy')[0 if n=='gbm' else int(k[-1])] for n in ESETS[c['experts']]]); return hybrid.conformal(hybrid.aggregate(E,D['org'],D['Y'],eta=c['eta'])[0],D['org'],D['Y'],c['gamma'])
    if k in('agg','cal','gcal'): return np.load(f'{OUT}/fc_hybrid.npz')[k]
    return np.load(f'{OUT}/fc_{k}.npy').mean(0)      # networks: mean of the quantiles over three seeds
def scenario(name,d,D):
    """Return data, forecast scaling, outage mask and forecast perturbation for a stress case."""
    d=d.copy(); out=None; per=None; k=np.ones(3); rng=np.random.default_rng(2020); n=len(d)
    if name=='highren': d['pv']*=1.5; d['wind']*=1.5; k=np.array([1,1.5,1.5])
    if name=='price': m=d.price.rolling(24*7,min_periods=24,center=True).mean(); d['price']=(m+2.5*(d.price-m)).clip(lower=0)
    if name.startswith('err'):
        s=float(name[3:])/100; e=np.zeros((n,3)); w=rng.standard_normal((n,3))
        for i in range(1,n): e[i]=.9*e[i-1]+np.sqrt(1-.81)*w[i]
        per=np.clip(1+s*e,.05,None)
    if name=='outage':
        out=np.zeros(n,bool); a=d.index.get_loc(pd.Timestamp(TEST[0]))
        for s in np.sort(rng.choice(np.arange(a+24,n-60),20,replace=False)): out[s:s+int(rng.integers(4,13))]=True
    return d,k,out,per
def go(job,cfg,span,case='base'):
    d,D=base(); z=sizing(d); d=d.copy(); d[['load','pv','wind']]*=z; d,k,out,per=scenario(case,d,D); k=k*z; F=None      # forecasts are scaled with their series
    if cfg['kind']!='rule' and cfg.get('fc')!='perfect': F=fc_set(cfg['fcs'])*k[None,None,:,None]
    if case=='export': cfg=dict(cfg,exp=True)
    R=sm.run(cfg,D,d,F,*span,outage=out,perturb=per); m=sm.metrics(R); m={a:float(b) for a,b in m.items()}
    if cfg['kind']=='mpc': pass
    tag=f"{'val' if span==VAL else 'test'}_{case}_{job}"; json.dump(dict(cfg=cfg,case=case,span=span,metrics=m),open(f'{OUT}/run_{tag}.json','w'),indent=1)
    if span==TEST: R.to_csv(f'{OUT}/ts_{tag}.csv.gz',float_format='%.4f')
    print(tag,{a:round(b,1) for a,b in m.items() if a in('total','energy','peak','wear','genset','curtail_pct','shed_kWh','ms','max_balance_err')},flush=True)
if __name__=='__main__':
    if sys.argv[1]=='forecasts': make_forecasts() if data.CASE=='rye' else make_forecasts_fixed()
    else:
        for j in json.loads(sys.argv[2]): go(j['name'],j['cfg'],VAL if sys.argv[1]=='val' else TEST,j.get('case','base'))

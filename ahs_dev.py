"""Scenario version of AH-MPC (adaptive peak price in every scenario). Scenario MPC grid on the unscaled development case only (about 90 ms per step)."""
import json,sys,multiprocessing as mp,experiments as X,simulate as sm
d,D=X.base(); C=X.fc_set('cal'); G=[(.05,1.3),(.1,1.3),(.1,1.0),(.05,1.0)]
def one(g):
    R=sm.run(dict(kind='mpc',S=10,pwt=[g[0],10],lam=.15,mu=g[1],floor=0,cvar=0,capq=.5,crn=1),D,d,C,'2020-03-01','2020-12-30 12:00'); m=sm.metrics(R); return g,{k:float(v) for k,v in m.items()}
if __name__=='__main__':
    o=[]
    with mp.get_context('fork').Pool(2) as p:
        for g,m in p.imap_unordered(one,G): o.append(dict(pwt=[g[0],10],lam=.15,mu=g[1],**m)); print(g,round(m['total']),round(m['peak']),round(m['genset']),flush=True); json.dump(o,open('ahs_dev.json','w'))

"""Scenario MPC grid on the unscaled development case only (about 90 ms per step)."""
import json,sys,multiprocessing as mp,experiments as X,simulate as sm
d,D=X.base(); C=X.fc_set('cal'); G=[(.035,1.),(.05,1.),(.1,1.),(.2,1.)]
def one(g):
    R=sm.run(dict(kind='mpc',S=10,pw=g[0],lam=.15,mu=g[1],floor=0,cvar=0,capq=.5,crn=1),D,d,C,'2020-03-01','2020-12-30 12:00'); m=sm.metrics(R); return g,{k:float(v) for k,v in m.items()}
if __name__=='__main__':
    o=[]
    with mp.get_context('fork').Pool(3) as p:
        for g,m in p.imap_unordered(one,G): o.append(dict(pw=g[0],lam=.15,mu=g[1],**m)); print(g,round(m['total']),round(m['peak']),round(m['genset']),flush=True); json.dump(o,open('smpc_dev.json','w'))

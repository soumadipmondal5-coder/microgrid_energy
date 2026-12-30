"""Development runs over Case A (March to December) and five rescaled copies of it, so that single peak events do not choose the settings.
usage: python dev2.py NPROC FILE.json   -> FILE_out.json with the total cost per variant and month"""
import sys,json,multiprocessing as mp,numpy as np,pandas as pd,experiments as X,simulate as sm,ems
d,D=X.base(); FC={k:X.fc_set(k) for k in('cal','gbm','agg')}
VAR=dict(base=(1,1,1),load12=(1.2,1,1),wind07=(1,1,.7),pvheavy=(1,1.6,.6),windheavy=(1,.5,1.25),small=(.8,.9,.8)); SP=('2020-03-01','2020-12-30 12:00')
def one(a):
    j,v=a; k=np.array(VAR[v],float); e=d.copy(); e[['load','pv','wind']]*=k
    c=j['cfg'] if j['cfg'].get('kind') in('rule','pso') else {q:w for q,w in dict(dict(kind='mpc',S=1,lam=.15,floor=0,pw=1.,kappa=0.),**j['cfg']).items() if w is not None}
    R=sm.run(c,D,e,FC[j.get('fc','cal')]*k[None,None,:,None],*SP); m=sm.metrics(R); return j['name'],v,dict(total=m['total'],peak=m['peak'],energy=m['energy'],wear=m['wear'],genset=m['genset'],peaks=R.imp.groupby(R.index.month).max().round(3).tolist())
if __name__=='__main__':
    J=json.load(open(sys.argv[2])); R={}; o=sys.argv[2].replace('.json','_out.json')
    with mp.get_context('fork').Pool(int(sys.argv[1])) as p:
        for n,v,m in p.imap_unordered(one,[(j,v) for j in J for v in VAR]):
            R.setdefault(n,{})[v]=m; json.dump(R,open(o,'w'))
            if len(R[n])==len(VAR): print(f"{n:30s} mean {np.mean([R[n][v]['total'] for v in VAR]):7.0f} | "+' '.join(f"{R[n][v]['total']:6.0f}" for v in VAR)+f" | peak {np.mean([R[n][v]['peak'] for v in VAR]):.0f} gen {np.mean([R[n][v]['genset'] for v in VAR]):.0f}",flush=True)

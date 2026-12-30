"""Walk-forward forecasting. usage: python forecast.py tune|final MODEL"""
import sys,os,json,itertools,numpy as np,pandas as pd,torch,lightgbm as lgb,data,models
torch.set_num_threads(1); OUT=os.environ.get('MG_OUT','out'); os.makedirs(OUT,exist_ok=True); H,L=data.H,data.L; Q=models.Q
def months(a,b): return pd.date_range(a,b,freq='MS')
def split(D,m,every=1):
    o=D['idx'][D['org']]; tr=np.where(o+pd.Timedelta(hours=H)<=m)[0]; te=np.where((o>=m)&(o<m+pd.offsets.MonthBegin(1)))[0]; return tr[::-every][::-1],te
def deep(D,m,cfg,kind,seed):
    tr,te=split(D,m,2); torch.manual_seed(seed); net=models.Net(kind,D['Xh'].shape[2],D['Xf'].shape[2],cfg['c'],cfg['p'])
    models.fit(net,D['Xh'][tr],D['Xf'][tr],D['Y'][tr],cfg['ep'],cfg['lr'],seed); return te,models.predict(net,D['Xh'][te],D['Xf'][te])
def tab(D,i):
    Yh=D['Xh'][i,:,:3]; n=len(i); f=D['Xf'][i]
    g=np.concatenate([Yh[:,-1],Yh[:,-2],Yh[:,-3:].mean(1),Yh[:,-24:].mean(1),Yh[:,-24:].max(1),Yh.mean(1)],1)
    lag=np.stack([Yh[:,(np.arange(H)%24)-24-24*k,:] for k in range(4)],0).mean(0)
    err=(Yh[:,-6:,2]-D['Xh'][i,-6:,9+1]).mean(1)[:,None] if D['Xh'].shape[2]>9 else np.zeros((n,1))
    return np.concatenate([f,np.repeat(np.concatenate([g,err],1)[:,None],H,1),lag],2).reshape(n*H,-1)
def gbm(D,m,cfg,seed):
    tr,te=split(D,m,3); A,B=tab(D,tr),tab(D,te); out=np.zeros((len(te),H,3,len(Q)),np.float32)
    for k in range(3):
        y=D['Y'][tr,:,k].ravel()
        for j,q in enumerate(Q):
            b=lgb.train(dict(objective='quantile',alpha=float(q),learning_rate=cfg['lr'],num_leaves=cfg['nl'],min_data_in_leaf=cfg['md'],feature_fraction=.7,bagging_fraction=.7,bagging_freq=1,verbose=-1,num_threads=1,seed=seed),lgb.Dataset(A,y),cfg['n'])
            out[:,:,k,j]=b.predict(B).reshape(-1,H)
    return te,np.sort(out,-1)
def naive(D,m):
    """Same hour yesterday, with empirical error quantiles per lead from the training period."""
    tr,te=split(D,m); b=lambda i:D['Xh'][i][:,(np.arange(H)%24)-24,:3]
    e=np.quantile(D['Y'][tr]-b(tr),Q,axis=0).transpose(1,2,0); return te,np.clip(b(te)[...,None]+e,0,None).astype(np.float32)
GRID={'lstm':[dict(c=c,lr=lr,ep=ep,p=.25) for c,(lr,ep) in itertools.product((16,32),((3e-3,15),(3e-3,40),(1e-2,15)))]}
GRID['tcn']=GRID['atcn']=GRID['alstm']=GRID['lstm']
GRID['gbm']=[dict(nl=nl,lr=lr,n=n,md=100) for nl,(lr,n) in itertools.product((8,31),((.03,150),(.05,150),(.05,300)))]
def run(D,name,m,cfg,seed=0): return naive(D,m) if name=='naive' else gbm(D,m,cfg,seed) if name=='gbm' else deep(D,m,cfg,name,seed)
if __name__=='__main__':
    mode,name=sys.argv[1:3]; d,D=data.load_case()
    if mode=='tune':
        res=[]
        part=os.environ.get('MG_PART'); G=GRID[name] if part is None else [GRID[name][int(i)] for i in part.split(',')]      # parts let settings run side by side
        for c in G:
            l=[]
            for m in months('2020-03','2020-05'):
                te,p=run(D,name,m,c); l.append(models.np_pinball(np.clip(p,0,None),D['Y'][te]).mean((0,1,3)))
            s=(np.mean(l,0)*data.SC); res.append(dict(cfg=c,pinball_kW=s.tolist(),score=float(s.sum()))); print(name,res[-1],flush=True)
        json.dump(res,open(f"{OUT}/tune_{name}{'' if part is None else '_p'+part[0]}.json",'w'),indent=1)
    else:
        cfg=None if name=='naive' else min(json.load(open(f"{os.environ.get('MG_CFG',OUT)}/tune_{name}.json")),key=lambda r:r['score'])['cfg']
        n=len(D['org']); seeds=[0] if name in('naive','gbm') else [int(x) for x in os.environ.get('MG_SEEDS','0,1,2').split(',')]; P=np.full((len(seeds),n,H,3,len(Q)),np.nan,np.float32)
        for si,s in enumerate(seeds):
            for m in months(*data.MONTHS):
                te,p=run(D,name,m,cfg,s); P[si,te]=np.clip(p,0,None); print(name,s,m.date(),flush=True)
        np.save(f"{OUT}/fc_{name}{os.environ.get('MG_TAG','')}.npy",P)

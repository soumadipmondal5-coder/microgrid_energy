"""Adaptive hybrid forecaster: online expert aggregation followed by online conformal quantile calibration."""
import numpy as np
from models import Q
def aggregate(E,org,Y,eta=.5,share=.02,window=None,block=6):
    """E: K x N x H x 3 x nq expert quantiles (scaled). Weights per source and lead block, exponentiated-gradient with fixed share.
    A loss of lead h for origin t is used only after hour t+h has been measured."""
    K,N,H,V,_=E.shape; nb=H//block; w=np.full((K,V,nb),1/K); out=np.full(E.shape[1:],np.nan,np.float32); W=np.zeros((N,K,V),np.float32)
    e=Y[None,...,None]-E; L=np.maximum(Q*e,(Q-1)*e).mean(-1)      # K N H V
    pos={t:i for i,t in enumerate(org)}; sc=None
    for i,t in enumerate(org):
        l=np.zeros((K,V,nb)); n=np.zeros((V,nb))
        for h in range(H):                                           # outcome of hour t-1 scores the forecast issued at t-1-h
            j=pos.get(t-1-h)
            if j is not None and np.isfinite(L[:,j,h]).all(): l[:,:,h//block]+=L[:,j,h]; n[:,h//block]+=1
        l/=np.maximum(n,1); m=l.mean(0); sc=np.where(n>0,m,0)*.02+(sc*.98 if sc is not None else np.where(n>0,m,0)*.98)
        w=w*np.exp(-eta*(l-l.min(0))/np.maximum(sc,1e-4)); w/=w.sum(0); w=(1-share)*w+share/K
        if np.isfinite(E[:,i]).all(): out[i]=np.einsum('kvh,khvq->hvq',np.repeat(w,block,2),E[:,i])
        W[i]=w.mean(2)
    return out,W
def conformal(F,org,Y,gamma=.02):
    """Online conformal (quantile tracking) offsets per source, lead and quantile, scaled by the forecast's own spread."""
    N,H,V,nq=F.shape; th=np.zeros((H,V,nq)); out=np.full_like(F,np.nan); pos={t:i for i,t in enumerate(org)}; h=np.arange(H)
    for i,t in enumerate(org):
        j=np.array([pos.get(t-1-k,-1) for k in range(H)]); ok=j>=0
        a=h[ok]; q=out[j[ok],a]; y=Y[j[ok],a]; fin=np.isfinite(q).all((1,2)); a,q,y=a[fin],q[fin],y[fin]
        if len(a):
            act=(q[...,-1]>.05)[...,None]&~((y[...,None]<=1e-3)&(q<=1e-3))      # skip hours without a usable forecast and ties at zero power
            th[a]+=gamma*(Q-(y[...,None]<=q))*act
        if np.isfinite(F[i]).all(): s=F[i][...,-1:]-F[i][...,:1]; out[i]=np.sort(np.clip(F[i]+th*s,0,None),-1)
    return out

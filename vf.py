"""Learned cost-to-go of the microgrid after the forecast horizon (stochastic dynamic programming on the measured days so far)."""
import ctypes,os,numpy as np,ems
from scipy.spatial import ConvexHull
P=ems.Par; _p=np.ctypeslib.ndpointer(np.float64,flags='C'); _i=ctypes.c_int; _d=ctypes.c_double
_f=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'vf5.so')).vfit; _f.restype=None
_f.argtypes=[_i,_p,_p,np.ctypeslib.ndpointer(np.int32,flags='C'),_p,_i,_p,_i,_i,_p,_i,_p,_i,_p,_i,_p]+[_d]*11+[_p]
U=P.cap*(1-P.smin); EG=np.linspace(0,U,10); PG=np.array([0,2,4,6,8,10,12,14,16,18,20,23,26,30,35,41,50,65,85.]); AC=np.array([0,1.5,3,4.5,6,7.5,9,10.5,12,13.5,15,17,19,21,24,27,31,36,43,52,65]); MD=np.array([0,.35,.7,1.]); NS=31
def fit(net,price,NR=3,days=365,hl=0,smooth=.3):
    """net, price: hourly history that ends at the current midnight. Regimes: equal-count classes of the daily mean net load."""
    D=min(len(net)//24,days); n=np.ascontiguousarray(net[-24*D:],float); p=np.ascontiguousarray(price[-24*D:],float); m=n.reshape(D,24).mean(1)
    wd=.5**((D-1-np.arange(D))/hl) if hl else np.ones(D); o=np.argsort(m); cw=np.cumsum(wd[o])-wd[o]/2; ed=np.interp(np.arange(1,NR)/NR,cw/wd.sum(),m[o]) if NR>1 else np.zeros(0)      # recent days weigh more (half-life hl days)
    g=np.searchsorted(ed,m).astype(np.int32); T=np.full((NR,NR),smooth); np.add.at(T,(g[:-1],g[1:]),wd[1:]); T/=T.sum(1,keepdims=True)
    V=np.zeros((NS+1,NR,len(EG),len(PG))); _f(D,n,p,g,wd,NR,np.ascontiguousarray(T),NS,len(EG),EG,len(PG),PG,len(AC),AC,len(MD),MD,U,P.pmax,P.eta,P.crep*P.cap*P.kd*(1-P.smin)**2,P.tariff,P.peak,.15,P.gmax,P.gmin,P.gcost,P.gstart,V)
    return dict(V=V,ed=ed,T=T)
_h=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'vf5.so')).hdp; _h.restype=None; _h.argtypes=[_i]*4+[_p]*3+[_i,_p,_i,_p,_i,_p]+[_d]*6+[_i,_p,_d]+[_p]*2
NZ=5; GG=np.array([0,7.5,13.,19.,25.]); HA=np.concatenate([np.arange(0,24,1.),np.arange(24,40,2.),[41,45,50,57,65,75,85.]])
def chain(rho):
    """Rouwenhorst approximation of a standard normal AR(1): nodes, transition matrix, stationary weights."""
    p=(1+rho)/2; T=np.array([[p,1-p],[1-p,p]])
    for n in range(3,NZ+1):
        A=np.zeros((n,n)); A[:-1,:-1]+=p*T; A[:-1,1:]+=(1-p)*T; A[1:,:-1]+=(1-p)*T; A[1:,1:]+=p*T; A[1:-1]/=2; T=A
    from math import comb
    return np.sqrt(NZ-1)*np.linspace(-1,1,NZ),np.ascontiguousarray(T),np.array([comb(NZ-1,i) for i in range(NZ)])/2.**(NZ-1)
def stage(M,h0,B,left,ev,q,Qs,price,rho,sdx=1.,pmin=0.):
    """Cost-to-go after the first h0 hours. ev: H x 3 expected path, q: H x 3 x 11 quantiles (kW), B: hours to the month end, left: hours from the horizon end to its month end."""
    from scipy.stats import norm
    z,T,pi=chain(rho); H=len(ev); med=q[:,:,5]
    Z=norm.ppf(Qs); off=np.zeros((H,NZ))
    for k,sg in((0,1),(1,-1),(2,-1)):
        ix=np.interp(sg*z,Z,np.arange(11.)); i=np.minimum(ix.astype(int),9); w=ix-i; d=sg*((1-w)*q[:,k][:,i]+w*q[:,k][:,i+1]-med[:,k,None]); off+=np.sign(d)*d**2
    x=np.sign(off)*np.sqrt(np.abs(off))*sdx; n=ev[:,0]-ev[:,1]-ev[:,2]; x=x-(x@pi)[:,None]+n[:,None]
    s=np.clip(left/24,0,NS); i=min(int(s),NS-1); fr=s-i; V=(1-fr)*M['V'][i]+fr*M['V'][i+1]+pmin*P.peak*PG; dm=x[-24:].mean(0); sd=max(np.sqrt(pi@(dm-pi@dm)**2)*.6,3.)
    F=np.concatenate([np.zeros((NZ,1)),norm.cdf((M['ed'][None]-dm[:,None])/sd),np.ones((NZ,1))],1); Ve=np.einsum('zg,gep->zep',np.diff(F,axis=1),V).copy(); out=np.zeros_like(Ve)
    _h(H,h0,B,NZ,np.ascontiguousarray(x),np.ascontiguousarray(price,float),T,len(EG),EG,len(PG),PG,len(HA),HA,U,P.pmax,P.eta,P.crep*P.cap*P.kd*(1-P.smin)**2,P.tariff,P.peak,len(GG),GG,P.gcost,Ve,out)
    return np.tensordot(pi,out,1)
def hull(v):
    v=v-v.min(); X,Y=np.meshgrid(EG/U,PG/50,indexing='ij'); q=ConvexHull(np.stack([X.ravel(),Y.ravel(),v.ravel()/500],1)).equations; q=q[q[:,2]<-1e-6]
    return np.unique(np.round(np.stack([-q[:,3]/q[:,2]*500,-q[:,0]/q[:,2]*500/U,-q[:,1]/q[:,2]*10],1),5),axis=0)
GN,GW=np.polynomial.hermite_e.hermegauss(9); GW=GW/GW.sum()
def smooth(v,sig,tau):
    """Expected cost-to-go when the final energy misses its plan by a normal error (sd sig, kWh). Energy that is missing below the reserve is imported over tau hours and raises the peak."""
    out=np.zeros_like(v); de=EG[1]
    for z,w in zip(GN,GW):
        e=EG+sig*z; sh=np.maximum(-e,0)/tau; e=np.clip(e,0,U); i=np.minimum((e/de).astype(int),len(EG)-2); f=(e/de-i)[:,None]; q=(1-f)*v[i]+f*v[i+1]
        out+=w*np.stack([np.interp(PG+a,PG,b)+np.maximum(PG+a-PG[-1],0)*P.peak for a,b in zip(sh,q)])
    return out
def cuts(M,w,left,sig=0.,tau=12.,pmin=0.):
    """Planes z >= a + b*energy + c*peak of the lower convex envelope of the cost-to-go, `left` hours before the month ends, regime weights w."""
    s=np.clip(left/24,0,NS); i=min(int(s),NS-1); f=s-i; v=np.tensordot(w,(1-f)*M['V'][i]+f*M['V'][i+1],1); v=smooth(v,sig,tau) if sig>0 else v; v=v-v.min()+pmin*P.peak*PG; X,Y=np.meshgrid(EG/U,PG/50,indexing='ij')
    q=ConvexHull(np.stack([X.ravel(),Y.ravel(),v.ravel()/500],1)).equations; q=q[q[:,2]<-1e-6]; b=-q[:,0]/q[:,2]*500/U; c=-q[:,1]/q[:,2]*10; a=-q[:,3]/q[:,2]*500
    k=np.unique(np.round(np.stack([a,b,c],1),6),axis=0); return k,v

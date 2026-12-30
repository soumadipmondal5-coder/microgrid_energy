"""Closed-loop simulation. Controllers share the plant, the real-time layer, the data and the information timing."""
import ctypes, numpy as np, pandas as pd, os, sys, json, time, ems, data, vf as vfm
from scipy.stats import norm
from scipy.optimize import linprog
import scipy.sparse as sp
P=ems.Par; H=36
def hindsight_peak(net,cap=450.,pmax=400.,eta=.85,step=1):
    """Smallest constant import cap that a perfectly informed battery could have held over a past window (bisection)."""
    def ok(c):
        s=cap                                     # battery starts full: an optimistic, hence lower, bound
        for x in net:
            if x>c:
                if x-c>pmax or s<x-c-1e-9: return False
                s-=x-c
            else: s=min(cap,s+eta*min(c-x,pmax))
        return True
    lo,hi=0.,max(net.max(),0.)
    for _ in range(18):
        m=(lo+hi)/2
        if ok(m): hi=m
        else: lo=m
    return hi
def scenarios(q,Q,Lc,Z):
    """Correlated scenarios from marginal quantiles. q: H x 3 x nq (kW). Lc: Cholesky factor per source. Z: S x 3 x H normal draws."""
    S=Z.shape[0]; out=np.zeros((S,H,3)); xq=np.concatenate([[0.],Q,[1.]])
    for k in range(3):
        u=norm.cdf(Z[:,k]@Lc[k].T); lo=np.maximum(q[:,k,:1]-(q[:,k,1:2]-q[:,k,:1]),0); hi=q[:,k,-1:]+(q[:,k,-1:]-q[:,k,-2:-1])
        full=np.concatenate([lo,q[:,k],hi],1)
        j=np.clip(np.searchsorted(xq,u,'right')-1,0,len(xq)-2); a=(u-xq[j])/(xq[j+1]-xq[j]); h=np.arange(H)[None]
        out[...,k]=full[h,j]*(1-a)+full[h,j+1]*a
    return out
try:
    _c=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'pso.so')).psof; _c.restype=None; _p=np.ctypeslib.ndpointer(np.float64,flags='C'); _d=ctypes.c_double
    _c.argtypes=[ctypes.c_int]*2+[_p]*3+[_d]*4+[ctypes.c_int]+[_d]*10+[_p]*2
    _h=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'pso.so')).hcap; _h.restype=_d; _h.argtypes=[ctypes.c_int,_p,_d,_d,_d,_d]
except OSError: _c=_h=None                               # without the compiled file (gcc -O3 -shared -fPIC -o pso.so pso.c -lm) the NumPy version is used
WQ=np.array([.075,.075,.1,.1,.1,.1,.1,.1,.1,.075,.075])      # probability mass around each of the eleven quantiles
def cap_history(net,rem,days,rho):
    """Hindsight caps of all past windows as long as the rest of the month (at least 3 days), one window per day of the last `days` days, times rho."""
    L=int(max(rem,72)); net=np.ascontiguousarray(net[-24*days:] if days else net,np.float64); a=range(len(net)-L,-1,-24)
    f=(lambda x:_h(len(x),x,450.,400.,.85,450.)) if _h is not None else hindsight_peak
    return rho*np.sort([f(net[i:i+L].copy()) for i in a]) if len(net)>L else np.zeros(1)
def terminal_caps(net,L,W,days,rho,G=6,res=0.):
    """Import cap that past windows of L hours would have needed, for G values of the battery energy at their start. W windows, evenly spread over the ranking."""
    net=np.ascontiguousarray(net[-24*days:],np.float64); L=min(L,max(len(net)-24*W,72)); st=list(range(len(net)-L,-1,-24)); eg=np.maximum(np.linspace(0,450.,G)-res,0.)
    C=np.array([[_h(L,net[i:i+L].copy(),450.,400.,.85,e) for e in eg] for i in st]); C=C[np.argsort(C[:,G//2],kind='stable')]
    return rho*C[np.round(np.linspace(0,len(C)-1,W)).astype(int)]
def price_steps(caps,pk,K=6):
    """Share of past windows whose cap lies below an import level = probability that a new peak at this level could have been avoided."""
    hi=caps[caps>pk]; n=len(caps)
    if len(hi)==0: return np.full(K,1e4),np.ones(K)
    e=np.unique(np.quantile(hi,np.linspace(1/K,1,K))); e=np.concatenate([[pk],e]); e=e[np.concatenate([[True],np.diff(e)>1e-6])]; w=np.diff(e); p=np.array([(caps<=(a+b)/2).mean() for a,b in zip(e[:-1],e[1:])])
    w=np.append(w,1e4)[:K+1]; p=np.append(p,1.)[:K+1]
    if len(w)>K: w=np.append(w[:K-1],1e4); p=np.append(p[:K-1],1.)
    return np.append(w,np.zeros(K-len(w))),np.append(p,np.ones(K-len(p)))
_vc={}
def vfit(n,p,NR,days,hl=0):
    """Fit of the learned cost-to-go, kept in memory and on disk under a hash of its inputs and of the code."""
    import hashlib,pickle
    here=os.path.dirname(os.path.abspath(__file__)); k=hashlib.sha1(n[-24*days:].tobytes()+p[-24*days:].tobytes()+repr((NR,days,hl,.3)).encode()+open(f'{here}/vf.c','rb').read()+b''.join(a.tobytes() for a in(vfm.EG,vfm.PG,vfm.AC,vfm.MD))).hexdigest()
    if k in _vc: return _vc[k]
    f=f'{here}/.vcache/{k}.pkl'
    if os.path.exists(f): _vc[k]=pickle.load(open(f,'rb'))
    else:
        _vc[k]=vfm.fit(n,p,NR,days,hl)
        if os.path.isdir(f'{here}/.vcache'): t=f'{f}.{os.getpid()}'; pickle.dump(_vc[k],open(t,'wb')); os.replace(t,f)
    return _vc[k]
class PSO:
    """Particle swarm search over the 36 h battery and genset plan with the deterministic MPC objective (no flexible load)."""
    def __init__(s,n=60,it=80,seed=0,pw=1.,exp=False): s.pw=pw; s.exp=exp; s.n,s.it=n,it; s.r=np.random.default_rng(seed); s.prev=None
    def dec(s,x): g=np.clip(x[:,H:],0,P.gmax); return np.where(g<P.gmin,0,g)
    def f(s,x,net0,pr,e0,ref,lam):
        if _c is None: return s.f_numpy(x,net0,pr,e0,ref,lam)
        o,k=np.empty(len(x)),np.empty(len(x)); c=lambda v:np.ascontiguousarray(v,np.float64)
        _c(len(x),H,c(x),c(net0),c(pr),e0,ref,lam,s.pw,int(s.exp),P.tariff,P.peak,P.gmax,P.gmin,P.gcost,P.gstart,P.cap*(1-P.smin),P.crep*P.cap*P.kd*(1-P.smin)**2,P.eta,P.pmax,o,k); return o,k
    def f_numpy(s,x,net0,pr,e0,ref,lam):
        E=np.full(len(x),e0); G=s.dec(x); c=G.sum(1)*P.gcost+P.gstart*((G>0)&(np.pad(G,((0,0),(1,0)))[:,:-1]==0)).sum(1); pk=np.full(len(x),float(ref)); U=P.cap*(1-P.smin); k=P.crep*P.cap*P.kd*(U/P.cap)**2
        for h in range(H):
            net=net0[h]-G[:,h]; pb=np.clip(x[:,h],-np.minimum(P.pmax,(U-E)/P.eta),np.minimum(P.pmax,E)); pb=np.where((net-pb<0)&(pb>0),np.maximum(net,0),pb); r=net-pb
            c+=np.maximum(r,0)*(pr[h]+P.tariff)-s.exp*np.maximum(-r,0)*max(pr[h],0); pk=np.maximum(pk,r); d=np.maximum(pb,0); dep=1-E/U
            c+=k*((dep+d/U)**2-dep**2); E=E-np.where(pb>=0,pb,pb*P.eta)
        return c+s.pw*P.peak*pk-lam*E,pk
    def __call__(s,net,pr,e0,ref,lam):
        X=np.concatenate([s.r.normal(0,30,(s.n,H)),s.r.normal(-10,10,(s.n,H))],1); X[:3]=0; X[0,:H]=net; X[2,:H]=np.maximum(net-ref,0)+np.minimum(net,0)
        if s.prev is not None: X[3]=np.concatenate([np.append(s.prev[1:H],0),np.append(s.prev[H+1:],0)])
        V=np.zeros_like(X); B=X.copy(); fb=s.f(X,net,pr,e0,ref,lam)[0]; g=B[fb.argmin()].copy()
        for i in range(s.it):
            w=.9-.5*i/s.it; V=w*V+1.7*s.r.random(X.shape)*(B-X)+1.7*s.r.random(X.shape)*(g-X); V=np.clip(V,-60,60); X=X+V
            y=s.f(X,net,pr,e0,ref,lam)[0]; m=y<fb; B[m]=X[m]; fb[m]=y[m]; g=B[fb.argmin()].copy()
        s.prev=g; pb=float(np.clip(g[0],-min(P.pmax,(P.cap*(1-P.smin)-e0)/P.eta),min(P.pmax,e0)))
        return pb,float(s.f(g[None],net,pr,e0,ref,lam)[1][0]),float(s.dec(g[None])[0,0])
def run(cfg,D,d,fc,start,end,outage=None,perturb=None):
    """cfg: kind in rule|mpc|pso; S; lam (terminal value NOK/kWh); floor (share of hindsight peak); cvar; cap (rule)."""
    Y=d[['load','pv','wind']].values; price=d.price.values; idx=d.index; pos={t:i for i,t in enumerate(D['org'])}
    a,b=idx.get_loc(pd.Timestamp(start)),idx.get_loc(pd.Timestamp(end)); kind=cfg['kind']; S=cfg.get('S',1); X=bool(cfg.get('exp'))
    Qs=np.array([.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95]); m=ems.MPC(P,S,cfg.get('cvar',0.),pw=cfg.get('pw',1.),W=cfg.get('W',0),NC=400 if cfg.get('vf') else 1 if cfg.get('pwt') else 0) if kind=='mpc' else None
    pso=PSO(seed=cfg.get('seed',0),pw=cfg.get('pw',1.),exp=X) if kind=='pso' else None
    rng=np.random.default_rng(cfg.get('seed',7)); C=[np.linalg.cholesky(np.exp(-np.abs(np.subtract.outer(range(H),range(H)))/t)+1e-9*np.eye(H)) for t in cfg.get('tau',(6.,4.,8.))]
    Z0=rng.standard_normal((max(S//2,1),3,H))                 # common random numbers: the same draws at every hour (crn)
    h0=cfg.get('sdp',0)
    if h0: P0=type('Par0',(P,),dict(H=h0)); m=ems.MPC(P0,1,NC=600); m.sdp=True      # short MILP; the stochastic dynamic program supplies the cost of all later hours
    if m is not None: m.capq=cfg.get('capq')
    if m is not None and cfg.get('Er'):                         # terminal reserve: the lowest Er kWh of stored energy are worth vr NOK/kWh more
        w=P.cap/m.J*(1-P.smin); j=m.J-1-np.arange(m.J); m.res=cfg['vr']*np.clip(cfg['Er']/w-j,0,1)
    soc=P.cap*P.soc0; on=0; bl=0.; mon=None; pk=0.; fl=0.; rec=[]; tm=[]
    net_all=Y[:,0]-Y[:,1]-Y[:,2]; M=None; em=[]
    for t in range(a,b):
        if idx[t].month!=mon: mon=idx[t].month; pk=0.
        g=not(outage is not None and outage[t]); nd=idx[t].days_in_month
        if cfg.get('floor') and (t==a or idx[t].hour==0): fl=cfg['floor']*hindsight_peak(net_all[max(0,t-24*28):t])
        left=(nd-idx[t].day)/nd; ref=max(pk,fl*(left>0.15)) if cfg.get('floor') else max(pk,cfg.get('fix',0.))
        steps=None; term=None
        if cfg.get('W'):                                        # terminal peak cost: windows as long as the rest of the month after the horizon
            B=(nd-idx[t].day+1)*24-idx[t].hour; L=B-H if B-H>=72 else (B-H+30*24 if B<H else 72)
            if t==a or idx[t].hour==0 or L!=Lp: 
                if t==a or idx[t].hour==0 or abs(L-Lp)>24: tc=terminal_caps(net_all[:t],L,cfg['W'],cfg.get('days',365),cfg.get('rho',1.),res=cfg.get('res',0.)); Lp=L
            term=(tc,B)
        if cfg.get('adp'):                                      # adaptive peak price
            if t==a or idx[t].hour==0: caps=cap_history(net_all[max(0,t-24*cfg.get('days',365)):t],(nd-idx[t].day+1)*24,cfg.get('days',365),cfg['adp'])
            steps=price_steps(caps,pk); steps=(steps[0],np.maximum(steps[1],cfg.get('pmin',0.))*cfg.get('pw',1.)) 
        if cfg.get('pwe'):                                      # energy-aware peak price: a full battery holds the month's peak, an emptying one accepts a higher peak early
            lo,hi,ex=cfg['pwe']; w=lo+(hi-lo)*max((soc-P.smin*P.cap)/(P.cap*(1-P.smin)),0.)**ex; steps=(np.array([1e4,0,0,0,0,0.]),np.array([w,1,1,1,1,1.]))
        if cfg.get('pwt'):                                      # adaptive peak price: rises from p0 to the full tariff as the month runs out of days in which a higher peak could still occur
            p0,k=cfg['pwt']; el=((idx[t].day-1)*24+idx[t].hour)/(nd*24-H); w=p0+(1-p0)*min(el,1.)**k
            B=(nd-idx[t].day+1)*24-idx[t].hour; tq=(np.array([[0.,0.,(cfg.get('p1',p0) if B<H else w)*P.peak]]),B)       # B < H: the ending month's peak is paid in full, hours of the next month form its own first peak
        if cfg.get('fq'):                                       # reference: quantile of the caps that past windows as long as the rest of the month needed
            if t==a or idx[t].hour==0: fl=float(np.quantile(cap_history(net_all[:t],(nd-idx[t].day+1)*24,cfg.get('days',365),1.),cfg['fq']))*cfg.get('rho',1.)
            ref=max(pk,fl)
        if (cfg.get('vf') or h0) and (M is None or (idx[t].hour==0 and idx[t].dayofweek==0)):      # learned cost-to-go, refitted every Monday on all days measured so far
            u=t-idx[t].hour; M=vfit(net_all[:u],price[:u],cfg.get('NR',3),cfg.get('days',365),cfg.get('hl',0))
        t0=time.perf_counter(); vq=tq if cfg.get('pwt') else None
        if kind=='rule':
            n=net_all[t]; c=cfg['capr']*Y[max(0,t-24*28):t,0].mean() if 'capr' in cfg else cfg['cap']; plan=dict(pb=(n if n<0 else (n if soc>cfg['soc_hi']*P.cap else max(n-c,0))),gen=0.,on=0,dr=0.,cap=max(c,0))
            if n>=0 and soc<cfg['soc_lo']*P.cap: plan['pb']=-max(c-n,0) if n<c else n-c
        else:
            if cfg.get('fc')=='perfect': tr=Y[t:t+H]; tr=np.concatenate([tr,Y[t-24:t][:H-len(tr)]]) if len(tr)<H else tr; q=np.repeat(tr[:,:,None],11,2)
            else: q=fc[pos[t]]*data.SC[None,:,None]
            if perturb is not None: q=q*perturb[t][None,:,None]
            med=q[:,:,5]; pr=data.known_price(price,idx,t)
            if cfg.get('fc')=='perfect': pr=np.append(price[t:t+H],price[t-24:t])[:H]
            if S==1 and 'kappa' in cfg:                          # expected value of the calibrated distribution plus a share kappa of the step to the adverse 0.6 (load) and 0.4 (PV, wind) quantiles
                ev=q@WQ; ad=np.stack([q[:,0,6],q[:,1,4],q[:,2,4]],1); sc=((1-cfg['kappa'])*ev+cfg['kappa']*ad)[None]
            elif S==1: k=cfg.get('ql',0); sc=np.stack([q[:,0,5+k],q[:,1,5-k],q[:,2,5-k]],1)[None]
            else:
                z=Z0 if cfg.get('crn') else rng.standard_normal((S//2,3,H)); sc=scenarios(q,Qs,C,np.concatenate([z,-z]))
            net=sc[:,:,0]-sc[:,:,1]-sc[:,:,2]; e0=soc-P.smin*P.cap
            if h0:
                B=(nd-idx[t].day+1)*24-idx[t].hour; left=B-H if B>H else B-H+24*(idx[t]+pd.Timedelta(hours=H)).days_in_month
                v0=vfm.stage(M,h0,B,left,sc[0],q,Qs,pr,cfg.get('rho_e',.9),cfg.get('sdx',1.),cfg.get('pmin',0.)); plan=m.solve(net[:,:h0],med[:h0,0],pr[:h0],e0,ref,on,bl,0.,1.,X,vf=(vfm.hull(v0),B))
            if cfg.get('vf'):
                B=(nd-idx[t].day+1)*24-idx[t].hour; left=B-H if B>=H else B-H+24*(idx[t]+pd.Timedelta(hours=H)).days_in_month
                mu=net[0,12:].mean(); em.append(mu); er=[net_all[t-i-24:t-i].mean()-em[-1-i-36] for i in range(0,min(len(em)-36,24*60),6)] if len(em)>60 else []      # daily-mean errors of the forecasts whose hours have passed
                sd=np.sqrt(np.mean(np.square(er))) if len(er)>20 else 10.; F=np.concatenate([[0.],norm.cdf((M['ed']-mu)/sd),[1.]]); vq=(vfm.cuts(M,np.diff(F),left,cfg.get('sig',0.)*24*sd,cfg.get('tau_s',12.),cfg.get('pmin',0.))[0],B)
            lam=cfg['lam'] if 'mu' not in cfg else cfg['mu']*(np.mean(price[max(0,t-24*28):t])+P.tariff)      # terminal value: share mu of the mean import price of the last 28 days
            if h0: pass
            elif kind=='mpc' and cfg.get('ens'):                    # consensus: one plan per forecast member, then the mean of the first-hour decisions
                Z=[]; tot=np.array([1,-1,-1.])
                for lv in cfg['ens']:
                    k=5+lv; off=(q[:,0,k]-q[:,0,5])-(q[:,1,10-k]-q[:,1,5])-(q[:,2,10-k]-q[:,2,5]); Z.append(m.solve(net+cfg.get('es',1.)*off,med[:,0],pr,e0,ref,on,bl,lam,1.,X,steps=steps,term=term,vf=vq))
                o1=np.mean([z['on'] for z in Z])>=.5; plan=dict(pb=float(np.mean([z['pb'] for z in Z])),cap=float(np.mean([z['cap'] for z in Z])),dr=float(np.mean([z['dr'] for z in Z])),on=o1,gen=float(np.mean([z['gen'] for z in Z if z['on']])) if o1 else 0.)
            elif kind=='mpc': plan=m.solve(net,med[:,0],pr,e0,ref,on,bl,lam,1.,X,steps=steps,term=term,vf=vq)
            else: pb,c,ge=pso(net[0],pr,e0,ref,lam); plan=dict(pb=pb,cap=c,gen=ge,on=0,dr=0.)
        tm.append(time.perf_counter()-t0)
        if plan['dr']<0: plan['dr']=-min(-plan['dr'],bl)
        r=ems.realtime(P,plan,Y[t,0],Y[t,1]+Y[t,2],soc,max(plan['cap'],ref),g,X and kind!='rule')
        st=(r['gen']>0.1)*(1-on); on=int(r['gen']>0.1); bl=min(max(bl+r['dr'],0),P.drmax); soc=r['soc']; pk=max(pk,r['imp'])
        rec.append((r['imp'],r['cur'],r['pb'],soc,r['gen'],r['dr'],r['shed'],st,ref,plan['cap']))
    R=pd.DataFrame(rec,index=idx[a:b],columns=['imp','cur','pb','soc','gen','dr','shed','start','ref','cap']); R[['load','pv','wind']]=Y[a:b]; R['price']=price[a:b]
    R['sold']=R.cur*(R.price>0) if X else 0.; R['cur']-=R.sold; R.attrs['ms']=1000*np.mean(tm); R.attrs['nmip']=getattr(m,'nmip',0); R.attrs['nfrac']=getattr(m,'nfrac',0); R.attrs['bad']=getattr(m,'bad',0); return R
def metrics(R):
    e=(R.imp*(R.price+P.tariff)).sum(); pk=R.imp.groupby([R.index.year,R.index.month]).max(); w,cy=ems.rainflow_cost(np.append(P.cap*P.soc0,R.soc.values),P)
    g=R.gen.sum()*P.gcost+R.start.sum()*P.gstart; dr=P.drc*R.dr.clip(lower=0).sum(); ren=(R.pv+R.wind).sum(); dso=(P.cap*P.soc0-R.soc.iloc[-1])*(R.price+P.tariff).mean()
    bal=R.load-R.dr-R.pv-R.wind-R.gen-R.pb-R.imp+R.cur+R.sold-R.shed; rev=(R.sold*R.price).sum()
    return dict(total=e+P.peak*pk.sum()+w+g+dr+dso-rev,export_rev=rev,energy=e,peak=P.peak*pk.sum(),wear=w,genset=g,flex=dr,soc_adj=dso,mean_peak_kW=pk.mean(),max_peak_kW=pk.max(),
        curtail_pct=100*R.cur.sum()/ren,self_suff_pct=100*(1-(R.imp.sum()+R.gen.sum())/R.load.sum()),self_cons_pct=100*(1-R.cur.sum()/ren),import_kWh=R.imp.sum(),efc=cy,shed_kWh=R.shed.sum(),max_balance_err=bal.abs().max(),ms=R.attrs.get('ms',np.nan),n_milp=R.attrs.get('nmip',0),n_frac=R.attrs.get('nfrac',0),n_timelimit=R.attrs.get('bad',0))

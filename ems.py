"""Microgrid model, dispatch controllers and closed-loop simulator."""
import numpy as np, highspy, scipy.sparse as sp
EURNOK=10.72
class Par:
    cap=500.; pmax=400.; eta=.85; soc0=.5; smin=.1; smax=1.       # battery (benchmark values; 10 % reserve is ours)
    tariff=.05; peak=49.                                         # NOK/kWh, NOK/kW-month (benchmark)
    gmax=25.; gmin=7.5; gcost=.100*EURNOK; gstart=5.              # genset, 100 EUR/MWh (Aaslid et al.)
    drf=.10; drmax=10.; drc=.10                                  # flexible load share, backlog kWh, NOK/kWh
    crep=100*EURNOK; kd=3.092e-4                                 # battery replacement cost per kWh; fade per cycle = kd*DoD^2
    nseg=5; voll=5.*EURNOK; pexp=0.; H=36
    @classmethod
    def seg(c):                                                  # marginal wear cost per kWh discharged in each depth segment
        J=c.nseg; f=(1-c.smin)/J; return np.array([c.crep*c.kd*((j+1)**2-j**2)*f for j in range(J)])
def rainflow_cost(soc,P):
    """Ex-post wear cost by rainflow counting, cost = Crep*E*kd*DoD^2 per full cycle."""
    soc=np.asarray(soc)/P.cap; x=[soc[0]]
    for v in soc[1:]:
        if v==x[-1]: continue
        if len(x)>1 and (x[-1]-x[-2])*(v-x[-1])>0: x[-1]=v
        else: x.append(v)
    st=[];full=[]
    for v in x:
        st.append(v)
        while len(st)>=4:
            a,b,c,e=st[-4:]
            if abs(c-b)<=abs(b-a) and abs(c-b)<=abs(e-c): full.append(abs(c-b)); del st[-3:-1]
            else: break
    half=np.abs(np.diff(st)); f=lambda z:(np.asarray(z)**2).sum() if len(z) else 0.
    return P.crep*P.cap*P.kd*(f(full)+.5*f(half)), (np.sum(full)+.5*np.sum(half))
class MPC:
    """Rolling-horizon scheduler. S=1: deterministic MILP with genset commitment in every hour.
    S>1: two-stage scenario program. The decision of the first hour is common to all scenarios (commitment is binary); all later
    decisions are recourse in each scenario, with the commitment relaxed because they are planned again one hour later."""
    def __init__(s,P,S,cvar=0.,alpha=.8,milp=True,pw=1.,W=0,G=6,NC=0):          # W: past windows in the terminal peak cost, G: energy grid points; pw: share of the monthly peak tariff seen by the horizon
        s.P,s.S=P,S; s.cold=S>1; H=s.H=P.H; J=P.nseg; s.J=J; n=0; s.ix={}; s.K=6; s.pw=pw; s.cv=cvar; s.al=alpha
        def add(k,*sh):
            nonlocal n; m=int(np.prod(sh)); s.ix[k]=np.arange(n,n+m).reshape(sh); n+=m
        for k in('u','st','gm','dn','up','bl','w','imp','sh'): add(k,S,H)
        for k in('dj','cj','e'): add(k,S,H,J)
        add('pk',S); add('ps',S,s.K); add('var',1); add('ex',S); add('pf',S if S>1 else 1); add('z',max(W,1)); add('zv',1); add('eT',1); s.NC=NC; s.W,s.G=W,G; s.n=n
        R=[];C=[];V=[];s.lo=[];s.hi=[];r=0
        def row(t,lo,hi):
            nonlocal r
            for c,v in t: R.append(r);C.append(c);V.append(v)
            s.lo.append(lo);s.hi.append(hi); r+=1; return r-1
        I=s.ix; INF=highspy.kHighsInf; s.rbal=np.zeros((S,H),int); s.rini=np.zeros((S,J),int); s.rst=np.zeros(S,int); s.rbl=np.zeros(S,int); s.rps=[]; s.rpk=[]; s.rpf=[]
        for k in range(S):
            for h in range(H):
                row([(I['gm'][k,h],1),(I['u'][k,h],-P.gmax)],-INF,0)
                if S==1 or h==0: row([(I['gm'][k,h],1),(I['u'][k,h],-P.gmin)],0,INF)
                a=row([(I['st'][k,h],1),(I['u'][k,h],-1)]+([(I['u'][k,h-1],1)] if h else []),0,INF)
                b=row([(I['bl'][k,h],1),(I['dn'][k,h],-1),(I['up'][k,h],1)]+([(I['bl'][k,h-1],-1)] if h else []),0,0)
                if h==0: s.rst[k],s.rbl[k]=a,b
                s.rbal[k,h]=row([(I['gm'][k,h],1),(I['imp'][k,h],1),(I['w'][k,h],-1),(I['sh'][k,h],1),(I['dn'][k,h],1),(I['up'][k,h],-1)]
                    +[(I['dj'][k,h,j],1) for j in range(J)]+[(I['cj'][k,h,j],-1) for j in range(J)],0,0)
                for j in range(J):
                    a=row([(I['e'][k,h,j],1),(I['cj'][k,h,j],-P.eta),(I['dj'][k,h,j],1)]+([(I['e'][k,h-1,j],-1)] if h else []),0,0)
                    if h==0: s.rini[k,j]=a
                a=row([(I['pk'][k],1),(I['imp'][k,h],-1)],0,INF)
                if W or NC: s.rpk.append(a); s.rpf.append(row([(I['pf'][k],1),(I['imp'][k,h],-1)],-INF,INF))      # pf: peak of a month that ends inside the horizon
            if k:                                                # first-hour decision common to all scenarios
                row([(I['dj'][k,0,j],1) for j in range(J)]+[(I['cj'][k,0,j],-1) for j in range(J)]+[(I['dj'][0,0,j],-1) for j in range(J)]+[(I['cj'][0,0,j],1) for j in range(J)],0,0)
                for v in('u','gm','dn','up'): row([(I[v][k,0],1),(I[v][0,0],-1)],0,0)
            s.rps.append(row([(I['ps'][k,j],1) for j in range(s.K)]+[(I['pk'][k],-1)],0,INF))       # peak above the month's maximum, split into price steps
            row([(I['ex'][k],1),(I['pk'][k],-1),(I['var'][0],1)],0,INF)
        if W:                                                    # z_w >= peak so far or planned; z_w >= cap needed in past window w when it starts with the final battery energy
            assert S==1; s.eg=np.linspace(0,P.cap*(1-P.smin),G); s.rz=np.zeros((W,G-1),int)
            for w in range(W):
                row([(I['z'][w],1),(I['pk'][0],-1)],0,INF)
                for i in range(G-1): s.rz[w,i]=row([(I['z'][w],1)]+[(I['e'][0,H-1,j],0.01) for j in range(J)],-INF,INF)
        if NC and S==1:                                          # learned cost-to-go: zv >= a + b*final energy + c*peak, planes filled in at every solve
            assert S==1; row([(I['eT'][0],1)]+[(I['e'][0,H-1,j],-1) for j in range(J)],0,0); s.rc=np.array([row([(I['zv'][0],1),(I['eT'][0],.01),(I['pk'][0],-.01)],-INF,INF) for _ in range(NC)]); s.ncut=NC
        s.lb=np.zeros(n); s.ub=np.full(n,INF); s.ub[I['u']]=1; s.ub[I['bl']]=P.drmax; s.ub[I['bl'][:,-1]]=0
        s.ub[I['dj']]=P.pmax; s.ub[I['cj']]=P.pmax; s.ub[I['e']]=P.cap/J
        s.cost=np.zeros(n); s.cost[I['gm']]=P.gcost/S; s.cost[I['st']]=P.gstart/S; s.cost[I['dn']]=P.drc/S
        s.cost[I['sh']]=P.voll/S; s.cost[I['dj']]=P.seg()/S; s.cost[I['w']]=1e-4/S
        s.cost[I['z']]=P.peak/W if W else 0.; s.cost[I['zv']]=1. if NC and S==1 else 0.; pw=0. if (W or NC) and S==1 else pw; s.cost[I['ex']]=pw*P.peak*cvar/((1-alpha)*S); s.cost[I['ps']]=pw*P.peak*(1-cvar)/S; s.cost[I['var'][0]]=pw*P.peak*cvar
        A=sp.csc_matrix((V,(R,C)),shape=(r,n)); A.sort_indices()
        lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=r; lp.col_cost_=s.cost; lp.col_lower_=s.lb; lp.col_upper_=s.ub
        lp.row_lower_=np.array(s.lo,float); lp.row_upper_=np.array(s.hi,float)
        lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; s.ie=I['e'][0,H-1]
        s.gap=.005; s.capq=None; s.nmip=0; s.nfrac=0; s.gaps=[]; s.iu=(I['u'][0] if S==1 else I['u'][0,:1]).astype(np.int32)      # binary commitment states
        def mk():
            h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('mip_rel_gap',s.gap); h.setOptionValue('threads',1); h.passModel(lp); return h
        s.hl=mk(); s.hm=None
        if milp:
            it=[highspy.HighsVarType.kContinuous]*n
            for i in s.iu: it[i]=highspy.HighsVarType.kInteger
            lp.integrality_=it; s.hm=mk()
    def solve(s,*a,**k):
        """Relaxation first: 0/1 states mean that it is the MILP optimum. Otherwise a few integer schedules (relaxation rounded at three
        thresholds, genset off) are priced; the best is taken if it lies within the 0.5 % gap of the relaxation, which is a lower bound.
        Otherwise branch and bound starts from that schedule and stops at the same gap. With S>1 there is one binary, so both values are priced."""
        r=s._solve(s.hl,*a,**k)
        if s.hm is None or not r['frac']: return r
        s.nfrac+=1; b=None; n=len(s.iu); tol=lambda q:max(s.gap*abs(q['obj']),.05); one=s.S>1
        for u in ([(0.,),(1.,)] if one else dict.fromkeys([tuple((r['u']>x).astype(float)) for x in(.5,.2,.02)]+[(0.,)*n])):
            s.hl.changeColsBounds(n,s.iu,np.array(u),np.array(u)); q=s._solve(s.hl,*a,**k)
            if b is None or q['obj']<b['obj']: b=q
            if not one and b['obj']-r['obj']<=tol(b): break
        s.hl.changeColsBounds(n,s.iu,np.zeros(n),np.ones(n)); s.gaps.append((b['obj']-r['obj'])/max(abs(b['obj']),1e-9))
        if one or b['obj']-r['obj']<=tol(b): return b
        s.nmip+=1; return s._solve(s.hm,*a,start=b['x'],**k)
    sdp=False; res=None                                                    # extra terminal value of each energy segment (NOK/kWh)
    def _solve(s,h,net,load,price,esoc,pkref,on,bl,lam,grid=1.,exp=False,start=None,steps=None,term=None,vf=None):
        """net: S x H scenarios of load-pv-wind (kW). load: H, for the flexible share. esoc: energy above reserve."""
        P,I,S,H,J=s.P,s.ix,s.S,s.H,s.J; w=P.cap/J*(1-P.smin); i32=lambda v:np.asarray(v).ravel().astype(np.int32)
        ch=lambda ix,lo,hi: h.changeColsBounds(np.size(ix),i32(ix),np.broadcast_to(np.asarray(lo,float),np.size(ix)).copy(),np.broadcast_to(np.asarray(hi,float),np.size(ix)).copy())
        ch(I['e'],0,w); f=P.drf*np.maximum(load,0); ch(I['dn'],0,np.tile(f,S)); ch(I['up'],0,np.tile(f+P.drmax/6,S)); ch(I['pk'],pkref,highspy.kHighsInf)
        ch(I['imp'],0,highspy.kHighsInf if grid else 0.); h.changeColsCost(S*H,i32(I['imp']),np.tile((price+P.tariff)/S,S))
        if exp: h.changeColsCost(S*H,i32(I['w']),np.tile((1e-4-np.maximum(price,0))/S,S))      # surplus is sold at the spot price
        h.changeColsCost(S*J,i32(I['e'][:,-1,:]),-(np.full(S*J,lam) if s.res is None else np.tile(lam+s.res,S))/S)
        for k in range(S):
            for t in range(H): h.changeRowBounds(int(s.rbal[k,t]),float(net[k,t]),float(net[k,t]))
            for j in range(J):
                v=float(np.clip(esoc-j*w,0,w)); h.changeRowBounds(int(s.rini[k,J-1-j]),v,v)   # shallow segments (cheap) empty first
            h.changeRowBounds(int(s.rst[k]),-float(on),highspy.kHighsInf); h.changeRowBounds(int(s.rbl[k]),float(bl),float(bl))
            h.changeRowBounds(int(s.rps[k]),-float(pkref),highspy.kHighsInf)
        if steps is not None:                                   # adaptive price: widths (kW) and prices (share of the tariff) of the steps above the month's maximum
            ch(I['ps'],0,np.tile(steps[0],S)); h.changeColsCost(S*s.K,i32(I['ps']),np.tile(P.peak*np.asarray(steps[1])/S,S))
        if term is not None:                                    # term: (caps W x G for the energy grid, hours until the month ends)
            caps,B=term; cross=B<H; I_=highspy.kHighsInf
            for t in range(H):
                a=cross and t<B; h.changeRowBounds(int(s.rpk[t]),-I_ if a else 0.,I_); h.changeRowBounds(int(s.rpf[t]),0. if a else -I_,I_)
            ch(I['pk'],0. if cross else pkref,I_); ch(I['pf'],pkref if cross else 0.,I_); h.changeColCost(int(I['pf'][0]),P.peak if cross else 0.)
            h.changeRowBounds(int(s.rps[0]),-I_,I_); sl=np.diff(caps,axis=1)/np.diff(s.eg)      # <= 0
            for w in range(s.W):
                for i in range(s.G-1):
                    q=int(s.rz[w,i]); h.changeRowBounds(q,float(caps[w,i]-sl[w,i]*s.eg[i]),I_)
                    for c in s.ie: h.changeCoeff(q,int(c),float(-sl[w,i]))
        if vf is not None and S>1:                              # scenario program with the adaptive peak price: every scenario has its own peak of this month (pk) and, when the month ends inside the horizon, pf for the ending month and pk for the next
            K,B=vf; cross=B<H; I_=highspy.kHighsInf
            for k in range(S):
                for t in range(H):
                    a=cross and t<B; q=k*H+t; h.changeRowBounds(int(s.rpk[q]),-I_ if a else 0.,I_); h.changeRowBounds(int(s.rpf[q]),0. if a else -I_,I_)
                h.changeRowBounds(int(s.rps[k]),0. if cross else -float(pkref),I_)
            ch(I['pk'],0. if cross else pkref,I_); ch(I['pf'],pkref if cross else 0.,I_); h.changeColsCost(S,i32(I['pf']),np.full(S,P.peak/S if cross else 0.)); h.changeColsCost(S*s.K,i32(I['ps']),np.full(S*s.K,K[0,2]/S))
        elif vf is not None:                                      # vf: (planes K x 3, hours until the month ends)
            K,B=vf; cross=B<=H if s.sdp else B<H; I_=highspy.kHighsInf; m=len(K)
            for t in range(H):
                a=cross and t<B; h.changeRowBounds(int(s.rpk[t]),-I_ if a else 0.,I_); h.changeRowBounds(int(s.rpf[t]),0. if a else -I_,I_)
            ch(I['pk'],0. if cross else pkref,I_); ch(I['pf'],pkref if cross else 0.,I_); h.changeColCost(int(I['pf'][0]),P.peak if cross else 0.); h.changeRowBounds(int(s.rps[0]),-I_,I_)
            eT,pk_=int(I['eT'][0]),int(I['pk'][0]); assert m<=s.NC,m
            for i in range(m): q=int(s.rc[i]); h.changeCoeff(q,eT,-K[i,1]); h.changeCoeff(q,pk_,-K[i,2])
            h.changeRowsBounds(s.NC,s.rc.astype(np.int32),np.concatenate([K[:,0],np.full(s.NC-m,-I_)]),np.full(s.NC,I_)) 
        if s.cold: h.clearSolver()
        h.setOptionValue('time_limit',h.getRunTime()+20.)          # HiGHS counts the time of all earlier calls, so the limit moves with it
        if start is not None: h.setSolution(len(start),np.arange(len(start),dtype=np.int32),start)
        h.run(); q=h.getModelStatus()
        if q==highspy.HighsModelStatus.kUnknown: h.clearSolver(); h.run(); q=h.getModelStatus(); s.ncold=getattr(s,'ncold',0)+1     # numerical trouble after a warm start: solve again from scratch
        if q!=highspy.HighsModelStatus.kOptimal:
            s.bad=getattr(s,'bad',0)+1
            if not(h is s.hm and h.getInfo().primal_solution_status==2): raise RuntimeError(str(q))      # only a time-limited MILP with a feasible plan is accepted, and it is counted
        x=np.array(h.getSolution().col_value); g=lambda k:x[I[k]]; u=x[s.iu]; pk=g('pk')
        return dict(x=x,u=u,frac=bool(((u>1e-6)&(u<1-1e-6)).any()),pb=(g('dj')-g('cj'))[0,0].sum(),gen=g('gm')[0,0],on=g('u')[0,0]>.5,dr=g('dn')[0,0]-g('up')[0,0],
            cap=float(np.quantile(g('pf'),.5 if s.capq is None else s.capq) if S>1 and vf is not None and vf[1]<s.H else max(g('pf')[0],0) if (term is not None and term[1]<s.H) or (vf is not None and (vf[1]<=s.H if s.sdp else vf[1]<s.H)) else np.mean(pk) if s.capq is None else np.quantile(pk,s.capq)),obj=h.getInfo().objective_function_value)
def realtime(P,plan,load,ren,soc,cap,grid=True,exp=False):
    """Identical fast balancing layer for every controller: hold import at or below cap, store surplus instead of curtailing it."""
    lo=P.smin*P.cap; hi=P.smax*P.cap
    dmax=min(P.pmax,soc-lo); cmax=min(P.pmax,(hi-soc)/P.eta); g=plan['gen']; dr=min(plan['dr'],load)
    n=load-dr-ren-g; pb=np.clip(plan['pb'],-cmax,dmax); r=n-pb
    if not grid: pb=np.clip(n,-cmax,dmax); r=n-pb
    elif r>cap: pb=min(max(pb,n-cap),dmax); r=n-pb
    elif r<0 and not exp: pb=max(n,-cmax) if n<0 else min(n,dmax); r=n-pb
    shed=0.
    if not grid and r>0:
        if g<P.gmax: a=min(P.gmax-g,max(r,P.gmin-g)); g+=a; r-=a
        if r>0: shed=r; r=0.
    soc=soc-pb if pb>=0 else soc-pb*P.eta
    return dict(pb=pb,imp=max(r,0.),cur=max(-r,0.),soc=min(max(soc,lo),hi),gen=g,dr=dr,shed=shed)

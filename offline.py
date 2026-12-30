"""Offline optimum: one linear program over the whole period with perfect knowledge (reference, not a controller). usage: python offline.py val|test"""
import sys,json,numpy as np,pandas as pd,scipy.sparse as sp,highspy,ems,simulate as sm,experiments as X
P=ems.Par
def solve(d,a,b):
    Y=d.loc[a:b].iloc[:-1]; T=len(Y); J=P.nseg; w=P.cap/J*(1-P.smin); I=np.arange(T); n=0; ix={}
    def add(k,m):
        nonlocal n; ix[k]=np.arange(n,n+m); n+=m
    for k in('imp','w','g','dn','up','bl'): add(k,T)
    for j in range(J): add(f'c{j}',T); add(f'd{j}',T); add(f'e{j}',T)
    mon=Y.index.to_period('M'); um=mon.unique(); mi=um.get_indexer(mon); add('pk',len(um))
    c=np.zeros(n); lo=np.zeros(n); up=np.full(n,np.inf); pr=Y.price.values+P.tariff; c[ix['imp']]=pr; c[ix['w']]=1e-4; c[ix['g']]=P.gcost; c[ix['dn']]=P.drc; c[ix['pk']]=P.peak
    up[ix['g']]=P.gmax; up[ix['dn']]=P.drf*Y.load; up[ix['up']]=P.drf*Y.load+P.drmax/6; up[ix['bl']]=P.drmax
    for j in range(J): c[ix[f'd{j}']]=P.seg()[j]; up[ix[f'e{j}']]=w
    E=lambda k,v=1.,r=I,cc=None:(np.full(len(r),float(v)),(r,ix[k] if cc is None else cc)); R=[];rl=[];ru=[]
    def block(parts,l,u): R.append(sum(sp.csr_matrix(p,shape=(len(l),n)) for p in parts)); rl.append(l); ru.append(u)
    net=(Y.load-Y.pv-Y.wind).values
    block([E('imp'),E('w',-1),E('g'),E('dn'),E('up',-1)]+[E(f'd{j}') for j in range(J)]+[E(f'c{j}',-1) for j in range(J)],net,net)
    e0=P.cap*(P.soc0-P.smin)
    for j in range(J):
        r=np.zeros(T); r[0]=np.clip(e0-(J-1-j)*w,0,w)
        block([E(f'e{j}'),E(f'c{j}',-P.eta),E(f'd{j}'),E(f'e{j}',-1,I[1:],ix[f'e{j}'][:-1])],r,r)
    block([E('bl'),E('dn',-1),E('up'),E('bl',-1,I[1:],ix['bl'][:-1])],np.zeros(T),np.zeros(T))
    block([E('pk',1,I,ix['pk'][mi]),E('imp',-1)],np.zeros(T),np.full(T,np.inf))
    end=[ix[f'e{j}'][-1] for j in range(J)]; block([(np.ones(J),(np.zeros(J,int),end))],np.array([e0]),np.array([np.inf]))
    A=sp.vstack(R).tocsc(); h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('solver','ipm'); h.setOptionValue('run_crossover','off')
    L=highspy.HighsLp(); L.num_col_=n; L.num_row_=A.shape[0]; L.col_cost_=c; L.col_lower_=lo; L.col_upper_=up; L.row_lower_=np.concatenate(rl); L.row_upper_=np.concatenate(ru)
    L.a_matrix_.format_=highspy.MatrixFormat.kColwise; L.a_matrix_.start_=A.indptr; L.a_matrix_.index_=A.indices; L.a_matrix_.value_=A.data; h.passModel(L); h.run(); x=np.array(h.getSolution().col_value); v=lambda k:x[ix[k]]
    R=pd.DataFrame(dict(imp=v('imp'),cur=v('w'),pb=sum(v(f'd{j}')-v(f'c{j}') for j in range(J)),soc=P.smin*P.cap+sum(v(f'e{j}') for j in range(J)),gen=v('g'),dr=v('dn')-v('up'),shed=0.,sold=0.,start=((v('g')>.1)&(np.r_[0,v('g')[:-1]]<=.1)).astype(int),ref=0.,cap=v('pk')[mi]),index=Y.index)
    R[['load','pv','wind','price']]=Y[['load','pv','wind','price']]; return R,h.getInfo().objective_function_value,str(h.getModelStatus())
if __name__=='__main__':
    d,_=X.data.load_nec() if X.data.CASE=='nec' else X.data.load_rye(); d=d.copy(); d[['load','pv','wind']]*=X.sizing(d); s=X.VAL if sys.argv[1]=='val' else X.TEST; R,o,st=solve(d,*map(pd.Timestamp,s)); m={k:float(v) for k,v in sm.metrics(R).items()}
    json.dump(dict(cfg=dict(kind='offline'),case='base',span=s,metrics=m,objective=o),open(f'{X.OUT}/run_{sys.argv[1]}_base_offline.json','w'),indent=1)
    if sys.argv[1]=='test': R.to_csv(f'{X.OUT}/ts_test_base_offline.csv.gz',float_format='%.4f')
    print(st,round(o,1),{a:round(b,1) for a,b in m.items()})

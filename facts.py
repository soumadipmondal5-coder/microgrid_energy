"""Print the numbers quoted in the operating sections. usage: python facts.py"""
import tables as T,sites as S,pandas as pd,numpy as np,glob,json
B=T.BASE; print(B.pivot(index='site',columns='name',values='total').round(0).T.to_string())
m=B.groupby('name').mean(numeric_only=True); print(m[[c for c in('total','energy','peak','wear','genset','mean_peak_kW','max_peak_kW','curtail_pct','self_suff_pct','self_cons_pct','efc','import_kWh','ms')]].round(1).to_string())
print(T.paired2())
M=S.months([k for k in T.ME if (B.name==k).sum()==6]); print(type(M),getattr(M,'shape',None)); print(M.head(3) if hasattr(M,'head') else '')
sh=T.R; print('max shed base',sh[sh.case=='base'].shed_kWh.max(),'max balance',sh.max_balance_err.max(),'timelimit',sh.n_timelimit.max()); print(sh.groupby(['case','name']).shed_kWh.mean().unstack().round(1).to_string())
q=[]
for f in glob.glob('out_s?/ts_test_*.csv.gz'):
    d=pd.read_csv(f,usecols=['soc','gen','imp','shed']); q.append((f,d.soc.min(),d.soc.max(),d.gen.max(),d.imp.max()))
q=pd.DataFrame(q,columns=['f','smin','smax','gmax','imax']); q['site']=q.f.str[5]; print(q.groupby('site')[['smin','smax','gmax','imax']].agg({'smin':'min','smax':'max','gmax':'max','imax':'max'}))
r=T.R; r=r[r.site.isin([1,4])]
for c in('total','mean_peak_kW','curtail_pct'): print(c); print(r.groupby(['case','name'])[c].mean().unstack()[['rule','pso','dmpc_std','dmpc','prop']].round(1).to_string())
print(r[r.case!='base'].pivot_table(index='case',columns=['site','name'],values='total').round(0).T.to_string())

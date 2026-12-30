"""Collect the six-site test. usage: python sites.py   -> out/tables/site_runs.csv, site_months.csv, site_forecast.csv and a printed summary"""
import os,json,glob,sys,numpy as np,pandas as pd,ems
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); T=f'{H}/out/tables'; P=ems.Par; SITES=range(6)
def runs():
    r=[]
    for k in SITES:
        for f in glob.glob(f'{H}/out_s{k}/run_test_*.json'):
            j=json.load(open(f)); c=j['case']; r.append(dict(site=k,case=c,name=os.path.basename(f)[len(f'run_test_{c}_'):-5],**j['metrics']))
    return pd.DataFrame(r)
def ts(k,n,case='base'): return pd.read_csv(f'{H}/out_s{k}/ts_test_{case}_{n}.csv.gz',index_col=0,parse_dates=True)
def months(names,case='base'):
    """Cost of every calendar month with its own rainflow wear and stored-energy change, so that months can be compared one by one."""
    o=[]
    for k in SITES:
        for n in names:
            if not os.path.exists(f'{H}/out_s{k}/ts_test_{case}_{n}.csv.gz'): continue
            R=ts(k,n,case); s0=P.cap*P.soc0
            for m,g in R.groupby(R.index.month):
                w,_=ems.rainflow_cost(np.append(s0,g.soc.values),P); c=(g.imp*(g.price+P.tariff)).sum()+P.peak*g.imp.max()+w+g.gen.sum()*P.gcost+g.start.sum()*P.gstart+P.drc*g.dr.clip(lower=0).sum()+(s0-g.soc.iloc[-1])*(R.price+P.tariff).mean()
                o.append(dict(site=k,month=m,name=n,cost=c,peak=g.imp.max())); s0=g.soc.iloc[-1]
    return pd.DataFrame(o)
def paired(M,a='prop',b='dmpc',B=20000,v='cost'):
    """Relative saving of a against b over all site-months; the bootstrap resamples sites and months as two crossed factors."""
    p=M.pivot_table(index='site',columns='month',values=v,aggfunc='first') if False else None
    A=M[M.name==a].pivot(index='site',columns='month',values=v).values; C=M[M.name==b].pivot(index='site',columns='month',values=v).values; g=np.random.default_rng(1); s=[]
    for _ in range(B): i=g.integers(0,A.shape[0],A.shape[0]); j=g.integers(0,A.shape[1],A.shape[1]); s.append(1-A[np.ix_(i,j)].sum()/C[np.ix_(i,j)].sum())
    d=(C-A).ravel(); return dict(other=b,saving_pct=100*(1-A.sum()/C.sum()),lo=100*np.quantile(s,.025),hi=100*np.quantile(s,.975),better=int((d>0).sum()),n=d.size,sites_better=int(((C-A).sum(1)>0).sum()),p_wilcoxon=stats.wilcoxon(d).pvalue)
if __name__=='__main__':
    pd.set_option('display.width',250,'display.max_columns',40,'display.max_rows',400); r=runs(); r.to_csv(f'{T}/site_runs.csv',index=False)
    b=r[r.case=='base']; print(b.pivot(index='name',columns='site',values='total').assign(mean=lambda x:x.mean(1)).sort_values('mean').round(0).to_string())
    print(b.groupby('name')[['energy','peak','wear','genset','flex','soc_adj','mean_peak_kW','max_peak_kW','curtail_pct','self_cons_pct','self_suff_pct','efc','shed_kWh','max_balance_err','ms']].mean().round(2).to_string())
    print(r.pivot_table(index='case',columns='name',values='total').filter(['rule','pso','dmpc_std','dmpc','prop']).round(0).to_string())
    N=[n for n in('rule','pso','dmpc_std','dmpc','smpc','prop','abl_const') if (b.name==n).any()]; M=months(N); M.to_csv(f'{T}/site_months.csv',index=False)
    Z=pd.DataFrame([paired(M,'prop',n) for n in N if n!='prop' and (M.name==n).sum()==(M.name=='prop').sum()]); print(Z.round(4).to_string()); Z.to_csv(f'{T}/site_paired.csv',index=False)

"""Print every results table of the paper as Markdown, straight from the stored run files. usage: python tables.py"""
import os,json,glob,numpy as np,pandas as pd,sites as S
O=os.path.dirname(os.path.abspath(__file__))+'/out'; ME=['rule','pso','dmpc_std','dmpc','smpc_gbm','smpc','prop','ahs']; NM=dict(rule='Rule-based',pso='PSO',dmpc_std='Conv. D-MPC',dmpc='Tuned D-MPC',smpc_gbm='S-MPC (trees)',smpc='S-MPC (hybrid)',prop='**AH-MPC (proposed)**',ahs='**AH-MPC-S (proposed)**',offline='Offline optimum',perfect='Perfect foresight')
f0=lambda x:f'{x:,.0f}'.replace('-0','0') if abs(x)<.5 else f'{x:,.0f}'
def md(head,rows,al=None): return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(al or [':--']+['--:']*(len(head)-1))+'|']+['| '+' | '.join(r)+' |' for r in rows])
def forecast(o=O):
    t=pd.read_csv(f'{o}/tables/forecast.csv'); N=dict(naive='Previous day',lstm='LSTM',tcn='TCN',atcn='Attention TCN',gbm='LightGBM',agg='Hybrid, uncalibrated',cal='**Hybrid (proposed)**'); r=[]
    for s,sn in(('load','Load'),('pv','PV'),('wind','Wind')):
        u=t[t.source==s].set_index('model'); b={c:u[c].round(2).min() for c in('pinball','MAE','RMSE')}
        for i,k in enumerate(x for x in N if x in u.index): z=u.loc[k]; g=lambda c:(f'**{z[c]:.2f}**' if round(z[c],2)==b[c] else f'{z[c]:.2f}'); r.append([sn if i==0 else '',N[k],g('pinball'),g('MAE'),g('RMSE'),f'{z.nRMSE_pct:.1f}',f'{z.cover90:.1f}',f'{z.width90:.1f}'])
    return md(['Source','Model','Pinball (kW)','MAE (kW)','RMSE (kW)','nRMSE (%)','90 % coverage (%)','Width (kW)'],r,[':--',':-----']+['--:']*6)
R=S.runs(); BASE=R[R.case=='base']
def main():
    ks=[k for k in ME+['perfect','offline'] if k in set(BASE.name)]; m=BASE.groupby('name').mean(numeric_only=True); g1=lambda x:f'{x:.1f}'
    L=[('Total cost','total',f0),('Energy','energy',f0),('Peak','peak',f0),('Wear','wear',f0),('Genset','genset',f0),('Peak (kW)','mean_peak_kW',g1),('Curt. (%)','curtail_pct',g1),('SSR (%)','self_suff_pct',g1),('Cycles','efc',g1),('Time (ms)','ms',lambda x:'–' if not np.isfinite(x) else '<1' if x<1 else f'{x:.0f}')]
    r=[k for k in ks if k not in('perfect','offline')]; best={q:(m.loc[r,q].max() if q=='self_suff_pct' else m.loc[r,q].min()) for _,q,_ in L}; bold=('total','mean_peak_kW','curtail_pct','self_suff_pct')
    return md(['Controller']+[n for n,_,_ in L],[[NM[k].replace(' (proposed)','')]+[(f'**{g(m.loc[k,q])}**' if q in bold and k in r and m.loc[k,q]==best[q] else g(m.loc[k,q])) for _,q,g in L] for k in ks],[':-------']+['---:']*len(L))
def persite():
    p=BASE.pivot(index='site',columns='name',values='total'); ks=[k for k in ME if k in p]; r=[]
    for k in p.index: b=min(p.loc[k,ks]); r.append([str(k+1)]+[(f'**{f0(p.loc[k,q])}**' if p.loc[k,q]==b else f0(p.loc[k,q])) for q in ks]+[f0(p.loc[k,'offline']) if 'offline' in p else '–'])
    r.append(['Mean']+[(f'**{f0(p[q].mean())}**' if q==p[ks].mean().idxmin() else f0(p[q].mean())) for q in ks]+[f0(p.offline.mean()) if 'offline' in p else '–']); return md(['Site']+[NM[k].strip('*').replace(' (proposed)','') for k in ks]+['Offline optimum'],r)
def paired(a='prop'):
    ks=[k for k in ME if k!=a and (BASE.name==k).sum()==6]; M=S.months(ks+[a]); r=[]
    for k in ks: z=S.paired(M,a,k); r.append([NM[k],f"{z['saving_pct']:.1f}".replace('-','−'),f"{z['lo']:.1f} to {z['hi']:.1f}".replace('-','−'),f"{z['sites_better']} of 6",f"{z['better']} of {z['n']}",'<0.001' if z['p_wilcoxon']<.001 else f"{z['p_wilcoxon']:.3f}"])
    return md(['Compared with','Saving (%)','95 % interval','Sites with lower cost','Months with lower cost','Wilcoxon *p*'],r)
def paired2():
    """Both versions of the proposed method against every other controller, 30 site-months."""
    ks=[k for k in ME if k not in('prop','ahs')]; M=S.months(ks+['prop','ahs']); r=[]; mn=lambda x:x.replace('-','−')
    for k in ks+['prop']:
        c=[NM[k].strip('*').replace(' (proposed)','')]
        for a in('prop','ahs'):
            if a==k: c+=['–']*4; continue
            z=S.paired(M,a,k); c+=[mn(f"{z['saving_pct']:.1f} ({z['lo']:.1f} to {z['hi']:.1f})"),str(z['sites_better']),str(z['better']),'<0.001' if z['p_wilcoxon']<.001 else f"{z['p_wilcoxon']:.3f}"]
        r.append(c)
    return md(['Compared with','AH-MPC: saving (%)','Sites','Months','*p*','AH-MPC-S: saving (%)','Sites','Months','*p*'],r,[':-----']+['--------:','--:','---:','---:']*2)
def stress(cases,lab,ks=('rule','pso','dmpc_std','dmpc','prop')):
    q=R[R.site.isin(sorted(set(R[R.case==cases[-1]].site)))].groupby(['case','name']).total.mean(); r=[]; ks=list(ks)+(['ahs'] if all((c,'ahs') in q.index for c in cases) else []); s=lambda x,b:f'{100*(1-x/b):+.1f}'.replace('-','−')
    for c,l in zip(cases,lab): v=[q[c,k] for k in ks]; r.append([l]+[(f'**{f0(x)}**' if x==min(v) else f0(x)) for x in v]+[s(x,min(v[:4])) for x in v[4:]])
    return md(['Case']+[NM[k].strip('*').replace(' (proposed)','') for k in ks]+['Saving, '+NM[k].strip('*').replace(' (proposed)','')+' (%)' for k in ks[4:]],r,[':-----']+['--:']*(len(ks)+len(ks[4:])))
def abl(L,site=None):
    b=BASE if site is None else BASE[BASE.site.isin(site)]; m=b.groupby('name').mean(numeric_only=True); t=b.pivot(index='site',columns='name',values='total'); p=m.total['prop']
    return md(['Variant','Total cost (NOK)','Change (%)','Sites with higher cost','Mean monthly peak (kW)','Wear (NOK)'],[[l,f0(m.total[k]),'–' if k=='prop' else f"{100*(m.total[k]/p-1):+.1f}",'–' if k=='prop' else f"{int((t[k]>t['prop']+.5).sum())} of {len(t)}",f"{m.mean_peak_kW[k]:.1f}",f0(m.wear[k])] for k,l in L],[':--------']+['--:']*5)
def net():
    r=[]
    for k in ME:
        f=[f'{S.H}/out_s{q}/net_test_base_{k}.csv.gz' for q in S.SITES]
        if not all(map(os.path.exists,f)): continue
        n=pd.concat([pd.read_csv(x,index_col=0) for x in f]); r.append([NM[k],f'{n.vmin.min():.3f}',f'{n.vmax.max():.3f}',f'{100*np.maximum(1-n.vmin,n.vmax-1).mean():.2f}',f'{n.line.max():.1f}',str(int(((n.vmin<.95)|(n.vmax>1.05)|(n.line>100)).sum()))])
    return md(['Controller','Lowest voltage (p.u.)','Highest voltage (p.u.)','Mean deviation (%)','Highest line loading (%)','Hours with violation'],r)
def sens(site=(1,4)):
    t=BASE[BASE.site.isin(site)].groupby('name').mean(numeric_only=True); a=t.total['prop']
    L=[('Frozen setting','prop'),('ω₀ = 0.02','sens_w20'),('ω₀ = 0.1','sens_w100'),('κ = 5','sens_k5'),('κ = 20','sens_k20'),('μ = 0.8','sens_mu80'),('μ = 1.0','sens_mu100'),('μ = 1.6','sens_mu160')]
    return md(['Setting','Total cost (NOK)','Change (%)','Mean monthly peak (kW)'],[[l,f0(t.total[k]),'–' if k=='prop' else f'{100*(t.total[k]/a-1):+.1f}'.replace('-','−'),f'{t.mean_peak_kW[t.index==k].mean():.1f}'] for l,k in L],[':-----']+['--:']*3)
if __name__=='__main__':
    for g in(forecast,main,persite,paired2,net): print(g.__name__,'\n',g(),'\n',sep='')

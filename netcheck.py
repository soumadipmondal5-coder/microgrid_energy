"""Hourly AC power-flow check of a dispatch on the CIGRE low-voltage residential feeder. usage: python netcheck.py TS.csv.gz ..."""
import sys,os,json,numpy as np,pandas as pd,pandapower as pp,pandapower.networks as pn
OUT=os.environ.get('MG_OUT','out'); PF=.95; RATE={'UG1':.364,'UG2':.270,'UG3':.142}      # typical ratings (kA) of buried 240, 150 and 50 mm2 Al cable
def feeder():
    n=pn.create_cigre_network_lv(); keep=[b for b in n.bus.index if n.bus.name[b]=='Bus 0' or n.bus.name[b].startswith('Bus R')]
    n=pp.select_subnet(n,keep,include_results=False); b={v:k for k,v in n.bus.name.items()}
    n.load.drop(n.load.index,inplace=True)
    for t in n.line.std_type.unique(): n.line.loc[n.line.std_type==t,'max_i_ka']=RATE[t]
    sh=dict(R11=.0142,R15=.0494,R16=.0523,R17=.0333,R18=.0447); s=sum(sh.values())       # published load shares, without the feeder-head customer
    return n,b,{k:v/s for k,v in sh.items()}
def check(f):
    R=pd.read_csv(f,index_col=0,parse_dates=True); n,b,sh=feeder(); q=np.tan(np.arccos(PF)); L={k:pp.create_load(n,b['Bus '+k],0,0) for k in sh}
    pv={k:pp.create_sgen(n,b['Bus '+k],0) for k in sh}; wt=pp.create_sgen(n,b['Bus R2'],0); ba=pp.create_sgen(n,b['Bus R2'],0); ge=pp.create_sgen(n,b['Bus R3'],0)
    ln=n.line.index[n.line.in_service]; rec=[]
    for i,r in enumerate(R.itertuples()):
        ld=r.load-r.dr-r.shed; cw=min(r.cur,r.wind); cp=r.cur-cw
        for k,s in sh.items(): n.load.loc[L[k],['p_mw','q_mvar']]=(ld*s/1e3,ld*s*q/1e3); n.sgen.loc[pv[k],'p_mw']=(r.pv-cp)*s/1e3
        n.sgen.loc[wt,'p_mw']=(r.wind-cw)/1e3; n.sgen.loc[ba,'p_mw']=r.pb/1e3; n.sgen.loc[ge,'p_mw']=r.gen/1e3
        pp.runpp(n,init='results' if i else 'auto',numba=False); v=n.res_bus.vm_pu.values[1:]
        rec.append((v.min(),v.max(),n.res_line.loading_percent.max(),n.res_trafo.loading_percent.max(),n.res_ext_grid.p_mw.iloc[0]*1e3-r.imp,n._ppc['iterations'],float(np.abs(n.res_bus.p_mw.sum()+n.res_line.pl_mw.sum()+n.res_trafo.pl_mw.sum()))*1e3))
    X=pd.DataFrame(rec,index=R.index,columns=['vmin','vmax','line','trafo','loss_kW','it','mismatch_kW']); m=np.maximum((X.vmin-1).abs(),(X.vmax-1).abs())
    return X,dict(vmin=X.vmin.min(),vmax=X.vmax.max(),max_dev_pct=100*m.max(),mean_dev_pct=100*m.mean(),v_viol_h=int(((X.vmin<.95)|(X.vmax>1.05)).sum()),max_line_pct=X.line.max(),line_viol_h=int((X.line>100).sum()),max_trafo_pct=X.trafo.max(),loss_kWh=X.loss_kW.sum(),max_mismatch_kW=X.mismatch_kW.max())
if __name__=='__main__':
    for f in sys.argv[1:]:
        t=os.path.basename(f)[3:-7]; X,m=check(f); X.to_csv(f'{OUT}/net_{t}.csv.gz',float_format='%.5f'); json.dump({k:float(v) for k,v in m.items()},open(f'{OUT}/net_{t}.json','w'),indent=1); print(t,{k:round(float(v),4) for k,v in m.items()},flush=True)

"""Collect all stored results into the tables used in the paper. usage: python analyze.py"""
import os,json,glob,numpy as np,pandas as pd,data,models,experiments as X
OUT=X.OUT; Q=models.Q; T=f'{OUT}/tables'; os.makedirs(T,exist_ok=True); S=['load','pv','wind']
def forecast_table():
    d,D=X.base(); m=X.month_mask(D,*X.TEST); Y=D['Y'][m]*data.SC; r=[]; rows={}
    for k in('naive','lstm','tcn','atcn','gbm','agg','cal'):
        try: F=X.fc_set(k)[m]*data.SC[:,None]
        except FileNotFoundError: continue
        for i,s in enumerate(S):
            f,y=F[:,:,i],Y[:,:,i]; e=f[...,5]-y; pb=models.np_pinball(f,y); rows[k,s]=pb.mean((1,2)); hit=lambda a,b:((y>=f[...,a])&(y<=f[...,b]))
            sel=slice(None) if s!='pv' else f[...,-1]>.5
            r.append(dict(model=k,source=s,pinball=pb.mean(),MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),nRMSE_pct=100*np.sqrt((e**2).mean())/data.SC[i],cover90=100*hit(0,10)[sel].mean(),cover80=100*hit(1,9)[sel].mean(),width90=(f[...,10]-f[...,0]).mean()))
    r=pd.DataFrame(r); r.to_csv(f'{T}/forecast.csv',index=False); return r,rows
def runs(mode='test'):
    r=[]
    for f in sorted(glob.glob(f'{OUT}/run_{mode}_*.json')):
        j=json.load(open(f)); c=j['case']; r.append(dict(case=c,name=os.path.basename(f)[len(f'run_{mode}_{c}_'):-5],**j['metrics']))
    r=pd.DataFrame(r); r.to_csv(f'{T}/runs_{mode}.csv',index=False); return r
if __name__=='__main__':
    pd.set_option('display.width',250,'display.max_columns',40,'display.max_rows',300)
    f,_=forecast_table(); print(f.round(3).to_string()); print(f.groupby('model',sort=False).pinball.sum().round(3))
    for m in('val','test'):
        if glob.glob(f'{OUT}/run_{m}_*.json'): r=runs(m); print(m); print(r[[c for c in('case','name','total','energy','peak','wear','genset','flex','soc_adj','mean_peak_kW','curtail_pct','self_suff_pct','efc','shed_kWh','max_balance_err','ms')if c in r]].round(2).sort_values(['case','total']).to_string())

"""Forecast scores of the active household site at its simulated size, May to September. usage: python sitefc.py (MG_SITE set)"""
import os,json,numpy as np,pandas as pd,data,models,experiments as X
d,D=X.base(); k=X.sizing(d); m=X.month_mask(D,*X.TEST); Y=D['Y'][m]*data.SC*k; r=[]; s=os.environ['MG_SITE']
for n in('naive','lstm','gbm','agg','cal'):
    F=X.fc_set(n)[m]*(data.SC*k)[:,None]
    for i,q in enumerate(('load','pv','wind')):
        f,y=F[:,:,i],Y[:,:,i]; sel=f[...,-1]>.5 if q=='pv' else slice(None); r.append(dict(site=int(s),model=n,source=q,pinball=models.np_pinball(f,y).mean(),MAE=np.abs(f[...,5]-y).mean(),RMSE=np.sqrt(((f[...,5]-y)**2).mean()),cover90=100*((y>=f[...,0])&(y<=f[...,10]))[sel].mean()))
pd.DataFrame(r).to_csv(f'{X.OUT}/site_forecast.csv',index=False)

"""Data preparation for the Rye microgrid (hourly, 2020) with archived weather forecasts.

Decision convention: at origin t (start of hour t) measurements up to hour t-1 are known.
The newest weather forecast used was issued at least NWP_LAG hours before t.
"""
import numpy as np, pandas as pd, h5py, os
RAW=os.environ.get('MG_RAW','raw'); H=36; L=96; NWP_LAG=3
LAT,LON=63.4131,10.1128
def sun_elev(idx):
    d=idx.dayofyear.values; h=idx.hour.values+0.5
    dec=np.deg2rad(23.45)*np.sin(2*np.pi*(284+d)/365)
    ha=np.deg2rad(15*(h+LON/15-12)); la=np.deg2rad(LAT)
    return np.clip(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(ha),0,1)
def power_curve(v10):
    v=v10*(31.5/10)**0.2
    return np.clip((v**3-3.5**3)/(14**3-3.5**3),0,1)*(v<25)
def load_rye():
    a=pd.read_csv(f'{RAW}/train.csv',index_col=0,parse_dates=True)
    d=a[['consumption','pv_production','wind_production','spot_market_price']].copy()
    d.columns=['load','pv','wind','price']
    d=d.loc['2020-01-02':'2020-12-31 23:00']
    rep={'wind_negative_set_to_zero':int((d.wind<0).sum()),'wind_below_-5':int((d.wind<-5).sum())}
    d['wind']=d.wind.clip(0,225); d['pv']=d.pv.clip(lower=0)
    return d,rep
def load_nwp():
    out={}
    with h5py.File(f'{RAW}/met_data.h5','r') as h:
        g=h[list(h)[0]]
        names=dict(p='air_pressure_at_sea_level',t='air_temperature_2m',c='cloud_area_fraction',
                   s='integral_of_surface_downwelling_shortwave_flux_in_air_wrt_time',wd='wind_direction_10m',w='wind_speed_10m')
        f={k:(g[v]['forecast'] if 'forecast' in g[v] else g[v]) for k,v in names.items()}
        for k in sorted(set.intersection(*[set(x) for x in f.values()])):
            m={}
            for n,x in f.items():
                v=x[k]['block0_values'][:]
                m[n]=np.nanmean(np.sin(np.deg2rad(v)),1) if n=='wd' else np.nanmean(v,1)
                if n=='wd': m['wdc']=np.nanmean(np.cos(np.deg2rad(v)),1)
            ax=f['w'][k]['axis1'][:]
            if (np.diff(ax)!=3600*10**9).any(): continue
            sw=np.diff(m['s'],append=m['s'][-1])/3600.   # W/m2 averaged over the following hour
            iss=pd.Timestamp(k.replace('Z',':00')); t0=pd.Timestamp(int(ax[0]))
            X=np.stack([m['w']/10,power_curve(m['w']),m['wd'],m['wdc'],np.clip(sw,0,None)/500,m['c'],(m['t']-278)/10,(m['p']-101000)/1500],1)
            if np.isnan(X).any(): continue
            out[iss]=(t0,X[:-1])   # the last row has no hourly irradiance
    return out
def calendar(idx):
    h=idx.hour.values; dw=idx.dayofweek.values
    return np.stack([np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),np.sin(4*np.pi*h/24),np.cos(4*np.pi*h/24),
                     (dw>=5)*1.,sun_elev(idx)],1)
SC=np.array([50.,86.4,225.])
def build(d,nwp=None):
    """Return dict of arrays for every valid origin."""
    idx=d.index; Y=d[['load','pv','wind']].values/SC; cal=calendar(idx.union(pd.date_range(idx[0],idx[-1]+pd.Timedelta(hours=H),freq='h')))
    T=len(idx); org=[];Xh=[];Xf=[];Yt=[]
    iss=sorted(nwp) if nwp else None
    if nwp:
        i64=np.array([x.value for x in iss])
        past=np.full((T,8),np.nan)          # shortest-lead forecast available for past hours
        for x in iss:
            t0,A=nwp[x]; i=int((t0-idx[0])/pd.Timedelta(hours=1))
            for j in range(min(6+NWP_LAG+6,len(A))):
                if 0<=i+j<T: past[i+j]=A[j]
    for t in range(max(L,24),T-H+1):
        c=cal[t:t+H]
        if nwp:
            lim=(idx[t]-pd.Timedelta(hours=NWP_LAG)).value; k=np.searchsorted(i64,lim,'right')-1
            if k<0: continue
            x=iss[k]; t0,A=nwp[x]; a=int((idx[t]-t0)/pd.Timedelta(hours=1))
            if a<0 or a+H>len(A): continue
            fw=A[a:a+H]; hw=past[t-L:t]
            if np.isnan(hw).any(): continue
            # past hours use forecasts with issue time before the origin (short leads), never later issues
        else: fw=np.zeros((H,8)); hw=np.zeros((L,8))     # no weather forecast: the same columns, all zero
        lag=np.concatenate([Y[t-24:t],Y[t-24:t-12]]) if H==36 else None
        org.append(t); Xh.append(np.concatenate([Y[t-L:t],cal[t-L:t],hw],1))
        Xf.append(np.concatenate([c,fw,lag,np.arange(H)[:,None]/H],1)); Yt.append(Y[t:t+H])
    return dict(org=np.array(org),Xh=np.array(Xh,np.float32),Xf=np.array(Xf,np.float32),Y=np.array(Yt,np.float32),idx=idx)
def known_price(price,idx,t,H=H):
    """Day-ahead prices known at hour t; unknown hours repeat the value 24 h earlier."""
    h=idx[t].hour; n=(23-h)+(24 if h>=12 else 0); p=price[t:t+H].copy()
    p=np.concatenate([p,np.full(H-len(p),np.nan)])
    for j in range(H):
        if j>=n or np.isnan(p[j]): p[j]=p[j-24] if j>=24 else price[t+j-24]
    return p

CASE=os.environ.get('MG_CASE','rye')
def load_nec(n=7,site=None):
    """Case B: n metered households of the 2025 Norwegian community dataset (2024), PV and wind scaled to the Rye plant sizes.
    Site 0 keeps those sizes. Sites 1, 2, ... draw other households and scale PV and wind by random factors fixed by the site number."""
    k=int(os.environ.get('MG_SITE','0')) if site is None else site; f=f'{RAW}/nec.csv' if k==0 else f'{RAW}/nec_s{k}.csv'
    if not os.path.exists(f):
        g=lambda s:pd.read_excel(f'{RAW}/nec.xlsx',sheet_name=s,header=None).iloc[1:,1:].astype(float).reset_index(drop=True)
        r=np.random.default_rng(k); L,PV,W,B=g('Load'),g('Gen_pv'),g('Gen_wind'),g('buy_price'); N=len(L); u=np.sort(r.choice(L.shape[1],n,replace=False)); p=PV.sum(axis=1); w=W.iloc[:N,0]; fp,fw=(1.,1.) if k==0 else (r.uniform(.6,1.4),r.uniform(.6,1.4))
        print('site',k,'households',u,'PV factor',round(fp,3),'wind factor',round(fw,3))
        pd.DataFrame(dict(load=L.iloc[:,u].sum(axis=1).values,pv=(86.4*fp*p/p.max()).values,wind=(225*fw*w/w.max()).values,price=(B.sum(axis=1)-.05).clip(lower=-.05).values),index=pd.date_range('2024-01-01',periods=N,freq='h')).to_csv(f)
    d=pd.read_csv(f,index_col=0,parse_dates=True); d.index.freq=None; return d,{}
def load_case():
    """Data and built arrays of the active case (environment variable MG_CASE: rye or nec)."""
    if CASE=='nec': d,_=load_nec(); return d,build(d,None)
    d,_=load_rye(); return d,build(d,load_nwp())
MONTHS=('2024-03','2024-09') if CASE=='nec' else ('2020-03','2020-12')

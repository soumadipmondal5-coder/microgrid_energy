import data,numpy as np
for k in range(0,6):
    d,_=data.load_nec(site=k); t=d.loc['2024-05-01':'2024-09-29']; print(k,'mean load %.1f PV %.1f wind %.1f kW, price %.3f, missing %d'%(*t.mean(),t.isna().sum().sum()))

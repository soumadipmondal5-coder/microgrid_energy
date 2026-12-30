import os,pandas as pd
def sitefc():
    d=pd.read_csv(os.path.dirname(os.path.abspath(__file__))+'/out/tables/site_forecast.csv').groupby(['model','site']).pinball.sum().unstack(); N=dict(naive='Previous day',lstm='LSTM',gbm='LightGBM',agg='Hybrid, uncalibrated',cal='**Hybrid (proposed)**'); b=d.min()
    r=['| Model | '+' | '.join(f'Site {i+1}' for i in range(6))+' | Mean |','|:----|'+'--:|'*7]
    for k,n in N.items(): r.append(f'| {n} | '+' | '.join((f'**{x:.2f}**' if x==b[i] else f'{x:.2f}') for i,x in d.loc[k].items())+f' | {"**" if k=="cal" else ""}{d.loc[k].mean():.2f}{"**" if k=="cal" else ""} |')
    return '\n'.join(r)
if __name__=='__main__': print(sitefc())

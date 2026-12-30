import os, numpy as np, torch, torch.nn as nn, time
Q=np.array([.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95],np.float32); NQ=len(Q); QT=torch.tensor(Q)
def pinball(q,y):
    e=y[...,None]-q; return torch.maximum(QT*e,(QT-1)*e).mean()
class Head(nn.Module):
    """Non-crossing quantiles: a median plus cumulative positive increments."""
    def __init__(s,d): super().__init__(); s.l=nn.Linear(d,3*NQ)
    def forward(s,z,base):
        o=s.l(z).view(*z.shape[:-1],3,NQ); m=o[...,5:6]+base[...,None]
        up=torch.cumsum(nn.functional.softplus(o[...,6:]-3),-1); dn=torch.cumsum(nn.functional.softplus(o[...,:5].flip(-1)-3),-1).flip(-1)
        return torch.cat([m-dn,m,m+up],-1)
class Block(nn.Module):
    def __init__(s,c,d,p):
        super().__init__(); s.pad=2*d
        s.c1=nn.Conv1d(c,c,3,dilation=d); s.c2=nn.Conv1d(c,c,3,dilation=d); s.dr=nn.Dropout(p); s.n=nn.GroupNorm(1,c)
    def forward(s,x):
        z=torch.relu(s.c1(nn.functional.pad(x,(s.pad,0)))); z=s.dr(z); z=torch.relu(s.c2(nn.functional.pad(z,(s.pad,0))))
        return s.n(x+s.dr(z))
class Net(nn.Module):
    """kind: 'lstm', 'alstm' (LSTM encoder and decoder, multi-head attention from decoder to encoder states, gated skip), 'tcn' or 'atcn' (TCN encoder, future-covariate queries, multi-head attention, gated skip)."""
    def __init__(s,kind,nh,nf,c=48,p=.1,var=None):
        super().__init__(); s.kind=kind; s.nf=nf; s.var=int(os.environ.get("ATCN_VAR","2")) if var is None else var
        if kind in('lstm','alstm'): s.enc=nn.LSTM(nh,c,batch_first=True); s.dec=nn.LSTM(nf,c,batch_first=True)
        else:
            s.inp=nn.Conv1d(nh,c,1); s.tcn=nn.Sequential(*[Block(c,d,p) for d in (1,2,4,8,16)])
            s.fut=nn.Sequential(nn.Linear(nf,c),nn.ReLU(),nn.Linear(c,c))
        if kind=='alstm': s.att=nn.MultiheadAttention(c,4,dropout=p,batch_first=True); s.gate=nn.Linear(2*c,c)
        if kind=='atcn':
            s.att=nn.MultiheadAttention(c,4,dropout=p,batch_first=True); s.gate=nn.Linear(2*c,c); s.ln=nn.LayerNorm(c)
            s.fsm=Block(c,1,p); s.phys=nn.Parameter(torch.tensor([-.5,-.5]))
        s.out=nn.Sequential(nn.Linear(c if kind in('lstm','alstm') else 2*c,c),nn.ReLU(),nn.Dropout(p)); s.head=Head(c)
    def forward(s,xh,xf):
        base=xf[...,-4:-1]*torch.tensor([1.,0.,0.])      # every net learns load as a correction to the previous day
        if s.kind=='atcn' and s.var==0:                  # physics prior: irradiance and turbine curve with learnable gains
            g=nn.functional.softplus(s.phys); base=torch.stack([base[...,0],g[0]*xf[...,10],g[1]*xf[...,7]],-1)
        if s.kind=='lstm':
            _,h=s.enc(xh); z,_=s.dec(xf,h)
        elif s.kind=='alstm':
            e,h=s.enc(xh); f,_=s.dec(xf,h); a,_=s.att(f,e,e,need_weights=False); z=f+torch.sigmoid(s.gate(torch.cat([a,f],-1)))*a
        else:
            e=s.tcn(s.inp(xh.transpose(1,2))).transpose(1,2); f=s.fut(xf)
            if s.kind=='tcn': z=torch.cat([e[:,-1:].expand(-1,xf.shape[1],-1),f],-1)
            else:
                a,_=s.att(f,e,e,need_weights=False); g=torch.sigmoid(s.gate(torch.cat([a,f],-1)))
                if s.var==2: return s.head(s.out(torch.cat([e[:,-1:].expand_as(f),f+g*a],-1)),base)
                f=s.fsm(s.ln(f+g*a).transpose(1,2)).transpose(1,2); z=torch.cat([e[:,-1:].expand_as(f),f],-1)
        return s.head(s.out(z),base)
def fit(net,Xh,Xf,Y,epochs,lr,seed,wd=1e-3,bs=128):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    n=len(Y); st=max(1,epochs*(n//bs+1)); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=st)
    Xh,Xf,Y=map(torch.tensor,(Xh,Xf,Y)); net.train()
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(n),n//bs+1):
            l=pinball(net(Xh[b],Xf[b]),Y[b]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
    return net
@torch.no_grad()
def predict(net,Xh,Xf):
    net.eval(); return np.concatenate([net(torch.tensor(Xh[i:i+512]),torch.tensor(Xf[i:i+512])).numpy() for i in range(0,len(Xh),512)])
def np_pinball(q,y): e=y[...,None]-q; return np.maximum(Q*e,(Q-1)*e)

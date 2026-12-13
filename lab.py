import math,itertools
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis
TF=900000
COST=.001 # each side: combined fee/spread/slippage assumption
RISK=.005
STOP=.02
TP=.04

def candidates():
    return [dict(family=f,n=n,k=k) for f,n,k in itertools.product(['trend','breakout','reversal'],[20,50,100],[1.,2.])]

def signals(df,p):
    c=df.close; n=p['n']; k=p['k']; ma=c.rolling(n).mean(); sd=c.rolling(n).std().replace(0,np.nan)
    if p['family']=='trend':
        x=(c-ma)/sd; s=np.where(x>k/2,1,np.where(x< -k/2,-1,0))
    elif p['family']=='breakout':
        hi=df.high.rolling(n).max().shift(1); lo=df.low.rolling(n).min().shift(1); rv=df.volume/df.volume.rolling(n).mean(); s=np.where((c>hi)&(rv>=k),1,np.where((c<lo)&(rv>=k),-1,0))
    else:
        z=(c-ma)/sd; s=np.where((z.shift(1)<-k)&(z>z.shift(1)),1,np.where((z.shift(1)>k)&(z<z.shift(1)),-1,0))
    return np.asarray(s,dtype=int)

def simulate(df,p,start,end,force_close=True):
    # Flat at partition start, signal from previous closed candle, execution at next open.
    sig=signals(df,p); equity=1000.; pos=None; trades=[]; returns=[]; day=None; daybase=equity
    bars=df[["ts","open","high","low","close"]].to_numpy()
    for i in range(max(start,1),end):
        ts,op,hi,lo,cl=bars[i]; d=int(ts)//86400000
        if d!=day: day=d; daybase=equity
        if pos is None and sig[i-1] and equity>0 and equity>daybase*.98:
            side=int(sig[i-1]); entry=float(op); qty=min(equity*RISK/(entry*(STOP+2*COST)),equity*5/entry); pos=(side,entry,qty,i); equity-=qty*entry*COST
        if pos:
            side,e,q,j=pos; stop=e*(1-side*STOP); tp=e*(1+side*TP)
            stophit=lo<=stop if side==1 else hi>=stop; tphit=hi>=tp if side==1 else lo<=tp
            out=None
            if stophit: out=min(float(op),stop) if side==1 else max(float(op),stop)
            elif tphit: out=tp
            elif i-j>=16 or (force_close and i==end-1): out=float(cl)
            if out is not None:
                pnl=side*q*(out-e)-q*out*COST; equity+=pnl; trades.append(pnl-q*e*COST); pos=None
        # Mark to market at close, including accrued entry fee and estimated exit fee.
        mark=equity if not pos else equity+pos[0]*pos[2]*(float(cl)-pos[1])-pos[2]*float(cl)*COST
        returns.append((int(ts),mark))
    curve=np.array([1000.]+[r[1] for r in returns]); dd=float(np.max(1-curve/np.maximum.accumulate(curve)))
    daily=pd.Series([r[1] for r in returns],index=pd.to_datetime([r[0] for r in returns],unit='ms',utc=True)).resample('1D').last().dropna() if returns else pd.Series(dtype=float)
    r=daily.pct_change().dropna().to_numpy(); sd=float(np.std(r,ddof=1)) if len(r)>1 else 0; sr=float(np.mean(r)/sd) if sd>0 else 0.; t=sr*math.sqrt(len(r)); wins=sum(x for x in trades if x>0); losses=-sum(x for x in trades if x<0)
    return dict(trades=len(trades),net=round(curve[-1]-1000,4),dd=round(dd,6),t=t,sr=sr,days=len(r),skew=float(skew(r,bias=False)) if len(r)>3 and sd else 0.,kurt=float(kurtosis(r,fisher=False,bias=False)) if len(r)>4 and sd else 3.,pf=round(wins/losses,3) if losses else None)

def dsr(m,n,var):
    if m['days']<30 or n<2 or not math.isfinite(var):return 0.
    gamma=.5772156649; sr0=math.sqrt(max(0,var))*((1-gamma)*norm.ppf(1-1/n)+gamma*norm.ppf(1-1/(n*math.e)))
    v=1-m['skew']*m['sr']+(m['kurt']-1)/4*m['sr']**2
    return float(norm.cdf((m['sr']-sr0)*math.sqrt(m['days']-1)/math.sqrt(v))) if v>0 else 0.

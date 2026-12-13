"""Paper adaptation of maxdeg0/awesome-astra-trading crypto_trend.py (MIT).
Original: https://github.com/maxdeg0/awesome-astra-trading
"""
import numpy as np
import pandas as pd

def weights(closes, periods_per_year=365, ma=50, span=30, target_vol=.40):
    px=pd.Series(closes,dtype=float)
    vol=px.pct_change().ewm(span=span).std()*np.sqrt(periods_per_year)
    if len(px)<ma or not np.isfinite(vol.iloc[-1]) or vol.iloc[-1]<=0: return 0.,False
    on=bool(px.iloc[-1]>px.rolling(ma).mean().iloc[-1])
    return min(1.,target_vol/vol.iloc[-1]) if on else 0.,True

def target(closes, mode):
    if mode=='original': return weights(closes)
    # Experimental symmetric intraday adaptation, not upstream strategy.
    px=pd.Series(closes,dtype=float)
    if len(px)<50: return 0.,False
    vol=px.pct_change().ewm(span=30).std().iloc[-1]*np.sqrt(365*96)
    if not np.isfinite(vol) or vol<=0: return 0.,False
    direction=1 if px.iloc[-1]>px.rolling(50).mean().iloc[-1] else -1
    return direction*min(1.,.40/vol),True

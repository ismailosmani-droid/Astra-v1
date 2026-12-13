import os,time,json,sqlite3,threading,traceback,math
import numpy as np
import pandas as pd
import ccxt
from flask import Flask, jsonify, render_template_string
from scipy.stats import norm
from lab import *
app=Flask(__name__)
DB=os.getenv('DB_PATH','/data/astra_v2.sqlite'); os.makedirs(os.path.dirname(os.path.abspath(DB)),exist_ok=True)
DAYS=max(120,min(365,int(os.getenv('HISTORY_DAYS','180')))); MAX_COINS=max(1,min(59,int(os.getenv('MAX_COINS','59'))))
state={'phase':'Starting','detail':''}
def db():
    c=sqlite3.connect(DB,timeout=30); c.row_factory=sqlite3.Row; return c
with db() as c:
    c.executescript('''CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE IF NOT EXISTS trials(symbol TEXT,p TEXT,train TEXT,holdout TEXT,dsr REAL,verdict TEXT,PRIMARY KEY(symbol,p)); CREATE TABLE IF NOT EXISTS datasets(symbol TEXT PRIMARY KEY,bars TEXT,error TEXT); CREATE TABLE IF NOT EXISTS forward(symbol TEXT,p TEXT,net REAL,trades INTEGER,dd REAL,updated INTEGER,PRIMARY KEY(symbol,p));''')
def get(k):
    with db() as c:
        r=c.execute('SELECT v FROM meta WHERE k=?',(k,)).fetchone();return json.loads(r[0]) if r else None
def put(k,v):
    with db() as c:c.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(k,json.dumps(v)))
def fetch(ex,s,start,end):
    out={}; cur=start
    while cur<end:
        rows=ex.fetch_ohlcv(s,'15m',since=cur,limit=1000)
        if not rows:break
        for b in rows:
            if start<=b[0]<end:out[int(b[0])]=b[:6]
        nxt=max(b[0] for b in rows)+TF
        if nxt<=cur:break
        cur=nxt
    df=pd.DataFrame(sorted(out.values()),columns=['ts','open','high','low','close','volume'])
    expected=(end-start)//TF
    if len(df)!=expected or (len(df)>1 and not (df.ts.diff().dropna()==TF).all()):raise ValueError(f'incomplete history: {len(df)}/{expected} candles')
    if not np.isfinite(df.to_numpy()).all() or (df[['open','high','low','close']]<=0).any().any() or (df.volume<0).any() or (df.high<df[['open','close','low']].max(axis=1)).any() or (df.low>df[['open','close','high']].min(axis=1)).any():raise ValueError('invalid OHLCV')
    return df

def worker():
    ex=ccxt.mexc({'enableRateLimit':True,'options':{'defaultType':'swap'}})
    while True:
        try:
            ex.load_markets(); universe=get('universe'); end=get('end')
            if universe is None:
                tick=ex.fetch_tickers(); valid=[]
                for s,m in ex.markets.items():
                    if m.get('swap') and m.get('linear') and m.get('quote')=='USDT' and m.get('active') is not False:
                        vol=(tick.get(s) or {}).get('quoteVolume') or 0
                        if vol>=500000:valid.append((vol,s))
                universe=[s for _,s in sorted(valid,reverse=True)[:MAX_COINS]]
                if not universe:raise ValueError('No markets with reported quote volume')
                end=int(time.time()*1000)//TF*TF; put('end',end);put('history_days',DAYS);put('universe',universe)
            days=get('history_days') or DAYS; start=end-days*86400000; cut=int(days*96*.7); ps=candidates(); total=len(universe)*len(ps)
            for ix,s in enumerate(universe):
                state.update(phase='Research',detail=f'{ix+1}/{len(universe)} {s}')
                with db() as c:r=c.execute('SELECT * FROM datasets WHERE symbol=?',(s,)).fetchone()
                if not r:
                    try:
                        df=fetch(ex,s,start,end)
                        with db() as c:c.execute('INSERT INTO datasets VALUES(?,?,NULL)',(s,df.to_json(orient='values',double_precision=15)))
                    except Exception as e:
                        with db() as c:c.execute('INSERT INTO datasets VALUES(?,NULL,?)',(s,str(e)))
                        continue
                elif r['error']:continue
                else:df=pd.DataFrame(json.loads(r['bars']),columns=['ts','open','high','low','close','volume'])
                for p in ps:
                    key=json.dumps(p,sort_keys=True)
                    with db() as c:exists=c.execute('SELECT 1 FROM trials WHERE symbol=? AND p=?',(s,key)).fetchone()
                    if exists:continue
                    m=simulate(df,p,0,cut)
                    with db() as c:c.execute('INSERT INTO trials VALUES(?,?,?,NULL,NULL,?)',(s,key,json.dumps(m),'TRAINED'))
            with db() as c: rows=list(c.execute('SELECT * FROM trials'))
            sr=[json.loads(r['train'])['sr'] for r in rows]; var=float(np.var(sr,ddof=1)) if len(sr)>1 else float('nan')
            threshold=max(3.,float(norm.isf(.05/max(total,1))))
            for r in rows:
                if r['verdict']!='TRAINED':continue
                m=json.loads(r['train']); d=dsr(m,total,var); verdict='REJECT TRAIN'; h=None
                if m['trades']>=100 and m['t']>threshold and m['net']>0 and d>.95:
                    with db() as c:raw=c.execute('SELECT bars FROM datasets WHERE symbol=?',(r['symbol'],)).fetchone()[0]
                    df=pd.DataFrame(json.loads(raw),columns=['ts','open','high','low','close','volume']); h=simulate(df,json.loads(r['p']),cut,len(df)); verdict='FORWARD PAPER' if h['net']>0 and h['trades']>=30 and h['t']>1.645 and h['dd']<=.15 else 'REJECT HOLDOUT'
                with db() as c:c.execute('UPDATE trials SET holdout=?,dsr=?,verdict=? WHERE symbol=? AND p=?',(json.dumps(h) if h else None,d,verdict,r['symbol'],r['p']))
            # Frozen cohort; forward paper uses exclusively post-research candles, no new tuning.
            forward_start=get('forward_start')
            if forward_start is None:forward_start=(int(time.time()*1000)//TF+1)*TF;put('forward_start',forward_start)
            while True:
                state.update(phase='Forward candle paper',detail='Frozen research cohort; no exchange orders')
                with db() as c: accepted=list(c.execute("SELECT * FROM trials WHERE verdict='FORWARD PAPER'"))
                now=int(time.time()*1000)//TF*TF
                for r in accepted:
                    if now<=forward_start:continue
                    try:
                        df=fetch(ex,r['symbol'],forward_start-101*TF,now); m=simulate(df,json.loads(r['p']),101,len(df),force_close=False)
                        with db() as c:c.execute('INSERT OR REPLACE INTO forward VALUES(?,?,?,?,?,?)',(r['symbol'],r['p'],m['net'],m['trades'],m['dd'],now))
                    except Exception as e:state.update(detail=f'Forward data error: {r["symbol"]}: {e}')
                time.sleep(300)
        except Exception as e:
            state.update(phase='Retry',detail=str(e));traceback.print_exc();time.sleep(60)
@app.get('/api/status')
def api():
    with db() as c:
        counts=[dict(r) for r in c.execute('SELECT verdict,count(*) n FROM trials GROUP BY verdict')]; rows=[dict(r) for r in c.execute('SELECT * FROM trials ORDER BY dsr DESC LIMIT 200')]; errors=[dict(r) for r in c.execute('SELECT symbol,error FROM datasets WHERE error IS NOT NULL')]; forward=[dict(r) for r in c.execute('SELECT * FROM forward')]
    return jsonify(state=state,counts=counts,trials=rows,errors=errors,forward=forward,universe=get('universe'),days=get('history_days') or DAYS)
@app.get('/')
def home():return render_template_string('''<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><title>ASTRA V2 Research Lab</title><style>body{background:#111827;color:#e5e7eb;font:16px system-ui;margin:20px}section{background:#1f2937;padding:16px;border-radius:12px;margin:12px 0;overflow:auto}table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #374151;white-space:nowrap}small{color:#9ca3af}</style><h1>ASTRA V2 Research Lab</h1><p>Research & candle paper only · No AI API · No real orders</p><p id="status">Starting</p><div id="main"></div><script>const esc=v=>String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));function table(rows,cols){return '<table><tr>'+cols.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</table>'}async function refresh(){try{let d=await(await fetch('/api/status')).json();document.getElementById('status').textContent=d.state.phase+' · '+d.state.detail;document.getElementById('main').innerHTML='<section><h2>Trials</h2><p>'+esc((d.universe||[]).length)+' markets · '+esc(d.days)+' days · 70/30 split</p>'+table(d.counts.map(x=>[x.verdict,x.n]),['Status','Count'])+'</section><section><h2>Forward candle paper (independent 1,000 USDT each)</h2>'+table(d.forward.map(x=>[x.symbol,x.p,x.trades,x.net,x.dd]),['Coin','Rule','Trades','Net','Drawdown'])+'</section><section><h2>Research results</h2>'+table(d.trials.map(x=>{let m=JSON.parse(x.train),h=JSON.parse(x.holdout||'null');return [x.symbol,x.p,m.trades,m.net,m.t.toFixed(2),x.dsr?.toFixed(3),h?.net,x.verdict]}),['Coin','Rule','Trades','Train net','t','DSR est.','Holdout net','Verdict'])+'</section><section><h2>Data errors</h2>'+table(d.errors.map(x=>[x.symbol,x.error]),['Coin','Error'])+'</section>'}catch(e){document.getElementById('status').textContent=e}}refresh();setInterval(refresh,15000)</script>''')
if __name__=='__main__':
    threading.Thread(target=worker,daemon=True).start();app.run(host='0.0.0.0',port=int(os.getenv('PORT',8080)),use_reloader=False)

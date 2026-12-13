import os,time,threading,sqlite3,math
import ccxt
from flask import Flask,jsonify,render_template_string,request
from strategy import target
app=Flask(__name__)
DB=os.getenv('DB_PATH','/data/astra.sqlite')
os.makedirs(os.path.dirname(os.path.abspath(DB)),exist_ok=True)
lock=threading.RLock()
fee=.0006; slip=.0005; risk=.005; stop=.02
symbols=['BTC/USDT:USDT','ETH/USDT:USDT']
status={'message':'Starting','updated':None}; markets={}
exchange=ccxt.mexc({'enableRateLimit':True,'options':{'defaultType':'swap'}})
def db():
    c=sqlite3.connect(DB,timeout=20); c.row_factory=sqlite3.Row; return c
with db() as c:
    c.executescript('''CREATE TABLE IF NOT EXISTS accounts(mode TEXT PRIMARY KEY,balance REAL,paused INTEGER DEFAULT 0); CREATE TABLE IF NOT EXISTS positions(mode TEXT,symbol TEXT,side INTEGER,entry REAL,qty REAL,stop REAL,bar INTEGER,PRIMARY KEY(mode,symbol)); CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY,mode TEXT,symbol TEXT,side INTEGER,entry REAL,exit REAL,pnl REAL,reason TEXT,ts REAL); CREATE TABLE IF NOT EXISTS seen(mode TEXT,symbol TEXT,bar INTEGER,PRIMARY KEY(mode,symbol));''')
    for m in ['original','mex']: c.execute('INSERT OR IGNORE INTO accounts(mode,balance) VALUES(?,1000)',(m,))
def close(c,p,price,reason):
    side=p['side']; out=price*(1-side*slip); pnl=side*p['qty']*(out-p['entry'])-fee*p['qty']*out
    c.execute('UPDATE accounts SET balance=balance+? WHERE mode=?',(pnl,p['mode']))
    c.execute('INSERT INTO trades(mode,symbol,side,entry,exit,pnl,reason,ts) VALUES(?,?,?,?,?,?,?,?)',(p['mode'],p['symbol'],side,p['entry'],out,pnl-fee*p['qty']*p['entry'],reason,time.time()))
    c.execute('DELETE FROM positions WHERE mode=? AND symbol=?',(p['mode'],p['symbol']))
def step(c,mode,symbol,price,bar,weight):
    a=c.execute('SELECT * FROM accounts WHERE mode=?',(mode,)).fetchone()
    p=c.execute('SELECT * FROM positions WHERE mode=? AND symbol=?',(mode,symbol)).fetchone()
    seen=c.execute('SELECT bar FROM seen WHERE mode=? AND symbol=?',(mode,symbol)).fetchone()
    fresh=not seen or bar>seen['bar']; side=1 if weight>0 else -1 if weight<0 else 0
    if p and (a['paused'] or (p['stop'] and p['side']*(price-p['stop'])<=0) or (fresh and side!=p['side'])):
        close(c,p,price,'paused' if a['paused'] else 'stop' if p['stop'] and p['side']*(price-p['stop'])<=0 else 'signal'); p=None
        # No reopening on same candle after a stop.
        if not fresh or side==0 or a['paused']: return
        if mode=='mex':
            c.execute('INSERT OR REPLACE INTO seen VALUES(?,?,?)',(mode,symbol,bar)); return
    if not fresh:return
    c.execute('INSERT OR REPLACE INTO seen VALUES(?,?,?)',(mode,symbol,bar))
    if p or not side or a['paused']: return
    balance=c.execute('SELECT balance FROM accounts WHERE mode=?',(mode,)).fetchone()[0]
    if balance<=0:return
    leverage=1 if mode=='original' else 5
    used=c.execute('SELECT COALESCE(SUM(qty*entry),0) FROM positions WHERE mode=?',(mode,)).fetchone()[0]
    notional=min(balance*abs(weight)/2*leverage,max(0,balance*leverage-used))
    if mode=='mex': notional=min(notional,balance*risk/(stop+2*(fee+slip)))
    if notional<10:return
    entry=price*(1+side*slip); qty=notional/entry
    c.execute('UPDATE accounts SET balance=balance-? WHERE mode=?',(notional*fee,mode))
    c.execute('INSERT INTO positions VALUES(?,?,?,?,?,?,?)',(mode,symbol,side,entry,qty,entry*(1-side*stop) if mode=='mex' else 0,bar))
def worker():
    while True:
        try:
            exchange.load_markets()
            errors=[]
            for symbol in symbols:
                try:
                    price=float(exchange.fetch_ticker(symbol)['last']); assert math.isfinite(price) and price>0
                    for mode,tf,ms in [('original','1d',86400000),('mex','15m',900000)]:
                        try:
                            bars=exchange.fetch_ohlcv(symbol,tf,limit=100)
                            bars=sorted({b[0]:b for b in bars if b[0]+ms<=time.time()*1000}.values())
                            if len(bars)<50 or time.time()*1000-bars[-1][0]>2.5*ms: raise ValueError('Missing/stale candles')
                            weight,valid=target([b[4] for b in bars],mode)
                            if not valid:raise ValueError('Invalid signal')
                            with lock,db() as c:
                                markets[symbol]=price; step(c,mode,symbol,price,bars[-1][0],weight)
                        except Exception as e:errors.append(f'{symbol} {mode}: {e}')
                except Exception as e: errors.append(f'{symbol}: {e}')
            with lock: status.update(message=' | '.join(errors) if errors else 'Running',updated=time.time())
        except Exception as e:
            with lock:status.update(message=str(e),updated=time.time())
        time.sleep(30)
@app.get('/api/status')
def api():
    with lock,db() as c:
        accounts=[dict(x) for x in c.execute('SELECT * FROM accounts')]; positions=[dict(x) for x in c.execute('SELECT * FROM positions')]; trades=[dict(x) for x in c.execute('SELECT * FROM trades ORDER BY id DESC LIMIT 200')]
        for p in positions:
            mark=markets.get(p['symbol']); p['unrealized']=None if mark is None else p['side']*p['qty']*(mark-p['entry'])-fee*p['qty']*mark
        return jsonify(accounts=accounts,positions=positions,trades=trades,status=status)
@app.get('/')
def home():return render_template_string('''<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><title>ASTRA V1.0</title><style>body{background:#111827;color:#e5e7eb;font:16px system-ui;margin:20px}section{background:#1f2937;border-radius:12px;padding:16px;margin:12px 0}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-bottom:1px solid #374151}small{color:#9ca3af}.scroll{overflow:auto}</style><h1>ASTRA V1.0</h1><p>Paper only · MEXC public data · BTC / ETH</p><small id="status">Loading</small><div id="main"></div><script>function esc(v){return String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}function num(x){return x==null?'—':Number(x).toFixed(2)}function table(rows,cols){return '<div class="scroll"><table><tr>'+cols.map(c=>'<th>'+c[0]+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+cols.map(c=>'<td>'+esc(c[1](r))+'</td>').join('')+'</tr>').join('')+'</table></div>'}async function refresh(){try{let d=await (await fetch('/api/status')).json();document.querySelector('#status').textContent=d.status.message+' · '+(d.status.updated?new Date(d.status.updated*1000).toLocaleString():'');document.querySelector('#main').innerHTML=d.accounts.map(a=>{let p=d.positions.filter(x=>x.mode===a.mode),t=d.trades.filter(x=>x.mode===a.mode);return '<section><h2>'+esc(a.mode==='original'?'Astra daily · long only':'Astra MEX · experimental 15m')+'</h2><p>Balance: '+num(a.balance)+' USDT · Open: '+p.length+'</p>'+table(p,[['Coin',x=>x.symbol],['Side',x=>x.side===1?'LONG':'SHORT'],['Entry',x=>x.entry],['Unrealized',x=>num(x.unrealized)]])+'<h3>Recent closed trades</h3>'+table(t,[['Coin',x=>x.symbol],['Side',x=>x.side===1?'LONG':'SHORT'],['Net PnL',x=>num(x.pnl)],['Reason',x=>x.reason]])+'</section>'}).join('')}catch(e){document.querySelector('#status').textContent='Dashboard error: '+e}}refresh();setInterval(refresh,5000)</script>''')
if __name__=='__main__':
    threading.Thread(target=worker,daemon=True).start();app.run(host='0.0.0.0',port=int(os.getenv('PORT',8080)),use_reloader=False)

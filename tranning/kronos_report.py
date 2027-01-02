"""把 kronos_backtest.py 的結果寫成一個 HTML 圖表報告（單一檔案，離線可開）。"""
import json
import math

import numpy as np

COLORS = {"main": 1, "random": 2, "base": 3, "full": 4, "paper": 5, "long": 6}


def percent(x, digits=1):
    return "—" if x is None or not math.isfinite(x) else f"{x * 100:.{digits}f}%"


def verdict(summary, totals, key="main"):
    """結論只由數字決定，標準寫死在這裡：要贏過簡單做法，而且誤差範圍也要在贏的那一邊。"""
    row = summary[(summary["股票名單"] == "當時前50") & (summary["做法"] == key) & (summary["第幾天"] == 20)].iloc[0]
    money = totals.set_index("做法").loc[key]
    return {"方向": bool(row["方向對_低"] > max(0.5, row["永遠猜漲"])), "範圍": bool(row["少_低"] > 0), "範圍更差": bool(row["少_高"] < 0),
            "選股": bool(money["超額_低"] > 0 and money["比多少比例的亂選好"] > 0.95)}


def conclusion(summary, totals, key="main"):
    use = verdict(summary, totals, key)
    row = summary[(summary["股票名單"] == "當時前50") & (summary["做法"] == key) & (summary["第幾天"] == 20)].iloc[0]
    money = totals.set_index("做法").loc[key]
    title = {0: "沒有操作價值", 1: "只有一部分有參考價值", 2: "有一部分值得繼續驗證", 3: "值得繼續驗證"}[use["方向"] + use["範圍"] + use["選股"]]
    compare = "比簡單做法準" if use["範圍"] else "比簡單做法還差" if use["範圍更差"] else "和簡單做法分不出高下"
    return title, [
        ("猜方向", use["方向"], f"20 天後漲跌猜對 {percent(row['方向對'])}（誤差範圍 {percent(row['方向對_低'])}～{percent(row['方向對_高'])}），同期閉著眼睛永遠猜漲是 {percent(row['永遠猜漲'])}。"),
        ("抓範圍", use["範圍"], f"說有 80% 機會落在範圍內，實際只有 {percent(row['在80%範圍'])}；綜合準度{compare}（誤差{'少' if row['誤差比簡單做法少'] >= 0 else '多'} {percent(abs(row['誤差比簡單做法少']))}）。"),
        ("拿來選股", use["選股"], f"每次買它最看好的 10 檔，平均每 20 天比 50 檔全買{'多' if money['每期平均超額'] >= 0 else '少'} {percent(abs(money['每期平均超額']), 2)}（誤差範圍 {percent(money['超額_低'])}～{percent(money['超額_高'])}），扣成本後的總成績贏過 {percent(money['比多少比例的亂選好'], 0)} 的隨機亂選。")]


def build(table, summary, trades, totals, samples, skipped, planned, names, paths, configs):
    calendar, starts, now, _ = planned
    keys = [k for k in configs if k in set(table["做法"])]
    lead = "main" if "main" in keys else next((k for k in keys if k != "random"), None)
    clean = lambda v: None if isinstance(v, float) and not math.isfinite(v) else v
    day20 = table[(table["第幾天"] == 20) & table["現在前50"]]
    data = {"keys": keys, "lead": lead, "labels": {k: configs[k]["label"] for k in keys}, "colors": {k: COLORS[k] for k in keys}, "paths": paths,
            "summary": [{k: clean(v) for k, v in r.items()} for r in summary.to_dict("records")],
            "dates": [f"{calendar[s]:%Y-%m-%d}" for s in starts], "end": f"{calendar[-1]:%Y-%m-%d}", "stocks": [], "periods": {}, "money": [], "skipped": len(skipped)}
    for key in keys:
        one = day20[day20["做法"] == key].groupby("起點")["在80%範圍"].mean()
        data["periods"][key] = [clean(float(one.get(calendar[s], np.nan))) for s in starts]
    for symbol in now:
        bands, real = [], []
        for s in starts:
            if (lead, s, symbol) not in samples:
                bands.append(None)
                real.append(None)
                continue
            made, truth, past = samples[lead, s, symbol]
            low, mid, high = np.quantile(made, [.1, .5, .9], axis=0)
            bands.append([[float(f"{v:.5g}") for v in line] for line in (low, mid, high)])
            real.append([float(f"{v:.5g}") for v in (past[-1], *truth)])
        mine = day20[(day20["代號"] == symbol) & (day20["做法"] == lead)]
        if len(mine):
            data["stocks"].append({"code": symbol.split(".")[0], "name": names[symbol], "bands": bands, "real": real, "n": len(mine), "hit": clean(float(mine["方向對"].mean())),
                                   "inside": float(mine["在80%範圍"].mean()), "width": float(mine["80%寬度"].median())})
    for key, one in trades.groupby("做法", sort=False):
        data["money"].append({"key": key, "line": [1, *np.cumprod(1 + one["扣成本"]).tolist()]})
    if data["money"]:
        one = trades[trades["做法"] == lead]
        data["hold"] = [1, *np.cumprod(1 + one["全部50檔"]).tolist()]
    one = table[(table["第幾天"] == 20) & table["當時前50"] & (table["做法"] == lead)]
    data["pull"] = {"corr": clean(float(one["p50"].corr(one["90天平均"]))), "guess": float(one["p50"].mean()), "real": float(one["真實"].mean())}
    data["totals"] = [{k: clean(v) for k, v in r.items()} for r in totals.to_dict("records")]
    return data


def write(path, table, summary, trades, totals, samples, skipped, planned, names, paths):
    from kronos_backtest import CONFIGS
    data = build(table, summary, trades, totals, samples, skipped, planned, names, paths, CONFIGS)
    data["title"], data["verdict"] = conclusion(summary, totals, data["lead"])
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, default=lambda v: v.item()).replace("<", "\\u003c")
    path.write_text(PAGE.replace("/*DATA*/null", text), encoding="utf-8")
    return path


PAGE = r"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kronos 台股回測</title>
<meta name="claude:search" content="Kronos 模型對台股成交值前 50 大股票的滾動回測報告：落在模擬範圍的比例、方向命中率、範圍寬度，以及和簡單做法、全部買進的比較。可以選股票看兩年的模擬範圍與真實股價。">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffe3dc,#1c1512);--card:light-dark(#fff,#191919);--ink:light-dark(#1a1817,#efefef);--soft:light-dark(#5c5350,#b0a5a1);--grid:light-dark(#e7e7e7,#303030);--teal:light-dark(#0d7680,#5cc0c9);
--c1:light-dark(#257de0,#338ced);--c2:light-dark(#f47230,#e76624);--c3:light-dark(#00b894,#00a888);--c4:light-dark(#f2a600,#d28e05);--c5:light-dark(#ee7fac,#e24d8b);--c6:light-dark(#008a17,#0aac23)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 "Libre Franklin","Noto Sans TC","Microsoft JhengHei","PingFang TC",sans-serif;overflow-x:clip}
main{max-width:1120px;margin:auto;padding:36px 16px 64px}
h1{font-size:clamp(30px,5vw,48px);line-height:1.15;margin:0 0 12px;font-weight:800;text-wrap:balance}h2{font-size:24px;line-height:1.3;margin:52px 0 6px}
p{max-width:44em;margin:0 0 14px}.soft,figcaption{color:var(--soft);font-size:14px}
figure{margin:18px 0;background:var(--card);padding:18px;border-radius:6px}svg{display:block;width:100%;overflow:visible}
svg text{fill:var(--soft);font-size:13px}svg text.strong{fill:var(--ink);font-weight:700}
.three{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:24px;margin:24px 0}.three b{display:block;font-size:19px}.three p{margin:4px 0 0;font-size:15px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;margin-bottom:10px}.legend i{display:inline-block;width:18px;height:4px;border-radius:2px;margin-right:6px;vertical-align:middle}
select{font:inherit;font-size:16px;min-height:44px;padding:0 12px;color:var(--ink);background:var(--card);border:1px solid var(--soft);border-radius:6px;max-width:100%}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--grid);white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--soft);font-weight:600}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);padding:8px 12px;border-radius:6px;font-size:13px;line-height:1.5;white-space:pre-line;display:none;z-index:9;max-width:280px}
summary{cursor:pointer;min-height:44px;display:flex;align-items:center;font-weight:700}:focus-visible{outline:3px solid var(--teal);outline-offset:2px}
@media(max-width:700px){.three{grid-template-columns:1fr;gap:16px}figure{padding:12px}}
</style></head><body><main>
<h1 id="title"></h1><p id="lead"></p>
<div class="three" id="verdict"></div>
<label>看一檔股票的兩年紀錄 <select id="stock"></select></label>
<figure><div class="legend"><span><i style="background:var(--ink)"></i>真實收盤價</span><span><i style="background:var(--c1)"></i>模擬中間值</span><span><i style="background:var(--c1);opacity:.25;height:12px"></i>模擬的 80% 範圍</span></div><svg id="fan" height="360"></svg><figcaption id="fancap"></figcaption></figure>

<h2>為什麼不準</h2><p id="why"></p>
<h2>真實價格落在模擬範圍內的比例</h2><p>80% 的範圍，照理說 10 次要有 8 次包住真實價格。低於 80% 代表模型太有自信、範圍太窄。</p>
<figure><svg id="cover"></svg></figure>
<figure><div class="legend" id="perlegend"></div><svg id="period" height="260"></svg><figcaption>虛線是應該要有的 80%。每個點是一次回測：現在的前 50 大中，20 天後的收盤價落在 80% 範圍內的比例。</figcaption></figure>

<h2>猜漲跌的命中率</h2><p>橫線是誤差範圍。同一天的 50 檔股票常一起漲跌，所以真正獨立的測試只有 <span id="rounds"></span> 次，誤差範圍因此很寬。橫線要完全在虛線右邊，才算真的會猜。</p>
<figure><svg id="hit"></svg></figure>

<h2>照著模型買，會怎樣</h2><p>每 20 個交易日，從當時的前 50 大買進模型最看好的 10 檔，隔天開盤買、第 20 天收盤賣，扣掉手續費與證交稅共 0.585%。</p>
<figure><div class="legend" id="moneylegend"></div><svg id="money" height="320"></svg><figcaption>起點為 1 元。「50 檔全買」每期換成當時的前 50 大，沒有扣成本。其他設定見下表。</figcaption></figure>
<div class="scroll"><table id="moneytable"></table></div>

<h2>完整數字</h2>
<p><label>股票名單 <select id="group"><option>現在前50</option><option>當時前50</option></select></label></p>
<div class="scroll"><table id="all"></table></div>
<p class="soft">「現在前50」是今天的前 50 大，事後看都是熱門股，漲幅會偏高；「當時前50」是每次回測當天的前 50 大，判斷能不能賺錢要看這個。「誤差比簡單做法少」用 CRPS 計算，負數代表比簡單做法差。</p>
<details><summary>每檔股票的成績（20 天後）</summary><div class="scroll"><table id="each"></table></div><p class="soft">每檔只有二十幾次測試，單一股票的高低多半是運氣，不要拿來挑股票。</p></details>

<h2>怎麼測的</h2>
<p id="method"></p>
<p>官方 README 的範例是看 400 天，原本也以它為準，但結果明顯不合理：過去一年漲很多的股票，常被模擬成第一天就崩跌，少數甚至變成負數。用官方原始程式重跑也一樣，所以改用 90 天，400 天的結果留作對照。</p>
<p>股價來自 Yahoo Finance 的還原日 K，已處理除權息。Kronos 的預訓練資料只到 2024 年 6 月，而且不含台股，所以這兩年它沒有看過。簡單做法是把每檔股票過去 60 天的漲跌隨機重抽，不猜方向。</p>
<p>沒有考慮的事：漲停買不到、滑價、已經下市的股票（名單只有目前還在交易的公司），以及針對台股重新訓練後的 Kronos。</p>
</main><div id="tip" role="status"></div>
<script>{
const D=/*DATA*/null,$=i=>document.getElementById(i),pc=(x,d=1)=>x==null?'—':(x*100).toFixed(d)+'%',color=k=>`var(--c${D.colors[k]})`,NS='http://www.w3.org/2000/svg';
const el=(p,n,a={},t)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;p.append(e);return e};
const tip=$('tip'),show=(e,t)=>{tip.textContent=t;tip.style.display='block';const r=e.currentTarget.getBoundingClientRect(),x=e.clientX||r.left,y=e.clientY||r.top;tip.style.left=Math.max(8,Math.min(x+14,innerWidth-tip.offsetWidth-8))+'px';tip.style.top=Math.max(8,Math.min(y+14,innerHeight-tip.offsetHeight-8))+'px'},hide=()=>tip.style.display='none';
const hover=(e,t)=>{e.setAttribute('tabindex',0);e.setAttribute('aria-label',t);for(const n of['pointermove','focus'])e.addEventListener(n,v=>show(v,t));for(const n of['pointerleave','blur'])e.addEventListener(n,hide)};
const ticks=(a,b,n)=>{const r=(b-a)/n,m=10**Math.floor(Math.log10(r)),s=[1,2,2.5,5,10].find(v=>v*m>=r)*m,o=[];for(let v=Math.ceil(a/s)*s;v<=b+1e-9;v+=s)o.push(+v.toPrecision(8));return o};
const path=p=>p.map((q,i)=>(i?'L':'M')+q[0].toFixed(1)+' '+q[1].toFixed(1)).join('');
const row=(g,d,k=20)=>D.summary.find(r=>r['股票名單']==g&&r['做法']==d&&r['第幾天']==k);
const legend=(id,items)=>{for(const[c,t]of items){const s=document.createElement('span'),i=document.createElement('i');i.style.background=c;s.append(i,t);$(id).append(s)}};
const grid=(s,t,y,l,w,f)=>t.forEach(v=>{el(s,'line',{x1:l,x2:w,y1:y(v),y2:y(v),stroke:'var(--grid)'});el(s,'text',{x:l-8,y:y(v)+4,'text-anchor':'end'},f(v))});
const main=row('現在前50',D.lead);
$('title').textContent=`Kronos 模擬台股：${D.title}`;
$('lead').textContent=`${D.dates[0]} 到 ${D.end}，每 20 個交易日藏起後面的股價讓模型模擬，共 ${D.dates.length} 次。現在成交值前 50 大的股票裡，真實價格落在 80% 範圍內的有 ${pc(main['在80%範圍'])}，方向猜對 ${pc(main['方向對'])}，範圍寬度中位數是股價的 ${pc(main['80%寬度中位數'])}。`;
$('rounds').textContent=D.dates.length;
for(const[t,ok,x]of D.verdict){const d=document.createElement('div'),b=document.createElement('b'),p=document.createElement('p');b.textContent=(ok?'✓ ':'✗ ')+t+(ok?'：有用':'：沒有用');p.textContent=x;d.append(b,p);$('verdict').append(d)}
$('method').textContent=`每檔股票給模型看起點以前的日 K（論文做日 K 投資模擬時用的 90 天），模擬 ${D.paths} 條接下來 20 天的走勢。80% 範圍是這些走勢的第 10 到第 90 百分位。結論以「${D.labels[D.lead]}」為準，其他設定是對照。有 ${D.skipped} 檔次因為上市太短、當天沒交易或價格超過漲跌幅上限而沒有納入。`;
$('why').textContent=`模型幾乎都在猜「股價會回到最近 90 天的平均」：它的預測和「離 90 天平均多遠」的相關係數是 ${D.pull.corr.toFixed(2)}（1 代表完全一樣）。以當時的前 50 大來說，它平均猜 20 天後 ${pc(D.pull.guess)}，真實平均是 ${pc(D.pull.real)}。成交值大的股票多半正在上漲，所以這個猜法一直撲空；同時每條模擬走勢又很像，範圍也就太窄。`;
D.stocks.forEach((s,i)=>$('stock').append(new Option(`${s.code} ${s.name}`,i)));
legend('perlegend',[D.lead,'random'].map(k=>[color(k),D.labels[k]]));
const shown=D.money.filter(m=>m.key==D.lead);legend('moneylegend',[...shown.map(m=>[color(m.key),D.labels[m.key]]),['var(--ink)','50 檔全買']]);
const clear=(id,h)=>{const s=$(id);s.replaceChildren();if(h)s.setAttribute('height',h);return[s,s.clientWidth,+s.getAttribute('height')]};
const xdates=(s,x,h,n)=>{const k=Math.ceil(D.dates.length/n);D.dates.forEach((d,i)=>{if(i%k==0)el(s,'text',{x:x(i),y:h-4,'text-anchor':i?'middle':'start'},d.slice(0,7).replace('-','/'))})};
function fan(){const[s,w,h]=clear('fan'),S=D.stocks[$('stock').value||0],l=56,all=[];S.bands.forEach((b,i)=>b&&all.push(...b[0],...b[2],...S.real[i]));
 const a=Math.min(...all)*.96,b=Math.max(...all)*1.04,n=D.dates.length*20,x=i=>l+i/n*(w-l-4),y=v=>h-28-(Math.log(v)-Math.log(a))/(Math.log(b)-Math.log(a))*(h-38);
 grid(s,ticks(a,b,5).filter(v=>v>0),y,l,w,v=>v.toLocaleString());
 S.bands.forEach((q,i)=>{if(!q)return;const r=S.real[i],at=(v,j)=>[x(i*20+j),y(v)],lo=[r[0],...q[0]].map(at),hi=[r[0],...q[2]].map(at);
  el(s,'path',{d:path([...hi,...lo.reverse()])+'Z',fill:'var(--c1)','fill-opacity':.22});el(s,'path',{d:path([r[0],...q[1]].map(at)),fill:'none',stroke:'var(--c1)','stroke-width':2});
  el(s,'path',{d:path(r.map(at)),fill:'none',stroke:'var(--ink)','stroke-width':2,'stroke-linejoin':'round'});
  const g=r[20]/r[0]-1,m=q[1][19]/r[0]-1;hover(el(s,'rect',{x:x(i*20),y:0,width:x(20)-x(0),height:h-24,fill:'transparent'}),`${D.dates[i]} 起 20 天\n真實 ${g>0?'+':''}${pc(g)}，模擬中間值 ${m>0?'+':''}${pc(m)}\n80% 範圍 ${pc(q[0][19]/r[0]-1)}～${pc(q[2][19]/r[0]-1)}\n${r[20]>=q[0][19]&&r[20]<=q[2][19]?'落在範圍內':'落在範圍外'}`)});
 xdates(s,i=>x(i*20),h,w<600?3:8);
 $('fancap').textContent=`${S.code} ${S.name}：${S.n} 次裡，${pc(S.inside,0)} 落在範圍內，方向猜對 ${pc(S.hit,0)}，範圍寬度中位數 ${pc(S.width)}。價格軸為等比例刻度，價格已還原除權息。`}
function bars(id,col,domain,ref,name){const keys=D.keys.filter(k=>id=='cover'||k!='random'),n=keys.length,[s,w]=clear(id,n*52+56),l=4,x=v=>l+(v-domain[0])/(domain[1]-domain[0])*(w-l-64),h=n*52+56;
 ticks(...domain,w<600?3:5).forEach(v=>{el(s,'line',{x1:x(v),x2:x(v),y1:0,y2:h-24,stroke:'var(--grid)'});el(s,'text',{x:x(v),y:h-6,'text-anchor':v==domain[0]?'start':'middle'},pc(v,0))});
 keys.forEach((k,i)=>{const r=row('現在前50',k),y=i*52+44,t=`${D.labels[k]}\n${pc(r[col])}（誤差範圍 ${pc(r[col+'_低'])}～${pc(r[col+'_高'])}）`;const name=el(s,'text',{x:l,y:y-4},D.labels[k]+'　');el(name,'tspan',{style:'fill:var(--ink);font-weight:700'},pc(r[col]));const g=el(s,'g');
  if(id=='cover')el(g,'rect',{x:l,y:y+2,width:x(r[col])-l,height:16,rx:4,fill:color(k)}),el(g,'rect',{x:l,y:y+2,width:5,height:16,fill:color(k)});
  else el(g,'line',{x1:x(r[col+'_低']),x2:x(r[col+'_高']),y1:y+10,y2:y+10,stroke:color(k),'stroke-width':2}),el(g,'circle',{cx:x(r[col]),cy:y+10,r:6,fill:color(k),stroke:'var(--card)','stroke-width':2});
  el(g,'rect',{x:0,y:y-16,width:w,height:48,fill:'transparent'});hover(g,t)});
 el(s,'line',{x1:x(ref),x2:x(ref),y1:18,y2:h-24,stroke:'var(--soft)','stroke-width':1.5,'stroke-dasharray':'6 4'});el(s,'text',{x:x(ref),y:12,'text-anchor':'middle'},name)}
function period(){const[s,w,h]=clear('period'),l=44,x=i=>l+8+i/(D.dates.length-1)*(w-l-16),y=v=>h-28-v*(h-40);grid(s,[0,.25,.5,.75,1],y,l,w,v=>pc(v,0));
 el(s,'line',{x1:l,x2:w,y1:y(.8),y2:y(.8),stroke:'var(--soft)','stroke-width':1.5,'stroke-dasharray':'6 4'});
 for(const k of['random',D.lead]){const p=D.periods[k].map((v,i)=>v==null?null:[x(i),y(v)]).filter(Boolean);el(s,'path',{d:path(p),fill:'none',stroke:color(k),'stroke-width':2,'stroke-linejoin':'round'});p.forEach(q=>el(s,'circle',{cx:q[0],cy:q[1],r:4,fill:color(k),stroke:'var(--card)','stroke-width':2}))}
 D.dates.forEach((d,i)=>hover(el(s,'rect',{x:x(i)-w/60,y:0,width:w/30,height:h-24,fill:'transparent'}),`${d} 起 20 天\n`+[D.lead,'random'].map(k=>`${pc(D.periods[k][i],0)} ${D.labels[k]}`).join('\n')));xdates(s,x,h,w<600?3:8)}
function money(){if(!D.money.length)return;const[s,w,h]=clear('money'),L=[...shown.map(m=>[m.line,color(m.key),D.labels[m.key]]),[D.hold,'var(--ink)','50 檔全買']],v=L.flatMap(q=>q[0]),l=44,a=Math.min(...v)*.95,b=Math.max(...v)*1.05,n=D.hold.length,x=i=>l+i/(n-1)*(w-l-8),y=q=>h-28-(q-a)/(b-a)*(h-40);
 grid(s,ticks(a,b,5),y,l,w,q=>String(q));for(const[q,c]of L)el(s,'path',{d:path(q.map((z,i)=>[x(i),y(z)])),fill:'none',stroke:c,'stroke-width':2,'stroke-linejoin':'round'});
 for(let i=0;i<n;i++)hover(el(s,'rect',{x:x(i)-w/50,y:0,width:w/25,height:h-24,fill:'transparent'}),`${D.dates[i]||D.end}\n`+L.map(q=>`${q[0][i].toFixed(2)} ${q[2]}`).join('\n'));xdates(s,x,h,w<600?3:8)}
const fill=(id,head,rows)=>{const t=$(id);t.replaceChildren();[head,...rows].forEach((r,i)=>{const tr=t.insertRow();r.forEach(c=>{const d=document.createElement(i?'td':'th');d.textContent=c;tr.append(d)})})};
fill('moneytable',['做法','每 20 天比全買多賺','誤差範圍','贏的次數','兩年累積（扣成本）','贏過多少亂選'],D.totals.map(t=>[D.labels[t['做法']],pc(t['每期平均超額'],2),`${pc(t['超額_低'])}～${pc(t['超額_高'])}`,`${t['贏過全部買的期數']}／${t['期數']}`,pc(t['累積_扣成本'],0),pc(t['比多少比例的亂選好'],0)]));
const all=()=>fill('all',['做法','第幾天','落在 80% 範圍','整段路徑落在範圍','落在 50% 範圍','落在最高最低內','80% 寬度中位數','方向對','永遠猜漲','誤差比簡單做法少','排名相關'],D.summary.filter(r=>r['股票名單']==$('group').value).map(r=>[D.labels[r['做法']],r['第幾天'],pc(r['在80%範圍']),pc(r['整段在80%比例']),pc(r['在50%範圍']),pc(r['在最高最低內']),pc(r['80%寬度中位數']),r['做法']=='random'?'不猜方向':pc(r['方向對']),pc(r['永遠猜漲']),r['做法']=='random'?'比較基準':pc(r['誤差比簡單做法少']),r['做法']=='random'||r['排名相關']==null?'—':r['排名相關'].toFixed(3)]));
fill('each',['股票','次數','落在 80% 範圍','方向對','80% 寬度中位數'],D.stocks.map(s=>[`${s.code} ${s.name}`,s.n,pc(s.inside,0),pc(s.hit,0),pc(s.width)]));
const draw=()=>{fan();bars('cover','在80%範圍',[0,1],.8,'應該要有的 80%');bars('hit','方向對',[.2,.9],main['永遠猜漲'],`永遠猜漲 ${pc(main['永遠猜漲'])}`);period();money()};
all();$('group').onchange=all;$('stock').onchange=fan;draw();let old=innerWidth;addEventListener('resize',()=>{if(innerWidth!=old){old=innerWidth;draw()}});
}</script></body></html>
"""

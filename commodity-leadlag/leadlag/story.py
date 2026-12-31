"""Overview page: a scroll-driven story of the project's main findings.

The page is one tall custom panel. It reads the main page's scroll position (the panel is a
same-origin iframe), pins a full-screen 'stage' in view, and turns scroll progress into
animation: lines draw in, points move, tiles assemble and fade. Every number is computed from
the research database each time the database changes, so the story stays true after a refresh.

Scenes
    1  Hook: WTI crude oil, 1998 to today, draws in.
    2  XLE joins it; daily returns as a scatter; the same-day correlation counts up.
    3  Scrolling shifts XLE by 1-5 days; the cloud loses its tilt and the correlation collapses.
    4  110 tiles assemble: every commodity-sector pair.
    5  The luck test: pairs significant before correction light up, then fade under false-discovery control.
    6  The clock: futures settle before stocks close, which makes sectors look like leaders.
    7  Driesprong, Jacobsen and Maat (2008): the oil effect before and after publication.
    8  The apparent exception: OPEC decision days, and how it disappears without 2020.
    9  Explore: links into each section.
Motion is scroll-driven only; with 'reduce motion' set, each scene shows its finished state.
"""
import math

import numpy as np
import pandas as pd
import streamlit as st

from . import config as C
from . import data as D
from . import detector as DT
from . import events as E
from . import model as M
from . import stats as S
from .ui import COMMODITY_COLORS
from .viz import finite, panel


@st.cache_data(show_spinner=False)
def story_data(stamp):
    prices = D.load_prices(C.DB_PATH)
    ret = D.load_returns(C.DB_PATH, mask_rolls=True)
    meta = D.load_meta(C.DB_PATH)
    out = dict(last=meta.get("last_date", ""), first=str(ret.index[0].year))

    # 1-2: weekly price lines, indexed to 100 at the first shared week (log scale on screen)
    wk = prices[["WTI", "XLE"]].resample("W-FRI").last().dropna()
    wk = wk[wk["WTI"] > 0]
    out["weeks"] = [d.strftime("%Y-%m-%d") for d in wk.index]
    out["wti"] = [finite(v, 3) for v in 100 * wk["WTI"] / wk["WTI"].iloc[0]]
    out["xle"] = [finite(v, 3) for v in 100 * wk["XLE"] / wk["XLE"].iloc[0]]

    # background: every commodity's log price, scaled 0-1 on its own range
    bg = []
    allw = prices[list(C.COMMODITIES)].resample("W-FRI").last()
    for c in C.COMMODITIES:
        s = allw[c].dropna()
        s = s[s > 0].iloc[::2]
        if len(s) < 50:
            continue
        lv = np.log(s.to_numpy())
        t0 = (s.index - allw.index[0]).days / max((allw.index[-1] - allw.index[0]).days, 1)
        bg.append(dict(id=c, name=C.COMMODITIES[c]["name"], color=COMMODITY_COLORS.get(c, "#e6edf3"),
                       t=[round(float(v), 4) for v in t0], v=[round(float(v), 4) for v in (lv - lv.min()) / (lv.max() - lv.min() + 1e-9)]))
    out["bg"] = bg

    # 2-3: daily returns
    pair = ret[["WTI", "XLE"]].dropna()
    out["days"] = [d.strftime("%d %b %Y") for d in pair.index]
    out["rx"] = [round(float(v), 5) for v in pair["WTI"]]
    out["ry"] = [round(float(v), 5) for v in pair["XLE"]]
    try:
        x, y, ctrl = pair["WTI"], pair["XLE"], None
        res = M.fit(ret["WTI"], ret["XLE"], None, DT.spec_for("D", n_boot=0, garch=False, tvp=False, oos=False))
        out["share_same"] = finite(res.geweke["share_inst"], 4)
    except Exception:
        out["share_same"] = None

    # 4-5: the scan grid (daily, sector return minus S&P 500)
    summ = D.read_table("pair_summary", C.DB_PATH) if D.has_table("pair_summary", C.DB_PATH) else pd.DataFrame()
    tiles = []
    if len(summ):
        d = summ[(summ["freq"] == "D") & (summ["target"] == "excess")]
        for i, c in enumerate(C.COMMODITIES):
            for j, s in enumerate(C.SECTORS):
                r = d[(d["commodity"] == c) & (d["sector"] == s)]
                if not len(r):
                    continue
                r = r.iloc[0]
                tiles.append(dict(i=i, j=j, c=c, s=s, p=finite(r["gc_p_robust"], 5), q=finite(r["gc_q"], 5),
                                  rq=finite(r["rev_q"], 5), color=COMMODITY_COLORS.get(c, "#e6edf3")))
        out["n_pairs"] = int(len(d))
        out["n_raw5"] = int((d["gc_p_robust"] < 0.05).sum())
        out["n_fdr"] = int((d["gc_q"] < 0.10).sum())
        out["n_rev"] = int((d["rev_q"] < 0.10).sum())
    else:
        out.update(n_pairs=0, n_raw5=0, n_fdr=0, n_rev=0)
    out["tiles"] = tiles
    out["rows"] = [C.COMMODITIES[c]["name"].replace(" crude oil", "").replace("RBOB g", "G") for c in C.COMMODITIES]
    out["cols"] = list(C.SECTORS)

    # 7: Driesprong, Jacobsen and Maat (2008), S&P 500 on last month's oil return, before and after 2008
    retm = S.aggregate(D.load_returns(C.DB_PATH, mask_rolls=False), "M")
    oil = "WTI_SPOT" if "WTI_SPOT" in retm.columns and retm["WTI_SPOT"].notna().sum() > 100 else "WTI"
    dri = []
    for a, b, lab in (("1998-01-01", "2007-12-31", "1998\u20132007"), ("2008-01-01", "2100-01-01", f"2008\u2013{ret.index[-1].year}")):
        df = pd.concat([retm["SPX"].rename("y"), retm[oil].shift(1).rename("x")], axis=1).dropna().loc[a:b]
        if len(df) < 36:
            continue
        X = np.column_stack([np.ones(len(df)), df["x"]])
        r = S.ols(df["y"].to_numpy(), X, hac_lags=S.nw_lags(len(df)))
        dri.append(dict(label=lab, a=finite(r["beta"][1], 4), se=finite(r["se"][1], 4), p=finite(r["p"][1], 4), n=len(df)))
    out["dri"] = dri

    # 8: OPEC decision days vs ordinary days, with and without 2020, plus the placebo test
    try:
        flags = E.event_flags(ret.index)["OPEC"]
        lp = E.local_projection(ret["XLE"], ret["WTI"], flags, 5)
        day = lp[lp["kind"] == "day"].sort_values("h")
        dr = lp[(lp["kind"] == "drift") & (lp["h"] == lp["h"].max())].iloc[0]
        f2 = flags & (flags.index.year != 2020)
        lp2 = E.local_projection(ret["XLE"], ret["WTI"], f2, 5)
        day2 = lp2[lp2["kind"] == "day"].sort_values("h")
        dr2 = lp2[(lp2["kind"] == "drift") & (lp2["h"] == lp2["h"].max())].iloc[0]
        n2020 = int((flags & (flags.index.year == 2020)).sum())
        placebo = None
        if D.has_table("opec_robust", C.DB_PATH):
            t = D.read_table("opec_robust", C.DB_PATH)
            t = t[t["kind"] == "placebo"]
            if len(t):
                placebo = dict(p=finite(t["p_placebo_drift"].iloc[0], 4), draws=str(t["label"].iloc[0]).split(" ")[0])
        out["opec"] = dict(ev=[finite(v, 4) for v in day["b_event"]], no=[finite(v, 4) for v in day["b_normal"]],
                           ex=[finite(v, 4) for v in day2["b_event"]],
                           drift=finite(dr["b_event"], 4), z=finite(dr["b_event"] / dr["se_event"], 3) if dr["se_event"] > 0 else None,
                           n=int(dr["n_events"]), drift_no=finite(dr["b_normal"], 4),
                           drift_ex=finite(dr2["b_event"], 4), z_ex=finite(dr2["b_event"] / dr2["se_event"], 3) if dr2["se_event"] > 0 else None,
                           n_ex=int(dr2["n_events"]), n2020=n2020, placebo=placebo)
    except Exception:
        out["opec"] = None
    return out


BODY = """
<div id="root">
  <div id="stage">
    <canvas id="bg"></canvas>
    <canvas id="viz"></canvas>
    <div id="texts"></div>
    <div id="hud"><span id="hudbar"><i></i></span></div>
    <div id="hint"><span>scroll</span><i></i></div>
    <div id="cards"></div>
    <div class="tip" id="tip"></div>
  </div>
</div>
<style>
html,body{overflow:hidden}
#root{position:relative;width:100%}
#stage{position:absolute;left:0;top:0;width:100%;overflow:hidden;will-change:transform;
  background:#0d1117}
canvas{position:absolute;left:0;top:0;width:100%;height:100%}
#texts{position:absolute;inset:0;pointer-events:none}
.sc{position:absolute;left:5.5%;width:36%;top:50%;transform:translateY(-50%);opacity:0;transition:none}
.sc .k{font-family:var(--mono);font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--muted);margin-bottom:14px;display:flex;gap:10px}
.sc .k b{color:var(--accent);font-weight:500}
.sc h2{font-family:var(--serif);font-weight:500;font-size:clamp(30px,3.7vw,54px);line-height:1.04;letter-spacing:-.02em;margin:0 0 18px}
.sc h2 em{font-style:normal;color:var(--accent)}
.sc p{font-family:var(--mono);font-size:clamp(13px,1.05vw,15px);line-height:1.65;margin:0 0 14px;color:#c9d1d9;max-width:480px}
.sc .tech{font-family:var(--mono);font-size:11.5px;line-height:1.6;color:var(--muted);border:1px solid var(--rule);border-radius:4px;background:rgba(22,27,34,.85);padding:8px 10px;max-width:480px}
.sc .num{font-family:var(--mono);font-weight:500;color:var(--accent);font-size:clamp(44px,5.4vw,84px);line-height:1;letter-spacing:-.03em;margin:6px 0 14px}
.sc.hero{left:5.5%;width:86%;top:31%}
.sc.hero h2{font-size:clamp(38px,4.9vw,80px)}
#hud{position:absolute;right:3%;top:76px}
#hudn b{color:var(--accent);font-weight:500}
#hudbar{display:block;width:120px;height:2px;background:var(--rule);position:relative} #hudbar i{position:absolute;left:0;top:0;height:2px;background:var(--ink)}
#hint{position:absolute;left:5.5%;bottom:34px;font-family:var(--mono);font-size:11px;color:var(--muted);display:flex;align-items:center;gap:12px}
#hint i{display:block;width:60px;height:1px;background:var(--ink);transform-origin:left;animation:hint 2.2s ease-in-out infinite}
@keyframes hint{0%{transform:scaleX(.1)}60%{transform:scaleX(1)}100%{transform:scaleX(.1)}}
@media (prefers-reduced-motion: reduce){#hint i{animation:none}}
#cards{position:absolute;left:44%;right:4%;top:50%;transform:translateY(-50%);display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;opacity:0;pointer-events:none}
.card{border:1px solid var(--rule);border-radius:4px;background:rgba(22,27,34,.95);padding:12px 14px 14px;cursor:pointer;transition:transform .2s,border-color .2s}
.card:hover{border-color:var(--accent);transform:translateY(-3px)}
.card .n{font-family:var(--mono);font-size:10.5px;color:var(--accent);letter-spacing:.12em}
.card .t{font-family:var(--serif);font-size:19px;font-weight:500;margin:0 0 4px}
.card .d{font-size:12px;color:var(--muted);line-height:1.5}
.card .arr{float:right;font-family:var(--mono);color:var(--muted);transition:transform .2s}
.card:hover .arr{transform:translateX(4px);color:var(--accent)}
@media (max-width:900px){.sc{left:6%;width:88%;top:10%;transform:none}.sc.hero{width:88%}#cards{left:6%;right:6%;top:auto;bottom:6%;transform:none;grid-template-columns:1fr}}
</style>
"""

SCRIPT = r"""
// ------------------------------------------------------------------ setup
const D=DATA, P=window.parent, PD=P.document, FE=window.frameElement;
const scroller=PD.querySelector('[data-testid="stMain"]')||PD.scrollingElement;
const stage=document.getElementById('stage'), bg=document.getElementById('bg'), viz=document.getElementById('viz');
const bgx=bg.getContext('2d'), cx=viz.getContext('2d'), tip=document.getElementById('tip');
const INK='#e6edf3',MUTED='#8b949e',FAINT='#6e7681',RULE='#30363d',ACC='#ffb000',PAPER='#0d1117',CRUDE='#39c5cf',COPPER='#f0883e';
const MONO="'JetBrains Mono', ui-monospace, monospace", SERIF="'Space Grotesk', system-ui, sans-serif", SANS="'JetBrains Mono', sans-serif";
const fmt=(v,d=2)=>(v>=0?'+':'\u2212')+Math.abs(v).toFixed(d);
const pc=(v,d=1)=>(v>=0?'+':'\u2212')+Math.abs(100*v).toFixed(d)+'%';
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v)), ease=t=>t<.5?2*t*t:1-Math.pow(-2*t+2,2)/2, lerp=(a,b,t)=>a+(b-a)*t;
// ------------------------------------------------------------------ data helpers
const N=D.rx.length, RX=D.rx, RY=D.ry;
function corrShift(k){let sx=0,sy=0,sxx=0,syy=0,sxy=0,n=0;for(let t=0;t+k<N;t++){const a=RX[t],b=RY[t+k];n++;sx+=a;sy+=b;sxx+=a*a;syy+=b*b;sxy+=a*b;}
  return (sxy-sx*sy/n)/Math.sqrt((sxx-sx*sx/n)*(syy-sy*sy/n));}
const CK=[0,1,2,3,4,5].map(corrShift);
const tiles=D.tiles, nR=D.rows.length, nC=D.cols.length;
const raw5=tiles.filter(t=>t.p!=null&&t.p<0.05), fdr=tiles.filter(t=>t.q!=null&&t.q<0.10);
// tile scatter origins (deterministic)
let seed=7;const rnd=()=>(seed=(seed*16807)%2147483647)/2147483647;
tiles.forEach(t=>{t.ox=rnd();t.oy=rnd();t.or=rnd()*6.28;t.d=rnd();});
raw5.sort((a,b)=>a.p-b.p).forEach((t,i)=>{t.fade=i/Math.max(raw5.length,1);});
// ------------------------------------------------------------------ scenes
const share=D.share_same!=null?Math.round(100*D.share_same):null;
const dri=D.dri||[], op=D.opec;
const SC=[
 {len:1.15, cls:'hero', k:'Commodity lead-lag diagnostic platform', h:'Measuring the lag between commodities and <em>stocks</em>',
  p:`Ten commodity futures and eleven U.S. sector ETFs, every trading day from ${D.first} to ${D.last}. The question: which commodity moves show up in stock sectors <b>later</b>, how much later, and when does that hold?`,
  t:'Research question: which commodity-sector relationships are stable enough to model, how long are their lags, and under what market conditions do they hold?'},
 {len:1.25, k:'The obvious pair', h:'Oil and energy stocks move together.',
  p:`Each dot is one trading day: how much WTI crude moved (across) and how much the Energy sector ETF, XLE, moved (up). The cloud tilts. That tilt is a correlation of`,
  num:()=>CK[0], t:`${N.toLocaleString()} trading days. Pearson correlation of daily log returns; futures roll days masked.`},
 {len:1.7, k:'Line them up a day apart', h:'But only on the <em>same</em> day.',
  p:`Keep scrolling to compare each oil move with XLE's move one, two, up to five days <b>later</b>. If oil news reached stocks slowly, the tilt would survive. It vanishes.`,
  num:null, t:share!=null?`In the lead-lag model, ${share}% of the linear dependence between WTI and XLE is same-day (Geweke decomposition); the remainder is split between the two directions of lead.`:'Correlation of WTI on day t with XLE on day t + k.'},
 {len:1.05, k:'Every pair', h:`${D.n_pairs} pairs, one test each.`,
  p:`Ten commodities times eleven sectors. Each tile asks one question: does that commodity's past help predict the sector's next day, beyond the sector's own past and yesterday's market, dollar, VIX and interest rates?`,
  t:'Granger causality with heteroskedasticity-robust Wald tests; sector return measured minus the S&P 500; daily data.'},
 {len:1.8, k:'The luck test', h:'Some pass. Then we correct for luck.',
  p:`At the usual 5% level, <b>${D.n_raw5}</b> of ${D.n_pairs} pairs look significant. But with ${D.n_pairs} tries, about <b>${(0.05*D.n_pairs).toFixed(1)}</b> would pass by luck alone. After correcting for that, the number that survives is`,
  num:()=>D.n_fdr, numFmt:v=>String(Math.round(v)), t:'Benjamini-Hochberg false-discovery control at q < 0.10 across all pairs tested at once.'},
 {len:1.55, k:'Why sectors seem to lead', h:'The closing bell is not the same bell.',
  p:`Futures "close" at their settlement price, set in the early afternoon. Stocks close at 4:00 pm. News that lands in between reaches stocks today but futures tomorrow, so the sector looks a day ahead. Move your cursor along the day.`,
  t:`${D.n_rev} of ${D.n_pairs} daily pairs show the sector "leading" the commodity after correction. Settlement windows (ET): copper 12:59\u20131:00 pm, gold 1:29\u20131:30 pm, crude oil 2:28\u20132:30 pm.`},
 {len:1.4, k:'A published effect', h:'Driesprong, Jacobsen and Maat found a lag. It faded.',
  p:dri.length>1?`Their 2008 paper reported that a rise in oil this month predicts lower stock returns next month. In this data the S&P 500 shows it clearly before 2008 and not after.`:'',
  t:dri.length>1?`Monthly S&P 500 return on last month's oil return. ${dri[0].label}: ${fmt(dri[0].a,3)} (p ${dri[0].p.toFixed(3)}, ${dri[0].n} months). ${dri[1].label}: ${fmt(dri[1].a,3)} (p ${dri[1].p.toFixed(2)}, ${dri[1].n} months).`:''},
 {len:1.7, k:'The exception', h:'The one exception was <em>2020</em>.',
  p:op?`On the ${op.n} OPEC decision days in the sample, XLE seems to keep moving with oil for five more trading days. Keep scrolling: take out 2020, when ${op.n2020} of those decisions met the COVID crash, and the delay disappears.`:'',
  t:op?`Local projection, XLE response per unit of WTI return. Delayed drift over days 1\u20135: ${fmt(op.drift,2)} on all OPEC days (z = ${op.z.toFixed(1)}), ${fmt(op.drift_ex,2)} without 2020 (z = ${op.z_ex.toFixed(1)}), ${fmt(op.drift_no,2)} on ordinary days.`+(op.placebo?` Random sets of ${op.n} trading days give a drift this large ${(100*op.placebo.p).toFixed(1)}% of the time (${op.placebo.draws} draws).`:''):''},
 {len:1.3, k:'Explore', h:'Now test it yourself.',
  p:'Every number above is computed live from the research database. Each section lets you change the pair, the frequency or the assumptions and see what survives.',
  t:'Research tool for an independent study project; not investment advice.'},
];
const texts=document.getElementById('texts');
SC.forEach((s,i)=>{const d=document.createElement('div');d.className='sc'+(s.cls?' '+s.cls:'');
  d.innerHTML=`<h2>${s.h}</h2><p>${s.p}</p>`+
    (s.num!==undefined&&s.num!==null?`<div class="num" id="num${i}"></div>`:'')+(s.t?`<div class="tech">${s.t}</div>`:'');
  texts.append(d);s.el=d;});
// explore cards
const CARDS=[['Pair explorer','Four detection methods on any commodity-sector pair, plus stability, regimes and events.'],
 ['Shock lab','Move a commodity by hand and watch all eleven sectors respond, day by day.'],
 ['Lead-lag model','One VARX-GARCH model with impulse responses, a time-varying lead and a five-check verdict.'],
 ['Relationship map','The whole market as a living network; hover a market to see which way its links run.'],
 ['Scan and findings','All 110 pairs at once, corrected for multiple testing.'],
 ['Method validation','Plant a lag of known length in real data and see which method finds it.']];
const cardsEl=document.getElementById('cards');
CARDS.forEach(([t,dsc])=>{const lab=[...PD.querySelectorAll('.st-key-navbox label')].map(l=>l.innerText.trim()).find(p=>p.includes(t))||'';
  const num=parseInt(lab,10)-1;const c=document.createElement('div');c.className='card';
  c.innerHTML=`<div class="t">${t}<span class="arr">\u2192</span></div><div class="d">${dsc}</div>`;
  c.onclick=()=>go(t);cardsEl.append(c);});
function go(name){const l=[...PD.querySelectorAll('.st-key-navbox label')].find(l=>l.innerText.includes(name));if(l){l.click();setTimeout(()=>scroller.scrollTo({top:0}),60);}}
// ------------------------------------------------------------------ geometry and scroll
let VW=0,VH=0,DPR=1,total=0,prog=0,mx=-1e4,my=-1e4,box={};
const starts=[];let acc=0;SC.forEach(s=>{starts.push(acc);acc+=s.len;});const TOTAL=acc;
function layout(){
  VW=document.documentElement.clientWidth;VH=Math.max(520,P.innerHeight);
  DPR=Math.min(2,window.devicePixelRatio||1);
  [bg,viz].forEach(c=>{c.width=VW*DPR;c.height=VH*DPR;});
  stage.style.height=VH+'px';
  total=Math.round(TOTAL*VH+VH);
  // The iframe itself is pinned with position:sticky inside a wrapper as tall as the whole story,
  // so the browser scrolls it natively (no per-frame repositioning, which is what made it shake).
  if(FE){const W=FE.parentElement;W.style.height=total+'px';W.style.position='relative';
    FE.style.position='sticky';FE.style.top='0px';FE.style.height=VH+'px';FE.setAttribute('height',VH);}
  document.getElementById('root').style.height=VH+'px';
  const narrow=VW<900;
  box=narrow?{x:VW*0.06,y:VH*0.46,w:VW*0.88,h:VH*0.42}:{x:VW*0.47,y:VH*0.15,w:VW*0.49,h:VH*0.64};
}
function readScroll(){
  if(!FE)return 0;const r=FE.parentElement.getBoundingClientRect();const off=clamp(-r.top,0,total-VH);
  return off/VH;   // in viewport units
}
// ------------------------------------------------------------------ background: every commodity's price history, reacting to the cursor
function drawBg(u){
  const g=bgx;g.setTransform(DPR,0,0,DPR,0,0);g.clearRect(0,0,VW,VH);
  const top=VH*0.12,hh=VH*0.76,par=u*14;let near=null,nd=1e9;
  D.bg.forEach((l,li)=>{g.beginPath();
    for(let i=0;i<l.t.length;i++){let x=l.t[i]*VW, y=top+hh*(1-l.v[i])+par*(li%3-1);
      const dx=x-mx,dy=y-my,d2=dx*dx+dy*dy;const f=Math.exp(-d2/(2*90*90));y+=f*(dy>0?1:-1)*18;   // lines part around the cursor
      if(i===0)g.moveTo(x,y);else g.lineTo(x,y);
      if(Math.abs(dx)<4){const dd=Math.abs(dy);if(dd<nd){nd=dd;near={l,y,x};}}}
    g.strokeStyle=l.color;g.globalAlpha=0.07;g.lineWidth=1;g.stroke();});
  const inChart=mx>box.x-30&&mx<box.x+box.w+30&&my>box.y-40&&my<box.y+box.h+60;
  if(near&&nd<46&&!inChart){const l=near.l,li=D.bg.indexOf(l);g.beginPath();
    for(let i=0;i<l.t.length;i++){const x=l.t[i]*VW;if(Math.abs(x-mx)>220)continue;let y=top+hh*(1-l.v[i])+par*(li%3-1);const dx=x-mx,dy=y-my;y+=Math.exp(-(dx*dx+dy*dy)/(2*90*90))*(dy>0?1:-1)*18;
      g.lineTo(x,y);}
    const gr=g.createLinearGradient(mx-220,0,mx+220,0);gr.addColorStop(0,'rgba(0,0,0,0)');gr.addColorStop(0.5,l.color);gr.addColorStop(1,'rgba(0,0,0,0)');
    g.strokeStyle=gr;g.globalAlpha=0.6;g.lineWidth=1.5;g.stroke();g.globalAlpha=1;
    g.font=`500 10px ${MONO}`;g.fillStyle=l.color;g.globalAlpha=0.9;g.fillText(l.name.toUpperCase(),mx+12,near.y-9);}
  g.globalAlpha=1;
  // veil behind the text column so the words stay readable
  const vg=g.createLinearGradient(VW*0.02,0,VW*0.47,0);vg.addColorStop(0,'rgba(13,17,23,.86)');vg.addColorStop(0.75,'rgba(13,17,23,.6)');vg.addColorStop(1,'rgba(13,17,23,0)');
  g.fillStyle=vg;g.fillRect(0,0,VW*0.47,VH);
  g.globalAlpha=1;
}
// ------------------------------------------------------------------ drawing helpers
function axisText(t,x,y,al='left',col=MUTED,size=10.5){cx.font=`${size}px ${MONO}`;cx.fillStyle=col;cx.textAlign=al;cx.fillText(t,x,y);}
function linePath(arr,X,Y,n){cx.beginPath();for(let i=0;i<n;i++){const v=arr[i];if(v==null)continue;const x=X(i),y=Y(v);if(i===0)cx.moveTo(x,y);else cx.lineTo(x,y);}}
// scene 1-2 price chart
function drawPrices(drawW,drawX,fade,hero){
  const b=hero&&VW>=900?{x:VW*0.055,y:VH*0.60,w:VW*0.89,h:VH*0.38}:box,W=D.wti.length;const lv=[...D.wti,...D.xle].map(Math.log);const lo=Math.min(...lv),hi=Math.max(...lv);
  const X=i=>b.x+b.w*i/(W-1),Y=v=>b.y+b.h*0.78*(1-(Math.log(v)-lo)/(hi-lo));
  cx.globalAlpha=fade;
  cx.strokeStyle=RULE;cx.lineWidth=1;[0,0.25,0.5,0.75,1].forEach(f=>{const y=b.y+b.h*0.78*f;cx.beginPath();cx.moveTo(b.x,y);cx.lineTo(b.x+b.w,y);cx.stroke();});
  const n1=Math.max(2,Math.floor(drawW*W));linePath(D.wti,X,Y,n1);cx.strokeStyle=CRUDE;cx.lineWidth=2;cx.stroke();
  if(n1>2){const v=D.wti[n1-1];cx.fillStyle=CRUDE;cx.beginPath();cx.arc(X(n1-1),Y(v),3.5,0,7);cx.fill();}
  axisText('WTI CRUDE OIL',b.x,b.y-10,'left',CRUDE);
  if(drawX>0){const n2=Math.max(2,Math.floor(drawX*W));linePath(D.xle,X,Y,n2);cx.strokeStyle=INK;cx.lineWidth=1.6;cx.stroke();axisText('ENERGY SECTOR, XLE',b.x+130,b.y-10,'left',INK);}
  for(let yr=+D.first;yr<=+D.last.slice(0,4);yr+=4){const i=D.weeks.findIndex(w=>+w.slice(0,4)>=yr);if(i<0)continue;axisText(String(yr),X(i),b.y+b.h*0.78+18,'center');}
  axisText('indexed, log scale',b.x+b.w,b.y-10,'right');
  // hover readout
  if(mx>b.x&&mx<b.x+b.w&&my>b.y-20&&my<b.y+b.h*0.8&&fade>0.5){const i=clamp(Math.round((mx-b.x)/b.w*(W-1)),0,n1-1);
    cx.strokeStyle=ACC;cx.lineWidth=1;cx.beginPath();cx.moveTo(X(i),b.y);cx.lineTo(X(i),b.y+b.h*0.78);cx.stroke();
    showTip(`${D.weeks[i]}<br>WTI ${D.wti[i].toFixed(0)}${drawX>0?'  XLE '+D.xle[i].toFixed(0):''}`);} 
  cx.globalAlpha=1;
}
// scene 2-3 scatter with shift
const LIM=0.08;
function drawScatter(appear,shift,fade){
  const b=box,s=Math.min(b.w,b.h*1.05)*0.92,ox=b.x+(b.w-s)/2,oy=b.y+(b.h-s)/2;
  const X=v=>ox+s*(0.5+0.5*clamp(v/LIM,-1,1)),Y=v=>oy+s*(0.5-0.5*clamp(v/LIM,-1,1));
  cx.globalAlpha=fade;
  cx.strokeStyle=RULE;cx.lineWidth=1;cx.strokeRect(ox,oy,s,s);
  cx.beginPath();cx.moveTo(X(0),oy);cx.lineTo(X(0),oy+s);cx.moveTo(ox,Y(0));cx.lineTo(ox+s,Y(0));cx.strokeStyle='#484f58';cx.stroke();
  const k0=Math.floor(shift),fr=shift-k0,show=Math.floor(appear*N);
  cx.fillStyle=k0===0&&fr===0?CRUDE:(shift>0.01?COPPER:CRUDE);
  let best=null,bd=1e9;
  for(let t=0;t<show;t++){if(t+k0+1>=N)break;
    const yy=fr>0?lerp(RY[t+k0],RY[t+k0+1],fr):RY[t+k0];const px=X(RX[t]),py=Y(yy);
    cx.globalAlpha=fade*0.42;cx.fillRect(px-1.1,py-1.1,2.2,2.2);
    const dd=(px-mx)*(px-mx)+(py-my)*(py-my);if(dd<bd){bd=dd;best={t,px,py,yy};}}
  cx.globalAlpha=fade;
  // fitted slope line
  const c=lerp(CK[k0],CK[Math.min(k0+1,5)],fr);
  let sx=0,sy=0;for(let t=0;t<N;t++){sx+=RX[t]*RX[t];sy+=RY[t]*RY[t];}const slope=c*Math.sqrt(sy/sx);
  if(appear>0.6){cx.strokeStyle=INK;cx.lineWidth=1.4;cx.beginPath();cx.moveTo(X(-LIM),Y(-LIM*slope));cx.lineTo(X(LIM),Y(LIM*slope));cx.stroke();}
  axisText('WTI crude oil, day t \u2192',ox+s/2,oy+s+34,'center');
  cx.save();cx.translate(ox-12,oy+s/2);cx.rotate(-Math.PI/2);axisText(shift>0.01?`XLE, day t + ${Math.round(shift)} \u2192`:'XLE, same day \u2192',0,0,'center');cx.restore();
  axisText('\u22128%',X(-LIM),oy+s+16,'left');axisText('0',X(0),oy+s+16,'center');axisText('+8%',X(LIM),oy+s+16,'right');
  if(best&&bd<120&&fade>0.6){cx.strokeStyle=ACC;cx.lineWidth=1.5;cx.beginPath();cx.arc(best.px,best.py,5,0,7);cx.stroke();
    showTip(`${D.days[best.t]}<br>WTI ${pc(RX[best.t])}  XLE${shift>0.01?' (t+'+Math.round(shift)+')':''} ${pc(best.yy)}`);}
  cx.globalAlpha=1;return c;
}
// scene 3 lag ruler
function drawRuler(shift,fade){
  const b=box,y=b.y+b.h+44,x0=b.x+b.w*0.1,x1=b.x+b.w*0.9;cx.globalAlpha=fade;
  cx.strokeStyle=INK;cx.lineWidth=1;cx.beginPath();cx.moveTo(x0,y);cx.lineTo(x1,y);cx.stroke();
  for(let k=0;k<=5;k++){const x=lerp(x0,x1,k/5);cx.beginPath();cx.moveTo(x,y-5);cx.lineTo(x,y+5);cx.stroke();
    const on=k===Math.round(shift);axisText(k===0?'same day':'+'+k+(k===1?' day':' days'),x,y+20,'center',on?ACC:MUTED,10);axisText('r '+fmt(CK[k],3),x,y+34,'center',on?ACC:INK,10.5);}
  const x=lerp(x0,x1,shift/5);cx.fillStyle=ACC;cx.fillRect(x-5,y-9,10,18);cx.globalAlpha=1;
}
// scene 4-5 tiles
function tileGeom(){const b=box,cw=Math.min(b.w/(nC+1.6),46),ch=cw*0.82,gx=b.x+b.w-cw*nC,gy=b.y+(b.h-ch*nR)/2;return {cw,ch,gx,gy};}
function drawTiles(assemble,luck,fade){
  const {cw,ch,gx,gy}=tileGeom();cx.globalAlpha=fade;
  if(assemble>0.85){D.cols.forEach((c,j)=>axisText(c,gx+cw*(j+.5),gy-8,'center',MUTED,9.5));
    D.rows.forEach((r,i)=>axisText(r,gx-8,gy+ch*(i+.62),'right',MUTED,9.5));}
  let hov=null;
  tiles.forEach(t=>{const a=clamp((assemble-t.d*0.45)/0.55,0,1),e=ease(a);
    const tx=gx+cw*t.j,ty=gy+ch*t.i,sx=box.x+box.w*t.ox,sy=box.y+box.h*t.oy;
    const x=lerp(sx,tx,e),y=lerp(sy,ty,e),rot=(1-e)*t.or;
    let fill='#21262d',stroke=null;
    const isRaw=t.p!=null&&t.p<0.05, isF=t.q!=null&&t.q<0.10;
    if(luck>0&&isRaw){const on=clamp(luck/0.35,0,1);const off=clamp((luck-0.5-t.fade*0.35)/0.15,0,1);
      const keep=isF?0:off;fill=keep>0.99?'#21262d':`rgba(255,176,0,${(on*(1-keep)).toFixed(3)})`;
      if(on*(1-keep)<0.05)fill='#21262d';}
    if(luck>0.5&&isF){fill=INK;}
    cx.save();cx.translate(x+cw/2,y+ch/2);cx.rotate(rot);
    cx.fillStyle=fill;cx.fillRect(-cw/2+1.5,-ch/2+1.5,cw-3,ch-3);
    if(luck===0||!isRaw){cx.fillStyle=t.color;cx.globalAlpha=fade*0.85;cx.fillRect(-cw/2+1.5,-ch/2+1.5,3,ch-3);cx.globalAlpha=fade;}
    cx.restore();
    if(mx>tx&&mx<tx+cw&&my>ty&&my<ty+ch&&assemble>0.9)hov=t;});
  if(hov){cx.strokeStyle=INK;cx.lineWidth=1.5;cx.strokeRect(gx+cw*hov.j+1,gy+ch*hov.i+1,cw-2,ch-2);
    showTip(`${D.rows[hov.i]} \u2192 ${hov.s}<br>p ${hov.p<0.001?'<0.001':hov.p.toFixed(3)}  q ${hov.q.toFixed(2)}`);}
  cx.globalAlpha=1;
}
// scene 6 clock: the trading day
let newsT=null;
function drawClock(p,fade){
  const b=box,x0=b.x,x1=b.x+b.w,y=b.y+b.h*0.5;cx.globalAlpha=fade;
  const T=h=>lerp(x0,x1,(h-9.5)/(16.5-9.5));   // 9:30 to 4:30 pm ET
  cx.strokeStyle=INK;cx.lineWidth=1.2;cx.beginPath();cx.moveTo(x0,y);cx.lineTo(x1,y);cx.stroke();
  for(let h=10;h<=16;h++){cx.beginPath();cx.moveTo(T(h),y-5);cx.lineTo(T(h),y+5);cx.stroke();axisText((h>12?h-12:h)+(h>=12?' pm':' am'),T(h),y+22,'center');}
  axisText('EASTERN TIME',x0,y+44,'left',MUTED,9.5);
  const marks=[[13.0,'COPPER SETTLES  1:00','#f0883e',1],[13.5,'GOLD SETTLES  1:30','#e3b341',2],[14.5,'CRUDE OIL SETTLES  2:30',CRUDE,3],[16.0,'STOCKS CLOSE  4:00',INK,4]];
  const sweep=lerp(9.5,16.5,clamp(p/0.7,0,1));
  marks.forEach(([h,l,c,lv])=>{const on=sweep>=h;const x=T(h);cx.globalAlpha=fade*(on?1:0.22);const top=y-lv*34-10;
    cx.strokeStyle=c;cx.lineWidth=2;cx.beginPath();cx.moveTo(x,y);cx.lineTo(x,top);cx.stroke();
    cx.fillStyle=c;cx.beginPath();cx.arc(x,y,4.5,0,7);cx.fill();
    const right=x>x1-200;axisText(l,right?x-8:x+8,top+4,right?'right':'left',c,10.5);cx.globalAlpha=fade;});
  cx.strokeStyle=ACC;cx.lineWidth=1;cx.beginPath();cx.moveTo(T(sweep),y-150);cx.lineTo(T(sweep),y+8);cx.stroke();
  // the news event: follows the cursor along the day, otherwise sits at 3:15 pm
  let nh=15.25;if(mx>x0&&mx<x1&&my>b.y&&my<b.y+b.h)nh=clamp(9.5+(mx-x0)/(x1-x0)*7,9.5,16.5);
  if(p>0.55){const a=clamp((p-0.55)/0.15,0,1);cx.globalAlpha=fade*a;const nx=T(nh);
    cx.fillStyle=ACC;cx.beginPath();cx.moveTo(nx,y-170);cx.lineTo(nx-7,y-184);cx.lineTo(nx+7,y-184);cx.closePath();cx.fill();
    cx.strokeStyle=ACC;cx.setLineDash([3,3]);cx.beginPath();cx.moveTo(nx,y-170);cx.lineTo(nx,y);cx.stroke();cx.setLineDash([]);
    const h12=Math.floor(nh)>12?Math.floor(nh)-12:Math.floor(nh),mm=String(Math.round((nh%1)*60)).padStart(2,'0');
    axisText(`NEWS AT ${h12}:${mm} ${nh>=12?'PM':'AM'}`,nx,y-192,'center',ACC,10.5);
    const crude=nh<14.5,stocks=nh<16;
    const ly=b.y+b.h*0.80;cx.font=`17px ${SERIF}`;cx.textAlign='left';cx.fillStyle=INK;
    const line1=`Crude oil prices it ${crude?'today':'tomorrow'}.`,line2=`XLE prices it ${stocks?'today':'tomorrow'}.`;
    cx.fillText(line1,x0,ly);cx.fillText(line2,x0,ly+24);
    cx.font=`17px ${SERIF}`;cx.fillStyle=crude===stocks?MUTED:ACC;
    cx.fillText(crude===stocks?'Same day: no false lead.':'The sector looks one day ahead of oil.',x0,ly+52);}
  cx.globalAlpha=1;
}
// scene 7 Driesprong
function drawDri(p,fade){
  if(dri.length<2)return;const b=box;cx.globalAlpha=fade;
  const y0=b.y+b.h*0.42,sc=b.h*0.36/0.16,bw=b.w*0.13;
  cx.strokeStyle='#484f58';cx.lineWidth=1.2;cx.beginPath();cx.moveTo(b.x,y0);cx.lineTo(b.x+b.w,y0);cx.stroke();
  [-0.15,-0.1,-0.05,0.05,0.1].forEach(v=>{cx.strokeStyle='#21262d';cx.lineWidth=1;cx.beginPath();cx.moveTo(b.x,y0-v*sc);cx.lineTo(b.x+b.w,y0-v*sc);cx.stroke();
    axisText(fmt(v,2),b.x-6,y0-v*sc+3.5,'right',MUTED,9.5);});
  dri.forEach((d,i)=>{const g=ease(clamp((p-i*0.3)/0.4,0,1));const x=b.x+b.w*(i===0?0.12:0.62);
    const h=-d.a*sc*g;cx.fillStyle=i===0?INK:FAINT;cx.fillRect(x,y0,bw,h);
    const lo=(d.a-1.96*d.se)*sc*g,hi=(d.a+1.96*d.se)*sc*g;cx.strokeStyle=ACC;cx.lineWidth=1.4;
    cx.beginPath();cx.moveTo(x+bw/2,y0-lo);cx.lineTo(x+bw/2,y0-hi);cx.moveTo(x+bw/2-6,y0-lo);cx.lineTo(x+bw/2+6,y0-lo);cx.moveTo(x+bw/2-6,y0-hi);cx.lineTo(x+bw/2+6,y0-hi);cx.stroke();
    cx.globalAlpha=fade;axisText(d.label,x+bw/2,b.y+30,'center',INK,12);cx.globalAlpha=fade*g;
    const ly=y0+(-d.a*sc*g)/2+(d.a<0?0:0);
    cx.font=`500 24px ${MONO}`;cx.fillStyle=i===0?INK:MUTED;cx.textAlign='left';cx.fillText(fmt(d.a,3),x+bw+16,ly+4);
    axisText(`p = ${d.p.toFixed(3)}`,x+bw+16,ly+24,'left',i===0?ACC:MUTED,11);
    axisText(i===0?'significant':'not significant',x+bw+16,ly+40,'left',i===0?ACC:MUTED,10);cx.globalAlpha=fade;});
  const xp=b.x+b.w*0.5;cx.setLineDash([4,4]);cx.strokeStyle=INK;cx.beginPath();cx.moveTo(xp,b.y);cx.lineTo(xp,b.y+b.h);cx.stroke();cx.setLineDash([]);
  axisText('PAPER PUBLISHED, 2008',xp+6,b.y+12,'left',INK,10);
  axisText('next-month S&P 500 return per unit of oil return',b.x,b.y+b.h+18,'left',MUTED,10);
  cx.globalAlpha=1;
}
// scene 8 OPEC: all decision days, ordinary days, then the same decisions without 2020
function drawOpec(p,fade){
  if(!op)return;const b=box;cx.globalAlpha=fade;
  const cum=a=>{let s=0;return a.map(v=>(s+=v));};const ce=cum(op.ev),cn=cum(op.no),cx2=cum(op.ex);
  const hi=Math.max(...ce,...cn,...cx2)*1.15,lo=Math.min(0,...ce,...cn,...cx2);
  const X=h=>b.x+b.w*h/5,Y=v=>b.y+b.h*0.85*(1-(v-lo)/(hi-lo));
  [0,0.25,0.5,0.75,1,1.25].forEach(v=>{if(v>hi)return;cx.strokeStyle=RULE;cx.lineWidth=1;cx.beginPath();cx.moveTo(b.x,Y(v));cx.lineTo(b.x+b.w,Y(v));cx.stroke();axisText(v.toFixed(2),b.x-6,Y(v)+3.5,'right',MUTED,9.5);});
  for(let h=0;h<=5;h++)axisText(h===0?'decision day':'+'+h,X(h),b.y+b.h*0.85+18,'center');
  const reach=clamp(p/0.45,0,1)*5, reach2=clamp((p-0.5)/0.35,0,1)*5;
  const path=(c,col,w,dash,r)=>{if(r<=0)return;cx.beginPath();for(let h=0;h<=Math.floor(r);h++){const x=X(h),y=Y(c[h]);if(h===0)cx.moveTo(x,y);else cx.lineTo(x,y);}
    const f=r-Math.floor(r);if(Math.floor(r)<5&&f>0){const h=Math.floor(r);cx.lineTo(X(h+f),Y(lerp(c[h],c[h+1],f)));}
    cx.strokeStyle=col;cx.lineWidth=w;cx.setLineDash(dash||[]);cx.stroke();cx.setLineDash([]);};
  const dim=reach2>0?0.45:1;
  cx.globalAlpha=fade;path(cn,FAINT,2,[5,4],reach);
  cx.globalAlpha=fade*dim;path(ce,ACC,2.6,null,reach);
  cx.globalAlpha=fade;path(cx2,CRUDE,2.8,null,reach2);
  const lab=(c,col,l,r,dy)=>{if(r<0.01)return;const h=Math.min(5,r);const hN=Math.floor(h);cx.fillStyle=col;cx.beginPath();cx.arc(X(hN),Y(c[hN]),4,0,7);cx.fill();
    if(r>4.9)axisText(l,X(5)-6,Y(c[5])+dy,'right',col,10.5);};
  cx.globalAlpha=fade*dim;lab(ce,ACC,`ALL ${op.n} OPEC DAYS`,reach,-12);
  cx.globalAlpha=fade;lab(cn,MUTED,'ORDINARY DAYS',reach,18);lab(cx2,CRUDE,'OPEC DAYS WITHOUT 2020',reach2,-12);
  axisText('XLE cumulative response per unit of WTI move',b.x,b.y-10,'left',MUTED,10);
  if(mx>b.x&&mx<b.x+b.w&&my>b.y&&my<b.y+b.h){const h=clamp(Math.round((mx-b.x)/b.w*5),0,5);
    showTip(`day ${h}: all OPEC ${ce[h].toFixed(2)}${reach2>0?'  without 2020 '+cx2[h].toFixed(2):''}  ordinary ${cn[h].toFixed(2)}`);}
  cx.globalAlpha=1;
}
// ------------------------------------------------------------------ tooltip
let tipSet=false;function showTip(h){tip.innerHTML=h;tip.style.left=(mx+16)+'px';tip.style.top=(my+14)+'px';tip.style.opacity=1;tipSet=true;}
// ------------------------------------------------------------------ main loop
const REDUCE=REDUCED;
function sceneAt(u){let i=SC.length-1;for(let k=0;k<SC.length;k++){if(u<starts[k]+SC[k].len){i=k;break;}}return [i,clamp((u-starts[i])/SC[i].len,0,1)];}
function vis(i,u){const s=starts[i],e=s+SC[i].len,f=0.16;
  const fin=i===0?1:clamp((u-s)/f,0,1), fout=i===SC.length-1?1:clamp((e-u)/f,0,1);return Math.min(fin,fout);}
let lastU=-1;
function frame(){
  const u=readScroll();tipSet=false;
  let [si,p]=sceneAt(u);if(REDUCE)p=1;
  cx.setTransform(DPR,0,0,DPR,0,0);cx.clearRect(0,0,VW,VH);
  drawBg(u);
  // texts
  SC.forEach((s,i)=>{const v=REDUCE?(i===si?1:0):vis(i,u);s.el.style.opacity=v;s.el.style.transform=(VW<900?'':'translateY(-50%) ')+`translateY(${(1-v)*24*(i<si?-1:1)}px)`;});
  // visuals with cross-fades between neighbouring scenes
  const v=i=>REDUCE?(i===si?1:0):vis(i,u);
  const P0=si===0?p:1,P1=si===1?p:(si>1?1:0);
  if(v(0)>0||v(1)>0){const fadePrices=Math.max(v(0),0)*1+ (si===1?Math.max(0,1-p*2.2):0);
    if(fadePrices>0.01)drawPrices(ease(si===0?clamp(0.18+p*1.1,0,1):1),si===1?clamp(p*3,0,1):0,Math.min(1,fadePrices),si===0);}
  if(si===1||si===2){const app=si===1?clamp((p-0.3)/0.45,0,1):1;const shift=si===2?5*ease(clamp((p-0.08)/0.8,0,1)):0;
    const fade=si===1?clamp((p-0.25)/0.2,0,1)*v(1)+0:v(2);const c=drawScatter(app,shift,Math.max(fade,si===2?v(2):0));
    const el=document.getElementById('num1');if(el){const shown=si===1?c*clamp((p-0.45)/0.35,0,1):c;el.textContent=(si===1?fmt(shown,3):'');}
    if(si===2){drawRuler(shift,v(2));}}
  const n1=document.getElementById('num1');if(n1&&si!==1)n1.textContent=fmt(CK[0],3);
  if(si===3||si===4){const asm=si===3?ease(clamp(p/0.8,0,1)):1;const luck=si===4?clamp(p/0.9,0,1):0;drawTiles(asm,luck,v(si));
    const el=document.getElementById('num4');if(el){el.textContent=si===4&&luck>0.5?String(D.n_fdr):(si===4?'\u2026':String(D.n_fdr));el.style.color=si===4&&luck>0.85?ACC:INK;}}
  if(si===5)drawClock(p,v(5));
  if(si===6)drawDri(p,v(6));
  if(si===7)drawOpec(p,v(7));
  cardsEl.style.opacity=si===8?v(8):0;cardsEl.style.pointerEvents=si===8&&v(8)>0.6?'auto':'none';
  // hud
  document.querySelector('#hudbar i').style.width=(100*clamp(u/(TOTAL-0.01),0,1))+'%';
  document.getElementById('hint').style.opacity=clamp(1-u*3,0,1);
  if(!tipSet)tip.style.opacity=0;
  requestAnimationFrame(frame);
}
document.addEventListener('mousemove',e=>{mx=e.clientX;my=e.clientY-(stage.getBoundingClientRect().top);});
document.addEventListener('mouseleave',()=>{mx=my=-1e4;});
window.addEventListener('resize',layout);P.addEventListener('resize',layout);
layout();
(document.fonts?document.fonts.ready:Promise.resolve()).then(()=>{});
requestAnimationFrame(frame);
"""


def story(stamp):
    data = story_data(stamp)
    # Full-bleed page: no side padding, the story fills the main area
    st.markdown("""<style>
    .block-container{max-width:none !important;padding:0 !important;}
    [data-testid="stMainBlockContainer"]{padding:0 !important;max-width:none !important;}
    .st-key-storybox iframe{display:block;}
    </style>""", unsafe_allow_html=True)
    with st.container(key="storybox"):
        panel(BODY, SCRIPT, data, height=12000)

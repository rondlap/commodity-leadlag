"""Shock lab: 'if this commodity moved X% today, what would each sector do over the next days?'

For one commodity, the lead-lag model (leadlag/model.py) is fitted to it and every sector ETF with
its usual lagged controls; the volatility, time-varying and out-of-sample blocks are switched off
because only the impulse responses are used. Each fit gives the response of the sector to a 1-unit
(log-return) surprise in the commodity, day by day, with wild-bootstrap 95% bands for each day and
for the running total.

Scaling: a move of s percent is a log return of ln(1 + s/100). Responses are linear in the shock, so
the sector's response is ln(1 + s/100) times the unit response; it is shown as a simple percentage,
100 * (exp(r) - 1). Two versions are offered:
    total   the commodity surprise comes with the sector's usual same-day move (generalised response)
    pure    only the part of the commodity's move the sector did not share on the day, so the sector
            starts at zero and any later movement is information it had not yet priced
"""
import numpy as np
import pandas as pd
import streamlit as st

from . import config as C
from . import data as D
from . import detector as DT
from . import model as M
from . import pipeline as P
from . import stats as S
from .ui import COMMODITY_COLORS, SECTOR_COLORS, explain_btn, fmt_p, page_title, show_df
from .viz import finite, panel

HORIZON = {"D": 10, "W": 8, "M": 6}
UNIT = {"D": "day", "W": "week", "M": "month"}


@st.cache_data(show_spinner=False)
def _returns(stamp, freq):
    return S.aggregate(D.load_returns(C.DB_PATH, mask_rolls=True), freq)


@st.cache_data(show_spinner=False)
def shock_paths(stamp, commodity, freq, target, n_boot=400):
    """Unit responses of every sector to a surprise in `commodity`."""
    rd = _returns(stamp, freq)
    H = HORIZON[freq]
    ctrl = P.controls_frame(rd)
    out = []
    if commodity not in rd.columns:
        return out
    for s in C.SECTORS:
        if s not in rd.columns:
            continue
        x, y = rd[commodity], P.target_series(rd, s, target)
        if pd.concat([x, y], axis=1).dropna().shape[0] < C.FREQ[freq]["min_obs"]:
            continue
        spec = DT.spec_for(freq, n_boot=n_boot, garch=False, tvp=False, oos=False, horizon=H)
        try:
            res = M.fit(x, y, ctrl, spec)
        except Exception:
            continue
        b = res.irf["xy"]
        r = lambda a: [finite(v, 7) for v in np.asarray(a)]
        out.append(dict(
            id=s, name=C.SECTORS[s]["name"], color=SECTOR_COLORS.get(s, "#9aa4b1"), p=int(res.p), n=int(res.n),
            start=f"{pd.Timestamp(res.start):%b %Y}", end=f"{pd.Timestamp(res.end):%b %Y}",
            total=r(b["total"]), total_lo=r(b["total_lo"]), total_hi=r(b["total_hi"]),
            ctot_lo=r(b["cum_total_lo"]), ctot_hi=r(b["cum_total_hi"]),
            pure=r(b["pure"]), pure_lo=r(b["pure_lo"]), pure_hi=r(b["pure_hi"]),
            cpure_lo=r(b["cum_pure_lo"]), cpure_hi=r(b["cum_pure_hi"]),
            delayed_p=finite(b.get("delayed_pure_p"), 5),
            delayed_lo=finite(b.get("delayed_total_lo"), 7), delayed_hi=finite(b.get("delayed_total_hi"), 7),
        ))
    return out


def _history(stamp, commodity):
    """The commodity's biggest daily moves, as presets for the shock size."""
    rd = _returns(stamp, "D")
    x = rd[commodity].dropna()
    simple = 100 * (np.exp(x) - 1)
    q = dict(p95=float(simple.abs().quantile(0.95)), p99=float(simple.abs().quantile(0.99)))
    big = simple[(simple > -60) & (simple < 60)]
    up, dn = big.idxmax(), big.idxmin()
    return dict(sd=float(simple.std()), q95=q["p95"], q99=q["p99"],
                up=dict(date=f"{up:%d %b %Y}", v=float(big[up])), dn=dict(date=f"{dn:%d %b %Y}", v=float(big[dn])))


BODY = """
<div id="lab" class="frame">
  <div id="top">
    <div id="shockbox">
      <div class="cap">Shock to <span id="cname"></span></div>
      <div id="shockrow"><span id="shockval" class="mono"></span>
        <input id="shock" type="range" min="-30" max="30" step="0.1"></div>
      <div id="presets"></div>
    </div>
    <div id="toggles">
      <div class="cap">Response</div>
      <div><button class="tg" data-k="mode" data-v="total" title="The sector also makes its usual same-day move">With same-day move</button><button class="tg" data-k="mode" data-v="pure" title="Only what the sector had not priced on the day: it starts at zero">Delayed only</button></div>
      <div class="cap" style="margin-top:8px">Show</div>
      <div><button class="tg" data-k="view" data-v="cum">Running total</button><button class="tg" data-k="view" data-v="day">Each __UNIT__</button>
           <button id="play" class="tg" title="Replay">&#9654; Replay</button></div>
    </div>
  </div>
  <div id="main">
    <div id="chartbox"><div class="cap" id="charthead"></div><svg id="chart"></svg></div>
    <div id="side">
      <div class="cap" id="sidehead"></div>
      <div id="rows"></div>
      <div id="key"><span><i class="k1"></i>same __UNIT__</span><span><i class="k2"></i>arrives later</span><span><i class="k3"></i>95% band</span></div>
    </div>
  </div>
  <div id="say"></div>
  <div class="tip" id="tip"></div>
</div>
<style>
#lab{position:relative;padding:14px 16px 12px}
#top{display:flex;gap:28px;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;margin-bottom:6px}
#shockrow{display:flex;align-items:center;gap:14px}
#shockval{font-size:40px;font-weight:500;letter-spacing:-.02em;min-width:150px;line-height:1.05}
#shockval.neg{color:#f85149}
#shock{width:300px}
#presets{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
#presets button{font-size:10px;padding:3px 7px}
#toggles button{margin-right:4px;margin-top:3px}
#main{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(250px,1fr);gap:22px;margin-top:10px}
#chart{width:100%;height:__CH__px;display:block;cursor:crosshair;touch-action:none;margin-top:6px}
#side{padding-top:4px}
#rows{position:relative;margin-top:8px}
.row{position:absolute;left:0;right:0;height:26px;display:grid;grid-template-columns:44px 1fr 66px;align-items:center;gap:8px;
     transition:transform .45s cubic-bezier(.2,.7,.2,1);cursor:pointer;font-family:var(--mono);font-size:11.5px}
.row .lb{color:var(--ink)} .row .vl{text-align:right;font-weight:500}
.row .tr{position:relative;height:12px}
.row .tr .z{position:absolute;top:-4px;bottom:-4px;width:1px;background:var(--faint)}
.row .tr .b1,.row .tr .b2{position:absolute;top:1px;height:10px;transition:left .3s,width .3s}
.row .tr .b2{background:repeating-linear-gradient(135deg,var(--accent) 0 2px,rgba(255,176,0,.25) 2px 5px)}
.row .tr .ci{position:absolute;top:5px;height:2px;background:rgba(230,237,243,.35);transition:left .3s,width .3s}
.row.dim{opacity:.35} .row.hi .lb{color:var(--accent)}
.row.sig .lb::after{content:" *";color:var(--accent)}
#key{display:flex;gap:12px;margin-top:6px;font-family:var(--mono);font-size:10px;color:var(--muted)}
#key i{display:inline-block;width:12px;height:8px;margin-right:4px;vertical-align:0}
#key .k2{background:repeating-linear-gradient(135deg,var(--accent) 0 2px,rgba(255,176,0,.25) 2px 5px)}
#key .k3{height:2px;vertical-align:3px;background:rgba(230,237,243,.45)}
#say{font-family:var(--mono);font-size:13.5px;line-height:1.6;margin-top:14px;max-width:1000px;color:#c9d1d9}
#say b{font-weight:500;color:#e6edf3} #say .acc{color:var(--accent)}
.axis text{font-size:10.5px;fill:var(--muted)} .axis line,.axis path{stroke:var(--rule)}
</style>
"""

SCRIPT = r"""
const NS='http://www.w3.org/2000/svg', svg=document.getElementById('chart'), tip=document.getElementById('tip');
const S=DATA.sectors, H=DATA.H, U=DATA.unit, CC=DATA.ccolor;
let shock=DATA.shock, mode='total', view='cum', play=REDUCED?H:0, hover=null, pin=null, playT=null;
document.getElementById('cname').textContent=DATA.cname;
const slider=document.getElementById('shock'); slider.value=shock;
// presets: real moves from this commodity's own history
const pr=document.getElementById('presets');
DATA.presets.forEach(p=>{const b=document.createElement('button');b.className='tg';b.textContent=p.label;b.title=p.title;
  b.onclick=()=>{setShock(p.v);replay();};pr.append(b);});
function fmt(v,d=2){if(v==null||isNaN(v))return 'n/a';return (v>=0?'+':'\u2212')+Math.abs(v).toFixed(d)+'%';}
function setShock(v){shock=Math.max(-30,Math.min(30,Math.round(v*10)/10));slider.value=shock;const e=document.getElementById('shockval');
  e.textContent=fmt(shock,1);e.classList.toggle('neg',shock<0);draw();}
slider.oninput=()=>setShock(+slider.value);
document.querySelectorAll('button[data-k]').forEach(b=>{b.onclick=()=>{if(b.dataset.k==='mode')mode=b.dataset.v;else view=b.dataset.v;sync();draw();};});
function sync(){document.querySelectorAll('button[data-k]').forEach(b=>b.classList.toggle('on',(b.dataset.k==='mode'?mode:view)===b.dataset.v));}
sync();
// ---- numbers: unit responses -> percentage responses for the current shock
const L=()=>Math.log(1+shock/100);
function series(s){
  const k=mode==='total'?'total':'pure', a=s[k], lo=s[k+'_lo'], hi=s[k+'_hi'];
  const clo=s[mode==='total'?'ctot_lo':'cpure_lo'], chi=s[mode==='total'?'ctot_hi':'cpure_hi'];
  const l=L(), pct=r=>100*(Math.exp(r)-1);
  const out=[];let cum=0;
  for(let h=0;h<=H;h++){cum+=a[h];
    const v=view==='cum'?cum:a[h], vlo=view==='cum'?clo[h]:lo[h], vhi=view==='cum'?chi[h]:hi[h];
    let b1=l*vlo,b2=l*vhi; if(b1>b2){const t=b1;b1=b2;b2=t;}
    out.push({v:pct(l*v),lo:pct(b1),hi:pct(b2),same:pct(l*a[0])});}
  return out;}
// ---- chart
function el(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||svg).append(e);return e;}
let geom=null;
function draw(){
  const W=svg.clientWidth,Ht=svg.clientHeight, m={l:52,r:58,t:14,b:26};
  while(svg.firstChild)svg.firstChild.remove();
  const all=S.map(s=>({s,d:series(s)}));
  let lo=0,hi=0; all.forEach(o=>o.d.forEach(p=>{lo=Math.min(lo,p.lo,p.v);hi=Math.max(hi,p.hi,p.v);}));
  const pad=(hi-lo)*0.08||0.5; lo-=pad;hi+=pad;
  const X=h=>m.l+(W-m.l-m.r)*h/H, Y=v=>m.t+(Ht-m.t-m.b)*(hi-v)/(hi-lo);
  geom={X,Y,m,W,Ht};
  const ax=el('g',{class:'axis'});
  // y grid
  const step=nice((hi-lo)/5); for(let v=Math.ceil(lo/step)*step;v<=hi;v+=step){
    el('line',{x1:m.l,x2:W-m.r,y1:Y(v),y2:Y(v),stroke:Math.abs(v)<1e-9?'#484f58':'#21262d','stroke-width':Math.abs(v)<1e-9?1.2:1},ax);
    const t=el('text',{x:m.l-8,y:Y(v)+3.5,'text-anchor':'end'},ax);t.textContent=(v>0?'+':'')+v.toFixed(step<1?1:0)+'%';}
  for(let h=0;h<=H;h++){const t=el('text',{x:X(h),y:Ht-m.b+17,'text-anchor':'middle'},ax);t.textContent=h===0?'0':String(h);}
  const xl=el('text',{x:m.l,y:Ht-4,'text-anchor':'start'},ax);xl.textContent='';
  // shade the 'later' region
  el('rect',{x:X(0.5),y:m.t,width:X(H)-X(0.5),height:Ht-m.t-m.b,fill:'rgba(255,176,0,.04)'});
  const ht=el('text',{x:X(0.5)+6,y:m.t+12,fill:'#ffb000','font-size':10.5});ht.textContent='later';
  const focus=pin||hover;
  // bands for focused sector
  const fo=all.find(o=>o.s.id===focus);
  if(fo){let d='';fo.d.forEach((p,h)=>{d+=(h?'L':'M')+X(h)+','+Y(p.hi);});for(let h=H;h>=0;h--)d+='L'+X(h)+','+Y(fo.d[h].lo);
    el('path',{d:d+'Z',fill:CC,opacity:.16});}
  // lines up to the playhead
  const ph=Math.max(0,Math.min(play,H));
  all.forEach(o=>{
    const on=!focus||o.s.id===focus; let d='';
    for(let h=0;h<=Math.floor(ph);h++)d+=(h?'L':'M')+X(h)+','+Y(o.d[h].v);
    const fr=ph-Math.floor(ph); if(fr>0&&Math.floor(ph)<H){const a=o.d[Math.floor(ph)].v,b=o.d[Math.floor(ph)+1].v;d+='L'+X(ph)+','+Y(a+(b-a)*fr);}
    const pth=el('path',{d,fill:'none',stroke:o.s.id===focus?CC:o.s.color,'stroke-width':o.s.id===focus?2.6:1.5,
      opacity:on?(focus?1:.8):.13,'stroke-linejoin':'round'});
    pth.style.cursor='pointer';
    pth.addEventListener('mouseenter',()=>{hover=o.s.id;draw();});
    pth.addEventListener('mouseleave',()=>{hover=null;draw();});
    pth.addEventListener('click',()=>{pin=pin===o.s.id?null:o.s.id;draw();});
  });
  // end labels, spaced so they never overlap
  if(ph>=H-0.001){
    const labs=all.map(o=>({o,y:Y(o.d[H].v)})).sort((a,b)=>a.y-b.y), gap=11.5;
    for(let i=1;i<labs.length;i++)if(labs[i].y-labs[i-1].y<gap)labs[i].y=labs[i-1].y+gap;
    const over=labs.length?labs[labs.length-1].y-(Ht-m.b-2):0; if(over>0)labs.forEach(l=>l.y-=over);
    for(let i=labs.length-2;i>=0;i--)if(labs[i+1].y-labs[i].y<gap)labs[i].y=labs[i+1].y-gap;
    labs.forEach(l=>{const on=!focus||l.o.s.id===focus;const yy=Y(l.o.d[H].v);
      if(Math.abs(l.y-yy)>2)el('line',{x1:X(H)+2,x2:X(H)+6,y1:yy,y2:l.y-3.5,stroke:'#484f58','stroke-width':.8,opacity:on?1:.25});
      const t=el('text',{x:X(H)+8,y:l.y,fill:l.o.s.id===focus?'#ffb000':'#8b949e','font-size':10.5,opacity:on?1:.25});t.textContent=l.o.s.id;});
  }
  // playhead
  const px=X(ph); el('line',{x1:px,x2:px,y1:m.t,y2:Ht-m.b,stroke:'#ffb000','stroke-width':1.2});
  const ph0=el('rect',{x:px-15,y:Ht-m.b+4,width:30,height:16,fill:'#ffb000',rx:1});
  const pt=el('text',{x:px,y:Ht-m.b+15.5,'text-anchor':'middle',fill:'#0d1117','font-size':10.5});pt.textContent=U[0]+Math.round(ph);
  all.forEach(o=>{if(focus&&o.s.id!==focus)return;const h=Math.round(ph);el('circle',{cx:X(h),cy:Y(o.d[h].v),r:o.s.id===focus?4:2.4,
    fill:o.s.id===focus?CC:o.s.color,stroke:'#0d1117','stroke-width':1.2});});
  document.getElementById('charthead').textContent=(view==='cum'?'Sector running total, ':'Sector move each '+U+', ')+'by '+U+'s after the commodity move';
  side(all,Math.round(ph));say(all,Math.round(ph));
}
function nice(x){const e=Math.pow(10,Math.floor(Math.log10(x)));const f=x/e;return (f<1.5?1:f<3?2:f<7?5:10)*e;}
// ---- drag the playhead
let dragging=false;
function toH(e){const b=svg.getBoundingClientRect();return Math.max(0,Math.min(H,(e.clientX-b.left-geom.m.l)/(geom.W-geom.m.l-geom.m.r)*H));}
svg.addEventListener('pointerdown',e=>{if(e.target.tagName==='path')return;dragging=true;stopPlay();play=Math.round(toH(e));draw();svg.setPointerCapture(e.pointerId);});
svg.addEventListener('pointermove',e=>{
  if(dragging){const h=Math.round(toH(e));if(h!==play){play=h;draw();}return;}
  if(!geom||play<H)return; const h=Math.round(toH(e)); const s=S.find(x=>x.id===(pin||hover));
  if(s){const d=series(s)[h];tip.innerHTML=`<b>${s.name} (${s.id})</b><br>${U} ${h}: ${fmt(d.v)}<br>95% band ${fmt(d.lo)} to ${fmt(d.hi)}`;
    const b=svg.getBoundingClientRect(),lb=document.getElementById('lab').getBoundingClientRect();
    tip.style.left=(e.clientX-lb.left+14)+'px';tip.style.top=(e.clientY-lb.top+12)+'px';tip.style.opacity=1;} else tip.style.opacity=0;});
svg.addEventListener('pointerup',()=>{dragging=false;});
svg.addEventListener('mouseleave',()=>{tip.style.opacity=0;});
// ---- ranked bars beside the chart
const rowsBox=document.getElementById('rows'); const rowEl={};
S.forEach(s=>{const r=document.createElement('div');r.className='row';
  r.innerHTML=`<span class="lb">${s.id}</span><span class="tr"><span class="z"></span><span class="ci"></span><span class="b1"></span><span class="b2"></span></span><span class="vl"></span>`;
  r.querySelector('.b1').style.background=CC;
  r.onmouseenter=()=>{hover=s.id;draw();};r.onmouseleave=()=>{hover=null;draw();};r.onclick=()=>{pin=pin===s.id?null:s.id;draw();};
  rowsBox.append(r);rowEl[s.id]=r;});
rowsBox.style.height=(S.length*28)+'px';
function side(all,h){
  document.getElementById('sidehead').textContent=(view==='cum'?'Running total after ':'Move on ')+U+' '+h;
  const cum=view==='cum';
  const vals=all.map(o=>({o,v:o.d[h].v,same:cum?o.d[0].v:(h===0?o.d[0].v:0),lo:o.d[h].lo,hi:o.d[h].hi}));
  let mx=0;vals.forEach(q=>{mx=Math.max(mx,Math.abs(q.lo),Math.abs(q.hi),Math.abs(q.v));});mx=mx||1;
  vals.sort((a,b)=>b.v-a.v);
  const focus=pin||hover;
  vals.forEach((q,i)=>{const r=rowEl[q.o.s.id];r.style.transform=`translateY(${i*28}px)`;
    const tr=r.querySelector('.tr'),w=tr.clientWidth||150,c=w/2,sc=(w/2-2)/mx;
    r.querySelector('.z').style.left=c+'px';
    const same=mode==='pure'?0:q.same, later=q.v-same;
    const b1=r.querySelector('.b1'),b2=r.querySelector('.b2');
    const s0=c,s1=c+same*sc,s2=s1+later*sc;
    b1.style.left=Math.min(s0,s1)+'px';b1.style.width=Math.abs(s1-s0)+'px';
    b2.style.left=Math.min(s1,s2)+'px';b2.style.width=Math.abs(s2-s1)+'px';
    const ci=r.querySelector('.ci');ci.style.left=(c+q.lo*sc)+'px';ci.style.width=Math.max(1,(q.hi-q.lo)*sc)+'px';
    r.querySelector('.vl').textContent=fmt(q.v);
    r.classList.toggle('dim',!!focus&&focus!==q.o.s.id);r.classList.toggle('hi',focus===q.o.s.id);
    const later_sig = h>0 && cum && mode==='pure' && (q.lo>0||q.hi<0);
    r.classList.toggle('sig',later_sig);
  });}
// ---- plain-English sentence
function say(all,h){
  const box=document.getElementById('say'); if(!all.length){box.textContent='';return;}
  const focus=pin||hover; let o=all.find(z=>z.s.id===focus);
  if(!o){o=all.slice().sort((a,b)=>Math.abs(b.d[0].v)-Math.abs(a.d[0].v))[0];}
  const s=o.s, l=L(), pct=r=>100*(Math.exp(r)-1);
  const same=pct(l*s.total[0]); let later=0; for(let k=1;k<=H;k++)later+=s.total[k]; const laterPct=pct(l*later);
  let a=s.delayed_lo*l,b=s.delayed_hi*l; if(a>b){const t=a;a=b;b=t;}
  const sig=(a>0||b<0);
  box.innerHTML=`If ${DATA.cname} moved <b>${fmt(shock,1)}</b> today, the model expects <b>${s.name} (${s.id})</b> to move <b>${fmt(same)}</b> the same ${U}, `+
   `then a further <span class="acc"><b>${fmt(laterPct)}</b></span> over the next ${H} ${U}s (95% band ${fmt(pct(a))} to ${fmt(pct(b))}). `+
   (sig?`<span class="acc">That later movement is distinguishable from zero: part of the reaction arrives late.</span>`
       :`That later movement cannot be told apart from zero, so the reaction is essentially complete on the ${U}.`)+
   `<span style="color:#8b949e;font-size:14px"> ${s.n.toLocaleString()} ${U}s, ${s.start}\u2013${s.end}, ${s.p} lag${s.p>1?'s':''}.</span>`;}
// ---- replay animation
function stopPlay(){if(playT){cancelAnimationFrame(playT);playT=null;}}
function replay(){stopPlay(); if(REDUCED){play=H;draw();return;} play=0; const t0=performance.now(), dur=2200;
  const tick=t=>{const f=Math.max(0,Math.min(1,(t-t0)/dur));play=H*(1-Math.pow(1-f,2.2));draw();if(f<1)playT=requestAnimationFrame(tick);else{play=H;draw();playT=null;}};
  playT=requestAnimationFrame(tick);}
document.getElementById('play').onclick=replay;
window.addEventListener('resize',draw);
setShock(shock); replay();
"""


def lab_component(paths, cname, ccolor, unit, H, presets, shock):
    ch = 360
    body = BODY.replace("__UNIT__", unit).replace("__CH__", str(ch))
    data = dict(sectors=paths, cname=cname, ccolor=ccolor, unit=unit, H=H, presets=presets, shock=shock)
    panel(body, SCRIPT, data, height=ch + 330)


def page_shock(stamp, meta):
    page_title("Shock lab", "Move a commodity by hand and watch every sector respond, day by day.")
    rd = _returns(stamp, "D")
    comms = [c for c in C.COMMODITIES if c in rd.columns and rd[c].notna().sum() > 300]
    a, b, c_ = st.columns([2, 2, 3])
    com = a.selectbox("Commodity", comms, format_func=lambda k: C.COMMODITIES[k]["name"], key="shock_c")
    freq = b.radio("Frequency", list(C.FREQ), format_func=lambda k: C.FREQ[k]["label"], horizontal=True, key="shock_f")
    target = c_.radio("Sector return", list(C.TARGETS), format_func=lambda k: "Raw" if k == "raw" else "Minus S&P 500",
                      horizontal=True, key="shock_t")
    unit, H = UNIT[freq], HORIZON[freq]
    with st.spinner(f"Fitting the model to {C.COMMODITIES[com]['name']} and all 11 sectors..."):
        paths = shock_paths(stamp, com, freq, target)
    if not paths:
        st.warning("Not enough overlapping data for this commodity at this frequency.")
        return
    hist = _history(stamp, com)
    presets = [
        dict(label=f"\u00b11 sd day  {hist['sd']:.1f}%", v=round(hist["sd"], 1), title="One standard deviation of its daily moves"),
        dict(label=f"1-in-20 day  {hist['q95']:.1f}%", v=round(hist["q95"], 1), title="Bigger than 95% of its daily moves"),
        dict(label=f"1-in-100 day  {hist['q99']:.1f}%", v=round(hist["q99"], 1), title="Bigger than 99% of its daily moves"),
        dict(label=f"best day {hist['up']['date']}", v=round(min(hist["up"]["v"], 30), 1), title=f"{hist['up']['v']:+.1f}%"),
        dict(label=f"worst day {hist['dn']['date']}", v=round(max(hist["dn"]["v"], -30), 1), title=f"{hist['dn']['v']:+.1f}%"),
    ]
    if freq != "D":
        st.caption(f"Presets are daily moves; at the {C.FREQ[freq]['label'].lower()} frequency the shock is one {unit}'s move.")
    lab_component(paths, C.COMMODITIES[com]["name"], COMMODITY_COLORS.get(com, "#39c5cf"), unit, H, presets, round(hist["q95"], 1))
    st.caption("Drag the slider or pick one of this commodity's real historical moves. Drag across the chart to step through the "
               f"{unit}s; hover or click a line or a row to see its 95% band. Bars split each sector's move into the same-{unit} "
               f"part and the part that arrives later (hatched). An asterisk marks a delayed response whose band excludes zero "
               "(shown with \"Delayed only\" and the running total).")
    c1, c2 = st.columns([1, 4])
    with c1:
        explain_btn("shock_lab", "How is this computed?")
    with st.expander(f"Numbers behind the chart (per +1% move in the commodity)"):
        l1 = np.log(1.01)
        rows = []
        for p in paths:
            tot = np.array(p["total"], dtype=float)
            pure = np.array(p["pure"], dtype=float)
            rows.append({"Sector": f"{p['name']} ({p['id']})", f"Same {unit}": 100 * (np.exp(l1 * tot[0]) - 1),
                         f"Later {unit}s, total": 100 * (np.exp(l1 * tot[1:].sum()) - 1),
                         "Later band low": 100 * (np.exp(l1 * p["delayed_lo"]) - 1) if p["delayed_lo"] is not None else np.nan,
                         "Later band high": 100 * (np.exp(l1 * p["delayed_hi"]) - 1) if p["delayed_hi"] is not None else np.nan,
                         "Delayed-only total": 100 * (np.exp(l1 * pure[1:].sum()) - 1),
                         "Delayed-only p-value": fmt_p(p["delayed_p"]), "Lags": p["p"], "Sample": f"{p['start']} to {p['end']}"})
        v = pd.DataFrame(rows)
        for col in v.columns[1:6]:
            v[col] = v[col].map(lambda z: f"{z:+.4f}%" if pd.notna(z) else "n/a")
        show_df(v, key="shock_tab")
        st.caption("Percent moves of the sector per +1% move in the commodity. Bands: 95%, wild bootstrap, 400 replications. "
                   "The model includes the sector's own lags and yesterday's market, dollar, VIX and rate moves.")

"""Interactive panels: the lag scrubber (Pair explorer) and the heatmap lens (Scan and findings)."""
import numpy as np
import pandas as pd

from .viz import finite, panel

# --------------------------------------------------------------------------
# Lag scrubber: drag to shift the sector against the commodity and watch the correlation
# --------------------------------------------------------------------------
SCRUB_BODY = """
<div id="sc" class="frame">
  <div id="head">
    <div><div class="cap">Lag scrubber</div><div id="lead"></div></div>
    <div id="big"><div class="cap" id="bigcap">correlation</div><div id="corr" class="mono"></div><div id="sub" class="cap"></div></div>
  </div>
  <svg id="pr"></svg>
  <svg id="ccf"></svg>
  <div id="dialrow"><span class="cap">sector earlier</span><svg id="dial"></svg><span class="cap">sector later</span></div>
  <svg id="ov"></svg>
  <div class="tip" id="tip"></div>
</div>
<style>
#sc{position:relative;padding:12px 16px 10px;user-select:none}
#head{display:flex;justify-content:space-between;align-items:flex-end;gap:20px}
#lead{font-family:var(--mono);font-size:13px;margin-top:4px;max-width:680px;line-height:1.55;color:#c9d1d9}
#lead b{font-weight:500;color:#e6edf3}
#big{text-align:right}
#corr{font-size:42px;font-weight:500;line-height:1;letter-spacing:-.02em;transition:color .2s}
#pr{width:100%;height:210px;display:block;margin-top:6px;cursor:ew-resize}
#ccf{width:100%;height:64px;display:block}
#dialrow{display:flex;align-items:center;gap:10px}
#dial{flex:1;height:34px;cursor:pointer;touch-action:none}
#ov{width:100%;height:34px;display:block;margin-top:2px;cursor:grab}
</style>
"""

SCRUB_JS = r"""
const NS='http://www.w3.org/2000/svg';
const x=DATA.x, y=DATA.y, dates=DATA.dates, N=x.length, K=DATA.K, U=DATA.unit, CC=DATA.ccolor;
let k=0, win=Math.min(DATA.win,N-2*K-2), start=Math.max(K,N-win-K-1), hoverK=null;
// correlation of x[t] with y[t+k] (positive k: sector later, i.e. commodity first), pairwise complete
function corrAt(kk){let sx=0,sy=0,sxx=0,syy=0,sxy=0,n=0;
  for(let t=Math.max(0,-kk);t<N-Math.max(0,kk);t++){const a=x[t],b=y[t+kk];if(a==null||b==null)continue;n++;sx+=a;sy+=b;sxx+=a*a;syy+=b*b;sxy+=a*b;}
  const c=(sxy-sx*sy/n)/Math.sqrt((sxx-sx*sx/n)*(syy-sy*sy/n));return {c,n};}
const CCF=[];for(let kk=-K;kk<=K;kk++)CCF.push(corrAt(kk));
const band=1.96/Math.sqrt(CCF[K].n);
function el(t,a,p){const e=document.createElementNS(NS,t);for(const q in a)e.setAttribute(q,a[q]);p.append(e);return e;}
function clear(s){while(s.firstChild)s.firstChild.remove();}
const pr=document.getElementById('pr'),cc=document.getElementById('ccf'),dial=document.getElementById('dial'),ov=document.getElementById('ov');
function idx(a,s,e,shift){const out=[];let v=100;for(let t=s;t<e;t++){const r=a[t+shift];if(r!=null)v*=Math.exp(r);out.push(v);}return out;}
function drawPrices(){
  clear(pr);const W=pr.clientWidth,H=pr.clientHeight,m={l:44,r:12,t:10,b:20};
  const e=start+win, px=idx(x,start,e,0), py=idx(y,start,e,k);
  let lo=Math.min(...px,...py),hi=Math.max(...px,...py);const pad=(hi-lo)*.08;lo-=pad;hi+=pad;
  const X=i=>m.l+(W-m.l-m.r)*i/(win-1),Y=v=>m.t+(H-m.t-m.b)*(hi-v)/(hi-lo);
  for(let g=0;g<5;g++){const v=lo+(hi-lo)*g/4;el('line',{x1:m.l,x2:W-m.r,y1:Y(v),y2:Y(v),stroke:'#21262d'},pr);
    const t=el('text',{x:m.l-6,y:Y(v)+3.5,'text-anchor':'end','font-size':10,fill:'#8b949e'},pr);t.textContent=v.toFixed(0);}
  const path=a=>a.map((v,i)=>(i?'L':'M')+X(i).toFixed(1)+','+Y(v).toFixed(1)).join('');
  el('path',{d:path(px),fill:'none',stroke:CC,'stroke-width':2},pr);
  el('path',{d:path(py),fill:'none',stroke:'#e6edf3','stroke-width':1.6,'stroke-dasharray':k?'5 3':'none'},pr);
  const d0=dates[start],d1=dates[e-1];
  const t1=el('text',{x:m.l,y:H-4,'font-size':10,fill:'#8b949e'},pr);t1.textContent=d0;
  const t2=el('text',{x:W-m.r,y:H-4,'font-size':10,fill:'#8b949e','text-anchor':'end'},pr);t2.textContent=d1+'   \u2190 drag to move through time \u2192';
  const lg=el('text',{x:m.l+8,y:m.t+12,'font-size':10.5,fill:CC},pr);lg.textContent='\u2014 '+DATA.xname;
  const lg2=el('text',{x:m.l+8,y:m.t+26,'font-size':10.5,fill:'#e6edf3'},pr);
  lg2.textContent=(k?'- - ':'\u2014 ')+DATA.yname+(k?` shifted ${Math.abs(k)} ${U}${Math.abs(k)>1?'s':''} ${k>0?'back (its later move lined up)':'forward (its earlier move lined up)'}`:'');}
function drawCCF(){
  clear(cc);const W=cc.clientWidth,H=cc.clientHeight,m={l:44,r:12,t:6,b:6};
  const bw=(W-m.l-m.r)/(2*K+1), mx=Math.max(...CCF.map(o=>Math.abs(o.c)));
  const zoom=Math.max(band*2.5,Math.max(...CCF.filter((_,i)=>i!==K).map(o=>Math.abs(o.c)))*1.3);
  const sc=v=>Math.max(-1,Math.min(1,v/zoom));
  const mid=(H)/2;
  el('line',{x1:m.l,x2:W-m.r,y1:mid,y2:mid,stroke:'#484f58'},cc);
  [band,-band].forEach(b=>el('line',{x1:m.l,x2:W-m.r,y1:mid-sc(b)*(mid-m.t),y2:mid-sc(b)*(mid-m.t),stroke:'#6e7681','stroke-dasharray':'2 3'},cc));
  CCF.forEach((o,i)=>{const kk=i-K,h=sc(o.c)*(mid-m.t),cur=kk===k;
    const r=el('rect',{x:m.l+i*bw+bw*.18,width:bw*.64,y:h>0?mid-h:mid,height:Math.max(1,Math.abs(h)),
      fill:cur?'#ffb000':(kk===0?'#6e7681':(Math.abs(o.c)>band?CC:'#30363d'))},cc);
    if(kk===0&&Math.abs(o.c)>zoom){const t=el('text',{x:m.l+i*bw+bw+3,y:m.t+8,'text-anchor':'start','font-size':9,fill:'#8b949e'},cc);t.textContent='\u2191 '+o.c.toFixed(2);}
    r.style.cursor='pointer';r.addEventListener('click',()=>setK(kk));
    r.addEventListener('mouseenter',ev=>{hoverK=kk;showTip(ev,kk);});r.addEventListener('mouseleave',()=>{hoverK=null;tip.style.opacity=0;});});}
const tip=document.getElementById('tip');
function showTip(ev,kk){const o=CCF[kk+K];tip.innerHTML=`lag ${kk>0?'+':''}${kk}: r = ${o.c.toFixed(4)}<br>${Math.abs(o.c)>band?'outside':'inside'} the 95% band (\u00b1${band.toFixed(3)})`;
  const b=document.getElementById('sc').getBoundingClientRect();tip.style.left=(ev.clientX-b.left+12)+'px';tip.style.top=(ev.clientY-b.top-40)+'px';tip.style.opacity=1;}
function drawDial(){
  clear(dial);const W=dial.clientWidth,H=dial.clientHeight,m=10;const X=kk=>m+(W-2*m)*(kk+K)/(2*K);
  el('line',{x1:m,x2:W-m,y1:H/2,y2:H/2,stroke:'#e6edf3'},dial);
  for(let kk=-K;kk<=K;kk++){const big=kk%5===0;el('line',{x1:X(kk),x2:X(kk),y1:H/2-(big?7:4),y2:H/2+(big?7:4),stroke:'#e6edf3','stroke-width':big?1.2:.8},dial);
    if(big){const t=el('text',{x:X(kk),y:H-1,'text-anchor':'middle','font-size':9,fill:'#8b949e'},dial);t.textContent=(kk>0?'+':'')+kk;}}
  const g=el('g',{},dial);el('rect',{x:X(k)-14,y:H/2-10,width:28,height:20,fill:'#ffb000',rx:2},g);
  const t=el('text',{x:X(k),y:H/2+4,'text-anchor':'middle','font-size':11,fill:'#0d1117','font-weight':500},g);t.textContent=(k>0?'+':'')+k;}
function drawOv(){
  clear(ov);const W=ov.clientWidth,H=ov.clientHeight,m={l:44,r:12};
  let v=100,vals=[];const step=Math.max(1,Math.floor(N/600));for(let t=0;t<N;t++){if(x[t]!=null)v*=Math.exp(x[t]);if(t%step===0)vals.push([t,v]);}
  const lv=vals.map(p=>Math.log(p[1]));const lo=Math.min(...lv),hi=Math.max(...lv);
  const X=t=>m.l+(W-m.l-m.r)*t/(N-1),Y=q=>3+(H-6)*(hi-q)/(hi-lo||1);
  el('path',{d:vals.map((p,i)=>(i?'L':'M')+X(p[0]).toFixed(1)+','+Y(Math.log(p[1])).toFixed(1)).join(''),fill:'none',stroke:'#6e7681','stroke-width':1},ov);
  el('rect',{x:X(start),y:0,width:Math.max(3,X(start+win)-X(start)),height:H,fill:'rgba(255,176,0,.12)',stroke:'#ffb000','stroke-width':1},ov);
  const t=el('text',{x:4,y:H/2+3,'font-size':9,fill:'#8b949e'},ov);t.textContent=DATA.first;}
function lead(){
  const o=CCF[k+K];document.getElementById('corr').textContent=(o.c>=0?'+':'\u2212')+Math.abs(o.c).toFixed(3);
  document.getElementById('corr').style.color=k===0?'#e6edf3':(Math.abs(o.c)>band?'#ffb000':'#6e7681');
  document.getElementById('bigcap').textContent=k===0?`same-${U} correlation`:`correlation at lag ${k>0?'+':''}${k}`;
  document.getElementById('sub').textContent=`${o.n.toLocaleString()} ${U}s \u00b7 band \u00b1${band.toFixed(3)}`;
  const r0=CCF[K].c;let txt;
  if(k===0)txt=`Same ${U}: the two move together with correlation <b>${r0.toFixed(2)}</b>. Drag the red dial to line the ${DATA.yname} move up with the ${DATA.xname} move from earlier ${U}s.`;
  else{const share=Math.round(100*o.c*o.c/(r0*r0+1e-12));
    txt=k>0?`Comparing ${DATA.xname} with the sector's move <b>${k} ${U}${k>1?'s':''} later</b>: correlation <b>${o.c.toFixed(3)}</b>, `+(Math.abs(o.c)>band?`outside the 95% band, but `:`inside the 95% band, and `)+`only about ${share}% as much shared movement as on the same ${U}.`
      :`Comparing with the sector's move <b>${-k} ${U}${-k>1?'s':''} earlier</b> (the sector first): correlation <b>${o.c.toFixed(3)}</b>`+(Math.abs(o.c)>band?', outside the band. Later closing times can produce this.':', inside the band.');}
  document.getElementById('lead').innerHTML=txt;}
function all(){drawPrices();drawCCF();drawDial();drawOv();lead();}
function setK(kk){k=Math.max(-K,Math.min(K,kk));all();}
// dial dragging
let dd=false;const dialK=e=>{const b=dial.getBoundingClientRect();return Math.round((e.clientX-b.left-10)/(b.width-20)*2*K-K);};
dial.addEventListener('pointerdown',e=>{dd=true;dial.setPointerCapture(e.pointerId);setK(dialK(e));});
dial.addEventListener('pointermove',e=>{if(dd){const q=dialK(e);if(q!==k)setK(q);}});
dial.addEventListener('pointerup',()=>dd=false);
// drag the price chart to pan through time; wheel pans too
let pd=null;pr.addEventListener('pointerdown',e=>{pd={x:e.clientX,s:start};pr.setPointerCapture(e.pointerId);});
pr.addEventListener('pointermove',e=>{if(!pd)return;const W=pr.clientWidth-56;const ds=Math.round(-(e.clientX-pd.x)/W*win);
  const ns=Math.max(K,Math.min(N-win-K-1,pd.s+ds));if(ns!==start){start=ns;drawPrices();drawOv();}});
pr.addEventListener('pointerup',()=>pd=null);
pr.addEventListener('wheel',e=>{if(Math.abs(e.deltaX)<Math.abs(e.deltaY))return;e.preventDefault();start=Math.max(K,Math.min(N-win-K-1,start+Math.round(e.deltaX/4)));drawPrices();drawOv();},{passive:false});
// click/drag the overview to jump
let od=false;const ovJump=e=>{const b=ov.getBoundingClientRect();const t=Math.round((e.clientX-b.left-44)/(b.width-56)*(N-1)-win/2);start=Math.max(K,Math.min(N-win-K-1,t));drawPrices();drawOv();};
ov.addEventListener('pointerdown',e=>{od=true;ov.setPointerCapture(e.pointerId);ovJump(e);});
ov.addEventListener('pointermove',e=>{if(od)ovJump(e);});ov.addEventListener('pointerup',()=>od=false);
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')setK(k+1);if(e.key==='ArrowLeft')setK(k-1);});
window.addEventListener('resize',all);
all();
"""


def lag_scrubber(x: pd.Series, y: pd.Series, xname: str, yname: str, unit: str, ccolor: str, K: int = 10, win: int = 90):
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1)
    df = df.loc[df.first_valid_index():]
    fmt = "%d %b %Y" if unit == "day" else "%b %Y"
    data = dict(x=[finite(v, 6) for v in df["x"]], y=[finite(v, 6) for v in df["y"]],
                dates=[d.strftime(fmt) for d in df.index], K=int(K), win=int(win), unit=unit,
                xname=xname, yname=yname, ccolor=ccolor, first=f"{df.index[0]:%Y}")
    panel(SCRUB_BODY, SCRUB_JS, data, height=470)


# --------------------------------------------------------------------------
# Heatmap lens: hover any cell for a magnified card with that pair's lead-lag profile
# --------------------------------------------------------------------------
LENS_BODY = """
<div id="hl" class="frame">
  <div id="gridwrap"><svg id="grid"></svg></div>
  <div id="lens"><div id="lt"></div><svg id="spark"></svg><div id="lv"></div></div>
  <div id="legend"></div>
</div>
<style>
#hl{position:relative;padding:12px 14px 10px}
#grid{width:100%;display:block}
#grid .cell{transition:transform .12s ease-out}
#lens{position:absolute;pointer-events:none;width:270px;background:#0d1117;border:1px solid var(--accent);border-radius:4px;
  box-shadow:0 10px 30px rgba(0,0,0,.55);padding:10px 12px 9px;opacity:0;transition:opacity .12s;z-index:6}
#lt{font-family:var(--serif);font-size:16px;line-height:1.2;font-weight:500}
#lt .v{font-family:var(--mono);font-size:11px;margin-left:6px;padding:1px 6px;border:1px solid;border-radius:3px}
#spark{width:100%;height:92px;display:block;margin:6px 0 4px}
#lv{font-family:var(--mono);font-size:11px;line-height:1.55;color:var(--ink)}
#lv span{color:var(--muted)}
#legend{display:flex;gap:16px;align-items:center;font-family:var(--mono);font-size:10.5px;color:var(--muted);margin-top:6px;flex-wrap:wrap}
#legend .ramp{width:160px;height:9px}
</style>
"""

LENS_JS = r"""
const NS='http://www.w3.org/2000/svg', svg=document.getElementById('grid'), lens=document.getElementById('lens');
const R=DATA.rows, Cn=DATA.cols, cells=DATA.cells, K=DATA.K, U=DATA.unit;
const VC={Strong:['#56d364','rgba(63,185,80,.15)'],Moderate:['#5fe3ec','rgba(57,197,207,.12)'],Fragile:['#ffc94d','rgba(255,176,0,.12)']};
function el(t,a,p){const e=document.createElementNS(NS,t);for(const q in a)e.setAttribute(q,a[q]);(p||svg).append(e);return e;}
function lerp(a,b,t){return a+(b-a)*t;}
function hex(h){return [1,3,5].map(i=>parseInt(h.slice(i,i+2),16));}
function ramp(stops,t){t=Math.max(0,Math.min(1,t));for(let i=1;i<stops.length;i++)if(t<=stops[i][0]){const a=stops[i-1],b=stops[i],u=(t-a[0])/(b[0]-a[0]||1);
  const A=hex(a[1]),B=hex(b[1]);return `rgb(${A.map((v,j)=>Math.round(lerp(v,B[j],u))).join(',')})`;}return stops[stops.length-1][1];}
const lim=DATA.lim, mid=DATA.zmid;
function color(v){if(v==null)return '#161b22';return mid===null?ramp(DATA.scale,v/lim):ramp(DATA.scale,0.5+0.5*v/lim);}
let W,cw,ch,m={l:96,t:22,r:4,b:4},geo=[];
function draw(){
  while(svg.firstChild)svg.firstChild.remove();
  W=svg.clientWidth;cw=(W-m.l-m.r)/Cn.length;ch=Math.min(42,cw*0.78);svg.setAttribute('height',m.t+ch*R.length+m.b);
  Cn.forEach((c,j)=>{const t=el('text',{x:m.l+cw*(j+.5),y:14,'text-anchor':'middle','font-size':11,fill:'#e6edf3'});t.textContent=c;});
  R.forEach((r,i)=>{const t=el('text',{x:m.l-8,y:m.t+ch*(i+.5)+4,'text-anchor':'end','font-size':11,fill:'#e6edf3'});t.textContent=r.label;
    el('rect',{x:m.l-6,y:m.t+ch*i+ch*.3,width:3,height:ch*.4,fill:r.color});});
  geo=[];
  cells.forEach(c=>{const x0=m.l+cw*c.j,y0=m.t+ch*c.i;
    const g=el('g',{class:'cell'});g.style.transformOrigin=`${x0+cw/2}px ${y0+ch/2}px`;
    el('rect',{x:x0+1,y:y0+1,width:cw-2,height:ch-2,fill:color(c.z)},g);
    if(c.mark){el('circle',{cx:x0+cw-8,cy:y0+8,r:3.2,fill:c.mark==='Strong'?'#e6edf3':'none',stroke:'#e6edf3','stroke-width':1.2},g);}
    const dark=c.z!=null&&Math.abs(mid===null?c.z/lim:c.z/lim)>0.62;
    const t=el('text',{x:x0+cw/2,y:y0+ch/2+4,'text-anchor':'middle','font-size':10.5,fill:dark?'#0d1117':'#e6edf3'},g);t.textContent=c.z==null?'':c.txt;
    geo.push({c,g,cx:x0+cw/2,cy:y0+ch/2});});}
function spark(c){const s=document.getElementById('spark');while(s.firstChild)s.firstChild.remove();
  const w=s.clientWidth,h=s.clientHeight,ccf=c.ccf;if(!ccf){return;}
  const bw=w/(2*K+1),others=ccf.filter((_,i)=>i!==K).map(Math.abs),zoom=Math.max(c.band*2.4,Math.max(...others)*1.25),md=h/2-6;
  const sc=v=>Math.max(-1,Math.min(1,v/zoom))*(md-2);
  el('line',{x1:0,x2:w,y1:md,y2:md,stroke:'#484f58'},s);
  [c.band,-c.band].forEach(b=>el('line',{x1:0,x2:w,y1:md-sc(b),y2:md-sc(b),stroke:'#6e7681','stroke-dasharray':'2 3'},s));
  ccf.forEach((v,i)=>{const kk=i-K,hh=sc(v);el('rect',{x:i*bw+bw*.15,width:bw*.7,y:hh>0?md-hh:md,height:Math.max(1,Math.abs(hh)),
    fill:kk===0?'#6e7681':(kk===c.lag&&kk>0?'#ffb000':(Math.abs(v)>c.band?(kk>0?DATA.ccol[c.i]:'#9aa4b1'):'#30363d'))},s);});
  if(Math.abs(ccf[K])>zoom){const t=el('text',{x:K*bw+bw+3,y:9,'text-anchor':'start','font-size':9,fill:'#8b949e'},s);t.textContent='\u2191'+ccf[K].toFixed(2);}
  [[-K,'sector first'],[0,'0'],[K,'commodity first']].forEach(([kk,l])=>{const t=el('text',{x:kk===-K?2:kk===K?w-2:(K+.5)*bw,y:h-1,
    'text-anchor':kk===-K?'start':kk===K?'end':'middle','font-size':9,fill:'#8b949e'},s);t.textContent=l;});}
let cur=null;
svg.addEventListener('mousemove',e=>{
  const b=svg.getBoundingClientRect(),mx=e.clientX-b.left,my=e.clientY-b.top;
  // fisheye: cells swell as the cursor approaches
  let best=null,bd=1e9;
  geo.forEach(q=>{const d=Math.hypot(q.cx-mx,(q.cy-my)*1.2);const s=1+0.16*Math.max(0,1-d/(cw*1.6));q.g.style.transform=`scale(${s.toFixed(3)})`;
    if(d<bd){bd=d;best=q;}});
  const inside=mx>m.l&&my>m.t&&mx<W-m.r&&my<m.t+ch*R.length;
  if(!inside){lens.style.opacity=0;cur=null;return;}
  geo.forEach(q=>{if(q===best){svg.append(q.g);}});
  if(best&&best.c!==cur){cur=best.c;const c=cur;
    const v=c.verdict&&VC[c.verdict]?`<span class="v" style="color:${VC[c.verdict][0]};background:${VC[c.verdict][1]};border-color:${VC[c.verdict][0]}">${c.verdict}</span>`:'';
    document.getElementById('lt').innerHTML=`${R[c.i].label} \u2192 ${Cn[c.j]}${v}`;
    document.getElementById('lv').innerHTML=c.z==null?'too little overlapping data':
      `<span>${DATA.metric}</span> ${c.txt}<br><span>same-${U} corr</span> ${c.corr0==null?'n/a':c.corr0.toFixed(3)}<br>`+
      `<span>Granger q</span> ${c.q==null?'n/a':c.q<0.001?'<0.001':c.q.toFixed(3)}  <span>lag</span> ${c.lag==null?'n/a':c.lag}<br>`+
      `<span>link</span> ${c.hyp}`;
    spark(c);}
  const hb=document.getElementById('hl').getBoundingClientRect();
  let lx=e.clientX-hb.left+18,ly=e.clientY-hb.top+18;if(lx>hb.width-285)lx-=305;if(ly>hb.height-200)ly-=215;
  lens.style.left=lx+'px';lens.style.top=ly+'px';lens.style.opacity=1;});
svg.addEventListener('mouseleave',()=>{lens.style.opacity=0;cur=null;geo.forEach(q=>q.g.style.transform='scale(1)');});
// legend
const lgd=document.getElementById('legend');
const stops=DATA.scale.map(s=>`${s[1]} ${100*s[0]}%`).join(',');
lgd.innerHTML=`<span>${DATA.metric}</span><span>${mid===null?'0':(-lim).toFixed(1)}</span><span class="ramp" style="background:linear-gradient(90deg,${stops})"></span><span>${lim.toFixed(1)}</span>`+
  `<span>\u25cf strong \u00a0\u25cb moderate or fragile</span><span>hover any cell for its lead-lag profile</span>`;
window.addEventListener('resize',draw);
draw();
"""


def heat_lens(rows, cols, cells, metric, scale, zmid, lim, unit, K, ccol):
    data = dict(rows=rows, cols=cols, cells=cells, metric=metric, scale=scale, zmid=zmid, lim=float(lim or 1), unit=unit, K=K, ccol=ccol)
    h = 22 + 42 * len(rows) + 70
    panel(LENS_BODY, LENS_JS, data, height=h)

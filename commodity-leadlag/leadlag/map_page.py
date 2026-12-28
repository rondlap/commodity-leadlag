"""Relationship map: commodities and sectors drawn as a living network.

Three views of the same link strengths (leadlag/mapdata.py):
    Floating map   force-directed network that drifts gently; bubble size = total strength,
                   line width = link strength; for lead measures, dots travel from leader to
                   follower. Can play through time (rolling windows).
    Flow diagram   leaders on the left, followers on the right, band width = strength.
    Bubble grid    every pair as a bubble sized by strength, animated through time.
"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from . import config as C
from . import data as D
from . import mapdata as MD
from .ui import COMMODITY_COLORS, MUTED, SECTOR_INK, explain_btn, fmt_p, page_title, show_df, show_fig, style

SECTOR_COLOR = SECTOR_INK
UNITS = {"D": "day", "W": "week", "M": "month"}


@st.cache_data(show_spinner=False)
def c_summary(stamp):
    return D.read_table("model_summary", C.DB_PATH) if D.has_table("model_summary", C.DB_PATH) else pd.DataFrame()


@st.cache_data(show_spinner="Measuring links in every window...")
def c_rolling(stamp, target, freq, years):
    return MD.rolling_links(D.load_returns(C.DB_PATH), target, freq, years)


def _label(sid):
    if sid in C.SECTORS:
        return f"{C.SECTORS[sid]['name']} ({sid})"
    return C.COMMODITIES[sid]["name"] if sid in C.COMMODITIES else sid


def _short(sid):
    return sid if sid in C.SECTORS else C.COMMODITIES[sid]["name"].replace(" crude oil", "").replace("RBOB ", "")


def _color(sid):
    return COMMODITY_COLORS.get(sid, SECTOR_COLOR)


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _nodes():
    out = []
    for c, m in C.COMMODITIES.items():
        out.append(dict(id=c, label=_short(c), full=_label(c), kind="commodity", group=m["group"], color=_color(c)))
    for s, m in C.SECTORS.items():
        out.append(dict(id=s, label=s, full=_label(s), kind="sector", group="Sector", color=SECTOR_COLOR))
    return out


def _links_payload(links: pd.DataFrame, top: int):
    """All links (for node sizes) plus the ids of the `top` strongest (drawn)."""
    links = links.sort_values("strength", ascending=False)
    shown = set(links.head(top).index)
    return [dict(s=r.source, t=r.target, w=float(r.strength), show=int(i in shown and r.strength > 0),
                 sig=int(getattr(r, "sig", 0)), lag=int(getattr(r, "lag", 0) or 0), info=str(getattr(r, "detail", "")))
            for i, r in links.iterrows()]


# --------------------------------------------------------------------------
# Floating map (self-contained HTML + JS, no external libraries)
# --------------------------------------------------------------------------
MAP_HTML = r"""
<div id="wrap">
  <div id="bar">
    <div id="title"></div>
    <div id="ctl">
      <button id="play" title="Play through time">▶</button>
      <input id="slider" type="range" min="0" max="0" value="0" step="1">
      <span id="frame"></span>
    </div>
  </div>
  <svg id="map"></svg>
  <div id="tip"></div>
  <div id="legend"></div>
  <div id="hint">hover a market &middot; drag to pin</div>
</div>
<style>
  @font-face{font-family:'JetBrains Mono';src:url('/app/static/fonts/jetbrains-mono-latin-400-normal.woff2') format('woff2');font-weight:400}
  @font-face{font-family:'JetBrains Mono';src:url('/app/static/fonts/jetbrains-mono-latin-500-normal.woff2') format('woff2');font-weight:500}
  :root { --ink:#e6edf3; --muted:#8b949e; --grid:#30363d; --paper:#0d1117; --card:#161b22; --accent:#ffb000; }
  html, body { margin:0; background:transparent; font-family:'JetBrains Mono', system-ui, sans-serif; color:var(--ink); }
  #wrap { position:relative; width:100%; height:__H__px; background-color:#010409;
          background-image:radial-gradient(rgba(230,237,243,.07) 1px, transparent 1px); background-size:24px 24px;
          border:1px solid var(--grid); border-radius:4px; overflow:hidden; }
  #bar { position:absolute; top:0; left:0; right:0; display:flex; justify-content:space-between; align-items:center; padding:10px 14px; z-index:2; pointer-events:none; }
  #title { font-family:'JetBrains Mono', monospace; font-size:11px; color:var(--muted); pointer-events:auto; }
  #ctl { display:flex; align-items:center; gap:8px; pointer-events:auto; background:var(--card); border:1px solid var(--grid); border-radius:2px; padding:4px 10px; }
  #ctl.hidden { display:none; }
  #play { border:1px solid var(--accent); background:var(--accent); color:#0d1117; width:26px; height:24px; border-radius:2px; cursor:pointer; font-size:10px; }
  #slider { width:220px; accent-color:var(--accent); }
  #frame { font-family:'JetBrains Mono', monospace; font-size:12px; font-weight:500; min-width:92px; }
  svg { width:100%; height:100%; display:block; cursor:grab; }
  .lbl { font-family:'JetBrains Mono', monospace; font-size:11px; font-weight:500; fill:var(--ink); pointer-events:none; paint-order:stroke; stroke:rgba(13,17,23,.95); stroke-width:3.5px; }
  #tip { position:absolute; pointer-events:none; background:var(--card); border:1px solid var(--grid); border-left:3px solid var(--accent); border-radius:2px; padding:8px 11px; font-size:12px;
         font-family:'JetBrains Mono', monospace; box-shadow:0 6px 18px rgba(0,0,0,.5); opacity:0; transition:opacity .12s; max-width:270px; z-index:3; line-height:1.5; }
  #tip b { font-family:'JetBrains Mono', sans-serif; font-size:12.5px; font-weight:500; }
  #legend { position:absolute; bottom:10px; left:14px; font-family:'JetBrains Mono', monospace; font-size:10.5px; color:var(--muted); display:flex; gap:14px; flex-wrap:wrap; pointer-events:none; }
  #legend i { display:inline-block; width:9px; height:9px; margin-right:5px; vertical-align:-1px; }
  #hint { position:absolute; right:14px; bottom:10px; font-family:'JetBrains Mono', monospace; font-size:11px; color:var(--muted); pointer-events:none; }
</style>
<script>
(function(){
const DATA = __DATA__;
const svg = document.getElementById('map'), NS = 'http://www.w3.org/2000/svg';
const tip = document.getElementById('tip'), wrap = document.getElementById('wrap');
const slider = document.getElementById('slider'), frameLbl = document.getElementById('frame'), playBtn = document.getElementById('play');
document.getElementById('title').textContent = DATA.title;
let W = wrap.clientWidth, H = wrap.clientHeight;
const directed = DATA.directed;

// legend
const groups = [['Crude','#39c5cf'],['Gas','#4ea8ff'],['Copper','#f0883e'],['Gold','#e3b341'],['Grains','#56d364'],['Sector ETF','#9aa4b1']];
document.getElementById('legend').innerHTML = groups.map(g => `<span><i style="background:${g[1]}"></i>${g[0]}</span>`).join('') +
  `<span>Bubble size: total link strength · line width: link strength${directed ? ' · dots travel from leader to follower' : ''}</span>`;

// nodes
const nodes = DATA.nodes.map((n, i) => {
  const left = n.kind === 'commodity';
  const k = left ? i : i - DATA.nodes.filter(m => m.kind === 'commodity').length;
  const cnt = DATA.nodes.filter(m => m.kind === n.kind).length;
  const ang = Math.PI * (0.15 + 0.7 * k / Math.max(cnt - 1, 1));
  return Object.assign({}, n, {
    x: W / 2 + (left ? -1 : 1) * W * 0.28 * Math.sin(ang), y: H / 2 - H * 0.36 * Math.cos(ang), vx: 0, vy: 0,
    r: 14, rt: 14, ph: Math.random() * 6.28, sp: 0.5 + Math.random() * 0.7, fixed: false });
});
const byId = Object.fromEntries(nodes.map(n => [n.id, n]));

const gLinks = document.createElementNS(NS, 'g'), gDots = document.createElementNS(NS, 'g'), gNodes = document.createElementNS(NS, 'g');
svg.append(gLinks, gDots, gNodes);
const linkEls = {};   // key -> {line, w (current), wt (target), shown, data}
function key(l) { return l.s + '>' + l.t; }

nodes.forEach(n => {
  const g = document.createElementNS(NS, 'g');
  const halo = document.createElementNS(NS, 'circle');
  halo.setAttribute('fill', n.color); halo.setAttribute('opacity', 0.14);
  const c = document.createElementNS(NS, 'circle');
  c.setAttribute('fill', n.color); c.setAttribute('stroke', '#0d1117'); c.setAttribute('stroke-width', 2);
  c.setAttribute('opacity', 0.92); c.style.cursor = 'pointer';
  if (n.kind === 'sector') { c.setAttribute('fill-opacity', 0.9); c.setAttribute('rx', 3); }
  const t = document.createElementNS(NS, 'text');
  t.setAttribute('class', 'lbl'); t.setAttribute('text-anchor', 'middle'); t.textContent = n.label;
  g.append(halo, c, t); gNodes.append(g);
  n.el = { g, halo, c, t };
  c.addEventListener('mouseenter', e => { hover = n; showTip(n, e); });
  c.addEventListener('mousemove', e => showTip(n, e));
  c.addEventListener('mouseleave', () => { hover = null; tip.style.opacity = 0; });
  c.addEventListener('pointerdown', e => { drag = n; n.fixed = true; svg.setPointerCapture(e.pointerId); e.stopPropagation(); });
  c.addEventListener('dblclick', () => { n.fixed = false; });
});
let drag = null, hover = null, mx = -999, my = -999;
svg.addEventListener('mousemove', e => { const b = svg.getBoundingClientRect(); mx = e.clientX - b.left; my = e.clientY - b.top; });
svg.addEventListener('mouseleave', () => { mx = my = -999; });
svg.addEventListener('pointermove', e => { if (!drag) return; const b = svg.getBoundingClientRect(); drag.x = e.clientX - b.left; drag.y = e.clientY - b.top; drag.vx = drag.vy = 0; });
svg.addEventListener('pointerup', () => { drag = null; });

// frames
const frames = DATA.frames;          // [{label, links:[{s,t,w,show,sig,lag,info}]}]
// Scale on a high percentile, not the maximum, so one extreme window (2020) does not flatten every other year.
let fi = 0;
const ws = [], ns = [];
frames.forEach(f => {
  const tot = {};
  f.links.forEach(l => { if (l.show) ws.push(l.w); tot[l.s] = (tot[l.s] || 0) + l.w; tot[l.t] = (tot[l.t] || 0) + l.w; });
  f.tot = tot; Object.values(tot).forEach(v => ns.push(v));
});
function pct(a, q) { if (!a.length) return 1e-9; const b = a.slice().sort((x, y) => x - y); return Math.max(b[Math.min(b.length - 1, Math.floor(q * (b.length - 1)))], 1e-9); }
const maxW = frames.length > 1 ? pct(ws, 0.95) : pct(ws, 1), maxN = frames.length > 1 ? pct(ns, 0.97) : pct(ns, 1);
slider.max = frames.length - 1;
if (frames.length < 2) document.getElementById('ctl').classList.add('hidden');

function applyFrame(i) {
  fi = i; slider.value = i; frameLbl.textContent = frames[i].label;
  const f = frames[i];
  Object.values(linkEls).forEach(o => { o.wt = 0; });
  f.links.forEach(l => {
    const k = key(l);
    if (!linkEls[k]) {
      const line = document.createElementNS(NS, 'line');
      line.setAttribute('stroke', byId[directed ? l.s : (byId[l.s].kind === 'commodity' ? l.s : l.t)].color);
      line.setAttribute('stroke-linecap', 'round');
      gLinks.append(line);
      linkEls[k] = { line, w: 0, wt: 0, data: l, dots: [] };
    }
    const o = linkEls[k]; o.data = l; o.wt = l.show ? Math.min(l.w / maxW, 1.15) : 0;
  });
  nodes.forEach(n => { n.rt = 11 + 30 * Math.sqrt(Math.min((f.tot[n.id] || 0) / maxN, 1.2)); });
}

// dots travelling along directed links
function syncDots(o) {
  const want = directed && o.w > 0.04 ? Math.max(1, Math.round(1 + 3 * o.w)) : 0;
  while (o.dots.length < want) { const d = document.createElementNS(NS, 'circle'); d.setAttribute('fill', o.line.getAttribute('stroke')); gDots.append(d); o.dots.push({ el: d, p: Math.random() }); }
  while (o.dots.length > want) { o.dots.pop().el.remove(); }
}

function showTip(n, e) {
  const f = frames[fi];
  const out = f.links.filter(l => l.s === n.id && l.w > 0).sort((a, b) => b.w - a.w);
  const inn = f.links.filter(l => l.t === n.id && l.w > 0).sort((a, b) => b.w - a.w);
  const name = id => byId[id].label;
  const top = (arr, other) => arr.slice(0, 4).map(l => `${name(l[other])} <span style="color:#8b949e">${l.w.toFixed(4)}</span>`).join('<br>');
  let html = `<b>${n.full}</b><br><span style="color:#8b949e">total strength ${(f.tot[n.id] || 0).toFixed(4)}</span>`;
  if (directed) {
    if (out.length) html += `<br><br><b>Leads</b><br>${top(out, 't')}`;
    if (inn.length) html += `<br><br><b>Follows</b><br>${top(inn, 's')}`;
  } else {
    const all = out.map(l => ({ o: l.t, w: l.w })).concat(inn.map(l => ({ o: l.s, w: l.w }))).sort((a, b) => b.w - a.w);
    if (all.length) html += '<br><br><b>Strongest links</b><br>' + all.slice(0, 5).map(a => `${name(a.o)} <span style="color:#8b949e">${a.w.toFixed(4)}</span>`).join('<br>');
  }
  tip.innerHTML = html;
  const b = wrap.getBoundingClientRect();
  let x = e.clientX - b.left + 14, y = e.clientY - b.top + 14;
  if (x > W - 270) x -= 290; if (y > H - 170) y -= 180;
  tip.style.left = x + 'px'; tip.style.top = y + 'px'; tip.style.opacity = 1;
}

// simulation
let t = 0;
function step() {
  W = wrap.clientWidth; H = wrap.clientHeight; t += 0.016;
  const lk = Object.values(linkEls);
  lk.forEach(o => { o.w += (o.wt - o.w) * 0.06; });
  nodes.forEach(n => { n.r += (n.rt - n.r) * 0.08; });
  // repulsion + collision
  for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
    const a = nodes[i], b = nodes[j]; let dx = b.x - a.x, dy = b.y - a.y; let d2 = dx * dx + dy * dy + 0.01, d = Math.sqrt(d2);
    let f = 2400 / d2; const min = a.r + b.r + 14; if (d < min) f += (min - d) * 0.18;
    dx /= d; dy /= d; a.vx -= f * dx; a.vy -= f * dy; b.vx += f * dx; b.vy += f * dy;
  }
  // springs along drawn links: stronger links pull closer
  lk.forEach(o => {
    if (o.w < 0.02) return; const a = byId[o.data.s], b = byId[o.data.t];
    let dx = b.x - a.x, dy = b.y - a.y, d = Math.sqrt(dx * dx + dy * dy) + 0.01;
    const L = 250 - 150 * o.w, f = (d - L) * 0.004 * (0.3 + o.w);
    dx /= d; dy /= d; a.vx += f * dx; a.vy += f * dy; b.vx -= f * dx; b.vy -= f * dy;
  });
  nodes.forEach(n => {
    const side = n.kind === 'commodity' ? 0.34 : 0.66;
    n.vx += (W * side - n.x) * 0.0016; n.vy += (H * 0.5 - n.y) * 0.0012;
    n.vx += Math.sin(t * n.sp + n.ph) * 0.05; n.vy += Math.cos(t * n.sp * 0.8 + n.ph) * 0.05;   // floating drift
    if (n === drag || n.fixed) { n.vx = n.vy = 0; } else { n.vx *= 0.86; n.vy *= 0.86; n.x += n.vx; n.y += n.vy; }
    n.x = Math.max(n.r + 6, Math.min(W - n.r - 6, n.x)); n.y = Math.max(n.r + 46, Math.min(H - n.r - 30, n.y));
  });
  // draw
  const focus = hover ? hover.id : null;
  lk.forEach(o => {
    const a = byId[o.data.s], b = byId[o.data.t];
    o.line.setAttribute('x1', a.x); o.line.setAttribute('y1', a.y); o.line.setAttribute('x2', b.x); o.line.setAttribute('y2', b.y);
    const on = !focus || o.data.s === focus || o.data.t === focus;
    const hot = focus && on && o.w >= 0.01;
    o.line.setAttribute('stroke-width', ((0.6 + 13 * o.w) * (hot ? 1.25 : 1)).toFixed(2));
    o.line.setAttribute('opacity', o.w < 0.01 ? 0 : (hot ? 0.78 : on ? (0.22 + 0.5 * o.w) : 0.05).toFixed(3));
    if (hot && directed) { o.line.setAttribute('stroke-dasharray', '10 7'); o.line.setAttribute('stroke-dashoffset', (-t * 60).toFixed(1)); }
    else { o.line.removeAttribute('stroke-dasharray'); }
    syncDots(o);
    o.dots.forEach(d => {
      d.p = (d.p + (focus && on ? 0.012 : 0.004) + 0.004 * o.w) % 1;
      d.el.setAttribute('cx', a.x + (b.x - a.x) * d.p); d.el.setAttribute('cy', a.y + (b.y - a.y) * d.p);
      d.el.setAttribute('r', (1.6 + 2.2 * o.w).toFixed(2)); d.el.setAttribute('opacity', on ? 0.85 : 0.08);
    });
  });
  nodes.forEach(n => {
    const on = !focus || n.id === focus || frames[fi].links.some(l => l.show && l.w > 0 && ((l.s === focus && l.t === n.id) || (l.t === focus && l.s === n.id)));
    const near = Math.max(0, 1 - Math.hypot(n.x - mx, n.y - my) / 140);
    n.el.c.setAttribute('cx', n.x); n.el.c.setAttribute('cy', n.y); n.el.c.setAttribute('r', (n.r * (1 + 0.18 * near)).toFixed(2));
    n.el.halo.setAttribute('cx', n.x); n.el.halo.setAttribute('cy', n.y); n.el.halo.setAttribute('r', (n.r * (1.35 + 0.08 * Math.sin(t * 2 + n.ph) + 0.35 * near)).toFixed(2));
    n.el.t.setAttribute('x', n.x); n.el.t.setAttribute('y', n.y + n.r + 13);
    n.el.g.setAttribute('opacity', on ? 1 : 0.18);
    n.el.c.setAttribute('stroke', n.fixed ? '#ffb000' : '#0d1117');
  });
  requestAnimationFrame(step);
}

// playback
let timer = null;
function stop() { clearInterval(timer); timer = null; playBtn.textContent = '▶'; }
playBtn.onclick = () => {
  if (timer) return stop();
  if (fi >= frames.length - 1) applyFrame(0);
  playBtn.textContent = '❚❚';
  timer = setInterval(() => { if (fi >= frames.length - 1) return stop(); applyFrame(fi + 1); }, DATA.speed);
};
slider.oninput = () => { stop(); applyFrame(+slider.value); };
applyFrame(DATA.start || 0);
requestAnimationFrame(step);
})();
</script>
"""


def floating_map(frames, title, directed, height=640, start=0, speed=1400, key=None):
    payload = dict(nodes=_nodes(), frames=frames, title=title, directed=bool(directed), start=start, speed=speed)
    html = MAP_HTML.replace("__DATA__", json.dumps(payload)).replace("__H__", str(height - 8))
    components.html(html, height=height)


# --------------------------------------------------------------------------
# Flow diagram and bubble grid
# --------------------------------------------------------------------------
def flow_diagram(links: pd.DataFrame, top: int, measure: str, unit: str):
    links = links[links["strength"] > 0].sort_values("strength", ascending=False).head(top)
    if not len(links):
        st.info("No links above chance level to draw.")
        return
    left = [c for c in list(C.COMMODITIES) + list(C.SECTORS) if c in set(links["source"])]
    right = [c for c in list(C.SECTORS) + list(C.COMMODITIES) if c in set(links["target"])]
    ids = [f"L:{s}" for s in left] + [f"R:{s}" for s in right]
    pos = {k: i for i, k in enumerate(ids)}
    lw = links.groupby("source")["strength"].sum()
    rw = links.groupby("target")["strength"].sum()

    def ys(seq, wts):
        tot = float(sum(wts[s] for s in seq))
        out, acc = [], 0.0
        for s in seq:
            h = wts[s] / tot
            out.append(0.02 + 0.96 * (acc + h / 2))
            acc += h
        return out

    xs = [0.001] * len(left) + [0.999] * len(right)
    yv = ys(left, lw) + ys(right, rw)
    labels = [f"{_short(s)}" for s in left] + [f"{_short(s)}" for s in right]
    colors = [_color(s) for s in left] + [_color(s) for s in right]
    color_of_link = [_color(r.commodity) for r in links.itertuples()]
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=labels, color=colors, pad=14, thickness=16, line=dict(color="rgba(0,0,0,0)", width=0), x=xs, y=yv,
                  customdata=[_label(s) for s in left] + [_label(s) for s in right],
                  hovertemplate="%{customdata}<br>total strength %{value:.4f}<extra></extra>"),
        link=dict(source=[pos[f"L:{s}"] for s in links["source"]], target=[pos[f"R:{s}"] for s in links["target"]],
                  value=links["strength"].to_numpy(), color=[_rgba(c, 0.42) for c in color_of_link],
                  customdata=np.column_stack([links["source"].map(_label), links["target"].map(_label), links["detail"],
                                              links["lag"].astype(int)]),
                  hovertemplate="%{customdata[0]} → %{customdata[1]}<br>strength %{value:.4f}<br>%{customdata[2]}"
                                + (f"<br>most likely lag: %{{customdata[3]}} {unit}(s)" if measure != "same" else "") + "<extra></extra>"),
    ))
    lt, rt = ("Commodities", "Sectors") if measure != "follow" else ("Sectors (leaders)", "Commodities (followers)")
    if measure == "lead":
        lt, rt = "Commodities (leaders)", "Sectors (followers)"
    fig.add_annotation(x=0, y=1.06, xref="paper", yref="paper", text=f"<b>{lt}</b>", showarrow=False, xanchor="left", font=dict(color=MUTED))
    fig.add_annotation(x=1, y=1.06, xref="paper", yref="paper", text=f"<b>{rt}</b>", showarrow=False, xanchor="right", font=dict(color=MUTED))
    fig = style(fig, max(520, 26 * max(len(left), len(right)) + 120), legend=False)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    show_fig(fig, f"flow_{measure}")


def bubble_grid(roll: pd.DataFrame, measure: str, unit: str):
    comms = [c for c in C.COMMODITIES if c in set(roll["commodity"])]
    secs = [s for s in C.SECTORS if s in set(roll["sector"])]
    years = sorted(roll["year"].unique())
    vmax = float(roll[measure].quantile(0.995)) or 1.0
    ymap = {c: i for i, c in enumerate(comms[::-1])}
    xmap = {s: i for i, s in enumerate(secs)}

    def trace(yr):
        d = roll[roll["year"] == yr]
        v = d[measure].clip(upper=vmax).to_numpy()
        return go.Scatter(x=d["sector"].map(xmap), y=d["commodity"].map(ymap), mode="markers",
                          marker=dict(size=4 + 46 * np.sqrt(v / vmax), color=[_color(c) for c in d["commodity"]], opacity=0.75,
                                      line=dict(color="#0d1117", width=1)),
                          customdata=np.column_stack([d["commodity"].map(_label), d["sector"], d[measure]]),
                          hovertemplate="%{customdata[0]} – %{customdata[1]}<br>strength %{customdata[2]:.4f}<extra></extra>")

    first = years[-1]
    fig = go.Figure(trace(first), frames=[go.Frame(data=[trace(y)], name=str(y)) for y in years])
    steps = [dict(method="animate", label=str(y), args=[[str(y)], dict(mode="immediate", frame=dict(duration=600, redraw=True),
                                                                        transition=dict(duration=500))]) for y in years]
    fig.update_layout(
        updatemenus=[dict(type="buttons", showactive=False, x=0, y=-0.10, pad=dict(t=30), xanchor="left", yanchor="top", direction="left",
                          buttons=[dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=900, redraw=True), fromcurrent=True,
                                                                                            transition=dict(duration=600))]),
                                   dict(label="❚❚", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0))])])],
        sliders=[dict(active=len(years) - 1, steps=steps, x=0.16, len=0.84, y=-0.06, pad=dict(t=30),
                      currentvalue=dict(prefix="Window ending ", xanchor="right", font=dict(size=13)))])
    fig.update_xaxes(tickvals=list(range(len(secs))), ticktext=secs, range=[-0.6, len(secs) - 0.4], showgrid=False)
    fig.update_yaxes(tickvals=list(range(len(comms))), ticktext=[_short(c) for c in comms[::-1]], range=[-0.6, len(comms) - 0.4], showgrid=False)
    fig = style(fig, 620, legend=False)
    fig.update_xaxes(zeroline=False)
    fig.update_yaxes(zeroline=False)
    fig.update_layout(margin=dict(l=10, r=10, t=16, b=120))
    show_fig(fig, f"bubble_{measure}")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def page_map(stamp, meta):
    page_title("Relationship map", "Every commodity and sector as one network. Hover a market to see which way its links run.")
    st.write("Commodities and sector ETFs drawn as one network. The bigger a bubble, the more strongly that market is tied to the others; "
             "the thicker a line, the stronger that one link. Switch between same-period co-movement and the two directions of lead.")
    explain_btn("map_strength", "How is strength measured?")
    ms = c_summary(stamp)
    if not len(ms):
        st.warning("The lead-lag model has not been fitted to all pairs yet. Run `python -m leadlag.build --model`.")
        return
    a, b, c_, d_ = st.columns([3, 2, 2, 2])
    measure = a.radio("Link", list(MD.MEASURES), format_func=MD.MEASURES.get, horizontal=True, key="map_measure")
    freq = b.radio("Frequency", list(C.FREQ), format_func=lambda k: C.FREQ[k]["label"], horizontal=True, key="map_freq")
    target = c_.radio("Sector return", list(C.TARGETS), format_func=lambda k: "Raw" if k == "raw" else "Minus S&P 500", horizontal=True, key="map_target")
    top = d_.slider("Links drawn", 10, 110, 30 if measure == "same" else 25, step=5, key="map_top")
    unit = UNITS[freq]
    links = MD.full_sample_links(ms, freq, target, measure)
    directed = measure != "same"
    tabs = st.tabs(["Floating map", "Flow diagram", "Bubble grid", "Table"])

    with tabs[0]:
        mode = st.radio("Show", ["Whole sample", "Through time"], horizontal=True, key="map_mode",
                        help="Through time re-measures every link in rolling windows and plays them as an animation.")
        if mode == "Whole sample":
            frames = [dict(label=f"{C.FREQ[freq]['label']}, all years", links=_links_payload(links, top))]
            floating_map(frames, f"{MD.MEASURES[measure]} · {C.FREQ[freq]['label'].lower()} returns · whole sample", directed)
        else:
            years = {"D": 3, "W": 5, "M": 10}[freq]
            roll = c_rolling(stamp, target, freq, years)
            ylist = sorted(roll["year"].unique())
            frames = []
            for y in ylist:
                r = roll[roll["year"] == y]
                lk = pd.DataFrame(dict(source=r["commodity"] if measure != "follow" else r["sector"],
                                       target=r["sector"] if measure != "follow" else r["commodity"],
                                       strength=r[measure].to_numpy(), sig=0, lag=0, detail=""))
                frames.append(dict(label=f"{y - years + 1}–{y}", links=_links_payload(lk.reset_index(drop=True), top)))
            floating_map(frames, f"{MD.MEASURES[measure]} · rolling {years}-year windows of {C.FREQ[freq]['label'].lower()} returns",
                         directed, start=len(frames) - 1)
            st.caption(f"Each frame re-measures every link on {years} years of {C.FREQ[freq]['label'].lower()} returns (own lag plus "
                       f"{C.FREQ[freq]['reg_lags']} lags, no controls), so frames are noisier than the whole-sample model. Press ▶ to play. "
                       "The 2020-21 windows include the April 2020 oil crash, when WTI briefly traded below zero.")
        st.caption("Drag a bubble to pin it (double-click to release). Hover for its strongest links. "
                   + ("Lead strengths are shown above chance level: an unrelated pair scores zero." if directed else ""))

    with tabs[1]:
        st.caption("Leaders on the left, followers on the right; band width is link strength. Drag a block to rearrange.")
        flow_diagram(links, top, measure, unit)

    with tabs[2]:
        years = {"D": 3, "W": 5, "M": 10}[freq]
        roll = c_rolling(stamp, target, freq, years)
        st.caption(f"Every commodity-sector pair, bubble area proportional to strength, in rolling {years}-year windows. Press ▶ Play or drag the slider.")
        bubble_grid(roll, measure, unit)

    with tabs[3]:
        t = links.sort_values("strength", ascending=False)
        nodes = MD.node_table(links).sort_values("total", ascending=False)
        cA, cB = st.columns([3, 2])
        with cA:
            st.markdown("**Links**")
            show_df(pd.DataFrame({"From": t["source"].map(_label), "To": t["target"].map(_label), "Strength": t["strength"].round(5),
                                  "Significant": np.where(t["sig"] == 1, "Yes", ""), "Detail": t["detail"]}), key="map_links", height=420)
        with cB:
            st.markdown("**Markets ranked by total strength**")
            show_df(pd.DataFrame({"Market": nodes.index.map(_label), "Total": nodes["total"].round(5), "Sent": nodes["sent"].round(5),
                                  "Received": nodes["received"].round(5)}), key="map_nodes", height=420)

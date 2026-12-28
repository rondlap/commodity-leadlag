"""Shared interface pieces: chart styling, number formatting, click-to-explain."""
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .glossary import G, explain

# ---------------------------------------------------------------------------
# Identity: dark trading terminal. Near-black panels, bright data colours, monospace text.
# ---------------------------------------------------------------------------
PAPER, PAPER2, INK, MUTED, RULE, GRID = "#0d1117", "#161b22", "#e6edf3", "#8b949e", "#30363d", "#21262d"
ACCENT = "#ffb000"          # amber: leads, lags and the current selection
UP, DOWN = "#3fb950", "#f85149"
# Categorical order (checked for colour-vision deficiency in this order, on the dark background)
BLUE, ORANGE, AQUA, YELLOW = "#39c5cf", "#ffb000", "#3fb950", "#db61a2"   # names kept for older code
FLAME = "#4ea8ff"
RED, GRAY = DOWN, "#6e7681"
SERIES = [BLUE, ORANGE, YELLOW, AQUA]
DIVERGING = [[0.0, "#f85149"], [0.25, "#8f3a38"], [0.5, "#21262d"], [0.75, "#1f6f77"], [1.0, "#39c5cf"]]
SEQUENTIAL = [[0.0, "#161b22"], [0.3, "#14474d"], [0.6, "#23878f"], [1.0, "#5fe3ec"]]

COMMODITY_COLORS = {
    "WTI": "#39c5cf", "BRENT": "#86e1e7", "GASOLINE": "#ff9e57", "NATGAS": "#4ea8ff",
    "COPPER": "#f0883e", "GOLD": "#e3b341", "SILVER": "#b1bac4",
    "CORN": "#d8d35a", "WHEAT": "#c6a86b", "SOYBEANS": "#56d364",
}
SECTOR_COLORS = {
    "XLE": "#c9d1d9", "XLB": "#b1bac4", "XLI": "#a3acb7", "XLU": "#98a3b0", "XLF": "#8b96a3", "XLK": "#d6dde4",
    "XLV": "#7d8792", "XLY": "#9ea7b1", "XLP": "#8a939c", "XLRE": "#737d88", "XLC": "#aeb6bf",
}
SECTOR_INK = "#9aa4b1"

FONT_FACES = """
@font-face{font-family:'JetBrains Mono';src:url('/app/static/fonts/jetbrains-mono-latin-400-normal.woff2') format('woff2');font-weight:400;font-display:swap}
@font-face{font-family:'JetBrains Mono';src:url('/app/static/fonts/jetbrains-mono-latin-500-normal.woff2') format('woff2');font-weight:500;font-display:swap}
@font-face{font-family:'Space Grotesk';src:url('/app/static/fonts/space-grotesk-latin-400-normal.woff2') format('woff2');font-weight:400;font-display:swap}
@font-face{font-family:'Space Grotesk';src:url('/app/static/fonts/space-grotesk-latin-500-normal.woff2') format('woff2');font-weight:500;font-display:swap}
"""
SERIF = "'Space Grotesk', system-ui, sans-serif"      # headings (name kept for older code)
SANS = "'JetBrains Mono', ui-monospace, Menlo, monospace"
MONO = "'JetBrains Mono', ui-monospace, Menlo, monospace"

CSS = "<style>" + FONT_FACES + """
:root{--paper:#0d1117;--paper2:#161b22;--panel:#161b22;--ink:#e6edf3;--muted:#8b949e;--rule:#30363d;--grid:#21262d;--accent:#ffb000;
      --up:#3fb950;--down:#f85149;--cyan:#39c5cf;--head:'Space Grotesk',system-ui,sans-serif;--mono:'JetBrains Mono',ui-monospace,monospace;}
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button, select {font-family:var(--mono);}
p, li {font-size:.93rem; line-height:1.65;}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {background-color:var(--paper);}
[data-testid="stHeader"] {background:rgba(13,17,23,.85);}
[data-testid="stDecoration"] {display:none;}
.block-container {padding-top:3.2rem; max-width:1280px;}
h1, h2, h3, h4, [data-testid="stHeading"] * {font-family:var(--head) !important; color:var(--ink); letter-spacing:-0.01em;}
h1 {font-weight:500 !important; font-size:2.3rem !important; line-height:1.1 !important;}
h2 {font-weight:500 !important; font-size:1.5rem !important;}
h3 {font-weight:500 !important; font-size:1.18rem !important; border-top:1px solid var(--rule); padding-top:.9rem !important; margin-top:.6rem;}
code, pre, .mono {font-family:var(--mono) !important;}
hr {border-color:var(--rule) !important;}
a {color:var(--cyan);}
.kicker {color:var(--muted); font-size:.95rem; margin:-.25rem 0 1.1rem 0;}

[data-testid="stSidebar"] {background:#010409; border-right:1px solid var(--rule);}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {border:none; padding-top:0 !important;}
.brand {font-family:var(--head); font-size:1.3rem; line-height:1.15; color:var(--ink); margin:.2rem 0 .1rem;}
.brand-sub {font-size:.75rem; color:var(--muted); margin-bottom:1rem;}
.brand-sub i {display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--up); margin-right:6px; vertical-align:0;}
.st-key-navbox [role="radiogroup"] {gap:0 !important;}
.st-key-navbox [role="radiogroup"] label {padding:6px 8px; width:100%; margin:0; border-left:2px solid transparent;}
.st-key-navbox [role="radiogroup"] label > div:first-child:not(:has([data-testid="stMarkdownContainer"])),
.st-key-navbox [role="radiogroup"] label > div > div:first-child:not([data-testid]) {display:none;}
.st-key-navbox [role="radiogroup"] label p {font-size:.84rem; color:var(--muted);}
.st-key-navbox [role="radiogroup"] label:hover {background:var(--panel);}
.st-key-navbox [role="radiogroup"] label:hover p {color:var(--ink);}
.st-key-navbox [role="radiogroup"] label:has(input:checked) {border-left-color:var(--accent); background:var(--panel);}
.st-key-navbox [role="radiogroup"] label:has(input:checked) p {color:var(--ink);}

[data-testid="stMetric"] {background:var(--panel); border:1px solid var(--rule); border-radius:4px; padding:.6rem .8rem .5rem;}
[data-testid="stMetricValue"] {font-family:var(--mono) !important; font-size:1.2rem; font-weight:500; color:var(--ink);}
[data-testid="stMetricLabel"] p {font-size:.74rem !important; color:var(--muted);}
[data-testid="stMetricDelta"] {font-family:var(--mono);}

[data-baseweb="tab-list"] {gap:1.2rem; border-bottom:1px solid var(--rule);}
[data-baseweb="tab"] p {font-size:.82rem;}
[data-baseweb="tab-highlight"] {background:var(--accent) !important; height:2px;}

.stButton button, .stDownloadButton button {border-radius:4px; border:1px solid var(--rule); background:var(--panel); color:var(--ink); font-family:var(--mono); font-size:.8rem;}
.stButton button:hover, .stDownloadButton button:hover {border-color:var(--accent); color:var(--accent);}
.stButton button[kind="primary"] {background:var(--accent); color:#0d1117; border-color:var(--accent);}
[data-baseweb="select"] > div, [data-baseweb="input"] > div {border-radius:4px; background:var(--panel);}
[data-testid="stExpander"] details {border:1px solid var(--rule); border-radius:4px; background:var(--panel);}
[data-testid="stExpander"] summary p {font-size:.82rem;}

div[data-testid="stPopover"] button {padding:1px 8px; min-height:1.5rem; border:1px solid var(--rule); background:transparent; border-radius:4px; box-shadow:none;}
div[data-testid="stPopover"] button p {font-size:.76rem; color:var(--cyan);}
div[data-testid="stPopover"] button:hover {border-color:var(--cyan);}
div[data-testid="stPopoverBody"] {background:var(--panel); border:1px solid var(--rule); border-radius:4px;}
div[data-testid="stPopoverBody"] p {font-size:.88rem;}

.pill {display:inline-block; padding:1px 8px; border-radius:3px; font-size:.74rem; margin-right:6px; border:1px solid;}
.pill-strong {background:rgba(63,185,80,.15); color:#56d364; border-color:rgba(63,185,80,.5);}
.pill-moderate {background:rgba(57,197,207,.12); color:#5fe3ec; border-color:rgba(57,197,207,.45);}
.pill-fragile {background:rgba(255,176,0,.12); color:#ffc94d; border-color:rgba(255,176,0,.45);}
.pill-none {background:rgba(139,148,158,.1); color:#8b949e; border-color:#30363d;}
.note {color:var(--muted); font-size:.9rem;}
.banner {background:rgba(255,176,0,.1); border:1px solid rgba(255,176,0,.45); padding:10px 14px; border-radius:4px; margin-bottom:12px; color:#ffd27a;}
[data-testid="stCaptionContainer"], .stCaption {color:var(--muted) !important;}
[data-testid="stAlert"] {border-radius:4px;}

.ticker {overflow:hidden; white-space:nowrap; border:1px solid var(--rule); border-radius:4px; background:#010409;
         font-size:.76rem; color:var(--ink); margin:0 0 1.4rem; padding:6px 0; position:relative;
         mask-image:linear-gradient(90deg,transparent,#000 3%,#000 97%,transparent);}
.ticker .track {display:inline-block; animation:tick 90s linear infinite;}
.ticker:hover .track {animation-play-state:paused;}
.ticker .it {margin-right:2rem;}
.ticker .sw {display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:6px; vertical-align:0;}
.ticker .up {color:var(--up);} .ticker .dn {color:var(--down);}
.ticker .lab {color:var(--muted); margin-right:2rem; padding-left:1rem;}
@keyframes tick {from{transform:translateX(0)} to{transform:translateX(-50%)}}
@media (prefers-reduced-motion: reduce) {.ticker .track{animation:none}}
</style>
"""


def page_title(title, kicker=None):
    st.title(title)
    if kicker:
        st.markdown(f'<div class="kicker">{kicker}</div>', unsafe_allow_html=True)


def ticker_html(rows, date_label):
    """rows: list of (id, colour, daily return)."""
    items = []
    for sid, col, r in rows:
        if r is None or (isinstance(r, float) and math.isnan(r)):
            continue
        cls, arrow = ("up", "\u25b2") if r >= 0 else ("dn", "\u25bc")
        items.append(f'<span class="it"><span class="sw" style="background:{col}"></span>{sid} '
                     f'<span class="{cls}">{arrow} {100 * r:+.2f}%</span></span>')
    body = f'<span class="lab">Last session {date_label}</span>' + "".join(items)
    return f'<div class="ticker" aria-label="Latest daily returns"><span class="track">{body}{body}</span></div>'


def _register_template():
    import plotly.io as pio
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=SANS, size=12.5, color=MUTED), colorway=SERIES,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(family=SERIF, size=17, color=INK), x=0, xanchor="left"),
        hoverlabel=dict(bgcolor=PAPER2, bordercolor=RULE, font=dict(family=MONO, size=12, color=INK)),
        xaxis=dict(gridcolor=GRID, zerolinecolor=RULE, linecolor=RULE, ticks="outside", tickcolor=RULE,
                   tickfont=dict(family=MONO, size=11), title=dict(font=dict(family=SANS, size=12))),
        yaxis=dict(gridcolor=GRID, zerolinecolor="#484f58", zerolinewidth=1.2, linecolor=GRID,
                   tickfont=dict(family=MONO, size=11), title=dict(font=dict(family=SANS, size=12))),
        legend=dict(font=dict(color=INK, size=12)), bargap=0.3,
        colorscale=dict(diverging=DIVERGING, sequential=SEQUENTIAL),
    )
    t.data.bar = [go.Bar(marker=dict(line=dict(width=0)))]
    t.data.scatter = [go.Scatter(line=dict(width=2))]
    pio.templates["leadlag"] = t
    pio.templates.default = "plotly_dark+leadlag"


_register_template()


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def fmt_pct(v, d=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{100 * v:.{d}f}%"


def fmt_num(v, d=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.{d}f}"


def chance_words(p):
    """A p-value as a plain frequency."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "an unknown share"
    if p < 0.001:
        return "less than 1 time in 1,000"
    if p < 0.01:
        return f"about 1 time in {int(round(1 / p, -1)) or 100}"
    return f"about {100 * p:.0f} times in 100"


def style(fig, height=380, title=None, xtitle=None, ytitle=None, legend=True):
    fig.update_layout(
        height=height, title=dict(text=title, font=dict(family=SERIF, size=17, color=INK), x=0, xanchor="left") if title else None,
        margin=dict(l=10, r=10, t=48 if title else 16, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, size=12.5, color=MUTED),
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=INK)),
        hoverlabel=dict(bgcolor=PAPER2, bordercolor=RULE, font=dict(family=MONO, size=12, color=INK)), bargap=0.3,
    )
    fig.update_xaxes(title=xtitle, gridcolor=GRID, zerolinecolor=RULE, linecolor=RULE, ticks="outside", tickcolor=RULE,
                     tickfont=dict(family=MONO, size=11))
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zerolinecolor="#484f58", zerolinewidth=1.2, linecolor=GRID,
                     tickfont=dict(family=MONO, size=11))
    return fig


def show_fig(fig, key):
    cfg = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
    try:
        st.plotly_chart(fig, width="stretch", key=key, config=cfg)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, key=key, config=cfg)


def show_df(df, key=None, height=None, **kw):
    args = dict(hide_index=True, **kw)
    if height:
        args["height"] = height
    try:
        st.dataframe(df, width="stretch", key=key, **args)
    except Exception:
        st.dataframe(df, use_container_width=True, **args)


def explain_body(key, **ctx):
    e = explain(key, **ctx)
    st.markdown(f"**{e['title']}**")
    st.write(e["plain"])
    if e.get("formula"):
        st.latex(e["formula"])
    if e.get("read"):
        st.markdown(f"**How to read it:** {e['read']}")
    if e.get("caution"):
        st.markdown(f"**Watch out:** {e['caution']}")


def explain_btn(key, label="What is this?", **ctx):
    """A small button that opens the plain-English explanation for one statistic."""
    if hasattr(st, "popover"):
        with st.popover(label):
            explain_body(key, **ctx)
    else:
        with st.expander(label):
            explain_body(key, **ctx)


def stat(col, label, value, key, delta=None, **ctx):
    """A headline number with its explanation attached."""
    with col:
        st.metric(label, value, delta=delta, delta_color="off")
        explain_btn(key, value=value, **ctx)


def pill(verdict):
    cls = {"Strong": "pill-strong", "Moderate": "pill-moderate", "Fragile": "pill-fragile"}.get(verdict, "pill-none")
    return f'<span class="pill {cls}">{verdict}</span>'


def bar_ci(x, y, se, color, name, hover):
    return go.Bar(x=x, y=y, name=name, marker=dict(color=color, line=dict(width=0)),
                  error_y=dict(type="data", array=1.96 * np.asarray(se), color=MUTED, thickness=1.2, width=3),
                  hovertemplate=hover)

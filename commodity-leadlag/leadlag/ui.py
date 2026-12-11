"""Shared interface pieces: chart styling, number formatting, click-to-explain."""
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .glossary import G, explain

# Palette (validated for colour-vision deficiency in this order)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
RED, GRAY, INK, MUTED, GRID = "#e34948", "#8a8983", "#0b0b0b", "#52514e", "#e7e6e1"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
DIVERGING = [[0.0, "#c93636"], [0.25, "#ec9a94"], [0.5, "#f0efec"], [0.75, "#86b6ef"], [1.0, "#1c5cab"]]
SEQUENTIAL = [[0.0, "#f0efec"], [0.3, "#b7d3f6"], [0.6, "#5598e7"], [1.0, "#104281"]]

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
[data-testid="stMetricLabel"] {color: #52514e;}
div[data-testid="stPopover"] button {padding: 0.1rem 0.55rem; min-height: 1.7rem; font-size: 0.78rem; color: #2a78d6; border-color: #cde2fb;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.8rem; font-weight:600; margin-right:6px;}
.pill-strong {background:#dff3e9; color:#0b5d3f;} .pill-moderate {background:#e3eefc; color:#184f95;}
.pill-fragile {background:#fdf0d5; color:#7a5200;} .pill-none {background:#eeede9; color:#52514e;}
.note {color:#52514e; font-size:0.9rem;}
.banner {background:#fdf0d5; border:1px solid #eda100; padding:10px 14px; border-radius:8px; margin-bottom:12px; color:#3d2a00;}
</style>
"""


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
        height=height, title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left") if title else None,
        margin=dict(l=10, r=10, t=48 if title else 16, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=12.5, color=MUTED),
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=INK)),
        hoverlabel=dict(bgcolor="white", font_size=12.5), bargap=0.25,
    )
    fig.update_xaxes(title=xtitle, gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, ticks="outside", tickcolor=GRID)
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zerolinecolor="#b9b8b2", zerolinewidth=1.2, linecolor=GRID)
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

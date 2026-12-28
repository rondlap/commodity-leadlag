"""Shared base for the platform's custom interactive panels (self-contained HTML + JS, no libraries).

Every panel is an iframe rendered with streamlit.components.v1.html. They share the platform
identity: dark terminal panels, JetBrains Mono for text and numbers, Space Grotesk for headings.
Fonts are served by Streamlit's static folder (server.enableStaticServing = true).
"""
import json

import streamlit.components.v1 as components

BASE_CSS = """
<style>
@font-face{font-family:'JetBrains Mono';src:url('/app/static/fonts/jetbrains-mono-latin-400-normal.woff2') format('woff2');font-weight:400}
@font-face{font-family:'JetBrains Mono';src:url('/app/static/fonts/jetbrains-mono-latin-500-normal.woff2') format('woff2');font-weight:500}
@font-face{font-family:'Space Grotesk';src:url('/app/static/fonts/space-grotesk-latin-400-normal.woff2') format('woff2');font-weight:400}
@font-face{font-family:'Space Grotesk';src:url('/app/static/fonts/space-grotesk-latin-500-normal.woff2') format('woff2');font-weight:500}
:root{--paper:#0d1117;--card:#161b22;--ink:#e6edf3;--muted:#8b949e;--faint:#6e7681;--rule:#30363d;--grid:#21262d;--accent:#ffb000;
      --serif:'Space Grotesk',system-ui,sans-serif;--sans:'JetBrains Mono',system-ui,sans-serif;--mono:'JetBrains Mono',ui-monospace,monospace;}
*{box-sizing:border-box}
html,body{margin:0;background:transparent;color:var(--ink);font-family:var(--sans);-webkit-font-smoothing:antialiased}
.mono{font-family:var(--mono)}
.cap{font-family:var(--mono);font-size:11px;color:var(--muted)}
.frame{border:1px solid var(--rule);border-radius:4px;background-color:var(--card)}
button.tg{font-family:var(--mono);font-size:11px;border:1px solid var(--rule);
  background:var(--paper);color:var(--muted);padding:5px 9px;border-radius:4px;cursor:pointer}
button.tg.on{border-color:var(--accent);background:rgba(255,176,0,.14);color:var(--accent)}
button.tg:hover{border-color:var(--accent);color:var(--ink)} button.tg.on:hover{color:var(--accent)}
input[type=range]{accent-color:var(--accent)}
.tip{position:absolute;pointer-events:none;background:var(--card);border:1px solid var(--rule);border-left:3px solid var(--accent);
  border-radius:4px;padding:7px 10px;font-family:var(--mono);font-size:11.5px;line-height:1.5;box-shadow:0 6px 18px rgba(0,0,0,.5);
  opacity:0;transition:opacity .12s;z-index:5;white-space:nowrap}
svg text{font-family:var(--mono)}
</style>
"""

REDUCED = "const REDUCED = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;"


def panel(body_html: str, script: str, data, height: int, scrolling: bool = False):
    """Render a panel: body markup, a script that reads the global DATA, and its data payload."""
    doc = (BASE_CSS + body_html + "<script>" + REDUCED + "const DATA = " + json.dumps(data, allow_nan=False, default=_clean)
           + ";\n" + script + "</script>")
    components.html(doc, height=height, scrolling=scrolling)


def _clean(o):
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return [None if (v != v) else float(v) for v in o.tolist()]
        if isinstance(o, (np.floating,)):
            return None if o != o else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
    except Exception:
        pass
    raise TypeError(type(o))


def finite(v, nd=6):
    """JSON-safe rounded float (None for NaN/inf)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return round(f, nd)

"""CSS and inline SVG illustrations for the Streamlit UI (no external fonts or images,
so the app works offline and makes no third-party requests)."""

CSS = """
<style>
:root {
  --mb-ink: #1f1a4d; --mb-muted: #6b6890; --mb-primary: #6d4aff; --mb-primary-2: #9b7bff;
  --mb-lilac: #efeaff; --mb-card: #ffffff; --mb-border: #e7e2fb; --mb-ok: #22c55e;
}
html, body, [class*="css"], .stApp { font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 85% -10%, #e9e1ff 0%, transparent 60%),
    radial-gradient(700px 500px at 0% 100%, #f1ecff 0%, transparent 60%),
    #faf9ff;
  color: var(--mb-ink);
}
header[data-testid="stHeader"] { background: transparent; }
/* hide Streamlit's menu and deploy button, but NOT the toolbar itself: it holds the
   "open sidebar" button, without which a collapsed sidebar can't be reopened */
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button {
  background: #2a1d5c !important; color: #fff !important; border-radius: 10px !important;
  box-shadow: 0 4px 14px rgba(42,29,92,.25); }
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button * { color: #fff !important; }
/* sidebar collapsed: leave room for the open-sidebar button above the status pill */
.stApp:has([data-testid="stExpandSidebarButton"]) [data-testid="stMainBlockContainer"] { padding-top: 3.6rem; }
.block-container { padding-top: 1.2rem; padding-bottom: 6rem; max-width: 1180px; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] > div:first-child {
  background: linear-gradient(185deg, #191340 0%, #241a57 55%, #33236e 100%);
}
section[data-testid="stSidebar"] * { color: #e9e6ff; }
section[data-testid="stSidebar"] .mb-brand { display:flex; align-items:center; gap:.65rem; margin:.2rem 0 .25rem; }
section[data-testid="stSidebar"] .mb-brand-name { font-size: 1.55rem; font-weight: 700; letter-spacing:.2px; }
section[data-testid="stSidebar"] .mb-tagline { font-size: .86rem; color:#b9b3e6; margin: 0 0 1.3rem; line-height:1.35; }
section[data-testid="stSidebar"] .stButton, section[data-testid="stSidebar"] .stButton > button { width: 100%; }
section[data-testid="stSidebar"] .stButton > button {
  width: 100%; justify-content: flex-start; border-radius: 12px; border: 1px solid transparent;
  background: transparent; color: #d9d4ff; padding: .55rem .9rem; font-weight: 500; box-shadow:none;
}
section[data-testid="stSidebar"] .stButton > button > div { justify-content: flex-start; width: 100%; }
section[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255,255,255,.07); border-color: rgba(255,255,255,.08); }
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: linear-gradient(90deg, rgba(124,92,255,.55), rgba(124,92,255,.18));
  border: 1px solid rgba(167,139,250,.45); color: #fff;
}
.mb-mission {
  margin-top: 1.4rem; padding: 1rem 1rem .9rem; border-radius: 16px;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.09);
}
.mb-mission h4 { margin: 0 0 .35rem; font-size: .95rem; color:#fff; }
.mb-mission p { margin: 0; font-size: .83rem; color:#c9c3f3; line-height:1.45; }
.mb-motto { text-align:center; letter-spacing: .32em; font-size:.7rem; color:#a79fe0 !important; margin-top: 1.2rem; }
.mb-flowers { display:flex; justify-content:center; margin-top:.4rem; opacity:.95; }

/* ---------- top bar ---------- */
.mb-pill { display:inline-flex; align-items:center; gap:.45rem; padding:.32rem .8rem; border-radius:999px;
  background:#fff; border:1px solid var(--mb-border); font-size:.82rem; color:var(--mb-ink); box-shadow:0 2px 8px rgba(80,60,180,.06);}
.mb-dot { width:8px; height:8px; border-radius:50%; background: var(--mb-ok); box-shadow:0 0 0 3px rgba(34,197,94,.18); }
.mb-dot.warn { background:#f59e0b; box-shadow:0 0 0 3px rgba(245,158,11,.18); }
.mb-dot.off { background:#ef4444; box-shadow:0 0 0 3px rgba(239,68,68,.18); }
div[data-testid="stSelectbox"] > div > div { border-radius: 999px; }

/* ---------- hero ---------- */
.mb-hero .mb-title { font-size: 2.7rem; line-height:1.1; margin: .6rem 0 .5rem; color: var(--mb-ink) !important; font-weight: 750; padding:0; }
.mb-hero .mb-title span { background: linear-gradient(90deg, var(--mb-primary), #b06bff); -webkit-background-clip:text; background-clip:text; color: transparent; }
.mb-hero p.lead { font-size: 1.08rem; color: var(--mb-muted); margin: 0 0 1.1rem; }
.mb-chips { display:flex; flex-wrap:wrap; gap:.55rem; }
.mb-chip { display:inline-flex; align-items:center; gap:.4rem; padding:.42rem .8rem; border-radius:999px; font-size:.84rem;
  background:#fff; border:1px solid var(--mb-border); color: var(--mb-ink); box-shadow:0 2px 10px rgba(80,60,180,.05); }
.mb-heart { display:flex; justify-content:center; align-items:center; }

/* ---------- chat input ---------- */
[data-testid="stChatInput"] { border-radius: 18px !important; border: 1px solid var(--mb-border) !important;
  box-shadow: 0 8px 30px rgba(93,63,211,.10) !important; background:#fff !important; }
[data-testid="stChatInput"] textarea { font-size: 1rem; }
[data-testid="stChatInputSubmitButton"] { background: linear-gradient(135deg, var(--mb-primary), #a26bff) !important; border-radius: 12px !important; }
[data-testid="stChatInputSubmitButton"] svg { fill: #fff !important; color:#fff !important; }
.mb-disclaimer { text-align:center; font-size:.8rem; color: var(--mb-muted); margin:.45rem 0 1.6rem; }

/* ---------- cards ---------- */
.mb-section-title { display:flex; justify-content:space-between; align-items:baseline; margin: 1.6rem 0 .7rem; }
.mb-section-title h3 { margin:0; font-size:1.12rem; color: var(--mb-ink); }
.mb-card { background: var(--mb-card); border:1px solid var(--mb-border); border-radius: 18px 18px 0 0; border-bottom: none;
  padding: 1rem 1rem .6rem; box-shadow: 0 6px 24px rgba(80,60,180,.06); height: 186px; overflow: hidden; }
.mb-card h4 { min-height: 2.5em; }
.mb-card .icon { width: 42px; height: 42px; border-radius: 12px; display:flex; align-items:center; justify-content:center; font-size: 1.35rem; margin-bottom:.6rem; }
.mb-card h4 { margin: 0 0 .25rem; font-size: .98rem; color: var(--mb-ink); }
.mb-card p { margin: 0; font-size: .84rem; color: var(--mb-muted); line-height:1.4; min-height: 2.4em; }
div[class*="st-key-topic_"] { gap: 0 !important; }
div[class*="st-key-topic_"] .stButton > button { width:100%; min-height: 64px; border-radius: 0 0 18px 18px; border:1px solid var(--mb-border);
  border-top: 1px dashed #d6cdfb; background:#fbfaff; color: var(--mb-primary); font-size:.8rem; text-align:left;
  justify-content:flex-start; padding:.45rem 1rem; }
div[class*="st-key-topic_"] .stButton > button p { text-align: left; }
div[class*="st-key-topic_"] .stButton > button:hover { border-style: solid; background:#f4f0ff; }
.mb-sources { display:flex; flex-wrap:wrap; gap:.7rem; }
.mb-source { display:flex; align-items:center; gap:.6rem; padding:.55rem .9rem .55rem .55rem; border-radius:14px; background:#fff;
  border:1px solid var(--mb-border); font-size:.86rem; color: var(--mb-ink); }
.mb-source b { display:block; font-size:.86rem; }
.mb-source small { color: var(--mb-muted); font-size:.74rem; }
.mb-badge { width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-weight:700;
  font-size:.72rem; color:#fff; background: linear-gradient(135deg, #6d4aff, #a26bff); }
.mb-why { background: linear-gradient(135deg, #ffffff 0%, #f5f1ff 100%); border:1px solid var(--mb-border); border-radius: 18px; padding: 1.1rem 1.3rem; }
.mb-why ul { list-style:none; padding:0; margin:0; display:grid; grid-template-columns: repeat(auto-fit, minmax(240px,1fr)); gap:.55rem 1.2rem; }
.mb-why li { display:flex; gap:.55rem; align-items:flex-start; font-size:.9rem; color: var(--mb-ink); }
.mb-why li::before { content:"✓"; flex:none; width:20px; height:20px; border-radius:50%; background:#ece6ff; color: var(--mb-primary);
  font-size:.75rem; font-weight:800; display:flex; align-items:center; justify-content:center; margin-top:1px; }
.mb-script { text-align:center; font-family: "Segoe Script", "Brush Script MT", "Lucida Handwriting", cursive; font-size: 1.7rem; color: var(--mb-primary); margin: 1.8rem 0 .2rem; }
.mb-footer { text-align:center; color: var(--mb-muted); font-size:.8rem; margin-bottom: 1rem; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] { background: transparent; }
[data-testid="stChatMessage"]:not(:has(.mb-u)) [data-testid="stChatMessageContent"] {
  background:#fff; border:1px solid var(--mb-border); border-radius: 4px 18px 18px 18px; padding: .8rem 1rem; box-shadow:0 4px 18px rgba(80,60,180,.05); }
[data-testid="stChatMessage"]:has(.mb-u) { flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has(.mb-u) [data-testid="stChatMessageContent"] {
  background: linear-gradient(135deg, #6d4aff, #9466ff); color:#fff; border-radius: 18px 4px 18px 18px; padding: .7rem 1rem;
  flex: 0 1 auto; max-width: 75%; margin-left: auto !important; margin-right: 0 !important; }
[data-testid="stChatMessage"]:has(.mb-u) [data-testid="stChatMessageContent"] * { color:#fff; }
.mb-u { display: none; }
[data-testid="stElementContainer"]:has(.mb-u) { display: none; }
.mb-cite { display:flex; gap:.6rem; padding:.55rem .7rem; border-radius:12px; background:#faf8ff; border:1px solid var(--mb-border); margin:.35rem 0; font-size:.84rem; }
.mb-cite .n { flex:none; width:24px; height:24px; border-radius:8px; background:#ece6ff; color:var(--mb-primary); font-weight:700; display:flex; align-items:center; justify-content:center; font-size:.78rem; }
.mb-cite .t { font-weight:600; color: var(--mb-ink); }
.mb-cite .m { color: var(--mb-muted); font-size:.78rem; }
.mb-cite .x { color:#4b4870; font-size:.8rem; margin-top:.2rem; }
.mb-cites { margin-top:.6rem; }
.mb-cites .h { font-size:.8rem; font-weight:600; color: var(--mb-muted); margin-bottom:.2rem; }
.mb-cite { scroll-margin-top: 90px; transition: box-shadow .2s, border-color .2s; }
.mb-cite:target { border-color: var(--mb-primary); box-shadow: 0 0 0 3px #e3dcff; }
.mb-cite .t a { color: var(--mb-ink); text-decoration: none; }
.mb-cite .t a:hover { color: var(--mb-primary); text-decoration: underline; }
.mb-cite .x { border-left: 3px solid #d9cffd; padding-left:.5rem; font-style: italic; }
.mb-cite .x.mb-rtl { border-left: none; border-right: 3px solid #d9cffd; padding-left:0; padding-right:.5rem; }
.mb-pro { display:inline-block; margin-left:.3rem; padding:0 .45rem; border-radius:999px; background:#fff4e5;
  color:#9a5b00; font-size:.7rem; font-weight:600; }
/* inline citation chips: [1] -> clickable chip with a hover card */
a.mb-ref { position: relative; display:inline-flex; align-items:center; justify-content:center; min-width:1.25rem;
  height:1.15rem; padding:0 .25rem; margin:0 .08rem; border-radius:6px; background:#ece6ff; color: var(--mb-primary) !important;
  font-size:.72rem; font-weight:700; text-decoration:none !important; vertical-align: .12em; cursor:pointer; }
a.mb-ref:hover { background: var(--mb-primary); color:#fff !important; }
a.mb-ref .tip { visibility:hidden; opacity:0; position:absolute; bottom:135%; left:50%; transform:translateX(-50%);
  width: 260px; padding:.5rem .65rem; border-radius:10px; background:#1f1640; color:#f3f0ff; font-size:.74rem;
  font-weight:400; line-height:1.35; text-align:left; direction:ltr; box-shadow:0 8px 24px rgba(31,22,64,.25);
  z-index:1000; transition: opacity .15s; white-space: normal; pointer-events:none; }
a.mb-ref .tip b { color:#fff; }
a.mb-ref:hover .tip { visibility:visible; opacity:1; }
.mb-alert { border-radius: 14px; padding: .8rem 1rem; margin: .2rem 0; }
.mb-alert.emergency { background:#fff1f2; border:1px solid #fecdd3; }
.mb-rtl { direction: rtl; text-align: right; }
.mb-meta { font-size:.72rem; color: var(--mb-muted); margin-top:.3rem; }

/* ---------- resources / history ---------- */
.mb-res { background:#fff; border:1px solid var(--mb-border); border-radius:16px; padding: .9rem 1rem; margin-bottom:.7rem; }
.mb-res h4 { margin:0 0 .2rem; font-size:.98rem; }
.mb-res .tags { display:flex; flex-wrap:wrap; gap:.35rem; margin-top:.45rem; }
.mb-res .tag { font-size:.72rem; padding:.15rem .55rem; border-radius:999px; background:#f1edff; color:#5b43c9; }
.mb-res .tag.pro { background:#fff4e5; color:#a15c00; }
</style>
"""

LOGO_SVG = """
<svg width="40" height="40" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs><linearGradient id="lg" x1="0" y1="0" x2="48" y2="48"><stop stop-color="#a78bfa"/><stop offset="1" stop-color="#6d4aff"/></linearGradient></defs>
  <path d="M24 41s-15-8.6-15-20.2C9 14.6 13.4 10 18.8 10c2.4 0 4.2 1 5.2 2.6C25 11 26.8 10 29.2 10 34.6 10 39 14.6 39 20.8 39 32.4 24 41 24 41Z" fill="url(#lg)"/>
  <path d="M12 24h7l2.5-5 4 10 3-6.5H36" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

HEART_SVG = """
<svg width="330" height="300" viewBox="0 0 330 300" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Heart illustration">
  <defs>
    <radialGradient id="glow" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#b79dff" stop-opacity=".55"/><stop offset="1" stop-color="#b79dff" stop-opacity="0"/></radialGradient>
    <linearGradient id="hg" x1="80" y1="60" x2="250" y2="250"><stop stop-color="#f0b4ff"/><stop offset=".45" stop-color="#a78bfa"/><stop offset="1" stop-color="#5b3df5"/></linearGradient>
    <linearGradient id="hs" x1="90" y1="70" x2="220" y2="200"><stop stop-color="#fff" stop-opacity=".9"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
    <filter id="soft" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="6"/></filter>
  </defs>
  <circle cx="165" cy="150" r="140" fill="url(#glow)"/>
  <ellipse cx="165" cy="268" rx="88" ry="12" fill="#6d4aff" opacity=".14"/>
  <ellipse cx="165" cy="150" rx="132" ry="46" stroke="#b9a6ff" stroke-opacity=".55" stroke-width="1.4" transform="rotate(-14 165 150)"/>
  <ellipse cx="165" cy="150" rx="118" ry="34" stroke="#d7c9ff" stroke-opacity=".6" stroke-width="1" stroke-dasharray="3 6" transform="rotate(18 165 150)"/>
  <path d="M165 250s-82-46-82-112c0-33 24-58 54-58 13 0 24 6 28 15 4-9 15-15 28-15 30 0 54 25 54 58 0 66-82 112-82 112Z" fill="url(#hg)" filter="url(#soft)" opacity=".55"/>
  <path d="M165 246s-78-44-78-107c0-31 23-55 51-55 13 0 23 6 27 14 4-8 14-14 27-14 28 0 51 24 51 55 0 63-78 107-78 107Z" fill="url(#hg)"/>
  <path d="M120 98c-14 6-22 20-22 36" stroke="url(#hs)" stroke-width="7" stroke-linecap="round" opacity=".75"/>
  <path d="M104 156h30l10-20 16 42 13-30 9 8h46" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
  <g fill="#fff">
    <circle cx="60" cy="80" r="2.5" opacity=".9"/><circle cx="276" cy="96" r="3" opacity=".8"/><circle cx="292" cy="190" r="2" opacity=".8"/>
    <circle cx="44" cy="190" r="2" opacity=".7"/><circle cx="230" cy="40" r="2" opacity=".7"/>
  </g>
  <g fill="#8b6cff" opacity=".85">
    <path d="M262 58l3 8 8 3-8 3-3 8-3-8-8-3 8-3z"/><path d="M70 228l2 5 5 2-5 2-2 5-2-5-5-2 5-2z"/>
  </g>
  <g transform="translate(236 196)">
    <rect width="58" height="58" rx="16" fill="#fff" opacity=".92"/>
    <path d="M29 15v28M15 29h28" stroke="#6d4aff" stroke-width="7" stroke-linecap="round"/>
  </g>
</svg>
"""

FLOWERS_SVG = """
<svg width="190" height="120" viewBox="0 0 190 120" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <g stroke="#7d6bc9" stroke-width="1.6" stroke-linecap="round">
    <path d="M40 120 C42 90 46 60 52 30"/><path d="M70 120 C70 92 72 64 78 40"/><path d="M98 120 C98 96 99 70 100 48"/>
    <path d="M128 120 C126 94 124 66 118 36"/><path d="M152 120 C150 98 146 78 140 58"/>
    <path d="M60 120 C58 104 54 92 44 84" opacity=".6"/><path d="M140 120 C144 106 150 98 160 92" opacity=".6"/>
  </g>
  <g fill="#b9a2ff">
    <ellipse cx="52" cy="30" rx="3.2" ry="5"/><ellipse cx="50" cy="40" rx="3.4" ry="5.2"/><ellipse cx="55" cy="38" rx="3" ry="4.6"/>
    <ellipse cx="49" cy="50" rx="3.2" ry="5"/><ellipse cx="54" cy="48" rx="3" ry="4.6"/><ellipse cx="48" cy="60" rx="2.8" ry="4.2"/>
    <ellipse cx="78" cy="40" rx="3" ry="4.8"/><ellipse cx="76" cy="50" rx="3.2" ry="5"/><ellipse cx="81" cy="48" rx="3" ry="4.6"/><ellipse cx="75" cy="60" rx="2.8" ry="4.2"/>
    <ellipse cx="100" cy="48" rx="3" ry="4.8"/><ellipse cx="98" cy="58" rx="3.2" ry="5"/><ellipse cx="103" cy="57" rx="3" ry="4.6"/><ellipse cx="99" cy="68" rx="2.8" ry="4.2"/>
    <ellipse cx="118" cy="36" rx="3" ry="4.8"/><ellipse cx="117" cy="46" rx="3.2" ry="5"/><ellipse cx="122" cy="45" rx="3" ry="4.6"/><ellipse cx="119" cy="56" rx="2.8" ry="4.2"/>
    <ellipse cx="140" cy="58" rx="3" ry="4.6"/><ellipse cx="139" cy="67" rx="3" ry="4.6"/><ellipse cx="144" cy="66" rx="2.8" ry="4.2"/>
  </g>
  <g fill="#8f73f0" opacity=".9">
    <ellipse cx="46" cy="70" rx="2.4" ry="3.6"/><ellipse cx="73" cy="70" rx="2.4" ry="3.6"/><ellipse cx="98" cy="78" rx="2.4" ry="3.6"/><ellipse cx="120" cy="66" rx="2.4" ry="3.6"/>
  </g>
  <g stroke="#6a5bb5" stroke-width="1.4" fill="none" opacity=".8">
    <path d="M44 84c-6-2-10 0-12 4 5 2 9 1 12-4Z"/><path d="M160 92c6-3 10-1 12 3-5 3-9 2-12-3Z"/>
  </g>
</svg>
"""

"""MediBot Streamlit interface.

    streamlit run frontend/streamlit_app.py
Local setup: talks to the FastAPI service (MEDIBOT_API_URL, default http://localhost:8000).
Public deployment: MEDIBOT_MODE=embedded runs the pipeline in this process with
configs/cloud.yaml (see frontend/backend.py and docs/deployment.md).
"""

from __future__ import annotations

import html
import os
import re
import sys
import threading
from pathlib import Path

import streamlit as st
import yaml
from assets import CSS, FLOWERS_SVG, HEART_SVG, LOGO_SVG
from backend import BackendError, EmbeddedBackend, HttpBackend
from i18n import LANGUAGES, T

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # the medibot package without installing it (Streamlit Cloud)
    sys.path.insert(0, str(ROOT / "src"))
try:  # Streamlit secrets (Community Cloud settings, or .streamlit/secrets.toml) -> environment variables
    for _name, _value in st.secrets.items():
        if isinstance(_value, str | int | float | bool):
            os.environ.setdefault(_name, str(_value))
except Exception:  # no secrets file (the local setup): Streamlit raises its own error type
    pass
EMBEDDED = os.environ.get("MEDIBOT_MODE", "").lower() == "embedded"
API = os.environ.get("MEDIBOT_API_URL", "http://localhost:8000").rstrip("/")
ARABIC = re.compile(r"[\u0600-\u06FF]")
ALERTS = {  # status -> (icon, background, border)
    "emergency": ("🚨", "#fff1f2", "#fecdd3"),
    "no_evidence": ("🔎", "#eff6ff", "#bfdbfe"),
    "refused": ("⚠️", "#fffbeb", "#fde68a"),
    "error": ("⚠️", "#fffbeb", "#fde68a"),
}
PUBLISHER_BADGES = {"who": "WHO", "emro": "EMRO", "ma": "MS", "has": "HAS", "sa": "MOH", "hse": "HSE"}

st.set_page_config(page_title="MediBot", page_icon="💜", layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("ui_lang", "en")
ss.setdefault("messages", [])
ss.setdefault("show_excerpts", True)
ss.setdefault("pending", None)
if "conversation_id" not in ss:
    # Persistent memory: the conversation id lives in the URL, so a refresh reloads it.
    ss.conversation_id = st.query_params.get("c")
    ss.loaded = False


def t(key: str):
    return T[ss.ui_lang][key]


# ---------------------------------------------------------------- backend
@st.cache_resource(show_spinner=False)
def _shared() -> dict:
    """One per server, shared by every visitor: the models are read-only.

    Nothing is drawn in here: Streamlit replays what a cached function draws to every
    later visitor, so the first-start progress is drawn by `embedded_pipeline` instead.
    """
    return {"lock": threading.Lock(), "chain": None, "settings": None}


def embedded_pipeline():
    shared = _shared()
    if shared["chain"] is None:
        with shared["lock"]:  # a second visitor during the first start waits for it
            if shared["chain"] is None:
                os.environ.setdefault("MEDIBOT_CONFIG", str(ROOT / "configs" / "cloud.yaml"))
                from medibot.config import get_settings
                from medibot.deploy import prepare_knowledge_base
                from medibot.factory import build_chain

                settings = get_settings()
                with st.status(t("preparing"), expanded=True) as box:
                    line = box.empty()  # one line, replaced at each step
                    prepare_knowledge_base(settings, progress=line.write)
                    line.write(t("loading_models"))
                    chain = build_chain(settings)
                    line.empty()
                    box.update(label=t("ready"), state="complete", expanded=False)
                shared["settings"], shared["chain"] = settings, chain
    return shared["chain"], shared["settings"]


def get_backend():
    if not EMBEDDED:
        return HttpBackend(API)
    if "backend" not in ss:
        from medibot.memory.store import ConversationStore

        chain, settings = embedded_pipeline()
        limit = int(os.environ.get("MEDIBOT_SESSION_LIMIT", "40"))
        ss.backend = EmbeddedBackend(chain, settings, ConversationStore(":memory:"), max_questions=limit)
    return ss.backend


BACKEND = get_backend()


# ---------------------------------------------------------------- backend helpers
@st.cache_data(ttl=10, show_spinner=False)
def _http_health(url: str) -> dict | None:
    return HttpBackend(url).health()


def api_health() -> dict | None:
    return BACKEND.health() if BACKEND.embedded else _http_health(API)


api_health.clear = _http_health.clear


MANIFEST = Path(__file__).resolve().parents[1] / "data" / "sources.yaml"
STATIC = Path(__file__).resolve().parent / "static"
# Avatars as SVG text: Streamlit renders an "<svg" string as an image, crisp at any size.
AVATAR = {
    "user": (STATIC / "avatar_user.svg").read_text(encoding="utf-8"),
    "assistant": (STATIC / "avatar_medibot.svg").read_text(encoding="utf-8"),
}


@st.cache_data(ttl=300, show_spinner=False)
def _http_sources(url: str) -> list[dict]:
    sources = HttpBackend(url).sources()
    if sources is None and MANIFEST.exists():  # API down: still show the documents from the local manifest
        docs = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["documents"]
        return [{**d, "passages": 0} for d in docs]
    return sources or []


def api_sources() -> list[dict]:
    return BACKEND.sources() if BACKEND.embedded else _http_sources(API)


def load_conversation(cid: str | None) -> None:
    ss.messages = []
    if cid:
        data = BACKEND.conversation(cid)
        if data:
            ss.messages = [
                {"role": m["role"], "content": m["content"], **(m.get("meta") or {})} for m in data["messages"]
            ]
        else:
            cid = None
    ss.conversation_id = cid
    if cid:
        st.query_params["c"] = cid
    else:
        st.query_params.clear()
    ss.loaded = True


if not ss.loaded:
    load_conversation(ss.conversation_id)


def new_conversation() -> None:
    load_conversation(None)
    ss.page = "home"


# ---------------------------------------------------------------- rendering helpers
def rtl(text: str) -> bool:
    return len(ARABIC.findall(text)) > len(text) * 0.25


LANG_NAMES = {"en": "English", "fr": "Français", "ar": "العربية"}
CITE_MARK = re.compile(r"\[(\d+)\]")


def citation_meta(c: dict) -> str:
    parts = [c["publisher"]]
    if c.get("year"):
        parts.append(str(c["year"]))
    if c.get("language"):
        parts.append(LANG_NAMES.get(c["language"], c["language"]))
    parts.append(f'{t("page")} {c["page"]}')
    return " · ".join(parts)


def link_citations(text: str, citations: list[dict], key: str) -> str:
    """Escape the model's text and turn every [n] into a chip that shows the source on hover and jumps to it."""
    by_number = {c["number"]: c for c in citations}
    text = html.escape(text, quote=False)

    def chip(m: re.Match) -> str:
        c = by_number.get(int(m.group(1)))
        if c is None:
            return m.group(0)
        tip = f'<span class="tip"><b>{html.escape(c["title"])}</b><br>{html.escape(citation_meta(c))}</span>'
        return f'<a class="mb-ref" href="#src-{key}-{c["number"]}">{c["number"]}{tip}</a>'

    return CITE_MARK.sub(chip, text)


def render_citations(citations: list[dict], key: str) -> None:
    if not citations:
        return
    cards = []
    for c in sorted(citations, key=lambda c: c["number"]):
        link = f"{c['url']}#page={c['page']}" if c.get("url") else None
        title = html.escape(c["title"])
        title_html = (f'<a href="{html.escape(link)}" target="_blank" title="{t("open_page")}">{title} ↗</a>'
                      if link else title)
        badge = f'<span class="mb-pro">{t("for_pros")}</span>' if c.get("audience") == "professional" else ""
        excerpt = ""
        if ss.show_excerpts and c.get("excerpt"):
            cls = " mb-rtl" if rtl(c["excerpt"]) else ""
            excerpt = f'<div class="x{cls}" title="{t("excerpt_label")}">“{html.escape(c["excerpt"])}”</div>'
        cards.append(
            f'<div class="mb-cite" id="src-{key}-{c["number"]}"><div class="n">{c["number"]}</div><div>'
            f'<div class="t">{title_html}</div><div class="m">{html.escape(citation_meta(c))} {badge}</div>'
            f"{excerpt}</div></div>"
        )
    st.markdown(f'<div class="mb-cites"><div class="h">📚 {t("sources")} ({len(citations)})</div>{"".join(cards)}</div>',
                unsafe_allow_html=True)


def render_answer_body(msg: dict, key: str = "new") -> None:
    content = msg["content"]
    status = msg.get("status")
    if status in ALERTS and rtl(content):
        # Streamlit's alert boxes are left-to-right; render Arabic alerts ourselves.
        icon, bg, border = ALERTS[status]
        body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(content))
        st.markdown(f'<div class="mb-alert" dir="rtl" style="background:{bg};border:1px solid {border};text-align:right">'
                    f'{icon} {body}</div>', unsafe_allow_html=True)
        render_citations(msg.get("citations") or [], key)
        return
    if status == "emergency":
        st.error(content, icon="🚨")
    elif status == "no_evidence":
        st.info(content, icon="🔎")
    elif status in ("refused", "error"):
        st.warning(content, icon="⚠️")
    else:
        linked = link_citations(content, msg.get("citations") or [], key)
        cls = "mb-answer mb-rtl" if rtl(content) else "mb-answer"
        st.markdown(f'<div class="{cls}">\n\n{linked}\n\n</div>', unsafe_allow_html=True)
    for notice in msg.get("notices") or []:  # e.g. support numbers attached to a sensitive topic
        st.info(notice, icon="💜")
    render_citations(msg.get("citations") or [], key)


def render_user(text: str) -> None:
    cls = "mb-u mb-rtl" if rtl(text) else "mb-u"
    st.markdown(f'<span class="{cls}"></span>', unsafe_allow_html=True)  # CSS hook: styles the bubble as a user message
    if rtl(text):
        st.markdown(f'<div class="mb-rtl">{html.escape(text)}</div>', unsafe_allow_html=True)
    else:
        st.markdown(text)


def render_history() -> None:
    for i, msg in enumerate(ss.messages):
        with st.chat_message(msg["role"], avatar=AVATAR[msg["role"]]):
            if msg["role"] == "user":
                render_user(msg["content"])
            else:
                render_answer_body(msg, key=str(i))


def ask(question: str) -> None:
    """Send a question to the API and stream the answer into the chat."""
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATAR["user"]):
        render_user(question)
    with st.chat_message("assistant", avatar=AVATAR["assistant"]):
        status = st.empty()
        final = None
        status.caption(f"⏳ {t('thinking')}")
        try:
            for ev in BACKEND.stream(question, ss.conversation_id, ss.ui_lang):
                if ev["type"] == "conversation":
                    ss.conversation_id = ev["conversation_id"]
                    if not BACKEND.embedded:  # the URL reloads the conversation; in-memory ones die with the session
                        st.query_params["c"] = ss.conversation_id
                elif ev["type"] == "status":
                    stage = {"generating": "writing", "verifying": "verifying"}.get(ev["stage"], "thinking")
                    status.caption(f"⏳ {t(stage)}")
                # "token" events are the unverified draft: not shown, the checked answer comes with "done"
                elif ev["type"] == "done":
                    final = ev["answer"]
            if final is None:
                raise BackendError("no answer")
        except BackendError as exc:
            text = t("limit") if str(exc) == "limit" else (
                t("llm_down") if BACKEND.embedded else f"{t('api_down')} {API} ({exc})")
            final = {"answer": text, "status": "error", "citations": []}
        status.empty()
        msg = {"role": "assistant", "content": final["answer"], **{k: v for k, v in final.items() if k != "answer"}}
        render_answer_body(msg)
    ss.messages.append(msg)


# ---------------------------------------------------------------- sidebar
# A question is waiting to be answered on this run: every input is locked until the answer is shown,
# so a second question cannot interrupt the first one.
BUSY = bool(ss.pending)
health = api_health()
with st.sidebar:
    st.markdown(
        f'<div class="mb-brand">{LOGO_SVG}<span class="mb-brand-name">MediBot</span></div>'
        f'<p class="mb-tagline">{t("tagline")}</p>',
        unsafe_allow_html=True,
    )
    nav = [("home", "nav_home", ":material/home:"), ("resources", "nav_resources", ":material/menu_book:"),
           ("history", "nav_history", ":material/history:"), ("settings", "nav_settings", ":material/settings:")]
    for page, label, icon in nav:
        if st.button(t(label), key=f"nav_{page}", icon=icon, type="primary" if ss.page == page else "secondary",
                     use_container_width=True, disabled=BUSY):
            ss.page = page
            st.rerun()
    st.button(t("new_chat"), key="nav_new", icon=":material/add_comment:", on_click=new_conversation,
              use_container_width=True, disabled=BUSY)
    st.markdown(
        f'<div class="mb-mission"><h4>💜 {t("mission_title")}</h4><p>{t("mission")}</p></div>'
        f'<div class="mb-motto">ASK · LEARN · LIVE WELL</div><div class="mb-flowers">{FLOWERS_SVG}</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- top bar
left, right = st.columns([5, 1.4])
with left:
    if health is None:
        dot, label = "off", t("offline")
    elif health.get("status") == "ok":
        dot, label = "", t("online")
    else:
        dot, label = "warn", t("degraded")
    st.markdown(f'<span class="mb-pill"><span class="mb-dot {dot}"></span>{label}</span>', unsafe_allow_html=True)
with right:
    choice = st.selectbox(
        "language", list(LANGUAGES), index=list(LANGUAGES).index(ss.ui_lang),
        format_func=lambda k: f"🌐 {LANGUAGES[k]}", label_visibility="collapsed", disabled=BUSY,
    )
    if choice != ss.ui_lang:
        ss.ui_lang = choice
        st.rerun()

direction = ' dir="rtl" style="text-align:right"' if ss.ui_lang == "ar" else ""


# ---------------------------------------------------------------- pages
def page_home() -> None:
    if ss.pending:
        question, ss.pending = ss.pending, None
    else:
        question = None

    if not ss.messages and question is None:
        hero_text, hero_art = st.columns([1.35, 1], vertical_alignment="center")
        with hero_text:
            st.markdown(
                f'<div class="mb-hero"{direction}><div class="mb-title">{t("hello")} <span>MediBot</span></div>'
                f'<p class="lead">{t("lead")}</p><div class="mb-chips">'
                f'<span class="mb-chip">🛡️ {t("chip_sources")}</span><span class="mb-chip">🌐 {t("chip_multi")}</span>'
                f'<span class="mb-chip">✅ {t("chip_reliable")}</span></div></div>',
                unsafe_allow_html=True,
            )
        with hero_art:
            st.markdown(f'<div class="mb-heart">{HEART_SVG}</div>', unsafe_allow_html=True)

        with st.container():
            typed = st.chat_input(t("placeholder"), key="hero_input")
        st.markdown(f'<div class="mb-disclaimer">ⓘ {t("disclaimer")}</div>', unsafe_allow_html=True)
        if typed:
            ss.pending = typed
            st.rerun()

        st.markdown(f'<div class="mb-section-title"{direction}><h3>{t("explore")}</h3></div>', unsafe_allow_html=True)
        for col, (i, (icon, bg, title, desc, sample)) in zip(st.columns(4), enumerate(t("topics")), strict=True):
            with col, st.container(key=f"topic_{i}"):
                st.markdown(
                    f'<div class="mb-card"{direction}><div class="icon" style="background:{bg}">{icon}</div>'
                    f'<h4>{title}</h4><p>{desc}</p></div>',
                    unsafe_allow_html=True,
                )
                if st.button(f"↳ {sample}", key=f"topic_btn_{i}", use_container_width=True):
                    ss.pending = sample
                    st.rerun()

        title_col, link_col = st.columns([5, 1], vertical_alignment="bottom")
        title_col.markdown(f'<div class="mb-section-title"{direction}><h3>{t("trusted")}</h3></div>', unsafe_allow_html=True)
        if link_col.button(t("view_all"), key="view_all", type="tertiary"):
            ss.page = "resources"
            st.rerun()
        publishers: dict[str, dict] = {}
        for s in api_sources():
            publishers.setdefault(s["publisher"], {"id": s["id"], "n": 0})["n"] += 1
        chips = "".join(
            f'<div class="mb-source"><div class="mb-badge">{PUBLISHER_BADGES.get(v["id"].split("-")[0], "★")}</div>'
            f'<div><b>{html.escape(name)}</b><small>{v["n"]} document{"s" if v["n"] > 1 else ""}</small></div></div>'
            for name, v in publishers.items()
        )
        st.markdown(f'<div class="mb-sources">{chips}</div>', unsafe_allow_html=True)

        why = list(t("why_items"))
        if EMBEDDED:  # the public demo does not run on the visitor's computer
            why[-1] = t("why_private_cloud")
        items = "".join(f"<li>{x}</li>" for x in why)
        st.markdown(
            f'<div class="mb-section-title"{direction}><h3>{t("why")}</h3></div>'
            f'<div class="mb-why"{direction}><ul>{items}</ul></div>'
            f'<div class="mb-script">{t("script")}</div><div class="mb-footer">{t("footer")} · {t("emergency_numbers")}</div>',
            unsafe_allow_html=True,
        )
        return

    render_history()
    busy = question is not None
    typed = st.chat_input(t("busy") if busy else t("placeholder"), key="chat_input", disabled=busy)
    st.markdown(f'<div class="mb-disclaimer">ⓘ {t("disclaimer")}</div>', unsafe_allow_html=True)
    if question:
        ask(question)
        st.rerun()  # unlock the inputs
    if typed:
        ss.pending = typed
        st.rerun()


def page_resources() -> None:
    st.markdown(f'<div{direction}><h2>{t("res_title")}</h2><p style="color:#6b6890">{t("res_intro")}</p></div>',
                unsafe_allow_html=True)
    sources = api_sources()
    if not sources:
        st.warning(f"{t('api_down')} {BACKEND.label}")
        return
    flags = {"ar": "العربية", "fr": "Français", "en": "English"}
    cols = st.columns(2)
    for i, s in enumerate(sources):
        audience = (f'<span class="tag pro">{t("pro")}</span>' if s["audience"] == "professional"
                    else f'<span class="tag">{t("public")}</span>')
        topics = "".join(f'<span class="tag">{html.escape(x)}</span>' for x in s.get("topics") or [])
        link = (f' · <a href="{html.escape(s["url"])}" target="_blank">{t("open")} ↗</a>' if s.get("url") else "")
        cols[i % 2].markdown(
            f'<div class="mb-res"><h4>{html.escape(s["title"])}</h4>'
            f'<div style="color:#6b6890;font-size:.84rem">{html.escape(s["publisher"])} · {s.get("year") or ""} · '
            f'{flags.get(s["language"], s["language"])} · {s["passages"]} {t("passages")}{link}</div>'
            f'<div class="tags">{audience}{topics}</div></div>',
            unsafe_allow_html=True,
        )


def page_history() -> None:
    st.markdown(f'<h2{direction}>{t("hist_title")}</h2>', unsafe_allow_html=True)
    conversations = BACKEND.conversations(100)
    if conversations is None:
        st.warning(f"{t('api_down')} {BACKEND.label}")
        return
    if not conversations:
        st.info(t("hist_empty"))
        return
    for conv in conversations:
        with st.container(border=True):
            a, b, c = st.columns([6, 1, 1], vertical_alignment="center")
            a.markdown(f"**{html.escape(conv['title'])}**  \n<small style='color:#6b6890'>{conv['n']} {t('messages')}</small>",
                       unsafe_allow_html=True)
            if b.button(t("open_conv"), key=f"open_{conv['id']}"):
                load_conversation(conv["id"])
                ss.page = "home"
                st.rerun()
            if c.button(t("delete"), key=f"del_{conv['id']}", type="tertiary"):
                BACKEND.delete(conv["id"])
                if conv["id"] == ss.conversation_id:
                    load_conversation(None)
                st.rerun()
    if st.button(t("clear_all"), icon=":material/delete:"):
        BACKEND.delete()
        load_conversation(None)
        st.rerun()


def page_settings() -> None:
    st.markdown(f'<h2{direction}>{t("set_title")}</h2>', unsafe_allow_html=True)
    ss.show_excerpts = st.toggle(t("show_excerpts"), value=ss.show_excerpts)
    st.subheader(t("status"))
    api_health.clear()
    h = api_health()
    if h is None:
        st.error(f"{t('api_down')} {API}")
        st.caption(t("how_to_start"))
        st.code("uvicorn medibot.api.main:app --port 8000", language="bash")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("API", h["status"])
    c2.metric(t("passages").capitalize(), h["passages"])
    c3.metric("LLM", "✅" if h["llm_ready"] else "❌")
    st.subheader(t("models"))
    st.markdown(
        f"- Embeddings: `{h['embedding_model']}`\n- Reranker: `{h['reranker']}`\n"
        f"- LLM ({h.get('provider', 'ollama').capitalize()}): `{h['llm']}`"
    )
    if h.get("load_error"):
        st.error(h["load_error"])
    if not h["llm_ready"] and not BACKEND.embedded:
        st.code(f"ollama pull {h['llm']}", language="bash")
    st.subheader(t("privacy"))
    st.write(t("privacy_cloud") if BACKEND.embedded else t("privacy_text"))


{"home": page_home, "resources": page_resources, "history": page_history, "settings": page_settings}[ss.page]()

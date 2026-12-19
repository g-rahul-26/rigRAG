"""RegRAG web UI.   Run from the project folder:   streamlit run app/streamlit_app.py"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from config import settings  # noqa: E402
from generation.llm import friendly_error  # noqa: E402
from pipeline import VERSION_NAMES, VERSIONS, RegRAG  # noqa: E402
from retrieval.embeddings import get_embedder  # noqa: E402
from retrieval.store import Store  # noqa: E402

st.set_page_config(page_title="RegRAG – RBI KYC Q&A", page_icon="📜", layout="wide")

# ---------------- styling only (dark theme comes from .streamlit/config.toml) ----------------
STYLE = """
<style>
:root {
  --rg-accent: #2DD4BF;        /* teal */
  --rg-accent-2: #A78BFA;      /* violet */
  --rg-panel: #111827;
  --rg-border: rgba(148, 163, 184, 0.18);
  --rg-text-muted: #9CA3AF;
}

/* gradient title with a slow shimmer */
.rg-hero { display: flex; align-items: center; gap: .6rem; margin: .2rem 0 .1rem; }
.rg-hero .rg-icon { font-size: 2.4rem; line-height: 1; }
.rg-title {
  font-size: 2.6rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15;
  background: linear-gradient(90deg, var(--rg-accent) 0%, var(--rg-accent-2) 35%, #E5E7EB 50%,
                                     var(--rg-accent-2) 65%, var(--rg-accent) 100%);
  background-size: 250% 100%;
  -webkit-background-clip: text; background-clip: text; color: transparent;
  animation: rg-shimmer 8s ease-in-out infinite;
}
@keyframes rg-shimmer { 0%, 100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }

/* example questions: glass cards that lift and glow on hover */
[data-testid="stMainBlockContainer"] [data-testid="stButton"] > button {
  background: rgba(17, 24, 39, 0.55);
  border: 1px solid var(--rg-border);
  backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  border-radius: 14px; color: #E5E7EB; min-height: 3.1rem;
  transition: transform .35s ease, box-shadow .35s ease, border-color .35s ease;
}
[data-testid="stMainBlockContainer"] [data-testid="stButton"] > button:hover,
[data-testid="stMainBlockContainer"] [data-testid="stButton"] > button:focus-visible {
  transform: translateY(-3px);
  border-color: rgba(45, 212, 191, 0.55);
  box-shadow: 0 8px 24px rgba(45, 212, 191, 0.18), 0 0 0 1px rgba(45, 212, 191, 0.25);
  color: #F9FAFB;
}

/* chat messages fade and slide in */
[data-testid="stChatMessage"] {
  animation: rg-in .45s ease-out both;
  border-radius: 14px;
}
@keyframes rg-in { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

/* citation cards: coloured left border + soft shadow */
[data-testid="stChatMessage"] [data-testid="stExpander"] details {
  border: 1px solid var(--rg-border);
  border-left: 3px solid var(--rg-accent);
  border-radius: 10px;
  background: rgba(17, 24, 39, 0.65);
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
  transition: box-shadow .3s ease, border-color .3s ease;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] details:hover {
  border-left-color: var(--rg-accent-2);
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45);
}
[data-testid="stChatMessage"] blockquote {
  border-left: 2px solid rgba(167, 139, 250, 0.6); color: #D1D5DB; margin-left: 0;
}

/* softly glowing chat input */
[data-testid="stChatInput"] {
  border-radius: 16px;
  box-shadow: 0 0 0 1px rgba(45, 212, 191, 0.25), 0 0 18px rgba(45, 212, 191, 0.10);
  transition: box-shadow .4s ease;
}
[data-testid="stChatInput"]:focus-within {
  box-shadow: 0 0 0 1px rgba(45, 212, 191, 0.6), 0 0 26px rgba(45, 212, 191, 0.22);
}

/* pulsing "thinking" indicator */
.rg-thinking { display: flex; align-items: center; gap: .7rem; color: var(--rg-text-muted); padding: .35rem 0; }
.rg-dots { display: inline-flex; gap: .3rem; }
.rg-dots span {
  width: .5rem; height: .5rem; border-radius: 50%; background: var(--rg-accent);
  animation: rg-pulse 1.2s ease-in-out infinite;
}
.rg-dots span:nth-child(2) { animation-delay: .2s; background: #67E8F9; }
.rg-dots span:nth-child(3) { animation-delay: .4s; background: var(--rg-accent-2); }
@keyframes rg-pulse { 0%, 80%, 100% { opacity: .25; transform: scale(.8); } 40% { opacity: 1; transform: scale(1); } }

a { color: var(--rg-accent); }

/* accessibility: no motion for people who ask for less */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  [data-testid="stMainBlockContainer"] [data-testid="stButton"] > button:hover { transform: none; }
}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

THINKING_HTML = ('<div class="rg-thinking" role="status" aria-live="polite">'
                 '<span class="rg-dots" aria-hidden="true"><span></span><span></span><span></span></span>'
                 '<span>{text}</span></div>')

EXAMPLES = [
    "What is a small account and what limits apply to it?",
    "Who is a Politically Exposed Person?",
    "Video call se KYC karwa sakte hain kya?",
    "How long must banks keep KYC records after an account is closed?",
]
DISCLAIMER = "Not legal advice. Always check the official RBI Direction before acting."


# ---------------- loading (once per server process, shared by all visitors) ----------------
def _index_ready() -> bool:
    return (settings.index_dir / "bm25.pkl").exists() and (settings.processed_dir / "chunks.jsonl").exists()


@st.cache_resource(show_spinner="First start: building the search index from the PDFs (a few minutes)…")
def ensure_index() -> str:
    """Use the prebuilt index if it is there; otherwise build it ONCE from data/raw (if PDFs are present)."""
    if _index_ready():
        return "prebuilt"
    if not any(settings.raw_dir.rglob("*.pdf")):
        raise FileNotFoundError("no prebuilt index and no PDFs in data/raw")
    from ingest.build_index import build

    build(settings.raw_dir, settings.processed_dir, settings.index_dir, settings.embed_model)
    return "built"


@st.cache_resource(show_spinner="Loading index and models (first start only)…")
def load_store():
    """Loaded ONCE per server process and shared by all users: index + embedding model + reranker."""
    ensure_index()
    store = Store(settings.processed_dir, settings.index_dir, get_embedder(settings.embed_model))
    from retrieval.rerank import _load

    _load(settings.rerank_model)  # warm up the reranker now instead of on the first question
    return store


@st.cache_resource
def load_pipeline(version: str):
    return RegRAG(version=version, store=load_store())


try:
    store = load_store()
except Exception as e:  # index not built yet
    st.title("📜 RegRAG")
    st.error(f"Index not ready: {e}")
    st.markdown("""
**Setup steps**
1. Put PDFs in `data/raw/rbi` and `data/raw/sebi` (or run `python -m ingest.scraper --source rbi --limit 30`)
2. Build the index: `python -m ingest.build_index`
3. Refresh this page
""")
    st.stop()


# ---------------- display helpers (presentation only) ----------------
def direction_name(title: str) -> str:
    """'Reserve Bank of India (Payments Banks – Know Your Customer) Directions, 2025 (...)' -> 'Payments Banks KYC Directions'"""
    m = re.search(r"\(([^()]*?)\s+[–-]\s+Know Your Customer\)", title or "")
    return f"{m.group(1).strip()} KYC Directions" if m else (title or "Source")[:80]


def quote(text: str, limit: int = 900) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + " …"
    text = text.replace("$", r"\$")  # avoid Streamlit's LaTeX rendering of "$"
    return "> " + text


def render(res: dict, show_debug: bool) -> None:
    if res.get("not_found"):
        st.info("🔎 **Not found in the indexed KYC Directions.**\n\n"
                "This assistant only answers from the 10 RBI Know Your Customer Directions it has indexed, "
                "and it says so instead of guessing.\n\n"
                "- Try different wording (RBI terms often help, e.g. *V-CIP*, *periodic updation*, *CDD*).\n"
                "- Topics like interest rates, the repo rate or SEBI rules are outside its scope.\n"
                "- For anything else, please check [rbi.org.in](https://www.rbi.org.in).")
    else:
        st.markdown(res["answer"])
    for w in res.get("warnings", []):
        st.warning(w)
    if res.get("citations"):
        st.markdown("**Sources**")
        for c in res["citations"]:
            page = f" · p. {c['page']}" if c.get("page") else ""
            with st.expander(f"{c['ref']} · {direction_name(c.get('title', ''))} · Para {c.get('para', '?')}{page}"):
                st.markdown(quote(c.get("text", "")))
                meta = " · ".join(x for x in (c.get("circular_no"), c.get("date")) if x)
                if meta:
                    st.caption(meta)
                if c.get("also_in"):
                    n = len(c["also_in"])
                    st.caption(f"Same rule also appears in {n} other Direction{'s' if n > 1 else ''}: "
                               + "; ".join(direction_name(t) for t in c["also_in"]))
                if c.get("url"):
                    st.markdown(f"[Open the official RBI document ↗]({c['url']})")
    if show_debug:
        with st.expander("🔧 Debug"):
            st.json({k: v for k, v in res["debug"].items()})
    secs = res.get("debug", {}).get("total_seconds")
    if secs is not None:
        st.caption(f"⏱ {secs}s · {res['debug'].get('version', '')}")


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    versions = list(VERSIONS)
    version = st.selectbox("Pipeline version", versions, index=versions.index(settings.default_version),
                           format_func=lambda v: f"{v} – {VERSION_NAMES[v]}",
                           help="v6 is the full pipeline. Earlier versions exist to measure what each technique adds.")

    # Filters are shown only when they can change something (more than one value in the index).
    regs_available = sorted({c["regulator"] for c in store.chunks.values()})
    regulators = regs_available
    if len(regs_available) > 1:
        regulators = st.multiselect("Regulator", regs_available, default=regs_available,
                                    help="Leave all selected to let the router decide (v5+).")
    years_known = sorted({int(c["year"]) for c in store.chunks.values() if c["year"]})
    years = None
    if len(years_known) > 1:
        y = st.slider("Document year", years_known[0], years_known[-1], (years_known[0], years_known[-1]))
        if y != (years_known[0], years_known[-1]):
            years = y

    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.history = []

    st.divider()
    st.subheader("How it works")
    st.markdown(
        "1. **Search** the 10 KYC Directions (meaning + keywords).\n"
        "2. **Rerank** the best passages.\n"
        "3. **Check** they are really relevant — otherwise it says *not found*.\n"
        "4. **Answer only from them**, citing each Direction and paragraph."
    )
    st.subheader("Known limitations")
    st.markdown(
        "- Covers **only the RBI KYC Directions** — not loans, interest rates or SEBI rules.\n"
        "- Everyday wording can miss RBI terms (e.g. *video KYC for updating*, *customer refuses*) "
        "and lead to a *not found*.\n"
        "- Long lists may be incomplete — open the cited source.\n"
        "- Runs on free AI services, which are sometimes busy."
    )
    st.caption(f"⚖️ {DISCLAIMER}")
    with st.expander("Advanced"):
        show_debug = st.toggle("Show debug info", value=False)
        st.caption(f"Embeddings: {settings.embed_model}")

# ---------------- header ----------------
st.markdown('<div class="rg-hero"><span class="rg-icon">📜</span>'
            '<div class="rg-title" role="heading" aria-level="1">RegRAG</div></div>', unsafe_allow_html=True)
st.markdown("Ask questions about **RBI Know Your Customer rules** — every answer cites the exact Direction and paragraph.")
st.caption(f"📚 Covers {len(store.docs)} RBI KYC Directions · {len(store.chunks):,} indexed passages · "
           "English, Hindi and Hinglish")

if "history" not in st.session_state:
    st.session_state.history = []

if not st.session_state.history:
    st.markdown("##### Try one of these")
    for row in (EXAMPLES[:2], EXAMPLES[2:]):
        cols = st.columns(2)
        for col, ex in zip(cols, row):
            if col.button(ex, use_container_width=True):
                st.session_state.pending = ex
                st.rerun()

# ---------------- chat ----------------
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render(turn, show_debug)

question = st.chat_input("Ask about KYC: documents, V-CIP, PEPs, small accounts, record keeping…") \
    or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown(THINKING_HTML.format(text="Searching the KYC Directions and writing a cited answer…"),
                          unsafe_allow_html=True)
        try:
            rag = load_pipeline(version)
            regs = regulators if regulators and len(regulators) < len(regs_available) else None
            res = rag.ask(question, regulators=regs, years=years)
        except Exception as e:
            thinking.empty()
            msg = friendly_error(e)
            if msg:  # every provider is rate-limited / out of quota -> friendly, not a stack trace
                st.warning(f"⏳ {msg}")
            else:
                st.error(f"Something went wrong: {e}")
            st.stop()
        thinking.empty()
        render(res, show_debug)
    st.session_state.history.append(res)

st.caption(f"⚖️ {DISCLAIMER} · Sources: Reserve Bank of India KYC Directions (rbi.org.in).")

"""
Streamlit chat UI for the Football Analytics RAG assistant.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# Make src/ importable when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
SESSION_ID = "streamlit_session"

SAMPLE_QUESTIONS = [
    "Which player had the highest xT across all matches?",
    "How did Erling Haaland perform across all his matches this season?",
    "Compare Mohamed Salah and Cole Palmer's attacking contributions.",
    "Which team had the best PPDA (pressing intensity) across all games?",
    "Summarise Arsenal's defensive performance in their recent matches.",
    "Who are the top 3 players by xG this season?",
    "How did Manchester City exploit Arsenal tactically in their match?",
    "Which match had the highest combined xG?",
    "What is Declan Rice's role in Arsenal's pressing system?",
    "How did Manchester United's tactical problems manifest against Tottenham?",
]

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PPA Intelligence | Football Analytics RAG",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS — football-inspired green/dark theme
st.markdown(
    """
<style>
    .main { background-color: #0f1117; }
    .stChatMessage { border-radius: 10px; margin-bottom: 8px; }
    .source-card {
        background-color: #1e2229;
        border-left: 3px solid #00c46a;
        border-radius: 6px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.82em;
    }
    .metric-row { display: flex; gap: 12px; flex-wrap: wrap; }
    .stat-chip {
        background: #1e2229;
        border: 1px solid #2d3139;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 0.78em;
        color: #9aa0b0;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://img.icons8.com/color/96/football2.png",
        width=64,
    )
    st.title("PPA Intelligence")
    st.caption("Football Analytics RAG · Powered by Claude")
    st.divider()

    st.subheader("Sample Questions")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True, key=f"sq_{q[:20]}"):
            st.session_state["prefill"] = q

    st.divider()

    # Knowledge base stats
    st.subheader("Knowledge Base")
    try:
        resp = httpx.get(f"{API_BASE}/stats", timeout=5)
        if resp.status_code == 200:
            s = resp.json()
            st.metric("Total chunks", s["total_chunks"])
            st.caption(f"Model: `{s['embed_model']}`")
        else:
            st.warning("API unreachable")
    except Exception:
        st.warning("Start the API server first:\n`uvicorn src.api.main:app --reload`")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Re-ingest", use_container_width=True):
            with st.spinner("Ingesting…"):
                try:
                    r = httpx.post(f"{API_BASE}/ingest", timeout=60)
                    if r.status_code == 200:
                        st.success(f"✓ {r.json()['chunks_ingested']} chunks")
                    else:
                        st.error(r.text)
                except Exception as e:
                    st.error(str(e))
    with col2:
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.messages = []
            try:
                httpx.delete(f"{API_BASE}/session/{SESSION_ID}", timeout=5)
            except Exception:
                pass
            st.rerun()

# ---------------------------------------------------------------------------
# Source renderer  (defined before first use)
# ---------------------------------------------------------------------------
def _render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 {len(sources)} source(s) retrieved", expanded=False):
        for src in sources:
            chunk_type = src.get("chunk_type", "")
            label = _source_badge(chunk_type)
            date = src.get("date", "")
            player = src.get("player_name", "")
            match_id = src.get("match_id", "")
            similarity = round((1 - src.get("distance", 0)) * 100, 1)

            header = f"{label}"
            if player:
                header += f" · **{player}**"
            if date:
                header += f" · {date}"
            header += f" · similarity {similarity}%"

            st.markdown(
                f'<div class="source-card">{header}<br/><pre style="white-space:pre-wrap;font-size:0.8em;color:#9aa0b0;margin-top:6px">{src["text"][:600]}{"…" if len(src["text"]) > 600 else ""}</pre></div>',
                unsafe_allow_html=True,
            )


def _source_badge(chunk_type: str) -> str:
    badges = {
        "match_summary": "📋 Match Summary",
        "tactical": "🎯 Tactical Analysis",
        "player_performance": "👤 Player Performance",
        "season_profile": "📊 Season Profile",
    }
    return badges.get(chunk_type, f"📄 {chunk_type}")


# ---------------------------------------------------------------------------
# Chat state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------
st.title("⚽ Football Analytics Assistant")
st.caption(
    "Ask me anything about Premier League match data, player stats, xT, xG, tactics, and more."
)

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="⚽" if msg["role"] == "assistant" else "🧑"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            _render_sources(msg["sources"])

# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------
prefill = st.session_state.pop("prefill", None)
user_input = st.chat_input("Ask about players, matches, tactics, or stats…") or prefill

if user_input:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    # Call API
    with st.chat_message("assistant", avatar="⚽"):
        with st.spinner("Analysing…"):
            try:
                resp = httpx.post(
                    f"{API_BASE}/chat",
                    json={"message": user_input, "session_id": SESSION_ID},
                    timeout=60,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data["answer"]
                    sources = data.get("sources", [])
                    st.markdown(answer)
                    _render_sources(sources)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                elif resp.status_code == 503:
                    detail = resp.json().get("detail", resp.text)
                    st.error(f"Service unavailable: {detail}")
                    st.info("Set `ANTHROPIC_API_KEY` in your `.env` file and restart the API server.")
                else:
                    st.error(f"API error {resp.status_code}: {resp.text}")
            except httpx.ConnectError:
                st.error(
                    "Cannot connect to the API server. "
                    "Run `uvicorn src.api.main:app --reload` first."
                )
            except Exception as e:
                st.error(f"Unexpected error: {e}")

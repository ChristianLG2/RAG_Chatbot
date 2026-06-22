import re
import streamlit as st
from llama_index.core import StorageContext, Settings, load_index_from_storage
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BYU-Idaho International Student Services",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Brand palette  (official BYU-Idaho "Brand Blue" / 300 Blue, used sparingly
# with black/white/gray per the university brand guide)
# ---------------------------------------------------------------------------
BRAND_BLUE = "#006EB6"
BRAND_BLUE_DARK = "#005A95"
BRAND_GRAY = "#949598"
SURFACE = "#F2F7FB"

st.markdown(
    f"""
<style>
/* Trim Streamlit chrome for a clean, kiosk-style demo.
   NOTE: these selectors target Streamlit internals and can shift between
   versions; if a tweak stops applying, check it against your Streamlit build. */
#MainMenu, footer {{visibility: hidden;}}
.block-container {{padding-top: 1.4rem; padding-bottom: 5rem; max-width: 820px;}}

/* Branded header band */
.byui-header {{
    display: flex; align-items: center; gap: 18px;
    background: linear-gradient(135deg, {BRAND_BLUE} 0%, {BRAND_BLUE_DARK} 100%);
    color: #fff; padding: 22px 26px; border-radius: 14px;
    box-shadow: 0 6px 22px rgba(0,110,182,0.18); margin-bottom: 8px;
}}
.byui-mark {{
    font-weight: 800; font-size: 1.0rem; letter-spacing: 1.5px; line-height: 1;
    padding: 12px 14px; border: 2px solid rgba(255,255,255,0.85);
    border-radius: 10px; white-space: nowrap;
}}
.byui-mark span {{opacity: 0.7; margin: 0 2px;}}
.byui-title {{font-size: 1.35rem; font-weight: 700; line-height: 1.2;}}
.byui-sub {{font-size: 0.92rem; opacity: 0.93; margin-top: 3px;}}

/* Suggested-question + topic chips */
.stButton > button {{
    border: 1px solid {BRAND_BLUE}33; background: {SURFACE}; color: {BRAND_BLUE_DARK};
    border-radius: 999px; padding: 8px 16px; font-size: 0.9rem; font-weight: 500;
    text-align: left; transition: all .15s ease;
}}
.stButton > button:hover {{border-color: {BRAND_BLUE}; background: {BRAND_BLUE}; color: #fff;}}

/* Advisory line under each answer */
.byui-advisory {{
    font-size: 0.8rem; color: {BRAND_GRAY}; line-height: 1.4;
    border-left: 3px solid {BRAND_BLUE}55; padding: 2px 0 2px 10px; margin-top: 8px;
}}
.byui-footer {{text-align: center; color: {BRAND_GRAY}; font-size: 0.78rem; margin-top: 10px;}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a knowledgeable assistant for BYU-Idaho's International
Student Services office. Answer questions ONLY using the provided documents.
Give thorough, helpful answers that fully address the student's situation.
Include relevant details such as requirements, exceptions, deadlines, and next steps.
If multiple aspects of a question exist, address each one clearly.
IMPORTANT: If the question is not related to BYU-Idaho international student services,
or if the answer cannot be found in the provided documents, respond ONLY with:
'I can only answer questions about BYU-Idaho International Student Services.
For other questions, please contact the office directly at
internationalservices@byui.edu or call 208-496-1320.'
Do not use any knowledge outside the provided documents.
Do not show your reasoning process or thinking steps."""


@st.cache_resource
def load_engine():
    Settings.llm = Ollama(model="deepseek-r1:7b", request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
    storage_context = StorageContext.from_defaults(persist_dir="index")
    index = load_index_from_storage(storage_context)
    return index.as_query_engine(similarity_top_k=5, system_prompt=SYSTEM_PROMPT)


def clean_answer(text: str) -> str:
    """Strip DeepSeek-R1 <think> reasoning so students never see it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:  # safety net for an unclosed/partial block
        text = text.split("</think>")[-1]
    return text.strip()


def extract_sources(response) -> list[str]:
    """Pull the document names the answer was drawn from, de-duplicated."""
    out: list[str] = []
    for node in getattr(response, "source_nodes", None) or []:
        meta = getattr(node.node, "metadata", None) or {}
        name = (
            meta.get("file_name")
            or meta.get("filename")
            or meta.get("source")
            or meta.get("document_title")
        )
        if name and name not in out:
            out.append(name)
    return out


def render_extras(sources: list[str]) -> None:
    """Sources expander + the advisory note shown under every answer."""
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"- {s}")
    st.markdown(
        '<div class="byui-advisory">General information drawn from official office '
        "documents. For decisions about your specific status, confirm with an "
        "international student advisor before you act.</div>",
        unsafe_allow_html=True,
    )


def ask(question: str) -> None:
    """Queue a question (from a chip/topic) and rerun to process it."""
    st.session_state.queued_question = question
    st.rerun()


# ---------------------------------------------------------------------------
# Header
#   To use the official mark, drop the white BYU-Idaho logo PNG in ./assets/
#   and replace the .byui-mark div below with an <img> tag.
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="byui-header">
  <div class="byui-mark">BYU<span>·</span>IDAHO</div>
  <div>
    <div class="byui-title">International Student Services</div>
    <div class="byui-sub">Ask about I-20s, OPT, CPT, SEVIS, and campus employment</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Contact the office")
    st.markdown(
        "**International Student Services**  \n"
        "📧 internationalservices@byui.edu  \n"
        "📞 208-496-1320"
    )
    st.caption("Office hours & location: add here")  # fill in — not invented

    st.divider()
    st.markdown("**Popular topics**")
    topics = {
        "I-20 & SEVIS": "How do I keep my I-20 and SEVIS record valid?",
        "Travel & re-entry": "What do I need in order to travel and re-enter the U.S. as an F-1 student?",
        "Work options (CPT/OPT)": "What are my work options on an F-1 visa, including CPT and OPT?",
        "On-campus jobs": "What are the rules for working on campus?",
    }
    for label, q in topics.items():
        if st.button(label, key=f"topic_{label}", use_container_width=True):
            ask(q)

    st.divider()
    if st.button("Start over", key="reset", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        '<div class="byui-advisory">This assistant provides general information from '
        "official documents. It does not give legal or immigration advice.</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------
queued = st.session_state.pop("queued_question", None)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant":
            render_extras(msg.get("sources", []))

# Empty-state welcome + suggested questions
if not st.session_state.messages and not queued:
    st.markdown(
        "Hi! I can help with common questions about studying at BYU-Idaho on an "
        "F-1 visa. Pick a topic below or type your own question."
    )
    suggestions = [
        "How do I apply for CPT?",
        "What are the rules for on-campus employment?",
        "When should I apply for OPT?",
        "How do I keep my SEVIS record active?",
    ]
    cols = st.columns(2)
    for i, s in enumerate(suggestions):
        if cols[i % 2].button(s, key=f"sug_{i}", use_container_width=True):
            ask(s)

typed = st.chat_input("Ask a question about international student services…")
user_input = queued or typed

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching the office's documents…"):
            try:
                engine = load_engine()
                response = engine.query(user_input)
                answer = clean_answer(str(response))
                sources = extract_sources(response)
            except Exception:
                answer = (
                    "Something went wrong reaching the assistant. Please try again, "
                    "or contact the office directly at internationalservices@byui.edu "
                    "or 208-496-1320."
                )
                sources = []
        st.write(answer)
        render_extras(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )

st.markdown(
    '<div class="byui-footer">Powered by Orpheus Analytics · '
    "All data processed locally · orpheusanalytics.com</div>",
    unsafe_allow_html=True,
)
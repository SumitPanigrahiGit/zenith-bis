"""
app.py — Team Zenith Streamlit UI
Team Leader: Sumit Panigrahi

Run: streamlit run app.py
"""

import json
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag_pipeline import BISRAGEngine

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BIS Standards Finder | Team Zenith",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1a3c5e; margin-bottom: 0; }
    .sub-header  { font-size: 1rem; color: #555; margin-top: 0; }
    .card        { background: #f0f6ff; border-left: 5px solid #1a3c5e; padding: 1rem 1.2rem;
                   margin: 0.5rem 0; border-radius: 6px; }
    .tag-high    { background: #e74c3c; color: white; padding: 2px 8px; border-radius: 4px;
                   font-size: 0.75rem; font-weight: bold; }
    .tag-medium  { background: #f39c12; color: white; padding: 2px 8px; border-radius: 4px;
                   font-size: 0.75rem; font-weight: bold; }
    .tag-low     { background: #27ae60; color: white; padding: 2px 8px; border-radius: 4px;
                   font-size: 0.75rem; font-weight: bold; }
    .latency     { font-size: 0.8rem; color: #888; }
    .footer      { text-align: center; color: #aaa; font-size: 0.75rem; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🏗️ BIS Standards Recommendation Engine</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Team Zenith · Leader: Sumit Panigrahi · AI-Powered RAG for Building Materials Compliance</p>', unsafe_allow_html=True)
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    pdf_path = st.text_input("PDF Path", value="data/BIS_SP21_Building_Materials.pdf")
    provider = st.selectbox("LLM Provider", ["anthropic", "openai", "ollama"], index=0)
    top_k = st.slider("Top-K Standards", min_value=3, max_value=5, value=5)
    force_rebuild = st.checkbox("Force Rebuild Index", value=False)
    st.divider()
    st.markdown("**About**\n\nThis tool helps Indian MSEs identify applicable BIS standards from the SP 21 handbook using RAG.")

# ── Load Engine ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading RAG engine...")
def load_engine(pdf, prov, rebuild):
    config = {"llm_provider": prov, "top_k_rerank": 5}
    engine = BISRAGEngine(config=config)
    if Path(pdf).exists():
        engine.ingest(pdf, force_rebuild=rebuild)
    return engine

engine = load_engine(pdf_path, provider, force_rebuild)

# ── Query Interface ────────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_area(
        "📝 Describe your product:",
        placeholder="e.g. Ordinary Portland Cement for structural concrete in high-rise buildings",
        height=100
    )
with col2:
    st.write("")
    st.write("")
    run = st.button("🔍 Find Standards", type="primary", use_container_width=True)

# ── Sample Queries ─────────────────────────────────────────────────────────────
with st.expander("💡 Sample queries"):
    samples = [
        "Fly ash bricks for load-bearing walls",
        "Mild steel bars for RCC construction",
        "Coarse aggregates for concrete mixing",
        "Portland Pozzolana Cement for plastering",
        "Ready-mix concrete for bridge foundations",
    ]
    for s in samples:
        if st.button(s, key=s):
            query = s
            run = True

# ── Results ────────────────────────────────────────────────────────────────────
if run and query.strip():
    with st.spinner("Searching BIS standards..."):
        result = engine.query(query.strip())

    st.success(f"Found **{len(result['standards'])}** relevant standards in **{result['latency_seconds']}s**")

    if result.get("summary"):
        st.info(f"**Compliance Note:** {result['summary']}")

    st.subheader("📋 Recommended Standards")
    for std in result["standards"]:
        rel = std.get("relevance", "Medium")
        tag_class = f"tag-{rel.lower()}"
        st.markdown(f"""
<div class="card">
  <strong>{std.get('standard_id','')}</strong>
  &nbsp;<span class="{tag_class}">{rel}</span><br/>
  <em>{std.get('title','')}</em><br/>
  <small>📌 {std.get('rationale','')}</small>
</div>
""", unsafe_allow_html=True)

    with st.expander("🔎 Raw JSON output"):
        st.json({
            "id": "sample",
            "retrieved_standards": result["retrieved_standards"],
            "latency_seconds": result["latency_seconds"]
        })

elif run:
    st.warning("Please enter a product description.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="footer">Team Zenith · BIS Standards Hackathon 2026 · Built with ❤️ using RAG + Claude</p>', unsafe_allow_html=True)

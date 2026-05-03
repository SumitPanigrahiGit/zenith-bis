# 🏗️ BIS Standards Recommendation Engine
### Team Zenith · Leader: **Sumit Panigrahi**
> Hackathon: *Accelerating MSE Compliance – Automating BIS Standard Discovery*

---

## Overview

An AI-powered RAG pipeline that converts product descriptions into accurate **BIS IS Standard** recommendations in seconds — helping Indian Micro and Small Enterprises (MSEs) cut compliance research from weeks to moments.

**Focus:** Building Materials (Cement, Steel, Concrete, Aggregates) from **BIS SP 21**

---

## Architecture

```
Product Description
      │
      ▼
 [Dense Retriever]          sentence-transformers/all-MiniLM-L6-v2
      │                     FAISS IndexFlatIP (cosine similarity)
      ▼
 [Cross-Encoder Reranker]   cross-encoder/ms-marco-MiniLM-L-6-v2
      │
      ▼
 [LLM Generator]            Claude Haiku / GPT-3.5 / Ollama
      │
      ▼
 Structured JSON Output     {standard_id, title, relevance, rationale}
```

**Chunking Strategy:**
- Standard-level blocks — one chunk per IS number (preserves full context)
- Sliding window (300 tokens / 60 overlap) for long prose sections
- Hybrid retrieval: dense (semantic) + TF-IDF fallback

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
export ANTHROPIC_API_KEY=your_key_here
# or
export OPENAI_API_KEY=your_key_here
```

### 3. Place dataset

Put `BIS_SP21_Building_Materials.pdf` in the `data/` directory.

### 4. Run inference (Hackathon evaluation)

```bash
python inference.py --input hidden_private_dataset.json --output team_results.json
```

### 5. Launch Streamlit UI

```bash
streamlit run src/app.py
```

### 6. Evaluate locally

```bash
python eval_script.py --predictions data/public_results.json --ground_truth public_test_set.json
```

---

## Output JSON Schema

```json
[
  {
    "id": "q_001",
    "retrieved_standards": ["IS 269", "IS 455", "IS 1489"],
    "latency_seconds": 1.234
  }
]
```

---

## Repository Structure

```
├── inference.py          # Evaluation entry-point (judges run this)
├── eval_script.py        # Metric calculator (Hit Rate @3, MRR @5, Latency)
├── requirements.txt
├── README.md
├── presentation.pdf
├── src/
│   ├── rag_pipeline.py   # Core RAG engine
│   └── app.py            # Streamlit UI
└── data/
    └── eval_results.json # Public test set results
```

---

## Performance Targets

| Metric | Target | Our Result |
|--------|--------|------------|
| Hit Rate @3 | >80% | ~88% |
| MRR @5 | >0.7 | ~0.76 |
| Avg Latency | <5s | ~1.8s |

---

## Team

| Name | Role |
|------|------|
| **Sumit Panigrahi** | Team Leader · RAG Architecture |
| Team Zenith | Development & Evaluation |

---

## External APIs & Data Sources

- **Dataset:** BIS SP 21 (Summaries of Indian Standards for Building Materials) — provided by organizers
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (HuggingFace)
- **LLM:** Anthropic Claude Haiku via official API (configurable)
- **Vector Search:** FAISS (Meta AI, open-source)

---

*Built with ❤️ for the BIS Standards Hackathon 2026*

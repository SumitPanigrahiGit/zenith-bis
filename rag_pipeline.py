"""
Team Zenith - BIS Standards RAG Pipeline
Team Leader: Sumit Panigrahi
"""

import os
import json
import time
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Document Loader & Chunker
# ─────────────────────────────────────────────

class BISDocumentChunker:
    """
    Hybrid chunking strategy:
      1. Standard-level chunks  – one chunk per IS number block
      2. Sliding-window overlap – 200-token windows with 50-token overlap
         over continuous prose sections (for tables, scope text, etc.)
    """

    def __init__(self, chunk_size: int = 300, overlap: int = 60):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def load_and_chunk(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Parse PDF and return list of chunk dicts."""
        try:
            import pdfplumber
        except ImportError:
            raise ImportError("pdfplumber not installed. Run: pip install pdfplumber")

        chunks = []
        with pdfplumber.open(pdf_path) as pdf:
            full_text = ""
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                full_text += page_text + "\n"

        # Split on IS standard headers, e.g. "IS 269 :", "IS 383:"
        standard_blocks = re.split(r"(?=\bIS\s+\d+[\s:–-])", full_text)

        for block in standard_blocks:
            block = block.strip()
            if not block:
                continue

            # Extract IS number
            match = re.match(r"(IS\s+\d+[\w\s]*?)[\s:–-]", block)
            standard_id = match.group(1).strip() if match else "Unknown"

            # Standard-level chunk
            words = block.split()
            if len(words) <= self.chunk_size:
                chunks.append({
                    "id": f"{standard_id}_full",
                    "standard_id": standard_id,
                    "text": block,
                    "chunk_type": "standard_block"
                })
            else:
                # Sliding window for long blocks
                for i in range(0, len(words), self.chunk_size - self.overlap):
                    window = words[i: i + self.chunk_size]
                    chunks.append({
                        "id": f"{standard_id}_chunk_{i}",
                        "standard_id": standard_id,
                        "text": " ".join(window),
                        "chunk_type": "sliding_window"
                    })

        logger.info(f"Created {len(chunks)} chunks from {pdf_path}")
        return chunks


# ─────────────────────────────────────────────
# Embedding & Vector Store
# ─────────────────────────────────────────────

class VectorStore:
    """
    In-memory FAISS vector store with sentence-transformers embeddings.
    Falls back to TF-IDF BM25-style retrieval if FAISS is unavailable.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.chunks: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self._load_model()

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            self.use_st = True
            logger.info("SentenceTransformer loaded.")
        except ImportError:
            logger.warning("sentence-transformers not found. Using TF-IDF fallback.")
            self.model = None
            self.use_st = False

    def build_index(self, chunks: List[Dict]):
        """Embed all chunks and build FAISS index."""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        if self.use_st:
            self.embeddings = self.model.encode(texts, show_progress_bar=True, batch_size=64)
            try:
                import faiss
                dim = self.embeddings.shape[1]
                self.index = faiss.IndexFlatIP(dim)
                # Normalize for cosine similarity
                norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
                normed = self.embeddings / (norms + 1e-9)
                self.index.add(normed.astype(np.float32))
                self.use_faiss = True
                logger.info(f"FAISS index built with {len(chunks)} vectors.")
            except ImportError:
                logger.warning("FAISS not found. Using numpy dot-product search.")
                self.use_faiss = False
        else:
            self._build_tfidf(texts)

    def _build_tfidf(self, texts: List[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf.fit_transform(texts)
        self.use_faiss = False
        logger.info("TF-IDF index built.")

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        if self.use_st:
            query_emb = self.model.encode([query])
            if self.use_faiss:
                import faiss
                q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
                scores, indices = self.index.search(q_norm.astype(np.float32), top_k)
                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx < len(self.chunks):
                        results.append({**self.chunks[idx], "score": float(score)})
                return results
            else:
                sims = np.dot(self.embeddings, query_emb.T).flatten()
                top_idx = np.argsort(sims)[::-1][:top_k]
                return [{**self.chunks[i], "score": float(sims[i])} for i in top_idx]
        else:
            from sklearn.metrics.pairwise import cosine_similarity
            q_vec = self.tfidf.transform([query])
            sims = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
            top_idx = np.argsort(sims)[::-1][:top_k]
            return [{**self.chunks[i], "score": float(sims[i])} for i in top_idx]

    def save(self, path: str):
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "embeddings": self.embeddings}, f)
        logger.info(f"Index saved to {path}")

    def load(self, path: str):
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.embeddings = data["embeddings"]
        if self.use_st and self.embeddings is not None:
            try:
                import faiss
                dim = self.embeddings.shape[1]
                self.index = faiss.IndexFlatIP(dim)
                norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
                normed = self.embeddings / (norms + 1e-9)
                self.index.add(normed.astype(np.float32))
                self.use_faiss = True
            except ImportError:
                self.use_faiss = False
        logger.info(f"Index loaded from {path}")


# ─────────────────────────────────────────────
# Reranker (Cross-Encoder)
# ─────────────────────────────────────────────

class CrossEncoderReranker:
    """Optional cross-encoder reranking for improved precision."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)
            self.available = True
        except Exception:
            self.available = False
            logger.warning("Cross-encoder not available. Skipping reranking.")

    def rerank(self, query: str, candidates: List[Dict], top_k: int = 5) -> List[Dict]:
        if not self.available or not candidates:
            return candidates[:top_k]
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        reranked = [{**c, "rerank_score": float(s)} for c, s in ranked[:top_k]]
        return reranked


# ─────────────────────────────────────────────
# LLM Generator
# ─────────────────────────────────────────────

class BISStandardsGenerator:
    """
    Generates structured standard recommendations using an LLM.
    Supports: Anthropic Claude, OpenAI, or local Ollama.
    """

    SYSTEM_PROMPT = """You are a BIS (Bureau of Indian Standards) compliance expert specializing in
building materials. Given a product description and relevant context from the BIS SP 21 handbook,
recommend the most applicable IS standards.

Always respond in strict JSON format:
{
  "standards": [
    {
      "standard_id": "IS XXXX",
      "title": "...",
      "relevance": "High/Medium/Low",
      "rationale": "One concise sentence explaining why this standard applies."
    }
  ],
  "summary": "Brief overall compliance note for the product."
}

Rules:
- Only recommend standards that appear in the provided context.
- Do NOT invent or hallucinate standard numbers.
- Return top 3-5 standards ordered by relevance.
- If context is insufficient, say so in the summary field.
"""

    def __init__(self, provider: str = "anthropic", model: str = None):
        self.provider = provider
        self.model = model or self._default_model(provider)

    def _default_model(self, provider: str) -> str:
        defaults = {
            "anthropic": "claude-3-haiku-20240307",
            "openai": "gpt-3.5-turbo",
            "ollama": "mistral"
        }
        return defaults.get(provider, "claude-3-haiku-20240307")

    def generate(self, query: str, context_chunks: List[Dict]) -> Dict[str, Any]:
        context_text = "\n\n---\n\n".join(
            f"[{c['standard_id']}]\n{c['text'][:500]}" for c in context_chunks
        )
        user_prompt = f"""Product Description: {query}

Relevant BIS Standards Context:
{context_text}

Provide recommendations."""

        if self.provider == "anthropic":
            return self._call_anthropic(user_prompt)
        elif self.provider == "openai":
            return self._call_openai(user_prompt)
        elif self.provider == "ollama":
            return self._call_ollama(user_prompt)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def _call_anthropic(self, user_prompt: str) -> Dict:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self.SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}]
        )
        return self._parse_response(response.content[0].text)

    def _call_openai(self, user_prompt: str) -> Dict:
        import openai
        client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            max_tokens=1024
        )
        return self._parse_response(response.choices[0].message.content)

    def _call_ollama(self, user_prompt: str) -> Dict:
        import requests
        payload = {
            "model": self.model,
            "prompt": self.SYSTEM_PROMPT + "\n\n" + user_prompt,
            "stream": False,
            "format": "json"
        }
        resp = requests.post("http://localhost:11434/api/generate", json=payload)
        return self._parse_response(resp.json()["response"])

    def _parse_response(self, text: str) -> Dict:
        try:
            # Strip markdown code fences if present
            clean = re.sub(r"```json\s*|\s*```", "", text).strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            logger.warning("JSON parse failed; returning raw text.")
            return {"standards": [], "summary": text}


# ─────────────────────────────────────────────
# Main RAG Engine
# ─────────────────────────────────────────────

class BISRAGEngine:
    """
    End-to-end pipeline:
      Query → Retriever → Reranker → LLM → Structured Output
    """

    INDEX_CACHE = "data/vector_index.pkl"

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.chunker = BISDocumentChunker(
            chunk_size=cfg.get("chunk_size", 300),
            overlap=cfg.get("overlap", 60)
        )
        self.store = VectorStore(
            model_name=cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        )
        self.reranker = CrossEncoderReranker()
        self.generator = BISStandardsGenerator(
            provider=cfg.get("llm_provider", "anthropic"),
            model=cfg.get("llm_model", None)
        )
        self.top_k_retrieve = cfg.get("top_k_retrieve", 15)
        self.top_k_rerank = cfg.get("top_k_rerank", 5)

    def ingest(self, pdf_path: str, force_rebuild: bool = False):
        """Load PDF, chunk, embed, and save index."""
        os.makedirs("data", exist_ok=True)
        if not force_rebuild and Path(self.INDEX_CACHE).exists():
            logger.info("Loading cached index...")
            self.store.load(self.INDEX_CACHE)
        else:
            logger.info("Building index from PDF...")
            chunks = self.chunker.load_and_chunk(pdf_path)
            self.store.build_index(chunks)
            self.store.save(self.INDEX_CACHE)

    def query(self, product_description: str) -> Dict[str, Any]:
        """Run full RAG pipeline for one query. Returns result dict."""
        t0 = time.time()

        # Step 1: Dense retrieval
        candidates = self.store.search(product_description, top_k=self.top_k_retrieve)

        # Step 2: Cross-encoder reranking
        top_chunks = self.reranker.rerank(product_description, candidates, top_k=self.top_k_rerank)

        # Step 3: LLM generation
        llm_result = self.generator.generate(product_description, top_chunks)

        latency = round(time.time() - t0, 4)

        # Deduplicate and extract standard IDs
        seen = set()
        standards_out = []
        for s in llm_result.get("standards", []):
            sid = s.get("standard_id", "").strip()
            if sid and sid not in seen:
                seen.add(sid)
                standards_out.append(s)

        return {
            "query": product_description,
            "standards": standards_out,
            "summary": llm_result.get("summary", ""),
            "retrieved_standards": [s["standard_id"] for s in standards_out],
            "latency_seconds": latency
        }

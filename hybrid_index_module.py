"""
RAMARA Tier 2: Hybrid Dense-Sparse Storage, Section-Weighted RRF, and CRAG Gating.

Mathematical Specifications:
- Dense Vector Store: ChromaDB (cosine space) with BAAI/bge-small-en-v1.5 embeddings.
- Sparse Lexical Index: Rank-BM25 (BM25Okapi).
- Equation 1 (Section-Weighted Hybrid Reciprocal Rank Fusion):
    RRF(q, c) = alpha(c) * [ 1 / (60 + r_dense(q, c)) + 1 / (60 + r_bm25(q, c)) ]
    where alpha(c) = 1.25 for Limitation/Discussion sections, and 1.00 otherwise.
- Equation 2 (Corrective RAG Confidence Gating):
    s_i = 0.65 * sim_dense + 0.35 * lexical_overlap
    Actions:
      * CORRECT   (s_i >= 0.40): retain full chunk
      * AMBIGUOUS (0.18 <= s_i < 0.40): sentence-decompose and retain relevant sentences
      * INCORRECT (s_i < 0.18): discard chunk
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ingestion_module import (
    DEFAULT_DATA_DIR,
    DEFAULT_DB_PATH,
    get_connection,
    list_chunks,
    sanitize_text,
)

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None


logger = logging.getLogger("ramara.hybrid_index")

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
DEFAULT_INDEX_DIR = DEFAULT_DATA_DIR / "chroma_index"
COLLECTION_NAME = "ramara_imrad_chunks"

# Equation 1 constants
RRF_K = 60
ALPHA_LIMITATION = 1.25
ALPHA_DEFAULT = 1.00
LIMITATION_SECTION_ALIASES = frozenset(
    {"limitation", "limitations", "discussion", "limitation/discussion"}
)

# Equation 2 constants
CRAG_WEIGHT_DENSE = 0.65
CRAG_WEIGHT_LEXICAL = 0.35
CRAG_THRESHOLD_CORRECT = 0.40
CRAG_THRESHOLD_AMBIGUOUS = 0.18

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "has", "have", "how", "in", "into", "is", "it", "its",
        "of", "on", "or", "that", "the", "their", "these", "this", "to", "was",
        "we", "were", "what", "when", "where", "which", "who", "why", "with",
    }
)


def tokenize_text(text: str, remove_stopwords: bool = True) -> List[str]:
    """Lowercase alphanumeric tokenizer optimized for technical academic prose."""
    cleaned = sanitize_text(text).lower()
    tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)?", cleaned)
    if not remove_stopwords:
        return tokens
    filtered = [tok for tok in tokens if len(tok) > 1 and tok not in STOPWORDS]
    return filtered if filtered else tokens


def get_section_alpha(section_type: str) -> float:
    """Return Equation 1 section weight alpha(c): 1.25 for Limitation/Discussion, 1.00 otherwise."""
    normalized = (section_type or "").strip().lower()
    if normalized in LIMITATION_SECTION_ALIASES:
        return ALPHA_LIMITATION
    return ALPHA_DEFAULT


def compute_weighted_rrf(
    r_dense: int,
    r_bm25: int,
    section_type: str,
    k: int = RRF_K,
) -> float:
    """
    Equation 1: Section-Weighted Hybrid Reciprocal Rank Fusion.
    RRF(q, c) = alpha(c) * [ 1 / (60 + r_dense(q, c)) + 1 / (60 + r_bm25(q, c)) ]
    """
    if r_dense < 1 or r_bm25 < 1:
        raise ValueError("Dense and BM25 ranks must be 1-based positive integers.")
    alpha = get_section_alpha(section_type)
    return float(alpha * ((1.0 / (k + r_dense)) + (1.0 / (k + r_bm25))))


def compute_lexical_overlap(query: str, chunk_text: str) -> float:
    """
    Compute lexical overlap ratio in [0.0, 1.0] measuring the proportion of unique
    meaningful query terms covered in the candidate chunk (including stem prefix match).
    """
    q_tokens = set(tokenize_text(query, remove_stopwords=True))
    if not q_tokens:
        return 0.0
    c_tokens = set(tokenize_text(chunk_text, remove_stopwords=True))
    if not c_tokens:
        return 0.0

    matched = 0
    for q_tok in q_tokens:
        if q_tok in c_tokens:
            matched += 1
        elif len(q_tok) >= 5 and any(c_tok.startswith(q_tok[:5]) for c_tok in c_tokens):
            matched += 1
    return float(min(1.0, matched / len(q_tokens)))


def decompose_and_filter_sentences(
    chunk_text: str,
    query: str,
    max_sentences: int = 2,
) -> str:
    """
    Sentence-level knowledge strip extraction for CRAG AMBIGUOUS chunks.
    Splits a chunk into sentences and retains the highest-relevance strips.
    """
    cleaned = sanitize_text(chunk_text)
    if not cleaned:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if len(sentences) <= 1:
        return cleaned

    scored: List[Tuple[float, int, str]] = []
    q_tokens = set(tokenize_text(query, remove_stopwords=True))
    for idx, sent in enumerate(sentences):
        overlap = compute_lexical_overlap(query, sent)
        s_tokens = tokenize_text(sent, remove_stopwords=True)
        density = (
            sum(1 for t in s_tokens if t in q_tokens) / max(1, len(s_tokens))
            if q_tokens
            else 0.0
        )
        # Prefer sentences containing limitation/evidence markers when scores tie.
        evidence_bonus = 0.05 if re.search(
            r"\b(limitation|gap|method|result|evaluat|citation|hallucinat|cost|hardware)\b",
            sent,
            re.IGNORECASE,
        ) else 0.0
        scored.append((overlap + 0.5 * density + evidence_bonus, idx, sent))

    scored.sort(key=lambda item: (-item[0], item[1]))
    top_selected = sorted(scored[: max(1, max_sentences)], key=lambda item: item[1])
    return " ".join(sent for _, _, sent in top_selected)


def evaluate_crag_gate(
    sim_dense: float,
    lexical_overlap: float,
    chunk_text: str,
    query: str,
) -> Dict[str, Any]:
    """
    Equation 2: Corrective RAG (CRAG) Confidence Gating.
    Confidence s_i = 0.65 * sim_dense + 0.35 * lexical_overlap.
    Actions:
      - CORRECT   (s_i >= 0.40): retain full chunk
      - AMBIGUOUS (0.18 <= s_i < 0.40): sentence-decompose
      - INCORRECT (s_i < 0.18): discard
    """
    sim_clamped = max(0.0, min(1.0, float(sim_dense)))
    lex_clamped = max(0.0, min(1.0, float(lexical_overlap)))
    confidence = round(
        (CRAG_WEIGHT_DENSE * sim_clamped) + (CRAG_WEIGHT_LEXICAL * lex_clamped), 6
    )

    if confidence >= CRAG_THRESHOLD_CORRECT:
        return {
            "confidence_score": confidence,
            "action": "CORRECT",
            "retained": True,
            "refined_text": sanitize_text(chunk_text),
        }
    if confidence >= CRAG_THRESHOLD_AMBIGUOUS:
        return {
            "confidence_score": confidence,
            "action": "AMBIGUOUS",
            "retained": True,
            "refined_text": decompose_and_filter_sentences(chunk_text, query),
        }
    return {
        "confidence_score": confidence,
        "action": "INCORRECT",
        "retained": False,
        "refined_text": "",
    }


class BGEEmbeddingEngine:
    """
    Dense embedding engine targeting BAAI/bge-small-en-v1.5 (384-dim unit vectors).

    Loading priority (all 100% FOSS, CPU-compatible):
    1. SentenceTransformers ("BAAI/bge-small-en-v1.5") if installed & available.
    2. FastEmbed ONNX ("BAAI/bge-small-en-v1.5") for low-RAM CPU inference.
    3. Deterministic offline 384-dim semantic hashed n-gram projection fallback so
       the system remains 100% functional in offline or low-memory environments.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        prefer_offline_fallback: bool = False,
    ) -> None:
        self.model_name = model_name
        self.dim = EMBEDDING_DIM
        self.backend_mode = "offline-deterministic-384d"
        self._st_model = None
        self._fastembed_model = None

        if not prefer_offline_fallback:
            self._initialize_neural_backend()

    def _initialize_neural_backend(self) -> None:
        # Option 1: sentence-transformers (if installed)
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(self.model_name, device="cpu")
            self.backend_mode = f"sentence-transformers:{self.model_name}"
            return
        except Exception as exc:
            logger.debug("SentenceTransformer backend not used: %s", exc)

        # Option 2: fastembed ONNX CPU runtime (lightweight for 8 GB RAM laptops)
        try:
            from fastembed import TextEmbedding  # type: ignore

            self._fastembed_model = TextEmbedding(model_name=self.model_name)
            self.backend_mode = f"fastembed-onnx:{self.model_name}"
            return
        except Exception as exc:
            logger.info(
                "Neural BGE backend unavailable (%s); activating deterministic offline 384d fallback.",
                exc,
            )

    def _encode_offline_single(self, text: str) -> np.ndarray:
        """
        Deterministic 384-dim unit-normalized feature hashing over word unigrams,
        bigrams, and character trigrams to preserve lexical and morphological similarity.
        """
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_text(text, remove_stopwords=True)
        if not tokens:
            vec[0] = 1.0
            return vec

        features: List[Tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 5:
                features.append((f"p:{tok[:5]}", 1.25))
            # Character 4-grams capture morphology (e.g., hallucination / hallucinate).
            padded = f"<{tok}>"
            for i in range(max(0, len(padded) - 3)):
                features.append((f"c:{padded[i:i + 4]}", 0.45))

        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.1))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "little")
            idx = raw_int % self.dim
            sign = 1.0 if ((raw_int >> 16) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        """Encode one or more texts into L2-normalized 384-dimensional vectors."""
        cleaned = [sanitize_text(t) for t in texts]
        if not cleaned:
            return []

        if self._st_model is not None:
            embs = self._st_model.encode(cleaned, normalize_embeddings=True)
            return [np.asarray(e, dtype=np.float32).tolist() for e in embs]

        if self._fastembed_model is not None:
            embs = list(self._fastembed_model.embed(cleaned))
            normalized: List[List[float]] = []
            for e in embs:
                arr = np.asarray(e, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 1e-12:
                    arr = arr / norm
                normalized.append(arr.tolist())
            return normalized

        return [self._encode_offline_single(text).tolist() for text in cleaned]

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity in [0.0, 1.0] between two texts."""
        vecs = self.encode([text_a, text_b])
        va = np.asarray(vecs[0], dtype=np.float32)
        vb = np.asarray(vecs[1], dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom <= 1e-12:
            return 0.0
        sim = float(np.dot(va, vb) / denom)
        return max(0.0, min(1.0, sim))


class _SimpleBM25Fallback:
    """Minimal BM25Okapi fallback if rank_bm25 is unavailable."""

    def __init__(self, tokenized_corpus: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = tokenized_corpus
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_corpus)
        self.avgdl = (
            sum(len(doc) for doc in tokenized_corpus) / max(1, self.n_docs)
        )
        self.df: Dict[str, int] = {}
        for doc in tokenized_corpus:
            for token in set(doc):
                self.df[token] = self.df.get(token, 0) + 1

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for idx, doc in enumerate(self.corpus):
            doc_len = len(doc)
            if doc_len == 0:
                continue
            tf_map: Dict[str, int] = {}
            for tok in doc:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            total = 0.0
            for q_tok in query_tokens:
                freq = tf_map.get(q_tok, 0)
                if freq == 0:
                    continue
                df = self.df.get(q_tok, 0)
                idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / max(1e-6, self.avgdl)))
                total += idf * ((freq * (self.k1 + 1.0)) / denom)
            scores[idx] = total
        return scores


class HybridRetrieverIndex:
    """
    RAMARA Tier 2 Hybrid Dense-Sparse Index combining:
    - Persistent ChromaDB cosine collection (BAAI/bge-small-en-v1.5)
    - Rank-BM25 (BM25Okapi) sparse lexical index
    - Equation 1 Section-Weighted RRF
    - Equation 2 CRAG Confidence Gating
    """

    def __init__(
        self,
        db_path: Union[str, Path] = DEFAULT_DB_PATH,
        index_dir: Union[str, Path] = DEFAULT_INDEX_DIR,
        embedding_engine: Optional[BGEEmbeddingEngine] = None,
        prefer_offline_fallback: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_engine = embedding_engine or BGEEmbeddingEngine(
            prefer_offline_fallback=prefer_offline_fallback
        )

        self._chroma_client = None
        self._collection = None
        self._memory_vectors: Dict[str, np.ndarray] = {}
        self._chunks_cache: List[Dict[str, Any]] = []
        self._bm25 = None

        self._init_vector_store()

    def _init_vector_store(self) -> None:
        if chromadb is None:
            logger.warning("chromadb not installed; using in-memory cosine vector fallback.")
            return
        try:
            self._chroma_client = chromadb.PersistentClient(path=str(self.index_dir))
            self._collection = self._chroma_client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL_NAME},
            )
        except Exception as exc:
            logger.warning("ChromaDB initialization fell back to in-memory store: %s", exc)
            self._chroma_client = None
            self._collection = None

    def sync_from_sqlite(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """
        Synchronize ChromaDB dense vectors and BM25 sparse index with SQLite chunks.
        Also removes orphaned vectors when papers are deleted via ON DELETE CASCADE.
        """
        chunks = list_chunks(self.db_path)
        self._chunks_cache = chunks

        if not chunks:
            self._bm25 = None
            self._memory_vectors.clear()
            if self._collection is not None:
                try:
                    existing = self._collection.get(include=[])
                    if existing and existing.get("ids"):
                        self._collection.delete(ids=existing["ids"])
                except Exception:
                    pass
            return {
                "indexed_chunks": 0,
                "embedding_backend": self.embedding_engine.backend_mode,
                "vector_store": "chromadb" if self._collection is not None else "in-memory-cosine",
            }

        # Build BM25 sparse lexical index.
        tokenized_docs = [tokenize_text(c["chunk_text"], remove_stopwords=True) for c in chunks]
        if BM25Okapi is not None:
            self._bm25 = BM25Okapi(tokenized_docs)
        else:
            self._bm25 = _SimpleBM25Fallback(tokenized_docs)

        # Synchronize dense vectors in ChromaDB (or memory fallback).
        chunk_ids = [c["chunk_id"] for c in chunks]
        chunk_id_set = set(chunk_ids)

        if self._collection is not None:
            existing_ids: set[str] = set()
            if force_rebuild:
                try:
                    self._chroma_client.delete_collection(COLLECTION_NAME)
                    self._collection = self._chroma_client.get_or_create_collection(
                        name=COLLECTION_NAME,
                        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL_NAME},
                    )
                except Exception:
                    pass
            else:
                try:
                    existing_payload = self._collection.get(include=[])
                    existing_ids = set(existing_payload.get("ids") or [])
                except Exception:
                    existing_ids = set()

            stale_ids = list(existing_ids - chunk_id_set)
            if stale_ids:
                try:
                    self._collection.delete(ids=stale_ids)
                except Exception:
                    pass

            missing_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]
            if missing_chunks:
                vectors = self.embedding_engine.encode([c["chunk_text"] for c in missing_chunks])
                self._collection.upsert(
                    ids=[c["chunk_id"] for c in missing_chunks],
                    embeddings=vectors,
                    documents=[c["chunk_text"] for c in missing_chunks],
                    metadatas=[
                        {
                            "paper_id": c["paper_id"],
                            "section_type": c["section_type"],
                            "page_number": int(c.get("page_number") or 1),
                            "published_year": int(c.get("published_year") or 0),
                            "doi": str(c.get("doi") or ""),
                        }
                        for c in missing_chunks
                    ],
                )
        else:
            vectors = self.embedding_engine.encode([c["chunk_text"] for c in chunks])
            self._memory_vectors = {
                c["chunk_id"]: np.asarray(vec, dtype=np.float32)
                for c, vec in zip(chunks, vectors)
            }

        # Update embedding_id linkages in SQLite if missing.
        conn = get_connection(self.db_path)
        try:
            with conn:
                conn.executemany(
                    "UPDATE document_chunks SET embedding_id = ? WHERE chunk_id = ? AND (embedding_id IS NULL OR embedding_id = '')",
                    [(f"emb_{c['chunk_id'][:16]}", c["chunk_id"]) for c in chunks],
                )
        finally:
            conn.close()

        return {
            "indexed_chunks": len(chunks),
            "embedding_backend": self.embedding_engine.backend_mode,
            "vector_store": "chromadb" if self._collection is not None else "in-memory-cosine",
        }

    def _dense_scores_all(self, query: str, chunks: List[Dict[str, Any]]) -> Dict[str, float]:
        """Return cosine similarity in [0.0, 1.0] for every candidate chunk."""
        if not chunks:
            return {}
        query_vec = self.embedding_engine.encode([query])[0]

        if self._collection is not None:
            try:
                res = self._collection.query(
                    query_embeddings=[query_vec],
                    n_results=len(chunks),
                    include=["distances"],
                )
                ids = (res.get("ids") or [[]])[0]
                distances = (res.get("distances") or [[]])[0]
                score_map: Dict[str, float] = {}
                for cid, dist in zip(ids, distances):
                    # Chroma cosine space returns distance = 1 - cosine_similarity.
                    sim = max(0.0, min(1.0, 1.0 - float(dist)))
                    score_map[cid] = sim
                for c in chunks:
                    score_map.setdefault(c["chunk_id"], 0.0)
                return score_map
            except Exception as exc:
                logger.warning("ChromaDB query error, falling back to direct cosine: %s", exc)

        q_arr = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        score_map = {}
        for c in chunks:
            cid = c["chunk_id"]
            c_arr = self._memory_vectors.get(cid)
            if c_arr is None:
                c_arr = np.asarray(self.embedding_engine.encode([c["chunk_text"]])[0], dtype=np.float32)
                self._memory_vectors[cid] = c_arr
            denom = q_norm * float(np.linalg.norm(c_arr))
            sim = float(np.dot(q_arr, c_arr) / denom) if denom > 1e-12 else 0.0
            score_map[cid] = max(0.0, min(1.0, sim))
        return score_map

    def _bm25_scores_all(self, query: str, chunks: List[Dict[str, Any]]) -> Dict[str, float]:
        """Return BM25Okapi lexical scores for all indexed chunks."""
        if not chunks or self._bm25 is None:
            return {c["chunk_id"]: 0.0 for c in chunks}
        q_tokens = tokenize_text(query, remove_stopwords=True)
        if not q_tokens:
            return {c["chunk_id"]: 0.0 for c in chunks}
        raw_scores = self._bm25.get_scores(q_tokens)
        return {
            chunks[i]["chunk_id"]: float(raw_scores[i])
            for i in range(min(len(chunks), len(raw_scores)))
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 16,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        section_types: Optional[Sequence[str]] = None,
        apply_crag: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute full Tier 2 retrieval pipeline:
        1. Sync SQLite -> ChromaDB + BM25Okapi.
        2. Filter candidates by optional year and IMRaD section constraints.
        3. Compute 1-based dense & BM25 ranks and Section-Weighted RRF (Equation 1).
        4. Apply CRAG Confidence Gating (Equation 2) to retain, decompose, or discard.
        """
        clean_query = sanitize_text(query)
        sync_info = self.sync_from_sqlite()
        all_chunks = self._chunks_cache

        if not all_chunks or not clean_query:
            return {
                "query": clean_query,
                "total_candidates": 0,
                "retained_chunks": [],
                "discarded_chunks": [],
                "crag_summary": {"CORRECT": 0, "AMBIGUOUS": 0, "INCORRECT": 0},
                "embedding_backend": sync_info["embedding_backend"],
                "vector_store": sync_info["vector_store"],
            }

        dense_map = self._dense_scores_all(clean_query, all_chunks)
        bm25_map = self._bm25_scores_all(clean_query, all_chunks)

        allowed_sections = (
            {s.strip().lower() for s in section_types if s}
            if section_types
            else None
        )

        filtered: List[Dict[str, Any]] = []
        for c in all_chunks:
            yr = c.get("published_year")
            if year_min is not None and yr is not None and int(yr) < int(year_min):
                continue
            if year_max is not None and yr is not None and int(yr) > int(year_max):
                continue
            if allowed_sections and c["section_type"].strip().lower() not in allowed_sections:
                continue
            filtered.append(c)

        if not filtered:
            return {
                "query": clean_query,
                "total_candidates": 0,
                "retained_chunks": [],
                "discarded_chunks": [],
                "crag_summary": {"CORRECT": 0, "AMBIGUOUS": 0, "INCORRECT": 0},
                "embedding_backend": sync_info["embedding_backend"],
                "vector_store": sync_info["vector_store"],
            }

        # Compute 1-based dense and BM25 rankings over the filtered candidate pool.
        dense_sorted = sorted(
            filtered, key=lambda c: (-dense_map.get(c["chunk_id"], 0.0), c["chunk_id"])
        )
        bm25_sorted = sorted(
            filtered, key=lambda c: (-bm25_map.get(c["chunk_id"], 0.0), c["chunk_id"])
        )

        r_dense_map = {c["chunk_id"]: idx + 1 for idx, c in enumerate(dense_sorted)}
        r_bm25_map = {c["chunk_id"]: idx + 1 for idx, c in enumerate(bm25_sorted)}

        ranked_candidates: List[Dict[str, Any]] = []
        for c in filtered:
            cid = c["chunk_id"]
            r_dense = r_dense_map[cid]
            r_bm25 = r_bm25_map[cid]
            alpha = get_section_alpha(c["section_type"])
            rrf_score = compute_weighted_rrf(r_dense, r_bm25, c["section_type"], k=RRF_K)
            sim_dense = dense_map.get(cid, 0.0)
            bm25_score = bm25_map.get(cid, 0.0)
            lex_overlap = compute_lexical_overlap(clean_query, c["chunk_text"])

            enriched = dict(c)
            enriched.update(
                {
                    "r_dense": r_dense,
                    "r_bm25": r_bm25,
                    "alpha": alpha,
                    "rrf_score": round(rrf_score, 6),
                    "sim_dense": round(sim_dense, 6),
                    "bm25_score": round(bm25_score, 6),
                    "lexical_overlap": round(lex_overlap, 6),
                }
            )
            ranked_candidates.append(enriched)

        ranked_candidates.sort(key=lambda item: (-item["rrf_score"], -item["sim_dense"]))
        top_candidates = ranked_candidates[: max(1, int(top_k))]

        retained: List[Dict[str, Any]] = []
        discarded: List[Dict[str, Any]] = []
        crag_counts = {"CORRECT": 0, "AMBIGUOUS": 0, "INCORRECT": 0}

        for cand in top_candidates:
            if apply_crag:
                gate = evaluate_crag_gate(
                    sim_dense=cand["sim_dense"],
                    lexical_overlap=cand["lexical_overlap"],
                    chunk_text=cand["chunk_text"],
                    query=clean_query,
                )
            else:
                gate = {
                    "confidence_score": round(
                        CRAG_WEIGHT_DENSE * cand["sim_dense"]
                        + CRAG_WEIGHT_LEXICAL * cand["lexical_overlap"],
                        6,
                    ),
                    "action": "CORRECT",
                    "retained": True,
                    "refined_text": cand["chunk_text"],
                }

            cand["crag_confidence"] = gate["confidence_score"]
            cand["crag_action"] = gate["action"]
            cand["refined_text"] = gate["refined_text"]
            crag_counts[gate["action"]] += 1

            if gate["retained"]:
                retained.append(cand)
            else:
                discarded.append(cand)

        return {
            "query": clean_query,
            "total_candidates": len(filtered),
            "retained_chunks": retained,
            "discarded_chunks": discarded,
            "crag_summary": crag_counts,
            "embedding_backend": sync_info["embedding_backend"],
            "vector_store": sync_info["vector_store"],
        }

    def naive_dense_retrieve(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        """
        Baseline single-pass dense-only retrieval (no BM25, no section weighting, no CRAG)
        used for the Single-Agent Naive RAG ablation baseline in evaluation_module.py.
        """
        clean_query = sanitize_text(query)
        self.sync_from_sqlite()
        if not self._chunks_cache or not clean_query:
            return []
        dense_map = self._dense_scores_all(clean_query, self._chunks_cache)
        ranked = sorted(
            self._chunks_cache,
            key=lambda c: (-dense_map.get(c["chunk_id"], 0.0), c["chunk_id"]),
        )
        results: List[Dict[str, Any]] = []
        for idx, c in enumerate(ranked[: max(1, int(top_k))]):
            item = dict(c)
            item["sim_dense"] = round(dense_map.get(c["chunk_id"], 0.0), 6)
            item["r_dense"] = idx + 1
            results.append(item)
        return results

"""
Embedding and Semantic Similarity Engine.
Provides chunk-level vector representations via sentence-transformers ('all-MiniLM-L6-v2').
If offline or if model weight download fails, automatically falls back to an
n-gram TF-IDF vectorizer and flags the active fallback in the UI.
"""

import os
from typing import List, Optional, Tuple, Union
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils import logger

# Set offline flags so HF doesn't attempt online queries when cached or offline
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Global singleton instance for memory efficiency
_GLOBAL_EMBEDDER = None


class EmbeddingEngine:
    """
    Unified embedding interface supporting SBERT with robust TF-IDF fallback.
    Vectors are L2-normalized so dot products represent cosine similarity.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", force_tfidf: bool = False):
        self.model_name = model_name
        self.force_tfidf = force_tfidf
        self.is_fallback: bool = False
        self.model = None
        self.tfidf_vectorizer = None
        self._init_backend()

    def _init_backend(self) -> None:
        """Initialize sentence-transformers or fall back cleanly to TF-IDF."""
        if self.force_tfidf:
            self._init_tfidf()
            return

        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}...")
            # Try loading from local cached weights first
            try:
                self.model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(self.model_name)
            self.is_fallback = False
            logger.info("SentenceTransformer successfully loaded.")
        except Exception as e:
            logger.warning(
                f"Failed to load SBERT '{self.model_name}' ({e}). "
                "Engaging automatic TF-IDF fallback vectorizer."
            )
            self._init_tfidf()

    def _init_tfidf(self) -> None:
        """Initialize word+character n-gram TF-IDF fallback."""
        self.is_fallback = True
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=5000,
            sublinear_tf=True,
        )
        # Seed with initial corpus
        seed_corpus = [
            "python java c++ javascript react angular docker kubernetes sql aws azure cloud devops",
            "machine learning deep learning nlp pytorch tensorflow data science scikit-learn",
            "bachelor degree master degree software engineering computer science communication teamwork"
        ]
        self.tfidf_vectorizer.fit(seed_corpus)
        logger.info("TF-IDF fallback vectorizer initialized.")

    @property
    def backend_name(self) -> str:
        if self.is_fallback:
            return "TF-IDF Vectorizer (Offline Fallback)"
        return f"Sentence-Transformers ({self.model_name})"

    def fit_corpus(self, corpus: List[str]) -> None:
        """If using TF-IDF fallback, fit on the active resume and job corpus."""
        if self.is_fallback and corpus:
            try:
                valid_docs = [doc for doc in corpus if doc and doc.strip()]
                if valid_docs:
                    self.tfidf_vectorizer = TfidfVectorizer(
                        ngram_range=(1, 2),
                        stop_words="english",
                        max_features=10000,
                        sublinear_tf=True,
                    )
                    self.tfidf_vectorizer.fit(valid_docs)
            except Exception as e:
                logger.error(f"Error fitting TF-IDF on corpus: {e}")

    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Encode text(s) into L2-normalized dense embeddings.
        Returns 2D numpy array of shape (N, D).
        """
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.zeros((0, 384 if not self.is_fallback else 1000), dtype=np.float32)

        # Handle empty strings gracefully
        cleaned_texts = [t if t and t.strip() else "none" for t in texts]

        if not self.is_fallback and self.model is not None:
            try:
                embeddings = self.model.encode(
                    cleaned_texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return embeddings.astype(np.float32)
            except Exception as e:
                logger.warning(f"Error during SBERT encoding ({e}), falling back to TF-IDF.")
                self._init_tfidf()

        # TF-IDF fallback path
        try:
            sparse_vecs = self.tfidf_vectorizer.transform(cleaned_texts)
            dense_vecs = sparse_vecs.toarray()
            # L2 normalize
            norms = np.linalg.norm(dense_vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return (dense_vecs / norms).astype(np.float32)
        except Exception as e:
            logger.error(f"TF-IDF transform failed: {e}")
            return np.zeros((len(texts), 100), dtype=np.float32)


def get_embedder(force_tfidf: bool = False) -> EmbeddingEngine:
    """Singleton getter for the embedding engine."""
    global _GLOBAL_EMBEDDER
    if _GLOBAL_EMBEDDER is None or (_GLOBAL_EMBEDDER.is_fallback != force_tfidf and force_tfidf):
        _GLOBAL_EMBEDDER = EmbeddingEngine(force_tfidf=force_tfidf)
    return _GLOBAL_EMBEDDER


def compute_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute cosine similarity between two 1D vectors or rows.
    Clamped strictly to [-1.0, 1.0].
    """
    if vec1.ndim > 1:
        vec1 = vec1.flatten()
    if vec2.ndim > 1:
        vec2 = vec2.flatten()
    dot = float(np.dot(vec1, vec2))
    norm1 = float(np.linalg.norm(vec1))
    norm2 = float(np.linalg.norm(vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    val = dot / (norm1 * norm2)
    return float(max(-1.0, min(1.0, val)))


def compute_similarity_matrix(vecs_a: np.ndarray, vecs_b: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix between two sets of vectors."""
    if len(vecs_a) == 0 or len(vecs_b) == 0:
        return np.zeros((len(vecs_a), len(vecs_b)), dtype=np.float32)
    sims = np.dot(vecs_a, vecs_b.T)
    return np.clip(sims, -1.0, 1.0)

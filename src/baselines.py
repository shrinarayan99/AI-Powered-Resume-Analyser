"""
Comparative Baseline Ranking Models.
Implements the full suite of competitive baselines:
  - B1: Keyword matching (Jaccard lexical overlap)
  - B2: TF-IDF + Cosine Similarity
  - B3: Word2Vec (gensim Skip-Gram trained on the resume corpus, averaged document vectors)
  - B4: SBERT-only (direct semantic cosine similarity of full texts)
  - B5: LinearSVC classifier (supervised relevance scoring on training split)
  - Proposed: Full multi-factor fairness-aware model
"""

import re
from typing import Dict, List, Optional, Tuple
import gensim
from gensim.models import Word2Vec
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

from src.embeddings import get_embedder
from src.models import Candidate, JobDescription
from src.scoring import score_candidate
from src.utils import logger


def tokenize_text(text: str) -> List[str]:
    """Simple lowercase alphanumeric tokenizer."""
    return re.findall(r"\b[a-zA-Z0-9+#.]+\b", text.lower())


# ----------------------------------------------------
# B1: Keyword Overlap (Jaccard Similarity)
# ----------------------------------------------------
def baseline_b1_keyword(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
    """B1: Keyword matching based on Jaccard token overlap between JD and resume."""
    jd_tokens = set(tokenize_text(jd.raw_text))
    scores = {}

    for c in candidates:
        if c.parse_failed:
            scores[c.candidate_id] = 0.0
            continue
        c_tokens = set(tokenize_text(c.cleaned_text or c.raw_text))
        if not jd_tokens or not c_tokens:
            scores[c.candidate_id] = 0.0
        else:
            intersection = jd_tokens.intersection(c_tokens)
            union = jd_tokens.union(c_tokens)
            scores[c.candidate_id] = float(len(intersection) / len(union)) if union else 0.0

    return scores


# ----------------------------------------------------
# B2: TF-IDF + Cosine Similarity
# ----------------------------------------------------
def baseline_b2_tfidf(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
    """B2: Standard unigram+bigram TF-IDF vectorizer with cosine similarity."""
    corpus = [jd.raw_text] + [c.cleaned_text or c.raw_text for c in candidates if not c.parse_failed]
    if not corpus:
        return {c.candidate_id: 0.0 for c in candidates}

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    try:
        tfidf_mat = vec.fit_transform(corpus)
        jd_vec = tfidf_mat[0:1]
        cand_vecs = tfidf_mat[1:]
        sims = cosine_similarity(jd_vec, cand_vecs).flatten()
    except Exception as e:
        logger.warning(f"TF-IDF baseline error: {e}")
        sims = np.zeros(len(candidates))

    scores = {}
    valid_idx = 0
    for c in candidates:
        if c.parse_failed:
            scores[c.candidate_id] = 0.0
        else:
            sim_val = float(sims[valid_idx]) if valid_idx < len(sims) else 0.0
            scores[c.candidate_id] = float(np.clip(sim_val, 0.0, 1.0))
            valid_idx += 1

    return scores


# ----------------------------------------------------
# B3: Word2Vec (Skip-Gram) Averaged Embeddings
# ----------------------------------------------------
class Word2VecBaseline:
    """Trains Word2Vec (Skip-Gram, vector_size=100) on corpus and averages token vectors."""

    def __init__(self, vector_size: int = 100, window: int = 5, min_count: int = 1):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.model: Optional[Word2Vec] = None

    def train_on_corpus(self, tokenized_docs: List[List[str]]) -> None:
        """Train Skip-Gram Word2Vec on the tokenized document corpus."""
        valid_docs = [doc for doc in tokenized_docs if doc]
        if not valid_docs:
            valid_docs = [["python", "software", "engineering", "data", "science"]]
        self.model = Word2Vec(
            sentences=valid_docs,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=1,  # Skip-Gram
            epochs=15,
            seed=42,
        )

    def get_document_vector(self, tokens: List[str]) -> np.ndarray:
        """Compute mean vector over tokens in document."""
        if not self.model or not tokens:
            return np.zeros(self.vector_size, dtype=np.float32)
        vectors = [self.model.wv[t] for t in tokens if t in self.model.wv]
        if not vectors:
            return np.zeros(self.vector_size, dtype=np.float32)
        mean_vec = np.mean(vectors, axis=0)
        norm = np.linalg.norm(mean_vec)
        return (mean_vec / norm).astype(np.float32) if norm > 0 else mean_vec


def baseline_b3_word2vec(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
    """B3: gensim Word2Vec trained on resume corpus, averaged document embeddings."""
    tokenized_resumes = [tokenize_text(c.cleaned_text or c.raw_text) for c in candidates if not c.parse_failed]
    tokenized_jd = tokenize_text(jd.raw_text)

    w2v = Word2VecBaseline(vector_size=100)
    w2v.train_on_corpus([tokenized_jd] + tokenized_resumes)

    jd_vec = w2v.get_document_vector(tokenized_jd)
    scores = {}

    for c in candidates:
        if c.parse_failed:
            scores[c.candidate_id] = 0.0
            continue
        c_tokens = tokenize_text(c.cleaned_text or c.raw_text)
        c_vec = w2v.get_document_vector(c_tokens)
        sim = float(np.dot(jd_vec, c_vec))
        scores[c.candidate_id] = float(np.clip((sim + 1.0) / 2.0, 0.0, 1.0))

    return scores


# ----------------------------------------------------
# B4: SBERT-Only Baseline
# ----------------------------------------------------
def baseline_b4_sbert(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
    """B4: SentenceTransformer ('all-MiniLM-L6-v2') cosine similarity on full documents."""
    embedder = get_embedder()
    jd_vec = embedder.encode([jd.raw_text])[0]
    scores = {}

    for c in candidates:
        if c.parse_failed:
            scores[c.candidate_id] = 0.0
            continue
        c_text = c.cleaned_text or c.raw_text
        c_vec = embedder.encode([c_text])[0]
        dot = float(np.dot(jd_vec, c_vec))
        scores[c.candidate_id] = float(np.clip(dot, 0.0, 1.0))

    return scores


# ----------------------------------------------------
# B5: LinearSVC Classifier (Supervised)
# ----------------------------------------------------
def baseline_b5_svm(
    train_candidates: List[Candidate],
    train_labels: List[int],
    test_candidates: List[Candidate],
) -> Dict[str, float]:
    """
    B5: scikit-learn LinearSVC trained on relevance labels to predict candidate suitability.
    Uses decision function as ranking score.
    """
    train_texts = [c.cleaned_text or c.raw_text for c in train_candidates]
    test_texts = [c.cleaned_text or c.raw_text for c in test_candidates]

    vec = TfidfVectorizer(max_features=2000, stop_words="english")
    X_train = vec.fit_transform(train_texts)
    X_test = vec.transform(test_texts)

    # Binarize labels: >= 2 is relevant (class 1), < 2 is non-relevant (class 0)
    y_binary = [1 if lbl >= 2 else 0 for lbl in train_labels]

    if len(set(y_binary)) < 2:
        return {c.candidate_id: 0.5 for c in test_candidates}

    svm = LinearSVC(C=1.0, random_state=42, max_iter=2000)
    svm.fit(X_train, y_binary)
    decisions = svm.decision_function(X_test)

    # Sigmoid normalization to [0, 1]
    probs = 1.0 / (1.0 + np.exp(-decisions))
    scores = {}
    for i, c in enumerate(test_candidates):
        scores[c.candidate_id] = float(np.clip(probs[i], 0.0, 1.0))

    return scores


# ----------------------------------------------------
# Proposed Multi-Factor Model
# ----------------------------------------------------
def run_proposed_model(candidates: List[Candidate], jd: JobDescription) -> Dict[str, float]:
    """Proposed Model: Full 5-component scoring with soft matching and gating."""
    scores = {}
    for c in candidates:
        if c.parse_failed:
            scores[c.candidate_id] = 0.0
            continue
        bd = score_candidate(c, jd)
        scores[c.candidate_id] = bd.total_score
    return scores

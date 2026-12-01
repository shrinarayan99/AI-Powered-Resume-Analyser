"""
Requirement Matching Engine.
Implements the exact formula:
  m(k,r) = 1                   if k (or an alias) is in S_r
         = max_i cos(q_k, u_i) if that max >= tau  (soft match)
         = 0                   otherwise

Tracks evidence snippets, character spans, and distinguishes between exact,
alias, soft semantic matches, and "not found in the resume".
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.embeddings import EmbeddingEngine, compute_similarity_matrix, get_embedder
from src.models import Candidate, CandidateMatchResult, EvidenceSnippet, Requirement
from src.utils import chunk_text, logger


def match_requirement(
    req: Requirement,
    candidate: Candidate,
    embedder: Optional[EmbeddingEngine] = None,
    tau: float = 0.65,
    req_vec: Optional[np.ndarray] = None,
    chunk_vecs: Optional[np.ndarray] = None,
) -> CandidateMatchResult:
    """
    Compute m(k,r) for a single requirement k and candidate resume r.
    Preserves exact evidence snippets and character spans.
    """
    req_name_lower = req.name.lower()
    req_aliases_lower = [a.lower() for a in req.aliases]

    # 1. Check exact canonical skill match in S_r
    for skill_meta in candidate.skills_with_spans:
        skill_canonical = skill_meta["skill"].lower()
        matched_term = skill_meta.get("matched_term", "")
        
        # Check if canonical name matches or if matched_term matches requirement or its aliases
        is_exact = skill_canonical == req_name_lower
        is_alias = (
            matched_term.lower() in req_aliases_lower
            or any(alias in skill_meta.get("snippet", "").lower() for alias in req_aliases_lower)
        )

        if is_exact or is_alias:
            match_type = "exact" if is_exact else "alias"
            evidence = EvidenceSnippet(
                requirement_name=req.name,
                matched_term=matched_term or req.name,
                snippet=skill_meta.get("snippet", f"Found {req.name} in resume"),
                start_char=skill_meta.get("start", 0),
                end_char=skill_meta.get("end", 0),
                similarity_score=1.0,
                match_type=match_type,
            )
            return CandidateMatchResult(
                requirement=req,
                match_score=1.0,
                match_type=match_type,
                matched_term=matched_term or req.name,
                evidence=evidence,
            )

    # 1b. Check in candidate.skills list directly if spans were not populated
    for skill in candidate.skills:
        skill_lower = skill.lower()
        if skill_lower == req_name_lower or skill_lower in req_aliases_lower:
            match_type = "exact" if skill_lower == req_name_lower else "alias"
            evidence = EvidenceSnippet(
                requirement_name=req.name,
                matched_term=skill,
                snippet=f"Identified skill '{skill}' in candidate profile",
                start_char=0,
                end_char=0,
                similarity_score=1.0,
                match_type=match_type,
            )
            return CandidateMatchResult(
                requirement=req,
                match_score=1.0,
                match_type=match_type,
                matched_term=skill,
                evidence=evidence,
            )

    # 2. Check soft semantic match via chunk embeddings
    if embedder is None:
        embedder = get_embedder()

    # Get resume chunks
    if not candidate.chunks:
        candidate.chunks = chunk_text(candidate.masked_text or candidate.cleaned_text or candidate.raw_text)

    if not candidate.chunks:
        return CandidateMatchResult(
            requirement=req,
            match_score=0.0,
            match_type="not_found",
            matched_term="",
            evidence=None,
        )

    # Encode requirement query q_k
    if req_vec is None:
        req_text = f"Experience with {req.name} ({req.category})" if req.category else f"Experience with {req.name}"
        req_vec = embedder.encode([req_text])  # shape (1, D)

    # Encode resume chunks u_i
    if chunk_vecs is None:
        chunk_vecs = embedder.encode(candidate.chunks)  # shape (M, D)

    # Compute pairwise similarities cos(q_k, u_i)
    sims = compute_similarity_matrix(req_vec, chunk_vecs).flatten()  # shape (M,)
    
    if len(sims) == 0:
        max_sim = 0.0
        best_chunk_idx = 0
    else:
        best_chunk_idx = int(np.argmax(sims))
        max_sim = float(sims[best_chunk_idx])

    # Soft match condition: max_i cos(q_k, u_i) >= tau
    if max_sim >= tau:
        best_chunk = candidate.chunks[best_chunk_idx]
        # Locate chunk in cleaned text
        start_pos = candidate.cleaned_text.find(best_chunk[:30]) if candidate.cleaned_text else 0
        if start_pos < 0:
            start_pos = 0
        end_pos = start_pos + len(best_chunk)

        evidence = EvidenceSnippet(
            requirement_name=req.name,
            matched_term=f"Semantic match ({req.name})",
            snippet=best_chunk,
            start_char=start_pos,
            end_char=end_pos,
            similarity_score=round(max_sim, 3),
            match_type="soft_semantic",
        )
        return CandidateMatchResult(
            requirement=req,
            match_score=round(max_sim, 4),
            match_type="soft_semantic",
            matched_term=f"Semantic proximity: {max_sim:.2f}",
            evidence=evidence,
        )

    # 3. Not found
    return CandidateMatchResult(
        requirement=req,
        match_score=0.0,
        match_type="not_found",
        matched_term="",
        evidence=None,
    )


def match_all_requirements(
    requirements: List[Requirement],
    candidate: Candidate,
    embedder: Optional[EmbeddingEngine] = None,
    tau: float = 0.65,
) -> List[CandidateMatchResult]:
    """Match a collection of requirements against a candidate."""
    if embedder is None:
        embedder = get_embedder()

    if not candidate.chunks:
        candidate.chunks = chunk_text(candidate.cleaned_text or candidate.raw_text)

    # Batch encode requirements and chunks for high efficiency
    req_texts = [f"Experience with {r.name}" for r in requirements]
    req_vecs = embedder.encode(req_texts)
    chunk_vecs = embedder.encode(candidate.chunks) if candidate.chunks else np.zeros((0, 384))

    results = []
    for i, req in enumerate(requirements):
        r_vec = req_vecs[i:i + 1] if len(req_vecs) > i else None
        res = match_requirement(
            req=req,
            candidate=candidate,
            embedder=embedder,
            tau=tau,
            req_vec=r_vec,
            chunk_vecs=chunk_vecs,
        )
        results.append(res)

    return results

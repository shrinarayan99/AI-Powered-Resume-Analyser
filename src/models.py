"""
Core data structures and models for Advanced Resume Screening.
Defines types for job descriptions, candidates, requirements, scoring, and recruiter actions.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple


@dataclass
class Requirement:
    """Represents a single job requirement (mandatory or preferred)."""
    name: str
    is_mandatory: bool = True
    weight: float = 1.0
    category: str = "general"
    aliases: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_mandatory": self.is_mandatory,
            "weight": self.weight,
            "category": self.category,
            "aliases": self.aliases,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Requirement":
        return cls(
            name=data["name"],
            is_mandatory=data.get("is_mandatory", True),
            weight=float(data.get("weight", 1.0)),
            category=data.get("category", "general"),
            aliases=data.get("aliases", []),
        )


@dataclass
class JobDescription:
    """Structured representation of a parsed job description."""
    job_id: str
    title: str
    raw_text: str
    mandatory_requirements: List[Requirement] = field(default_factory=list)
    preferred_requirements: List[Requirement] = field(default_factory=list)
    min_years_experience: float = 0.0
    target_degree_level: float = 0.0
    target_degree_name: str = ""
    weights: Dict[str, float] = field(default_factory=lambda: {
        "w_req": 0.35,
        "w_pref": 0.15,
        "w_sem": 0.25,
        "w_exp": 0.15,
        "w_edu": 0.10,
    })
    tau: float = 0.65


@dataclass
class EvidenceSnippet:
    """Text snippet and character offsets providing deterministic score attribution."""
    requirement_name: str
    matched_term: str
    snippet: str
    start_char: int
    end_char: int
    similarity_score: float
    match_type: str  # "exact", "alias", "soft_semantic", "not_found"


@dataclass
class CandidateMatchResult:
    """Detailed match evaluation for a single requirement against a resume."""
    requirement: Requirement
    match_score: float  # m(k, r) in [0, 1]
    match_type: str     # "exact", "alias", "soft_semantic", "not_found"
    matched_term: str = ""
    evidence: Optional[EvidenceSnippet] = None


@dataclass
class CandidateScoreBreakdown:
    """All 5 component scores, overall score, gate flag, and review band."""
    s_req: float
    s_pref: float
    s_sem: float
    s_exp: float
    s_edu: float
    total_score: float
    gated: bool
    missing_mandatory: List[str] = field(default_factory=list)
    review_band: str = "Requires review"  # "Strong match", "Potential match", "Requires review"
    component_contributions: Dict[str, float] = field(default_factory=dict)
    match_results: List[CandidateMatchResult] = field(default_factory=list)
    evidence_snippets: List[EvidenceSnippet] = field(default_factory=list)


@dataclass
class SensitiveAttributeRecord:
    """RESTRICTED store for demographic cues used strictly for fairness audits."""
    candidate_id: str
    gender_cues: List[str] = field(default_factory=list)
    inferred_gender: Optional[str] = None  # e.g., "Male", "Female", "Unknown"
    age_cues: List[str] = field(default_factory=list)
    inferred_age_bracket: Optional[str] = None  # e.g., "<30", ">=30", "Unknown"
    demographic_group: str = "Group A"  # Canonical group tag for audit aggregation


@dataclass
class Candidate:
    """Complete candidate representation through the pipeline."""
    candidate_id: str
    filename: str
    raw_text: str = ""
    cleaned_text: str = ""
    masked_text: str = ""
    detected_pii: Dict[str, List[str]] = field(default_factory=dict)
    skills: List[str] = field(default_factory=list)
    skills_with_spans: List[Dict[str, Any]] = field(default_factory=list)
    degree_level: float = 0.0
    degree_name: str = ""
    education_field: str = ""
    years_experience: float = 0.0
    roles: List[Dict[str, Any]] = field(default_factory=list)
    chunks: List[str] = field(default_factory=list)
    parse_failed: bool = False
    parse_error: Optional[str] = None
    sensitive_record: Optional[SensitiveAttributeRecord] = None
    score_breakdown: Optional[CandidateScoreBreakdown] = None
    rank: Optional[int] = None
    revealed_name: Optional[str] = None


@dataclass
class RecruiterDecision:
    """Human-in-the-loop decision record stored in SQLite audit trail."""
    candidate_id: str
    job_id: str
    action: str  # "ACCEPT", "REJECT", "MODIFY"
    reason: str
    id: Optional[int] = None
    timestamp: Optional[str] = None
    recruiter_notes: Optional[str] = None
    previous_rank: Optional[int] = None
    new_rank: Optional[int] = None

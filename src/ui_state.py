"""
Shared UI State Management and Helpers for Streamlit.
Provides session state initialization, modern responsive styling, sidebar status,
and clean interactive UI components while keeping backend complexity hidden.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import streamlit as st

from src.jd_parser import parse_job_description
from src.models import Candidate, JobDescription
from src.pipeline import (
    execute_ranking,
    get_default_sensitive_store,
    process_sample_resumes_pool,
)
from src.utils import PROJECT_ROOT, load_config


def init_session_state() -> None:
    """Initialize global Streamlit session state keys if not already present."""
    config = load_config()

    if "config" not in st.session_state:
        st.session_state.config = config

    if "sensitive_store" not in st.session_state:
        st.session_state.sensitive_store = get_default_sensitive_store()

    if "active_jd" not in st.session_state:
        sample_jd_path = PROJECT_ROOT / "data" / "sample_jds" / "job_java_backend.txt"
        if sample_jd_path.exists():
            text = sample_jd_path.read_text(encoding="utf-8")
            st.session_state.active_jd = parse_job_description(
                text=text,
                job_id="JOB-JAVA-001",
                title="Senior Java Backend Engineer",
            )
        else:
            st.session_state.active_jd = None

    if "candidates_pool" not in st.session_state:
        st.session_state.candidates_pool = []

    if "ranked_candidates" not in st.session_state:
        st.session_state.ranked_candidates = []

    if "failed_candidates" not in st.session_state:
        st.session_state.failed_candidates = []

    if "selected_candidate_id" not in st.session_state:
        st.session_state.selected_candidate_id = None

    if "revealed_names_auth" not in st.session_state:
        st.session_state.revealed_names_auth = set()

    if "scored_job_id" not in st.session_state:
        st.session_state.scored_job_id = None


def run_demo_screening(max_count: int = 15, progress_callback: Optional[Callable[[int, int, str], None]] = None) -> List[Candidate]:
    """Run screening pipeline on sample resumes against the active JD."""
    jd = st.session_state.active_jd
    if not jd:
        return []
    bands = st.session_state.config.get("bands", {})
    strong_thresh = float(bands.get("strong_match_threshold", 0.75))
    potential_thresh = float(bands.get("potential_match_threshold", 0.50))

    candidates = process_sample_resumes_pool(
        sensitive_store=st.session_state.sensitive_store,
        progress_callback=progress_callback,
        max_count=max_count,
    )
    ranked_valid, failed = execute_ranking(
        candidates=candidates,
        jd=jd,
        strong_band_threshold=strong_thresh,
        potential_band_threshold=potential_thresh,
    )
    st.session_state.candidates_pool = candidates
    st.session_state.ranked_candidates = ranked_valid
    st.session_state.failed_candidates = failed
    st.session_state.scored_job_id = jd.job_id
    if ranked_valid:
        st.session_state.selected_candidate_id = ranked_valid[0].candidate_id
    return ranked_valid


def inject_custom_css() -> None:
    """Inject modern, engaging, theme-adaptive CSS styling."""
    st.markdown("""
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
            color: #ffffff;
            padding: 1.75rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.25);
        }
        .hero-eyebrow {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93c5fd;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            line-height: 1.2;
            color: #ffffff;
        }
        .hero-sub {
            font-size: 1rem;
            color: #dbeafe;
            margin: 0;
            max-width: 780px;
        }

        /* Metric / KPI Cards */
        .metric-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            text-align: center;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }
        .metric-card:hover {
            transform: translateY(-2px);
            border-color: rgba(59, 130, 246, 0.55);
        }
        .metric-val {
            font-size: 1.55rem;
            font-weight: 800;
            color: #2563eb;
            line-height: 1.25;
            word-break: break-word;
        }
        .metric-lbl {
            font-size: 0.82rem;
            opacity: 0.8;
            margin-top: 0.3rem;
            font-weight: 500;
        }

        /* Spotlight Candidate Cards */
        .cand-card {
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-left: 4px solid #2563eb;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .cand-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.45rem;
        }
        .cand-title {
            font-weight: 700;
            font-size: 1.02rem;
        }
        .cand-score-pill {
            background: rgba(37, 99, 235, 0.14);
            color: #2563eb;
            font-weight: 800;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.88rem;
        }

        /* Skill Pills */
        .skill-pill {
            display: inline-block;
            padding: 2px 9px;
            margin: 2px 4px 2px 0;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: rgba(37, 99, 235, 0.12);
            color: #2563eb;
            border: 1px solid rgba(37, 99, 235, 0.25);
        }
        .skill-pill-ok {
            display: inline-block;
            padding: 3px 10px;
            margin: 2px 5px 2px 0;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(22, 163, 74, 0.14);
            color: #15803d;
            border: 1px solid rgba(22, 163, 74, 0.3);
        }
        .skill-pill-miss {
            display: inline-block;
            padding: 3px 10px;
            margin: 2px 5px 2px 0;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(220, 38, 38, 0.12);
            color: #b91c1c;
            border: 1px solid rgba(220, 38, 38, 0.28);
        }

        /* Gate & Band Badges */
        .badge-gated {
            background-color: #fee2e2;
            color: #b91c1c;
            border: 1px solid #fecaca;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-block;
        }
        .badge-clear {
            background-color: #dcfce7;
            color: #15803d;
            border: 1px solid #bbf7d0;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-block;
        }
        .band-strong {
            background-color: #dbeafe;
            color: #1d4ed8;
            border: 1px solid #bfdbfe;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-block;
        }
        .band-potential {
            background-color: #fef3c7;
            color: #b45309;
            border: 1px solid #fde68a;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-block;
        }
        .band-review {
            background-color: #f1f5f9;
            color: #475569;
            border: 1px solid #cbd5e1;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-block;
        }

        /* Stepper */
        .stepper-wrap {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.6rem;
            margin-bottom: 1.25rem;
        }
        .step-box {
            padding: 0.65rem 0.85rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(148, 163, 184, 0.06);
            font-size: 0.84rem;
            font-weight: 600;
            text-align: center;
        }
        .step-box.active {
            background: rgba(37, 99, 235, 0.14);
            border-color: #2563eb;
            color: #2563eb;
            font-weight: 700;
        }
        .step-box.done {
            background: rgba(22, 163, 74, 0.1);
            border-color: rgba(22, 163, 74, 0.4);
            color: #15803d;
        }
        </style>
    """, unsafe_allow_html=True)


def render_workflow_stepper(active_step: int = 1) -> None:
    """Render a clean 4-stage interactive workflow indicator."""
    steps = [
        (1, "1. Role Setup"),
        (2, "2. Screen Resumes"),
        (3, "3. Candidate Insights"),
        (4, "4. Decisions & Fairness"),
    ]
    html_parts = ['<div class="stepper-wrap">']
    for num, label in steps:
        if num == active_step:
            cls = "step-box active"
            prefix = "● "
        elif num < active_step:
            cls = "step-box done"
            prefix = "✓ "
        else:
            cls = "step-box"
            prefix = ""
        html_parts.append(f'<div class="{cls}">{prefix}{label}</div>')
    html_parts.append("</div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def render_sidebar_summary() -> None:
    """Display compact live session status in the sidebar across all pages."""
    with st.sidebar:
        st.markdown("### 🧭 Screening Workspace")
        jd = st.session_state.get("active_jd")
        ranked = st.session_state.get("ranked_candidates", [])

        if jd:
            st.success(f"**Role:** {jd.title}")
        else:
            st.warning("No active role selected")

        if ranked:
            strong = sum(
                1 for c in ranked
                if c.score_breakdown and c.score_breakdown.review_band == "Strong match"
            )
            top = ranked[0]
            top_pct = int(round((top.score_breakdown.total_score if top.score_breakdown else 0.0) * 100))
            st.caption(f"Screened: **{len(ranked)}** | Strong: **{strong}**")
            st.caption(f"Top Match: **{top.candidate_id}** ({top_pct}%)")
        else:
            st.caption("No candidates screened yet.")


def get_band_badge_html(band: str) -> str:
    """Return colored HTML badge for a review band."""
    if band == "Strong match":
        return f'<span class="band-strong">● {band}</span>'
    elif band == "Potential match":
        return f'<span class="band-potential">▲ {band}</span>'
    return f'<span class="band-review">■ {band}</span>'


def get_gate_badge_html(is_gated: bool) -> str:
    """Return colored HTML badge for gate flag status."""
    if is_gated:
        return '<span class="badge-gated">Missing Required Skill</span>'
    return '<span class="badge-clear">All Required Met</span>'


def get_skill_pills_html(skills: List[str], variant: str = "neutral", max_items: int = 8) -> str:
    """Render compact HTML skill pills."""
    cls = {
        "ok": "skill-pill-ok",
        "miss": "skill-pill-miss",
        "neutral": "skill-pill",
    }.get(variant, "skill-pill")
    shown = skills[:max_items]
    pills = [f'<span class="{cls}">{s}</span>' for s in shown]
    if len(skills) > max_items:
        pills.append(f'<span class="skill-pill">+{len(skills) - max_items} more</span>')
    return "".join(pills)

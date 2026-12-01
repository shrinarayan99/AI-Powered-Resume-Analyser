"""
Page 1: Role Setup & Priorities.
Clean, interactive workflow to pick or upload a job description (TXT, PDF, DOCX),
customize required/nice-to-have skills, and choose scoring priorities.
Advanced technical parameters are tucked cleanly in an expander.
"""

from pathlib import Path
import tempfile
import streamlit as st

from src.db import save_job
from src.ingestion import extract_text_from_docx, extract_text_from_pdf
from src.jd_parser import parse_job_description
from src.models import Requirement
from src.ui_state import (
    init_session_state,
    inject_custom_css,
    render_sidebar_summary,
    render_workflow_stepper,
)
from src.utils import PROJECT_ROOT

st.set_page_config(page_title="Role Setup", page_icon="📝", layout="wide")
init_session_state()
inject_custom_css()
render_sidebar_summary()

render_workflow_stepper(active_step=1)
st.title("📝 Role Setup & Hiring Priorities")
st.caption("Choose a target role or upload your own job description, then fine-tune must-have skills.")

sample_jds_dir = PROJECT_ROOT / "data" / "sample_jds"
sample_files = {
    "Senior Java Backend Engineer": sample_jds_dir / "job_java_backend.txt",
    "Data Scientist (NLP / ML)": sample_jds_dir / "job_data_scientist.txt",
    "DevOps & Cloud Engineer": sample_jds_dir / "job_devops_engineer.txt",
    "Frontend Developer (React / UI)": sample_jds_dir / "job_frontend_developer.txt",
}

def _extract_uploaded_jd_text(uploaded_file) -> str:
    """Safely extract text from TXT, PDF, or DOCX uploaded JD."""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".txt":
        return uploaded_file.getvalue().decode("utf-8", errors="replace")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    try:
        if suffix == ".pdf":
            text, err = extract_text_from_pdf(tmp_path)
            return text if not err else ""
        elif suffix == ".docx":
            text, err = extract_text_from_docx(tmp_path)
            return text if not err else ""
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return ""


# Step 1: Source Selection
col_src1, col_src2 = st.columns([1, 2])
with col_src1:
    source_choice = st.radio(
        "Job Description Source",
        ["Ready-Made Role Templates", "Paste or Upload Custom JD"],
        index=0,
    )

selected_preset_text = ""
target_title = "Custom Software Role"

if source_choice == "Ready-Made Role Templates":
    with col_src2:
        preset_choice = st.selectbox("Pick a Role Template", list(sample_files.keys()))
        preset_path = sample_files[preset_choice]
        if preset_path.exists():
            selected_preset_text = preset_path.read_text(encoding="utf-8")
        target_title = preset_choice
else:
    with col_src2:
        uploaded_jd_file = st.file_uploader("Upload Job Description (TXT, PDF, DOCX)", type=["txt", "pdf", "docx"])
        target_title = st.text_input("Role Title", value="Senior Full Stack Engineer")
        if uploaded_jd_file is not None:
            extracted = _extract_uploaded_jd_text(uploaded_jd_file)
            if extracted.strip():
                selected_preset_text = extracted
            else:
                st.warning("Could not extract readable text from the uploaded file. You can paste the text below.")

# Track preset changes cleanly so text area updates when user switches templates
last_source_sig = f"{source_choice}:{target_title}:{len(selected_preset_text)}"
if st.session_state.get("_last_jd_source_sig") != last_source_sig and selected_preset_text:
    st.session_state["jd_editor_text"] = selected_preset_text
    st.session_state["_last_jd_source_sig"] = last_source_sig
elif "jd_editor_text" not in st.session_state:
    st.session_state["jd_editor_text"] = selected_preset_text or (
        st.session_state.active_jd.raw_text if st.session_state.active_jd else ""
    )

with st.expander("📄 View / Edit Job Description Text", expanded=(source_choice != "Ready-Made Role Templates")):
    jd_text = st.text_area("Job Description Content", key="jd_editor_text", height=220)

if st.button("✨ Extract Requirements from JD", type="primary"):
    if jd_text.strip():
        with st.spinner("Analyzing role requirements..."):
            parsed = parse_job_description(
                text=jd_text,
                job_id=f"JOB-{abs(hash(jd_text)) % 10000:04d}",
                title=target_title,
            )
            st.session_state.active_jd = parsed
            # Sync weight slider keys to new JD defaults
            for k, v in parsed.weights.items():
                st.session_state[f"slider_{k}"] = float(v)
        st.success(
            f"Loaded **{parsed.title}** — found **{len(parsed.mandatory_requirements)}** must-have "
            f"and **{len(parsed.preferred_requirements)}** nice-to-have skills."
        )
    else:
        st.warning("Please provide a job description before extracting requirements.")

st.divider()

if not st.session_state.active_jd:
    st.warning("Extract or choose a job description above to configure role requirements.")
    st.stop()

jd = st.session_state.active_jd

st.subheader(f"🎯 Configuring: {jd.title}")

# Basic Role Targets
c_exp, c_edu = st.columns(2)
with c_exp:
    jd.min_years_experience = st.number_input(
        "Minimum Experience (Years)",
        min_value=0.0,
        max_value=20.0,
        value=float(jd.min_years_experience),
        step=0.5,
    )

with c_edu:
    degree_options = {
        "High School Diploma": 1.0,
        "Associate's Degree": 2.0,
        "Bachelor's Degree": 3.0,
        "Master's Degree": 4.0,
        "Doctorate / PhD": 5.0,
    }
    current_deg_idx = 2
    for idx, (_, v) in enumerate(degree_options.items()):
        if abs(v - jd.target_degree_level) < 0.1:
            current_deg_idx = idx
            break
    deg_sel = st.selectbox("Target Education Level", list(degree_options.keys()), index=current_deg_idx)
    jd.target_degree_level = degree_options[deg_sel]
    jd.target_degree_name = deg_sel

st.write("")

# Must-Have vs Nice-to-Have Skills
col_mand, col_pref = st.columns(2)

with col_mand:
    st.markdown("#### 🔒 Must-Have Skills")
    st.caption("Candidates missing any of these are flagged (never silently hidden).")
    del_mand_idx = None
    for idx, req in enumerate(jd.mandatory_requirements):
        r_c1, r_c2, r_c3 = st.columns([3, 1.4, 0.8])
        with r_c1:
            st.markdown(f"**{req.name}**")
        with r_c2:
            req.weight = st.number_input(
                f"Weight for {req.name}",
                min_value=0.1,
                max_value=5.0,
                value=float(req.weight),
                step=0.1,
                key=f"mand_w_{jd.job_id}_{idx}",
                label_visibility="collapsed",
            )
        with r_c3:
            if st.button("✕", key=f"del_mand_{jd.job_id}_{idx}", help=f"Remove {req.name}"):
                del_mand_idx = idx
    if del_mand_idx is not None:
        jd.mandatory_requirements.pop(del_mand_idx)
        st.rerun()

with col_pref:
    st.markdown("#### ⭐ Nice-to-Have Skills")
    st.caption("Bonus skills that boost a candidate's overall match score.")
    del_pref_idx = None
    for idx, req in enumerate(jd.preferred_requirements):
        p_c1, p_c2, p_c3 = st.columns([3, 1.4, 0.8])
        with p_c1:
            st.markdown(f"**{req.name}**")
        with p_c2:
            req.weight = st.number_input(
                f"Weight for {req.name}",
                min_value=0.1,
                max_value=5.0,
                value=float(req.weight),
                step=0.1,
                key=f"pref_w_{jd.job_id}_{idx}",
                label_visibility="collapsed",
            )
        with p_c3:
            if st.button("✕", key=f"del_pref_{jd.job_id}_{idx}", help=f"Remove {req.name}"):
                del_pref_idx = idx
    if del_pref_idx is not None:
        jd.preferred_requirements.pop(del_pref_idx)
        st.rerun()

# Add Skill Bar
with st.form("add_req_form", clear_on_submit=True):
    f_c1, f_c2, f_c3 = st.columns([2.2, 1.5, 1])
    with f_c1:
        new_req_name = st.text_input("Add a Skill or Requirement", placeholder="e.g., Kafka, GraphQL, Terraform")
    with f_c2:
        new_req_type = st.selectbox("Priority", ["Must-Have", "Nice-to-Have"])
    with f_c3:
        new_req_weight = st.number_input("Importance", min_value=0.5, max_value=5.0, value=1.0, step=0.5)

    if st.form_submit_button("➕ Add Skill") and new_req_name.strip():
        req_obj = Requirement(
            name=new_req_name.strip(),
            is_mandatory=(new_req_type == "Must-Have"),
            weight=new_req_weight,
            category="general",
        )
        if req_obj.is_mandatory:
            jd.mandatory_requirements.append(req_obj)
        else:
            jd.preferred_requirements.append(req_obj)
        st.rerun()

st.divider()

# Scoring Priority Presets (User-friendly abstraction over weights)
st.markdown("### ⚖️ Scoring Priorities")
preset_profiles = {
    "Balanced (Recommended)": {"w_req": 0.35, "w_pref": 0.15, "w_sem": 0.25, "w_exp": 0.15, "w_edu": 0.10},
    "Skills-First": {"w_req": 0.45, "w_pref": 0.20, "w_sem": 0.20, "w_exp": 0.10, "w_edu": 0.05},
    "Experience-Heavy": {"w_req": 0.30, "w_pref": 0.10, "w_sem": 0.20, "w_exp": 0.30, "w_edu": 0.10},
}

p_cols = st.columns(3)
for idx, (pname, pweights) in enumerate(preset_profiles.items()):
    with p_cols[idx]:
        if st.button(pname, use_container_width=True):
            jd.weights = dict(pweights)
            for k, v in pweights.items():
                st.session_state[f"slider_{k}"] = float(v)
            st.rerun()

# Tuck raw weights & tau slider into Advanced Controls
with st.expander("⚙️ Advanced Scoring & Matching Controls"):
    st.caption("Fine-tune individual scoring factor weights (must sum to 1.0) and semantic similarity sensitivity.")
    for k, default_v in [("w_req", 0.35), ("w_pref", 0.15), ("w_sem", 0.25), ("w_exp", 0.15), ("w_edu", 0.10)]:
        if f"slider_{k}" not in st.session_state:
            st.session_state[f"slider_{k}"] = float(jd.weights.get(k, default_v))

    w_col1, w_col2, w_col3, w_col4, w_col5 = st.columns(5)
    with w_col1:
        w_req = st.slider("Required Skills", 0.0, 1.0, step=0.05, key="slider_w_req")
    with w_col2:
        w_pref = st.slider("Bonus Skills", 0.0, 1.0, step=0.05, key="slider_w_pref")
    with w_col3:
        w_sem = st.slider("Context Match", 0.0, 1.0, step=0.05, key="slider_w_sem")
    with w_col4:
        w_exp = st.slider("Experience", 0.0, 1.0, step=0.05, key="slider_w_exp")
    with w_col5:
        w_edu = st.slider("Education", 0.0, 1.0, step=0.05, key="slider_w_edu")

    w_sum = round(w_req + w_pref + w_sem + w_exp + w_edu, 3)
    col_sum1, col_sum2 = st.columns([2, 1])
    with col_sum1:
        if abs(w_sum - 1.0) < 1e-4:
            st.success(f"Weights sum to **{w_sum:.2f}** (Valid)")
            jd.weights = {"w_req": w_req, "w_pref": w_pref, "w_sem": w_sem, "w_exp": w_exp, "w_edu": w_edu}
        else:
            st.warning(f"Weights currently sum to **{w_sum:.2f}** — click Auto-Normalize.")
    with col_sum2:
        if st.button("Auto-Normalize to 1.0", use_container_width=True) and w_sum > 0:
            norm = {
                "w_req": round(w_req / w_sum, 3),
                "w_pref": round(w_pref / w_sum, 3),
                "w_sem": round(w_sem / w_sum, 3),
                "w_exp": round(w_exp / w_sum, 3),
                "w_edu": round(w_edu / w_sum, 3),
            }
            norm["w_req"] = round(norm["w_req"] + (1.0 - sum(norm.values())), 3)
            jd.weights = norm
            for k, v in norm.items():
                st.session_state[f"slider_{k}"] = float(v)
            st.rerun()

    jd.tau = st.slider(
        "Semantic Soft-Match Threshold (τ)",
        min_value=0.40,
        max_value=0.90,
        value=float(jd.tau),
        step=0.05,
        help="Minimum semantic similarity needed when an exact skill name isn't present.",
    )

st.write("")

# Primary Save & Continue CTA
cta1, cta2 = st.columns([1, 1])
with cta1:
    if st.button("💾 Save Active Role", use_container_width=True):
        save_job(jd)
        st.session_state.active_jd = jd
        st.success(f"Saved **{jd.title}**!")
with cta2:
    if st.button("🚀 Save & Screen Candidates →", type="primary", use_container_width=True):
        save_job(jd)
        st.session_state.active_jd = jd
        st.switch_page("pages/2_Candidate_Screening_Pipeline.py")

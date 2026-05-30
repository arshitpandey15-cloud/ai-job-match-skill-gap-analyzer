from __future__ import annotations

from pathlib import Path
import sys

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.skill_extractor import build_recommendations, compare_skills
from src.models.train_model import combine_text, train


MODEL_PATH = ROOT / "models" / "job_match_model.joblib"


st.set_page_config(page_title="AI Job Match Analyzer", page_icon="ML", layout="wide")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return train()
    return joblib.load(MODEL_PATH)


st.title("AI Job Match & Skill Gap Analyzer")

left, right = st.columns(2)
with left:
    resume_text = st.text_area(
        "Resume text",
        height=280,
        placeholder="Paste your resume summary, projects, skills, and experience...",
    )
with right:
    job_description = st.text_area(
        "Job description",
        height=280,
        placeholder="Paste the job description here...",
    )

analyze = st.button("Analyze Match", type="primary", use_container_width=True)

if analyze:
    if not resume_text.strip() or not job_description.strip():
        st.warning("Please add both resume text and a job description.")
    else:
        model = load_model()
        skill_match = compare_skills(resume_text, job_description)
        model_input = combine_text(
            {
                "resume_text": resume_text,
                "job_description": job_description,
            }
        )
        probability = model.predict_proba([model_input])[0][1]

        metric_cols = st.columns(3)
        metric_cols[0].metric("ML match score", f"{probability * 100:.1f}%")
        metric_cols[1].metric("Skill overlap", f"{skill_match.overlap_ratio * 100:.1f}%")
        metric_cols[2].metric("Missing skills", str(len(skill_match.missing_skills)))

        result_cols = st.columns(2)
        with result_cols[0]:
            st.subheader("Matched skills")
            if skill_match.matched_skills:
                st.write(", ".join(skill_match.matched_skills))
            else:
                st.write("No tracked skills matched yet.")

        with result_cols[1]:
            st.subheader("Skill gaps")
            if skill_match.missing_skills:
                st.write(", ".join(skill_match.missing_skills))
            else:
                st.write("No tracked job skills are missing.")

        recommendations = build_recommendations(skill_match.missing_skills)
        if recommendations:
            st.subheader("Recommendations")
            for recommendation in recommendations:
                st.write(f"- {recommendation}")

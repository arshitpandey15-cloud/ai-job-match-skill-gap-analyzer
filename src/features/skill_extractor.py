from __future__ import annotations

from dataclasses import dataclass

from src.preprocessing.text_cleaner import clean_text


SKILLS = {
    "python",
    "sql",
    "pandas",
    "numpy",
    "scikit-learn",
    "sklearn",
    "machine learning",
    "statistics",
    "nlp",
    "transformers",
    "fastapi",
    "flask",
    "docker",
    "aws",
    "postgresql",
    "mysql",
    "tableau",
    "power bi",
    "react",
    "typescript",
    "java",
    "spring boot",
    "kubernetes",
    "pytorch",
    "tensorflow",
    "opencv",
    "a b testing",
    "model deployment",
    "dashboard",
}


@dataclass(frozen=True)
class SkillMatch:
    matched_skills: list[str]
    missing_skills: list[str]
    overlap_ratio: float


def extract_skills(text: str) -> set[str]:
    cleaned = clean_text(text)
    found = {skill for skill in SKILLS if skill in cleaned}

    if "sklearn" in found:
        found.add("scikit-learn")

    return found


def compare_skills(resume_text: str, job_description: str) -> SkillMatch:
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)

    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)
    overlap_ratio = len(matched) / len(job_skills) if job_skills else 0.0

    return SkillMatch(
        matched_skills=matched,
        missing_skills=missing,
        overlap_ratio=round(overlap_ratio, 3),
    )


def build_recommendations(missing_skills: list[str]) -> list[str]:
    return [
        f"Add a concrete project or achievement showing {skill}."
        for skill in missing_skills[:5]
    ]

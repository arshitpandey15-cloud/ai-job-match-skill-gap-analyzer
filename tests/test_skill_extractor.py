from src.features.skill_extractor import compare_skills, extract_skills


def test_extract_skills_finds_known_terms():
    skills = extract_skills("Built Python NLP APIs with FastAPI and Docker.")

    assert "python" in skills
    assert "nlp" in skills
    assert "fastapi" in skills
    assert "docker" in skills


def test_compare_skills_identifies_missing_terms():
    result = compare_skills(
        "Python SQL dashboard project",
        "Need Python SQL Docker and machine learning",
    )

    assert result.matched_skills == ["python", "sql"]
    assert "docker" in result.missing_skills
    assert "machine learning" in result.missing_skills
    assert result.overlap_ratio == 0.5

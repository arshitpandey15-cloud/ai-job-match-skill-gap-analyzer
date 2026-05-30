# AI Job Match & Skill Gap Analyzer

An end-to-end machine learning project that compares a resume against a job description, predicts match strength, extracts skill gaps, and recommends improvements.

## Why this project is resume-ready

This project is designed to show practical ML engineering, not just model training:

- NLP preprocessing for resumes and job descriptions
- Feature engineering with TF-IDF and skill overlap signals
- Baseline supervised model with evaluation metrics
- Interactive Streamlit app for demos
- Explainable output: matched skills, missing skills, and improvement suggestions
- Testable Python modules and a Docker-ready structure

## Project Structure

```text
.
├── app/
│   └── streamlit_app.py
├── data/
│   └── sample_resume_jobs.csv
├── src/
│   ├── features/
│   │   └── skill_extractor.py
│   ├── models/
│   │   └── train_model.py
│   └── preprocessing/
│       └── text_cleaner.py
├── tests/
│   └── test_skill_extractor.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quick Start

Create a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the baseline model:

```bash
python -m src.models.train_model
```

Run the app:

```bash
streamlit run app/streamlit_app.py
```

Run tests:

```bash
pytest
```

## Resume Bullet Example

Built an end-to-end NLP/ML application that analyzes resume-to-job fit using TF-IDF similarity, supervised classification, skill extraction, and explainable recommendations; packaged the workflow with a Streamlit UI, tests, and Docker support.

## Next Upgrades

- Replace TF-IDF similarity with Sentence-BERT embeddings
- Add PDF resume parsing with `pypdf`
- Add SHAP explanations for model predictions
- Deploy with Streamlit Community Cloud, Render, or Hugging Face Spaces
- Expand training data using public job descriptions and generated labeled pairs

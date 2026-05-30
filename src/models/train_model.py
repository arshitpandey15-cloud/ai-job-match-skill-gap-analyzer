from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features.skill_extractor import compare_skills
from src.preprocessing.text_cleaner import clean_text


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "sample_resume_jobs.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "job_match_model.joblib"


def combine_text(row: pd.Series) -> str:
    skill_match = compare_skills(row["resume_text"], row["job_description"])
    return " ".join(
        [
            clean_text(row["resume_text"]),
            "[JOB]",
            clean_text(row["job_description"]),
            f"[SKILL_OVERLAP_{int(skill_match.overlap_ratio * 100)}]",
        ]
    )


def train() -> Pipeline:
    df = pd.read_csv(DATA_PATH)
    df["model_text"] = df.apply(combine_text, axis=1)

    x_train, x_test, y_train, y_test = train_test_split(
        df["model_text"],
        df["label"],
        test_size=0.3,
        random_state=42,
        stratify=df["label"],
    )

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    print(classification_report(y_test, predictions, zero_division=0))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    return pipeline


if __name__ == "__main__":
    train()

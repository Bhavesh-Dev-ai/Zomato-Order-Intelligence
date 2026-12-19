import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path("data")
MODELS = Path("models")
REPORTS = Path("reports")
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)


def main():
    # 1. Ticket Triage Classifier
    tickets = pd.read_csv(DATA / "tickets.csv")
    X_tr, X_te, y_tr, y_te = train_test_split(
        tickets["text"], tickets["category"], test_size=0.25, random_state=42, stratify=tickets["category"]
    )
    triage = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    triage.fit(X_tr, y_tr)
    preds = triage.predict(X_te)
    acc = accuracy_score(y_te, preds)
    f1 = f1_score(y_te, preds, average="macro")
    joblib.dump(triage, MODELS / "ticket_triage.joblib")

    # 2. Policy QA Retriever with Abstention Guardrail
    docs = json.loads((DATA / "help_center.json").read_text())
    qa_eval = json.loads((DATA / "qa_eval.json").read_text())

    vec = TfidfVectorizer(ngram_range=(1, 2))
    doc_mat = vec.fit_transform([d["text"] for d in docs])
    joblib.dump({"vectorizer": vec, "doc_mat": doc_mat, "docs": docs}, MODELS / "rag_index.joblib")

    hits = 0
    threshold = 0.18
    for item in qa_eval:
        qv = vec.transform([item["q"]])
        sims = cosine_similarity(qv, doc_mat).ravel()
        best_idx = int(np.argmax(sims))
        pred_id = "ABSTAIN" if sims[best_idx] < threshold else docs[best_idx]["id"]
        if pred_id == item["expected_doc"]:
            hits += 1

    report = [
        "# Part D — Support Assistant (Triage & Policy QA)",
        f"- Ticket triage Accuracy: {acc:.3f}, Macro-F1: {f1:.3f}",
        f"- Policy QA Hit@1 (with abstention guardrail): {hits}/{len(qa_eval)} ({hits / len(qa_eval):.2%})",
    ]
    (REPORTS / "part_d_support.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
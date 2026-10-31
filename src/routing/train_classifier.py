"""
Entraîne le classifieur du LLM Router : TF-IDF (features textuelles) +
Régression Logistique (modèle simple, interprétable, rapide) pour prédire
si une question est "simple" (-> modèle local) ou "complexe" (-> cloud).

Usage:
    python train_classifier.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "routing" / "questions_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "routing" / "router_classifier.joblib"


def main():
    if not DATA_PATH.exists():
        print(f"{DATA_PATH} introuvable. Lance d'abord generate_training_data.py.")
        return

    df = pd.read_csv(DATA_PATH)
    print(f"{len(df)} questions chargées ({df['label'].value_counts().to_dict()})")

    X_train, X_test, y_train, y_test = train_test_split(
        df["question"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    # Pipeline unique (vectorizer + classifieur) : on sauvegarde l'ensemble
    # d'un coup, pas besoin de gérer deux fichiers séparés à l'usage.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2000, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("\n--- Évaluation sur le jeu de test ---")
    print(classification_report(y_test, y_pred))
    print("Matrice de confusion (lignes=vrai, colonnes=prédit) :")
    print(confusion_matrix(y_test, y_pred, labels=["simple", "complex"]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModèle sauvegardé -> {MODEL_PATH}")


if __name__ == "__main__":
    main()

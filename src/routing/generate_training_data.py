"""
Génère un dataset synthétique de questions étiquetées "simple" ou "complexe"
via Llama 3 local, pour entraîner le classifieur du LLM Router.

Une question "simple" porte sur un seul fait/chiffre, une seule entreprise,
sans calcul ni comparaison. Une question "complexe" nécessite une
comparaison inter-entreprises, un calcul, une analyse de tendance
multi-année, ou un raisonnement ("pourquoi", "comment").

Usage:
    python generate_training_data.py
"""

import csv
import random
from pathlib import Path

import ollama

OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "routing" / "questions_dataset.csv"
MODEL = "llama3"
N_CALLS_PER_CLASS = 30  # une entreprise différente ciblée à chaque appel -> beaucoup plus de diversité

COMPANIES = ["Apple", "Microsoft", "NVIDIA", "Amazon", "Tesla", "Google", "Meta"]

SIMPLE_PROMPT = """Génère 10 questions simples et factuelles qu'un utilisateur \
pourrait poser sur le rapport financier (10-K) de {company}. Une question \
simple porte sur UN SEUL chiffre ou fait précis, sur CETTE SEULE entreprise \
({company}), sans comparaison ni calcul.

Exemples de style attendu (à ne PAS recopier, juste illustratifs) :
What was {company}'s revenue last year?
How many employees does {company} have?
What are {company}'s main business segments?

Varie le vocabulaire et l'angle des questions (revenus, effectifs, risques, \
segments, R&D, marges...). Réponds avec UNE question par ligne, sans \
numérotation, sans introduction ni conclusion, juste les 10 questions."""

COMPLEX_PROMPT = """Génère 10 questions complexes impliquant {company} et au \
moins une autre entreprise parmi : {other_companies}. Une question complexe \
nécessite une comparaison entre plusieurs entreprises, un calcul, une \
analyse de tendance sur plusieurs années, ou un raisonnement ("pourquoi",
"comment").

Exemples de style attendu (à ne PAS recopier, juste illustratifs) :
Compare {company}'s R&D spending to another tech company.
Why might {company}'s margins differ from its competitors?
What is {company}'s revenue growth rate compared to the industry?

Varie le vocabulaire et l'angle des questions. Réponds avec UNE question \
par ligne, sans numérotation, sans introduction ni conclusion, juste les \
10 questions."""


def generate_questions(prompt: str) -> list[str]:
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.9},  # variance voulue ici, contrairement au Query Rewriting
    )
    lines = response["message"]["content"].strip().split("\n")
    return [line.strip("-•*123456789. ").strip() for line in lines if line.strip()]


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    # --- Questions simples : une entreprise différente à chaque appel ---
    seen = set()
    for i in range(N_CALLS_PER_CLASS):
        company = COMPANIES[i % len(COMPANIES)]
        print(f"[simple] appel {i + 1}/{N_CALLS_PER_CLASS} ({company})...")
        try:
            questions = generate_questions(SIMPLE_PROMPT.format(company=company))
        except Exception as e:
            print(f"  Erreur: {e}")
            continue
        for q in questions:
            if q and len(q) > 10 and q.lower() not in seen and "?" in q:
                seen.add(q.lower())
                rows.append({"question": q, "label": "simple"})
    print(f"[simple] {sum(1 for r in rows if r['label'] == 'simple')} questions uniques.\n")

    # --- Questions complexes : entreprise principale + concurrents explicites ---
    seen = set()
    for i in range(N_CALLS_PER_CLASS):
        company = COMPANIES[i % len(COMPANIES)]
        others = random.sample([c for c in COMPANIES if c != company], k=2)
        print(f"[complex] appel {i + 1}/{N_CALLS_PER_CLASS} ({company} vs {others})...")
        try:
            questions = generate_questions(
                COMPLEX_PROMPT.format(company=company, other_companies=", ".join(others))
            )
        except Exception as e:
            print(f"  Erreur: {e}")
            continue
        for q in questions:
            if q and len(q) > 10 and q.lower() not in seen and "?" in q:
                seen.add(q.lower())
                rows.append({"question": q, "label": "complex"})
    print(f"[complex] {sum(1 for r in rows if r['label'] == 'complex')} questions uniques.\n")

    with OUTPUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)

    n_simple = sum(1 for r in rows if r["label"] == "simple")
    n_complex = sum(1 for r in rows if r["label"] == "complex")
    print(f"Total: {len(rows)} questions ({n_simple} simples, {n_complex} complexes)")
    print(f"Sauvegardé -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
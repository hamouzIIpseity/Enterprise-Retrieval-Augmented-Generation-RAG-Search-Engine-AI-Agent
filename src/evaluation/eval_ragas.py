"""
Évaluation automatique du pipeline RAG avec Ragas.

Métriques calculées :
- faithfulness       : la réponse est-elle bien ancrée dans le contexte
                        fourni, ou invente-t-elle des informations ? (détecte
                        exactement le type d'hallucination observé sur la
                        question NVIDIA R&D)
- answer_relevancy   : la réponse répond-elle vraiment à la question posée ?
- context_precision  : parmi les chunks récupérés, combien sont réellement
                        utiles à la réponse ? (nécessite une réponse de
                        référence, "ground_truth")
- context_recall     : le retrieval a-t-il ramené TOUTE l'info nécessaire
                        pour répondre correctement ? (nécessite aussi un
                        ground_truth)

Important : faithfulness et answer_relevancy ne nécessitent PAS de
ground_truth (elles jugent la cohérence interne question/contexte/réponse).
context_precision et context_recall en nécessitent un — c'est pour ça que le
jeu d'évaluation ci-dessous a un champ ground_truth optionnel : les questions
qui en ont un sont évaluées sur les 4 métriques, les autres seulement sur les
2 premières.

Le juge (LLM qui note les réponses) est ici Ollama/Llama 3 en local, pour
rester cohérent avec le choix "zéro coût" du reste du pipeline. Les
embeddings utilisés par Ragas pour answer_relevancy réutilisent le même
modèle bge-small que le reste du projet.

Usage:
    python eval_ragas.py
"""

import sys
from pathlib import Path

from datasets import Dataset
from langchain_ollama import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

# generate.py est dans src/rag/, pas dans src/evaluation/ -> on l'ajoute au
# path pour pouvoir l'importer sans transformer le projet en package installé
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from generate import RAGPipeline  # noqa: E402
 
# --- Jeu d'évaluation ---
# ground_truth = None -> question évaluée seulement sur faithfulness/relevancy
# ground_truth rempli  -> évaluée aussi sur context_precision/recall
#
# TODO: complète les ground_truth manquants en vérifiant toi-même les
# chiffres exacts dans data/chunks/all_chunks.jsonl (comme on l'a fait pour
# Apple). Plus ce jeu est riche et vérifié à la main, plus l'évaluation est
# crédible dans ton projet CV.
EVAL_SET = [
    {
        "question": "What was Apple's total net sales in 2024?",
        "ground_truth": "Apple's total net sales in fiscal year 2024 were $391,035 million.",
    },
    {
        "question": "How much did NVIDIA spend on research and development?",
        "ground_truth": "NVIDIA has invested over $76.7 billion in research and development since its inception.", 
    },
    {
        "question": "What are the main risk factors for Tesla?",
        "ground_truth": "Tesla's primary risk factors span several operational, strategic, and financial categories: 1) Production and scaling complexities, particularly with new manufacturing technologies and factories. 2) Execution and development delays regarding highly anticipated AI products, autonomous vehicles (Robotaxi), and software features. 3) Supply chain and component constraints, along with exposure to shifting global trade policies and tariffs. 4) Market demand volatility and intense competition within both the automotive and energy storage sectors. 5) Evolving legal and regulatory challenges surrounding vehicle safety, data governance, and autonomous driving compliance.",
    },
]
 
 
def build_ragas_dataset(pipeline: RAGPipeline) -> tuple[Dataset, Dataset]:
    """Exécute le pipeline RAG sur EVAL_SET et construit deux datasets Ragas :
    un complet (pour faithfulness/answer_relevancy) et un filtré sur les
    questions ayant un ground_truth (pour context_precision/recall)."""
    rows_full = []
    rows_with_gt = []
 
    for item in EVAL_SET:
        result = pipeline.answer(item["question"])
 
        row = {
            "question": item["question"],
            "answer": result["answer"],
            "contexts": result["contexts"],
        }
        rows_full.append(row)
 
        if item["ground_truth"]:
            rows_with_gt.append({**row, "ground_truth": item["ground_truth"]})
 
    return Dataset.from_list(rows_full), Dataset.from_list(rows_with_gt)
 
 
def main():
    print("Initialisation du pipeline RAG...")
    pipeline = RAGPipeline()

    print("Génération des réponses sur le jeu d'évaluation...")
    dataset_full, dataset_with_gt = build_ragas_dataset(pipeline)

    # Juge local (zéro coût), cohérent avec le reste du pipeline
    judge_llm = LangchainLLMWrapper(ChatOllama(model="llama3"))
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    )

    print(f"\nÉvaluation faithfulness + answer_relevancy sur {len(dataset_full)} questions...")
    results_basic = evaluate(
        dataset_full,
        metrics=[faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    print("\nMoyenne agrégée :", results_basic)
    
    print("\nDétail par question :")
    df_basic = results_basic.to_pandas()
    
    # CORRECTION ICI : Détection dynamique de la colonne contenant la question
    col_q_basic = "user_input" if "user_input" in df_basic.columns else "question"
    
    for _, row in df_basic.iterrows():
        # Utilisation de .get() pour éviter tout KeyError futur
        q_text = row.get(col_q_basic, "Question inconnue")
        f_score = row.get('faithfulness', 0.0)
        r_score = row.get('answer_relevancy', 0.0)
        
        # Gestion propre de l'affichage si le score est None (Ragas peut parfois échouer à noter)
        f_str = f"{f_score:.3f}" if f_score is not None else "N/A"
        r_str = f"{r_score:.3f}" if r_score is not None else "N/A"
        
        print(f"  - {q_text[:60]:<60} faithfulness={f_str}  answer_relevancy={r_str}")

    if len(dataset_with_gt) > 0:
        print(f"\nÉvaluation context_precision + context_recall sur "
              f"{len(dataset_with_gt)} questions (avec ground_truth)...")
        results_with_gt = evaluate(
            dataset_with_gt,
            metrics=[context_precision, context_recall],
            llm=judge_llm,
            embeddings=judge_embeddings,
        )
        print("\nMoyenne agrégée (avec Ground Truth) :", results_with_gt)
        
        print("\nDétail par question (Context metrics) :")
        df_with_gt = results_with_gt.to_pandas()
        
        # Même sécurité pour le second DataFrame
        col_q_gt = "user_input" if "user_input" in df_with_gt.columns else "question"
        
        for _, row in df_with_gt.iterrows():
            q_text = row.get(col_q_gt, "Question inconnue")
            p_score = row.get('context_precision', 0.0)
            rec_score = row.get('context_recall', 0.0)
            
            p_str = f"{p_score:.3f}" if p_score is not None else "N/A"
            rec_str = f"{rec_score:.3f}" if rec_score is not None else "N/A"
            
            print(f"  - {q_text[:60]:<60} context_precision={p_str}  context_recall={rec_str}")
    else:
        print("\nAucune question avec ground_truth -> context_precision/"
              "recall non calculés. Remplis les TODO dans EVAL_SET.")


if __name__ == "__main__":
    main()
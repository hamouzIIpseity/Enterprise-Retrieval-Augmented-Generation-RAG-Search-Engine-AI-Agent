"""
Pipeline RAG complet : retrieval hybride (dense + BM25 + reranking) puis
génération de la réponse finale par un LLM local via Ollama.

Prérequis :
    1. Installer Ollama : https://ollama.com/download
    2. Télécharger le modèle : `ollama pull llama3`
    3. Ollama doit tourner en arrière-plan (lancé automatiquement après
       installation, sinon `ollama serve`)

Usage:
    python generate.py
"""

import os
import sys
from dataclasses import replace
from pathlib import Path

import ollama

from hybrid_search import HybridRetriever

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "routing"))
from routing.router import LOCAL_MODEL_NAME, estimate_cost, route_question  # noqa: E402

OLLAMA_MODEL = "llama3"
OPENAI_MODEL = "gpt-4o-mini"
TOP_K_CONTEXT = 5

SYSTEM_PROMPT = """Tu es un assistant qui répond à des questions sur des \
rapports financiers (10-K) d'entreprises cotées, en te basant UNIQUEMENT sur \
le contexte fourni ci-dessous.

Règles strictes :
- Réponds uniquement à partir du contexte fourni, jamais de tes connaissances \
générales.
- Si le contexte ne contient pas l'information demandée, dis-le clairement \
plutôt que d'inventer une réponse.
- Cite systématiquement l'entreprise (ticker) et la section source de chaque \
information utilisée.
- Pour les chiffres financiers, sois précis et cite le chiffre exact tel \
qu'il apparaît dans le contexte."""


def build_context_block(chunks: list[dict]) -> str:
    """Formate les chunks récupérés en un bloc de contexte lisible pour le
    prompt, avec la source clairement identifiée pour chaque extrait."""
    blocks = []
    for i, chunk in enumerate(chunks, 1):
        blocks.append(
            f"[Extrait {i} — {chunk['ticker']} / {chunk['section_title']}]\n"
            f"{chunk['content']}"
        )
    return "\n\n".join(blocks)


def _estimate_tokens(text: str) -> int:
    """Approximation grossière (pas de vrai tokenizer, volontairement léger)."""
    return int(len(text.split()) * 1.3)


def _call_local(system_prompt: str, user_prompt: str) -> str:
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response["message"]["content"]


def _call_cloud(system_prompt: str, user_prompt: str) -> str:
    """Appelle réellement l'API OpenAI si une clé est configurée. Sinon,
    retombe sur le modèle local — le routeur reste démontrable dans l'UI
    (modèle choisi, coût estimé) sans forcer l'utilisateur à payer pour
    tester le projet."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        answer = _call_local(system_prompt, user_prompt)
        return f"[Note: OPENAI_API_KEY absente, réponse générée en local à la place]\n\n{answer}"

    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content


class RAGPipeline:
    def __init__(self):
        self.retriever = HybridRetriever()

    def answer(
        self,
        question: str,
        top_k: int = TOP_K_CONTEXT,
        force_local: bool = False,
        use_query_rewriting: bool = True,
    ) -> dict:
        retrieved_chunks = self.retriever.search(
            question, top_k=top_k, use_query_rewriting=use_query_rewriting
        )
        context = build_context_block(retrieved_chunks)
        user_prompt = f"Contexte :\n{context}\n\nQuestion : {question}"

        routing = route_question(question)

        # Mode "forcer local" : on garde la complexité détectée pour info/
        # transparence dans l'UI, mais on override la décision de routing.
        if force_local and routing.is_cloud:
            routing = replace(
                routing,
                is_cloud=False,
                model_name=LOCAL_MODEL_NAME,
                reasoning=(
                    f"Aurait été routé vers le cloud ({routing.reasoning}), "
                    f"mais mode 'local uniquement' forcé par l'utilisateur."
                ),
            )

        if routing.is_cloud:
            answer_text = _call_cloud(SYSTEM_PROMPT, user_prompt)
        else:
            answer_text = _call_local(SYSTEM_PROMPT, user_prompt)

        input_tokens = _estimate_tokens(SYSTEM_PROMPT + user_prompt)
        output_tokens = _estimate_tokens(answer_text)
        cost = estimate_cost(routing.is_cloud, input_tokens, output_tokens)

        return {
            "question": question,
            "answer": answer_text,
            "contexts": [c["content"] for c in retrieved_chunks],
            "rewritten_query": self.retriever.last_rewritten_query,
            "sources": [
                {"ticker": c["ticker"], "section": c["section_title"], "type": c["type"]}
                for c in retrieved_chunks
            ],
            "routing": {
                "complexity": routing.complexity,
                "model_name": routing.model_name,
                "is_cloud": routing.is_cloud,
                "reasoning": routing.reasoning,
                "method": routing.method,
                "estimated_cost_usd": cost,
            },
        }


def main():
    pipeline = RAGPipeline()

    test_questions = [
        "What was Apple's total net sales in 2024?",
        "How much did NVIDIA spend on research and development?",
    ]

    for question in test_questions:
        print("\n" + "=" * 80)
        print(f"QUESTION: {question}")
        print("=" * 80)

        result = pipeline.answer(question)
        print(f"\nRÉPONSE:\n{result['answer']}")
        print(f"\nROUTING: {result['routing']['model_name']} "
              f"(coût estimé: ${result['routing']['estimated_cost_usd']})")
        print("\nSOURCES UTILISÉES:")
        for src in result["sources"]:
            print(f"  - {src['ticker']} | {src['type']} | {src['section']}")


if __name__ == "__main__":
    main()
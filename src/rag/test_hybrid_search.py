"""
Compare le retrieval dense-seul (ancien pipeline) vs hybride+reranking
(nouveau pipeline) sur les mêmes questions, pour valider concrètement
l'apport du Hybrid Search + Reranking — en particulier sur la remontée
des tableaux financiers.

Usage:
    python test_hybrid_search.py
"""

from hybrid_search import HybridRetriever

TEST_QUERIES = [
    "What was Apple's total net sales in 2024?",
    "What are the main risk factors for Tesla?",
    "How much did NVIDIA spend on research and development?",
    "What is Amazon's revenue breakdown by segment?",
]


def print_results(results: list[dict], label: str):
    print(f"\n--- {label} ---")
    for i, r in enumerate(results, 1):
        preview = r["content"][:150].replace("\n", " ")
        score = r.get("rerank_score", r.get("score", 0))
        print(f"  [{i}] score={score:.3f} | ticker={r['ticker']} | type={r['type']} | "
              f"section={r['section_title'][:45]}")
        print(f"      {preview}...")


def main():
    retriever = HybridRetriever()

    for query in TEST_QUERIES:
        print("\n" + "=" * 80)
        print(f"QUESTION: {query}")
        print("=" * 80)

        dense_scored = retriever.dense_search_scored(query, top_k=5)
        dense_only = [
            {**retriever.chunk_by_id[cid], "score": score}
            for cid, score in dense_scored
        ]
        print_results(dense_only, "DENSE SEUL (top 5)")

        hybrid_reranked = retriever.search(query, top_k=5)
        print_results(hybrid_reranked, "HYBRIDE + RERANKING + FILTRE ENTREPRISE (top 5)")


if __name__ == "__main__":
    main()

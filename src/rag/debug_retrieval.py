"""
Diagnostic : compare deux formulations de la même question ("avec/sans le
mot 'total'") pour localiser précisément à quelle étape du pipeline
(dense, BM25, fusion, reranking) le bon chunk sort du classement.

Usage:
    python debug_retrieval.py
"""

from hybrid_search import HybridRetriever

QUERIES = [
    "What was Apple's total net sales in 2024?",
    "What was Apple's net sales in 2024?",
]

# Chunk cible : celui qui contient la vraie réponse (le tableau Item 8 avec
# Products/Services/Total net sales). On l'identifie par un bout de contenu
# suffisamment unique plutôt que par chunk_id (qui peut varier d'une
# réindexation à l'autre).
TARGET_SNIPPET = "total cost of sales"


def find_target_chunk_id(retriever: HybridRetriever) -> str:
    for chunk in retriever.chunks:
        if (
            chunk["ticker"] == "AAPL"
            and chunk["type"] == "table"
            and TARGET_SNIPPET in chunk["content"].lower()
        ):
            return chunk["chunk_id"]
    raise ValueError("Chunk cible introuvable — ajuste TARGET_SNIPPET.")


def rank_of(chunk_id: str, ranked_ids: list[str]) -> str:
    return str(ranked_ids.index(chunk_id) + 1) if chunk_id in ranked_ids else "absent du top"


def main():
    retriever = HybridRetriever()
    target_id = find_target_chunk_id(retriever)
    print(f"Chunk cible identifié : {target_id}\n")

    for query in QUERIES:
        print("=" * 80)
        print(f"QUESTION: {query}")
        print("=" * 80)

        dense_ids = retriever.dense_search(query, top_k=20, ticker_filter="AAPL")
        bm25_ids = retriever.bm25_search(query, top_k=20, ticker_filter="AAPL")
        fused_ids = retriever.reciprocal_rank_fusion([dense_ids, bm25_ids])
        reranked = retriever.rerank(query, fused_ids, top_k=10)
        reranked_ids = [c["chunk_id"] for c in reranked]

        print(f"  Rang en DENSE (top 20)         : {rank_of(target_id, dense_ids)}")
        print(f"  Rang en BM25 (top 20)          : {rank_of(target_id, bm25_ids)}")
        print(f"  Rang après fusion RRF          : {rank_of(target_id, fused_ids[:20])}")
        print(f"  Rang après reranking (top 10)  : {rank_of(target_id, reranked_ids)}")

        rewritten = retriever.rewrite_query(query)
        print(f"  Reformulation LLM              : {rewritten!r}")

        full_pipeline_results = retriever.search(query, top_k=10, use_query_rewriting=True)
        full_pipeline_ids = [c["chunk_id"] for c in full_pipeline_results]
        print(f"  Rang AVEC Query Rewriting       : {rank_of(target_id, full_pipeline_ids)}")
        print()


if __name__ == "__main__":
    main()
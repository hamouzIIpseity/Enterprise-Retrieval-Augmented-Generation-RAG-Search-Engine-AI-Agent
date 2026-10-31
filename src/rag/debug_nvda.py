from hybrid_search import HybridRetriever


def main():
    r = HybridRetriever()
    target_id = None
    for c in r.chunks:
        if c["ticker"] == "NVDA" and c["type"] == "table" and "60,922" in c["content"]:
            target_id = c["chunk_id"]
            break
    print(f"Chunk cible: {target_id}\n")

    for q in ["What was Nvidia revenue in 2024?", "What was Nvidia revenues in 2024?"]:
        print(f"--- {q} ---")
        # Query rewriting DÉSACTIVÉ : uniquement dense + BM25 + reranking,
        # zéro appel LLM, donc zéro source de non-déterminisme possible.
        results = r.search(q, top_k=10, use_query_rewriting=False)
        result_ids = [c["chunk_id"] for c in results]
        rank = str(result_ids.index(target_id) + 1) if target_id in result_ids else "absent"
        print(f"  Rang pipeline complet (SANS query rewriting): {rank}")

        bm25_ids = r.bm25_search(q, top_k=30, ticker_filter="NVDA")
        rank_bm25 = str(bm25_ids.index(target_id) + 1) if target_id in bm25_ids else "absent"
        print(f"  Rang BM25 brut (top 30): {rank_bm25}")

        # Vérification directe des tokens produits pour ce couple de mots
        from hybrid_search import tokenize
        print(f"  Tokens de 'revenue'  : {tokenize('revenue')}")
        print(f"  Tokens de 'revenues' : {tokenize('revenues')}")
        print()


if __name__ == "__main__":
    main()
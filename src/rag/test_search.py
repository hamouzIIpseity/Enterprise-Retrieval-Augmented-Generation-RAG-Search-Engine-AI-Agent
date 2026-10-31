"""
Test rapide de retrieval sémantique sur la collection Qdrant.
Permet de valider "à l'oeil" que la recherche vectorielle retrouve
les bons passages 

Usage:
    python test_search.py
"""

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "sec_filings"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 5

# Questions de test volontairement variées : une factuelle simple (chiffre
# précis), une qui nécessite de trouver un tableau, une plus interprétative.
TEST_QUERIES = [
    "What was Apple's total net sales in 2025?",
    "What are the main risk factors for Tesla?",
    "How much did NVIDIA spend on research and development?",
    "What is Amazon's revenue breakdown by segment?",
]


def search(client: QdrantClient, model: SentenceTransformer, query: str, ticker_filter: str | None = None):
    query_vector = model.encode(f"query: {query}", normalize_embeddings=True).tolist()

    query_filter = None
    if ticker_filter:
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        query_filter = Filter(
            must=[FieldCondition(key="ticker", match=MatchValue(value=ticker_filter))]
        )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=TOP_K,
    )
    return results.points


def main():
    print(f"Chargement du modèle ({EMBEDDING_MODEL})...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    client = QdrantClient(url=QDRANT_URL)

    for query in TEST_QUERIES:
        print("\n" + "=" * 80)
        print(f"QUESTION: {query}")
        print("=" * 80)

        results = search(client, model, query)
        for i, r in enumerate(results, 1):
            payload = r.payload
            # Gestion d'un preview propre du texte
            content = payload.get("content", "") if payload else ""
            content_preview = content[:200].replace("\n", " ")
            
            ticker = payload.get("ticker", "N/A") if payload else "N/A"
            doc_type = payload.get("type", "N/A") if payload else "N/A"
            section = payload.get("section_title", "N/A") if payload else "N/A"

            print(f"\n  [{i}] score={r.score:.3f} | ticker={ticker} | "
                  f"type={doc_type} | section={section[:50]}")
            print(f"      {content_preview}...")


if __name__ == "__main__":
    main()

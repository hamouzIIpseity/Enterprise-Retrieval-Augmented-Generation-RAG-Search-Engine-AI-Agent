"""
Embedde les chunks (data/chunks/all_chunks.jsonl) avec un modèle
open-source local (BAAI/bge-small-en-v1.5) et les indexe dans Qdrant.

Prérequis : Qdrant doit tourner (docker-compose up -d à la racine du projet).

Usage:
    python embed_and_index.py
"""

import json
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path(__file__).resolve().parents[2] / "data" / "chunks" / "all_chunks.jsonl"

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "sec_filings"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384  # dimension native de bge-small
BATCH_SIZE = 32


def load_chunks() -> list[dict]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"{CHUNKS_PATH} introuvable. Lance d'abord chunking.py."
        )
    chunks = []
    with CHUNKS_PATH.open() as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def get_or_create_collection(client: QdrantClient) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"Collection '{COLLECTION_NAME}' existe déjà, elle sera réutilisée.")
        return
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )
    print(f"Collection '{COLLECTION_NAME}' créée.")


def main():
    print(f"Chargement du modèle d'embeddings ({EMBEDDING_MODEL})...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    chunks = load_chunks()
    print(f"{len(chunks)} chunks à indexer.")

    client = QdrantClient(url=QDRANT_URL)
    get_or_create_collection(client)

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [c["content"] for c in batch]

        # bge-small recommande un préfixe "passage: " pour les documents indexés
        # (asymétrique par rapport aux requêtes, préfixées "query: ")
        texts_prefixed = [f"passage: {t}" for t in texts]
        vectors = model.encode(texts_prefixed, normalize_embeddings=True)

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "ticker": chunk["ticker"],
                    "source_file": chunk["source_file"],
                    "section_title": chunk["section_title"],
                    "type": chunk["type"],
                    "content": chunk["content"],
                },
            )
            for chunk, vector in zip(batch, vectors)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"  Indexé {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    print("\nIndexation terminée.")
    info = client.get_collection(COLLECTION_NAME)
    print(f"Collection '{COLLECTION_NAME}': {info.points_count} points.")


if __name__ == "__main__":
    main()

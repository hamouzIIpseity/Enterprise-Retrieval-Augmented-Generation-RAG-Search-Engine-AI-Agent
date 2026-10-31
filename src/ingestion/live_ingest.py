"""
Ingestion "à chaud" de nouveaux documents depuis l'interface Streamlit,
sans relancer tout le pipeline en ligne de commande.

Deux cas d'usage :
1. `ingest_company_from_sec()` : télécharger le dernier 10-K d'une entreprise
   pas encore dans la base, en cherchant son CIK sur SEC EDGAR par ticker.
2. `ingest_uploaded_file()` : parser un fichier fourni par l'utilisateur
   (PDF, HTML, DOCX, TXT — tout ce que gère `unstructured.partition.auto`)
   et l'ajouter à la base sous un ticker/label donné.

Dans les deux cas, le nouveau contenu suit exactement le même traitement que
le pipeline batch (chunking structuré, résumés de tableaux sans chiffres,
embeddings) puis est ajouté à Qdrant ET à l'index BM25 en mémoire du
retriever déjà chargé — pas besoin de relancer l'app pour le voir apparaître
dans les recherches suivantes.
"""

import json
import re
import sys
import tempfile
import uuid
from pathlib import Path

import requests
from qdrant_client.models import PointStruct
from unstructured.partition.auto import partition
from unstructured.staging.base import elements_to_json

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT / "src" / "ingestion"))
sys.path.insert(0, str(_PROJECT_ROOT / "src" / "indexing"))
sys.path.insert(0, str(_PROJECT_ROOT / "src" / "rag"))

from chunking import build_chunks_from_document  # noqa: E402
from download_filings import HEADERS, download_filing  # noqa: E402
from hybrid_search import register_company_alias, tokenize  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

QDRANT_COLLECTION = "sec_filings"
RAW_DIR = _PROJECT_ROOT / "data" / "raw_pdfs"
CHUNKS_PATH = _PROJECT_ROOT / "data" / "chunks" / "all_chunks.jsonl"


def is_ticker_already_indexed(ticker: str, retriever) -> bool:
    """Vérifie si un ticker est déjà présent dans la base (en mémoire, donc
    couvre à la fois les données chargées au démarrage ET les ajouts faits
    pendant la session en cours)."""
    ticker = ticker.upper().strip()
    return any(c["ticker"] == ticker for c in retriever.chunks)


def _persist_chunks_to_disk(new_chunks: list[dict]) -> None:
    """Ajoute les nouveaux chunks à all_chunks.jsonl (append), pour que
    l'ajout survive à un redémarrage de l'app — sans ça, l'ajout ne vivrait
    que dans la mémoire du process Streamlit en cours et dans Qdrant, mais
    disparaîtrait de l'index BM25 reconstruit au prochain démarrage."""
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("a") as f:
        for chunk in new_chunks:
            f.write(json.dumps(chunk) + "\n")


def find_company_info(ticker: str) -> dict | None:
    """Cherche le CIK et le nom officiel de l'entreprise correspondant à un
    ticker, via le fichier public de correspondance ticker -> CIK de la SEC."""
    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json", headers=HEADERS, timeout=30
    )
    resp.raise_for_status()
    data = resp.json()
    for entry in data.values():
        if entry["ticker"].upper() == ticker.upper():
            return {"cik": str(entry["cik_str"]).zfill(10), "name": entry["title"]}
    return None


def _elements_to_dicts(elements: list, ticker: str, source_file: str) -> list[dict]:
    """Convertit les éléments Unstructured en dicts JSON, avec les mêmes
    métadonnées que le pipeline batch (parse_filings.py), pour pouvoir
    réutiliser directement build_chunks_from_document() sans dupliquer de
    logique."""
    parsed = []
    for el in elements:
        el_dict = json.loads(elements_to_json([el]))[0]
        el_dict["metadata"]["source_ticker"] = ticker
        el_dict["metadata"]["source_file"] = source_file
        parsed.append(el_dict)
    return parsed


def _chunk_document(elements: list[dict], ticker: str) -> list[dict]:
    n_tables = sum(1 for e in elements if e["type"] == "Table")
    counter = {"done": 0, "total": n_tables}
    return build_chunks_from_document(elements, counter)


def _embed_and_upsert(chunks: list[dict], embedding_model, qdrant_client) -> None:
    if not chunks:
        return
    texts = [f"passage: {c['content']}" for c in chunks]
    vectors = embedding_model.encode(texts, normalize_embeddings=True)
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=vector.tolist(), payload=chunk)
        for chunk, vector in zip(chunks, vectors)
    ]
    qdrant_client.upsert(collection_name=QDRANT_COLLECTION, points=points)


def _add_chunks_to_retriever(retriever, new_chunks: list[dict]) -> None:
    """Met à jour l'index BM25 en mémoire du retriever déjà chargé (le
    retriever étant mis en cache par Streamlit, cette mutation persiste
    entre les messages suivants sans redémarrage de l'app)."""
    retriever.chunks.extend(new_chunks)
    for chunk in new_chunks:
        retriever.chunk_by_id[chunk["chunk_id"]] = chunk

    tokenized_corpus = [tokenize(c["content"]) for c in retriever.chunks]
    retriever.bm25 = BM25Okapi(tokenized_corpus)


def ingest_company_from_sec(ticker: str, retriever, embedding_model, qdrant_client) -> dict:
    """Télécharge le dernier 10-K d'une entreprise par son ticker, et
    l'ajoute à la base existante. Ne re-télécharge rien si le ticker est
    déjà indexé. Lève ValueError si le ticker est introuvable ou n'a pas de
    10-K déposé."""
    ticker = ticker.upper().strip()

    if is_ticker_already_indexed(ticker, retriever):
        return {"ticker": ticker, "n_chunks": 0, "skipped": True}

    company_info = find_company_info(ticker)
    if not company_info:
        raise ValueError(f"Ticker '{ticker}' introuvable sur SEC EDGAR.")
    cik = company_info["cik"]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing_before = set(RAW_DIR.glob(f"{ticker}_10K_*"))
    download_filing(ticker, cik)
    new_files = set(RAW_DIR.glob(f"{ticker}_10K_*")) - existing_before
    filepath = max(new_files, default=None, key=lambda p: p.stat().st_mtime)
    if filepath is None:
        # download_filing() a pu réutiliser un fichier déjà présent
        matches = sorted(RAW_DIR.glob(f"{ticker}_10K_*"))
        if not matches:
            raise ValueError(f"Aucun 10-K trouvé pour '{ticker}'.")
        filepath = matches[-1]

    elements_raw = partition(filename=str(filepath))
    elements = _elements_to_dicts(elements_raw, ticker, filepath.name)
    new_chunks = _chunk_document(elements, ticker)
    _embed_and_upsert(new_chunks, embedding_model, qdrant_client)
    _add_chunks_to_retriever(retriever, new_chunks)
    _persist_chunks_to_disk(new_chunks)

    # IMPORTANT : sans ça, extract_ticker_filter() ne reconnaîtrait jamais
    # cette entreprise dans les questions -> le filtre anti-contamination
    # inter-entreprises ne s'appliquerait pas pour elle (bug corrigé après
    # l'avoir observé sur META/GOOGL, cf. journal du README).
    company_name = company_info["name"].lower()
    aliases = [company_name, company_name.split(",")[0].split()[0]]
    register_company_alias(ticker, aliases)

    return {"ticker": ticker, "filename": filepath.name, "n_chunks": len(new_chunks), "skipped": False}


def ingest_uploaded_file(
    file_bytes: bytes, filename: str, ticker: str, retriever, embedding_model, qdrant_client
) -> dict:
    """Parse un fichier fourni par l'utilisateur (PDF, HTML, DOCX, TXT...) et
    l'ajoute à la base sous le ticker/label donné."""
    ticker = ticker.upper().strip()
    suffix = Path(filename).suffix or ".txt"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        elements_raw = partition(filename=str(tmp_path))
        elements = _elements_to_dicts(elements_raw, ticker, filename)
        new_chunks = _chunk_document(elements, ticker)
        _embed_and_upsert(new_chunks, embedding_model, qdrant_client)
        _add_chunks_to_retriever(retriever, new_chunks)
        _persist_chunks_to_disk(new_chunks)
        register_company_alias(ticker, [ticker.lower()])
    finally:
        tmp_path.unlink(missing_ok=True)

    return {"ticker": ticker, "filename": filename, "n_chunks": len(new_chunks)}
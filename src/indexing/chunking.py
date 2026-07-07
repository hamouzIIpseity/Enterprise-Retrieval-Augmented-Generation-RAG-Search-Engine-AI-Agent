"""
Transforme les éléments JSON produits par parse_filings.py en chunks
prêts à être embeddés.

Stratégie de chunking (par structure, pas par taille fixe) :
- Chaque "Title" ouvre une nouvelle section.
- Le texte narratif qui suit un titre est accumulé jusqu'à atteindre une
  taille max, puis découpé proprement (RecursiveCharacterTextSplitter),
  en conservant toujours le titre de section en préfixe pour le contexte.
- Chaque "Table" devient TOUJOURS son propre chunk, jamais coupé, avec le
  titre de section comme contexte. C'est le point clé pour les rapports
  financiers : un tableau de résultats coupé en deux devient inutilisable.

Usage:
    python chunking.py
"""

import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

PARSED_DIR = Path(__file__).resolve().parents[2] / "data" / "parsed"
CHUNKS_DIR = Path(__file__).resolve().parents[2] / "data" / "chunks"
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

MAX_CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150

splitter = RecursiveCharacterTextSplitter(
    chunk_size=MAX_CHUNK_CHARS,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " "],
)


def build_chunks_from_document(elements: list[dict]) -> list[dict]:
    chunks = []
    current_title = "Untitled section"
    current_text_buffer = []
    ticker = elements[0]["metadata"].get("source_ticker", "UNKNOWN") if elements else "UNKNOWN"
    source_file = elements[0]["metadata"].get("source_file", "unknown") if elements else "unknown"

    def flush_text_buffer():
        """Découpe et enregistre le texte narratif accumulé pour la section courante."""
        if not current_text_buffer:
            return
        full_text = " ".join(current_text_buffer).strip()
        if not full_text:
            return
        for i, piece in enumerate(splitter.split_text(full_text)):
            chunks.append({
                "chunk_id": f"{ticker}_{current_title[:30]}_{len(chunks)}",
                "ticker": ticker,
                "source_file": source_file,
                "section_title": current_title,
                "type": "text",
                "content": f"[Section: {current_title}]\n{piece}",
            })
        current_text_buffer.clear()

    for el in elements:
        el_type = el["type"]
        text = el.get("text", "").strip()
        if not text:
            continue

        if el_type == "Title":
            flush_text_buffer()
            current_title = text

        elif el_type == "Table":
            flush_text_buffer()
            chunks.append({
                "chunk_id": f"{ticker}_{current_title[:30]}_table_{len(chunks)}",
                "ticker": ticker,
                "source_file": source_file,
                "section_title": current_title,
                "type": "table",
                # On garde le HTML du tableau si Unstructured l'a extrait
                # (text_as_html), sinon on retombe sur le texte aplati.
                "content": (
                    f"[Section: {current_title}] [Tableau]\n"
                    f"{el['metadata'].get('text_as_html', text)}"
                ),
            })

        else:  # NarrativeText, ListItem, etc.
            current_text_buffer.append(text)

    flush_text_buffer()
    return chunks


def main():
    json_files = sorted(PARSED_DIR.glob("*.json"))
    if not json_files:
        print(f"Aucun fichier trouvé dans {PARSED_DIR}. Lance d'abord parse_filings.py.")
        return

    all_chunks = []
    for filepath in json_files:
        elements = json.loads(filepath.read_text())
        doc_chunks = build_chunks_from_document(elements)
        all_chunks.extend(doc_chunks)

        n_tables = sum(1 for c in doc_chunks if c["type"] == "table")
        n_text = sum(1 for c in doc_chunks if c["type"] == "text")
        print(f"{filepath.stem}: {len(doc_chunks)} chunks ({n_text} texte, {n_tables} tableaux)")

    out_path = CHUNKS_DIR / "all_chunks.jsonl"
    with out_path.open("w") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk) + "\n")

    print(f"\nTotal: {len(all_chunks)} chunks -> {out_path}")


if __name__ == "__main__":
    main()

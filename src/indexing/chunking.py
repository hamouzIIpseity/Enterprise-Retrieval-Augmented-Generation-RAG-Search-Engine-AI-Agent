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
import re
from pathlib import Path

import ollama
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

PARSED_DIR = Path(__file__).resolve().parents[2] / "data" / "parsed"
CHUNKS_DIR = Path(__file__).resolve().parents[2] / "data" / "chunks"
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
 
MAX_CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150
CAPTION_MODEL = "llama3"
 
CAPTION_PROMPT = """Décris en UNE phrase les catégories/postes financiers \
présents dans ce tableau, en utilisant EXACTEMENT les mêmes termes que le \
tableau (ex: si le tableau dit "revenue", écris "revenue", pas "net sales").
 
RÈGLE ABSOLUE : ne mentionne AUCUN chiffre, AUCUN montant, AUCUNE valeur, \
AUCUNE année — seulement les noms des postes/catégories. Les valeurs exactes \
sont déjà présentes dans le tableau brut juste après ton résumé ; les \
répéter ne sert à rien, et en inventer serait dangereux.
 
Exemple de tableau :
Revenue — 2024: 60,922, 2023: 26,974
Gross profit — 2024: 44,301, 2023: 15,356
 
Exemple de résumé correct (sans aucun chiffre) :
Ce tableau présente le revenue et le gross profit sur plusieurs exercices fiscaux.
 
Section du document : {section}
Tableau :
{table}
 
Résumé (SANS AUCUN CHIFFRE) :"""
 
 
def generate_table_caption(section_title: str, table_text: str) -> str:
    """Génère un résumé en langage naturel du tableau, pour lui donner un
    signal sémantique riche à l'embedding (un tableau brut — chiffres +
    libellés courts — s'embed mal comparé à une phrase en langage naturel).
 
    IMPORTANT : le résumé ne doit JAMAIS contenir de chiffres. Un LLM local
    (8B) n'est pas fiable pour retranscrire des valeurs précises et peut en
    halluciner de fausses — on ne lui demande donc que la structure
    (quels postes sont présents), jamais les valeurs. Si un chiffre
    apparaît malgré la consigne, on rejette tout le résumé par sécurité
    plutôt que de risquer d'injecter une fausse donnée dans la base."""
    try:
        response = ollama.chat(
            model=CAPTION_MODEL,
            messages=[{
                "role": "user",
                "content": CAPTION_PROMPT.format(section=section_title, table=table_text[:1500]),
            }],
        )
        caption = response["message"]["content"].strip().strip('"')
        if re.search(r"\d", caption):
            return ""  # violation de la consigne "aucun chiffre" -> on jette
        return caption
    except Exception:
        return ""
 
# Les 10-K suivent une convention standard "Item 1.", "Item 7A.", etc.
# Unstructured classe très mal les titres sur ces documents (HTML généré
# par des logiciels d'impression financière, pas de vraies balises <h1/h2>),
# donc on détecte les sections nous-mêmes via ce pattern en complément.
ITEM_PATTERN = re.compile(r"^(item\s+\d+[a-z]?\.)", re.IGNORECASE)
 
 
def is_probable_section_header(text: str) -> bool:
    return bool(ITEM_PATTERN.match(text.strip())) and len(text) < 150
 
 
YEAR_PATTERN = re.compile(r"^(19|20)\d{2}$")
NUMBER_PATTERN = re.compile(r"^\(?-?[\d.]+\)?$")
 
 
def _extract_years(cells: list[str]) -> list[str]:
    return [c for c in cells if YEAR_PATTERN.fullmatch(c.strip())]
 
 
def _extract_values(cells: list[str]) -> list[str]:
    """Extrait les valeurs numériques d'une ligne en excluant les taux de
    variation (ex: le "6" dans ".. | 6 | % | ..") : un token numérique suivi
    immédiatement d'un "%" est un taux de croissance, pas la valeur en
    elle-même. Sans ce filtre, une ligne "Total net sales | $ | 416,161 | 6 |
    % | $ | 391,035" s'aligne mal avec les années d'en-tête."""
    values = []
    for i, tok in enumerate(cells):
        clean = tok.replace(",", "").replace("$", "").strip()
        if not NUMBER_PATTERN.fullmatch(clean):
            continue
        next_tok = cells[i + 1] if i + 1 < len(cells) else None
        if next_tok == "%":
            continue
        values.append(tok)
    return values
 
 
def html_table_to_text(html: str) -> str:
    """Convertit un tableau HTML en texte lisible, en associant explicitement
    chaque valeur à son année quand la structure s'y prête (tableaux
    financiers classiques des 10-K : une ligne d'en-tête avec des années, des
    lignes de données avec un libellé + une valeur par année).
 
    Sans ça, une ligne comme "Total net sales | $ | 416,161 | 6 | % | $ |
    391,035" oblige à deviner que le 2e chiffre correspond à 2024 — mauvais
    pour le retrieval (le mot "2024" n'est jamais à côté du bon chiffre) et
    risqué pour la génération (le LLM peut mal aligner colonne/année).
 
    Si la structure ne correspond pas à ce pattern (tableaux non financiers,
    nombre de valeurs qui ne correspond pas au nombre d'années détectées),
    on retombe simplement sur un rendu ligne par ligne classique.
    """
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        cells = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(cells)
 
    if not rows:
        return ""
 
    # Cherche la ligne d'en-tête : la première ligne contenant au moins 2
    # années distinctes (les tableaux 10-K comparent presque toujours
    # plusieurs exercices fiscaux côte à côte).
    header_years: list[str] = []
    header_idx = -1
    for i, row in enumerate(rows):
        years = _extract_years(row)
        if len(years) >= 2:
            header_years = years
            header_idx = i
            break
 
    formatted_lines = []
    for i, row in enumerate(rows):
        if i == header_idx:
            continue  # déjà capturée comme en-tête, pas besoin de la répéter
 
        label = row[0]
        values = _extract_values(row[1:]) if header_years else []
 
        if header_years and len(values) == len(header_years):
            pairs = ", ".join(f"{y}: {v}" for y, v in zip(header_years, values))
            formatted_lines.append(f"{label} — {pairs}")
        else:
            # Fallback : structure non reconnue, rendu brut ligne par ligne
            formatted_lines.append(" | ".join(row))
 
    return "\n".join(formatted_lines)
 
 
splitter = RecursiveCharacterTextSplitter(
    chunk_size=MAX_CHUNK_CHARS,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " "],
)
 
 
def build_chunks_from_document(elements: list[dict], table_counter: dict) -> list[dict]:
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
 
        if el_type == "Title" or is_probable_section_header(text):
            flush_text_buffer()
            current_title = text
 
        elif el_type == "Table":
            flush_text_buffer()
            raw_html = el["metadata"].get("text_as_html")
            table_text = html_table_to_text(raw_html) if raw_html else text
 
            table_counter["done"] += 1
            print(f"  [{table_counter['done']}/{table_counter['total']}] "
                  f"Résumé du tableau ({ticker} / {current_title[:40]})...")
            caption = generate_table_caption(current_title, table_text)
 
            content = f"[Section: {current_title}] [Tableau]"
            if caption:
                content += f"\nRésumé : {caption}"
            content += f"\n{table_text}"
 
            chunks.append({
                "chunk_id": f"{ticker}_{current_title[:30]}_table_{len(chunks)}",
                "ticker": ticker,
                "source_file": source_file,
                "section_title": current_title,
                "type": "table",
                "content": content,
                "caption": caption,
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
 
    all_documents = [json.loads(fp.read_text()) for fp in json_files]
    total_tables = sum(
        1 for elements in all_documents for e in elements if e["type"] == "Table"
    )
    print(f"{total_tables} tableaux à résumer via Llama 3 local (peut prendre plusieurs "
          f"minutes, un appel LLM par tableau)...\n")
    table_counter = {"done": 0, "total": total_tables}
 
    all_chunks = []
    for filepath, elements in zip(json_files, all_documents):
        doc_chunks = build_chunks_from_document(elements, table_counter)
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
"""
Parse les filings 10-K (HTML) téléchargés depuis SEC EDGAR avec Unstructured,
en conservant la structure (titres, paragraphes, tableaux) et les métadonnées
utiles (page, type d'élément, ticker source).

Chaque document source -> un fichier JSON dans data/parsed/, contenant une
liste d'éléments structurés prêts à être chunkés/indexés à l'étape suivante.

Usage:
    python parse_filings.py
"""

import json
from pathlib import Path

from unstructured.partition.html import partition_html
from unstructured.staging.base import elements_to_json

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw_pdfs"
PARSED_DIR = Path(__file__).resolve().parents[2] / "data" / "parsed"
PARSED_DIR.mkdir(parents=True, exist_ok=True)


def parse_filing(filepath: Path) -> list[dict]:
    """Parse un fichier HTML de filing et retourne une liste d'éléments
    structurés (titre, texte narratif, tableau, etc.) sous forme de dicts."""
    elements = partition_html(
        filename=str(filepath),
        # Unstructured essaie d'inférer la structure des tableaux HTML
        # et de les garder intacts plutôt que de les aplatir en texte brut.
        skip_headers_and_footers=True,
    )

    ticker = filepath.stem.split("_")[0]

    parsed = []
    for el in elements:
        el_dict = json.loads(elements_to_json([el]))[0]
        el_dict["metadata"]["source_ticker"] = ticker
        el_dict["metadata"]["source_file"] = filepath.name
        parsed.append(el_dict)

    return parsed


def main():
    html_files = sorted(RAW_DIR.glob("*.htm*"))
    if not html_files:
        print(f"Aucun fichier trouvé dans {RAW_DIR}. "
              f"Lance d'abord download_filings.py.")
        return

    for filepath in html_files:
        print(f"Parsing {filepath.name}...")
        parsed_elements = parse_filing(filepath)

        n_tables = sum(1 for e in parsed_elements if e["type"] == "Table")
        n_titles = sum(1 for e in parsed_elements if e["type"] == "Title")
        print(f"  -> {len(parsed_elements)} éléments "
              f"({n_titles} titres, {n_tables} tableaux)")

        out_path = PARSED_DIR / f"{filepath.stem}.json"
        out_path.write_text(json.dumps(parsed_elements, indent=2))
        print(f"  -> sauvegardé dans {out_path.name}")


if __name__ == "__main__":
    main()

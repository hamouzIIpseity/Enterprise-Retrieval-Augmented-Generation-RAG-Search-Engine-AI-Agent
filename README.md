# LLM Router RAG — Moteur de Recherche Documentaire d'Entreprise

Projet CV : RAG optimisé coûts/performance avec routing intelligent entre
modèles LLM selon la difficulté de la question.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Étape 1 — Télécharger les 10-K

Ouvre `src/ingestion/download_filings.py` et remplace `CONTACT_EMAIL` par
ton email (exigé par la SEC dans le User-Agent), puis :

```bash
python src/ingestion/download_filings.py
```

Les fichiers HTML des 10-K (Apple, Microsoft, NVIDIA, Amazon, Tesla)
seront téléchargés dans `data/raw_pdfs/`.

## Étape 2 — Parser les documents

```bash
python src/ingestion/parse_filings.py
```

Génère un JSON structuré par document dans `data/parsed/` (titres,
paragraphes, tableaux détectés séparément).

> Note : au premier lancement, Unstructured télécharge automatiquement
> un petit modèle spaCy (~12 Mo) pour la tokenization. Ça nécessite un
> accès internet normal — pas de souci sur ta machine.

## Étape 3 — Lancer Qdrant

```bash
docker-compose up -d
```

Vérifie que ça tourne sur http://localhost:6333/dashboard

## Étape 4 — Chunking structuré

```bash
python src/indexing/chunking.py
```

Génère `data/chunks/all_chunks.jsonl`. Les tableaux financiers sont
gardés intacts dans un chunk dédié (jamais coupés), le texte narratif
est découpé par section avec le titre en préfixe pour le contexte.

## Étape 5 — Embedding + indexation

```bash
python src/indexing/embed_and_index.py
```

Embedde chaque chunk avec `BAAI/bge-small-en-v1.5` (modèle local,
384 dimensions) et les indexe dans la collection Qdrant `sec_filings`.

> Premier lancement : le modèle (~130 Mo) est téléchargé automatiquement
> depuis HuggingFace.

## Prochaines étapes (à venir)

- [x] Chunking structuré + indexation vectorielle (Qdrant)
- [ ] Hybrid Search (dense + BM25) + Reranking (Cohere)
- [ ] LLM Router (classifieur Scikit-Learn simple/complexe)
- [ ] Évaluation automatique (Ragas)
- [ ] Interface (Streamlit)

## Structure

```
llm-router-rag/
├── data/
│   ├── raw_pdfs/       # 10-K téléchargés (HTML)
│   └── parsed/         # sorties JSON structurées
├── src/
│   ├── ingestion/       # téléchargement + parsing
│   ├── indexing/        # chunking + vector store (à venir)
│   ├── routing/         # LLM router (à venir)
│   ├── rag/             # pipeline RAG (à venir)
│   └── evaluation/      # Ragas (à venir)
└── requirements.txt
```

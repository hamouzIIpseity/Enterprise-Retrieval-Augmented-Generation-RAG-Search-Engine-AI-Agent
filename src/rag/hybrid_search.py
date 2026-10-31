"""
Pipeline de retrieval hybride pour le RAG :

1. Dense search (Qdrant / bge-small)   -> bon pour la similarité sémantique
2. Sparse search (BM25)                -> bon pour le matching lexical exact
                                           (chiffres, noms propres, jargon financier)
3. Fusion des deux listes de candidats (Reciprocal Rank Fusion)
4. Reranking final par cross-encoder   -> réordonne précisément les candidats
                                           fusionnés en évaluant chaque paire
                                           (question, chunk) ensemble, pas
                                           séparément comme les embeddings.

Ce module est pensé pour être réutilisé tel quel par le pipeline RAG complet
(génération de réponse) à l'étape suivante.
"""

import json
import re
from pathlib import Path

import ollama
from nltk.stem import PorterStemmer
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

_stemmer = PorterStemmer()

CHUNKS_PATH = Path(__file__).resolve().parents[2] / "data" / "chunks" / "all_chunks.jsonl"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "sec_filings"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
REWRITE_MODEL = "llama3"

REWRITE_PROMPT = """Transforme la question en une liste de mots-clés de \
recherche pour retrouver un passage dans un rapport financier 10-K (SEC). \
Ajoute des synonymes et le vocabulaire comptable précis probable (ex: \
"total", "fiscal year", noms de postes comptables). Réponds UNIQUEMENT avec \
les mots-clés séparés par des espaces, rien d'autre.

Question : What was Apple's net sales in 2024?
Mots-clés : Apple total net sales fiscal year 2024 revenue products services

Question : How much did NVIDIA spend on research and development?
Mots-clés : NVIDIA research development expenses R&D spending fiscal year total operating expenses

Question : What are Tesla's main risks?
Mots-clés : Tesla risk factors business risks competition regulatory

Question : {question}
Mots-clés :"""

DENSE_TOP_K = 20    # candidats issus de la recherche dense
BM25_TOP_K = 20     # candidats issus de BM25
RRF_K = 60          # constante standard de la formule Reciprocal Rank Fusion
FINAL_TOP_K = 5      # nombre de résultats retournés après reranking

# Détection simple d'entreprise mentionnée dans la question, pour filtrer le
# retrieval sur le bon ticker. Sans ça, une similarité sémantique/lexicale
# peut faire remonter le contenu d'une AUTRE entreprise (ex: une question sur
# le R&D de NVIDIA qui remonte un chunk Microsoft parlant aussi de R&D).
# C'est une version minimale de "Query Rewriting" : on n'utilise pas de LLM,
# juste un matching de mots-clés, volontairement simple à ce stade.
COMPANY_ALIASES = {
    "AAPL": ["apple", "iphone", "ipad", "macbook", "aapl"],
    "MSFT": ["microsoft", "azure", "msft"],
    "NVDA": ["nvidia", "nvda", "geforce"],
    "AMZN": ["amazon", "aws", "amzn"],
    "TSLA": ["tesla", "tsla", "elon musk"],
}

_COMPANY_ALIASES_PATH = Path(__file__).resolve().parents[2] / "data" / "company_aliases.json"


def _load_extra_aliases() -> None:
    """Charge les alias d'entreprises ajoutées dynamiquement (via l'ingestion
    à chaud depuis Streamlit) et persistées sur disque, pour qu'elles soient
    reconnues dès le démarrage suivant — sans ça, une entreprise ajoutée en
    cours de session (ex: META, GOOGL) redeviendrait invisible au filtrage
    par ticker après un redémarrage de l'app."""
    if _COMPANY_ALIASES_PATH.exists():
        extra = json.loads(_COMPANY_ALIASES_PATH.read_text())
        COMPANY_ALIASES.update(extra)


def register_company_alias(ticker: str, aliases: list[str]) -> None:
    """Ajoute une entreprise au filtrage par ticker (en mémoire ET sur
    disque). À appeler après toute ingestion à chaud d'une nouvelle
    entreprise (voir live_ingest.py), sinon extract_ticker_filter() ne la
    reconnaîtra jamais et le filtre anti-contamination inter-entreprises
    ne s'appliquera pas pour elle."""
    ticker = ticker.upper().strip()
    COMPANY_ALIASES[ticker] = list(set(aliases + [ticker.lower()]))

    _COMPANY_ALIASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if _COMPANY_ALIASES_PATH.exists():
        existing = json.loads(_COMPANY_ALIASES_PATH.read_text())
    existing[ticker] = COMPANY_ALIASES[ticker]
    _COMPANY_ALIASES_PATH.write_text(json.dumps(existing, indent=2))


_load_extra_aliases()


def extract_ticker_filter(query: str) -> str | None:
    """Retourne le ticker si UNE SEULE entreprise est mentionnée dans la
    question. Si plusieurs sont mentionnées (question comparative) ou aucune,
    on ne filtre pas, pour ne pas casser les questions cross-documents."""
    matched = extract_all_mentioned_tickers(query)
    return matched.pop() if len(matched) == 1 else None


def extract_all_mentioned_tickers(query: str) -> set[str]:
    """Retourne TOUTES les entreprises mentionnées dans la question (0, 1,
    ou plusieurs), contrairement à extract_ticker_filter qui ne retourne
    quelque chose que dans le cas à une seule entreprise. Utilisé pour
    détecter les questions comparatives multi-entreprises."""
    query_lower = query.lower()
    return {
        ticker
        for ticker, aliases in COMPANY_ALIASES.items()
        if any(alias in query_lower for alias in aliases)
    }


def load_chunks() -> list[dict]:
    chunks = []
    with CHUNKS_PATH.open() as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def tokenize(text: str) -> list[str]:
    """Tokenizer pour BM25 : minuscules, mots alphanumériques, puis stemming
    (PorterStemmer) pour que "revenue"/"revenues", "sale"/"sales"/"selling",
    etc. soient traités comme un seul et même token. Sans ça, BM25 rate des
    correspondances évidentes pour un humain juste à cause d'un pluriel."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stemmer.stem(w) for w in words]


class HybridRetriever:
    def __init__(self):
        print("Chargement des modèles (embeddings + reranker)...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        self.reranker = CrossEncoder(RERANKER_MODEL)
        self.qdrant = QdrantClient(url=QDRANT_URL)

        print("Chargement des chunks + construction de l'index BM25...")
        self.chunks = load_chunks()
        # BM25 a besoin de tout le corpus tokenizé en mémoire. À notre échelle
        # (~1500 chunks), c'est trivial ; à plus grande échelle on utiliserait
        # un moteur sparse dédié (ex: Elasticsearch/Qdrant sparse vectors).
        tokenized_corpus = [tokenize(c["content"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        # chunk_id -> chunk, pour retrouver le contenu complet après le
        # ranking BM25 (qui ne travaille que sur des indices/scores)
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.last_rewritten_query: str | None = None

    def dense_search(
        self, query: str, top_k: int = DENSE_TOP_K, ticker_filter: str | None = None
    ) -> list[str]:
        """Retourne une liste ordonnée de chunk_id (du plus au moins pertinent)."""
        return [cid for cid, _ in self.dense_search_scored(query, top_k, ticker_filter)]

    def dense_search_scored(
        self, query: str, top_k: int = DENSE_TOP_K, ticker_filter: str | None = None
    ) -> list[tuple[str, float]]:
        """Comme dense_search, mais retourne aussi le score de similarité
        (utile pour le debug/l'affichage, pas nécessaire pour la fusion RRF
        qui ne regarde que les rangs)."""
        query_vector = self.embedding_model.encode(
            f"query: {query}", normalize_embeddings=True
        ).tolist()

        query_filter = None
        if ticker_filter:
            from qdrant_client.models import FieldCondition, Filter, MatchValue
            query_filter = Filter(
                must=[FieldCondition(key="ticker", match=MatchValue(value=ticker_filter))]
            )

        response = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
        )
        return [(point.payload["chunk_id"], point.score) for point in response.points]

    def bm25_search(
        self, query: str, top_k: int = BM25_TOP_K, ticker_filter: str | None = None
    ) -> list[str]:
        """Retourne une liste ordonnée de chunk_id (du plus au moins pertinent)."""
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        indices = range(len(scores))
        if ticker_filter:
            indices = [i for i in indices if self.chunks[i]["ticker"] == ticker_filter]

        ranked_indices = sorted(indices, key=lambda i: scores[i], reverse=True)
        return [self.chunks[i]["chunk_id"] for i in ranked_indices[:top_k]]

    @staticmethod
    def reciprocal_rank_fusion(
        ranked_lists: list[list[str]], k: int = RRF_K
    ) -> list[str]:
        """
        Fusionne plusieurs listes classées en une seule, sans avoir besoin de
        comparer des scores d'échelles différentes (cosine similarity vs score
        BM25 ne sont pas comparables directement). RRF ne regarde que le RANG
        d'un document dans chaque liste : score = somme(1 / (k + rang)).
        """
        fused_scores: dict[str, float] = {}
        for ranked_list in ranked_lists:
            for rank, chunk_id in enumerate(ranked_list):
                fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

        return sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)

    def rerank(self, query: str, candidate_ids: list[str], top_k: int = FINAL_TOP_K) -> list[dict]:
        """
        Réordonne finement les candidats fusionnés avec un cross-encoder.
        Contrairement aux embeddings (qui encodent question et document
        séparément puis comparent des vecteurs), un cross-encoder prend la
        paire (question, document) ensemble en entrée : plus lent mais
        beaucoup plus précis, donc utilisé seulement sur une short-list.
        """
        candidates = [self.chunk_by_id[cid] for cid in candidate_ids if cid in self.chunk_by_id]
        pairs = [[query, c["content"]] for c in candidates]
        scores = self.reranker.predict(pairs)

        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            {**chunk, "rerank_score": float(score)}
            for chunk, score in scored[:top_k]
        ]

    def rewrite_query(self, query: str) -> str:
        """Demande au LLM local de reformuler la question avec un vocabulaire
        plus proche de celui d'un vrai 10-K. En cas d'erreur (Ollama non
        disponible, etc.), on retombe silencieusement sur la question
        originale plutôt que de faire planter tout le retrieval."""
        try:
            response = ollama.chat(
                model=REWRITE_MODEL,
                messages=[{"role": "user", "content": REWRITE_PROMPT.format(question=query)}],
                options={"temperature": 0},  # déterministe : pas de tirage aléatoire
            )
            rewritten = response["message"]["content"].strip().strip('"')
            rewritten = re.sub(r"^mots-clés\s*:\s*", "", rewritten, flags=re.IGNORECASE)
            return rewritten if rewritten else query
        except Exception:
            return query

    def search(self, query: str, top_k: int = FINAL_TOP_K, use_query_rewriting: bool = True) -> list[dict]:
        """Point d'entrée principal. Détecte si la question mentionne
        plusieurs entreprises (comparaison) et, si oui, délègue à une
        recherche équilibrée par entreprise plutôt qu'une seule recherche
        globale — voir _search_multi_ticker() pour le pourquoi."""
        tickers_mentioned = extract_all_mentioned_tickers(query)

        if len(tickers_mentioned) >= 2:
            return self._search_multi_ticker(query, tickers_mentioned, top_k, use_query_rewriting)

        ticker_filter = tickers_mentioned.pop() if tickers_mentioned else None
        return self._search_single(query, ticker_filter, top_k, use_query_rewriting)

    def _search_single(
        self, query: str, ticker_filter: str | None, top_k: int, use_query_rewriting: bool
    ) -> list[dict]:
        """Pipeline complet pour UNE seule entreprise (ou aucune entreprise
        détectée) : (question originale + question reformulée) -> dense +
        BM25 pour chacune -> fusion RRF -> reranking sur la question
        ORIGINALE."""
        queries_to_search = [query]
        self.last_rewritten_query = None  # exposé pour affichage dans l'UI
        if use_query_rewriting:
            rewritten = self.rewrite_query(query)
            if rewritten.lower() != query.lower():
                queries_to_search.append(rewritten)
                self.last_rewritten_query = rewritten

        ranked_lists = []
        for q in queries_to_search:
            ranked_lists.append(self.dense_search(q, ticker_filter=ticker_filter))
            ranked_lists.append(self.bm25_search(q, ticker_filter=ticker_filter))

        fused_ids = self.reciprocal_rank_fusion(ranked_lists)
        return self.rerank(query, fused_ids, top_k=top_k)

    def _search_multi_ticker(
        self, query: str, tickers: set[str], top_k: int, use_query_rewriting: bool
    ) -> list[dict]:
        """Pour une question comparative (ex: "Compare Microsoft et Google"),
        une seule recherche globale a de fortes chances de ne remonter des
        chunks que pour 1 ou 2 des entreprises mentionnées — le classement
        global ne garantit aucune couverture par entreprise, une entreprise
        entière peut disparaître du contexte transmis au LLM (observé
        concrètement : questions à 3 entreprises où 1 ou 2 étaient
        complètement absentes du contexte final).

        Fix : on lance une recherche COMPLÈTE (dense+BM25+rewriting+rerank)
        séparément pour chaque entreprise mentionnée, avec un budget de
        chunks minimal garanti chacune, puis on assemble les résultats —
        pas de reranking global final qui pourrait à nouveau tout écraser
        vers une seule entreprise."""
        per_company_k = max(2, top_k // len(tickers))

        combined_results = []
        for ticker in sorted(tickers):
            company_results = self._search_single(
                query, ticker_filter=ticker, top_k=per_company_k, use_query_rewriting=use_query_rewriting
            )
            combined_results.extend(company_results)

        return combined_results
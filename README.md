in src streamlit run app.py
# LLM Router RAG — Moteur de recherche documentaire SEC 10-K

Projet CV : RAG optimisé coûts/performance avec routing intelligent entre
modèles LLM, sur un corpus de rapports annuels (10-K) SEC de 5 entreprises
tech (Apple, Microsoft, NVIDIA, Amazon, Tesla).

Ce README documente non seulement l'architecture finale, mais aussi **le
cheminement complet** : les bugs rencontrés, les hypothèses testées (parfois
fausses), et pourquoi chaque décision technique a été prise. L'objectif est
de montrer un vrai processus d'ingénierie RAG, pas juste un résultat final
qui aurait l'air d'avoir toujours marché du premier coup.

---

## Sommaire

1. [Architecture générale](#architecture-générale)
2. [Pipeline détaillé](#pipeline-détaillé)
3. [Glossaire technique détaillé](#glossaire-technique-détaillé)
4. [Journal des itérations, bugs et hypothèses](#journal-des-itérations-bugs-et-hypothèses)
5. [Limites connues](#limites-connues)
6. [Setup et installation](#setup-et-installation)
7. [Prochaines étapes](#prochaines-étapes)

---

## Glossaire technique

Cette section explique chaque techno/méthode utilisée dans le projet, en
partant du principe qu'on ne connaît rien au sujet. Chaque terme réapparaît
dans les sections suivantes — revenir ici en cas de doute.

### RAG (Retrieval-Augmented Generation)
L'idée de base de tout ce projet. Un LLM (comme ChatGPT) ne connaît que ce
qu'il a appris pendant son entraînement — il ne sait rien des documents
spécifiques d'une entreprise, et il "invente" (hallucine) des réponses
plausibles quand il ne sait pas. Le RAG contourne ce problème en deux temps :
1. **Retrieval** : avant de répondre, on va chercher les passages pertinents
   dans une base de documents (ici, les 10-K).
2. **Augmented Generation** : on donne ces passages au LLM comme contexte,
   et on lui demande de répondre **à partir de ce contexte**, pas de sa
   mémoire générale.
Analogie : plutôt que de demander à quelqu'un de répondre de mémoire à une
question précise sur un rapport qu'il a lu il y a un an, on lui remet le
rapport ouvert à la bonne page avant de poser la question.

### Unstructured (parsing de documents)
Une librairie qui transforme un document brut (HTML, PDF, Word...) en une
liste d'éléments **typés et structurés** : titres, paragraphes, tableaux,
listes, images. Sans ça, un document n'est qu'un mur de texte informe ; avec
Unstructured, on sait "ceci est un titre de section", "ceci est un tableau",
ce qui permet de les traiter différemment ensuite.

### Chunking (découpage en morceaux)
Un LLM ne peut pas lire un document de 200 pages en entier à chaque
question — il faut le découper en petits morceaux ("chunks") qu'on pourra
chercher et transmettre individuellement. Le découpage naïf (couper tous
les 500 caractères, sans réfléchir) casse souvent des phrases ou des
tableaux au milieu. Le "chunking structuré" (utilisé ici) découpe en
respectant les frontières naturelles du document (sections, tableaux
entiers jamais coupés).

### Embedding (plongement vectoriel)
Une technique qui transforme un texte en une liste de nombres (un
"vecteur", ex: 384 nombres pour le modèle utilisé ici) qui représente son
**sens**. Deux textes au sens proche ("chien" et "chiot") auront des
vecteurs proches mathématiquement, même s'ils ne partagent aucune lettre
commune. C'est ce qui permet la recherche "sémantique" : chercher par sens,
pas juste par mot-clé exact.

### Base vectorielle (Qdrant)
Une base de données spécialisée pour stocker des vecteurs (embeddings) et
retrouver rapidement, parmi des milliers/millions de vecteurs, ceux les
plus proches mathématiquement d'un vecteur de requête. **Qdrant** est
l'implémentation utilisée ici (open-source, tourne en local via Docker).
C'est l'équivalent d'une base de données classique, mais optimisée pour la
question "quels sont les vecteurs les plus similaires à celui-ci ?" plutôt
que "quelles lignes correspondent à ce critère exact ?".

### Dense search (recherche dense / sémantique)
La recherche qui utilise les embeddings : on transforme la question en
vecteur, et on cherche dans la base vectorielle les chunks dont le vecteur
est le plus proche. Appelée "dense" par opposition à "sparse" (BM25,
ci-dessous), parce que chaque nombre du vecteur porte un peu de sens
partout (dense en information), alors qu'une représentation sparse (BM25)
n'a des valeurs non-nulles que pour les mots effectivement présents.

### BM25 (recherche lexicale / mots-clés)
Un algorithme de recherche par mots-clés, hérité des moteurs de recherche
classiques (avant l'IA) — proche dans l'esprit d'un Ctrl+F pondéré. Il
compte les mots en commun entre la question et chaque document, en donnant
plus de poids aux mots rares/distinctifs et moins aux mots très fréquents.
Contrairement à la recherche dense, BM25 ne "comprend" pas le sens — il ne
sait pas que "voiture" et "automobile" sont proches — mais il est très bon
pour retrouver des correspondances **exactes** (chiffres précis, noms
propres, jargon technique), là où le sens sémantique seul ne suffit pas.

### Hybrid Search (recherche hybride)
La combinaison de la recherche dense (sémantique) et de BM25 (lexicale),
parce qu'elles ont des forces complémentaires : le dense comprend le sens
mais peut rater un chiffre exact ; BM25 trouve les chiffres exacts mais ne
comprend pas les synonymes. En cherchant avec les deux et en fusionnant les
résultats, on couvre les angles morts de chaque méthode prise seule.

### Reciprocal Rank Fusion / RRF (fusion de classements)
La méthode utilisée pour combiner plusieurs listes de résultats classées
(ex: le classement du dense search et celui de BM25) en une seule liste,
sans avoir à comparer des scores qui ne sont pas sur la même échelle (un
score de similarité cosine et un score BM25 ne se comparent pas
directement). RRF ne regarde que le **rang** d'un document dans chaque
liste (1er, 2e, 3e...) et calcule un score combiné qui favorise les
documents bien classés dans plusieurs listes à la fois.

### Reranking / Cross-encoder (réordonnancement)
Une étape supplémentaire après la recherche initiale : on prend les
meilleurs candidats trouvés (dense + BM25 fusionnés), et on les fait
réévaluer **précisément** par un modèle spécialisé (un "cross-encoder").
Différence clé avec les embeddings classiques : un embedding encode la
question et le document **séparément**, puis on compare leurs vecteurs ;
un cross-encoder prend la question ET le document **ensemble** en entrée
et donne directement un score de pertinence. C'est beaucoup plus précis,
mais aussi beaucoup plus lent — donc on ne l'utilise que sur une short-list
déjà filtrée (une vingtaine de candidats), pas sur toute la base.

### Query Rewriting (reformulation de question)
Avant de chercher, on demande à un LLM de reformuler la question de
l'utilisateur en une version plus susceptible de matcher le vocabulaire du
document (ex: transformer une question informelle en mots-clés financiers
précis). Utile parce que la façon dont un utilisateur pose une question
("net sales") ne correspond pas toujours exactement au vocabulaire du
document source ("revenue"). On cherche alors avec la question originale
**et** la version reformulée, pour maximiser les chances de trouver le bon
passage.

### Stemming (racinisation) — PorterStemmer
Une technique qui réduit un mot à sa "racine" pour ignorer les variations
grammaticales : "revenues", "revenue" deviennent tous les deux "revenu". Ça
sert à BM25, qui sans ça traiterait "revenue" et "revenues" comme deux mots
totalement différents (matching exact de caractères), alors qu'un humain
les considère comme identiques en substance. **PorterStemmer** est
l'algorithme de stemming utilisé ici (standard, ancien, fiable, ne
nécessite aucun téléchargement de données).

### LLM Router (routeur de modèle)
Un composant qui décide, question par question, quel modèle de langage
utiliser pour générer la réponse : un modèle local gratuit (mais moins
puissant) pour les questions simples, ou un modèle cloud payant (mais plus
puissant) pour les questions complexes. L'idée : ne pas payer pour la
puissance d'un gros modèle quand une question simple ne le justifie pas.

### Ollama (exécution de LLM en local)
Un outil qui permet de télécharger et faire tourner des modèles de langage
open-source (comme Llama 3) directement sur son propre ordinateur, sans
appel à une API payante. Plus lent et moins puissant qu'un modèle cloud
comme GPT-4, mais gratuit et sans limite d'usage.

### Hallucination (LLM)
Quand un LLM génère une information qui semble plausible et bien formulée,
mais qui est fausse ou inventée — parce qu'il "complète" statistiquement le
texte le plus probable plutôt que de vérifier des faits. Un des risques
majeurs du RAG : même avec le bon contexte sous les yeux, un LLM peut
parfois inventer un chiffre plutôt que d'aller le chercher précisément.

### Ragas (framework d'évaluation) et ses métriques
Un framework qui évalue automatiquement la qualité d'un système RAG, en
utilisant lui-même un LLM comme "juge" qui note les réponses :
- **Faithfulness** (fidélité) : la réponse est-elle bien basée sur le
  contexte fourni, ou contient-elle des affirmations qui n'y figurent pas
  (donc probablement inventées) ?
- **Answer relevancy** (pertinence) : la réponse répond-elle vraiment à la
  question posée, ou part-elle dans une autre direction ?
- **Context precision** : parmi les passages récupérés par le retrieval,
  quelle proportion est effectivement utile à la réponse ?
- **Context recall** : le retrieval a-t-il ramené TOUTE l'information
  nécessaire pour bien répondre, ou en a-t-il raté une partie ?

### Ground truth (vérité de référence)
Pour certaines métriques d'évaluation (context precision/recall), il faut
une réponse de référence, vérifiée manuellement par un humain, à laquelle
comparer ce que le système a produit. C'est la "bonne réponse" contre
laquelle on juge — sans elle, on ne peut évaluer que des propriétés
internes (cohérence, pertinence) mais pas l'exactitude factuelle absolue.

### Filtre par entreprise (ticker filter)
Une détection simple par mots-clés (nom d'entreprise, ticker boursier,
produits phares) qui identifie si la question porte sur une entreprise en
particulier, pour restreindre la recherche à ses seuls documents. Évite
qu'une question sur NVIDIA ne remonte accidentellement un passage sur
Microsoft juste parce que le vocabulaire se ressemble.

---

## Architecture générale

```
SEC EDGAR (HTML)
   ↓ download_filings.py
data/raw_pdfs/*.htm
   ↓ parse_filings.py (Unstructured)
data/parsed/*.json (éléments structurés : titres, texte, tableaux)
   ↓ chunking.py (chunking structuré + résumés de tableaux via LLM local)
data/chunks/all_chunks.jsonl
   ↓ embed_and_index.py (bge-small-en-v1.5)
Qdrant (base vectorielle)
   ↓
hybrid_search.py (dense + BM25 + RRF + reranking + query rewriting + filtre entreprise)
   ↓
generate.py (LLM Router local/cloud + génération de réponse sourcée)
   ↓
app.py (interface Streamlit) / eval_ragas.py (évaluation automatique)
```

---

## Pipeline détaillé

### 1. Ingestion — `src/ingestion/download_filings.py`
Télécharge le dernier 10-K de chaque entreprise via l'API publique SEC EDGAR
(`data.sec.gov/submissions/...`). Les filings SEC sont nativement en HTML,
pas en PDF — décision prise volontairement plutôt que de convertir en PDF,
car Unstructured parse aussi bien (souvent mieux) du HTML structuré.

### 2. Parsing — `src/ingestion/parse_filings.py`
Utilise **Unstructured** (`partition_html`) pour découper le HTML brut en
éléments typés : `Title`, `NarrativeText`, `Table`, `ListItem`, etc., avec
métadonnées (page, ticker, fichier source). Les tableaux gardent leur
structure HTML d'origine dans `text_as_html`.

### 3. Chunking — `src/indexing/chunking.py`
Stratégie **structurée**, pas de découpage aveugle par taille fixe :
- Le texte narratif est accumulé par section puis découpé (~1000 caractères,
  150 de chevauchement) avec `RecursiveCharacterTextSplitter`.
- **Chaque tableau devient un chunk à part entière, jamais coupé.**
- Détection des sections via regex sur le pattern `"Item X."` (convention
  SEC), car Unstructured ne détectait aucun vrai `Title` sur ce HTML.
- Le HTML brut des tableaux est converti en texte lisible ligne par ligne
  (BeautifulSoup), pas embeddé tel quel.
- **Résumé de chaque tableau généré par LLM local** (Llama 3 via Ollama),
  ajouté au texte embeddé pour donner un signal sémantique riche aux
  tableaux — voir la section itérations pour comprendre pourquoi c'était
  nécessaire et les précautions prises contre l'hallucination.

### 4. Indexation — `src/indexing/embed_and_index.py`
Embeddings avec **BAAI/bge-small-en-v1.5** (384 dimensions, local, gratuit),
indexés dans **Qdrant** (Docker, collection `sec_filings`), avec les
métadonnées (`ticker`, `section_title`, `type`) en payload pour le
filtrage.

### 5. Retrieval hybride — `src/rag/hybrid_search.py`
Le cœur technique du projet :
- **Dense search** (Qdrant/bge-small) : similarité sémantique.
- **BM25** (`rank-bm25`, avec **stemming PorterStemmer**) : matching
  lexical exact, indispensable pour les chiffres et le jargon financier.
- **Détection automatique d'entreprise** (`extract_ticker_filter`) : si une
  seule entreprise est mentionnée dans la question, le retrieval (dense ET
  BM25) est filtré sur son ticker — évite la contamination inter-entreprises.
- **Query Rewriting** : la question est reformulée par le LLM local en une
  liste de mots-clés enrichis (vocabulaire financier probable), recherchée
  en parallèle de la question originale.
- **Fusion par Reciprocal Rank Fusion (RRF)** de toutes les listes
  (dense + BM25, question originale + reformulée).
- **Reranking final** par cross-encoder (`BAAI/bge-reranker-base`), qui
  réévalue précisément chaque candidat par rapport à la question
  **originale** (pas la reformulation).

### 6. LLM Router — `src/routing/router.py`
Version actuelle : **heuristique par règles** (mots-clés de comparaison,
nombre d'entreprises mentionnées, longueur de la question) plutôt qu'un
classifieur ML entraîné — étape intermédiaire volontaire avant le vrai
classifieur Scikit-Learn (voir "Prochaines étapes"). Décide entre :
- Modèle **local** (Llama 3, gratuit) pour les questions factuelles simples.
- Modèle **cloud** (GPT-4o-mini) pour les questions comparatives/complexes
  — avec fallback transparent vers le local si aucune clé `OPENAI_API_KEY`
  n'est configurée, pour que le projet reste démontrable sans frais.

### 7. Génération — `src/rag/generate.py`
Orchestration complète : retrieval hybride → construction du contexte →
routing → appel LLM (local ou cloud) → réponse structurée avec sources et
coût estimé. Le prompt système interdit explicitement les réponses hors
contexte (anti-hallucination).

### 8. Évaluation — `src/evaluation/eval_ragas.py`
Framework **Ragas** avec Llama 3 local comme juge (cohérent avec le
zéro-coût du reste du pipeline) :
- `faithfulness` / `answer_relevancy` : ne nécessitent pas de ground truth.
- `context_precision` / `context_recall` : nécessitent un ground truth
  vérifié manuellement (jeu d'évaluation à enrichir, voir TODO dans le
  fichier).

### 9. Interface — `app.py` (Streamlit)
Chat façon ChatGPT, avec sidebar affichant les coulisses techniques :
modèle choisi par le router, coût estimé, sources utilisées, question
reformulée (si Query Rewriting actif), et évaluation Ragas à la demande
(pas automatique, pour ne pas ralentir le chat). Toggles : forcer le modèle
local uniquement, activer/désactiver le Query Rewriting.

---

## Glossaire technique détaillé

Cette section explique **chaque technologie/méthode utilisée dans le
projet**, en langage accessible pour quelqu'un qui n'y connaît rien, et
justifie **pourquoi ce choix précis plutôt qu'une alternative**.

### Unstructured (parsing de documents)
**C'est quoi ?** Une bibliothèque Python qui prend un document brut (HTML,
PDF, Word...) et le découpe en morceaux identifiés : "ceci est un titre",
"ceci est un paragraphe", "ceci est un tableau", etc. — un peu comme si on
demandait à quelqu'un de surligner chaque partie d'un document avec une
couleur différente selon son rôle.
**Pourquoi ce choix ?** Alternative principale : écrire son propre parseur
HTML à la main (avec BeautifulSoup uniquement) — possible, mais on
réinventerait la détection de tableaux/titres/listes qu'Unstructured fait
déjà, avec des heuristiques déjà testées sur des milliers de documents
réels. LlamaParse (concurrent) est plus précis sur des mises en page très
complexes mais payant au-delà d'un quota gratuit ; Unstructured reste
gratuit et local, cohérent avec le reste du projet.

### BeautifulSoup (parsing HTML)
**C'est quoi ?** Une bibliothèque qui permet de naviguer dans une page HTML
comme dans un arbre (balise parente, enfants, etc.) et d'en extraire du
texte propre sans les balises.
**Pourquoi ce choix ?** Utilisée ici spécifiquement pour convertir le HTML
brut des tableaux (`<table><tr><td>`) en texte lisible ligne par ligne. Vu
l'itération 2 du journal : embedder du HTML brut noie le signal sémantique
sous des balises — BeautifulSoup est l'outil standard, léger, et déjà une
dépendance d'Unstructured (pas de nouvelle dépendance lourde ajoutée).

### Chunking
**C'est quoi ?** Le découpage d'un document en petits morceaux ("chunks")
avant de les indexer. Un LLM ne peut pas lire un document de 200 pages
d'un coup pour répondre à une question — on découpe donc en petits blocs
qu'on pourra chercher et lui donner un par un.
**Pourquoi cette stratégie (structurée, pas par taille fixe) ?**
L'approche la plus simple ("couper tous les 500 caractères, point") casse
les tableaux au milieu et perd le contexte de section. Ici, le découpage
suit la structure réelle du document (une section = un ou plusieurs
chunks, un tableau = toujours un chunk entier), ce qui coûte un peu plus de
code mais préserve le sens.

### Embeddings / BAAI/bge-small-en-v1.5
**C'est quoi ?** Un "embedding" transforme un texte en une liste de
nombres (un vecteur) qui capture son sens. Deux textes au sens proche
("chat" et "félin") ont des vecteurs proches ; deux textes sans rapport
("chat" et "voiture") ont des vecteurs éloignés. `bge-small-en-v1.5` est un
modèle qui fait cette transformation, entraîné spécifiquement pour bien
capturer le sens de phrases/paragraphes.
**Pourquoi ce choix ?** Alternative : `text-embedding-3-small` d'OpenAI
(payant, appel API) — meilleure qualité en moyenne, mais introduit un coût
et une dépendance réseau/clé API. `bge-small` est gratuit, tourne en local
sur CPU, et suffisamment bon pour ce projet — cohérent avec l'objectif
"RAG optimisé coûts" du pitch initial.

### Qdrant (base de données vectorielle)
**C'est quoi ?** Une base de données spécialisée pour stocker des vecteurs
(embeddings) et retrouver rapidement "les vecteurs les plus proches d'un
vecteur donné" — l'opération de base de la recherche sémantique. Elle
stocke aussi des métadonnées (ticker, section...) à côté de chaque vecteur,
pour pouvoir filtrer.
**Pourquoi ce choix ?** Alternatives : ChromaDB (plus simple à démarrer,
mais moins riche en fonctionnalités de filtrage avancé), pgvector (extension
PostgreSQL, pertinent si on a déjà une base Postgres). Qdrant offre un bon
compromis simplicité/fonctionnalités (filtres natifs par métadonnée,
utilisés massivement dans ce projet pour le filtrage par entreprise), et
tourne facilement en local via Docker.

### BM25 (recherche lexicale / "sparse")
**C'est quoi ?** Un algorithme de recherche textuelle classique (pré-IA,
inventé dans les années 1970-90), qui calcule un score de pertinence entre
une question et un document en comptant les mots qu'ils ont en commun,
pondérés par leur rareté (un mot rare et partagé compte plus qu'un mot très
courant). C'est la même famille d'algorithme qu'utilisait Google dans ses
débuts.
**Pourquoi l'ajouter, alors qu'on a déjà les embeddings ?** Les embeddings
("dense search") comprennent le *sens*, mais peuvent rater un mot-clé exact
ou un chiffre précis noyé dans un tableau (voir itération 4 et 8 du
journal — c'est exactement ce qui arrivait). BM25 excelle sur le matching
exact (chiffres, jargon financier, noms propres) — les deux approches se
complètent, d'où le "Hybrid Search".

### Hybrid Search
**C'est quoi ?** La combinaison de la recherche dense (embeddings,
sémantique) et de BM25 (lexicale, mots-clés exacts), pour profiter des
forces des deux à la fois.
**Pourquoi ce choix ?** Ni l'un ni l'autre seul ne suffisait (voir itération
4) : la recherche dense sous-performe sur les tableaux (chiffres, texte
peu naturel), BM25 seul rate les synonymes/reformulations. Combiner les
deux, plutôt que choisir l'un des deux, était la seule option qui donnait
des résultats fiables sur ce corpus mixte (texte narratif + tableaux
financiers).

### Reciprocal Rank Fusion (RRF)
**C'est quoi ?** Une méthode pour fusionner plusieurs classements
(listes ordonnées de résultats) en un seul, sans avoir besoin de comparer
des scores qui ne sont pas sur la même échelle. Elle regarde uniquement le
*rang* (1er, 2e, 3e...) d'un document dans chaque liste, et additionne
`1 / (constante + rang)` pour chaque liste où il apparaît.
**Pourquoi ce choix plutôt que, par exemple, faire la moyenne des scores ?**
Un score de similarité cosinus (dense, entre -1 et 1) et un score BM25
(souvent entre 0 et 30+, sans borne fixe) ne sont pas comparables
directement — une moyenne brute favoriserait arbitrairement l'une des deux
méthodes selon l'échelle. RRF évite ce problème en ignorant les scores
bruts, seul le classement relatif compte : c'est la méthode standard pour
ce genre de fusion en recherche d'information.

### Reranking / Cross-Encoder (BAAI/bge-reranker-base)
**C'est quoi ?** Une deuxième passe de tri, après le retrieval initial. La
différence avec les embeddings classiques : un embedding encode la
question et le document **séparément**, puis compare deux vecteurs déjà
calculés (rapide, mais approximatif). Un cross-encoder prend la question
**et** le document **ensemble** en une seule fois, et calcule directement
un score de pertinence pour cette paire précise (plus lent, mais beaucoup
plus précis).
**Pourquoi ce choix, et pourquoi seulement en 2e passe ?** Faire tourner un
cross-encoder sur *tout* le corpus serait bien trop lent (il faudrait une
paire (question, document) par chunk, pour ~1400 chunks, à chaque
question). On l'utilise donc seulement sur les ~20-40 meilleurs candidats
déjà filtrés par le Hybrid Search — le meilleur compromis vitesse/précision.
Alternative : Cohere Rerank (API payante, très bonne qualité) — écarté pour
rester gratuit/local, cohérent avec le reste du pipeline.

### Query Rewriting
**C'est quoi ?** Reformuler la question de l'utilisateur avant de lancer
la recherche, pour la rendre plus facile à matcher — ici, en lui ajoutant
du vocabulaire financier probable (ex: "total", "fiscal year").
**Pourquoi ce choix ?** Diagnostiqué à l'itération 8 : une question tout à
fait normale et légitime ("What was Apple's net sales in 2024?") pouvait
échouer simplement parce qu'elle ne contenait pas un mot-clé précis présent
dans le document ("total"). Plutôt que d'espérer que l'utilisateur formule
toujours parfaitement sa question, on utilise le LLM local (déjà disponible,
gratuit) pour anticiper le vocabulaire probable du document — corrige le
problème à la source plutôt que de demander à l'utilisateur de reformuler.

### Stemming (PorterStemmer)
**C'est quoi ?** Réduire un mot à sa "racine" en retirant ses terminaisons
grammaticales : "revenues" → "revenu", "running" → "run". Ça permet de
traiter des variantes grammaticales d'un même mot comme identiques.
**Pourquoi ce choix ?** BM25 (contrairement aux embeddings) fait du matching
de tokens exacts — sans stemming, "revenue" et "revenues" sont deux tokens
totalement différents pour lui, alors qu'ils désignent la même chose
(itération 14). Le `PorterStemmer` de la bibliothèque `nltk` est
l'algorithme de stemming le plus standard et le plus léger pour l'anglais
(pur algorithme, aucune donnée à télécharger — contrairement à d'autres
outils NLP rencontrés plus tôt dans le projet, cf. le problème de
téléchargement du modèle spaCy).

### Ollama / Llama 3 (LLM local)
**C'est quoi ?** Ollama est un outil qui permet de faire tourner des grands
modèles de langage (LLM) directement sur son propre ordinateur, sans passer
par une API cloud payante. Llama 3 est le modèle utilisé ici (8 milliards de
paramètres — "petit" comparé à GPT-4, mais capable de tourner sur un CPU
grand public).
**Pourquoi ce choix ?** Cohérent avec le pitch initial du projet ("RAG
optimisé coûts") : génération de réponse, reformulation de requête, et
résumés de tableaux tournent tous gratuitement en local. Alternative : appel
direct à l'API OpenAI/Anthropic pour tout — plus simple et plus fiable
(voir les limites rencontrées avec un petit modèle local aux itérations 7 et
10), mais aurait un coût réel à chaque appel, contraire à l'objectif du
projet de démontrer un système utilisable sans budget.

### LLM Router
**C'est quoi ?** Un composant qui décide, pour chaque question, quel modèle
LLM utiliser — un modèle "petit/gratuit" pour les questions simples, un
modèle "gros/payant" pour les questions qui demandent plus de raisonnement.
L'idée : ne pas payer le prix d'un modèle puissant pour une question
triviale.
**Pourquoi une heuristique par règles pour l'instant, plutôt qu'un vrai
classifieur ML ?** C'était une décision de séquencement, pas un choix
définitif : construire d'abord un routeur simple (mots-clés, longueur de
question) a permis d'avoir un pipeline de bout en bout fonctionnel et
démontrable rapidement, plutôt que de bloquer tout le reste du projet en
attendant d'avoir un dataset de questions étiquetées et un classifieur
entraîné. Le vrai classifieur Scikit-Learn est la prochaine étape (voir
"Prochaines étapes") — l'interface (`route_question()`) est déjà pensée
pour être remplacée sans toucher au reste du code.

### Ragas (évaluation de RAG)
**C'est quoi ?** Un framework qui évalue automatiquement la qualité d'un
système RAG, en utilisant lui-même un LLM comme "juge" qui note chaque
réponse selon différents critères (la réponse est-elle fidèle au contexte ?
répond-elle vraiment à la question ? le retrieval a-t-il ramené les bonnes
infos ?), plutôt que de faire vérifier chaque réponse à la main.
**Pourquoi ce choix ?** Alternative : TruLens (autre framework
d'évaluation RAG) — Ragas a été choisi car explicitement mentionné dans le
pitch initial du projet et largement utilisé dans l'industrie, avec une API
simple à intégrer. Le juge utilisé est Llama 3 local (pas GPT-4) pour rester
cohérent avec le zéro-coût — au prix d'une fiabilité de jugement plus
faible sur des cas subtils (itération 7, documenté comme limite connue).

### Streamlit (interface)
**C'est quoi ?** Un framework Python qui permet de construire une interface
web interactive (boutons, champs de texte, graphiques...) sans écrire de
JavaScript/HTML/CSS — juste du Python.
**Pourquoi ce choix ?** Alternative : Gradio (autre framework similaire,
plus orienté démos ML simples) — Streamlit a été choisi pour sa flexibilité
de mise en page (sidebar, colonnes, conteneurs) nécessaire pour afficher
les "coulisses techniques" (routing, coût, sources, évaluation) en plus du
chat, et parce qu'il est explicitement mentionné dans le pitch initial du
projet.

### Docker (pour Qdrant)
**C'est quoi ?** Un outil qui permet de faire tourner un logiciel (ici,
Qdrant) dans un environnement isolé et reproductible ("conteneur"), sans
avoir à l'installer directement sur sa machine avec toutes ses dépendances.
**Pourquoi ce choix ?** Qdrant propose une image Docker officielle,
maintenue, prête à l'emploi (`docker-compose up -d`) — plus simple et plus
propre que de compiler/installer Qdrant nativement, et cohérent avec les
pratiques standard de déploiement en entreprise (bon point à mentionner en
entretien).



Cette section retrace, dans l'ordre chronologique réel, les problèmes
rencontrés et comment ils ont été diagnostiqués et corrigés. Beaucoup de ces
allers-retours sont plus instructifs que le résultat final lui-même.

### Itération 1 — Aucun titre de section détecté
**Symptôme** : tous les chunks avaient `section_title = "Untitled section"`.
**Diagnostic** : Unstructured n'avait détecté **aucun** élément `Title` sur
le HTML SEC (confirmé via `Counter` sur les types d'éléments parsés) — les
10-K SEC utilisent du CSS custom plutôt que de vraies balises de titre.
**Fix** : détection heuristique par regex du pattern `"Item X."` /
`"Item XA."` (convention SEC universelle), appliquée même sur des éléments
classés `UncategorizedText` par Unstructured.

### Itération 2 — Tableaux invisibles au retrieval
**Symptôme** : une question sur "Apple total net sales 2024" ne remontait
que du texte narratif, jamais le tableau contenant la vraie réponse.
**Hypothèse initiale (fausse)** : le tableau contenait du HTML brut
(`<table><tr><td>`) embeddé tel quel — bruit de balises noyant le signal
sémantique.
**Fix 1** : conversion du HTML en texte plat lisible via BeautifulSoup.
**Résultat** : amélioration partielle seulement — le vrai problème restait
la faiblesse structurelle de la recherche dense sur du contenu tabulaire
(voir itération 4).

### Itération 3 — API qdrant-client obsolète
**Symptôme** : `AttributeError: 'QdrantClient' object has no attribute 'search'`.
**Diagnostic** : version récente de `qdrant-client` ayant renommé `.search()`
en `.query_points()`.
**Fix** : mise à jour de l'appel API.

### Itération 4 — Hybrid Search + Reranking
**Constat** : même avec un tableau bien formé et lisible, la recherche
dense seule le classait systématiquement en dehors du top 5, quelle que
soit la question — un texte narratif fluide ("net sales increased...")
matche mieux sémantiquement qu'une ligne de tableau dense en chiffres.
**Fix** : ajout de BM25 (matching lexical exact) fusionné par RRF avec la
recherche dense, puis reranking par cross-encoder (`bge-reranker-base`).
**Résultat** : le tableau Apple remonte en position #2-3 après ce fix.

### Itération 5 — Contamination inter-entreprises
**Symptôme** : une question sur le R&D de NVIDIA remontait un chunk
**Microsoft** en position #2.
**Diagnostic** : ni la recherche dense ni BM25 ne filtraient par entreprise
— une similarité sémantique/lexicale globale peut confondre deux
entreprises différentes qui utilisent un vocabulaire proche ("R&D
expenses...").
**Fix** : `extract_ticker_filter()` détecte l'entreprise mentionnée (via
alias : nom, ticker, produits phares) et filtre le retrieval dense (filtre
Qdrant natif) et BM25 sur ce ticker, sauf si plusieurs entreprises sont
détectées (question comparative, pas de filtre pour ne pas casser le
cross-document).

### Itération 6 — Hallucination détectée à la génération
**Symptôme** : question sur le R&D NVIDIA → réponse "$76.7 billion depuis sa
création", chiffre suspect (pas le format typique d'un 10-K), citant une
source générique plutôt que le vrai tableau.
**Constat** : le tableau contenant la vraie réponse était présent dans le
contexte (top 5) mais moins bien classé — le LLM a semblé favoriser le
texte narratif au-dessus et inventer un chiffre plausible plutôt que
d'aller chercher dans le tableau.
**Décision** : ne pas "corriger" ce cas précis à la main, mais construire
un framework d'évaluation automatique (Ragas) pour détecter ce type de
problème systématiquement.

### Itération 7 — Le juge Ragas local ne détecte pas l'hallucination
**Résultat inattendu** : le score `faithfulness` calculé par Ragas était de
**1.000** sur toutes les questions, y compris celle avec l'hallucination
suspectée à l'itération 6.
**Interprétation** : ce n'est pas que l'hallucination n'existe pas — c'est
qu'un LLM local de taille modeste (Llama 3 8B) utilisé comme juge n'est pas
assez rigoureux pour détecter des hallucinations chiffrées subtiles.
Documenté comme limite connue plutôt que "corrigé" (un juge plus fort, type
GPT-4o-mini, donnerait une évaluation plus crédible, au prix du coût).

### Itération 8 — Sensibilité à la formulation de la question (cas Apple)
**Symptôme** : *"What was Apple's total net sales in 2024?"* trouvait la
bonne réponse, mais *"What was Apple's net sales in 2024?"* (sans "total")
ne trouvait **rien**.
**Diagnostic précis** (via script `debug_retrieval.py` mesurant le rang à
chaque étage du pipeline) :
- Dense search : le tableau était **absent du top 20 dans les deux cas**
  (confirme la faiblesse structurelle des embeddings sur les tableaux).
- BM25 : rang 6 avec "total", **totalement absent** sans "total" — le mot
  "total" était le seul terme suffisamment rare/distinctif dans ce tableau
  pour que BM25 le privilégie ; sans lui, la question ne contient plus que
  des termes ("net", "sales", "2024") communs à presque tous les tableaux
  financiers d'Apple.
**Fix** : **Query Rewriting** — le LLM local reformule la question en
mots-clés enrichis avant la recherche (ex: ajout de "total", "fiscal year").
**Itération sur le prompt** : la première version du prompt de reformulation
ne changeait **rien** (le LLM recopiait la question à l'identique, jouant la
sécurité face à une consigne trop ouverte). Corrigé avec un prompt few-shot
(exemples concrets de transformation question → mots-clés) beaucoup plus
directif.
**Résultat** : le tableau, absent du top 20 sans le fix, remonte en rang 6
avec le Query Rewriting activé.

### Itération 9 — Fausse alerte : exception silencieuse
**Contexte** : lors du debug de l'itération 8, la reformulation LLM semblait
ne rien faire même après la correction du prompt.
**Diagnostic** : le code avalait silencieusement toute exception
(`except Exception: return query`), masquant un éventuel échec de l'appel
Ollama.
**Fix temporaire** : affichage de l'exception réelle pour diagnostiquer.
**Résultat** : aucune erreur affichée au relancement — probablement un souci
transitoire (démarrage lent d'Ollama). Le debug a confirmé que le prompt
few-shot fonctionnait bien une fois le problème (quel qu'il soit) résolu.
Le `except` silencieux a été restauré une fois le diagnostic terminé.

### Itération 10 — Hallucination critique dans les résumés de tableaux
**Contexte** : pour enrichir sémantiquement les tableaux (fix de fond),
génération d'un résumé de chaque tableau par LLM local à l'indexation.
**Incident grave** : le premier prompt de résumé a produit des chiffres
**complètement inventés** (ex: "$215.9 million" pour un tableau NVIDIA dont
le vrai chiffre de revenue était $60,922 million) — bien plus dangereux
qu'une hallucination à la génération, car ça injecte de la fausse
information **directement dans la base de connaissances**, pouvant polluer
durablement le retrieval et la génération.
**Fix** : refonte complète du prompt pour interdire strictement tout chiffre
dans le résumé (la tâche devient purement descriptive : quelles catégories/
postes sont présents, jamais les valeurs — les valeurs exactes restent dans
le tableau brut juste après). **Filet de sécurité supplémentaire** : rejet
automatique (regex `\d`) de tout résumé contenant malgré tout un chiffre,
plutôt que de risquer de le garder.
**Vérification** : après re-génération, 10/155 résumés rejetés (6%, taux
raisonnable), zéro chiffre dans les résumés acceptés, contenu descriptif
correct et cohérent avec le vocabulaire propre à chaque entreprise.
**Leçon** : ne jamais faire confiance à un LLM local pour retranscrire des
valeurs précises dans un pipeline d'indexation — ne lui demander que ce
qu'il peut faire de façon fiable (extraction de catégories/vocabulaire).

### Itération 11 — Terminologie financière différente selon l'entreprise
**Symptôme** : *"What was Nvidia net sales in 2024?"* échouait alors que
*"What was Nvidia revenue in 2024?"* trouvait la bonne réponse.
**Diagnostic** : NVIDIA utilise le terme "revenue" dans son 10-K, pas "net
sales" (contrairement à Apple, qui utilise explicitement "net sales"). Une
question calquée sur la terminologie d'une entreprise ne matche pas le
document d'une autre.
**Fix** : les résumés de tableaux (itération 10) utilisent déjà le
vocabulaire exact de l'entreprise concernée, ce qui aide partiellement ;
le Query Rewriting générique (mots-clés incluant à la fois "revenue" et
"net sales") complète la mitigation, sans la résoudre à 100 %.

### Itération 12 — Fausse piste : dates d'exercice fiscal
**Hypothèse testée** : le 10-K NVIDIA le plus récent ne couvrirait que 2
exercices fiscaux (`Jan 25, 2026` / `Jan 26, 2025`), donc "2024" n'existerait
littéralement nulle part dans le document.
**Vérification** : recherche directe de "2024" dans les chunks NVDA — la
donnée existe bien (`Jan 28, 2024 | Revenue | $60,922`), sur 3 colonnes,
simplement tronquée dans un affichage de debug précédent (limité à 350
caractères). **Hypothèse invalidée.**

### Itération 13 — Reranker biaisé contre les tableaux (confirmé une 2e fois)
**Diagnostic final sur le cas NVIDIA "net sales" restant en échec** : le bon
tableau était présent en BM25 (rang 18, donc dans le pool de candidats
fusionnés), mais **disparaissait après le reranking** — le cross-encoder
préférait des chunks de texte narratif à la ligne de tableau contenant la
vraie réponse, malgré une correspondance lexicale correcte.
**Décision** : accepté comme **limite documentée** plutôt que sur-corrigé —
c'est un phénomène RAG connu et légitime (les cross-encoders sont
entraînés majoritairement sur du texte en langage naturel, pas sur du
contenu tabulaire compact), pas un bug d'implémentation.

### Itération 14 — BM25 sans gestion singulier/pluriel
**Symptôme** : *"revenue"* fonctionnait, *"revenues"* (pluriel) échouait,
alors que le sens est identique.
**Diagnostic** : le tokenizer BM25 faisait du matching exact de tokens,
sans normalisation morphologique.
**Fix** : ajout d'un stemming (`PorterStemmer`, `nltk`) à la tokenisation,
appliqué à la fois à l'indexation et à la recherche.
**Vérification isolée** : test direct de la fonction `tokenize()` — confirmé
que `"revenue"` et `"revenues"` produisent bien le même stem (`"revenu"`).
**Nuance importante** : un test de bout en bout sur le corpus réel restait
peu concluant, car "revenue" et "2024" sont des termes trop génériques dans
le corpus NVDA pour discriminer un tableau précis parmi des dizaines
d'autres qui les contiennent aussi — le stemming fonctionne correctement,
mais ne peut pas résoudre à lui seul un problème de généricité lexicale de
la question.

---

## Limites connues

Documentées honnêtement plutôt que masquées — comprendre ces limites est
plus utile en entretien qu'un système présenté comme parfait :

1. **La recherche dense sous-performe structurellement sur le contenu
   tabulaire.** Même avec des résumés enrichis, un tableau de chiffres
   s'embed moins bien qu'une phrase narrative fluide. Mitigé par le Hybrid
   Search (BM25) et les résumés, jamais éliminé complètement.
2. **Le reranker (cross-encoder) peut rétrograder un tableau pertinent
   au profit de texte narratif moins précis**, car entraîné majoritairement
   sur du langage naturel.
3. **Terminologie financière variable selon l'entreprise** ("revenue" vs
   "net sales" vs "revenues") — partiellement mitigé par les résumés de
   tableaux et le Query Rewriting, pas résolu à 100 %.
4. **Le juge Ragas (Llama 3 local) n'est pas assez rigoureux** pour détecter
   des hallucinations chiffrées subtiles (faithfulness resté à 1.0 sur un
   cas suspect). Un juge plus fort (GPT-4o-mini) donnerait une évaluation
   plus fiable, au prix du coût.
5. **Le LLM Router actuel est une heuristique par règles**, pas un
   classifieur ML entraîné — étape intermédiaire avant le vrai classifieur
   Scikit-Learn (prochaine étape du projet).
6. **L'appel "cloud" est simulé sans clé API** : sans `OPENAI_API_KEY`, le
   système retombe sur le modèle local en le signalant, pour rester
   démontrable sans frais — mais ça veut dire que le coût affiché dans l'UI
   est un coût *estimé*, pas un coût réellement engagé, tant qu'aucune clé
   n'est configurée.
7. **`download_filings.py` récupère toujours le *dernier* 10-K déposé** — au
   fil du temps, "le dernier 10-K" a changé d'exercice fiscal, ce qui a
   changé les données réellement indexées entre deux exécutions du pipeline.
8. **Le cache Streamlit (`@st.cache_resource`) charge les chunks BM25 en
   mémoire une seule fois au démarrage** — toute régénération de
   `all_chunks.jsonl` ou réindexation Qdrant pendant que l'app tourne déjà
   ne sera prise en compte qu'après un redémarrage complet du processus
   Streamlit (pas juste un rechargement de page).

---

## Setup et installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

1. **Télécharger les 10-K** : remplacer `CONTACT_EMAIL` dans
   `src/ingestion/download_filings.py`, puis `python src/ingestion/download_filings.py`.
2. **Parser** : `python src/ingestion/parse_filings.py`.
3. **Lancer Qdrant** : `docker-compose up -d` (dashboard sur `localhost:6333/dashboard`).
4. **Chunker** (génère aussi les résumés de tableaux, prend plusieurs minutes) :
   `python src/indexing/chunking.py`.
5. **Indexer** : `python src/indexing/embed_and_index.py`.
6. **Installer Ollama** et télécharger le modèle : `ollama pull llama3`.
7. **(Optionnel) Clé OpenAI** pour un vrai appel cloud : créer
   `.streamlit/secrets.toml` avec `OPENAI_API_KEY = "sk-..."`.
8. **Lancer l'interface** : `streamlit run app.py` (depuis la racine du projet).

**Après toute modification de `data/chunks/all_chunks.jsonl`** (nouveau
chunking), il faut supprimer et recréer la collection Qdrant avant de
réindexer :
```bash
python -c "from qdrant_client import QdrantClient; QdrantClient(url='http://localhost:6333').delete_collection('sec_filings')"
python src/indexing/embed_and_index.py
```

**Important** : l'app Streamlit charge le retriever une seule fois au
démarrage (`@st.cache_resource`), y compris les chunks BM25 en mémoire. Si
tu régénères `all_chunks.jsonl` ou réindexes Qdrant pendant que l'app
tourne déjà, **il faut arrêter et relancer `streamlit run app.py`**
complètement (pas juste recharger la page) pour que les changements soient
pris en compte.

---

## Prochaines étapes

- [ ] Remplacer le LLM Router heuristique par un vrai classifieur
      Scikit-Learn entraîné sur des questions étiquetées simple/complexe.
- [ ] Enrichir le jeu d'évaluation Ragas avec plus de `ground_truth`
      vérifiés manuellement, pour `context_precision`/`context_recall`.
- [ ] Envisager un juge Ragas plus fort (GPT-4o-mini) pour fiabiliser la
      détection d'hallucinations, au moins pour un sous-échantillon.

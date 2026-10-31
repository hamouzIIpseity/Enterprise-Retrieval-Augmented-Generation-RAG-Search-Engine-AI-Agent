"""
LLM Router : décide si une question doit être traitée par un modèle local
(gratuit) ou un modèle cloud (payant, plus puissant), selon sa difficulté
estimée.

Utilise le classifieur Scikit-Learn entraîné (TF-IDF + Logistic Regression,
voir generate_training_data.py + train_classifier.py) s'il est disponible.
Sinon, retombe sur une heuristique par mots-clés — utile avant d'avoir
entraîné le modèle, ou si le chargement échoue pour une raison quelconque.
L'interface publique (`route_question()`) est identique dans les deux cas,
donc rien d'autre à changer dans le reste du code selon la méthode active.
"""

from dataclasses import dataclass
from pathlib import Path

import joblib

_MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "routing" / "router_classifier.joblib"

_ml_classifier = None
if _MODEL_PATH.exists():
    try:
        _ml_classifier = joblib.load(_MODEL_PATH)
    except Exception:
        _ml_classifier = None  # modèle corrompu/incompatible -> fallback heuristique

# Mots-clés associés à des questions qui nécessitent du raisonnement
# multi-étapes ou du calcul plutôt qu'une simple extraction de fait.
# Utilisés seulement en fallback (voir estimate_complexity ci-dessous).
COMPLEX_KEYWORDS = [
    "compare", "comparison", "versus", " vs ", "trend", "growth rate",
    "calculate", "why", "analyze", "analysis", "explain", "difference between",
    "correlation", "predict", "forecast",
]

# Tarifs approximatifs (USD par 1000 tokens) utilisés pour l'estimation de
# coût affichée dans l'UI. Le modèle local est gratuit (tourne sur le CPU de
# l'utilisateur) ; les tarifs cloud sont ceux, indicatifs, de GPT-4o-mini.
LOCAL_COST_PER_1K_TOKENS = 0.0
CLOUD_COST_PER_1K_INPUT_TOKENS = 0.00015
CLOUD_COST_PER_1K_OUTPUT_TOKENS = 0.0006

LOCAL_MODEL_NAME = "Llama 3 (local, gratuit)"
CLOUD_MODEL_NAME = "GPT-4o-mini (cloud, payant)"


@dataclass
class RoutingDecision:
    complexity: str          # "simple" ou "complex"
    is_cloud: bool
    model_name: str
    reasoning: str           # explication courte, affichable dans l'UI
    method: str              # "ml" ou "heuristic", pour transparence dans l'UI


def _count_mentioned_companies(question: str) -> int:
    """Réutilise la logique de détection d'entreprise du retriever hybride
    pour estimer si la question porte sur une ou plusieurs entreprises —
    une question comparative multi-entreprises est presque toujours plus
    complexe qu'une question factuelle sur une seule. Utilisé seulement en
    fallback heuristique."""
    from hybrid_search import COMPANY_ALIASES  # import local pour éviter un cycle

    question_lower = question.lower()
    matched = {
        ticker
        for ticker, aliases in COMPANY_ALIASES.items()
        if any(alias in question_lower for alias in aliases)
    }
    return len(matched)


def _estimate_complexity_heuristic(question: str) -> str:
    question_lower = question.lower()

    if any(keyword in question_lower for keyword in COMPLEX_KEYWORDS):
        return "complex"
    if _count_mentioned_companies(question) >= 2:
        return "complex"
    if len(question.split()) > 25:
        return "complex"

    return "simple"


def estimate_complexity(question: str) -> tuple[str, str]:
    """Retourne (complexité, méthode utilisée)."""
    if _ml_classifier is not None:
        prediction = _ml_classifier.predict([question])[0]
        return ("complex" if prediction == "complex" else "simple"), "ml"
    return _estimate_complexity_heuristic(question), "heuristic"


def estimate_cost(is_cloud: bool, estimated_input_tokens: int, estimated_output_tokens: int) -> float:
    """Estimation grossière du coût en USD. Le comptage de tokens est
    approximé par le nombre de mots * 1.3 (proche de la réalité pour de
    l'anglais standard) plutôt que par un vrai tokenizer, pour rester léger
    et sans dépendance réseau supplémentaire."""
    if not is_cloud:
        return 0.0
    input_cost = (estimated_input_tokens / 1000) * CLOUD_COST_PER_1K_INPUT_TOKENS
    output_cost = (estimated_output_tokens / 1000) * CLOUD_COST_PER_1K_OUTPUT_TOKENS
    return round(input_cost + output_cost, 6)


def route_question(question: str) -> RoutingDecision:
    complexity, method = estimate_complexity(question)
    is_cloud = complexity == "complex"

    method_label = (
        "classifieur ML (TF-IDF + Logistic Regression)"
        if method == "ml"
        else "heuristique par mots-clés (fallback, classifieur pas encore entraîné)"
    )
    reasoning = (
        f"Jugée complexe par {method_label} -> routée vers un modèle plus puissant."
        if is_cloud
        else f"Jugée simple par {method_label} -> un modèle local suffit."
    )

    return RoutingDecision(
        complexity=complexity,
        is_cloud=is_cloud,
        model_name=CLOUD_MODEL_NAME if is_cloud else LOCAL_MODEL_NAME,
        reasoning=reasoning,
        method=method,
    )
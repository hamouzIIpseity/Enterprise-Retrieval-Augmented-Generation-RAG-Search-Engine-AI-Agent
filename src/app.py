"""
Interface Streamlit pour le projet "LLM Router RAG" : chat sur les 10-K
indexés, avec une sidebar qui expose les coulisses techniques de la dernière
requête (routing, coût estimé, évaluation Ragas à la demande).

Usage:
    streamlit run app.py
"""

import os
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "routing"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ingestion"))

from rag.generate import RAGPipeline  # noqa: E402
from ingestion.live_ingest import ingest_company_from_sec, ingest_uploaded_file  # noqa: E402

st.set_page_config(page_title="LLM Router RAG — SEC 10-K", page_icon="📊", layout="wide")

# Si une clé OpenAI est définie dans .streamlit/secrets.toml, on l'expose en
# variable d'environnement pour que generate.py (agnostique de Streamlit) la
# retrouve normalement via os.environ.
if "OPENAI_API_KEY" in st.secrets:
    os.environ.setdefault("OPENAI_API_KEY", st.secrets["OPENAI_API_KEY"])


@st.cache_resource(show_spinner="Chargement du pipeline RAG (modèles, index)...")
def load_pipeline() -> RAGPipeline:
    """Mis en cache par Streamlit : les modèles (embeddings, reranker) et
    l'index BM25 ne sont chargés qu'une seule fois, pas à chaque message."""
    return RAGPipeline()


def run_quick_ragas_eval(question: str, answer: str, contexts: list[str]) -> dict:
    """Évaluation Ragas à la demande sur la dernière réponse (faithfulness +
    answer_relevancy uniquement, pas besoin de ground_truth). Volontairement
    déclenchée à la demande plutôt qu'automatiquement à chaque message : un
    appel LLM-juge supplémentaire ajoute plusieurs secondes de latence, ce
    qui casserait la fluidité du chat si fait systématiquement."""
    from datasets import Dataset
    from langchain_community.chat_models import ChatOllama
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, faithfulness

    dataset = Dataset.from_list([{
        "question": question,
        "answer": answer,
        "contexts": contexts,
    }])

    judge_llm = LangchainLLMWrapper(ChatOllama(model="llama3"))
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    )

    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    df = results.to_pandas()
    return {
        "faithfulness": float(df["faithfulness"].iloc[0]),
        "answer_relevancy": float(df["answer_relevancy"].iloc[0]),
    }


# --- État de session ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_routing" not in st.session_state:
    st.session_state.last_routing = None
if "last_sources" not in st.session_state:
    st.session_state.last_sources = None
if "last_ragas" not in st.session_state:
    st.session_state.last_ragas = None
if "last_rewritten_query" not in st.session_state:
    st.session_state.last_rewritten_query = None
if "last_qa_for_eval" not in st.session_state:
    st.session_state.last_qa_for_eval = None


pipeline = load_pipeline()

# ============================== SIDEBAR ==============================
with st.sidebar:
    st.markdown("## 🎛️ Panneau de contrôle")

    # --- Paramètres (les deux switches, côte à côte, dans un cadre) ---
    with st.container(border=True):
        st.markdown("**⚙️ Paramètres de recherche**")

        col_a, col_b = st.columns(2)
        with col_a:
            force_local = st.toggle("💻 Local only", value=False, help=(
                "Force toutes les questions vers Llama 3 local, même les "
                "complexes, pour ne jamais utiliser le cloud."
            ))
        with col_b:
            use_query_rewriting = st.toggle("✏️ Reformulation", value=True, help=(
                "Enrichit la question avec du vocabulaire financier probable "
                "(ex: 'total', 'fiscal year') avant de chercher."
            ))

        if force_local:
            st.caption("💻 Mode forcé : tout tourne en local, gratuit.")
        else:
            st.caption("🔀 Auto : simple → local, complexe → cloud.")

        if not os.environ.get("OPENAI_API_KEY") and not force_local:
            st.warning(
                "Pas de clé OpenAI : les questions 'cloud' seront générées "
                "en local à la place.",
                icon="⚠️",
            )

    # --- Dernière requête : routing + coût, en un coup d'œil ---
    with st.container(border=True):
        st.markdown("**🔀 Dernière requête — LLM Router**")
        if st.session_state.last_routing:
            r = st.session_state.last_routing
            badge = "☁️ Cloud" if r["is_cloud"] else "💻 Local"

            col_model, col_cost = st.columns(2)
            col_model.metric("Modèle", badge)
            col_cost.metric("Coût estimé", f"${r['estimated_cost_usd']:.5f}")

            method_badge = "🤖 ML" if r.get("method") == "ml" else "📏 Heuristique"
            st.caption(f"**{r['model_name']}** · complexité : *{r['complexity']}* · méthode : {method_badge}")
            st.caption(f"💡 {r['reasoning']}")
        else:
            st.info("Pose une question pour voir le routing s'afficher ici.", icon="👋")

    # --- Ajouter un nouveau document à la base ---
    with st.expander("📥 Ajouter un document", expanded=False):
        st.markdown("**Depuis SEC EDGAR** (par ticker)")
        new_ticker = st.text_input(
            "Ticker", placeholder="ex: GOOGL, META, JPM...", label_visibility="collapsed"
        )
        if st.button("⬇️ Télécharger le dernier 10-K", use_container_width=True, disabled=not new_ticker):
            with st.spinner(
                f"Téléchargement + traitement de {new_ticker.upper()}... "
                f"(peut prendre plusieurs minutes selon le nombre de tableaux)"
            ):
                try:
                    result = ingest_company_from_sec(
                        new_ticker, pipeline.retriever, pipeline.retriever.embedding_model,
                        pipeline.retriever.qdrant,
                    )
                    if result.get("skipped"):
                        st.info(f"ℹ️ {result['ticker']} est déjà dans la base, rien téléchargé.", icon="ℹ️")
                    else:
                        st.success(
                            f"✅ {result['ticker']} ajouté ({result['n_chunks']} chunks indexés).",
                            icon="✅",
                        )
                except Exception as e:
                    st.error(f"Échec : {e}")

        st.divider()

        st.markdown("**Depuis un fichier local**")
        uploaded_file = st.file_uploader(
            "Fichier (PDF, HTML, DOCX, TXT)", type=["pdf", "html", "htm", "docx", "txt"]
        )
        upload_ticker = st.text_input("Label/ticker à associer", placeholder="ex: GOOGL")
        if st.button(
            "📤 Ajouter à la base", use_container_width=True,
            disabled=not (uploaded_file and upload_ticker),
        ):
            with st.spinner(
                "Traitement du fichier... (peut prendre plusieurs minutes selon le "
                "nombre de tableaux)"
            ):
                try:
                    result = ingest_uploaded_file(
                        uploaded_file.getvalue(), uploaded_file.name, upload_ticker,
                        pipeline.retriever, pipeline.retriever.embedding_model,
                        pipeline.retriever.qdrant,
                    )
                    st.success(
                        f"✅ {result['filename']} ajouté sous '{result['ticker']}' "
                        f"({result['n_chunks']} chunks indexés).",
                        icon="✅",
                    )
                except Exception as e:
                    st.error(f"Échec : {e}")

    # --- Question reformulée (seulement si pertinent, pour ne pas polluer) ---
    if use_query_rewriting and st.session_state.last_rewritten_query:
        with st.expander("✏️ Question reformulée", expanded=False):
            st.code(st.session_state.last_rewritten_query, language=None)

    # --- Sources (repliable, moins prioritaire visuellement) ---
    with st.expander("📚 Sources utilisées", expanded=False):
        if st.session_state.last_sources:
            for src in st.session_state.last_sources:
                icon = "📊" if src["type"] == "table" else "📄"
                st.markdown(f"{icon} **{src['ticker']}** — {src['section'][:45]}")
        else:
            st.caption("Les sources de la dernière réponse s'afficheront ici.")

    # --- Évaluation Ragas (repliable, à la demande) ---
    with st.expander("📈 Évaluation Ragas (à la demande)", expanded=False):
        st.caption("Ajoute plusieurs secondes de latence (appel LLM-juge).")
        eval_disabled = st.session_state.last_qa_for_eval is None
        if st.button("▶️ Évaluer la dernière réponse", disabled=eval_disabled, use_container_width=True):
            with st.spinner("Évaluation Ragas en cours..."):
                qa = st.session_state.last_qa_for_eval
                st.session_state.last_ragas = run_quick_ragas_eval(
                    qa["question"], qa["answer"], qa["contexts"]
                )

        if st.session_state.last_ragas:
            col1, col2 = st.columns(2)
            col1.metric("Faithfulness", f"{st.session_state.last_ragas['faithfulness']:.2f}")
            col2.metric("Relevancy", f"{st.session_state.last_ragas['answer_relevancy']:.2f}")
            st.caption(
                "⚠️ Juge : Llama 3 local — moins rigoureux qu'un GPT-4 sur des "
                "hallucinations subtiles (limite connue, voir README)."
            )

# ============================== ZONE DE CHAT ==============================
st.title("📊 LLM Router RAG — Recherche documentaire SEC 10-K")
st.caption(
    "Pose une question sur les rapports annuels d'Apple, Microsoft, NVIDIA, "
    "Amazon ou Tesla. Le système route automatiquement vers un modèle local "
    "ou cloud selon la complexité détectée."
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Pose ta question sur les 10-K..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents + génération de la réponse..."):
            start_time = time.time()
            try:
                result = pipeline.answer(question, force_local=force_local, use_query_rewriting=use_query_rewriting)
            except Exception as e:
                st.error(f"Erreur pendant la génération de la réponse : {e}")
                st.stop()
            elapsed = time.time() - start_time

        st.markdown(result["answer"])
        st.caption(
            f"⏱️ {elapsed:.1f}s · {result['routing']['model_name']} · "
            f"coût estimé ${result['routing']['estimated_cost_usd']:.6f} · "
            f"{len(result.get('sources', []))} source(s) récupérée(s)"
        )

    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
    st.session_state.last_routing = result["routing"]
    st.session_state.last_sources = result["sources"]
    st.session_state.last_qa_for_eval = {
        "question": question,
        "answer": result["answer"],
        "contexts": result["contexts"],
    }
    st.session_state.last_ragas = None  # reset : l'éval précédente ne correspond plus
    st.session_state.last_rewritten_query = result.get("rewritten_query")

    st.rerun()
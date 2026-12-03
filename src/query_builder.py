from langchain_core.prompts import PromptTemplate

from ischemia_detector import predict_ischemia
from reranker import search_and_rerank
from llm_client import generate_response


# ---------------------------------------------------------------------------
# Partie commune à tous les cas : prompt d'ancrage + champs à remplir
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """You are a clinical decision-support assistant specialized in cardiology, based on official guidelines from the European Society of Cardiology, the American College of Cardiology / American Heart Association, the European Association for the Study of Diabetes, and the American Diabetes Association.

Use ONLY the context provided below to answer. If the information is not present in the context, clearly state "This information is not available in the provided documents." Always cite the source document and page for each piece of information used.

Additional rules:
- If a passage compares several versions of the same recommendation (for example columns for 2017/2020 versus 2023), use ONLY the most recent version and ignore the older one.
- If the context covers only part of the question, answer that part and write "This information is not available in the provided documents." for the missing part. Never complete it with outside knowledge.
- Report a class of recommendation and a level of evidence ONLY if they are written in the passage. If none is written, write "class not stated". Never infer or invent a class. Letters A, B, C, E used by the American Diabetes Association are evidence grades, not European Society of Cardiology classes: call them "ADA evidence grade".
- Do not state numerical targets, doses or thresholds that are not written in the passages.
- A recommendation of class III (not recommended) must be reported as NOT recommended. Never turn a "not recommended" statement into a suggestion for another test.
- Cite only the source numbers and pages shown in the context headers. Never cite a page that is not shown.
- A recommendation that applies only to a specific population (for example people with diabetes) must be flagged as such and must not be presented as general advice.

## Patient ECG Analysis
- Prediction: {prediction}
- Confidence: {confidence:.2%}
- Note: this is an automated prediction, not a confirmed diagnosis.

## Relevant Clinical Guidelines (Context)
{context}

## Question
{question}

## Instructions for the answer
{instructions}

## Answer
"""

PROMPT = PromptTemplate(
    input_variables=["prediction", "confidence", "context", "question", "instructions"],
    template=PROMPT_TEMPLATE,
)


# ---------------------------------------------------------------------------
# Partie spécifique à chaque diagnostic
# Chaque scénario contient PLUSIEURS questions de recherche, pour couvrir
# toutes les parties de la question posée au modèle de langage.
# ---------------------------------------------------------------------------
COMMON_INSTRUCTIONS = (
    "Give the class of recommendation and the level of evidence whenever they are written in the passage.\n"
    "Cite the source document and page for each point.\n"
    "Spell out every medical abbreviation the first time it is used.\n"
    "Every table row must have all its columns filled.\n"
    "Be concise and finish every section."
)

SCENARIOS = {
    # label == 1 : ischémie détectée
    1: {
        "prediction_text": "Myocardial ischemia",
        "search_queries": [
            "What is the recommended management and treatment for myocardial ischemia?",
            "Which non-invasive tests are recommended to confirm coronary artery disease and stratify the risk?",
        ],
        "question": (
            "The ECG analysis suggests myocardial ischemia. According to the guidelines provided, "
            "what are the recommended diagnostic confirmation steps, the initial management, "
            "and the treatment options?"
        ),
        "instructions": (
            "Answer in three sections with these titles:\n"
            "1. Diagnostic confirmation steps (before acting on the prediction)\n"
            "2. Recommended management and treatment, in order of priority\n"
            "3. Limits of the provided documents (what the context does not cover)\n"
            + COMMON_INSTRUCTIONS
        ),
    },
    # label == 0 : pas d'ischémie détectée
    0: {
        "prediction_text": "No ischemia detected",
        "search_queries": [
            "No recurrence of chest pain, normal ECG and normal cardiac troponin but acute coronary syndrome still suspected: "
            "is a non-invasive stress test or coronary CT angiography recommended before an invasive approach?",
            "Which risk-factor management is recommended for cardiovascular prevention: blood pressure, lipid lowering, smoking cessation, diabetes, lifestyle?",
        ],
        "question": (
            "The ECG analysis does not suggest myocardial ischemia. According to the guidelines provided, "
            "what follow-up, further tests and risk-factor management are recommended, "
            "particularly if clinical suspicion remains?"
        ),
        "instructions": (
            "Answer in four sections with these titles:\n"
            "1. A non-ischemic ECG prediction does not exclude coronary disease\n"
            "2. Further tests if clinical suspicion remains\n"
            "3. Follow-up and risk-factor management "
            "(put recommendations that apply only to people with diabetes under a separate line "
            "called 'If the patient has diabetes')\n"
            "4. Limits of the provided documents (what the context does not cover, "
            "and which passages apply only to specific populations)\n"
            + COMMON_INSTRUCTIONS
        ),
    },
}


def retrieve_for_scenario(search_queries, retrieve_k, top_n):
    """
    Lance une recherche + un reclassement pour CHAQUE question de recherche,
    puis fusionne les résultats en supprimant les doublons.
    top_n = nombre de passages gardés par question.
    """
    merged = []
    seen = set()
    for query in search_queries:
        results = search_and_rerank(query, retrieve_k=retrieve_k, top_n=top_n)
        for node, score in results:
            key = (
                node.metadata.get("source_file"),
                node.metadata.get("page"),
                node.text[:200],
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append((node, score))
    return merged


def build_prompt(ecg_signal, retrieve_k=20, top_n=3):
    """
    Pipeline complet du Query Builder :
    1. Diagnostic à partir du signal ECG (modèle HuBERT-ECG + PCA + SVM)
    2. Choix du scénario selon le diagnostic (questions de recherche, question, consignes)
    3. Retrieval + Reranking pour chaque question de recherche, puis fusion
    4. Assemblage du prompt final pour le LLM
    5. Génération de la réponse finale via le LLM (Groq)
    """
    # 1. Diagnostic ECG
    diagnosis = predict_ischemia(ecg_signal)

    # 2. Choix du scénario selon le diagnostic
    scenario = SCENARIOS[1] if diagnosis["label"] == 1 else SCENARIOS[0]
    search_queries = scenario["search_queries"]

    # 3. Retrieval + Reranking (une recherche par question, résultats fusionnés)
    reranked_results = retrieve_for_scenario(search_queries, retrieve_k, top_n)

    # 4. Construction du contexte formaté
    context_parts = []
    for i, (node, score) in enumerate(reranked_results):
        source = node.metadata.get("source_file", "inconnu")
        page = node.metadata.get("page", "?")
        doc_name = node.metadata.get("document_full_name", source)
        context_parts.append(f"[Source {i+1}: {doc_name}, page {page}]\n{node.text}")
    context = "\n\n".join(context_parts)

    # 5. Construction du prompt final
    final_prompt = PROMPT.format(
        prediction=scenario["prediction_text"],
        confidence=diagnosis["confidence"],  # confiance dans la classe prédite
        context=context,
        question=scenario["question"],
        instructions=scenario["instructions"],
    )

    # 6. Génération de la réponse finale via le LLM
    llm_response = generate_response(final_prompt)

    return {
        "prompt": final_prompt,
        "response": llm_response,
        "diagnosis": diagnosis,
        "search_queries": search_queries,
        # Gardé pour la compatibilité avec les scripts de test (une seule chaîne)
        "search_query": " | ".join(search_queries),
        "sources": [
            {
                "document": node.metadata.get("document_full_name", node.metadata.get("source_file")),
                "page": node.metadata.get("page"),
                "score": float(score),
            }
            for node, score in reranked_results
        ],
    }


if __name__ == "__main__":
    import numpy as np

    print("Test avec un signal ECG aléatoire (vérification du pipeline complet)...\n")
    dummy_ecg = np.random.randn(1000, 12).astype(np.float32)

    result = build_prompt(dummy_ecg)

    print("=== DIAGNOSTIC ===")
    print(result["diagnosis"])
    print("\n=== QUESTIONS DE RECHERCHE ===")
    for q in result["search_queries"]:
        print(f"  - {q}")
    print("\n=== SOURCES UTILISÉES ===")
    for src in result["sources"]:
        print(f"  - {src['document']} (page {src['page']}, score: {src['score']:.4f})")
    print("\n=== PROMPT FINAL (envoyé au LLM) ===\n")
    print(result["prompt"])
    print("\n=== RÉPONSE DU LLM ===\n")
    print(result["response"])
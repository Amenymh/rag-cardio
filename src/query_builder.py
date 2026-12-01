from langchain_core.prompts import PromptTemplate

from ischemia_detector import predict_ischemia
from reranker import search_and_rerank
from llm_client import generate_response


# Partie commune à tous les cas
PROMPT_TEMPLATE = """You are a clinical decision-support assistant specialized in cardiology, based on official guidelines from the European Society of Cardiology, the American College of Cardiology / American Heart Association, the European Association for the Study of Diabetes, and the American Diabetes Association.

Use ONLY the context provided below to answer. If the information is not present in the context, clearly state "This information is not available in the provided documents." Always cite the source document and page for each piece of information used.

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


# Partie spécifique à chaque diagnostic
SCENARIOS = {
    # label == 1 : ischémie détectée
    1: {
        "search_query": "What is the recommended management and treatment for myocardial ischemia?",
        "question": (
            "The ECG analysis suggests myocardial ischemia. According to the guidelines provided, "
            "what are the recommended diagnostic confirmation steps, the initial management, "
            "and the treatment options?"
        ),
        "instructions": (
            "1. Start with the diagnostic confirmation steps recommended before acting on the prediction.\n"
            "2. Then describe the recommended management and treatment, in order of priority.\n"
            "3. Give the class of recommendation and the level of evidence whenever they appear in the context.\n"
            "4. Cite the source document and page for each point."
        ),
    },
    # label == 0 : pas d'ischémie détectée
    0: {
        "search_query": "What is the recommended follow-up for a patient with no signs of ischemia on the ECG?",
        "question": (
            "The ECG analysis does not suggest myocardial ischemia. According to the guidelines provided, "
            "what follow-up, further tests and risk-factor management are recommended, "
            "particularly if clinical suspicion remains?"
        ),
        "instructions": (
            "1. Explain that a non-ischemic ECG prediction does not exclude coronary disease.\n"
            "2. Describe the recommended further tests if clinical suspicion remains.\n"
            "3. Describe the recommended follow-up and risk-factor management.\n"
            "4. Cite the source document and page for each point."
        ),
    },
}


def build_prompt(ecg_signal, retrieve_k=20, top_n=3):
    """
    Pipeline complet du Query Builder :
    1. Diagnostic à partir du signal ECG (modèle SVM + Transformer)
    2. Choix du scénario (question de recherche, question et consignes) selon le diagnostic
    3. Retrieval + Reranking dans la base de guidelines
    4. Assemblage du prompt final pour le LLM
    5. Génération de la réponse finale via le LLM (Groq)
    """
    # 1. Diagnostic ECG
    diagnosis = predict_ischemia(ecg_signal)

    # 2. Choix du scénario selon le diagnostic
    scenario = SCENARIOS[1] if diagnosis["label"] == 1 else SCENARIOS[0]
    search_query = scenario["search_query"]

    # 3. Retrieval + Reranking
    reranked_results = search_and_rerank(search_query, retrieve_k=retrieve_k, top_n=top_n)

    # 4. Construction du contexte formaté
    context_parts = []
    for i, (node, score) in enumerate(reranked_results):
        source = node.metadata.get("source_file", "inconnu")
        page = node.metadata.get("page", "?")
        doc_name = node.metadata.get("document_full_name", source)
        context_parts.append(f"[Source {i+1}: {doc_name}, page {page}]\n{node.text}")
    context = "\n\n".join(context_parts)

    # 5. Construction du prompt final
    prompt_template = PromptTemplate(
        input_variables=["prediction", "confidence", "context", "question", "instructions"],
        template=PROMPT_TEMPLATE,
    )

    final_prompt = prompt_template.format(
        prediction=diagnosis["label_text"],
        confidence=diagnosis["probability"],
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
        "search_query": search_query,
        "sources": [
            {
                "document": node.metadata.get("document_full_name", node.metadata.get("source_file")),
                "page": node.metadata.get("page"),
                "score": float(score),
            }
            for node, score in reranked_results
        ],
    }
from langchain_core.prompts import PromptTemplate

from ischemia_detector import predict_ischemia
from reranker import search_and_rerank
from llm_client import generate_response


PROMPT_TEMPLATE = """You are a clinical decision-support assistant specialized in cardiology, based on official guidelines from ESC, ACC/AHA, EASD, and ADA.

Use ONLY the context provided below to answer. If the information is not present in the context, clearly state "This information is not available in the provided documents." Always cite the source document and page for each piece of information used.

## Patient ECG Analysis
- Prediction: {prediction}
- Confidence: {confidence:.2%}

## Relevant Clinical Guidelines (Context)
{context}

## Question
Based on the ECG analysis above, what is the recommended clinical management, according to the guidelines provided?

## Answer
"""


def build_prompt(ecg_signal, retrieve_k=20, top_n=3):
    """
    Pipeline complet du Query Builder :
    1. Diagnostic à partir du signal ECG (modèle SVM+Transformer)
    2. Construction d'une question de recherche à partir du diagnostic
    3. Retrieval + Reranking dans la base de guidelines
    4. Assemblage du prompt final pour le LLM
    5. Génération de la réponse finale via le LLM (Groq)
    """
    # 1. Diagnostic ECG
    diagnosis = predict_ischemia(ecg_signal)

    # 2. Construction de la question de recherche à partir du diagnostic
    if diagnosis["label"] == 1:
        search_query = "What is the recommended management and treatment for myocardial ischemia?"
    else:
        search_query = "What is the recommended follow-up for a normal ECG with no signs of ischemia?"

    # 3. Retrieval + Reranking
    reranked_results = search_and_rerank(search_query, retrieve_k=retrieve_k, top_n=top_n)

    # 4. Construction du contexte formaté
    context_parts = []
    for i, (node, score) in enumerate(reranked_results):
        source = node.metadata.get("source_file", "inconnu")
        page = node.metadata.get("page", "?")
        doc_name = node.metadata.get("document_full_name", source)
        context_parts.append(
            f"[Source {i+1}: {doc_name}, page {page}]\n{node.text}"
        )
    context = "\n\n".join(context_parts)

    # 5. Construction du prompt final
    prompt_template = PromptTemplate(
        input_variables=["prediction", "confidence", "context"],
        template=PROMPT_TEMPLATE,
    )

    final_prompt = prompt_template.format(
        prediction=diagnosis["label_text"],
        confidence=diagnosis["probability"],
        context=context,
    )

    # 6. Génère la réponse finale via le LLM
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


if __name__ == "__main__":
    import numpy as np

    print("Test avec un signal ECG aléatoire (vérification du pipeline complet)...\n")
    dummy_ecg = np.random.randn(1000, 12).astype(np.float32)

    result = build_prompt(dummy_ecg)

    print("=== DIAGNOSTIC ===")
    print(result["diagnosis"])
    print("\n=== QUESTION DE RECHERCHE ===")
    print(result["search_query"])
    print("\n=== SOURCES UTILISÉES ===")
    for src in result["sources"]:
        print(f"  - {src['document']} (page {src['page']}, score: {src['score']:.4f})")
    print("\n=== PROMPT FINAL (envoyé au LLM) ===\n")
    print(result["prompt"])
    print("\n=== RÉPONSE DU LLM ===\n")
    print(result["response"])
from sentence_transformers import CrossEncoder
from retriever import search

_reranker = None


def load_reranker():
    """Charge le modèle BGE-Reranker via sentence-transformers (mis en cache)."""
    global _reranker
    if _reranker is None:
        print("Chargement du modèle BGE-Reranker...")
        _reranker = CrossEncoder("BAAI/bge-reranker-base")
    return _reranker


def rerank(query, nodes, top_n=3):
    """
    Réordonne les nodes candidats selon leur pertinence réelle par rapport
    à la question, et garde les top_n meilleurs.
    """
    reranker = load_reranker()

    pairs = [[query, node.text] for node in nodes]
    scores = reranker.predict(pairs)

    scored_nodes = list(zip(nodes, scores))
    scored_nodes.sort(key=lambda x: x[1], reverse=True)

    return scored_nodes[:top_n]


def search_and_rerank(query, retrieve_k=20, top_n=3):
    """Pipeline complet : retrieval (top 20) puis reranking (top 3)."""
    candidates = search(query, top_k=retrieve_k)
    reranked = rerank(query, candidates, top_n=top_n)
    return reranked


if __name__ == "__main__":
    query = "What is the recommended treatment for ST-elevation myocardial infarction?"

    results = search_and_rerank(query, retrieve_k=20, top_n=3)

    print(f"\nQuestion : {query}\n")
    print(f"Top {len(results)} résultats après reranking :\n")
    for i, (node, score) in enumerate(results):
        print(f"--- Résultat {i+1} (score reranker: {score:.4f}) ---")
        print(f"Source : {node.metadata.get('source_file')} — page {node.metadata.get('page')}")
        print(f"Texte : {node.text[:300]}...")
        print()
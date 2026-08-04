import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


def load_index(persist_dir="data/chroma_db", collection_name="esc_cardio"):
    """Recharge l'index existant depuis ChromaDB (ne recrée rien)."""
    embed_model = HuggingFaceEmbedding(model_name="NeuML/pubmedbert-base-embeddings")

    chroma_client = chromadb.PersistentClient(path=persist_dir)
    chroma_collection = chroma_client.get_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
    return index


def search(query, top_k=20):
    """
    Recherche les chunks les plus pertinents pour une question donnée.
    top_k=20 par défaut, conformément au pipeline défini (avant reranking).
    """
    index = load_index()
    retriever = index.as_retriever(similarity_top_k=top_k)

    results = retriever.retrieve(query)
    return results


def print_results(results):
    """Affiche les résultats de manière lisible (pour debug/test)."""
    print(f"Nombre de résultats : {len(results)}\n")
    for i, node in enumerate(results):
        print(f"--- Résultat {i+1} (score: {node.score:.3f}) ---")
        print(f"Source : {node.metadata.get('source_file', 'inconnu')} — page {node.metadata.get('page', '?')}")
        print(f"Texte : {node.text[:200]}...")
        print()


if __name__ == "__main__":
    query = "What is the recommended treatment for ST-elevation myocardial infarction?"
    results = search(query, top_k=20)
    print_results(results)
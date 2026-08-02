from pathlib import Path
from llama_index.readers.file import PyMuPDFReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SemanticSplitterNodeParser

def load_documents(data_path="data/raw"):
    """Recharge les documents (même fonction que parser.py)."""
    reader = PyMuPDFReader()
    all_documents = []
    pdf_files = list(Path(data_path).glob("*.pdf"))

    for pdf_file in pdf_files:
        docs = reader.load_data(file_path=str(pdf_file))
        for doc in docs:
            doc.metadata["source_file"] = pdf_file.name
        all_documents.extend(docs)

    return all_documents

def build_semantic_chunks(documents):
    """Découpe les documents en chunks sémantiques avec PubMedBERT."""
    print("Chargement du modèle PubMedBERT...")
    embed_model = HuggingFaceEmbedding(
        model_name="NeuML/pubmedbert-base-embeddings"
    )

    splitter = SemanticSplitterNodeParser(
        buffer_size=1,
        breakpoint_percentile_threshold=95,
        embed_model=embed_model,
    )

    print("Découpage en cours (chunking sémantique)...")
    nodes = splitter.get_nodes_from_documents(documents)
    return nodes

def save_chunks_sample(nodes, output_path="data/processed/chunks_sample.txt", n=20):
    """Sauvegarde un échantillon de chunks pour vérification manuelle."""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, node in enumerate(nodes[:n]):
            f.write(f"\n{'='*80}\n")
            f.write(f"CHUNK {i+1} — Source: {node.metadata.get('source_file', 'inconnu')}\n")
            f.write(f"Longueur: {len(node.text)} caractères\n")
            f.write(f"{'='*80}\n")
            f.write(node.text)
            f.write("\n")
    print(f"\n{n} chunks sauvegardés dans {output_path}")

if __name__ == "__main__":
    documents = load_documents()
    print(f"Documents chargés : {len(documents)}\n")

    nodes = build_semantic_chunks(documents)

    print(f"\nNombre total de chunks générés : {len(nodes)}")
    print(f"\n--- Aperçu du premier chunk ---\n")
    print(f"Source : {nodes[0].metadata.get('source_file', 'inconnu')}")
    print(f"Longueur : {len(nodes[0].text)} caractères")
    print(f"\nTexte :\n{nodes[0].text[:500]}")

    save_chunks_sample(nodes)
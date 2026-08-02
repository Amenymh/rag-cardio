import json
import chromadb
from pathlib import Path
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PyMuPDFReader

from chunker import build_semantic_chunks

TRACKING_FILE = "data/processed_files.json"


def load_tracking():
    """Charge la liste des fichiers déjà traités (vide si première exécution)."""
    if Path(TRACKING_FILE).exists():
        with open(TRACKING_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_tracking(tracking):
    """Sauvegarde la liste mise à jour des fichiers traités."""
    with open(TRACKING_FILE, "w", encoding="utf-8") as f:
        json.dump(tracking, f, indent=2, ensure_ascii=False)


def get_new_pdf_files(data_path="data/raw"):
    """Retourne uniquement les PDF pas encore traités."""
    tracking = load_tracking()
    all_pdfs = list(Path(data_path).glob("*.pdf"))
    new_pdfs = [f for f in all_pdfs if f.name not in tracking]
    return new_pdfs, tracking


def load_specific_documents(pdf_files):
    """Parse uniquement les PDF passés en paramètre (pas tout le dossier)."""
    reader = PyMuPDFReader()
    all_documents = []
    for pdf_file in pdf_files:
        docs = reader.load_data(file_path=str(pdf_file))
        for doc in docs:
            doc.metadata["source_file"] = pdf_file.name
        all_documents.extend(docs)
    return all_documents


def build_or_update_vector_index(persist_dir="data/chroma_db", collection_name="esc_cardio"):
    """
    Ajoute uniquement les NOUVEAUX documents à la base ChromaDB existante.
    Si la base n'existe pas encore, la crée.
    """
    new_pdfs, tracking = get_new_pdf_files()

    if not new_pdfs:
        print("✅ Aucun nouveau document à traiter. La base est déjà à jour.")
        return

    print(f"Nouveaux fichiers détectés : {[f.name for f in new_pdfs]}\n")

    documents = load_specific_documents(new_pdfs)
    print(f"Documents chargés : {len(documents)}")

    nodes = build_semantic_chunks(documents)
    print(f"Chunks générés : {len(nodes)}\n")

    embed_model = HuggingFaceEmbedding(model_name="NeuML/pubmedbert-base-embeddings")
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("Génération des embeddings et ajout à la base existante...")
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
    index.insert_nodes(nodes)

    for pdf_file in new_pdfs:
        tracking[pdf_file.name] = {
            "chunks": len([n for n in nodes if n.metadata.get("source_file") == pdf_file.name])
        }
    save_tracking(tracking)

    print(f"\n✅ {len(new_pdfs)} nouveau(x) document(s) ajouté(s) à la base ChromaDB.")
    print(f"Total de documents suivis : {len(tracking)}")


if __name__ == "__main__":
    build_or_update_vector_index()
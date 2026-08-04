import chromadb

def inspect_database(persist_dir="data/chroma_db", collection_name="esc_cardio"):
    """Affiche un aperçu du contenu de la base ChromaDB."""
    
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)

    # Nombre total de vecteurs/chunks stockés
    total = collection.count()
    print(f"Nombre total de chunks dans la base : {total}\n")

    # Récupère un échantillon (les 5 premiers, avec leur texte et métadonnées)
    sample = collection.get(limit=5, include=["documents", "metadatas"])

    print("--- Aperçu des 5 premiers chunks ---\n")
    for i, (doc, meta) in enumerate(zip(sample["documents"], sample["metadatas"])):
        print(f"Chunk {i+1}")
        print(f"  Source : {meta.get('source_file', 'inconnu')}")
        print(f"  Texte (200 premiers caractères) : {doc[:200]}")
        print()

    # Répartition des chunks par document source
    print("--- Répartition des chunks par document ---\n")
    all_data = collection.get(include=["metadatas"])
    from collections import Counter
    sources = [m.get("source_file", "inconnu") for m in all_data["metadatas"]]
    counts = Counter(sources)
    for source, count in counts.items():
        print(f"  {source} : {count} chunks")

if __name__ == "__main__":
    inspect_database()
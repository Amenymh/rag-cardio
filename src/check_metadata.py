import chromadb

client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_collection("esc_cardio")

sample = collection.get(limit=3, include=["metadatas", "documents"])

for i, meta in enumerate(sample["metadatas"]):
    print(f"--- Chunk {i+1} ---")
    print(meta)
    print()
from pathlib import Path
from llama_index.readers.file import PyMuPDFReader
from llama_index.core import Document

def load_documents(data_path="data/raw"):
    """
    Charge tous les PDF d'un dossier avec le lecteur PyMuPDF (plus fiable).
    """
    reader = PyMuPDFReader()
    all_documents = []

    pdf_files = list(Path(data_path).glob("*.pdf"))
    print(f"Fichiers PDF trouvés : {[f.name for f in pdf_files]}\n")

    for pdf_file in pdf_files:
        docs = reader.load_data(file_path=str(pdf_file))
        for doc in docs:
            doc.metadata["source_file"] = pdf_file.name
        all_documents.extend(docs)

    return all_documents

if __name__ == "__main__":
    documents = load_documents()

    print(f"Nombre de documents/pages chargés : {len(documents)}")
    print(f"\n--- Aperçu du premier document ---\n")
    print(f"Source : {documents[0].metadata}")
    print(f"\nTexte (500 premiers caractères) :\n{documents[0].text[:500]}")
from pathlib import Path
from llama_index.readers.file import PyMuPDFReader

def load_and_save_per_file(data_path="data/raw", output_path="data/processed"):
    """
    Charge chaque PDF séparément et sauvegarde son texte extrait
    dans un fichier .txt pour vérification manuelle.
    """
    reader = PyMuPDFReader()
    Path(output_path).mkdir(parents=True, exist_ok=True)

    pdf_files = list(Path(data_path).glob("*.pdf"))

    for pdf_file in pdf_files:
        docs = reader.load_data(file_path=str(pdf_file))
        
        # Concatène toutes les pages de ce PDF en un seul texte
        full_text = ""
        for doc in docs:
            full_text += doc.text + "\n\n"
        
        # Sauvegarde dans un fichier texte du même nom
        output_file = Path(output_path) / f"{pdf_file.stem}.txt"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(full_text)
        
        print(f"{pdf_file.name} → {len(docs)} pages, {len(full_text)} caractères → sauvegardé dans {output_file}")

if __name__ == "__main__":
    load_and_save_per_file()
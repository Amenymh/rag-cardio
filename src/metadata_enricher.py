"""
Enrichit les métadonnées des chunks déjà présents dans ChromaDB,
sans recalculer les embeddings (juste une mise à jour de métadonnées).

Ajoute :
- page (renommage propre du champ 'source')
- year, doc_type (mapping statique par document)
- recommendation_class, evidence_level (extraits par regex du texte)
- keywords (matching contre une liste de termes médicaux)
"""

import re
import chromadb

PERSIST_DIR = "data/chroma_db"
COLLECTION_NAME = "esc_cardio"

# --- 1. Mapping statique : Document -> (Année, Type) ---
DOCUMENT_INFO = {
    "acs_2023.pdf": {"year": 2023, "doc_type": "ESC Guideline", "full_name": "ESC Guidelines for Acute Coronary Syndromes"},
    "af_2024.pdf": {"year": 2024, "doc_type": "ESC Guideline", "full_name": "ESC Guidelines for Atrial Fibrillation"},
    "ccs_2024.pdf": {"year": 2024, "doc_type": "ESC Guideline", "full_name": "ESC Guidelines for Chronic Coronary Syndromes"},
    "hypertension_2024.pdf": {"year": 2024, "doc_type": "ESC Guideline", "full_name": "ESC Guidelines for Hypertension"},
    "revascularization_2018.pdf": {"year": 2018, "doc_type": "ESC/EACTS Guideline", "full_name": "ESC/EACTS Guidelines on Myocardial Revascularization"},
    "dyslipidemia_lpa_2026.pdf": {"year": 2026, "doc_type": "ACC/AHA Guideline", "full_name": "ACC/AHA Guideline on the Management of Dyslipidemia"},
    "diabetes_distress_easd_2026.pdf": {"year": 2026, "doc_type": "EASD Guideline", "full_name": "EASD Guideline on Diabetes Distress"},
    "ada_standards_of_care_2026.pdf": {"year": 2026, "doc_type": "ADA Standards of Care", "full_name": "ADA Standards of Care in Diabetes 2026"},
}

# --- 2. Regex pour Classe de recommandation et Niveau de preuve ---
CLASS_PATTERN = re.compile(r"\bClass\s+(I{1,3}[ab]?|IV)\b", re.IGNORECASE)
LEVEL_PATTERN = re.compile(r"\bLevel\s+([ABC](-(R|NR|LD|EO))?)\b", re.IGNORECASE)

# --- 3. Liste de mots-clés médicaux à détecter ---
KEYWORD_LIST = [
    "ischemia", "ischaemia", "STEMI", "NSTEMI", "myocardial infarction",
    "atrial fibrillation", "hypertension", "blood pressure",
    "diabetes", "diabetic", "dyslipidemia", "cholesterol", "LDL", "Lp(a)",
    "revascularization", "PCI", "coronary artery bypass", "CABG",
    "heart failure", "ECG", "ST depression", "ST elevation",
    "coronary angiography", "statin", "anticoagulation",
]


def extract_class_and_level(text):
    """Extrait la classe de recommandation et le niveau de preuve les plus fréquents dans un texte."""
    classes = CLASS_PATTERN.findall(text)
    levels = LEVEL_PATTERN.findall(text)

    rec_class = f"Class {classes[0]}" if classes else None
    evidence_level = f"Level {levels[0][0]}" if levels else None
    return rec_class, evidence_level


def extract_keywords(text):
    """Retourne les mots-clés détectés dans le texte, sous forme de chaîne séparée par des virgules."""
    text_lower = text.lower()
    found = [kw for kw in KEYWORD_LIST if kw.lower() in text_lower]
    return ", ".join(found) if found else None


def enrich_all_metadata():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    total = collection.count()
    print(f"Chunks à enrichir : {total}\n")

    batch_size = 200
    updated_count = 0

    offset = 0
    while offset < total:
        batch = collection.get(
            limit=batch_size,
            offset=offset,
            include=["metadatas", "documents"],
        )
        ids = batch["ids"]
        metadatas = batch["metadatas"]
        documents = batch["documents"]

        new_metadatas = []
        for meta, doc_text in zip(metadatas, documents):
            source_file = meta.get("source_file", "")
            info = DOCUMENT_INFO.get(source_file, {})

            rec_class, evidence_level = extract_class_and_level(doc_text)
            keywords = extract_keywords(doc_text)

            updated_meta = dict(meta)
            updated_meta["page"] = meta.get("source", None)
            updated_meta["year"] = info.get("year")
            updated_meta["doc_type"] = info.get("doc_type")
            updated_meta["document_full_name"] = info.get("full_name")
            if rec_class:
                updated_meta["recommendation_class"] = rec_class
            if evidence_level:
                updated_meta["evidence_level"] = evidence_level
            if keywords:
                updated_meta["keywords"] = keywords

            updated_meta = {k: v for k, v in updated_meta.items() if v is not None}

            new_metadatas.append(updated_meta)

        collection.update(ids=ids, metadatas=new_metadatas)
        updated_count += len(ids)
        print(f"  {updated_count}/{total} chunks mis à jour...")

        offset += batch_size

    print(f"\n✅ Enrichissement terminé : {updated_count} chunks mis à jour.")


if __name__ == "__main__":
    enrich_all_metadata()
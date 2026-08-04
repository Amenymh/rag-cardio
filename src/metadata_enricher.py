"""
Enrichit les métadonnées des chunks déjà présents dans ChromaDB,
sans recalculer les embeddings.

Met à jour à la fois :
- les métadonnées "plates" de Chroma
- le champ interne _node_content (utilisé par LlamaIndex pour reconstruire les nodes)
"""

import re
import json
import chromadb

PERSIST_DIR = "data/chroma_db"
COLLECTION_NAME = "esc_cardio"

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

CLASS_PATTERN = re.compile(r"\bClass\s+(I{1,3}[ab]?|IV)\b", re.IGNORECASE)
LEVEL_PATTERN = re.compile(r"\bLevel\s+([ABC](-(R|NR|LD|EO))?)\b", re.IGNORECASE)

KEYWORD_LIST = [
    "ischemia", "ischaemia", "STEMI", "NSTEMI", "myocardial infarction",
    "atrial fibrillation", "hypertension", "blood pressure",
    "diabetes", "diabetic", "dyslipidemia", "cholesterol", "LDL", "Lp(a)",
    "revascularization", "PCI", "coronary artery bypass", "CABG",
    "heart failure", "ECG", "ST depression", "ST elevation",
    "coronary angiography", "statin", "anticoagulation",
]


def extract_class_and_level(text):
    classes = CLASS_PATTERN.findall(text)
    levels = LEVEL_PATTERN.findall(text)
    rec_class = f"Class {classes[0]}" if classes else None
    evidence_level = f"Level {levels[0][0]}" if levels else None
    return rec_class, evidence_level


def extract_keywords(text):
    text_lower = text.lower()
    found = [kw for kw in KEYWORD_LIST if kw.lower() in text_lower]
    return ", ".join(found) if found else None


def build_extra_fields(meta, doc_text):
    """Construit le dict des nouveaux champs à ajouter, à partir des métadonnées existantes et du texte."""
    source_file = meta.get("source_file", "")
    info = DOCUMENT_INFO.get(source_file, {})
    rec_class, evidence_level = extract_class_and_level(doc_text)
    keywords = extract_keywords(doc_text)

    extra = {
        "page": meta.get("source"),
        "year": info.get("year"),
        "doc_type": info.get("doc_type"),
        "document_full_name": info.get("full_name"),
    }
    if rec_class:
        extra["recommendation_class"] = rec_class
    if evidence_level:
        extra["evidence_level"] = evidence_level
    if keywords:
        extra["keywords"] = keywords

    return {k: v for k, v in extra.items() if v is not None}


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
            extra_fields = build_extra_fields(meta, doc_text)

            # 1. Met à jour les métadonnées plates
            updated_meta = dict(meta)
            updated_meta.update(extra_fields)

            # 2. Met à jour le JSON interne _node_content (ce que LlamaIndex relit vraiment)
            node_content_raw = meta.get("_node_content")
            if node_content_raw:
                try:
                    node_content = json.loads(node_content_raw)
                    node_content.setdefault("metadata", {})
                    node_content["metadata"].update(extra_fields)
                    updated_meta["_node_content"] = json.dumps(node_content)
                except (json.JSONDecodeError, TypeError):
                    pass  # si jamais le format est inattendu, on ne casse pas le reste

            updated_meta = {k: v for k, v in updated_meta.items() if v is not None}
            new_metadatas.append(updated_meta)

        collection.update(ids=ids, metadatas=new_metadatas)
        updated_count += len(ids)
        print(f"  {updated_count}/{total} chunks mis à jour...")
        offset += batch_size

    print(f"\n✅ Enrichissement terminé : {updated_count} chunks mis à jour.")


if __name__ == "__main__":
    enrich_all_metadata()
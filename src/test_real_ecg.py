"""
Test du pipeline complet avec un VRAI signal ECG (téléchargé depuis PTB-XL),
au lieu d'un signal aléatoire.
"""

import os
import wfdb
import numpy as np

from query_builder import build_prompt

ECG_ID = "00001"
FOLDER = "00000"

DATA_DIR = "data/test_ecg"
os.makedirs(DATA_DIR, exist_ok=True)


def download_sample_ecg():
    """Télécharge un exemple ECG réel depuis PhysioNet (PTB-XL)."""
    base_url = f"https://physionet.org/files/ptb-xl/1.0.3/records100/{FOLDER}/{FOLDER[:3]}{ECG_ID[-2:]}_lr"
    dest = f"{DATA_DIR}/{ECG_ID}_lr"

    for ext in [".dat", ".hea"]:
        url = base_url + ext
        os.system(f'curl -s -o "{dest}{ext}" "{url}"')

    return dest


if __name__ == "__main__":
    print("Téléchargement d'un ECG réel depuis PTB-XL...\n")
    ecg_path = download_sample_ecg()

    print("Chargement du signal...")
    record = wfdb.rdrecord(ecg_path)
    ecg_signal = record.p_signal.astype(np.float32)

    print(f"Signal chargé, forme : {ecg_signal.shape}\n")

    print("Lancement du pipeline complet (diagnostic -> retrieval -> reranking -> LLM)...\n")
    result = build_prompt(ecg_signal)

    print("=== DIAGNOSTIC ===")
    print(result["diagnosis"])
    print("\n=== SOURCES UTILISÉES ===")
    for src in result["sources"]:
        print(f"  - {src['document']} (page {src['page']}, score: {src['score']:.4f})")
    print("\n=== RÉPONSE DU LLM ===\n")
    print(result["response"])
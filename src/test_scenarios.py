"""
Teste les deux scénarios du Query Builder en simulant la décision du modèle ECG.
À lancer depuis la racine du projet : python test_scenarios.py
"""

import numpy as np
from unittest.mock import patch

import query_builder

dummy_ecg = np.random.randn(1000, 12).astype(np.float32)

CASES = [
    # (label, label_text, probabilité d'ischémie, confiance dans la classe prédite)
    (1, "Ischémie", 0.90, 0.90),
    (0, "Non-Ischémie", 0.10, 0.90),
]

for label, text, probability, confidence in CASES:
    fake_diagnosis = {
        "label": label,
        "label_text": text,
        "probability": probability,
        "confidence": confidence,
    }

    with patch.object(query_builder, "predict_ischemia", return_value=fake_diagnosis):
        result = query_builder.build_prompt(dummy_ecg)

    print("=" * 80)
    print("CAS :", text)
    print("QUESTION DE RECHERCHE :", result["search_query"])
    print("SOURCES :")
    for s in result["sources"]:
        print(f"  - {s['document']} (page {s['page']}, score {s['score']:.4f})")
    print("\nPROMPT :\n")
    print(result["prompt"])
    print("\nRÉPONSE :\n")
    print(result["response"])
    print()
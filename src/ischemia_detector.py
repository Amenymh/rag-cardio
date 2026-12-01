"""
Module de détection d'ischémie à partir d'un signal ECG.
Réutilise le modèle HuBERT-ECG (fine-tuné) + PCA + SVM entraînés
dans le notebook Colab PFA_ECG.ipynb.

Correction apportée :
- "probability" reste la probabilité d'ischémie (colonne 1 de predict_proba).
- "confidence" est ajouté : confiance dans la classe réellement prédite.
  (Pour un ECG classé "Non-Ischémie", confidence = 1 - probabilité d'ischémie.)
"""

import numpy as np
import torch
import torch.nn as nn
import joblib
from transformers import AutoModel

MODELS_DIR = "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HuBERTECGClassifier(nn.Module):
    def __init__(self, base_model, num_classes=2):
        super().__init__()
        self.base = base_model
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768 * 12, num_classes)

    def forward(self, x):
        all_features = []
        for lead in range(12):
            lead_signal = x[:, :, lead]
            outputs = self.base(lead_signal)
            pooled = outputs.last_hidden_state.mean(dim=1)
            all_features.append(pooled)
        combined = torch.cat(all_features, dim=1)
        combined = self.dropout(combined)
        logits = self.classifier(combined)
        return logits, combined


def normalize_signal(signal):
    normalized = np.zeros_like(signal, dtype=np.float32)
    for lead in range(signal.shape[1]):
        s = signal[:, lead]
        mu, sigma = s.mean(), s.std() + 1e-8
        normalized[:, lead] = (s - mu) / sigma
    return normalized


_classifier = None
_svm_model = None
_scaler = None
_pca = None


def load_models():
    global _classifier, _svm_model, _scaler, _pca

    if _classifier is not None:
        return _classifier, _svm_model, _scaler, _pca

    print("Chargement de HuBERT-ECG + tête de classification...")
    base_model = AutoModel.from_pretrained(
        "Edoardo-BS/hubert-ecg-base", trust_remote_code=True
    )
    classifier = HuBERTECGClassifier(base_model).to(DEVICE)
    classifier.load_state_dict(
        torch.load(f"{MODELS_DIR}/best_model.pt", map_location=DEVICE)
    )
    classifier.eval()

    print("Chargement du SVM, PCA et scaler...")
    svm_model = joblib.load(f"{MODELS_DIR}/svm_model.pkl")
    scaler = joblib.load(f"{MODELS_DIR}/scaler.pkl")
    pca = joblib.load(f"{MODELS_DIR}/pca.pkl")

    _classifier, _svm_model, _scaler, _pca = classifier, svm_model, scaler, pca
    print("✅ Modèles chargés avec succès.\n")
    return classifier, svm_model, scaler, pca


def predict_ischemia(ecg_signal):
    classifier, svm_model, scaler, pca = load_models()

    if ecg_signal.shape != (1000, 12):
        raise ValueError(
            f"Le signal ECG doit avoir la forme (1000, 12), reçu : {ecg_signal.shape}"
        )

    signal_norm = normalize_signal(ecg_signal)

    with torch.no_grad():
        signal_tensor = torch.tensor(signal_norm, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        _, features = classifier(signal_tensor)
        features = features.cpu().numpy()

    features_pca = pca.transform(features)
    features_scaled = scaler.transform(features_pca)

    label = int(svm_model.predict(features_scaled)[0])

    # Probabilité d'ischémie (colonne de la classe 1)
    probability_ischemia = float(svm_model.predict_proba(features_scaled)[0, 1])

    # Confiance dans la classe réellement prédite
    confidence = probability_ischemia if label == 1 else 1.0 - probability_ischemia

    return {
        "label": label,
        "label_text": "Ischémie" if label == 1 else "Non-Ischémie",
        "probability": probability_ischemia,  # probabilité d'ischémie (inchangé)
        "confidence": confidence,             # confiance dans la classe prédite (nouveau)
    }


if __name__ == "__main__":
    print("Test avec un signal ECG aléatoire...\n")
    dummy_ecg = np.random.randn(1000, 12).astype(np.float32)

    result = predict_ischemia(dummy_ecg)

    print("--- Résultat de la prédiction ---")
    print(f"Label : {result['label']} ({result['label_text']})")
    print(f"Probabilité d'ischémie : {result['probability']:.4f}")
    print(f"Confiance dans la classe prédite : {result['confidence']:.4f}")
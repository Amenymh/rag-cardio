"""
Client pour l'appel au LLM via Groq (hébergement gratuit de Llama 3 / Mistral).
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # charge les variables depuis le fichier .env

_client = None

# Modèle utilisé — Llama 3 70B, un bon compromis qualité/vitesse sur Groq
MODEL_NAME = "llama-3.3-70b-versatile"


def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY introuvable. Vérifie que le fichier .env existe "
                "et contient GROQ_API_KEY=ta_cle"
            )
        _client = Groq(api_key=api_key)
    return _client


def generate_response(prompt, model=MODEL_NAME, temperature=0.2, max_tokens=1000):
    """
    Envoie le prompt au LLM et retourne sa réponse générée.
    temperature basse (0.2) pour un usage clinique : réponses plus factuelles, moins créatives.
    """
    client = get_client()

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    test_prompt = "In one sentence, what is myocardial ischemia?"
    print("Test d'appel au LLM (Groq)...\n")
    result = generate_response(test_prompt)
    print("Réponse :", result)
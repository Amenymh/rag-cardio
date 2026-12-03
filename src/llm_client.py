"""
Client pour l'appel au LLM via Groq (hébergement gratuit de Llama 3 / Mistral / GPT-OSS).
"""

import os
import sys
from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # charge les variables depuis le fichier .env

_client = None

# Modèle utilisé — GPT-OSS 120B (disponible gratuitement sur Groq)
MODEL_NAME = "openai/gpt-oss-120b"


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


def generate_response(prompt, model=MODEL_NAME, temperature=0.2, max_tokens=4000,
                      reasoning_effort="low"):
    """
    Envoie le prompt au LLM et retourne sa réponse générée.

    temperature basse (0.2) pour un usage clinique : réponses plus factuelles, moins créatives.

    max_tokens : GPT-OSS est un modèle "à raisonnement" : la limite inclut aussi les
    jetons de raisonnement interne, pas seulement la réponse visible. Avec 1000, la
    réponse était coupée en pleine phrase ; 4000 laisse de la place pour les deux.

    reasoning_effort : "low", "medium" ou "high". "low" réduit le raisonnement interne
    et laisse plus de jetons pour la réponse visible.
    """
    client = get_client()

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"reasoning_effort": reasoning_effort},
    )

    choice = response.choices[0]

    # Signale une réponse coupée par la limite de longueur
    if choice.finish_reason == "length":
        print(
            "\n[AVERTISSEMENT] Réponse tronquée : la limite de longueur "
            f"(max_tokens={max_tokens}) a été atteinte. Augmente max_tokens.\n",
            file=sys.stderr,
        )

    return choice.message.content or ""


if __name__ == "__main__":
    test_prompt = "In one sentence, what is myocardial ischemia?"
    print("Test d'appel au LLM (Groq)...\n")
    result = generate_response(test_prompt)
    print("Réponse :", result)
"""
Teste le pipeline complet sur de VRAIS électrocardiogrammes de la base PTB-XL.

Principe : on charge un vrai enregistrement, le modèle pose le diagnostic
(ischémie ou non), puis le pipeline génère la recommandation correspondante.
Rien n'est simulé : le diagnostic vient du modèle.

Utilisation, depuis la racine du projet (dossier rag-cardio) :
    python src\\test_ptbxl.py                    -> choisit automatiquement un cas
                                                   d'infarctus et un cas normal
    python src\\test_ptbxl.py --ecg_id 123 456   -> choisit vos propres enregistrements

Prérequis : pip install wfdb pandas
"""

import argparse
import ast
import os
import random

import numpy as np
import pandas as pd
import wfdb

import query_builder

DB_NAME = "ptb-xl"            # nom de la base sur PhysioNet (wfdb ajoute lui-même la version)
DATA_DIR = "data_ptbxl"       # dossier local (créé automatiquement)
OUTPUT_DIR = "resultats_ptbxl"  # les résultats y sont enregistrés

# Codes PTB-XL correspondant à un infarctus du myocarde (superclasse "MI").
# ATTENTION : adaptez cette liste à la définition de "ischémie" utilisée
# lors de l'entraînement dans votre notebook PFA_ECG.ipynb.
MI_CODES = {
    "AMI", "IMI", "ASMI", "ILMI", "ALMI", "INJAS", "LMI", "INJAL",
    "IPLMI", "IPMI", "PMI", "INJIN", "INJLA", "INJIL",
}


def load_metadata():
    """Charge le tableau des enregistrements (le télécharge si besoin)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path = os.path.join(DATA_DIR, "ptbxl_database.csv")
    if not os.path.exists(csv_path):
        print("Téléchargement de ptbxl_database.csv depuis PhysioNet...")
        wfdb.dl_files(DB_NAME, DATA_DIR, ["ptbxl_database.csv"])
    df = pd.read_csv(csv_path, index_col="ecg_id")
    df["codes"] = df["scp_codes"].apply(ast.literal_eval)
    return df


def pick_examples(df):
    """
    Choisit un enregistrement d'infarctus et un enregistrement normal,
    dans le pli 10 (le pli de test recommandé par PTB-XL), pour éviter
    de tester sur des données vues à l'entraînement.
    """
    test_df = df[df["strat_fold"] == 10]

    def has_mi(codes):
        return any(code in MI_CODES and value >= 100 for code, value in codes.items())

    def is_normal(codes):
        return codes.get("NORM", 0) >= 100 and not has_mi(codes)

    mi_ids = test_df[test_df["codes"].apply(has_mi)].index
    normal_ids = test_df[test_df["codes"].apply(is_normal)].index
    return [int(mi_ids[0]), int(normal_ids[0])]


def categorize(df):
    """Renvoie un dictionnaire catégorie -> identifiants du pli 10 (pli de test)."""
    test_df = df[df["strat_fold"] == 10]

    def has_mi(codes):
        return any(code in MI_CODES and value >= 100 for code, value in codes.items())

    def is_normal(codes):
        return codes.get("NORM", 0) >= 100 and not has_mi(codes)

    mi = [int(i) for i in test_df[test_df["codes"].apply(has_mi)].index]
    norm = [int(i) for i in test_df[test_df["codes"].apply(is_normal)].index]
    used = set(mi) | set(norm)
    other = [int(i) for i in test_df.index if int(i) not in used]
    return {"mi": mi, "norm": norm, "other": other}


def load_signal(df, ecg_id):
    """Charge le signal à 100 Hz (1000 points x 12 dérivations)."""
    relative_path = df.loc[ecg_id, "filename_lr"]  # version à 100 Hz
    for extension in (".hea", ".dat"):
        local_file = os.path.join(DATA_DIR, relative_path + extension)
        if not os.path.exists(local_file):
            wfdb.dl_files(DB_NAME, DATA_DIR, [relative_path + extension])
    record = wfdb.rdrecord(os.path.join(DATA_DIR, relative_path))
    signal = record.p_signal.astype(np.float32)
    if signal.shape != (1000, 12):
        raise ValueError(f"Forme inattendue du signal : {signal.shape}")
    return signal


def run_case(df, ecg_id):
    codes = df.loc[ecg_id, "codes"]
    signal = load_signal(df, ecg_id)

    print("=" * 80)
    print(f"ENREGISTREMENT PTB-XL n° {ecg_id} | forme du signal : {signal.shape}")
    print(f"Diagnostics enregistrés dans PTB-XL : {codes}")

    result = query_builder.build_prompt(signal)
    diagnosis = result["diagnosis"]

    print("\n--- DIAGNOSTIC DU MODÈLE ---")
    print(f"Label : {diagnosis['label']} ({diagnosis['label_text']})")
    print(f"Probabilité d'ischémie : {diagnosis['probability']:.4f}")
    print(f"Confiance dans la classe prédite : {diagnosis['confidence']:.4f}")

    print("\n--- QUESTION DE RECHERCHE ---")
    print(result["search_query"])

    print("\n--- SOURCES UTILISÉES ---")
    for src in result["sources"]:
        print(f"  - {src['document']} (page {src['page']}, score {src['score']:.4f})")

    print("\n--- PROMPT ENVOYÉ AU MODÈLE DE LANGAGE ---\n")
    print(result["prompt"])

    print("\n--- RÉPONSE GÉNÉRÉE ---\n")
    print(result["response"])
    print()

    # Sauvegarde pour pouvoir réutiliser le résultat (rapport, entretien)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, f"ecg_{ecg_id}.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Enregistrement PTB-XL n° {ecg_id}\n")
        f.write(f"Diagnostics enregistrés : {codes}\n\n")
        f.write(f"Diagnostic du modèle : {diagnosis['label_text']} "
                f"(probabilité d'ischémie {diagnosis['probability']:.4f}, "
                f"confiance {diagnosis['confidence']:.4f})\n\n")
        f.write(f"Question de recherche : {result['search_query']}\n\n")
        f.write("Sources :\n")
        for src in result["sources"]:
            f.write(f"  - {src['document']} (page {src['page']}, score {src['score']:.4f})\n")
        f.write("\nPrompt envoyé au modèle de langage :\n")
        f.write(result["prompt"])
        f.write("\n\nRéponse :\n")
        f.write(result["response"])
    print(f"Résultat enregistré dans : {output_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Test du pipeline sur PTB-XL")
    parser.add_argument("--ecg_id", type=int, nargs="*",
                        help="identifiants PTB-XL à tester (sinon : 1 infarctus + 1 normal)")
    parser.add_argument("--list", choices=["mi", "norm", "other"],
                        help="affiche des identifiants d'exemple (pli 10) pour cette catégorie, "
                             "sans lancer le pipeline : mi = infarctus, norm = normal, other = autres")
    parser.add_argument("--random", choices=["mi", "norm", "other"],
                        help="teste un enregistrement tiré au hasard dans cette catégorie (pli 10)")
    parser.add_argument("--seed", type=int, default=None,
                        help="graine du tirage aléatoire (pour retrouver le même enregistrement)")
    args = parser.parse_args()

    df = load_metadata()

    if args.list:
        ids = categorize(df)[args.list]
        print(f"{len(ids)} enregistrements dans la catégorie '{args.list}' (pli 10). Exemples :")
        for ecg_id in ids[:15]:
            print(f"  {ecg_id} : {df.loc[ecg_id, 'codes']}")
        return

    if args.random:
        rng = random.Random(args.seed)
        ids = [rng.choice(categorize(df)[args.random])]
    else:
        ids = args.ecg_id if args.ecg_id else pick_examples(df)

    for ecg_id in ids:
        if ecg_id not in df.index:
            print(f"Identifiant {ecg_id} introuvable dans PTB-XL, ignoré.")
            continue
        run_case(df, ecg_id)


if __name__ == "__main__":
    main()
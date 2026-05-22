#!/usr/bin/env python3
"""
Script de téléchargement automatique du dataset Chest X-Ray Pneumonia.
Nécessite l'API Kaggle configurée (~/.kaggle/kaggle.json).
"""

import os
import subprocess
import zipfile
import shutil


def download_dataset():
    """Télécharge et extrait le dataset depuis Kaggle."""
    print("\n" + "="*60)
    print("📥 TÉLÉCHARGEMENT DU DATASET CHEST X-RAY")
    print("="*60 + "\n")

    dataset_name = "paultimothymooney/chest-xray-pneumonia"
    output_dir = "data"
    zip_file = "chest-xray-pneumonia.zip"

    # Vérifier si Kaggle est installé
    try:
        subprocess.run(["kaggle", "--version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Kaggle API non installée. Installation...")
        subprocess.run(["pip", "install", "kaggle"], check=True)

    # Vérifier les credentials Kaggle
    kaggle_dir = os.path.expanduser("~/.kaggle")
    if not os.path.exists(os.path.join(kaggle_dir, "kaggle.json")):
        print("\n⚠️  Fichier kaggle.json non trouvé !")
        print("   1. Créez un compte sur https://www.kaggle.com")
        print("   2. Allez dans Account → API → Create New Token")
        print("   3. Placez kaggle.json dans ~/.kaggle/")
        return False

    # Téléchargement
    print(f"📥 Téléchargement de {dataset_name}...")
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_name],
            check=True
        )
        print("✅ Téléchargement terminé !")
    except subprocess.CalledProcessError as e:
        print(f"❌ Erreur de téléchargement: {e}")
        return False

    # Extraction
    print(f"\n📦 Extraction de {zip_file}...")
    if os.path.exists(zip_file):
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        print("✅ Extraction terminée !")

        # Nettoyage
        os.remove(zip_file)
        print(f"🗑️  Fichier zip supprimé")

        # Vérification
        expected_dirs = [
            "data/chest_xray/train",
            "data/chest_xray/val",
            "data/chest_xray/test"
        ]

        print("\n📁 Vérification de la structure...")
        all_present = True
        for dir_path in expected_dirs:
            if os.path.exists(dir_path):
                n_files = sum([len(files) for _, _, files in os.walk(dir_path)])
                print(f"   ✓ {dir_path} ({n_files} fichiers)")
            else:
                print(f"   ✗ {dir_path} manquant !")
                all_present = False

        if all_present:
            print("\n🎉 Dataset prêt à l'emploi !")
            return True
        else:
            print("\n⚠️  Structure incomplète. Vérifiez manuellement.")
            return False
    else:
        print(f"❌ Fichier {zip_file} non trouvé après téléchargement")
        return False


if __name__ == '__main__':
    download_dataset()

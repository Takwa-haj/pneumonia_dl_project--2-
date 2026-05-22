#!/usr/bin/env python3
"""
Script de vérification de la structure du projet.
Vérifie que tous les fichiers requis sont présents.
"""

import os
import sys

REQUIRED_FILES = [
    'README.md',
    'requirements.txt',
    'setup.py',
    '.gitignore',
    'config.yaml',
    'Dockerfile',
    'src/data_loader.py',
    'src/models.py',
    'src/train.py',
    'src/evaluate.py',
    'src/gradcam.py',
    'src/utils.py',
    'src/predict.py',
    'src/finetune.py',
    'app/app.py',
    'app/requirements.txt',
    'app/DEPLOYMENT_GUIDE.md',
    'notebooks/final/PneumoCheck_Final.ipynb',
    'notebooks/drafts/01_eda.ipynb',
    'notebooks/drafts/02_cnn_baseline.ipynb',
    'notebooks/drafts/03_resnet50.ipynb',
    'notebooks/drafts/04_data_augmentation.ipynb',
    'notebooks/drafts/05_regularization.ipynb',
    'notebooks/drafts/06_attention_mechanism.ipynb',
    'notebooks/drafts/07_ensemble.ipynb',
    'presentation/PneumoCheck_Presentation.md',
    'tests/test_data_loader.py',
    'tests/test_models.py',
]

OPTIONAL_FILES = [
    'LICENSE',
    'CHANGELOG.md',
    'CONTRIBUTING.md',
]


def check_project():
    """Vérifie la structure du projet."""
    print("\n" + "="*60)
    print("🔍 VÉRIFICATION DU PROJET PNEUMOCHECK")
    print("="*60 + "\n")

    missing = []
    present = []

    for filepath in REQUIRED_FILES:
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            present.append((filepath, size))
        else:
            missing.append(filepath)

    # Affichage des fichiers présents
    if present:
        print(f"✅ Fichiers présents ({len(present)}/{len(REQUIRED_FILES)}):")
        for filepath, size in present:
            size_str = f"{size/1024:.1f} KB" if size > 1024 else f"{size} B"
            print(f"   ✓ {filepath} ({size_str})")

    # Affichage des fichiers manquants
    if missing:
        print(f"\n❌ Fichiers manquants ({len(missing)}):")
        for filepath in missing:
            print(f"   ✗ {filepath}")

    # Fichiers optionnels
    print("\n📎 Fichiers optionnels:")
    for filepath in OPTIONAL_FILES:
        status = "✓" if os.path.exists(filepath) else "✗"
        print(f"   {status} {filepath}")

    # Résumé
    print("\n" + "="*60)
    total = len(REQUIRED_FILES)
    found = len(present)
    percentage = (found / total) * 100

    if missing:
        print(f"⚠️  {found}/{total} fichiers présents ({percentage:.1f}%)")
        print("   Certains fichiers requis sont manquants !")
        return 1
    else:
        print(f"🎉 {found}/{total} fichiers présents (100%)")
        print("   Projet complet et prêt pour la soutenance !")
        return 0


if __name__ == '__main__':
    sys.exit(check_project())

#!/usr/bin/env python3
"""
Script d'installation automatique du projet PneumoCheck.
"""

import os
import sys
import subprocess


def run_command(cmd, description):
    """Exécute une commande et affiche le résultat."""
    print(f"\n{'='*60}")
    print(f"⏳ {description}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Échec: {description}")
        return False
    print(f"✅ Succès: {description}")
    return True


def main():
    print("\n" + "="*60)
    print("🫁 PneumoCheck — Installation Automatique")
    print("="*60)

    steps = [
        ("python -m pip install --upgrade pip", "Mise à jour de pip"),
        ("pip install -r requirements.txt", "Installation des dépendances"),
        ("python verify_project.py", "Vérification de la structure"),
    ]

    for cmd, desc in steps:
        if not run_command(cmd, desc):
            print("\n❌ Installation interrompue.")
            sys.exit(1)

    print("\n" + "="*60)
    print("🎉 Installation terminée avec succès !")
    print("="*60)
    print("\nProchaines étapes:")
    print("   1. python download_data.py     # Télécharger les données")
    print("   2. python src/train.py --model resnet50  # Entraîner")
    print("   3. python run_app.py          # Lancer l'application")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Script de lancement facile de l'application PneumoCheck.
Vérifie les prérequis avant de lancer Streamlit.
"""

import os
import sys
import subprocess


def check_model():
    """Vérifie si un modèle est disponible."""
    model_paths = [
        'models/resnet50_final.h5',
        'models/resnet50_best.h5',
        'models/cnn_baseline_final.h5',
        'models/quick_model.h5'
    ]
    for path in model_paths:
        if os.path.exists(path):
            print(f"✅ Modèle trouvé: {path}")
            return True
    print("❌ Aucun modèle trouvé dans models/")
    print("   Veuillez d'abord entraîner un modèle:")
    print("   python src/train.py --model resnet50")
    return False


def check_dependencies():
    """Vérifie si les dépendances sont installées."""
    try:
        import streamlit
        import tensorflow
        import plotly
        print("✅ Dépendances OK")
        return True
    except ImportError as e:
        print(f"❌ Dépendance manquante: {e}")
        print("   Exécutez: pip install -r requirements.txt")
        return False


def main():
    print("\n" + "="*60)
    print("🫁 PneumoCheck — Lancement de l'application")
    print("="*60 + "\n")

    # Vérifications
    deps_ok = check_dependencies()
    model_ok = check_model()

    if not deps_ok:
        print("\n⚠️  Veuillez installer les dépendances d'abord.")
        sys.exit(1)

    if not model_ok:
        print("\n⚠️  Voulez-vous lancer l'app sans modèle ? (mode démo)")
        response = input("Continuer quand même ? [y/N]: ")
        if response.lower() != 'y':
            sys.exit(0)

    print("\n🚀 Lancement de Streamlit...")
    print("   Ouvrez votre navigateur sur: http://localhost:8501\n")

    # Lancer Streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "app/app.py",
        "--server.port=8501",
        "--server.address=0.0.0.0"
    ])


if __name__ == '__main__':
    main()

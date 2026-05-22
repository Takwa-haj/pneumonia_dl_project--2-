"""
Script d'évaluation des modèles.
PneumoCheck — Projet Deep Learning
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc, precision_recall_curve)
from sklearn.preprocessing import label_binarize
import tensorflow as tf

from data_loader import create_data_generators

CLASS_NAMES = ['NORMAL', 'BACTERIA', 'VIRUS']


def evaluate_model(model_path, data_path='data/chest_xray/'):
    """
    Évalue un modèle sur le jeu de test.

    Args:
        model_path: Chemin vers le modèle sauvegardé (.h5)
        data_path: Chemin vers les données
    """
    print(f"\n{'='*60}")
    print(f"📊 Évaluation du modèle: {model_path}")
    print(f"{'='*60}")

    # Chargement
    model = tf.keras.models.load_model(model_path)
    _, _, test_gen = create_data_generators(data_path)

    # Prédictions
    y_pred_proba = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_gen.classes

    # Rapport de classification
    print("\n📋 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Matrice de Confusion')
    plt.ylabel('Vraie Classe')
    plt.xlabel('Classe Prédite')
    plt.tight_layout()
    plt.savefig('assets/confusion_matrix.png', dpi=300)
    plt.show()

    # Courbes ROC
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    plt.figure(figsize=(8, 6))
    colors = ['#2ecc71', '#e74c3c', '#3498db']

    for i, (cls, color) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                label=f'{cls} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    plt.xlabel('Taux de Faux Positifs')
    plt.ylabel('Taux de Vrais Positifs')
    plt.title('Courbes ROC')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('assets/roc_curves.png', dpi=300)
    plt.show()

    print("\n✅ Évaluation terminée. Graphiques sauvegardés dans assets/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Évaluation PneumoCheck')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Chemin vers le modèle .h5')
    parser.add_argument('--data_path', type=str, default='data/chest_xray/',
                       help='Chemin des données')

    args = parser.parse_args()
    evaluate_model(args.model_path, args.data_path)

"""
Utilitaires divers.
PneumoCheck — Projet Deep Learning
"""

import os
import numpy as np
import matplotlib.pyplot as plt


def plot_training_history(history, save_path=None):
    """
    Visualise les courbes d'apprentissage.

    Args:
        history: Objet History retourné par model.fit()
        save_path: Chemin pour sauvegarder la figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history.history['loss'], label='Train', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[0].set_title('Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[1].set_title('Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_directory_structure():
    """Crée la structure de dossiers du projet."""
    dirs = [
        'data/train/NORMAL', 'data/train/BACTERIA', 'data/train/VIRUS',
        'data/val/NORMAL', 'data/val/BACTERIA', 'data/val/VIRUS',
        'data/test/NORMAL', 'data/test/BACTERIA', 'data/test/VIRUS',
        'models', 'assets', 'notebooks/drafts', 'notebooks/final', 'src', 'app'
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✅ Structure de dossiers créée.")


if __name__ == '__main__':
    create_directory_structure()

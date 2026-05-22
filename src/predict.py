"""
Script de prédiction rapide sur une image unique.
Usage: python predict.py --image path/to/image.jpg --model models/resnet50_final.h5
PneumoCheck — Projet Deep Learning
"""

import argparse
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
import matplotlib.pyplot as plt
import os

# Classes
CLASS_NAMES = ['NORMAL', 'BACTÉRIEN', 'VIRAL']
CLASS_COLORS = {'NORMAL': '#2ecc71', 'BACTÉRIEN': '#e74c3c', 'VIRAL': '#3498db'}


def load_and_preprocess_image(image_path, target_size=(224, 224)):
    """Charge et prétraite une image pour la prédiction."""
    img = Image.open(image_path).convert('RGB')
    img_resized = img.resize(target_size)
    img_array = np.array(img_resized) / 255.0
    img_preprocessed = preprocess_input(np.expand_dims(img_array, axis=0))
    return img, img_preprocessed


def predict_image(model, image_path):
    """Effectue la prédiction sur une image."""
    original_img, img_preprocessed = load_and_preprocess_image(image_path)

    # Prédiction
    predictions = model.predict(img_preprocessed, verbose=0)
    pred_class_idx = np.argmax(predictions[0])
    pred_class = CLASS_NAMES[pred_class_idx]
    confidence = float(predictions[0][pred_class_idx])

    # Résultats détaillés
    results = {
        'class': pred_class,
        'confidence': confidence,
        'probabilities': {cls: float(prob) for cls, prob in zip(CLASS_NAMES, predictions[0])},
        'image': original_img
    }

    return results


def display_prediction(results, save_path=None):
    """Affiche le résultat de la prédiction."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Image originale
    ax1.imshow(results['image'])
    ax1.set_title('Radiographie Téléchargée', fontsize=14, fontweight='bold')
    ax1.axis('off')

    # Graphique des probabilités
    classes = list(results['probabilities'].keys())
    probs = [results['probabilities'][c] * 100 for c in classes]
    colors = [CLASS_COLORS[c] for c in classes]

    bars = ax2.bar(classes, probs, color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_title('Probabilités de Prédiction', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Probabilité (%)')
    ax2.set_ylim([0, 105])
    ax2.grid(True, alpha=0.3, axis='y')

    # Ajouter les valeurs sur les barres
    for bar, prob in zip(bars, probs):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, height + 1.0,
                f'{prob:.1f}%', ha='center', va='bottom', fontweight='bold')

    # Annotation du résultat
    result_text = f"Résultat: {results['class']}\nConfiance: {results['confidence']*100:.1f}%"
    ax2.text(0.95, 0.95, result_text, transform=ax2.transAxes,
            fontsize=12, fontweight='bold',
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor=CLASS_COLORS[results['class']], alpha=0.3))

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Résultat sauvegardé: {save_path}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Prédiction PneumoCheck')
    parser.add_argument('--image', type=str, required=True,
                       help='Chemin vers l\'image à analyser')
    parser.add_argument('--model', type=str, default='models/resnet50_final.h5',
                       help='Chemin vers le modèle')
    parser.add_argument('--output', type=str, default=None,
                       help='Chemin pour sauvegarder le résultat')

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"🫁 PneumoCheck — Prédiction")
    print(f"{'='*60}")

    # Vérifications
    if not os.path.exists(args.image):
        print(f"❌ Erreur: Image non trouvée: {args.image}")
        return

    if not os.path.exists(args.model):
        print(f"❌ Erreur: Modèle non trouvé: {args.model}")
        print("   Veuillez d'abord entraîner le modèle avec: python src/train.py")
        return

    # Chargement
    print(f"\n📤 Image: {args.image}")
    print(f"🧠 Modèle: {args.model}")

    model = tf.keras.models.load_model(args.model)

    # Prédiction
    print("\n⏳ Analyse en cours...")
    results = predict_image(model, args.image)

    # Affichage
    print(f"\n{'='*60}")
    print(f"📋 RÉSULTAT")
    print(f"{'='*60}")
    print(f"   Classe prédite: {results['class']}")
    print(f"   Confiance: {results['confidence']*100:.1f}%")
    print(f"\n   Probabilités détaillées:")
    for cls, prob in results['probabilities'].items():
        print(f"      {cls}: {prob*100:.1f}%")
    print(f"{'='*60}")

    # Visualisation
    display_prediction(results, save_path=args.output)


if __name__ == '__main__':
    main()

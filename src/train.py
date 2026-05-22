"""
Script d'entraînement des modèles.
PneumoCheck — Projet Deep Learning
"""

import os
import argparse
import tensorflow as tf
from tensorflow.keras import optimizers, callbacks

from data_loader import create_data_generators, compute_class_weights
from models import build_cnn_baseline, build_resnet50


def get_callbacks(model_name):
    """Retourne les callbacks pour l'entraînement."""
    return [
        callbacks.ModelCheckpoint(
            f'models/{model_name}_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]


def train_model(model_name='resnet50', data_path='data/chest_xray/', 
                epochs=50, batch_size=32, learning_rate=1e-4):
    """
    Entraîne un modèle.

    Args:
        model_name: 'cnn_baseline' ou 'resnet50'
        data_path: Chemin vers les données
        epochs: Nombre d'époques
        batch_size: Taille du batch
        learning_rate: Taux d'apprentissage initial
    """
    print(f"\n{'='*60}")
    print(f"🚀 Entraînement du modèle: {model_name}")
    print(f"{'='*60}")

    # Chargement des données
    train_gen, val_gen, test_gen = create_data_generators(data_path, batch_size)
    class_weights = compute_class_weights(train_gen)

    print(f"\n📊 Données chargées:")
    print(f"   Train: {train_gen.samples}")
    print(f"   Val: {val_gen.samples}")
    print(f"   Test: {test_gen.samples}")
    print(f"   Classes: {train_gen.class_indices}")

    # Construction du modèle
    if model_name == 'cnn_baseline':
        model = build_cnn_baseline()
    elif model_name == 'resnet50':
        model, base_model = build_resnet50()
    else:
        raise ValueError(f"Modèle '{model_name}' non supporté.")

    # Compilation
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'Precision', 'Recall']
    )

    print(f"\n📐 Architecture:")
    model.summary()

    # Entraînement
    print(f"\n⏳ Début de l'entraînement...")
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=get_callbacks(model_name),
        class_weight=class_weights,
        verbose=1
    )

    # Sauvegarde finale
    model.save(f'models/{model_name}_final.h5')
    print(f"\n✅ Modèle sauvegardé: models/{model_name}_final.h5")

    return model, history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Entraînement PneumoCheck')
    parser.add_argument('--model', type=str, default='resnet50',
                       choices=['cnn_baseline', 'resnet50'],
                       help='Modèle à entraîner')
    parser.add_argument('--data_path', type=str, default='data/chest_xray/',
                       help='Chemin des données')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Nombre d\'époques')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Taille du batch')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')

    args = parser.parse_args()

    train_model(
        model_name=args.model,
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )

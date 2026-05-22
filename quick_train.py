#!/usr/bin/env python3
"""
Script d'entraînement rapide pour tests et démonstrations.
Entraîne un modèle léger en quelques minutes.
"""

import os
import sys
sys.path.insert(0, 'src')

import tensorflow as tf
from tensorflow.keras import optimizers, callbacks
from data_loader import create_data_generators
from models import build_cnn_baseline


def quick_train(data_path='data/chest_xray/', epochs=10, batch_size=16):
    """Entraînement rapide pour démonstration."""
    print("\n" + "="*60)
    print("⚡ QUICK TRAIN — Entraînement rapide")
    print("="*60 + "\n")

    # Données
    train_gen, val_gen, test_gen = create_data_generators(data_path, batch_size=batch_size)

    # Modèle léger
    model = build_cnn_baseline()
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print(f"📊 Données: {train_gen.samples} train, {val_gen.samples} val")
    print(f"🔧 Modèle: CNN Baseline ({model.count_params():,} params)")
    print(f"⏱️  Epochs: {epochs}, Batch: {batch_size}\n")

    # Callbacks légers
    cb = [
        callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
    ]

    # Entraînement
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=cb,
        verbose=1
    )

    # Évaluation rapide
    print("\n📊 Évaluation sur le test set:")
    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"   Loss: {loss:.4f}")
    print(f"   Accuracy: {acc:.4f}")

    # Sauvegarde
    model.save('models/quick_model.h5')
    print("\n✅ Modèle sauvegardé: models/quick_model.h5")

    return model, history


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--data_path', type=str, default='data/chest_xray/')
    args = parser.parse_args()

    quick_train(args.data_path, args.epochs, args.batch_size)

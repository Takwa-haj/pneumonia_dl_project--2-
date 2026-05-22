"""
Script de fine-tuning progressif de ResNet50.
PneumoCheck — Projet Deep Learning

Stratégie en 3 phases:
1. Phase 1: Backbone gelé, entraînement du classifier (20 epochs, LR=1e-4)
2. Phase 2: Débloquer conv5_block1, LR=1e-5 (15 epochs)
3. Phase 3: Débloquer conv4_block1, LR=5e-6 (10 epochs)
"""

import os
import argparse
import tensorflow as tf
from tensorflow.keras import optimizers, callbacks

from data_loader import create_data_generators, compute_class_weights
from models import build_resnet50


def get_callbacks(model_name, phase):
    """Callbacks adaptés à chaque phase."""
    return [
        callbacks.ModelCheckpoint(
            f'models/{model_name}_phase{phase}_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-8,
            verbose=1
        ),
        callbacks.TensorBoard(
            log_dir=f'logs/{model_name}_phase{phase}',
            histogram_freq=1
        )
    ]


def progressive_finetune(data_path='data/chest_xray/', epochs_phase1=20, 
                         epochs_phase2=15, epochs_phase3=10, batch_size=32):
    """
    Fine-tuning progressif en 3 phases.
    """
    print(f"\n{'='*70}")
    print(f"🔧 FINE-TUNING PROGRESSIF RESNET50")
    print(f"{'='*70}")

    # Chargement des données
    train_gen, val_gen, test_gen = create_data_generators(data_path, batch_size)
    class_weights = compute_class_weights(train_gen)

    # ============================================================
    # PHASE 1 : Classifier seul (backbone gelé)
    # ============================================================
    print(f"\n{'='*70}")
    print(f"PHASE 1 : Entraînement du classifier (backbone gelé)")
    print(f"{'='*70}")

    model, base_model = build_resnet50(fine_tune_at=None)
    base_model.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'Precision', 'Recall']
    )

    print(f"Trainable params: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])}")

    history1 = model.fit(
        train_gen,
        epochs=epochs_phase1,
        validation_data=val_gen,
        callbacks=get_callbacks('resnet50', 1),
        class_weight=class_weights,
        verbose=1
    )

    model.save('models/resnet50_phase1.h5')
    print(f"✅ Phase 1 terminée. Modèle sauvegardé.")

    # ============================================================
    # PHASE 2 : Fine-tuning conv5 (dernier bloc résiduel)
    # ============================================================
    print(f"\n{'='*70}")
    print(f"PHASE 2 : Fine-tuning conv5_block1+ (LR=1e-5)")
    print(f"{'='*70}")

    base_model.trainable = True
    for layer in base_model.layers:
        if layer.name == 'conv5_block1':
            break
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'Precision', 'Recall']
    )

    print(f"Trainable params: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])}")

    history2 = model.fit(
        train_gen,
        epochs=epochs_phase2,
        validation_data=val_gen,
        callbacks=get_callbacks('resnet50', 2),
        class_weight=class_weights,
        verbose=1
    )

    model.save('models/resnet50_phase2.h5')
    print(f"✅ Phase 2 terminée. Modèle sauvegardé.")

    # ============================================================
    # PHASE 3 : Fine-tuning conv4 (avant-dernier bloc)
    # ============================================================
    print(f"\n{'='*70}")
    print(f"PHASE 3 : Fine-tuning conv4_block1+ (LR=5e-6)")
    print(f"{'='*70}")

    for layer in base_model.layers:
        if layer.name == 'conv4_block1':
            break
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=5e-6),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'Precision', 'Recall']
    )

    print(f"Trainable params: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])}")

    history3 = model.fit(
        train_gen,
        epochs=epochs_phase3,
        validation_data=val_gen,
        callbacks=get_callbacks('resnet50', 3),
        class_weight=class_weights,
        verbose=1
    )

    model.save('models/resnet50_final_finetuned.h5')
    print(f"\n✅ Fine-tuning complet terminé !")
    print(f"   Modèle final: models/resnet50_final_finetuned.h5")

    return model, (history1, history2, history3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tuning progressif ResNet50')
    parser.add_argument('--data_path', type=str, default='data/chest_xray/')
    parser.add_argument('--epochs1', type=int, default=20)
    parser.add_argument('--epochs2', type=int, default=15)
    parser.add_argument('--epochs3', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)

    args = parser.parse_args()

    progressive_finetune(
        data_path=args.data_path,
        epochs_phase1=args.epochs1,
        epochs_phase2=args.epochs2,
        epochs_phase3=args.epochs3,
        batch_size=args.batch_size
    )

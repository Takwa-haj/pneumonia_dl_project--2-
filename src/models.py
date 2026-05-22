"""
Définition des architectures de modèles.
PneumoCheck — Projet Deep Learning
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import ResNet50, VGG16


def build_cnn_baseline(input_shape=(224, 224, 3), num_classes=3):
    """
    CNN simple construit from scratch.

    Architecture:
        Conv2D(32) -> BN -> Conv2D(32) -> BN -> MaxPool -> Dropout
        Conv2D(64) -> BN -> Conv2D(64) -> BN -> MaxPool -> Dropout
        Conv2D(128) -> BN -> Conv2D(128) -> BN -> MaxPool -> Dropout
        Conv2D(256) -> BN -> Conv2D(256) -> BN -> MaxPool -> Dropout
        GlobalAvgPool -> Dense(512) -> BN -> Dropout(0.5) -> Dense(num_classes)
    """
    model = models.Sequential([
        # Bloc 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Bloc 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Bloc 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Bloc 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Classifier
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


def build_resnet50(input_shape=(224, 224, 3), num_classes=3, fine_tune_at=None):
    """
    ResNet50 avec Transfer Learning.

    Phase 1: Backbone gelé, entraînement du classifier
    Phase 2: Fine-tuning des dernières couches convolutives

    Args:
        input_shape: Taille d'entrée
        num_classes: Nombre de classes
        fine_tune_at: Nom de la couche à partir de laquelle débloquer (None = tout gelé)
    """
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # Geler le backbone
    base_model.trainable = False

    # Fine-tuning progressif si spécifié
    if fine_tune_at:
        base_model.trainable = True
        for layer in base_model.layers:
            if layer.name == fine_tune_at:
                break
            layer.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model, base_model


def build_vgg16(input_shape=(224, 224, 3), num_classes=3):
    """VGG16 avec Transfer Learning."""
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


if __name__ == '__main__':
    # Test
    cnn = build_cnn_baseline()
    print("CNN Baseline:")
    cnn.summary()

    resnet, _ = build_resnet50()
    print("\nResNet50:")
    resnet.summary()

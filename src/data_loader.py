"""
Module de chargement et prétraitement des données.
PneumoCheck — Projet Deep Learning
"""

import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input

# Paramètres globaux
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ['NORMAL', 'BACTERIA', 'VIRUS']

def create_data_generators(data_path, batch_size=BATCH_SIZE, img_size=IMG_SIZE):
    """
    Crée les générateurs de données pour train/val/test.

    Args:
        data_path: Chemin racine des données (contient train/val/test)
        batch_size: Taille du batch
        img_size: Taille des images (hauteur, largeur)

    Returns:
        tuple: (train_generator, val_generator, test_generator)
    """
    train_dir = os.path.join(data_path, 'train')
    val_dir = os.path.join(data_path, 'val')
    test_dir = os.path.join(data_path, 'test')

    # Augmentation pour le training
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )

    # Pas d'augmentation pour val/test
    val_test_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=True,
        seed=42
    )

    val_gen = val_test_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    test_gen = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    return train_gen, val_gen, test_gen


def compute_class_weights(train_generator):
    """
    Calcule les poids des classes pour gérer le déséquilibre.

    Returns:
        dict: {class_index: weight}
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(train_generator.classes)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=train_generator.classes
    )

    return {i: w for i, w in enumerate(class_weights)}


if __name__ == '__main__':
    # Test
    train_gen, val_gen, test_gen = create_data_generators('data/chest_xray/')
    print(f"Train: {train_gen.samples}, Val: {val_gen.samples}, Test: {test_gen.samples}")

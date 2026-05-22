"""
Module Grad-CAM pour l'interprétabilité.
PneumoCheck — Projet Deep Learning
"""

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model


def make_gradcam_heatmap(img_array, model, last_conv_layer_name='conv5_block3_out', pred_index=None):
    """
    Génère une heatmap Grad-CAM.

    Args:
        img_array: Image prétraitée (batch_size, H, W, C)
        model: Modèle Keras entraîné
        last_conv_layer_name: Nom de la dernière couche convolutive
        pred_index: Index de la classe à visualiser (None = classe prédite)

    Returns:
        np.ndarray: Heatmap normalisée [0, 1]
    """
    grad_model = Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)

    return heatmap.numpy()


def apply_gradcam(img, heatmap, alpha=0.4):
    """
    Superpose la heatmap sur l'image originale.

    Args:
        img: Image originale (H, W, C) uint8
        heatmap: Heatmap Grad-CAM [0, 1]
        alpha: Coefficient de transparence

    Returns:
        np.ndarray: Image superposée
    """
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed = heatmap * alpha + img
    return np.clip(superimposed, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    print("Module Grad-CAM chargé. Utilisez make_gradcam_heatmap() et apply_gradcam().")

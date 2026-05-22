"""
Tests unitaires pour models.py
"""

import unittest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import build_cnn_baseline, build_resnet50
import tensorflow as tf


class TestModels(unittest.TestCase):

    def test_cnn_baseline_output_shape(self):
        """Vérifie la forme de sortie du CNN baseline."""
        model = build_cnn_baseline(input_shape=(224, 224, 3), num_classes=3)

        # Test avec un batch de 2 images
        test_input = tf.random.normal((2, 224, 224, 3))
        output = model(test_input)

        self.assertEqual(output.shape, (2, 3))
        self.assertTrue(tf.reduce_all(output >= 0) and tf.reduce_all(output <= 1))

    def test_resnet50_output_shape(self):
        """Vérifie la forme de sortie de ResNet50."""
        model, _ = build_resnet50(input_shape=(224, 224, 3), num_classes=3)

        test_input = tf.random.normal((2, 224, 224, 3))
        output = model(test_input)

        self.assertEqual(output.shape, (2, 3))

    def test_model_compilation(self):
        """Vérifie que le modèle peut être compilé."""
        model = build_cnn_baseline()
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        self.assertIsNotNone(model.optimizer)


if __name__ == '__main__':
    unittest.main()

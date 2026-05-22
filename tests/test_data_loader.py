"""
Tests unitaires pour data_loader.py
"""

import unittest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import compute_class_weights
import numpy as np


class TestDataLoader(unittest.TestCase):

    def test_compute_class_weights(self):
        """Test du calcul des poids de classes."""
        # Simuler des classes déséquilibrées
        classes = np.array([0, 0, 0, 1, 1, 2])

        # Mock generator
        class MockGenerator:
            def __init__(self, classes):
                self.classes = classes

        gen = MockGenerator(classes)
        weights = compute_class_weights(gen)

        # Vérifier que les poids sont positifs
        for w in weights.values():
            self.assertGreater(w, 0)

        # Vérifier que la classe minoritaire a le poids le plus élevé
        self.assertGreater(weights[2], weights[0])


if __name__ == '__main__':
    unittest.main()

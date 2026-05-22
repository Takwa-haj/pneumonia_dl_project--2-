#!/usr/bin/env python3
"""
Script de benchmark comparatif des modèles.
Mesure accuracy, temps d'inférence, et empreinte mémoire.
"""

import os
import time
import numpy as np
import tensorflow as tf
import psutil
import json
from datetime import datetime

from data_loader import create_data_generators


def measure_inference_time(model, test_generator, n_batches=10):
    """Mesure le temps d'inférence moyen."""
    times = []

    for i, (batch_x, _) in enumerate(test_generator):
        if i >= n_batches:
            break

        start = time.time()
        _ = model.predict(batch_x, verbose=0)
        end = time.time()

        times.append(end - start)

    return np.mean(times), np.std(times)


def get_model_size(model_path):
    """Retourne la taille du modèle en MB."""
    return os.path.getsize(model_path) / (1024 * 1024)


def benchmark_model(model_path, data_path='data/chest_xray/', name='Model'):
    """Benchmark complet d'un modèle."""
    print(f"\n{'='*60}")
    print(f"🔬 BENCHMARK: {name}")
    print(f"{'='*60}")

    # Chargement
    print("\n📥 Chargement du modèle...")
    model = tf.keras.models.load_model(model_path)

    # Taille
    size_mb = get_model_size(model_path)
    print(f"📦 Taille: {size_mb:.2f} MB")

    # Nombre de paramètres
    total_params = model.count_params()
    print(f"🔢 Paramètres: {total_params:,}")

    # Données
    _, _, test_gen = create_data_generators(data_path, batch_size=32)

    # Accuracy
    print("\n📊 Évaluation...")
    loss, accuracy, precision, recall = model.evaluate(test_gen, verbose=1)

    # Temps d'inférence
    print("\n⏱️  Mesure du temps d'inférence...")
    mean_time, std_time = measure_inference_time(model, test_gen)

    # Mémoire
    process = psutil.Process()
    mem_info = process.memory_info()
    memory_mb = mem_info.rss / (1024 * 1024)

    results = {
        'name': name,
        'size_mb': round(size_mb, 2),
        'total_params': total_params,
        'accuracy': round(accuracy, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1_score': round(2 * (precision * recall) / (precision + recall), 4),
        'inference_time_ms': round(mean_time * 1000, 2),
        'inference_std_ms': round(std_time * 1000, 2),
        'memory_mb': round(memory_mb, 2),
        'timestamp': datetime.now().isoformat()
    }

    # Affichage
    print(f"\n📋 RÉSULTATS:")
    print(f"   Accuracy: {results['accuracy']:.4f}")
    print(f"   F1-Score: {results['f1_score']:.4f}")
    print(f"   Temps d'inférence: {results['inference_time_ms']:.2f} ± {results['inference_std_ms']:.2f} ms")
    print(f"   Mémoire utilisée: {results['memory_mb']:.2f} MB")

    return results


def main():
    print("\n" + "="*60)
    print("🏆 BENCHMARK COMPARATIF DES MODÈLES")
    print("="*60)

    models_to_test = [
        ('models/cnn_baseline_final.h5', 'CNN Baseline'),
        ('models/resnet50_final.h5', 'ResNet50'),
    ]

    all_results = []

    for model_path, name in models_to_test:
        if os.path.exists(model_path):
            results = benchmark_model(model_path, name=name)
            all_results.append(results)
        else:
            print(f"\n⚠️  Modèle non trouvé: {model_path}")

    # Sauvegarde des résultats
    if all_results:
        output_file = 'benchmark_results.json'
        with open(output_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n✅ Résultats sauvegardés dans {output_file}")

        # Tableau comparatif
        print("\n" + "="*60)
        print("📊 TABLEAU COMPARATIF")
        print("="*60)
        print(f"{'Modèle':<20} {'Accuracy':<10} {'F1':<10} {'Inférence (ms)':<15} {'Taille (MB)':<12}")
        print("-"*70)
        for r in all_results:
            print(f"{r['name']:<20} {r['accuracy']:<10.4f} {r['f1_score']:<10.4f} "
                  f"{r['inference_time_ms']:<15.2f} {r['size_mb']:<12.2f}")


if __name__ == '__main__':
    main()

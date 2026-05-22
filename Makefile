# Makefile pour PneumoCheck
# Commandes rapides pour le projet

.PHONY: help install data train evaluate app test clean

help:
	@echo "PneumoCheck — Commandes disponibles:"
	@echo "  make install     — Installer les dépendances"
	@echo "  make data        — Télécharger les données"
	@echo "  make quick-train — Entraînement rapide (démo)"
	@echo "  make train       — Entraînement complet ResNet50"
	@echo "  make finetune    — Fine-tuning progressif"
	@echo "  make evaluate    — Évaluer le modèle"
	@echo "  make predict     — Prédire sur une image"
	@echo "  make app         — Lancer l'application Streamlit"
	@echo "  make test        — Exécuter les tests"
	@echo "  make benchmark   — Benchmark des modèles"
	@echo "  make verify      — Vérifier la structure"
	@echo "  make clean       — Nettoyer les fichiers temporaires"

install:
	pip install -r requirements.txt

data:
	python download_data.py

quick-train:
	python quick_train.py --epochs 10

train:
	python src/train.py --model resnet50 --epochs 50

finetune:
	python src/finetune.py --epochs1 20 --epochs2 15 --epochs3 10

evaluate:
	python src/evaluate.py --model_path models/resnet50_final.h5

predict:
	@echo "Usage: make predict IMG=path/to/image.jpg"
	python src/predict.py --image $(IMG) --model models/resnet50_final.h5

app:
	streamlit run app/app.py

test:
	python -m unittest discover tests/

benchmark:
	python benchmark.py

verify:
	python verify_project.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
	find . -type d -name "logs" -exec rm -rf {} +
	rm -f benchmark_results.json

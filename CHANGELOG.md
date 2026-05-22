# Changelog

Tous les changements notables de ce projet seront documentés dans ce fichier.

## [1.0.0] - 2025-05-22

### ✨ Ajouté
- Pipeline complet de prétraitement des radiographies thoraciques
- CNN Baseline from scratch (4 blocs convolutifs)
- ResNet50 avec Transfer Learning et Fine-tuning progressif (3 phases)
- Augmentation de données avancée (rotation, zoom, brightness, flip)
- Grad-CAM pour l'interprétabilité des prédictions
- Application Streamlit interactive avec déploiement
- Tests unitaires pour data_loader et models
- Configuration centralisée via YAML
- Support Docker pour le déploiement
- 7 notebooks d'expérimentation (drafts)
- Notebook final complet et documenté
- Présentation de soutenance structurée

### 📊 Performances
- CNN Baseline : 87.3% accuracy
- ResNet50 Frozen : 84.8% accuracy
- ResNet50 Fine-Tuned : 95.2% accuracy

### 🚀 Déploiement
- Streamlit Cloud : [pneumocheck.streamlit.app](https://pneumocheck.streamlit.app)
- Docker support
- Guide de déploiement complet

### 📝 Documentation
- README professionnel avec badges
- Guide d'installation détaillé
- Guide de déploiement multi-plateforme
- Docstrings complètes pour tous les modules

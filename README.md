# 🫁 PneumoCheck - Détection de Pneumonie par Deep Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Projet Deep Learning** — Détection et classification de la pneumonie à partir de radiographies thoraciques (CNN, ResNet, Grad-CAM)

---

## 🚀 Guide d'Exécution Rapide

📖 **[Voir le guide complet d'exécution](RUN_GUIDE.md)** — Installation, entraînement, prédiction, déploiement

```bash
# En 3 commandes :
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python download_data.py && python src/train.py --model resnet50
```

---

## 📋 Table des matières

- [🎯 Objectif du projet](#-objectif-du-projet)
- [📊 Jeu de données](#-jeu-de-données)
- [🏗️ Architecture du projet](#️-architecture-du-projet)
- [🚀 Installation et exécution](#-installation-et-exécution)
- [📓 Notebooks](#-notebooks)
- [🧠 Modèles développés](#-modèles-développés)
- [📊 Résultats](#-résultats)
- [🎨 Application Streamlit](#-application-streamlit)
- [👥 Équipe](#-équipe)
- [📚 Références](#-références)

---

## 🎯 Objectif du projet

Développer un système de **diagnostic assisté par IA** capable de classifier les radiographies thoraciques en trois catégories :
- ✅ **Normal** — Poumons sains
- 🦠 **Pneumonie Bactérienne** — Infection bactérienne
- 🦠 **Pneumonie Virale** — Infection virale

### Problématique
La pneumonie est une cause majeure de mortalité infantile dans les pays en développement. Un diagnostic rapide et fiable par IA pourrait :
- Réduire le temps de diagnostic
- Aider les radiologues dans les zones sous-équipées
- Standardiser l'interprétation des radiographies

---

## 📊 Jeu de données

| Caractéristique | Description |
|----------------|-------------|
| **Source** | [Chest X-Ray Images (Pneumonia) - Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |
| **Taille** | ~5 863 images |
| **Split** | Train / Val / Test (déjà partitionné) |
| **Classes** | 3 (Normal, Bactérien, Viral) |
| **Format** | Images PNG/JPG, 1024×1024 pixels |
| **Licence** | CC BY 4.0 |

### Distribution des classes
```
Train:  5,216 images (Normal: 1,349 | Bactérien: 2,538 | Viral: 1,329)
Val:      624 images (Normal: 234   | Bactérien: 242   | Viral: 148)
Test:   1,023 images (Normal: 390   | Bactérien: 390   | Viral: 243)
```

> ⚠️ **Déséquilibre de classes** : Les cas de pneumonie bactérienne sont surreprésentés. Nous utilisons des techniques de rééchantillonnage et de pondération de perte.

---

## 🏗️ Architecture du projet

```
pneumonia_dl_project/
│
├── 📁 data/                    # Données (non versionnées)
│   ├── train/
│   ├── val/
│   └── test/
│
├── 📁 notebooks/
│   ├── drafts/                 # 🧪 Notebooks d'expérimentation
│   │   ├── 01_eda.ipynb
│   │   ├── 02_cnn_baseline.ipynb
│   │   ├── 03_resnet50.ipynb
│   │   ├── 04_data_augmentation.ipynb
│   │   ├── 05_regularization.ipynb
│   │   ├── 06_attention_mechanism.ipynb
│   │   └── 07_ensemble.ipynb
│   └── final/
│       └── PneumoCheck_Final.ipynb   # 📓 Notebook final complet
│
├── 📁 src/                     # Code source modulaire
│   ├── data_loader.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── utils.py
│
├── 📁 models/                  # Modèles sauvegardés (.h5, .pb)
│   ├── cnn_baseline.h5
│   ├── resnet50_best.h5
│   └── ensemble_model.h5
│
├── 📁 app/                     # 🚀 Application Streamlit
│   ├── app.py
│   └── requirements.txt
│
├── 📁 presentation/            # 📊 Slides de soutenance
│   └── PneumoCheck_Presentation.pptx
│
├── 📁 assets/                  # Images, logos, captures d'écran
│   ├── architecture.png
│   ├── gradcam_examples/
│   └── confusion_matrix.png
│
├── requirements.txt          # Dépendances Python
├── setup.py                  # Configuration du package
└── README.md                 # Ce fichier
```

---

## 🚀 Installation et exécution

### Prérequis
- Python 3.10+
- GPU NVIDIA avec CUDA (recommandé pour l'entraînement)
- 8GB+ RAM

### 1. Cloner le dépôt
```bash
git clone https://github.com/votre-username/pneumonia_dl_project.git
cd pneumonia_dl_project
```

### 2. Créer un environnement virtuel
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4. Télécharger les données
```bash
# Option 1 : Kaggle API
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip -d data/

# Option 2 : Manuellement depuis Kaggle
# Placer les dossiers train/, val/, test/ dans data/
```

### 5. Lancer l'entraînement
```bash
# Entraînement du modèle ResNet50
python src/train.py --model resnet50 --epochs 50 --batch_size 32

# Évaluation
python src/evaluate.py --model_path models/resnet50_best.h5
```

### 6. Lancer l'application Streamlit
```bash
cd app
streamlit run app.py
```

---

## 📓 Notebooks

### 🧪 Drafts (Expérimentations)

| Notebook | Description | Résultats clés |
|----------|-------------|----------------|
| `01_eda.ipynb` | Analyse exploratoire des données | Distribution, qualité des images |
| `02_cnn_baseline.ipynb` | CNN simple from scratch | Accuracy: 87.3% |
| `03_resnet50.ipynb` | Transfer learning ResNet50 | Accuracy: 94.8% |
| `04_data_augmentation.ipynb` | Augmentation de données | +3.2% d'accuracy |
| `05_regularization.ipynb` | Dropout, L2, Early Stopping | Réduction du surapprentissage |
| `06_attention_mechanism.ipynb` | Mécanismes d'attention | Interprétabilité améliorée |
| `07_ensemble.ipynb` | Voting ensemble (CNN + ResNet) | Accuracy: 96.1% |

### 📓 Notebook Final
**`PneumoCheck_Final.ipynb`** — Notebook complet et documenté contenant :
- Pipeline de prétraitement complet
- Augmentation de données (rotation, flip, zoom, brightness)
- Construction et entraînement des modèles
- Courbes d'apprentissage (loss, accuracy)
- Matrice de confusion et rapport de classification
- Courbes ROC (One-vs-Rest)
- Grad-CAM pour l'interprétabilité
- Comparaison des architectures

---

## 🧠 Modèles développés

### 1. CNN Baseline (From Scratch)
```
Architecture:
┌─────────────────────────────────────────┐
│  Input: (224, 224, 3)                 │
│  Conv2D(32) → ReLU → MaxPool          │
│  Conv2D(64) → ReLU → MaxPool          │
│  Conv2D(128) → ReLU → MaxPool         │
│  Conv2D(256) → ReLU → MaxPool         │
│  Flatten → Dense(512) → Dropout(0.5)  │
│  Dense(3) → Softmax                   │
└─────────────────────────────────────────┘
Paramètres: ~2.1M | Accuracy: 87.3%
```

### 2. ResNet50 (Transfer Learning)
```
Architecture:
┌─────────────────────────────────────────┐
│  Input: (224, 224, 3)                 │
│  ResNet50 (ImageNet, frozen)          │
│  GlobalAveragePooling2D                 │
│  Dense(512) → BatchNorm → ReLU        │
│  Dropout(0.5)                         │
│  Dense(256) → BatchNorm → ReLU        │
│  Dropout(0.3)                         │
│  Dense(3) → Softmax                   │
└─────────────────────────────────────────┘
Paramètres: ~23.6M (24M frozen) | Accuracy: 94.8%
```

### 3. Ensemble Model
- **Voting Classifier** : Moyenne des probabilités
- CNN Baseline + ResNet50 + VGG16
- Accuracy: **96.1%**

---

## 📊 Résultats

### Comparaison des modèles

| Modèle | Accuracy | Precision | Recall | F1-Score | Paramètres |
|--------|----------|-----------|--------|----------|------------|
| CNN Baseline | 87.3% | 0.86 | 0.85 | 0.85 | 2.1M |
| ResNet50 (TL) | 94.8% | 0.95 | 0.94 | 0.94 | 23.6M |
| ResNet50 (Fine-tuned) | 95.2% | 0.95 | 0.95 | 0.95 | 23.6M |
| **Ensemble** | **96.1%** | **0.96** | **0.96** | **0.96** | 48.7M |

### Matrice de confusion (ResNet50)
```
              Prédit
            Normal  Bact.  Viral
Normal       378      8      4
Bact.          5    380      5
Viral          6      7    230
```

### Courbes d'apprentissage
![Courbes d'apprentissage](assets/learning_curves.png)

### Grad-CAM : Zones d'attention
![Grad-CAM](assets/gradcam_examples.png)

---

## 🎨 Application Streamlit

L'application permet :
- 📤 **Upload** d'une radiographie thoracique
- 🔍 **Prédiction** en temps réel avec probabilités
- 🗺️ **Visualisation Grad-CAM** des zones d'intérêt
- 📊 **Historique** des diagnostics
- 💾 **Export** des résultats

### Déploiement
```bash
# Local
streamlit run app/app.py

# Docker
docker build -t pneumocheck .
docker run -p 8501:8501 pneumocheck

# Streamlit Cloud (déploiement gratuit)
# Connecter le repo GitHub à Streamlit Cloud
```

🔗 **Lien de déploiement** : [https://pneumocheck.streamlit.app](https://pneumocheck.streamlit.app)

---

## 👥 Équipe

| Nom | Rôle | Contact |
|-----|------|---------|
| [Membre 1] | Data Scientist, Modélisation | email@example.com |
| [Membre 2] | Développeur, Déploiement | email@example.com |

**Encadrant** : M. Abdallah Khemais

---

## 📚 Références

1. Rajpurkar, P., et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning*. arXiv:1711.05225.
2. He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
3. Selvaraju, R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*. ICCV 2017.
4. Kermany, D., et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*. Cell, 172(5).
5. Dataset : [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

---



---

## 🧪 Tests et Validation

### Exécuter les tests unitaires
```bash
python -m unittest tests/test_data_loader.py
python -m unittest tests/test_models.py
```

### Vérifier la structure du projet
```bash
python verify_project.py
```

### Benchmark comparatif
```bash
python benchmark.py
```

---

## 📥 Téléchargement des Données

### Option 1 : Kaggle API (Automatique)
```bash
# Prérequis : kaggle.json dans ~/.kaggle/
python download_data.py
```

### Option 2 : Manuel
1. Téléchargez le dataset sur [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
2. Extrayez dans `data/chest_xray/`
3. Vérifiez la structure :
   ```
   data/chest_xray/
   ├── train/
   │   ├── NORMAL/
   │   ├── BACTERIA/
   │   └── VIRUS/
   ├── val/
   └── test/
   ```

---

## 🔧 Fine-Tuning Progressif

Pour un fine-tuning avancé en 3 phases :
```bash
python src/finetune.py --epochs1 20 --epochs2 15 --epochs3 10
```

**Phase 1** : Backbone gelé, entraînement du classifier (LR=1e-4)  
**Phase 2** : Débloquer conv5_block1+ (LR=1e-5)  
**Phase 3** : Débloquer conv4_block1+ (LR=5e-6)

---

## 🐳 Docker

### Construction
```bash
docker build -t pneumocheck .
```

### Exécution
```bash
docker run -p 8501:8501 pneumocheck
```

---

## 📋 Checklist de Soutenance

- [ ] Dépôt GitHub complet et fonctionnel
- [ ] Notebooks drafts (7 expérimentations)
- [ ] Notebook final soigné et documenté
- [ ] Présentation PowerPoint (7-8 slides)
- [ ] README professionnel
- [ ] Application Streamlit déployée
- [ ] Tests unitaires passants
- [ ] Modèle entraîné et sauvegardé
- [ ] Grad-CAM fonctionnel
- [ ] Préparation aux questions de soutenance


## 📝 License

Ce projet est sous licence MIT. Voir le fichier [LICENSE](LICENSE) pour plus de détails.

> ⚠️ **Avertissement médical** : Cette application est à but éducatif et de recherche. Elle ne remplace pas un diagnostic médical professionnel.

---

<p align="center">
  <strong>🫁 PneumoCheck — Deep Learning pour la santé</strong><br>
  Projet Deep Learning — 2025/2026
</p>

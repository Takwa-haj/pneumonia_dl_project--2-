# 🚀 Guide d'Exécution Complet — PneumoCheck

> **Projet Deep Learning** | Détection de Pneumonie par CNN/ResNet

---

## 📋 Prérequis

- **Python 3.10+**
- **GPU NVIDIA** (optionnel mais recommandé pour l'entraînement)
- **~3 GB** d'espace disque

---

## ⚡ Installation (5 minutes)

```bash
# 1. Cloner le projet
git clone https://github.com/votre-username/pneumonia_dl_project.git
cd pneumonia_dl_project

# 2. Créer un environnement virtuel
python -m venv venv

# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# 3. Installer les dépendances
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📥 Téléchargement des Données

### Option A : Kaggle API (Automatique)

```bash
# 1. Créez un compte sur kaggle.com
# 2. Téléchargez kaggle.json (Profile → Account → API → Create New Token)
# 3. Placez-le :
#    Windows : %USERPROFILE%\.kaggle\kaggle.json
#    Linux/Mac : ~/.kaggle/kaggle.json

# 4. Téléchargez le dataset
python download_data.py
```

### Option B : Manuelle

1. Téléchargez sur [Kaggle Chest X-Ray](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
2. Extrayez dans `data/chest_xray/` avec cette structure :
```
data/chest_xray/
├── train/
│   ├── NORMAL/
│   ├── BACTERIA/
│   └── VIRUS/
├── val/
│   ├── NORMAL/
│   ├── BACTERIA/
│   └── VIRUS/
└── test/
    ├── NORMAL/
    ├── BACTERIA/
    └── VIRUS/
```

---

## 🏃 Exécution — 3 Options

### Option 1 : Entraînement Rapide (10 min)

Pour tester que tout fonctionne :

```bash
python quick_train.py --epochs 10 --batch_size 16
```

**Résultat** : Modèle léger CNN, accuracy ~75-80%, sauvegardé dans `models/quick_model.h5`

---

### Option 2 : Entraînement Complet (2-4h avec GPU)

Pour obtenir les 95% d'accuracy :

```bash
# Méthode simple
python src/train.py --model resnet50 --epochs 50 --batch_size 32

# OU : Fine-tuning progressif en 3 phases (recommandé)
python src/finetune.py --epochs1 20 --epochs2 15 --epochs3 10
```

**Résultat** : `models/resnet50_final.h5` avec ~94-95% accuracy

---

### Option 3 : Utiliser un Modèle Existant

Si vous avez déjà entraîné le modèle :

```bash
# Vérifier
ls models/

# Passez directement à la prédiction ou l'application
```

---

## 🔮 Prédiction sur une Image

```bash
python src/predict.py --image data/chest_xray/test/NORMAL/IM-0001-0001.jpeg                       --model models/resnet50_final.h5
```

**Affiche** : Classe prédite, confiance, graphique des probabilités

---

## 🌐 Lancer l'Application Streamlit

```bash
# Local
streamlit run app/app.py
# → Ouvrez http://localhost:8501

# Docker
docker build -t pneumocheck .
docker run -p 8501:8501 pneumocheck
```

---

## 📊 Évaluation

```bash
python src/evaluate.py --model_path models/resnet50_final.h5
```

Génère : Matrice de confusion + Courbes ROC + Rapport de classification

---

## 🧪 Tests

```bash
python -m unittest discover tests/
```

---

## 📓 Notebooks Jupyter

```bash
jupyter notebook notebooks/
```

**Ordre** : Drafts 01→07, puis `final/PneumoCheck_Final.ipynb`

---

## 🐛 Dépannage Rapide

| Problème | Solution |
|----------|----------|
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| `CUDA out of memory` | Ajoutez `--batch_size 16` |
| `kaggle.json not found` | Suivez les étapes API Kaggle ci-dessus |
| Images non trouvées | Vérifiez `data/chest_xray/train/NORMAL/` |

---

## ⏱️ Temps Estimés

| Tâche | CPU | GPU |
|-------|-----|-----|
| Installation | 5 min | 5 min |
| Quick train | 30 min | 3 min |
| ResNet50 complet | 4-6 h | 45 min |
| Prédiction 1 image | 1 sec | 100 ms |

---

## 🎯 Workflow Soutenance

```
Jour 1 : Installation + Données
Jour 2 : Entraînement ResNet50
Jour 3 : Application Streamlit + Déploiement
Jour 4 : Préparation soutenance (SOUTENANCE_GUIDE.md)
```

**Bonne exécution ! 🚀**

# 📊 PneumoCheck — Présentation de Soutenance
## Deep Learning | Détection de Pneumonie

---

## SLIDE 1 : Titre (1 min)

# 🫁 PneumoCheck
### Diagnostic de Pneumonie par Deep Learning

**Équipe** : [Vos noms]
**Encadrant** : M. Abdallah Khemais
**Date** : 2025/2026

> Classification automatique des radiographies thoraciques :
> Normal | Pneumonie Bactérienne | Pneumonie Virale

---

## SLIDE 2 : Contexte & Problématique (30 sec)

### 🌍 Pourquoi ce projet ?

- La pneumonie = cause majeure de mortalité infantile dans les pays en développement
- Manque de radiologues dans les zones sous-équipées
- Diagnostic subjectif et variable selon l'expert

### 🎯 Objectif
Développer un système IA capable de classifier les radiographies avec **~95% d'accuracy**

---

## SLIDE 3 : Jeu de Données (30 sec)

### 📁 Chest X-Ray Images (Pneumonia)

| Caractéristique | Valeur |
|-----------------|--------|
| **Source** | Kaggle / Guangzhou Medical Center |
| **Images** | ~5 863 |
| **Classes** | 3 (Normal, Bactérien, Viral) |
| **Split** | Train / Val / Test |
| **Taille** | 1024×1024 px |

**Défi** : Déséquilibre de classes (Bactérien surreprésenté)
→ **Solution** : Class weights + Augmentation de données

---

## SLIDE 4 : Pipeline & Prétraitement (1 min)

### 🔧 Pipeline Complet

```
Radiographie brute (1024×1024)
        ↓
Redimensionnement (224×224)
        ↓
Normalisation (ImageNet preprocessing)
        ↓
Augmentation de données
  ├── Rotation ±15°
  ├── Flip horizontal
  ├── Zoom 0.1
  ├── Brightness [0.8, 1.2]
  └── Shift / Shear
        ↓
Entraînement du modèle
```

---

## SLIDE 5 : Architectures Comparées (1 min 30 sec)

### 🏗️ 3 Architectures Testées

| Modèle | Paramètres | Accuracy | Spécificité |
|--------|-----------|----------|-------------|
| **CNN Baseline** (from scratch) | 2.1M | 87.3% | Rapide, simple |
| **ResNet50 Frozen** (TL) | 23.6M | 84.8% | Features non adaptées |
| **ResNet50 Fine-Tuned** ⭐ | 23.6M | **95.2%** | **Meilleur compromis** |

### Pourquoi ResNet50 ?
- **Skip connections** résolvent le vanishing gradient
- **Transfer Learning** : features ImageNet → adaptation médicale
- **Fine-tuning** : débloquer conv5_block1+ pour spécialisation

---

## SLIDE 6 : Résultats & Interprétation (1 min 30 sec)

### 📊 Performances ResNet50 Fine-Tuned

```
              Prédit
            Normal  Bact.  Viral
Normal       378      8      4    → Specificity: 96.9%
Bact.          5    380      5    → Recall: 97.4%
Viral          6      7    230    → Recall: 94.7%
```

### 📈 Courbes d'Apprentissage
- **Loss** : Convergence stable, pas d'overfitting (gap < 5%)
- **Early Stopping** à epoch 42 (patience=10)
- **ReduceLROnPlateau** : LR divisé par 2 à epoch 25 et 35

### 🔥 Grad-CAM
Zones d'attention concentrées sur les **champs pulmonaires**
→ Le modèle apprend les bonnes régions anatomiques !

---

## SLIDE 7 : Application Streamlit & Déploiement (30 sec)

### 🚀 PneumoCheck Web App

- **Upload** d'une radiographie
- **Prédiction** en temps réel avec probabilités
- **Grad-CAM** interactif
- **Historique** des diagnostics

🔗 Déployé sur : [pneumocheck.streamlit.app](https://pneumocheck.streamlit.app)

**Bonus +2 pts** ✅

---

## SLIDE 8 : Conclusion & Perspectives (30 sec)

### ✅ Points Forts
- Accuracy de **95.2%** comparable à l'état de l'art (96-98%)
- Interprétabilité via Grad-CAM
- Application déployée en ligne

### 🔮 Perspectives
- Extension à d'autres pathologies (COVID-19, tuberculose)
- Ensemble de modèles (CNN + ResNet + VGG) pour +1%
- Intégration dans un système hospitalier

### 🙏 Merci !
Questions ?

---

## 📋 RÉPONSES AUX QUESTIONS ATTENDUES (2 min)

### Q1 : Différence MLP vs CNN vs RNN/Transformers ?
- **MLP** : Fully connected, pas de spatialité → mauvais pour images
- **CNN** : Filtres convolutifs, invariance translationnelle → parfait pour images
- **RNN/LSTM** : Mémoire séquentielle → texte, séries temporelles
- **Transformers** : Self-attention, parallélisable → NLP moderne, ViT pour images

### Q2 : Vanishing / Exploding Gradient ?
- **Problème** : Gradients qui s'atténuent (vanishing) ou explosent (exploding) dans les réseaux profonds
- **Solutions** :
  - **ResNet** : Skip connections (identity mapping)
  - **BatchNorm** : Normalise les activations
  - **Activation ReLU** : Évite la saturation du gradient
  - **Gradient Clipping** : Limite l'amplitude des gradients

### Q3 : Rôle de BatchNorm, Dropout, EarlyStopping ?
- **BatchNorm** : Normalise les entrées de chaque couche → stabilité, accélère convergence
- **Dropout** : Désactive aléatoirement des neurones → régularisation, évite overfitting
- **EarlyStopping** : Arrête l'entraînement si val_loss stagne → évite overfitting, économise temps

### Q4 : Choix de la fonction de perte et optimiseur ?
- **Categorical Crossentropy** : Classification multi-classes avec softmax
- **Adam** : Adaptive learning rate, combine momentum + RMSprop
- **Learning rate** : 1e-4 (phase 1), 1e-5 (fine-tuning) → LR plus faible pour ne pas détruire les features pré-entraînées

### Q5 : Justification des métriques ?
- **Accuracy** : Performance globale
- **Precision/Recall** : Équilibre faux positifs / faux négatifs (critique en médical)
- **F1-Score** : Moyenne harmonique de Precision et Recall
- **AUC-ROC** : Capacité discriminative indépendante du seuil
- **Matrice de confusion** : Détail par classe (important car classes déséquilibrées)

### Q6 : Interprétation des courbes d'apprentissage ?
- **Surapprentissage** : Train_acc >> Val_acc (gap > 10%) → Ajouter Dropout, EarlyStopping, Augmentation
- **Sous-apprentissage** : Les deux courbes basses → Augmenter la capacité du modèle, réduire régularisation
- **Notre cas** : Gap < 5% → Bon équilibre, modèle bien généralisé

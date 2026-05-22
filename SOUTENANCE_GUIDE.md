# 🎤 Guide de Préparation à la Soutenance

## Durée : 5-7 minutes

---

## ⏱️ Timing Recommandé

| Phase | Durée | Contenu |
|-------|-------|---------|
| **Présentation slides** | 2 min | 7-8 slides max |
| **Questions-Réponses** | 2 min | 3 questions |
| **Buffer** | 1-3 min | Marge de manœuvre |

---

## 📋 Questions Attendues & Réponses Préparées

### Q1 : Différence MLP vs CNN vs RNN vs Transformers ?

**MLP (Multi-Layer Perceptron)** :
- Fully connected, chaque neurone connecté à tous les autres
- ❌ Ne capture pas la spatialité des images
- ❌ Nombre de paramètres explosif pour les images
- ✅ Simple, rapide pour des données tabulaires

**CNN (Convolutional Neural Network)** :
- Filtres convolutifs qui glissent sur l'image
- ✅ Invariance translationnelle (un chat en haut = un chat en bas)
- ✅ Partage des poids (moins de paramètres)
- ✅ Extraction hiérarchique de features (bords → textures → objets)
- 🎯 **Parfait pour les images** → Notre choix pour PneumoCheck

**RNN / LSTM** :
- Mémoire interne qui conserve l'information temporelle
- ✅ Traitement de séquences (texte, audio, séries temporelles)
- ❌ Vanishing gradient sur les longues séquences
- ❌ Parallélisation difficile

**Transformers** :
- Mécanisme d'attention (self-attention)
- ✅ Parallélisation complète
- ✅ Capture des dépendances longue distance
- ✅ State-of-the-art en NLP (BERT, GPT)
- 🆕 Vision Transformers (ViT) pour les images

> **Notre projet** : CNN car les radiographies sont des images 2D avec des patterns spatiaux locaux (opacités pulmonaires).

---

### Q2 : Vanishing Gradient / Exploding Gradient ?

**Problème** :
- Dans les réseaux profonds, le gradient peut devenir extrêmement petit (vanishing) ou extrêmement grand (exploding) lors de la rétropropagation
- Vanishing → Poids des premières couches ne sont presque pas mis à jour
- Exploding → Poids divergent, NaN dans les calculs

**Solutions** :

| Solution | Mécanisme | Utilisé dans notre projet |
|----------|-----------|---------------------------|
| **Skip Connections (ResNet)** | Identity mapping : `output = F(x) + x` | ✅ ResNet50 |
| **Batch Normalization** | Normalise les activations : `(x - μ) / σ` | ✅ Dans tous nos modèles |
| **Activation ReLU** | `max(0, x)` → pas de saturation du gradient | ✅ Par défaut |
| **Gradient Clipping** | Limite la norme du gradient | ❌ Pas nécessaire avec BatchNorm |
| **Poids initiaux soignés** | He/Xavier initialization | ✅ Keras par défaut |

> **Dans ResNet50** : Les skip connections permettent au gradient de "sauter" les couches, résolvant le vanishing gradient même avec 50+ couches.

---

### Q3 : Rôle de BatchNorm, Dropout, EarlyStopping ?

**Batch Normalization** :
- **Quoi** : Normalise les entrées de chaque couche (moyenne=0, écart-type=1)
- **Pourquoi** : 
  - Stabilise et accélère la convergence (permet LR plus élevé)
  - Réduit le Internal Covariate Shift
  - Effet régularisateur léger
- **Où** : Après chaque couche convolutive et dense
- **Paramètre** : `momentum=0.99`, `epsilon=0.001`

**Dropout** :
- **Quoi** : Désactive aléatoirement p% des neurones pendant l'entraînement
- **Pourquoi** : 
  - Empêche la co-adaptation des neurones
  - Force le réseau à apprendre des représentations redondantes
  - Équivalent à un ensemble de sous-réseaux
- **Où** : Après les couches denses (0.5) et convolutives (0.25)
- **⚠️ Important** : Dropout s'applique uniquement en training, pas en inference

**Early Stopping** :
- **Quoi** : Arrête l'entraînement quand la validation loss ne s'améliore plus
- **Pourquoi** : 
  - Évite le surapprentissage
  - Économise du temps de calcul
  - Restaure les meilleurs poids
- **Paramètre** : `patience=10`, `monitor='val_loss'`
- **Dans notre projet** : Arrêt à epoch 42 au lieu de 50 → économie 16% de temps

---

### Q4 : Choix de la fonction de perte et optimiseur ?

**Fonction de perte : Categorical Crossentropy**
- **Pourquoi** : Classification multi-classes (3 classes : Normal, Bactérien, Viral)
- **Formule** : `L = -Σ y_true * log(y_pred)`
- **Alternative** : Sparse Categorical Crossentropy (si labels sont des entiers)
- **⚠️ Si déséquilibre** : Utiliser `class_weight` pour pénaliser plus les erreurs sur les classes minoritaires

**Optimiseur : Adam (Adaptive Moment Estimation)**
- **Pourquoi** : 
  - Combine les avantages de Momentum et RMSprop
  - Learning rate adaptatif par paramètre
  - Biais correction pour les premières itérations
- **Paramètres** :
  - `learning_rate=1e-4` (phase 1 transfer learning)
  - `learning_rate=1e-5` (fine-tuning) → 10x plus petit pour ne pas détruire les features pré-entraînées
- **Alternative** : SGD avec momentum (plus lent mais parfois meilleur généralisation)

> **Notre stratégie** : Adam avec ReduceLROnPlateau qui divise le LR par 2 si val_loss stagne pendant 5 epochs.

---

### Q5 : Justification des métriques d'évaluation ?

| Métrique | Formule | Pourquoi l'utiliser ? |
|----------|---------|----------------------|
| **Accuracy** | `(TP+TN) / Total` | Performance globale, intuitive |
| **Precision** | `TP / (TP+FP)` | Fiabilité des diagnostics positifs (éviter les faux positifs) |
| **Recall** | `TP / (TP+FN)` | Capacité à détecter tous les cas malades (éviter les faux négatifs) |
| **F1-Score** | `2 * (P*R)/(P+R)` | Moyenne harmonique, équilibre P et R |
| **AUC-ROC** | Aire sous la courbe ROC | Performance indépendante du seuil de classification |

> **En contexte médical** : Le **Recall** est crucial ! Un faux négatif (pneumonie non détectée) est bien plus dangereux qu'un faux positif.

**Matrice de confusion** :
- Permet de voir quelles classes sont confondues
- Dans notre cas : Bactérien ↔ Viral sont parfois confondues (opacités similaires)

---

### Q6 : Interprétation des courbes d'apprentissage ?

**Surapprentissage (Overfitting)** :
- **Signe** : `train_acc >> val_acc` (gap > 10%)
- **Exemple** : Train=98%, Val=85% → Surapprentissage sévère
- **Solutions** :
  - Augmenter le Dropout
  - Augmenter les données (augmentation)
  - Early Stopping
  - L2 Regularization
  - Réduire la complexité du modèle

**Sous-apprentissage (Underfitting)** :
- **Signe** : Les deux courbes sont basses et proches
- **Exemple** : Train=60%, Val=58% → Modèle trop simple
- **Solutions** :
  - Augmenter la capacité du modèle (plus de couches/neurones)
  - Réduire la régularisation
  - Entraîner plus longtemps
  - Meilleures features

**Bon équilibre** :
- **Signe** : `train_acc ≈ val_acc` (gap < 5%) et les deux sont élevés
- **Notre cas** : Train=96.5%, Val=95.2% → Gap=1.3% ✅ Excellent !

**Courbes de Loss** :
- Loss qui diminue → Le modèle apprend
- Loss qui remonte → Surapprentissage (arrêter !)
- Loss qui stagne → Learning rate trop faible ou modèle saturé

---

## 💡 Conseils pour la Soutenance

### Avant la soutenance
- [ ] Répétez votre présentation 3-5 fois (chronométrez-vous !)
- [ ] Préparez des réponses aux questions difficiles
- [ ] Testez votre démo Streamlit (live si possible)
- [ ] Ayez le notebook final ouvert pour montrer du code si demandé

### Pendant la présentation
- ✅ Parlez clairement et avec assurance
- ✅ Montrez votre passion pour le projet
- ✅ Utilisez des chiffres concrets (95.2% accuracy)
- ✅ Expliquez vos choix (pourquoi ResNet50 ?)

### Pendant les questions
- ✅ Écoutez attentivement la question entière
- ✅ Répondez directement, puis développez si nécessaire
- ✅ Si vous ne savez pas : "C'est une excellente question, je n'ai pas exploré cet aspect mais..."
- ✅ Ne bluffez jamais !

---

## 🎯 Objectif Final

Convaincre le jury que vous :
1. **Maîtrisez** les concepts fondamentaux du Deep Learning
2. **Avez expérimenté** différentes approches (pas juste copié un tutoriel)
3. **Justifiez** vos choix avec des arguments techniques
4. **Produisez** un résultat concret et mesurable

**Bonne chance ! 🚀**

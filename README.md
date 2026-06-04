# 🏔️ Classification de Scènes Naturelles — IOAI 2026

> **Top 5** — Sélection Nationale Espagnole pour l'IOAI 2026
> Micro F1-Score : **0.9570** · Compétition Kaggle · Pipeline end-to-end en production

---

## 🏆 Résultats

| Métrique | Score |
|----------|-------|
| Micro F1-Score (leaderboard public) | **0.9570** |
| Val F1 — meilleur modèle seul | 0.9530 |
| Val F1 — meilleur ensemble | 0.9587 |

![Leaderboard](images/leaderboard.png)

---

## 📋 Présentation du problème

Classification multi-classes d'images de paysages naturels et urbains en 6 catégories :

| Classe | Label | Description |
|--------|-------|-------------|
| 0 | buildings | Bâtiments, architecture urbaine |
| 1 | forest | Forêts, végétation sauvage, parcs |
| 2 | glacier | Formations de glace, icebergs |
| 3 | mountain | Montagnes, terrains rocheux |
| 4 | sea | Océans, côtes, vagues |
| 5 | street | Routes, ruelles, chemins |

**Entrée :** Images RGB 150×150 px · **Sortie :** Label de classe (0–5) · **Métrique :** Micro F1-Score

---

## 🔍 EDA — Analyse Exploratoire des Données

### Vue d'ensemble du dataset

```
Images d'entraînement : 14 034
Images de test        : 3 000
Taille des images     : 150 × 150 px
Classes               : 6 (bien équilibrées)
```

### Distribution des classes

![Distribution des classes](images/class_distribution.png)

Le dataset est **bien équilibré** — pas de problème de déséquilibre entre classes. Toutes les classes sont représentées entre 15.6% et 17.9%. Pas besoin de rééchantillonnage ou de pondération.

### Exemples d'images par classe

![Exemples d'images](images/sample_images.png)

Observations clés après inspection visuelle :
- **glacier vs mountain** — paire la plus difficile à distinguer. Mêmes tons froids et textures rocheuses/glaciaires
- **buildings vs street** — deuxième paire difficile. Les environnements urbains partagent des éléments structurels similaires
- **forest et sea** — classes les plus distinctes visuellement, les plus faciles à classifier

### Distribution d'intensité des pixels (RGB)

![Distribution des pixels](images/pixel_distributions.png)

Observations clés :
- **Forest** : fort pic près de 0 (pixels sombres) → dominé par des tons verts foncés
- **Glacier** : valeurs élevées sur tous les canaux → blancs brillants et bleus clairs
- **Sea** : canal bleu dominant, distribution équilibrée
- **Buildings/Street** : distributions plates → forte diversité visuelle au sein de la classe

---

## 🏗️ Architecture & Stratégie

### Pipeline de Transfer Learning

```
Backbone pré-entraîné sur ImageNet-21k (21M images, 21 000 classes)
                    ↓
          Global Average Pooling
                    ↓
    BatchNorm1d → Dropout(0.3) → Linear(feat_dim → 6)
                    ↓
  Phase 1 : backbone gelé       (3 epochs,  lr = 1e-3)
                    ↓
  Phase 2 : fine-tuning complet (20 epochs, lr = 3e-5)
```

**Pourquoi deux phases ?**
La phase 1 (feature extraction) entraîne uniquement la tête de classification — convergence rapide, gradients stables. La phase 2 (fine-tuning) adapte tout le réseau avec un learning rate très petit pour ne pas détruire les features apprises sur ImageNet.

### Backbones comparés

| Modèle | Paramètres | Pré-entraînement | Val F1 |
|--------|-----------|------------------|--------|
| EfficientNetV2-S | 21M | ImageNet-21k → 1k | 0.9435 |
| EfficientNetV2-M | 54M | ImageNet-21k → 1k | 0.9492 |
| **ConvNeXt-Base** | **89M** | **ImageNet-22k → 1k** | **0.9568** |

### Techniques de régularisation

| Technique | Rôle |
|-----------|------|
| Label smoothing (0.1) | Évite la sur-confiance du modèle |
| MixUp (α=0.2) | Interpolation linéaire de deux exemples d'entraînement |
| CutMix (α=1.0) | Colle un patch d'une image dans une autre |
| Random Erasing (p=0.25) | Force la robustesse aux occlusions |
| Dropout (0.3) | Régularisation de la tête de classification |
| Cosine Annealing + warm restarts | Décroissance progressive du learning rate |

---

## 📈 Résultats d'entraînement

### Phase 1 — Backbone gelé

![Entraînement Phase 1](images/training_phase1.png)

Démarrer à **0.85 Val F1** avec un backbone gelé confirme la qualité du pré-entraînement ImageNet-21k. L'écart entre train F1 (~0.50→0.62) et val F1 (~0.85→0.90) est attendu — MixUp/CutMix rendent l'objectif d'entraînement plus difficile intentionnellement.

### Phase 2 — Fine-tuning complet

![Entraînement Phase 2](images/training_phase2.png)

Meilleur checkpoint : **epoch 18** — Val F1 : **0.9530**

Le train F1 (~0.75) reste inférieur au val F1 (~0.95) tout au long de l'entraînement — comportement attendu avec les augmentations MixUp/CutMix qui créent des labels mixés plus difficiles à apprendre.

---

## 🎯 Analyse des résultats

### Matrice de confusion

![Matrice de confusion](images/confusion_matrix.png)

### F1-Score par classe

![F1 par classe](images/per_class_f1.png)

| Classe | F1 | Observation |
|--------|----|-------------|
| forest | **0.9912** | Classe la plus distincte — textures vertes riches |
| sea | **0.9811** | L'eau est unique — tons bleus, horizon |
| street | 0.9501 | Confusion occasionnelle avec buildings |
| buildings | 0.9433 | 8% confondu avec street |
| mountain | 0.9318 | 7% confondu avec glacier |
| glacier | 0.9235 | 9% confondu avec mountain |

**Principales sources de confusion :**
- **Glacier → Mountain (9%)** : tons froids et textures rocheuses similaires à 224px. Une résolution plus haute aiderait.
- **Buildings → Street (8%)** : les deux environnements urbains partagent des éléments structurels.

---

## 🤝 Stratégie d'Ensemble

Trois modèles aux architectures différentes entraînés indépendamment, puis combinés :

```
EfficientNetV2-M  ──┐
EfficientNetV2-S  ──┼──→ Moyenne des probabilités → Prédiction finale
ConvNeXt-Base     ──┘
```

![Résultats Ensemble](images/ensemble_results.png)

**Observation clé :** La Naive Average (public 0.9570) égale LogReg scaled (val 0.9587) sur le leaderboard public — la méthode simple généralise aussi bien que la méthode complexe, ce qui montre que le meta-learner LogReg sur-ajustait légèrement le split de validation.

### Test-Time Augmentation (TTA)

À l'inférence, chaque modèle prédit 5 fois avec des augmentations légères aléatoires. Les probabilités softmax sont moyennées avant l'argmax final.

---

## 🚀 Pipeline de Production

```
Entraînement (Kaggle T4 x2)
        ↓
Checkpoint du modèle (.pt)
        ↓
API REST FastAPI     →  POST /predict  →  { classe, confiance, probabilités }
        ↓
Container Docker     →  docker run -p 8000:8000 scene-classifier
        ↓
Google Cloud Run     →  https://scene-classifier-245513771842.europe-west1.run.app
        ↓
Interface Gradio     →  https://huggingface.co/spaces/kgueye001/natural-scene-classifier
```

### Exemple d'appel API

```bash
curl -X POST https://scene-classifier-245513771842.europe-west1.run.app/predict \
  -F "file=@montagne.jpg"
```

```json
{
  "predicted_class": "mountain",
  "confidence": 0.7121,
  "probabilities": {
    "buildings": 0.02, "forest": 0.07, "glacier": 0.07,
    "mountain": 0.71, "sea": 0.08, "street": 0.04
  }
}
```

### Stack technique

| Composant | Outil |
|-----------|-------|
| Entraînement | PyTorch · timm · Kaggle GPU T4 x2 |
| API | FastAPI · Uvicorn |
| Packaging | Docker |
| Cloud | Google Cloud Run (europe-west1) |
| Interface | Gradio · Hugging Face Spaces |

---

## 🔗 Liens

- 🏆 [Compétition Kaggle](https://kaggle.com/competitions/ioai-trainings-cv)
- 🎮 [Démo live — Hugging Face Spaces](https://huggingface.co/spaces/kgueye001/natural-scene-classifier)
- ⚡ [Documentation API — Cloud Run](https://scene-classifier-245513771842.europe-west1.run.app/docs)

# Classification de scènes naturelles, IOAI 2026

Projet de classification d’images réalisé pour la sélection nationale espagnole de l’IOAI 2026. Le `Public Micro F1` final atteint 0,9570, avec une 5e place au classement.

Le travail couvre l’analyse des images, le `transfer learning`, le `fine-tuning`, l’`ensemble learning`, le `test-time augmentation` et le déploiement d’une API.

![Classement public](images/leaderboard.png)

| Indicateur | Score |
|---|---:|
| Public Micro F1 | 0,9570 |
| Validation F1, meilleur single model | 0,9530 |
| Validation F1, meilleur ensemble | 0,9587 |

[Démo Hugging Face Spaces](https://huggingface.co/spaces/kgueye001/natural-scene-classifier)
[Documentation de l’API](https://scene-classifier-245513771842.europe-west1.run.app/docs)

## Problème

Le modèle doit classer des images RGB de 150 × 150 pixels dans six catégories.

| Label | Classe | Description |
|---:|---|---|
| 0 | buildings | Bâtiments et architecture urbaine |
| 1 | forest | Forêts, parcs et végétation dense |
| 2 | glacier | Glaciers, icebergs et formations de glace |
| 3 | mountain | Montagnes et reliefs rocheux |
| 4 | sea | Mer, côtes et vagues |
| 5 | street | Routes, ruelles et chemins |

```text
Train set : 14 034 images
Test set  : 3 000 images
Classes   : 6
Metric    : Micro F1
```

## Analyse des données

Les classes sont équilibrées. Leur fréquence varie entre 15,6 % et 17,9 %, donc ni `oversampling`, ni `class weights` n’étaient nécessaires.

![Distribution des classes](images/class_distribution.png)

Les images montrent deux paires plus difficiles à séparer : `glacier` et `mountain`, puis `buildings` et `street`. Les classes `forest` et `sea` sont plus distinctes visuellement.

![Exemples d’images par classe](images/sample_images.png)

Les distributions RGB confirment ces différences. Les images `forest` comportent davantage de pixels sombres et verts. Les glaciers contiennent plus de valeurs claires. La classe `sea` présente une dominance du canal bleu. Les classes urbaines ont une distribution plus diffuse, ce qui reflète leur diversité visuelle.

![Distributions RGB](images/pixel_distributions.png)

## Transfer learning

Les modèles sont initialisés avec des poids pré-entraînés sur ImageNet, puis entraînés en deux phases.

```text
Backbone pré-entraîné
  -> Global Average Pooling
  -> BatchNorm
  -> Dropout
  -> Linear classifier, 6 classes

Phase 1 : backbone frozen, 3 epochs, learning rate 1e-3
Phase 2 : full fine-tuning, 20 epochs, learning rate 3e-5
```

La première phase entraîne uniquement la classification head. Elle stabilise rapidement les poids ajoutés au-dessus du backbone. La seconde phase déverrouille l’ensemble du réseau avec un learning rate plus faible. L’objectif est d’adapter les representations ImageNet aux scènes naturelles sans effacer les features déjà apprises.

| Backbone | Paramètres | Validation F1 |
|---|---:|---:|
| EfficientNetV2-S | 21 M | 0,9435 |
| EfficientNetV2-M | 54 M | 0,9492 |
| ConvNeXt-Base | 89 M | 0,9568 |

ConvNeXt-Base donne le meilleur score comme single model. Les EfficientNet restent utiles dans l’ensemble, car leurs erreurs ne sont pas exactement les mêmes.

## Data augmentation et régularisation

Les images d’entraînement utilisent `MixUp`, `CutMix`, `Random Erasing` et des augmentations géométriques légères. `Label smoothing` est fixé à 0,1 et le classifier head contient un `Dropout` de 0,3.

`MixUp` et `CutMix` rendent la target volontairement plus difficile pendant l’entraînement. Le train F1 peut donc rester inférieur au validation F1. Ce comportement est attendu ici et ne signale pas un problème d’overfitting.

Le scheduler utilise `Cosine Annealing` avec `warm restarts`.

![Entraînement, phase 1](images/training_phase1.png)

![Entraînement, phase 2](images/training_phase2.png)

Le meilleur checkpoint est obtenu à l’epoch 18, avec un validation F1 de 0,9530.

## Analyse des erreurs

| Classe | F1 | Observation |
|---|---:|---|
| forest | 0,9912 | Textures végétales très distinctes |
| sea | 0,9811 | Horizon et couleurs bleues faciles à identifier |
| street | 0,9501 | Confusions occasionnelles avec buildings |
| buildings | 0,9433 | 8 % confondus avec street |
| mountain | 0,9318 | 7 % confondus avec glacier |
| glacier | 0,9235 | 9 % confondus avec mountain |

![Confusion matrix](images/confusion_matrix.png)

![F1 par classe](images/per_class_f1.png)

La confusion principale concerne `glacier` et `mountain`. Les deux classes partagent des textures rocheuses et des couleurs froides. Une résolution d’entrée supérieure pourrait améliorer cette séparation. Les erreurs entre `buildings` et `street` viennent surtout de scènes où la route occupe une faible partie de l’image.

## Ensemble learning et test-time augmentation

Trois modèles sont combinés : EfficientNetV2-S, EfficientNetV2-M et ConvNeXt-Base. Les probabilités softmax sont moyennées avant la prédiction finale.

```text
EfficientNetV2-S
EfficientNetV2-M
ConvNeXt-Base
      -> moyenne des probabilités
      -> classe finale
```

Le `test-time augmentation` effectue cinq prédictions par modèle avec des transformations légères. Les probabilités sont ensuite moyennées.

![Résultats de l’ensemble](images/ensemble_results.png)

Une `Logistic Regression` utilisée comme meta-learner obtient 0,9587 sur le validation split. La moyenne simple atteint le même Public F1, 0,9570. Le meta-learner semble donc légèrement overfit sur la validation. La solution finale conserve la moyenne simple.

## Déploiement

Le modèle est exposé avec FastAPI. Une image est envoyée vers l’endpoint `/predict`, puis l’API retourne la classe prédite, son niveau de confiance et les probabilités par classe.

```text
Kaggle, deux GPU T4
  -> checkpoints PyTorch
  -> FastAPI
  -> Docker
  -> Google Cloud Run
  -> Gradio sur Hugging Face Spaces
```

Exemple de réponse :

```json
{
  "predicted_class": "mountain",
  "confidence": 0.7121,
  "probabilities": {
    "buildings": 0.02,
    "forest": 0.07,
    "glacier": 0.07,
    "mountain": 0.71,
    "sea": 0.08,
    "street": 0.04
  }
}
```

## Stack technique

| Composant | Outils |
|---|---|
| Training | PyTorch, timm, Kaggle GPU T4 |
| Models | EfficientNetV2, ConvNeXt |
| API | FastAPI, Uvicorn |
| Container | Docker |
| Cloud | Google Cloud Run |
| Interface | Gradio, Hugging Face Spaces |

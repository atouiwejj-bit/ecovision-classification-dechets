# EcoVision – Classification des déchets

Projet de Machine Learning (Sujet 2) – 3ème Licence Sciences de l'Informatique, ISI Médenine, AU 2026/2027.

**Groupe :** Atoui Wijdane, Boussaada Louay
**Encadrement :** Rim Neji

EcoVision reconnaît la catégorie d'un déchet à partir d'une photo. Six classes : `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.
Le modèle final est un **EfficientNetB0** préentraîné sur ImageNet, affiné (fine-tuning) sur TrashNet, avec une application **Streamlit**.

## Résultats

| Modèle | Accuracy (test) | F1 macro (test) |
| --- | --- | --- |
| CNN de base (notebook 1) | 0,741 | 0,727 |
| MobileNetV2 fine-tuné (notebook 1) | 0,836 | 0,824 |
| **EfficientNetB0 optimisé, exécution finale (notebook 2, 380 images de test)** | **0,926** | **0,923** |
| Test externe (39 images, autre jeu de données) | 0,821 (32/39) | – |

Le CNN de base et MobileNetV2 viennent du notebook 1 (jeu de test de 379 images, découpage légèrement différent de celui du notebook 2). Dans le notebook 2, une exécution de comparaison d'EfficientNetB0 avait donné 91,3 % ; l'écart avec l'exécution finale (92,6 %) vient du fait que l'entraînement sur GPU n'est pas parfaitement reproductible.

## Installation

Python 3.11 recommandé (testé avec 3.11.9).
Versions testées : TensorFlow 2.22.0, Keras 3.16.0, Streamlit 1.68.0.

```bash
# 1. Créer et activer un environnement virtuel
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac / Linux

# 2. Installer les dépendances
pip install -r requirements.txt
```

## Lancer l'application

Depuis le dossier du projet :

```bash
streamlit run app.py
```

L'application s'ouvre dans le navigateur (par défaut http://localhost:8501) :

1. Envoyer une photo de déchet (JPG, JPEG ou PNG).
2. Lire la catégorie prédite, le pourcentage de confiance et les probabilités des trois meilleures classes.
3. Si la confiance est inférieure à 60 %, un avertissement s'affiche.

Fichiers nécessaires à l'application, à garder dans le même dossier que `app.py` :
`C_effnetb0_opt.keras` (modèle final) et `class_names.json` (noms des classes).

## Notebooks

Les notebooks ont été exécutés sur **Kaggle** avec un GPU.

- `ecovision-kaggle.ipynb` : notebook 1, CNN de base et MobileNetV2 (transfer learning).
- `ecovision_optimisation.ipynb` : notebook 2, comparaison des modèles, optimisation, EfficientNetB0, évaluation et analyse des erreurs. Découpage 70/15/15 stratifié (seed 42).

Pour les réexécuter :

1. Importer le notebook sur Kaggle.
2. Ajouter le dataset TrashNet via *Add Input* (voir la section Données).
3. Activer le GPU (*Settings > Accelerator*).
4. Le dossier du dataset est détecté automatiquement par la fonction find_dataset_root() (sur Kaggle : /kaggle/input/datasets/feyzazkefe/trashnet/dataset-resized). Exécuter ensuite toutes les cellules.

Le meilleur modèle est choisi sur le F1 macro de validation. Le jeu de test a été consulté pendant la comparaison des expériences, pas seulement pour le résultat final.

## Évaluer sur un dossier d'images

```bash
python evaluate_folder.py
```

Le script parcourt les images de `test_hf/`, applique le modèle et enregistre les résultats dans `resultats_test.csv`.

## Contenu du dossier

| Fichier / dossier | Rôle |
| --- | --- |
| `app.py` | Application Streamlit |
| `C_effnetb0_opt.keras` | Modèle final (EfficientNetB0) utilisé par l'application |
| `class_names.json` | Noms des 6 classes |
| `requirements.txt` | Dépendances Python |
| `ecovision-kaggle.ipynb` | Notebook 1 : CNN de base et MobileNetV2 |
| `ecovision_optimisation.ipynb` | Notebook 2 : optimisation et EfficientNetB0 |
| `cnn_base_best.keras`, `mobilenet_phase1.keras`, `mobilenet_finetuned_best.keras`, `ecovision_model.keras` | Modèles des expériences précédentes |
| `evaluate_folder.py` | Évaluation d'un dossier d'images (test externe) |
| `extract_hf.py` | Extrait 6 images par classe de `validation-*.parquet` vers `test_hf/` |
| `extract_trash.py` | Extrait les images de la classe `trash` |
| `restore_images.py` | Restaure les images manquantes dans `test_hf/` |
| `train-*.parquet`, `validation-*.parquet` | Données Hugging Face d'où sont extraites les images du test externe |
| `resultats/` | Matrice de confusion, courbes, tableaux de résultats et captures de l'application |
| `resultats_test.csv` | Résultats détaillés du test externe |
| `test_hf/`, `hors_domaine_garbage/` | Images du test externe et images hors domaine |
| `mes_photos/` | Photos personnelles utilisées pour tester l'application |

## Données

- **TrashNet** : 2 527 images, 6 classes (paper 594, glass 501, plastic 482, metal 410, cardboard 403, trash 137).
  Dataset Kaggle : [feyzazkefe/trashnet](https://www.kaggle.com/datasets/feyzazkefe/trashnet) (version redimensionnée, dossier `dataset-resized`).
  Yang, M. et Thung, G. (2016). *Classification of Trash for Recyclability Status*. Projet CS229, Stanford.
- **Test externe** : dataset [dmedhi/garbage-image-classification-detection](https://huggingface.co/datasets/dmedhi/garbage-image-classification-detection) (Hugging Face, licence CC BY 4.0), fichiers `.parquet` du dossier. 39 images extraites dans `test_hf/`, jamais utilisées pour l'entraînement.
Les fichiers .parquet ne sont pas inclus dans le dépôt (trop volumineux) : les télécharger depuis la page Hugging Face du dataset pour réexécuter extract_hf.py. Les 39 images déjà extraites sont dans test_hf/.

## Limites

- Jeu de données modeste et déséquilibré (classe `trash` : 137 images).
- Photos de TrashNet sur fond uniforme : 92,6 % sur TrashNet contre 82,1 % sur le test externe (décalage de domaine).
- Six classes fermées : pas de réponse « inconnu ». Le seuil de confiance de 0,6 signale une partie des images hors domaine, mais ce n'est pas une garantie.
- Test externe de 39 images : marge d'erreur d'environ ± 12 points.
- Le jeu de test a été consulté pendant la comparaison des expériences.

## Références

- Yang, M. et Thung, G. (2016). Classification of Trash for Recyclability Status (TrashNet). CS229, Stanford.
- Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.
- Tan, M. et Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for CNNs. ICML.
- Deng, J. et al. (2009). ImageNet: A Large-Scale Hierarchical Image Database. CVPR.
- feyzazkefe. trashnet (version redimensionnée), Kaggle.
- dmedhi. garbage-image-classification-detection, Hugging Face (CC BY 4.0).
- Abadi, M. et al. (2016). TensorFlow ; Chollet, F. et al. (2015). Keras ; documentation de scikit-learn et Streamlit.

# Projet photomosaïque — mosaïque différentiable

## Contexte
Projet de cours (ENSEEIHT), approche libre. Objectif : reconstruire une image cible
en une grille de vignettes tirées de **STL-10** (96×96 RGB, ~113k images :
5k train + 8k test + 100k unlabeled), et montrer qu'une **optimisation
différentiable guidée par une loss perceptuelle** fait mieux que l'appariement
classique cellule par cellule.

**Hors périmètre :** JEPA, Mamba, entraînement d'un backbone. Aucun réseau n'est
entraîné dans la méthode principale ; un réseau pré-entraîné **figé** (LPIPS) sert
uniquement de juge. Ne pas réintroduire ces pistes sans demande explicite.

## Méthodes à implémenter (dans cet ordre)
1. **B0 — baseline naïve** : couleur moyenne Lab de la cellule, plus proche voisin.
2. **B1 — baseline classique** : descripteur Lab 8×8 (192 dims), top-K via FAISS,
   affectation sans réutilisation par `scipy.sparse.csgraph.min_weight_full_bipartite_matching`
   sur la matrice de coût creuse (top-K par cellule), puis transfert de couleur
   Reinhard (décalage de la moyenne Lab vers celle de la cellule, α = 0.3).
3. **A — reranking perceptuel** : top-50 Lab, reclassement par LPIPS entre
   vignette et cellule floutées (64 px, σ ∈ {2, 4}), puis même affectation que B1.
4. **B — mosaïque différentiable** (contribution principale) :
   - Candidats : top-K par cellule en Lab (K = 32, repli K = 16 si la mémoire manque).
     Tenseur `cand` de forme (C, K, 3, s, s), avec s = 32 px pendant l'optimisation.
   - Paramètres : logits θ ∈ R^(C×K), **initialisés à −d_Lab / std(d_Lab)**,
     pour partir du résultat de B1.
   - Rendu doux : p = softmax(θ / τ) ; cellule = Σ_k p_k · cand_k ; assemblage en
     image M de taille (gh·s, gw·s) par view/permute/reshape (sans boucle Python).
   - Loss :
     `L = Σ_σ LPIPS(blur_σ(M), blur_σ(T)) + λ_lab · ||blur(M) − blur(T)||_Lab + λ_div · Σ_t relu(u_t − 1)²`
     avec σ ∈ {s/2, s, 2s} et u_t = usage soft de la vignette t (`scatter_add` de p
     sur les identifiants de vignettes). Valeurs de départ : λ_lab = 1.0, λ_div = 0.1.
   - Optimisation : Adam, lr = 0.05, 2000 itérations ; τ décroît géométriquement de 1 à 0.01.
   - Finalisation : argmax de θ, puis résolution des doublons par matching creux
     avec −θ comme coût. Rendu final à 64 px par vignette.
   - Variante B2 (ablation) : offset Lab par cellule (3 paramètres) régularisé en L2.

## Évaluation (identique pour toutes les méthodes)
- Fidélité « vue de loin » : ΔE2000 moyen et SSIM entre mosaïque et cible floutées
  (σ ∈ {s/2, s, 2s}, mosaïque redimensionnée à la taille de la cible).
- Fidélité « vue de près » : LPIPS sans flou.
- Diversité : nombre de vignettes distinctes, réutilisation maximale.
- Temps d'exécution.
- Figures : mosaïque complète, et zooms sur 3 zones de contour pour chaque méthode.

## Règles techniques
- Python ≥ 3.10, PyTorch. Bibliothèques : `torchvision`, `kornia` (conversion Lab
  et flou différentiables), `lpips`, `faiss-cpu`, `scipy`, `scikit-image`.
- **Code indépendant du device** : `device = "cuda" if torch.cuda.is_available() else "cpu"`.
  Ne rien supposer de spécifique à NVIDIA (la machine locale est en AMD/ROCm, et le
  cluster peut différer). Pas de `faiss-gpu`.
- LPIPS attend des entrées dans [−1, 1] : convertir explicitement.
- Mémoire : après un flou σ ≥ 4 px, sous-échantillonner l'image par ⌊σ/2⌋ avant
  LPIPS (sans perte d'information, gain mémoire important).
- STL-10 via `torchvision.datasets.STL10` (splits `train`, `test`, `unlabeled`).
  Mettre en cache une seule fois en `.npy` uint8 : 96 px (~3,1 Go) et 32 px (~350 Mo).
  Ne jamais recharger le binaire brut à chaque run.
- Configuration par dataclass ou YAML ; aucun hyperparamètre en dur dans le code.
- Graine fixée (torch, numpy, random) et enregistrée dans chaque run.
- Fonctions pures et testables. Tests `pytest` au minimum pour : les formes de
  l'assemblage de la grille, la cohérence de l'aller-retour Lab, le fait que
  l'affectation n'a pas de doublons, et le fait qu'avec τ → 0 le rendu doux égale le rendu dur.

## Organisation du dépôt
```
configs/            # un YAML par méthode
data/targets/       # images cibles (fournies par l'utilisateur)
data/cache/         # .npy des vignettes (gitignored)
mosaic/             # package : data.py, descriptors.py, assign.py, render.py,
                    #           baselines.py (B0, B1), rerank.py (A), diffmosaic.py (B, B2),
                    #           perceptual.py (flou, LPIPS), metrics.py, pipeline.py
scripts/            # build_cache.py, run.py, evaluate.py, summarize.py, make_figures.py,
                    # run_all.sh (toutes méthodes × toutes cibles en local)
runs/<date>_<nom>/  # config.yaml, metrics.json, mosaic.png, crops/ (gitignored)
tests/
```

## Façon de travailler
- Avant un nouveau module, proposer un plan court et attendre validation.
- Toujours tester d'abord en **petit** (grille 20×15, K = 8, 200 itérations) avant
  un run complet (grille 60×80).
- Ne jamais écraser un run existant ; un nouveau run = un nouveau dossier.
- Présenter les résultats dans un tableau markdown : méthodes en lignes, métriques en colonnes.
- Si un résultat contredit l'attente (par exemple B pire que B1), le signaler
  franchement et proposer un diagnostic avant de modifier les hyperparamètres.
- Réponses en français ; code, identifiants et docstrings en anglais.

# Photomosaïque différentiable

Reconstruire une image cible avec une grille de vignettes STL-10 (113 000 images 96×96).
On compare l'appariement classique cellule par cellule (B0, B1) à deux méthodes guidées par
un juge perceptuel **figé** (LPIPS) : un reclassement (A) et une **optimisation différentiable de
la mosaïque entière** (B, contribution principale). Aucun réseau n'est entraîné.

## Les méthodes

| | Choix de la vignette | Réutilisation | Couleur |
|---|---|---|---|
| **B0** | couleur moyenne Lab, plus proche voisin | oui | — |
| **B1** | descripteur Lab 8×8 (192 dims), top-K FAISS, matching biparti creux | non | Reinhard α = 0.3 |
| **A** | top-50 Lab reclassé par LPIPS (vignette vs cellule, floutées, 64 px, σ ∈ {2, 4}) | non | Reinhard α = 0.3 |
| **B** | logits sur le top-32 Lab, optimisés contre LPIPS multi-échelle sur **toute** l'image | non | Reinhard α = 0.3 |
| **B2** | B + un offset Lab appris par cellule (régularisé L2) | non | Reinhard + offset |

### Méthode B en une phrase

Au lieu de choisir les vignettes une par une, on cherche la combinaison de vignettes dont la
mosaïque **entière** ressemble le plus à la cible, et c'est un réseau pré-entraîné figé qui juge.

```mermaid
flowchart LR
    T[Cible T] --> D[Descripteurs Lab 8x8<br/>par cellule]
    D --> K[Top-K FAISS<br/>K = 32 candidates]
    K --> C["cand (C, K, 3, w, w)<br/>Reinhard + box-pool"]
    K --> I["θ init = −d / std(d)"]
    I --> S["p = softmax(θ / τ)"]
    C --> R["cellule = Σ p_k · cand_k"]
    S --> R
    R --> M[Mosaïque douce M]
    M --> L{"Loss<br/>Σσ LPIPS(blur M, blur T)<br/>+ λ_lab · ΔE Lab flou<br/>+ λ_div · usage"}
    T --> L
    L -- "∇ (Adam)" --> I
    S -. "τ : 1 → 0.01" .-> F["argmax θ<br/>+ matching sans doublon"]
    F --> O[Rendu final 64 px]
```

Étape par étape :
1. **Candidates** : pour chaque cellule, les K = 32 vignettes les plus proches en Lab. L'affectation
   B1 est toujours incluse, ce qui garantit qu'une solution sans doublon existe à la fin.
2. **Choix « flou »** : un choix discret ne se dérive pas. Les logits θ deviennent des poids
   `p = softmax(θ/τ)`. Par exemple, θ = [2 ; 0,5 ; −1] donne p = [0,79 ; 0,18 ; 0,04].
3. **Assemblage** de la mosaïque par `view/permute/reshape`, sans boucle Python.
4. **Juge** : LPIPS-AlexNet figé sur les deux images floutées à σ ∈ {s/2, s, 2s}, c'est-à-dire
   vues de loin. Le juge voit toute l'image, donc ses features couvrent plusieurs cellules et
   les voisines s'influencent. Un terme Lab sur les images floutées et une pénalité d'usage soft
   s'ajoutent.
5. **Gradient** jusqu'aux logits (Adam, lr 0.05, 2000 itérations).
6. **Durcissement** : τ décroît géométriquement de 1 à 0.01. On garde ensuite l'argmax, et
   les doublons éventuels sont résolus par matching creux avec −θ comme coût.

Analogie : le transfert de style neuronal. Là non plus, on n'entraîne aucun réseau : on optimise
directement l'image contre un VGG figé. Ici, on optimise des choix de vignettes au lieu de pixels.

**Astuce de résolution (exacte).** Le flou commence par une moyenne par blocs (règle mémoire :
sous-échantillonnage par ⌊σ/2⌋). Cette moyenne est linéaire, donc elle commute avec le mélange
softmax. Les candidates sont moyennées **une seule fois** avant l'optimisation : 4 px par cellule
au lieu de 32, soit 64 fois moins de mémoire. La loss reste identique à celle calculée à 32 px
(vérifié par `test_pooled_candidates_give_the_full_resolution_loss_input`). Résultat : environ
120 ms par itération sur 4 cœurs CPU pour une grille 60×80 avec K = 32, soit environ 4 min pour
2000 itérations.

## Installation et exécution

```bash
uv sync                                   # environnement (torch CPU)
uv run python -m pytest -q                # 40 tests
```

### Données STL-10 (une seule fois)

Prévoir environ 9 Go pendant la construction, puis environ 3,5 Go une fois `data/raw` supprimé.

```bash
mkdir -p data/raw && cd data/raw
curl -L -O https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz
md5sum stl10_binary.tar.gz     # 91f7769df0f17e558f3565bffb0c7dfb
tar -xzf stl10_binary.tar.gz && rm stl10_binary.tar.gz && cd ../..
uv run python scripts/build_cache.py --library stl10 --raw data/raw
rm -rf data/raw                # le cache .npy suffit ensuite
```

Le cache va dans `data/cache/stl10/` : `tiles_96.npy` (3,1 Go), `tiles_32.npy` (350 Mo) et
`desc_lab8.npy`. Pour le mettre sur un autre disque : `--cache-dir /autre/disque/cache` ici, puis
`--set data.cache_dir=/autre/disque/cache` dans les runs.

### Lancer les méthodes

```bash
# test rapide d'abord (grille 15×20, K = 8, 200 itérations)
uv run python scripts/run.py --config configs/b.yaml --small
# run complet (grille 60×80)
uv run python scripts/run.py --config configs/b.yaml --target data/targets/portrait1.jpg
# tout : 5 méthodes × toutes les cibles, puis figures et tableau
bash scripts/run_all.sh
METHODS="b1 b" bash scripts/run_all.sh data/targets/astronaut.png
```

**Sur le cluster (Vulcan)** : une seule commande soumet tout (cache, 9 cibles en parallèle sur
GPU, puis collecte des résultats). Voir [`cluster/README.md`](cluster/README.md).

Temps estimés pour un run complet sur CPU 4 cœurs : B0 et B1 quelques secondes, A environ
5 à 10 min, B et B2 environ 4 à 5 min, plus environ 1 min d'évaluation (LPIPS-VGG sur
1920×2560). Sur GPU, tout est beaucoup plus rapide : voir `cluster/README.md`.

Chaque run crée `runs/<date>_<nom>/` avec `config.yaml` (graine, commit, machine), `ids.npy`,
`mosaic.png`, `selection.json` (diagnostics, historique de la loss pour B), `metrics.json` et
`timing.json`. `scripts/make_figures.py` produit `mosaics.png` (près et loin), `zooms.png`
(3 zones de contour × méthodes) et les courbes `loss_*.png`. `scripts/summarize.py` produit
le tableau markdown.

### Diagnostics de B (dans `selection.json`)

- `hard_loss_b1`, `hard_loss_lab_top1`, `hard_loss_final` : le **même objectif** évalué sur des
  mosaïques discrètes (τ → 0). Si `hard_loss_final.total < hard_loss_b1.total`, l'optimisation
  a trouvé mieux que B1 selon son propre juge.
- `frac_changed_vs_b1` : part des cellules dont la vignette diffère de B1.
- `history` : loss par terme, τ, `mean_max_p` (dureté des choix), `frac_changed`.

## Choix d'implémentation à connaître

- **Recherche top-K exacte** : FAISS (`IndexFlatL2`) s'il est installé, sinon la même recherche
  en PyTorch, sur GPU si disponible (`descriptor.knn: auto | faiss | torch`). Les résultats sont
  identiques. Sur le cluster de l'Alliance, `faiss-cpu` n'est pas installable : c'est PyTorch
  qui est utilisé.
- **`diff.div_norm: cells`** : la pénalité Σ_t relu(u_t − 1)² est divisée par le nombre de
  cellules. Brute, elle vaut environ 10³ au départ contre environ 0,5 pour LPIPS et pilote
  seule l'optimisation. `div_norm: sum` rétablit la formule brute.
- **`diff.lab_scale: 100`** : le terme Lab est un ΔE76 moyen divisé par 100, du même ordre que
  LPIPS. Il est moyenné sur les trois σ.
- **`diff.min_loss_px: 64`** : on ne sous-échantillonne pas sous 64 px de petit côté (AlexNet a
  besoin de place). Pour la grille 60×80 et σ = 2s, le facteur passe donc de 32 à 16.
- **Reinhard dans B** : les candidates sont décalées vers la couleur de leur cellule avant
  l'optimisation, avec le même α = 0.3 que le rendu final. B part ainsi du même rendu que B1.
- **A** compare la vignette **après** son décalage Reinhard, c'est-à-dire ce qui sera affiché.
- **B2** : l'offset est appliqué à la cellule mélangée pendant l'optimisation, puis à la
  vignette 64 px au rendu.

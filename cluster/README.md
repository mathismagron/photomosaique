# Lancer sur le cluster de l'Alliance (Vulcan)

> **Pas encore testé sur le cluster.** Ces scripts reprennent le modèle de `robustcd/cluster/alliance/`,
> qui, lui, fonctionne. Le compte SLURM se passe en ligne de commande (`--account=...`) :
> il n'est écrit en dur nulle part.

Organisation :
- le code est dans `$HOME/photomosaique` (clone git) ;
- l'environnement Python est dans `$HOME/envs/photomosaique` ;
- les données et les résultats sont dans `$SCRATCH/photomosaique/{raw,cache,runs,logs}`.

`$SCRATCH` est purgé après une période d'inactivité. Le cache se reconstruit avec les étapes 3 et 4,
et les résultats se rapatrient avec l'étape 6.

## 1. Code (nœud de connexion)
```bash
cd ~ && git clone <URL du dépôt GitHub> photomosaique     # ou, plus tard : git -C ~/photomosaique pull
```

## 2. Environnement (une seule fois, nœud de connexion)
```bash
bash ~/photomosaique/cluster/setup_env.sh
```
Le script :
- installe les paquets depuis le wheelhouse de l'Alliance, et depuis PyPI seulement pour ceux qui y manquent ;
- pré-télécharge les réseaux LPIPS (AlexNet, VGG), car les nœuds de calcul n'ont pas internet ;
- lance `pytest` : les 38 tests doivent passer.

## 3. Données brutes STL-10 (nœud de connexion, qui a internet)
```bash
mkdir -p $SCRATCH/photomosaique/{raw,logs} && cd $SCRATCH/photomosaique/raw
wget -c http://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz
md5sum stl10_binary.tar.gz          # attendu : 91f7769df0f17e558f3565bffb0c7dfb
tar -xzf stl10_binary.tar.gz
```
Tu peux aussi copier l'archive depuis ton PC :
`scp ~/Projects/photomosaique/data/raw/stl10_binary.tar.gz vulcan:<chemin de $SCRATCH>/photomosaique/raw/`.

## 4. Cache des vignettes (job CPU, ~10 min)
```bash
cd $SCRATCH/photomosaique/logs
sbatch --account=<compte> ~/photomosaique/cluster/build_cache.sbatch --library stl10
```
Le log doit se terminer par
`reload: ... tiles_96 (113000, 96, 96, 3) ... desc (113000, 192) finite=True`.

## 5. Les runs

**Baselines B0 et B1 (J1).** Un seul job traite toutes les images de `data/targets/` :
```bash
cd $SCRATCH/photomosaique/logs
sbatch --account=<compte> ~/photomosaique/cluster/baselines.sbatch
tail -n 30 mosaic-baselines-*.out     # le tableau des résultats est à la fin
```
Pour chaque cible, le job lance d'abord le test rapide (15×20), puis le run complet (60×80). Le
tableau est aussi enregistré dans `$SCRATCH/photomosaique/runs/summary_baselines_<jobid>.md`.

**Toutes les méthodes (B0, B1, A, B, B2)** sur toutes les cibles, avec figures et tableau :
```bash
sbatch --account=<compte> ~/photomosaique/cluster/methods.sbatch
sbatch --account=<compte> --export=ALL,METHODS="b b2" ~/photomosaique/cluster/methods.sbatch data/targets/astronaut.png
```
Les figures sont écrites dans `$SCRATCH/photomosaique/runs/figures_<cible>_<date>/`, et le tableau
dans `summary_methods_<jobid>.md`.

**Un run isolé** (tous les arguments sont transmis à `scripts/run.py`) :
```bash
sbatch --account=<compte> ~/photomosaique/cluster/run.sbatch --config configs/b1.yaml --name b1_K16 --set assign.k=16
sbatch --account=<compte> ~/photomosaique/cluster/run.sbatch --config configs/b.yaml --name b_lab0 --set diff.lambda_lab=0
```

Pour suivre tes jobs : `squeue -u $USER`.

## 6. Rapatrier les résultats sur le PC
```bash
rsync -av vulcan:'$SCRATCH/photomosaique/runs/' ~/Projects/photomosaique/runs/
```

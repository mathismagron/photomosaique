# Lancer sur le cluster de l'Alliance (Vulcan)

Organisation :
- le code est dans `$HOME/photomosaique` (clone git) ;
- l'environnement Python est dans `$HOME/envs/photomosaique` ;
- les données et les résultats sont dans `$SCRATCH/photomosaique/{raw,cache,runs}`.

`$SCRATCH` est purgé après une période d'inactivité. Le cache se reconstruit tout seul :
`submit_all.sh` le refait s'il manque.

## Procédure complète (4 commandes)

Toutes les commandes se lancent sur le **nœud de connexion** (`ssh <user>@vulcan.alliancecan.ca`).

**1. Code** (une fois, puis `git -C ~/photomosaique pull` pour mettre à jour) :
```bash
cd ~ && git clone https://github.com/mathismagron/photomosaique.git photomosaique
```

**2. Environnement** (une fois, environ 10 min, sur le nœud de connexion car il faut internet) :
```bash
bash ~/photomosaique/cluster/setup_env.sh
```
Ce script fait seulement ce qui demande internet : l'installation des paquets et le
téléchargement des poids AlexNet et VGG de LPIPS dans `$HOME/weights/torch`. Il ne calcule rien.
- Le paquet `lpips` du wheelhouse est livré **sans ses poids** (`weights/v0.1/*.pth`). Le script
  les télécharge alors depuis le dépôt officiel (richzhang/PerceptualSimilarity), avec
  vérification sha256, dans `$HOME/weights/torch/lpips/v0.1/`, où le code les cherche.
- Les paquets viennent du wheelhouse de l'Alliance (`pip --no-index`). Seuls `kornia` et `lpips`
  peuvent venir de PyPI s'ils y manquent, car ce sont des paquets Python purs.
- **`faiss-cpu` n'est pas installé** : le wheelhouse ne l'a pas, et PyPI voudrait le compiler
  (erreur `swig`). Le code utilise alors sa recherche exacte en PyTorch, sur GPU. Les résultats
  sont les mêmes : un test le vérifie.
- Si tu avais déjà lancé une version précédente du script, relance-le simplement : il réutilise
  l'environnement existant.

Les vérifications (`pytest`, LPIPS sur GPU, recherche exacte) tournent ensuite sur un **nœud de
calcul**, dans `check_env.sbatch`. `submit_all.sh` soumet ce job en premier. Pour le lancer seul :
`sbatch --account=<compte> ~/photomosaique/cluster/check_env.sbatch` (le log doit finir par `ENV OK`).

**3. Soumission de toute la campagne** :
```bash
bash ~/photomosaique/cluster/submit_all.sh --account=<compte>
```
`<compte>` est ton allocation SLURM (par exemple `def-xxx` ou `aip-xxx`, voir `sshare -U`). Seuls
les téléchargements et les soumissions tournent sur le nœud de connexion ; tout le calcul tourne
dans des jobs. Le script :
0. soumet **`check_env.sbatch`** (GPU, environ 5 min) : tests et vérification GPU. Si ce job
   échoue, rien d'autre ne démarre ;
1. si le cache manque, télécharge STL-10 (2,6 Go, somme md5 vérifiée) sur le nœud de connexion,
   puis soumet **`build_cache.sbatch`** (CPU, environ 10 min) ;
2. soumet **`methods.sbatch` en job array** : une tâche GPU (1 L40S) par image de
   `data/targets/`, soit 9 tâches en parallèle. Chaque tâche lance B0, B1, A, B et B2 : d'abord
   le test rapide 15×20, puis le run complet 60×80, puis les figures de sa cible ;
3. soumet **`collect.sbatch`**, qui démarre quand toutes les tâches sont finies (même en cas
   d'échec de certaines) : tableau des résultats et archives.

Tout ce qui concerne une campagne va dans `$SCRATCH/photomosaique/runs/<date_heure>/` : runs,
figures, logs, tableaux. Le script affiche les identifiants des jobs et le chemin exact.

Pour suivre l'avancement :
```bash
squeue -u $USER
```
```bash
tail -f $SCRATCH/photomosaique/runs/<campagne>/logs/mosaic-methods-<jobid>_0.out
```

**4. Récupération, depuis ton PC** : la fin de `logs/mosaic-collect-<jobid>.out` donne la
commande exacte, par exemple :
```bash
rsync -avP <user>@vulcan.alliancecan.ca:/scratch/<user>/photomosaique/runs/<campagne>_light.tar.gz .
```
```bash
tar -xzf <campagne>_light.tar.gz
```

| Archive | Contenu | Taille |
|---|---|---|
| `<campagne>_light.tar.gz` | `summary.md`, `summary_small.md`, `figures_<cible>/` (mosaïques près et loin, zooms, courbes de loss), `crops/`, json de chaque run, logs | quelques dizaines de Mo |
| `<campagne>_full.tar.gz` | tout, y compris les mosaïques pleine résolution (3840×5120) | environ 1 à 2 Go |

## Variantes

```bash
# seulement certaines méthodes ou certaines options pour tous les runs
METHODS="b1 b b2" bash ~/photomosaique/cluster/submit_all.sh --account=<compte>
EXTRA="diff.lambda_lab=0.5 diff.iters=3000" CAMPAIGN=lab05 bash ~/photomosaique/cluster/submit_all.sh --account=<compte>
# être prévenu par mail à la fin
bash ~/photomosaique/cluster/submit_all.sh --account=<compte> --mail-user=<toi@mail> --mail-type=END,FAIL
# environnement déjà vérifié : sauter le job de vérification
SKIP_CHECK=1 bash ~/photomosaique/cluster/submit_all.sh --account=<compte>
# vérifier ce qui serait soumis, sans rien soumettre
DRY_RUN=1 bash ~/photomosaique/cluster/submit_all.sh --account=<compte>
```

Toute option `sbatch` passée à `submit_all.sh` s'applique aux trois jobs.

Un run isolé (tous les arguments sont transmis à `scripts/run.py`) :
```bash
sbatch --account=<compte> ~/photomosaique/cluster/run.sbatch --config configs/b.yaml --name b_lab0 --set diff.lambda_lab=0
```

Une cible, sans job array :
```bash
sbatch --account=<compte> ~/photomosaique/cluster/methods.sbatch data/targets/astronaut.png
```

## En cas de problème

- **Le job de vérification a échoué** : lis `logs/mosaic-check-<jobid>.out`. Les jobs suivants
  sont annulés automatiquement.
- **Une tâche a échoué** : `grep '^!!!' $SCRATCH/photomosaique/runs/<campagne>/logs/*.out` liste
  les runs en échec. Les autres méthodes et cibles continuent malgré l'échec.
- **Le job du cache a échoué** : les jobs suivants sont annulés automatiquement
  (`--kill-on-invalid-dep`). Supprime `$SCRATCH/photomosaique/cache/stl10` puis relance `submit_all.sh`.
- **Temps dépassé** : chaque tâche du job array a 2 h (estimation : 15 à 30 min sur L40S). Pour
  augmenter : `bash cluster/submit_all.sh --account=<compte> --time=04:00:00`.
- **Job CPU refusé** (si Vulcan exige un GPU pour tout job) : ajoute
  `#SBATCH --gres=gpu:l40s:1` dans `build_cache.sbatch` et `collect.sbatch`.
- **Poids LPIPS introuvables sur le nœud de calcul** (erreur de téléchargement) : relance
  `setup_env.sh` sur le nœud de connexion. Les jobs lisent les poids dans `$HOME/weights/torch`
  (`TORCH_HOME`).
- **GPU non reconnu** : `--gres=gpu:l40s:1` est la syntaxe de Vulcan. Sur un autre cluster,
  adapte la ligne `#SBATCH --gres` de `methods.sbatch` (le code ne suppose rien de NVIDIA).

> Ces scripts n'ont pas encore tourné sur Vulcan. Ils sont testés ici en simulant SLURM
> (soumission à blanc, tâche du job array et job de collecte exécutés à la main sur une petite
> bibliothèque factice). Ils reprennent le modèle de `robustcd/cluster/alliance/`.

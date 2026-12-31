# Recherche de modèles fondés sur les descripteurs — 6 septembre 2026

Cette expérience compare **129 configurations, réparties en cinq familles**, sur le catalogue local de 24 280 parfums. Les hyperparamètres sont choisis sur une validation interne issue du train ; un seul finaliste par famille est ensuite évalué sur la validation officielle. Le modèle BM25 est premier sur la validation interne. Tversky obtient le meilleur NDCG pondéré des cinq finalistes sur la validation officielle. Ces résultats ne démontrent pas une supériorité statistique entre les familles ni une capacité à mesurer la similarité olfactive réelle.

Le [registre de cette sous-campagne](content_search_registry.md) relie les sources de code, les grilles, les preuves et les extensions ultérieures : 665 configurations internes au total pour le contenu, les mélanges, la diffusion et les poids appris des notes, dont les 129 de cette première étude.

## Données et protocole

- Entrée exclusive : `outputs/protocols/scientific_reset_v2/inductive`, chargée avec `load_validation_inputs`.
- Représentation : 1 678 notes atomiques, 3 382 couples couche–note, 84 accords.
- Validation interne : 666 requêtes, issues de 20 % des identités sources positives du train. Toutes les relations incidentes à ces identités sont retirées du sous-train des modèles supervisés. Les modèles de ce rapport n'utilisent aucune relation pour construire leurs représentations.
- Validation officielle : 349 requêtes et 782 relations positives. Toutes les lignes du catalogue sont candidates, après exclusion de la source et de ses alias d'identité. Les ex æquo sont départagés par l'identifiant de parfum.
- Critère de sélection : `weighted_ndcg_at_10`. Les preuves par requête conservent également Hit@10, MRR et les autres métriques du protocole commun.
- Les fréquences de notes et les cooccurrences sont estimées sur le catalogue connu entier, y compris les descripteurs des requêtes. Aucune étiquette de validation ne sert à les calculer.
- Aucun nom, aucune marque, aucun genre, aucune note de communauté ou popularité ne fait partie des entrées des modèles de ce rapport. Aucune nouvelle donnée n'est téléchargée.
- Le fichier final `test.csv` et les anciens embeddings ne sont pas ouverts. Les exports stables ne sont pas modifiés.

## Une erreur de préparation corrigée avant les expériences

Le catalogue exporté contient une colonne `accords`, renseignée pour 24 063 parfums. Le prétraitement historique la remplaçait par une liste vide lorsqu'aucune colonne `mainaccord*` n'était présente. L'erreur a été détectée avant les évaluations de cette campagne et corrigée dans le prétraitement partagé. Le runner de contenu refuse désormais une entrée sans vocabulaire d'accords. Les résultats doivent donc être comparés à des références recalculées avec les accords restaurés ; un gain par rapport à une référence aux accords manquants ne suffirait pas à justifier un nouveau modèle.

Une deuxième différence est volontaire : une note composée, par exemple `orange blossom`, reste une seule variable. La référence TF-IDF historique qui assemble puis découpe du texte par espaces ne conserve pas cette propriété. Il s'agit d'un exemple de tokenisation, pas d'un exemple qualitatif de recommandation.

## Familles explorées

| Famille | Configurations | Principe |
|---|---:|---|
| Cosinus | 33 | Notes atomiques avec ou sans couche, puissance d'IDF, accords ; variantes avec normalisation par vue et rang d'accord. |
| Tversky | 39 | Intersection de notes pondérées, pénalités distinctes pour les notes absentes de la requête et du candidat. Jaccard est inclus. |
| BM25 | 27 | Correspondance lexicale avec IDF, saturation et correction de la longueur de la pyramide. |
| SVD | 18 | Projection latente de 32, 96 ou 256 dimensions ; mélange avec le score exact de contenu. |
| PPMI–SVD | 12 | Embeddings de cooccurrence des descripteurs en 64 ou 160 dimensions, avec ou sans décalage PPMI, puis mélange avec le score exact. |

La première grille de 117 configurations est enregistrée avant son évaluation. Une extension PPMI de 12 configurations est déclarée séparément avant toute consultation de sa validation officielle. Les configurations des cinq finalistes sont gelées après comparaison interne. Aucune configuration de ces cinq familles n'a été ajoutée après lecture de leurs résultats officiels. Les mélanges de scores et leurs extensions de préparation sont étudiés séparément, avec leur historique de développement explicite.

Pour Tversky, si `I` est l'intersection pondérée, `Q` la masse de la requête et `C` celle du candidat, le score est `I / [I + alpha × (Q - I) + beta × (C - I)]`. Les notes sont des présences binaires à l'intérieur de chaque vue, avec un poids global par variable. Les accords pondérés par rang et la normalisation individuelle des vues sont interdits pour cette famille, car ils changeraient l'interprétation en ensemble pondéré.

## Résultats des finalistes

Le tableau est trié par résultat officiel, mais **la configuration de chaque famille est choisie exclusivement sur le score interne**.

| Famille | NDCG pondéré@10 interne | NDCG pondéré@10 officiel | Hit@10 officiel | MRR officiel |
|---|---:|---:|---:|---:|
| tversky | 0.200413 | 0.197286 | 0.329513 | 0.265290 |
| cosine | 0.197816 | 0.193487 | 0.343840 | 0.260787 |
| bm25 | 0.204402 | 0.193478 | 0.335244 | 0.263036 |
| ppmi | 0.197384 | 0.191718 | 0.340974 | 0.259296 |
| svd | 0.197314 | 0.191704 | 0.332378 | 0.260672 |

Le meilleur score interne global appartient à BM25 : 0,204402. Son NDCG pondéré officiel est de 0,193478. Tversky atteint 0,197286 sur la validation officielle, mais son Hit@10 est inférieur à celui du cosinus. Le classement des modèles dépend donc de la métrique et du sous-échantillon ; les écarts officiels ne sont pas présentés comme des progrès confirmés.

Les représentations latentes pures dégradent nettement le classement interne dans cette grille. Les variantes SVD et PPMI retenues conservent une forte part du score exact des notes. Une cooccurrence de notes dans le catalogue n'est pas nécessairement une proximité perceptive : elle peut aussi refléter des conventions de description ou la composition du catalogue.

## Configurations retenues

### content_bm25_46893faa02

```json
{
  "accord_weight": 0.5,
  "b": 0.5,
  "family": "bm25",
  "k1": 1.2,
  "layer_mix": 0.5
}
```

### content_cosine_a974cc5955

```json
{
  "accord_weight": 0.5,
  "family": "cosine",
  "idf_power": 0.5,
  "layer_mix": 0.5
}
```

### content_ppmi_07d2215127

```json
{
  "accord_weight": 0.5,
  "dimensions": 64,
  "family": "ppmi",
  "idf_power": 0.5,
  "layer_mix": 0.0,
  "ppmi_shift": 1.0,
  "semantic_mix": 0.25
}
```

### content_svd_755f98ba04

```json
{
  "accord_weight": 0.5,
  "dimensions": 256,
  "family": "svd",
  "idf_power": 0.5,
  "layer_mix": 0.5,
  "semantic_mix": 0.25
}
```

### content_tversky_8b7edad961

```json
{
  "accord_weight": 0.5,
  "alpha": 1.0,
  "beta": 0.5,
  "family": "tversky",
  "idf_power": 0.5,
  "layer_mix": 0.5
}
```

## Reproduction et fichiers

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python3 scripts/run_content_search.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python3 scripts/run_content_search.py --grid ppmi --output outputs/research_20260906/content/ppmi
python3 -m pytest tests/test_content_models.py -q
```

Les paramètres suffisent à reconstruire chaque modèle avec `build_content_model(catalog, config)`. La décomposition SVD utilise la graine 42. Le catalogue doit être chargé par le même prétraitement et conserver son ordre.

- Grilles : `outputs/research_20260906/content/grid.json` et `content/ppmi/grid.json`.
- Classements internes : `inner_leaderboard.csv` dans chacun de ces dossiers.
- Sélections gelées : `selected_configs.json`.
- Résultats officiels : `validation_finalists.csv`, `finalists.json` et `finalists/<nom>/validation/queries.csv`.
- Matrices des finalistes : `inner_scores.npy` et `validation_scores.npy`, float64, de dimensions `(666, 24280)` et `(349, 24280)`. Les fichiers `*_query_ids.json` donnent l'ordre des lignes ; `catalog_ids.json` donne l'ordre des colonnes. Les scores restent non masqués pour permettre au même évaluateur d'appliquer ses règles d'exclusion.
- Implémentation : `olfactory2vec/experiments/content_models.py` ; runner : `scripts/run_content_search.py`.

Les neuf tests vérifient notamment que les notes composées restent atomiques, que les étiquettes et noms de parfum ne modifient pas les scores, que les scores restent finis pour un parfum vide, et que les pénalités de Tversky respectent leur définition.

## Limites

Le signal supervisant l'évaluation est une similarité déclarée par une communauté. Une paire non annotée peut être pertinente ; le rappel mesuré porte sur les positives connues. La validation officielle contient seulement 349 requêtes et sert à comparer des familles : elle reste une donnée de développement. Le test final reste nécessaire après gel d'une décision de modèle.

Aucune donnée de formule, de molécules, de concentration, d'évolution temporelle sur peau ou de panel sensoriel n'est disponible. Les notes et les accords sont des descripteurs de catalogue. Ces modèles fournissent donc une recherche de similarité de parfums à partir de ces descripteurs ; ils ne permettent pas de revendiquer le meilleur algorithme olfactif au sens général.

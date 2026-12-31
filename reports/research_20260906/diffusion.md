# Diffusion conditionnée par les descripteurs — 6 septembre 2026

Cette dernière famille **ne confirme pas les gains observés en validation interne**. La diffusion sur le graphe de relations train améliore le score interne, mais dégrade le NDCG pondéré@10 officiel de ses deux modèles de départ. Elle ne constitue donc pas une amélioration retenue isolément.

## Hypothèse et protocole

Une requête absente du graphe peut emprunter les relations de parfums proches de sa description. Le modèle commence par un score de catalogue : BM25 pour le régime contenu, ou le mélange transparent à marques normalisées pour le régime métadonnées. Les deux bases sont déjà fixées à partir de leurs sélections internes.

Pour chaque requête, les 10, 30 ou 100 meilleurs parfums parmi les seuls sommets du graphe train deviennent des graines. La source et tous ses alias d'identité sont exclus de ces graines. Leur poids est proportionnel au score initial. Une étape de propagation transfère cette masse sur les voisins positifs ; une branche négative peut retirer du score. Les relations utilisent `edge_weight` et sont symétrisées. Les contributions de relations réciproques s'additionnent. Chaque matrice est normalisée par la masse sortante ; une correction du degré positif de la cible peut s'appliquer avec une puissance de 0, 0,5 ou 1.

Le score est :

`(1 - mix) × base + mix × (diffusion_positive - pénalité × diffusion_négative)`

La base et les deux diffusions sont divisées séparément par leur maximum positif pour chaque requête. Les valeurs sont finies, y compris lorsqu'une diffusion est vide. La grille fixe `mix` à 0,05, 0,15 ou 0,35 et la pénalité négative à 0 ou 0,1. Elle contient **108 configurations** : deux bases, trois nombres de graines, trois puissances de degré, trois mélanges et deux pénalités.

Cette famille est proposée après les campagnes de contenu et de mélanges transparents. Sa grille est figée dans `grid.json` avant ses scores internes. Aucun réglage ne dépend de sa validation officielle.

- Pour les 666 requêtes internes, le graphe utilise exclusivement `inner_train` : 7 441 relations positives et 12 775 négatives, couvrant 9 713 lignes du catalogue.
- Après gel d'un finaliste par base, le graphe est reconstruit sur `train` complet pour les 349 requêtes officielles : 10 598 relations positives et 17 453 négatives, couvrant 11 449 lignes du catalogue.
- Les identités des requêtes évaluées sont absentes de tous les sommets d'entraînement de leur graphe. Cette propriété est vérifiée explicitement pour les deux splits.
- La construction refuse une table portant des lignes avec `split` différent de `train`. Les listes complètes de sommets utilisés, comptes de relations et empreintes des colonnes de supervision sont enregistrés dans `inner_graph_provenance.json` et `validation_graph_provenance.json`.
- Le fichier de test final et les embeddings historiques ne sont pas ouverts. Les exports stables restent inchangés.

## Résultats des deux finalistes

| Base | NDCG pondéré@10 interne | NDCG pondéré@10 officiel | Hit@10 officiel | MRR officiel |
|---|---:|---:|---:|---:|
| content | 0.222354 | 0.185969 | 0.332378 | 0.246254 |
| metadata | 0.278179 | 0.212682 | 0.401146 | 0.266871 |

La base BM25 seule obtient 0,204402 en interne et 0,193478 en officiel. Sa diffusion passe à 0,222354 en interne, puis descend à 0,185969 en officiel. Le mélange transparent normalisé obtient 0,260483 en interne et 0,228449 en officiel ; sa diffusion atteint 0,278179 en interne mais seulement 0,212682 en officiel. Le décalage entre sélection interne et évaluation officielle apparaît donc dans les deux régimes.

Les configurations choisies retiennent une correction de degré nulle et une pénalité négative nulle. Elles utilisent 100 graines pour BM25, 10 pour le mélange de métadonnées, et 15 % de diffusion dans les deux cas. La grille ne fournit pas d'argument pour ajouter la branche de votes négatifs à ces finalistes.

Ces résultats peuvent refléter la variabilité du graphe, le nombre limité de requêtes ou un choix interne insuffisamment robuste. Ils ne permettent pas d'identifier une cause unique. Les cibles absentes du train ne reçoivent pas de contribution collaborative ; leur classement dépend du score de départ. La diffusion apporte aussi un signal de présence et de connectivité dans les annotations, qui ne doit pas être interprété comme une mesure sensorielle.

## Modèles et vérifications

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python3 scripts/run_graph_diffusion_search.py
python3 -m pytest tests/test_graph_diffusion.py tests/test_content_models.py tests/test_transparent_hybrid.py -q
```

Chaque dossier `finalists/<nom>/` contient :

- `model.pkl`, utilisant le graphe train complet, pour reproduire la validation officielle ;
- `inner_model.pkl`, utilisant le graphe interne, pour reproduire les scores internes sans introduire les relations tenues à l'écart ;
- `config.json`, les matrices `inner_scores.npy` et `validation_scores.npy`, leurs identifiants de requête et les métriques officielles par requête.

Les colonnes suivent `catalog_ids.json`. Les lignes sont triées par identifiant de requête, comme les matrices destinées à l'ensemble. Les matrices ont 24 280 colonnes et respectivement 666 ou 349 lignes. Toutes leurs valeurs sont finies. Les modèles rechargés reproduisent exactement les scores enregistrés sur des requêtes réparties dans chaque split.

Les **17 tests** des modules de contenu, de mélange et de diffusion passent. Les tests de diffusion vérifient le transfert depuis une requête sans arête, le sens de la pénalité négative, la stabilité de la grille, la protection des identités alias et le rejet des relations de validation à l'ajustement.

## Limites générales

Le signal cible est une similarité déclarée par une communauté, avec des annotations incomplètes. Une paire inconnue peut être pertinente. Le protocole reste inductif vis-à-vis des identités sources et des relations de supervision ; les descripteurs du catalogue complet sont connus. Aucune formule, molécule, concentration, évolution sur peau ou mesure de panel sensoriel n'est disponible. Cette famille reste une expérience de recherche de similarité de parfums, sans preuve d'une supériorité olfactive générale.

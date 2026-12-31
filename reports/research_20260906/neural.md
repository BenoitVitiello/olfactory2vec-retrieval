# Recherche neuronale du 6 septembre 2026

Recherche en développement. Dix configurations ont été fixées dans `search_plan.json` avant les évaluations internes. Le choix utilise exclusivement un sous-ensemble de validation construit à partir du train v2. Aucun test final ni embedding historique n'est utilisé.

Les notes composées restent des tokens entiers. Les caractéristiques combinent notes globales, notes par étage et, selon la configuration, accords. Le TF-IDF et la projection SVD sont ajustés sur le catalogue connu, avec une graine de base fixe de 42. Le protocole reste inductif vis-à-vis des relations supervisées.

Un encodeur résiduel linéaire ou MLP apprend avec une perte contrastive multi-positive. Les alias et positifs connus, dans les deux directions, sont exclus des négatifs ; les relations explicitement négatives sont échantillonnées et pondérées. Des relations inconnues du mini-lot restent des négatifs implicites, avec un risque résiduel de faux négatifs.

Le score final mélange cosinus lexical exact et cosinus appris. Une pénalité limite l'écart à la base lexicale. Les accords sont des tokens dans cette même représentation : aucune perte d'alignement d'une vue d'accords séparée n'est utilisée.

## Validation interne

| name | weighted_ndcg_at_10 | hit_at_10 | mrr |
| --- | ---: | ---: | ---: |
| linear_notes_accords_e4_m25 | 0.196072 | 0.384384 | 0.295843 |
| linear_notes_accords_e4_m50 | 0.192985 | 0.379880 | 0.293971 |
| mlp_notes_accords_e4_m25 | 0.192834 | 0.379880 | 0.293756 |
| linear_notes_accords_e12_m25 | 0.192808 | 0.381381 | 0.291771 |
| mlp_notes_accords_e12_m25 | 0.191385 | 0.373874 | 0.288533 |
| linear_notes_accords_e12_m50 | 0.190413 | 0.376877 | 0.292925 |
| mlp_notes_accords_e4_m50 | 0.190241 | 0.378378 | 0.290660 |
| linear_notes_e8_m50 | 0.187971 | 0.375375 | 0.287510 |
| mlp_notes_accords_e12_m50 | 0.187097 | 0.369369 | 0.286582 |
| mlp_notes_e8_m50 | 0.185346 | 0.364865 | 0.283690 |

Finalistes choisis avant validation officielle : linear_notes_accords_e4_m25, mlp_notes_accords_e4_m25.

## Validation officielle des finalistes

Chaque finaliste est réentraîné sur toutes les relations train v2 avec les graines 42, 7 et 2026 prévues à l'avance. Les hyperparamètres et le nombre d'époques ne sont pas révisés après ces résultats.

| name | weighted_ndcg_at_10 | hit_at_10 | mrr |
| --- | ---: | ---: | ---: |
| linear_notes_accords_e4_m25_seed42 | 0.192161 | 0.338109 | 0.266189 |
| linear_notes_accords_e4_m25_seed7 | 0.193370 | 0.340974 | 0.268172 |
| linear_notes_accords_e4_m25_seed2026 | 0.192857 | 0.343840 | 0.267095 |
| mlp_notes_accords_e4_m25_seed42 | 0.191922 | 0.343840 | 0.261917 |
| mlp_notes_accords_e4_m25_seed7 | 0.196541 | 0.340974 | 0.266769 |
| mlp_notes_accords_e4_m25_seed2026 | 0.193714 | 0.338109 | 0.265160 |

linear : NDCG@10 pondérée moyenne 0.192796, écart-type entre graines 0.000607 (n=3).

mlp : NDCG@10 pondérée moyenne 0.194059, écart-type entre graines 0.002329 (n=3).

## Limites et artefacts

Les modèles, vocabulaires, IDF, projections SVD, poids et historiques restent dans `outputs/research_20260906/neural/`. Le chargement reconstruit les embeddings depuis les poids et vérifie leur accord avec les vecteurs sauvegardés. Les résultats par requête et leurs empreintes accompagnent chaque évaluation.

Ces résultats restent de validation et ne prouvent pas une proximité sensorielle objective. Les données ne comportent pas de formules, de structures moléculaires, de concentrations, de mesures de drydown ou de panel sensoriel. La recherche utilise les métadonnées déjà présentes ; leurs droits de redistribution restent non vérifiés.

## Moyenne des trois graines

Agrégation fixée : moyenne arithmétique des scores des graines 42, 7 et 2026, sans choix de la meilleure graine. Les ensembles internes utilisent exclusivement des modèles ajustés sur `inner_train`. Les ensembles de validation utilisent les réentraînements sur `train`.

| Partition | Architecture | NDCG@10 pondérée | Hit@10 | MRR |
| --- | --- | ---: | ---: | ---: |
| inner | linear | 0.196205 | 0.382883 | 0.296714 |
| inner | mlp | 0.194590 | 0.381381 | 0.295020 |
| validation | linear | 0.193489 | 0.340974 | 0.268351 |
| validation | mlp | 0.195444 | 0.340974 | 0.267122 |

## Comparaison à la référence corrigée

La référence est `metadata_composite_restored`, après restauration des accords dans le prétraitement. Les différences ci-dessous comparent chaque moyenne de graines à cette même référence sur les 349 requêtes officielles de validation. Intervalles bootstrap appariés à 95 %, 2 000 réplications, graine 42. Aucun paramètre ne dépend de cette comparaison.

| Architecture | Mesure | Différence | Intervalle à 95 % |
| --- | --- | ---: | --- |
| linear | weighted_ndcg_at_10 | -0.026784 | [-0.047715, -0.007036] |
| linear | hit_at_10 | -0.042980 | [-0.080229, -0.008596] |
| linear | mrr | -0.016773 | [-0.041517, 0.007807] |
| mlp | weighted_ndcg_at_10 | -0.024830 | [-0.046055, -0.005643] |
| mlp | hit_at_10 | -0.042980 | [-0.080229, -0.008596] |
| mlp | mrr | -0.018002 | [-0.043184, 0.006774] |

## Vérification et reproduction

Les 20 jeux de résultats de cette famille ont leurs empreintes vérifiées, ainsi que les moyennes recalculées depuis les requêtes. Les matrices de scores portent leurs identifiants de lignes et de colonnes. Les douze tests des modules neuronal et token passent. Les quatre fichiers d’export stable conservent leurs empreintes initiales ; le test final n’a pas été lu.

Pour une nouvelle exécution, utiliser un autre répertoire afin de conserver les preuves existantes :

```bash
python scripts/run_neural_search.py \
  --output outputs/research_20260906/neural_rerun \
  --report reports/research_20260906/neural_rerun.md
```

Les sources exactes du lancement conservé sont copiées dans son répertoire `source_snapshot/`. Les sorties sont en développement et utilisent les données locales déjà présentes.

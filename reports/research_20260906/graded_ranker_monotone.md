# LambdaRank gradué avec contraintes monotones

L’ajout des contraintes modifie peu les scores internes. Sur validation officielle, il diminue la NDCG pondérée du régime metadata et augmente celle du régime name. Les intervalles des différences face aux modèles gradués libres incluent zéro : cette petite extension ne montre pas d’amélioration nette due aux contraintes.

Cette extension teste un écart précis entre la perte et la mesure de retrieval. Le LambdaRank binaire attribuait le même gain à toutes les relations positives, avec un poids d’apprentissage égal à la racine du poids de relation. La NDCG pondérée tient compte de ces poids de relation.

Deux configurations ont été gelées : metadata et name, avec 15 feuilles, min_leaf=80 et L2=10. Les gains gradués et les contraintes monotones avaient chacun progressé séparément sur la validation interne ; cette extension teste leur combinaison. Les mêmes similarités que dans l’extension binaire sont contraintes à être croissantes, ainsi que same_brand et same_gender. Les effectifs, disponibilités, notes moyennes et popularités restent libres. Chaque régime est évalué comme finaliste préannoncé, sans autre recherche interne. Les paramètres restants sont inchangés : 250 arbres, pas de 0,05, fraction de colonnes de 0,9, troncature à 15, graine 42 et deux threads. Il n’y a pas d’arrêt anticipé sur validation.

Les grades entiers indexent les gains positifs triés, calculés comme le carré du poids fourni par le sampler. Ce calcul retrouve edge_weight car aucun poids positif ne dépasse son seuil de clipping. Le poids d’apprentissage de chaque positif est ramené à 1 pour éviter un double comptage ; les poids des négatifs observés et des paires inconnues restent inchangés. Les gains représentent la force du signal communautaire, pas une intensité olfactive mesurée.

Le régime metadata emploie notes, accords et métadonnées, sans caractéristique de nom. Le régime name ajoute des similarités entre noms de produits : son éventuel avantage peut venir des familles commerciales. Les paires inconnues restent susceptibles de faux négatifs. Le calcul du gradient utilise des candidats échantillonnés ; il n’optimise donc pas directement la NDCG sur les 24 280 lignes du catalogue.

## Validation interne

Les 666 requêtes internes proviennent de train uniquement. Toutes les relations incidentes aux identités retenues ont été retirées de l’entraînement. Le vocabulaire des descripteurs utilise le catalogue connu. Les deux configurations sont évaluées comme finalistes préannoncés ; il n’y a qu’une configuration par régime.

| Configuration | NDCG@10 pondérée | Hit@10 | MRR |
| --- | ---: | ---: | ---: |
| graded_metadata_monotone_15 | 0.263928 | 0.487988 | 0.381032 |
| graded_name_monotone_15 | 0.306016 | 0.548048 | 0.428995 |

## Validation officielle

Les deux finalistes sont réentraînés sur train complet puis évalués une fois sur les 349 requêtes officielles. Ces résultats n’ont pas servi à modifier la grille.

| Finaliste | NDCG@10 pondérée | Hit@10 | MRR |
| --- | ---: | ---: | ---: |
| graded_metadata_monotone_15 | 0.234048 | 0.415473 | 0.288105 |
| graded_name_monotone_15 | 0.252354 | 0.469914 | 0.307480 |

Différences appariées face à la référence composite avec accords restaurés. Intervalles bootstrap à 95 %, 2 000 réplications, graine 42 ; ils ne corrigent pas la multiplicité de la campagne de développement.

| Finaliste | Mesure | Différence | Intervalle à 95 % |
| --- | --- | ---: | --- |
| graded_metadata_monotone_15 | weighted_ndcg_at_10 | +0.013775 | [-0.002675, +0.030267] |
| graded_metadata_monotone_15 | hit_at_10 | +0.031519 | [+0.005731, +0.057307] |
| graded_metadata_monotone_15 | mrr | +0.002981 | [-0.021512, +0.027436] |
| graded_name_monotone_15 | weighted_ndcg_at_10 | +0.032080 | [+0.008178, +0.057272] |
| graded_name_monotone_15 | hit_at_10 | +0.085960 | [+0.048711, +0.120344] |
| graded_name_monotone_15 | mrr | +0.022357 | [-0.009856, +0.055534] |

## Effet de l’ajout des contraintes

Les différences ci-dessous comparent chaque modèle au gradué de même taille sans contraintes. Elles utilisent les mêmes requêtes, le même bootstrap et ne servent pas à réviser les paramètres.

| Régime | Split | Différence de NDCG@10 pondérée | Intervalle à 95 % |
| --- | --- | ---: | --- |
| metadata | inner | +0.001091 | [−0.003863, +0.006387] |
| name | inner | +0.000655 | [−0.004648, +0.005623] |
| metadata | validation | −0.005149 | [−0.012139, +0.001707] |
| name | validation | +0.004718 | [−0.001883, +0.011018] |

Face aux variantes binaires libres, les différences officielles sont également incertaines : −0.006492 pour metadata et −0.003762 pour name, avec des intervalles qui incluent zéro. Les signaux favorables observés séparément sur inner ne s’additionnent donc pas de façon claire sur validation.

## Reproduction et limites

Les quatre sorties de cette extension ont leurs empreintes et moyennes par requête vérifiées. Trois prédictions complètes par modèle sont identiques bit à bit après rechargement du pickle. Les gains ont été reconstruits depuis les seules relations de fit ; aucune identité de requête évaluée n’apparaît parmi leurs extrémités. Les six tests du module passent, dont les contrôles de monotonie et de provenance. Les exports stables sont inchangés.

Ces vérifications et comparaisons sont conservées dans `outputs/research_20260906/graded_ranker/monotone_extension/qa.json`. Les versions de Python et des bibliothèques sont enregistrées dans `runtime_versions.json`. La commande suivante refait les vérifications sans entraînement et sans lecture du test final :

```bash
python outputs/research_20260906/graded_ranker/source_snapshot/qa_and_compare.py \
  outputs/research_20260906/graded_ranker/monotone_extension
```

Chaque configuration interne et chaque finaliste officiel conserve son modèle autonome model.pkl, ses gains, ses résultats par requête et une matrice de scores float64. query_ids.json et perfume_ids.json donnent l’ordre exact des lignes et des colonnes. Les empreintes des modèles, scores et preuves sont enregistrées. Les identités et relations utilisées pour les deux entraînements sont dans fitting_provenance/.

Les sources exactes du lancement sont copiées dans source_snapshot/. Pour une nouvelle exécution, utiliser un autre répertoire afin de conserver les preuves existantes :

```bash
python scripts/run_graded_ranker_search.py --monotone-extension \
  --output outputs/research_20260906/graded_ranker_rerun \
  --report reports/research_20260906/graded_ranker_rerun.md
```

Une seule graine est utilisée ; cette comparaison ne mesure pas la variabilité entre réentraînements. Aucun test final, embedding historique ou jeu de données externe n’a été utilisé. Les votes restent une supervision indirecte, sans formule, structure moléculaire, concentration, mesure de drydown ni panel sensoriel. Les droits de redistribution des données locales restent non vérifiés.

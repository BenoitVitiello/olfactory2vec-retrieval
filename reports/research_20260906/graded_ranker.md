# LambdaRank à pertinence graduée

Les gains gradués améliorent les quatre scores internes face aux variantes binaires équivalentes. Cette progression ne se retrouve pas sur la validation officielle : les deux finalistes restent légèrement derrière leurs références binaires. L’expérience permet donc de mieux faire correspondre la perte à la métrique, sans établir un gain de généralisation.

Cette extension teste un écart précis entre la perte et la mesure de retrieval. Le LambdaRank binaire attribuait le même gain à toutes les relations positives, avec un poids d’apprentissage égal à la racine du poids de relation. La NDCG pondérée tient compte de ces poids de relation.

La grille de quatre configurations a été gelée avant les résultats : metadata ou name, puis 15 feuilles (min_leaf=80, L2=10) ou 31 feuilles (min_leaf=120, L2=30). Les autres paramètres du LambdaRank précédent sont conservés : 250 arbres, pas de 0,05, fraction de colonnes de 0,9, troncature à 15, graine 42 et deux threads. Il n’y a pas d’arrêt anticipé sur validation.

Les grades entiers indexent les gains positifs triés, calculés comme le carré du poids fourni par le sampler. Ce calcul retrouve edge_weight car aucun poids positif ne dépasse son seuil de clipping. Le poids d’apprentissage de chaque positif est ramené à 1 pour éviter un double comptage ; les poids des négatifs observés et des paires inconnues restent inchangés. Les gains représentent la force du signal communautaire, pas une intensité olfactive mesurée.

Le régime metadata emploie notes, accords et métadonnées, sans caractéristique de nom. Le régime name ajoute des similarités entre noms de produits : son éventuel avantage peut venir des familles commerciales. Les paires inconnues restent susceptibles de faux négatifs. Le calcul du gradient utilise des candidats échantillonnés ; il n’optimise donc pas directement la NDCG sur les 24 280 lignes du catalogue.

## Validation interne

Les 666 requêtes internes proviennent de train uniquement. Toutes les relations incidentes aux identités retenues ont été retirées de l’entraînement. Le vocabulaire des descripteurs utilise le catalogue connu. Un finaliste par régime est choisi sur la NDCG@10 pondérée interne.

| Configuration | NDCG@10 pondérée | Hit@10 | MRR |
| --- | ---: | ---: | ---: |
| graded_metadata_15 | 0.262838 | 0.495495 | 0.378741 |
| graded_metadata_31 | 0.252279 | 0.469970 | 0.362573 |
| graded_name_15 | 0.305361 | 0.548048 | 0.434292 |
| graded_name_31 | 0.293762 | 0.542042 | 0.414119 |

## Validation officielle

Les deux finalistes sont réentraînés sur train complet puis évalués une fois sur les 349 requêtes officielles. Ces résultats n’ont pas servi à modifier la grille.

| Finaliste | NDCG@10 pondérée | Hit@10 | MRR |
| --- | ---: | ---: | ---: |
| graded_metadata_15 | 0.239197 | 0.412607 | 0.297352 |
| graded_name_15 | 0.247636 | 0.449857 | 0.303732 |

Différences appariées face à la référence composite avec accords restaurés. Intervalles bootstrap à 95 %, 2 000 réplications, graine 42 ; ils ne corrigent pas la multiplicité de la campagne de développement.

| Finaliste | Mesure | Différence | Intervalle à 95 % |
| --- | --- | ---: | --- |
| graded_metadata_15 | weighted_ndcg_at_10 | +0.018924 | [+0.001526, +0.037468] |
| graded_metadata_15 | hit_at_10 | +0.028653 | [+0.005731, +0.051576] |
| graded_metadata_15 | mrr | +0.012228 | [-0.012327, +0.036532] |
| graded_name_15 | weighted_ndcg_at_10 | +0.027362 | [+0.004556, +0.051694] |
| graded_name_15 | hit_at_10 | +0.065903 | [+0.031519, +0.100287] |
| graded_name_15 | mrr | +0.018608 | [-0.013301, +0.052714] |

## Comparaison au LambdaRank binaire

Cette lecture utilise les résultats déjà conservés des variantes binaires équivalentes. Elle ne modifie ni les finalistes ni leurs paramètres. Les différences sont calculées requête par requête sur la NDCG@10 pondérée ; les intervalles suivent le même bootstrap que ci-dessus.

| Régime | Split | Binaire | Gradué | Différence gradué − binaire | Intervalle à 95 % |
| --- | --- | ---: | ---: | ---: | --- |
| metadata, 15 feuilles | inner | 0.249260 | 0.262838 | +0.013578 | [+0.006369, +0.021386] |
| name, 15 feuilles | inner | 0.291599 | 0.305361 | +0.013762 | [+0.006521, +0.020981] |
| metadata, 15 feuilles | validation | 0.240540 | 0.239197 | −0.001342 | [−0.013389, +0.010215] |
| name, 15 feuilles | validation | 0.256115 | 0.247636 | −0.008479 | [−0.017828, +0.000522] |

Les intervalles officiels incluent zéro. Ils ne permettent pas de conclure à une amélioration face aux versions binaires ; ils ne prouvent pas non plus leur équivalence.

## Reproduction et limites

Les six sorties ont passé les contrôles d’empreintes et de moyennes par requête. Trois vecteurs de scores par modèle ont été recalculés depuis les pickles, avec égalité bit à bit. Les gains ont été reconstruits depuis les seules relations de fit et aucune identité des requêtes évaluées n’apparaît parmi leurs extrémités. Les quatre exports stables sont inchangés. Les cinq tests de cette première grille passent ; le détail de la QA est dans `outputs/research_20260906/graded_ranker/qa.json`.

Après la déduplication déjà pratiquée par le sampler commun, l’entraînement interne emploie 677 niveaux positifs et l’entraînement complet 832. Les 834 valeurs positives présentes dans train avant ce traitement ne sont donc pas toutes conservées comme niveaux distincts. Les paires et leur traitement sont identiques à ceux du modèle binaire.

Chaque configuration interne et chaque finaliste officiel conserve son modèle autonome model.pkl, ses gains, ses résultats par requête et une matrice de scores float64. query_ids.json et perfume_ids.json donnent l’ordre exact des lignes et des colonnes. Les empreintes des modèles, scores et preuves sont enregistrées. Les identités et relations utilisées pour les deux entraînements sont dans fitting_provenance/.

Les sources exactes du lancement sont copiées dans source_snapshot/. Pour une nouvelle exécution, utiliser un autre répertoire afin de conserver les preuves existantes :

```bash
python scripts/run_graded_ranker_search.py \
  --output outputs/research_20260906/graded_ranker_rerun \
  --report reports/research_20260906/graded_ranker_rerun.md
```

Une seule graine est utilisée ; cette comparaison ne mesure pas la variabilité entre réentraînements. Aucun test final, embedding historique ou jeu de données externe n’a été utilisé. Les votes restent une supervision indirecte, sans formule, structure moléculaire, concentration, mesure de drydown ni panel sensoriel. Les droits de redistribution des données locales restent non vérifiés.

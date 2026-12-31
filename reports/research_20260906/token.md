# Apprentissage de tokens de notes et d'accords

Huit configurations ont été fixées avant leurs résultats internes : DeepSets et Transformer, 8 ou 20 époques, contribution apprise de 0,25 ou 0,50 au score lexical. La validation interne provient uniquement des relations train v2, avec exclusion des identités retenues et de toutes leurs relations incidentes.

Les embeddings de tokens sont appris depuis une initialisation aléatoire. Une note composée est un token entier, partagé entre les étages de la pyramide. Les accords utilisent un espace de noms distinct. DeepSets transforme les tokens puis agrège séparément les quatre champs. Le Transformer comporte deux couches de dimension 64 et quatre têtes, avec embeddings d'étage et sans position arbitraire à l'intérieur d'un étage.

La séquence est limitée à 48 tokens : un token CLS, jusqu'à 12 notes par étage et 11 accords. 106 parfums ont au moins un champ tronqué ; les tokens d'IDF le plus élevé sont retenus, sans supposer de concentration. L'IDF et le vocabulaire utilisent le catalogue connu.

La supervision emploie les relations positives d'entraînement et les négatifs explicitement retenus, avec une perte contrastive multi-positive et un échantillonnage équilibré entre identités sources. Les alias, conflits et positifs connus dans les deux directions sont masqués parmi les négatifs. Les relations non observées utilisées comme négatifs implicites peuvent encore contenir des faux négatifs.

Le score est un mélange fixé de cosinus lexical exact et de cosinus de l'embedding appris. Le réseau n'utilise ni la projection SVD, ni les embeddings historiques, ni une donnée externe. Les vues d'accords ne font pas l'objet d'une perte d'alignement indépendante.

## Validation interne

| Modèle | NDCG@10 pondérée | Hit@10 | MRR |
| --- | ---: | ---: | ---: |
| deepsets_e8_m25 | 0.189583 | 0.385886 | 0.286559 |
| deepsets_e8_m50 | 0.179862 | 0.367868 | 0.275689 |
| deepsets_e20_m25 | 0.183755 | 0.376877 | 0.278789 |
| deepsets_e20_m50 | 0.175511 | 0.360360 | 0.267834 |
| transformer_e8_m25 | 0.193822 | 0.385886 | 0.296234 |
| transformer_e8_m50 | 0.188147 | 0.375375 | 0.287584 |
| transformer_e20_m25 | 0.188112 | 0.372372 | 0.288976 |
| transformer_e20_m50 | 0.181818 | 0.355856 | 0.280557 |

Finalistes choisis sur la NDCG@10 pondérée interne : deepsets_e8_m25, transformer_e8_m25.

## Validation officielle

Chaque finaliste est réentraîné sur toutes les relations train avec la graine 42. Le nombre d'époques et le mélange restent ceux retenus en interne. Aucun réglage ne suit ces scores de validation.

| Modèle | NDCG@10 pondérée | Hit@10 | MRR |
| --- | ---: | ---: | ---: |
| deepsets_e8_m25 | 0.188695 | 0.340974 | 0.253446 |
| transformer_e8_m25 | 0.189592 | 0.338109 | 0.255390 |

## Portée

Les modèles et leurs états sont sauvegardés dans `outputs/research_20260906/token/`, avec les tokens, IDF, résultats par requête et empreintes des sources. Le test final reste fermé. Cette comparaison de développement utilise une seule graine pour les finalistes token ; elle ne quantifie donc pas l'incertitude entre réentraînements.

Les votes sont un signal communautaire indirect. Le projet ne dispose pas de formules, de structures moléculaires, de concentrations, de mesures de drydown ou de panel sensoriel. Les droits de redistribution des données locales restent non vérifiés.

## Comparaison à la référence corrigée

Différences appariées face à `metadata_composite_restored`, avec accords restaurés, sur les 349 requêtes officielles. Intervalles bootstrap à 95 %, 2 000 réplications, graine 42. Cette analyse ne sert pas à réviser les modèles.

| Architecture | Mesure | Différence | Intervalle à 95 % |
| --- | --- | ---: | --- |
| deepsets | weighted_ndcg_at_10 | -0.031579 | [-0.052752, -0.011535] |
| deepsets | hit_at_10 | -0.042980 | [-0.083095, -0.005731] |
| deepsets | mrr | -0.031677 | [-0.056624, -0.008693] |
| transformer | weighted_ndcg_at_10 | -0.030682 | [-0.051897, -0.010993] |
| transformer | hit_at_10 | -0.045845 | [-0.083166, -0.008596] |
| transformer | mrr | -0.029734 | [-0.055421, -0.005522] |

## Vérification et reproduction

Les 10 jeux de résultats de cette famille ont leurs empreintes vérifiées, ainsi que les moyennes recalculées depuis les requêtes. Les matrices de scores portent leurs identifiants de lignes et de colonnes. Les douze tests des modules neuronal et token passent. Les quatre fichiers d’export stable conservent leurs empreintes initiales ; le test final n’a pas été lu.

Pour une nouvelle exécution, utiliser un autre répertoire afin de conserver les preuves existantes :

```bash
python scripts/run_token_search.py \
  --output outputs/research_20260906/token_rerun \
  --report reports/research_20260906/token_rerun.md
```

Les sources exactes du lancement conservé sont copiées dans son répertoire `source_snapshot/`. Les sorties sont en développement et utilisent les données locales déjà présentes.

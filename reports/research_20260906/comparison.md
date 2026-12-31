# Comparatif enregistré de la campagne

Les hyperparamètres de chaque ligne sont choisis sur la sélection interne. La validation compare les finalistes ; ses intervalles restent descriptifs après la comparaison de plusieurs familles. Seule une confirmation indépendante, réalisée après le gel du candidat, permet de conclure à une amélioration sur le test.

| Modèle | Informations | NDCG interne | NDCG validation | Hit@10 | MRR | Delta et IC 95 % |
|---|---|---:|---:|---:|---:|---|
| Fusion avec noms | notes, métadonnées, graphe et noms | 0.3309 | 0.2618 | 0.4499 | 0.3262 | +0.0415 [+0.0216 ; +0.0629] |
| LambdaRank avec noms | notes, métadonnées et noms | 0.2916 | 0.2561 | 0.4327 | 0.3254 | +0.0358 [+0.0125 ; +0.0601] |
| LambdaRank gradué monotone avec noms | notes, métadonnées et noms | 0.3060 | 0.2524 | 0.4699 | 0.3075 | +0.0321 [+0.0080 ; +0.0565] |
| LambdaRank gradué avec noms | notes, métadonnées et noms | 0.3054 | 0.2476 | 0.4499 | 0.3037 | +0.0274 [+0.0045 ; +0.0512] |
| Fusion sans noms | notes, métadonnées et graphe | 0.2870 | 0.2422 | 0.4183 | 0.3048 | +0.0219 [+0.0087 ; +0.0367] |
| LambdaRank monotone | notes et métadonnées | 0.2553 | 0.2421 | 0.4155 | 0.3005 | +0.0219 [+0.0062 ; +0.0381] |
| LambdaRank — métadonnées | métadonnées | 0.2493 | 0.2405 | 0.3983 | 0.3027 | +0.0203 [+0.0048 ; +0.0369] |
| LambdaRank gradué | notes et métadonnées | 0.2628 | 0.2392 | 0.4126 | 0.2974 | +0.0189 [+0.0015 ; +0.0368] |
| LambdaRank gradué monotone | notes et métadonnées | 0.2639 | 0.2340 | 0.4155 | 0.2881 | +0.0138 [-0.0029 ; +0.0309] |
| Composite ajusté | métadonnées | 0.2582 | 0.2284 | 0.4011 | 0.2940 | +0.0082 [-0.0007 ; +0.0177] |
| Composite normalisé | métadonnées | 0.2605 | 0.2284 | 0.4011 | 0.2940 | +0.0082 [-0.0007 ; +0.0177] |
| Poids appris + métadonnées | métadonnées | 0.2615 | 0.2244 | 0.3926 | 0.2907 | +0.0041 [-0.0058 ; +0.0144] |
| LambdaRank + degrés du graphe | métadonnées et graphe | 0.2438 | 0.2218 | 0.3811 | 0.2790 | +0.0015 [-0.0139 ; +0.0166] |
| Référence corrigée | métadonnées | 0.2472 | 0.2203 | 0.3840 | 0.2851 | +0.0000 [+0.0000 ; +0.0000] |
| Diffusion + métadonnées | métadonnées et graphe | 0.2782 | 0.2127 | 0.4011 | 0.2669 | -0.0076 [-0.0188 ; +0.0033] |
| Composite de contenu | notes et accords | 0.2109 | 0.1980 | 0.3381 | 0.2684 | -0.0223 [-0.0418 ; -0.0031] |
| Poids appris par note | notes et accords | 0.2063 | 0.1980 | 0.3381 | 0.2694 | -0.0223 [-0.0423 ; -0.0025] |
| Tversky pondéré | notes et accords | 0.2004 | 0.1973 | 0.3295 | 0.2653 | -0.0230 [-0.0431 ; -0.0033] |
| MLP résiduel (3 graines) | notes et accords | 0.1946 | 0.1954 | 0.3410 | 0.2671 | -0.0248 [-0.0447 ; -0.0051] |
| Encodeur linéaire (3 graines) | notes et accords | 0.1962 | 0.1935 | 0.3410 | 0.2684 | -0.0268 [-0.0469 ; -0.0068] |
| Cosinus atomique | notes et accords | 0.1978 | 0.1935 | 0.3438 | 0.2608 | -0.0268 [-0.0457 ; -0.0076] |
| BM25 atomique | notes et accords | 0.2044 | 0.1935 | 0.3352 | 0.2630 | -0.0268 [-0.0467 ; -0.0066] |
| Transfert ridge | notes, accords et graphe | 0.1996 | 0.1922 | 0.3352 | 0.2615 | -0.0281 [-0.0465 ; -0.0092] |
| Cooccurrences PPMI | notes et accords | 0.1974 | 0.1917 | 0.3410 | 0.2593 | -0.0286 [-0.0482 ; -0.0089] |
| SVD du contenu | notes et accords | 0.1973 | 0.1917 | 0.3324 | 0.2607 | -0.0286 [-0.0479 ; -0.0088] |
| Transformer de notes | notes et accords | 0.1938 | 0.1896 | 0.3381 | 0.2554 | -0.0307 [-0.0506 ; -0.0112] |
| DeepSets de notes | notes et accords | 0.1896 | 0.1887 | 0.3410 | 0.2534 | -0.0316 [-0.0523 ; -0.0114] |
| Diffusion + contenu | notes, accords et graphe | 0.2224 | 0.1860 | 0.3324 | 0.2463 | -0.0343 [-0.0547 ; -0.0148] |
| LambdaRank — notes | notes | 0.1818 | 0.1797 | 0.3181 | 0.2444 | -0.0405 [-0.0606 ; -0.0206] |
| Jaccard par étage | notes | 0.1685 | 0.1698 | 0.3066 | 0.2290 | -0.0505 [-0.0709 ; -0.0306] |
| TF-IDF historique | notes | 0.1742 | 0.1651 | 0.3066 | 0.2359 | -0.0552 [-0.0759 ; -0.0350] |

![Comparaison des modèles](validation_comparison.png)

Le score porte sur des rapprochements communautaires. Les termes « métadonnées » et « noms » signalent des informations commerciales susceptibles de faciliter le classement. Ces résultats ne mesurent pas directement la perception olfactive.

## Sources locales

- Référence : `outputs/research_20260906/baselines/metadata_composite_restored/validation/queries.csv`.
- Registre explicite : `reports/research_20260906/model_registry.json`.
- Les chemins des preuves par modèle figurent dans `model_comparison.csv`.
- Les empreintes des tables lues figurent dans `comparison_evidence.json`.

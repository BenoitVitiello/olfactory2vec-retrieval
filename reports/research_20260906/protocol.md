# Campagne de recherche du 6 septembre 2026

Objectif : obtenir une amélioration mesurée de la recherche de parfums similaires sur le catalogue local. La cible reste le signal communautaire ; il n'existe pas de données de préférences individuelles ou de mesures sensorielles permettant de valider une recommandation personnelle d'odeur.

## Sélection et confirmation

Les 349 requêtes de validation et le test final proviennent du protocole inductif v2. Pour éviter de choisir chaque hyperparamètre sur cette validation, 20 % des identités requêtes du train sont réservées à une sélection interne déterministe (graine 20260906). Toutes les relations incidentes à ces identités sont retirées du train interne, y compris dans le sens inverse. Le catalogue de métadonnées reste connu, comme dans v2. La sélection interne contient 666 requêtes ; le train interne conserve 20 216 lignes, dont 7 441 positives.

Les grilles de chaque famille sont écrites avant leur exécution. Les hyperparamètres utilisent la NDCG@10 pondérée interne. Les finalistes sont réentraînés sur le train complet, puis évalués sur la validation officielle. Les mélanges éventuels sont choisis sur les scores internes. Le nombre d'essais, leurs échecs et les ablations sont conservés.

Une amélioration admissible devra dépasser la référence corrigée sur la NDCG@10 pondérée, avec un intervalle bootstrap apparié à 95 % strictement positif sur validation et sans baisse ponctuelle de Hit@10 ni de MRR. Le candidat, ses paramètres et ses fichiers seront figés avant toute confirmation finale. Le test final ne servira qu'à une comparaison unique du candidat figé et des références. Si la confirmation échoue, le résultat sera rapporté tel quel ; aucun nouveau réglage ne sera fait sur ce test.

## Familles étudiées

- Contenu : TF-IDF à notes composées atomiques, Jaccard/Tversky avec IDF, BM25, SVD et cooccurrence PPMI.
- Classement supervisé de paires : régression logistique, arbres, boosting et LambdaRank ; ablations notes seules, métadonnées et noms commerciaux.
- Apprentissage métrique : encodeurs Siamese linéaires et MLP résiduels, supervision contrastive, masquage des positifs connus et négatifs explicitement observés.
- Associations de graphe transférées aux descripteurs : régression régularisée vers les profils de voisins, variante avec négatifs observés, combinaison avec le contenu.
- Combinaisons de finalistes : pondérations fixées par les résultats internes, puis validation indépendante des hyperparamètres.

Des modèles supplémentaires pourront être testés sur le train interne si les diagnostics le justifient. Toute extension sera enregistrée avant ses résultats, avec sa motivation. Aucune recherche finie ne couvre toutes les architectures possibles.

## Correction de données constatée

Le catalogue brut possède des accords pour 24 063 des 24 280 fiches. `preprocess_perfumes` les effaçait lorsqu'il ne trouvait pas les anciennes colonnes `mainaccord1` à `mainaccord5`. Ce défaut est corrigé avec des tests de conservation et d'idempotence. Les anciennes expériences v2 restent conservées comme observations historiques avec accords perdus. Les références sont recalculées avec les accords restaurés ; les gains des nouveaux modèles sont comparés à ces références corrigées.

La correction concerne la lecture des données existantes. Aucune source externe, aucun embedding historique contaminé ni aucun poids préentraîné externe n'entre dans les nouveaux modèles.

## Références méthodologiques

La famille de classement par arbres s'appuie sur le principe de LambdaMART, décrit dans [From RankNet to LambdaRank to LambdaMART](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/). Les méthodes de propagation de graphe sont examinées au regard de [LightGCN](https://arxiv.org/abs/2002.02126). Ces références motivent des familles ; leurs résultats publiés ne sont pas transposés à ce jeu de données.

Le graphe disponible relie des parfums à des parfums, et les requêtes inductives n'ont pas de relation d'entraînement. Un modèle purement collaboratif sans accès au contenu ne peut donc pas être présenté comme solution générale à ce protocole. Les expériences de transfert combinent contenu et relations d'entraînement.

Les exports stables et les sorties historiques sont conservés. Les nouvelles expériences restent marquées développement jusqu'à une révision source figée. Les limites demeurent : aucune formule, molécule, concentration, mesure d'évolution sur peau ou donnée de panel sensoriel.

## Extensions enregistrées pendant la campagne

La recherche n'a pas été entièrement fixée avant le premier résultat : des extensions ont été décidées à partir des diagnostics, puis chacune a gelé sa grille avant ses propres essais. Les hyperparamètres de ces extensions restent sélectionnés sur les mêmes requêtes internes, jamais sur le test.

- Les composites explorent des poids non négatifs sur les scores de contenu et les métadonnées. Une répétition normalise les marques et le public indiqué.
- La diffusion transfère une requête de contenu à travers les seules relations d'entraînement. Le classement par degrés utilise des degrés calculés sans la relation observée à prédire.
- Les encodeurs DeepSets et Transformer apprennent directement à partir des tokens de notes et de leur étage.
- La pondération explicite des notes ajuste un coefficient par descripteur partagé, sans compression préalable.
- Deux extensions du classement examinent les contraintes monotones et les candidats non annotés difficiles, pondérés plus faiblement.
- Un raffinement LambdaRank compare une pertinence graduée à l'objectif binaire. Les gains proviennent exclusivement des poids positifs d'entraînement ; une configuration est retenue par régime d'informations avant la validation.

Deux essais supplémentaires combinent les gains gradués et les contraintes monotones, avec les paramètres des variantes à 15 feuilles retenues en interne. Leur plan distinct a été fixé avant leurs résultats ; ils ne modifient pas les quatre essais gradués initiaux. Le catalogue et les relations restent identiques.

Les mélanges finaux incluent les finalistes de chaque famille et régime, y compris ceux ayant régressé sur validation. Le composite avec marques brutes, redondant avec sa version normalisée, est écarté au profit de cette dernière. Une référence canonique est incluse. Les poids de chaque paire sont 0,25/0,75, 0,50/0,50 ou 0,75/0,25, avec une normalisation min-max ou une fusion de rangs RRF60. Les scores isolés sont aussi candidats. Une extension gloutonne ajoute un troisième composant à la meilleure paire interne de chaque régime, avec un poids de 0,10, 0,25 ou 0,50. Un seul finaliste par régime d'accès aux noms commerciaux est évalué sur validation. Le plan de l'ensemble, les empreintes des entrées et le nombre de configurations uniques sont enregistrés avant/pendant ces étapes explicites.

Les 666 requêtes internes représentent 663 identités et les 349 requêtes officielles représentent 347 identités. La métrique principale et son bootstrap portent sur les requêtes, conformément au protocole v2. Une analyse complémentaire par identité permet de vérifier l'effet de ces rares doublons de requêtes ; elle ne remplace pas le critère principal après observation des scores.

## Sources complémentaires des architectures

L'agrégation des notes par DeepSets reprend le principe de représentation d'un ensemble invariant à l'ordre des éléments, étudié par [Zaheer et al., *Deep Sets* (2017)](https://arxiv.org/abs/1703.06114). L'encodeur à attention utilise une adaptation réduite du mécanisme de Transformer de [Vaswani et al., *Attention Is All You Need* (2017)](https://arxiv.org/abs/1706.03762), appliquée ici à des notes de catalogue. Aucun résultat publié de ces travaux n'est présenté comme un résultat sur les parfums.

Le raffinement gradué utilise les gains associés aux étiquettes entières documentés dans [LightGBM 4.6.0, paramètres de classement](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#label_gain). La version réellement utilisée est conservée dans `runtime.json`. Les documents externes servent de références méthodologiques ; aucune donnée ni aucun poids de modèle externe n'est importé dans les expériences.

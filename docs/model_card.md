# Fiche du moteur de recommandation Olfactory2Vec

Cette fiche décrit `ensemble_2779`, retenu dans la campagne commencée le 6 septembre 2026. Son amélioration face à la référence composite corrigée est confirmée sur le test local réservé de 360 requêtes. Le reçu final (fichier local `outputs/research_20260906/final_confirmation/confirmation.json`) conserve ce résultat ; `outputs/recommender/selection.json` définit le modèle effectivement installé, ses empreintes et son statut de service.

## Usage prévu et cible

Le moteur propose des voisins d'un parfum déjà présent dans le catalogue. Il sert à explorer des rapprochements communautaires, à comparer des recommandations et à consulter les notes communes dans une démonstration locale destinée aux amateurs de parfums.

La cible mesurée est le **signal de similarité communautaire** des relations `reminds_me`. Elle ne correspond ni à une distance sensorielle contrôlée ni aux préférences d'une personne. Le système ne dispose pas d'un historique individuel permettant de valider une recommandation personnalisée.

L'interface reçoit un identifiant du catalogue et un nombre de résultats. Elle classe les autres fiches après exclusion de l'identité de la requête, départage les égalités par identifiant et peut limiter les résultats aux autres marques. Les sorties comprennent le rang, l'identifiant, le nom, la marque, le score et les notes ou accords communs. Le score ordonne les résultats : ce n'est pas une probabilité de satisfaction. Les éléments communs affichés ne décrivent pas à eux seuls tous les facteurs du score.

## Données et représentations

Le catalogue comprend **24 280 fiches pour 24 057 identités**. Les modèles utilisent, selon leur famille, les notes de tête, de cœur et de fond, les accords, la marque, le public indiqué, l'année, les évaluations communautaires et les noms commerciaux. Les représentations atomiques conservent une note composée de plusieurs mots comme une unité entière. Certaines variables regroupent les notes ; d'autres distinguent les couples étage–note.

Les listes parsées non vides couvrent 24 274 fiches pour la tête, 24 273 pour le cœur, 24 275 pour le fond et 24 063 pour les accords. Ces nombres proviennent du [profil des données](../reports/research_20260906/data_profile.json). Le comptage historique de champs non vides avait une autre définition.

Les accords étaient déjà présents localement : un défaut de prétraitement les effaçait lors de la lecture du catalogue exporté. La correction du 6 septembre les conserve. La référence composite corrigée atteint **0,220274 de NDCG@10 pondérée sur validation** ; les anciens résultats avec accords perdus ne servent pas de référence principale à la campagne.

Les fichiers utilisés pour la recherche sont `catalog.csv`, `train.csv` et `val.csv` du protocole inductif v2 local. Aucune nouvelle collecte, aucun poids préentraîné externe et aucun embedding historique n'entrent dans les nouveaux modèles. Les descriptions de tout le catalogue connu peuvent servir aux statistiques non supervisées. Voir la [description des données](data_statement.md) pour la provenance, les absences et les droits de réutilisation restant à établir.

## Méthodes étudiées et composition du moteur

La campagne comprend **799 configurations individuelles et 2 111 configurations de fusion, soit 2 910 configurations**, contrôles et extensions compris. Elle a comparé 28 finalistes et 3 références sur validation officielle. Ces nombres ne désignent pas autant d'architectures distinctes. Les méthodes comprennent comparaisons de descripteurs, BM25, SVD et PPMI, composites explicites, régression, arbres et LambdaRank, encodeurs linéaires et MLP, DeepSets, Transformer, transfert ridge, diffusion du graphe et coefficients appris par note. Voir le [registre individuel](../reports/research_20260906/search_inventory.csv) et les comptes de fusion (fichier local `outputs/research_20260906/ensemble/search_counts.json`).

La recherche d'ensemble disposait de **26 composants candidats**. Elle a comparé des modèles seuls, des paires et des triples construits à partir des meilleures paires internes, avec normalisation des scores ou fusion de rangs déclarée à l'avance. Les périmètres avec et sans noms commerciaux ont été séparés ; « sans noms » peut encore inclure la marque et d'autres métadonnées.

Le moteur final associe **75 % de LambdaRank gradué avec noms commerciaux** (`graded_name_15`) et **25 % d'un composite descriptif et de métadonnées avec diffusion du graphe** (`diffusion_metadata_8bb4d80857`). Chaque branche est normalisée en min–max par requête avant la somme pondérée. La diffusion pèse 0,15 à l'intérieur de la seconde branche. Ces deux composants et leurs poids sont fixés dans la configuration retenue (fichier local `outputs/research_20260906/ensemble/finalists/ensemble_2779/config.json`).

Les jugements positifs et négatifs observés sont distingués des paires non jugées employées par certains apprentissages. Une paire non jugée peut être pertinente. Les classeurs de paires la pondèrent plus faiblement ; les modèles contrastifs utilisent aussi des négatifs implicites de mini-lot. La sélection de paires difficiles peut utiliser la marque même pour une branche dont le score n'a pas de variable de marque. Les positifs connus du train et leurs relations inverses sont protégés des négatifs échantillonnés, sans consulter les labels réservés.

## Évaluation et confirmation

| Étape | Population | Usage |
|---|---|---|
| Validation interne | 666 requêtes, 663 identités | Réglages à partir du train officiel ; toutes les relations incidentes aux identités réservées sont retirées du train interne |
| Validation officielle | 349 requêtes, 347 identités | Comparaison des finalistes après réentraînement des modèles supervisés sur le train officiel |
| Test final | 360 requêtes | Confirmation unique du candidat figé ; aucun nouveau réglage ni nouvelle sélection après ouverture |

Chaque évaluation classe tous les candidats admissibles du catalogue, sans sous-échantillonnage, après exclusion de l'identité de la requête. L'induction porte sur l'absence d'historique relationnel des requêtes ; elle ne mesure pas l'arrivée d'une fiche inconnue de toute la préparation descriptive.

La mesure principale est la moyenne par requête de la NDCG@10 pondérée. Hit@10 et MRR complètent le classement. Une réponse non annotée ne reçoit pas de gain, ce qui ne démontre pas sa dissemblance sensorielle. Les intervalles de validation ne corrigent pas les nombreuses comparaisons de la campagne ; une analyse complémentaire par identité ne change pas le critère principal.

Avant confirmation, le candidat doit dépasser la référence corrigée avec un intervalle bootstrap apparié à 95 % du gain de NDCG strictement positif, sans baisse ponctuelle de Hit@10 ni de MRR. Le gel lie le modèle, le catalogue, les preuves et les sources. La confirmation écrit un reçu et interdit une seconde ouverture pour cette sélection. Les procédures et limites sont détaillées dans le [protocole](../reports/research_20260906/protocol.md) et le [rapport de campagne](../reports/research_20260906/report.md).

### Résultats du candidat figé

Sur les 349 requêtes de validation, le candidat atteint 0,261786 de NDCG@10 pondérée contre 0,220274 pour la référence corrigée. La confirmation unique fournit ensuite :

| Test local, 360 requêtes | `ensemble_2779` | Composite corrigé | Écart absolu |
|---|---:|---:|---:|
| NDCG@10 pondérée | 0,286243 | 0,236426 | +0,049817 |
| Hit@10 | 0,497222 | 0,422222 | +0,075000 |
| MRR | 0,342839 | 0,301596 | +0,041243 |

Le gain relatif de NDCG est de **21,1 %** ; celui de Hit@10 est de **7,5 points de pourcentage**. L'intervalle bootstrap apparié à 95 % du delta de NDCG est `[+0,026396 ; +0,073403]`, avec 5 000 tirages et la graine 42. Le reçu (fichier local `outputs/research_20260906/final_confirmation/confirmation.json`) porte `confirmed_improvement: true` et `test_uses: 1`. Les artefacts restent marqués `development_only: true`.

Cette confirmation porte sur les références prévues. Le gain de validation face au meilleur arbre individuel est seulement de +0,005670, avec un intervalle `[−0,003981 ; +0,016328]` : il n'établit pas une supériorité de la fusion sur cet arbre. Le test n'a pas comparé tous les finalistes, et aucune sélection supplémentaire ne découle de ses résultats.

## Inférence, compatibilité et artefacts

Le service vérifie les empreintes du modèle et du catalogue ainsi que l'ordre des identifiants. Le programme d'installation reproduit les preuves de validation avant d'enregistrer une nouvelle sélection. Les modèles et leurs tableaux de scores sont conservés sous `outputs/research_20260906/` ; le pointeur local du service reste distinct des exports historiques.

La coexistence native de LightGBM et PyTorch a provoqué des erreurs sur la machine de recherche. Les finalistes LambdaRank destinés à l'inférence sont donc convertis en arbres évalués avec NumPy. La conversion conserve les modèles originaux, n'effectue aucun apprentissage et exige l'égalité exacte des scores sur les 349 requêtes de validation et les 24 280 candidats, puis la reproduction des métriques. Les fichiers `numpy_rankers/<nom>/conversion.json` conservent les vérifications et empreintes. Une conversion partielle est refusée lors de la préparation des ensembles.

Les versions directes de dépendances figurent dans [`requirements-research.lock`](../requirements-research.lock). Ce relevé ne verrouille pas toutes les dépendances transitives. Les commandes de reproduction et le parcours `make research-summary` / `make notebook-research` sont décrits dans [reproductibilité](reproducibility.md).

## Limites et erreurs attendues

Les listes de notes omettent les proportions et les interactions des ingrédients. Deux listes proches peuvent correspondre à des impressions différentes ; deux descriptions éloignées peuvent désigner des impressions proches. Le projet ne contient pas de formules, de données moléculaires, de concentrations, de mesures de drydown ni de panel sensoriel.

Les annotations sont incomplètes et peuvent favoriser les références connues, les gammes et les variantes d'une même marque. Les noms commerciaux, marques, dates et nombres d'avis peuvent capturer ces habitudes de comparaison. Une bonne performance sur ces labels ne démontre pas une meilleure fidélité à l'odeur réelle ni une supériorité universelle sur les autres méthodes.

Le moteur n'est pas validé pour reconstruire une formule, prévoir une tenue sur peau, évaluer un ingrédient ou recommander à partir de préférences individuelles. La présence d'une démonstration locale ne signifie pas qu'un site public est déployé. TODO : établir les droits des données et des sorties dérivées avant une diffusion publique.

## Modèles et exports historiques

Les candidats v2 du 27 août 2026, leurs configurations et leurs résultats avant correction des accords restent documentés dans le [rapport de décision historique](../reports/scientific_reset_v2/validation_decision_development.md), le [premier notebook](../notebooks/01_retrieval_study.ipynb) et la [carte du projet](project_map.md). Ils ne définissent pas l'architecture du moteur de cette campagne.

Le contrat suivant reste conservé :

```text
outputs/embeddings/perfume_embeddings.npy
outputs/embeddings/perfume_metadata.csv
outputs/embeddings/note_embeddings.npy
outputs/embeddings/note_metadata.csv
```

Ces vecteurs historiques restent exclus de la nouvelle recherche en raison d'un risque de contamination d'évaluation non résolu. Leur conservation et la vérification de leur format ne valent pas validation de leur provenance d'entraînement.

# Olfactory2Vec : étude de recherche de parfums similaires

Rapport de projet personnel · Résultats historiques du 27 août, contextualisés le 6 septembre 2026

## Résumé

Ce projet compare des méthodes de classement de parfums à partir de pyramides de notes et de rapprochements communautaires. Dans les expériences historiques du 27 août 2026, sur les 349 requêtes de la validation principale, le score composite de métadonnées obtient 0,204724 de NDCG@10 pondérée. Le meilleur candidat entraîné atteint 0,141040. Ces résultats historiques ne justifiaient donc pas de remplacer cette référence par un encodeur appris.

Le résultat change dans le diagnostic sur un catalogue avec historique relationnel : le candidat utilisant le graphe atteint 0,230445, contre 0,179312 pour la référence. Ces expériences évaluent des populations et des conditions différentes. Elles ne démontrent ni une mesure directe de l'odeur, ni la supériorité générale d'une architecture.

Les chiffres proviennent des validations locales du 27 août 2026. Lors de la première révision académique, avant la correction décrite ci-dessous, les deux références inductives ont été réévaluées et leurs fichiers étaient identiques aux sorties conservées. La [table avec empreintes](validation_summary.csv) conserve ces preuves historiques ; le [notebook](../../notebooks/01_retrieval_study.ipynb) présente le parcours d'étude.

**Mise à jour du 6 septembre 2026.** Une erreur de prétraitement effaçait les accords déjà présents dans le catalogue. Après correction, la même référence composite atteint **0,220274** de NDCG@10 pondérée sur la validation inductive. Le tableau historique de ce rapport n'est pas réécrit : la [nouvelle campagne](../research_20260906/protocol.md) distingue la correction des données et l'apport de chaque méthode. Ses hyperparamètres sont sélectionnés sur un sous-ensemble interne du train, puis ses finalistes sont évalués sur la validation officielle. Le test final reste fermé pendant cette recherche.

## Question et données

L'objectif est de retrouver, pour un parfum donné, d'autres parfums associés par les utilisateurs. La cible est un lien communautaire observé. L'absence de lien ne signifie pas une différence sensorielle : un parfum peu connu peut simplement recevoir peu de votes.

Le catalogue local contient 24 280 fiches, regroupées en 24 057 identités par le protocole. Chaque fiche fournit une pyramide de notes ; certaines contiennent une année, un public commercial et des avis. L'audit compte 71 006 lignes directionnelles de relations avant les exclusions du protocole. Ces effectifs viennent de l'[audit des partitions](../scientific_reset_v2/protocol_audit_development.md).

La colonne `accords` du catalogue v2 contient des informations pour **24 063 des 24 280 fiches**. L'ancien prétraitement les remplaçait par une liste vide lorsqu'il ne trouvait pas les colonnes `mainaccord*`, d'où la couverture nulle inscrite dans les audits historiques. L'erreur est corrigée le 6 septembre ; ce n'était pas une absence dans les données sources. Les architectures historiques nommées `note_accord` ont été évaluées avec cette vue perdue et leurs résultats ne permettent pas d'en mesurer l'utilité. Les notes ne renseignent pas les concentrations ni l'évolution du parfum après application.

La [description des données](../../docs/data_statement.md) distingue les fichiers nécessaires pour reproduire les validations de ceux qui manquent pour refaire toute la collecte. Aucun nouveau jeu de données n'a été ajouté. Les droits de redistribution restent à établir.

## Méthodes

### Références explicites

Pour deux fiches i et j, le Jaccard pondéré est le rapport entre la somme des intersections pondérées et la somme des unions pondérées des notes par étage :

```text
J(i, j) = somme_l [w_l × |notes_i,l ∩ notes_j,l|]
          / somme_l [w_l × |notes_i,l ∪ notes_j,l|]

w_tête = 0,25 ; w_cœur = 0,35 ; w_fond = 0,40
```

Les poids sont fixés par le modèle. Ils ne mesurent pas la durée de présence d'une note sur la peau. Le notebook recalcule le score avec des ensembles Python et vérifie son égalité avec la version matricielle sur le catalogue complet, pour une requête choisie par ordre d'identifiant. Deux ensembles vides donnent un score nul.

La référence composite ajoute le Jaccard des accords, l'égalité de marque et de public commercial, la proximité des années et la note moyenne normalisée des avis :

```text
score = 0,50 × notes + 0,18 × accords + 0,12 × même_marque
        + 0,08 × même_public + 0,07 × proximité_années + 0,05 × avis
```

La proximité des années décroît linéairement jusqu'à un écart de 50 ans. Une année absente contribue zéro. Les avis absents sont imputés par la médiane du catalogue avant normalisation min-max. Le nombre d'avis n'intervient pas dans ce dernier terme. Les accords absents contribuent zéro, sans redistribution de leur poids. Les égalités entre valeurs textuelles manquantes restent une limite de la formule historique.

La seconde référence historique emploie TF-IDF sur les notes par étage, puis un produit scalaire entre vecteurs normalisés. Son découpage se fait par espaces : les notes composées ne sont pas toutes conservées comme tokens uniques. Les scores du tableau restent ceux de cette tokenisation. La campagne du 6 septembre compare des représentations à notes atomiques dans une [étude de contenu séparée](../research_20260906/content.md).

### Candidats appris

Les deux candidats v2 utilisent des représentations de notes par étage et des vues prévues pour les accords. Le second ajoute une vue graphe construite à partir des relations d'entraînement, avec un masque de disponibilité. Leur apprentissage contrastif rapproche des paires positives et utilise des négatifs dans les lots. L'architecture et la boucle d'apprentissage sont dans [models/multiview](../../models/multiview/) et [training/scientific_reset.py](../../olfactory2vec/training/scientific_reset.py).

La configuration partagée fixe notamment une dimension latente de 256, des lots de 512, un taux d'apprentissage de 0,001 et un maximum de 12 époques, avec arrêt anticipé. Les paramètres exacts sont enregistrés dans la [configuration v2](../../configs/scientific_reset_v2.yaml). Les relations négatives explicites conservées ne sont pas utilisées directement par cette version de l'entraînement.

### Protocole et incertitude

Le protocole principal exclut des relations supervisées d'entraînement les identités qui servent de requêtes à la validation. Il reste inductif au sens relationnel : le catalogue de métadonnées est connu et peut participer au vocabulaire, à TF-IDF et à l'alignement des vues. L'arrivée d'un parfum entièrement inconnu n'est pas évaluée ici.

Le diagnostic transductif conserve des identités communes au catalogue, mais place chaque relation non orientée et sa réciproque dans une seule partition. Il retire du classement les positifs d'entraînement connus. Dans les deux protocoles, les alias de la requête sont exclus et les égalités de score sont départagées par identifiant de parfum.

Hit@10 mesure la présence d'au moins un positif dans les dix premiers résultats. Le MRR utilise l'inverse du rang du premier positif. Le NDCG@10 pondéré utilise les pertinences des liens positifs, normalisées par requête, et un rabais logarithmique avec le rang. Les métriques sont ensuite moyennées par requête. La [définition exécutable](../../olfactory2vec/evaluation/scientific_reset_metrics.py) précise les conventions.

Les intervalles de la décision v2 proviennent d'un bootstrap apparié des requêtes, avec 2 000 réplications et une graine de 42. Ils ne couvrent pas l'incertitude liée au choix du catalogue ou aux biais de collecte. La sélection se fait sur la validation ; le test final n'est pas utilisé pour chercher un résultat favorable.

## Résultats

Validation inductive historique du 27 août 2026, avant correction des accords : 349 requêtes, catalogue de 24 280 lignes.

| Méthode admissible | NDCG@10 pondérée | Hit@10 | MRR |
| --- | ---: | ---: | ---: |
| Métadonnées composites | 0,204724 | 0,361032 | 0,268747 |
| TF-IDF des notes par étage | 0,165067 | 0,306590 | 0,235870 |
| Encodeur sans graphe | 0,141040 | 0,257880 | 0,192689 |
| Encodeur avec graphe masqué | 0,099373 | 0,180516 | 0,136093 |

Le meilleur candidat appris est derrière la référence de 0,063684 en NDCG@10 pondérée. L'intervalle bootstrap à 95 % de la différence candidat moins référence est [−0,088272 ; −0,042232]. Le notebook recalcule cet intervalle à partir des résultats par requête.

Dans le diagnostic transductif, les 1 109 requêtes donnent 0,230445 au modèle avec graphe, contre 0,179312 à la référence composite. La [décision complète](../scientific_reset_v2/validation_decision_development.md) précise la dépendance à la couverture du graphe : 7 950 fiches sur 24 280 ont cette vue, et la performance baisse sur les requêtes sans graphe.

L'export historique d'embeddings obtient des valeurs élevées dans les contrôles v2. Sa provenance ne permet cependant pas d'établir l'exclusion des relations réservées à l'évaluation. Il est exclu de la sélection ; ces valeurs ne constituent pas des performances valides du modèle.

## Discussion et choix pour la démonstration

La référence composite était le choix de départ le mieux étayé pour la première démo locale. Sa performance peut venir de raccourcis comme la marque ou les avis. Le mode « notes déclarées seulement » permet d'examiner ce qui reste lorsque le classement se limite au recouvrement des notes. Aucun des deux modes ne prédit les préférences personnelles d'un visiteur. Une éventuelle évolution du modèle doit s'appuyer sur les preuves distinctes de la nouvelle campagne.

La révision du code corrige un écart entre la démo et le benchmark : le score nommé `metadata_composite` utilisait auparavant un terme de popularité dans la démo. Il utilise maintenant le même terme de note moyenne que la référence v2, avec un test d'égalité des deux calculs. Les classements de démonstration résolvent les égalités de façon stable et n'affichent plus la requête comme son propre voisin lorsque le catalogue ne contient qu'une fiche.

Le calcul scientifique des métriques prépare une seule fois les identifiants et groupes d'identité. Il obtient les rangs exacts des positifs par comptage, sans construire un tableau trié de tout le catalogue pour chaque requête. Ce changement conserve les métriques et les règles de filtrage. Sa vérification avait reproduit les sorties historiques avant correction du prétraitement ; la restauration des accords modifie ensuite les entrées et le résultat du composite.

Les deux premiers points de la suite initialement envisagée sont désormais traités : l'erreur d'accords est identifiée et les notes composées sont conservées dans les nouvelles représentations. Les essais de contenu, de mélanges et de diffusion de graphe sont documentés dans le [registre de cette sous-campagne](../research_20260906/content_search_registry.md). Les modèles appris sont suivis dans les autres rapports de recherche. Ces nouvelles mesures ne remplacent pas rétrospectivement les chiffres du 27 août.

## Reproduction et limites de vérification

`make summary` contrôle les empreintes des dix validations et leurs moyennes par requête. Il vérifie aussi la comparabilité des identifiants de requêtes et des effectifs de candidats et positifs. Quatre manifestes historiques de candidats n'explicitent pas leur politique de candidats ; leur périmètre observé et leur référence au protocole sont contrôlés, mais une politique absente ne peut pas être comparée indépendamment.

`make validate-v2` réévalue uniquement les deux références inductives dans un dossier distinct des sorties historiques. Avec le code corrigé, les accords sont conservés : il ne faut plus attendre l'égalité du score composite avec les sorties du 27 août. `make notebook` exécute toutes les cellules dans une session IPython locale et enregistre les sorties. Ce mode évite les ports locaux d'un noyau Jupyter, indisponibles lors de la première vérification. L'exécution avec un noyau Jupyter séparé n'avait pas été vérifiée dans cette révision.

L'installation utilise [pyproject.toml](../../pyproject.toml). Le [fichier de versions v2](../../requirements-v2.lock) décrit les dépendances directes historiques, sans verrouillage complet des dépendances transitives. Les instructions sont dans [reproductibilité](../../docs/reproducibility.md).

L'export stable conserve ses quatre fichiers et leurs empreintes. Les données locales ne sont pas jointes à un clone du code. Il manque les formules, les données moléculaires, les concentrations, le suivi de l'évolution sur peau et un panel sensoriel. Ce rapport peut servir à présenter une étude expérimentale avec ses limites ; il ne justifie pas l'affirmation d'un « meilleur algorithme olfactif ».

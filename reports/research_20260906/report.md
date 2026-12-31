# Olfactory2Vec — Recherche et sélection d’un modèle

Le modèle retenu améliore la recherche de similarité communautaire sur le test réservé : **0,2862 de NDCG@10 pondérée contre 0,2364**, soit **+21,1 %**, sur **360 requêtes**. L’intervalle apparié à 95 % du gain est [+0,0264 ; +0,0734]. Hit@10 et MRR progressent également. Le test a été ouvert une seule fois, après gel du candidat, sans nouvel entraînement ni réglage ensuite.

La campagne a commencé le 6 septembre et sa confirmation a été enregistrée le 7 septembre 2026. Elle comprend **2 910 configurations** : 799 réglages individuels et 2 111 fusions uniques. Trente et un finalistes et références figurent dans la comparaison officielle ; ce nombre ne représente pas 31 architectures distinctes.

## Résultat final et choix du modèle

| Test réservé, 360 requêtes | NDCG@10 pondérée | Hit@10 | MRR |
|---|---:|---:|---:|
| Référence composite corrigée | 0.236426 | 0.422222 | 0.301596 |
| Modèle retenu : `ensemble_2779` | **0.286243** | **0.497222** | **0.342839** |
| TF-IDF historique par étage | 0.154826 | 0.283333 | 0.219525 |

| Différence face à la référence corrigée | Moyenne | Intervalle apparié à 95 % |
|---|---:|---|
| NDCG pondérée | +0.049817 | [+0.026396 ; +0.073403] |
| Hit@10 | +0.075000 | [+0.041667 ; +0.108333] |
| MRR | +0.041243 | [+0.010753 ; +0.071026] |

Les intervalles utilisent 5 000 tirages bootstrap appariés, graine 42, sur les mêmes requêtes pour les deux systèmes. Ils décrivent l’incertitude de cette comparaison locale, sans mesurer toutes les sources de biais des données.

![Comparaison appariée sur le test réservé](confirmation_comparison.png)

Le modèle combine **75 % de LambdaRank gradué avec noms commerciaux** et **25 % d’un composite descriptif et de métadonnées avec diffusion du graphe d’entraînement**, après normalisation min-max de chaque score par requête. Cette seconde branche mélange elle-même contenu et diffusion avec un coefficient de diffusion de 0,15, à partir de dix voisins descriptifs. Les poids des branches ne sont pas des mesures d’importance causale.

Il est retenu pour la plus forte moyenne de validation parmi les candidats satisfaisant les critères prévus : 0,261786 contre 0,220274 pour la référence corrigée. Son avance sur le meilleur arbre individuel avec noms est plus modeste : +0,005670, intervalle [-0,003981 ; +0,016328]. La supériorité de la fusion sur cet arbre n’est donc pas établie par la validation. Le test final confirme le gain sur les références prévues ; il ne compare pas de nouveau tous les finalistes.

Les [poids et résultats de fusion](ensemble.md), la [décision de sélection](selection_decision.json), le gel du candidat (fichier local `outputs/research_20260906/final_confirmation/selection.json`) et le reçu de confirmation (fichier local `outputs/research_20260906/final_confirmation/confirmation.json`) permettent de suivre ce choix. Les artefacts restent marqués `development_only: true` : les sources locales sont figées par leurs empreintes, sans revendiquer une révision Git publique canonique.



## Question de recherche

À partir d’un parfum du catalogue, quels modèles retrouvent le mieux les rapprochements communautaires qui n’ont pas servi à leur entraînement ? Cette question permet de construire un moteur de découverte pour amateurs de parfums avec une cible vérifiable. Elle ne mesure pas directement la distance entre deux odeurs et ne prédit pas les préférences d’une personne.

La recherche utilise uniquement les données déjà présentes localement. Aucune donnée externe et aucun poids préentraîné n’ont été ajoutés. Les modèles sont ajustés et évalués sur la machine locale ; les articles cités servent à situer les méthodes.

## Données et correction de la référence

Le catalogue contient 24 280 fiches, regroupées en 24 057 identités. Les descriptions distinguent les notes de tête, de cœur et de fond. Dans les nouvelles représentations atomiques, une note composée de plusieurs mots, comme « orange blossom », reste une unité entière. Les variantes comparent les notes réunies et les couples étage–note. La référence TF-IDF historique découpe, elle, ses chaînes par espaces : ses variables ne correspondent donc pas toutes à des notes entières. Les autres métadonnées comprennent notamment accords, marque, public indiqué, année et évaluations communautaires.

L’audit a trouvé un défaut dans la lecture des accords : le prétraitement remplaçait une liste existante par une liste vide lorsque les anciennes colonnes `mainaccord1` à `mainaccord5` manquaient. Les données brutes contenaient pourtant des accords pour 24 063 fiches. La correction conserve les accords et leur ordre, supprime les doublons et reste idempotente.

Cette réparation fait passer la référence composite de 0,2047 à 0,2203 de NDCG@10 pondérée sur validation. Les modèles de cette campagne sont comparés à **0,2203**. Les anciens résultats v2 restent consultables comme historique, avec leur prétraitement d’origine.

La validation contient 168 requêtes avec un seul rapprochement positif observé ; le nombre médian est de deux. Le classement peut donc proposer des voisins pertinents qui ne figurent pas dans les annotations. Le [profil des données](data_profile.json) conserve ces dénominateurs et la couverture après lecture des listes.

Les quatre exports d’embeddings historiques conservent leur contrat et leurs fichiers. Ils ne servent ni d’entrée ni de point de départ aux nouveaux modèles, car leur provenance ne permettait pas de les utiliser dans cette évaluation.

## Séparer recherche, sélection et confirmation

Le catalogue descriptif est connu et peut servir à calculer les vocabulaires, IDF, cooccurrences et projections non supervisées. En revanche, les identités des requêtes réservées n’ont pas de relation d’entraînement incidente, y compris dans le sens inverse. L’expérience est donc inductive par rapport aux relations, et non par rapport à l’intégralité du catalogue de descriptions.

1. Le train officiel est séparé une seconde fois par hachage déterministe des identités, graine 20260906. Le train interne conserve 20 216 lignes, dont 7 441 positives. Les hyperparamètres sont choisis sur 666 requêtes internes, représentant 663 identités.
2. Un finaliste est retenu par famille et régime d’informations. Les modèles supervisés sont réentraînés à partir des 28 051 lignes du train officiel, dont 10 598 positives ; les modèles purement descriptifs conservent leur représentation du catalogue. Ils sont comparés sur 349 requêtes de validation, représentant 347 identités.
3. Un candidat doit dépasser la référence corrigée en NDCG@10 pondérée avec un intervalle bootstrap apparié à 95 % strictement positif, sans baisse ponctuelle de Hit@10 ni de MRR. Son modèle, son code et ses preuves sont ensuite figés.
4. Le test final est réservé à une comparaison unique de ce candidat et des références. Aucun paramètre ne peut être changé en fonction de cette confirmation.

Toutes les évaluations classent le catalogue complet. Les alias de la requête sont exclus ; les égalités exactes suivent l’identifiant. Il n’y a pas de sous-échantillonnage de candidats lors de l’évaluation. Les métriques sont calculées par requête, puis moyennées. Une sensibilité par identité complète cette mesure, sans en changer la définition après les résultats.

Les grilles de chaque famille sont enregistrées avant leur exécution. Certaines extensions ont été décidées après les premiers diagnostics internes : la campagne entière n’est donc pas une étude préenregistrée. Les intervalles de validation restent descriptifs et ne corrigent pas la multiplicité des comparaisons. La confirmation sur le test réservé joue un rôle distinct.

## Modèles examinés

| Famille | Idée étudiée | Limite propre à la méthode |
|---|---|---|
| TF-IDF, Jaccard, Tversky, BM25 | Comparer directement les descripteurs et leur rareté | Une note commune n’a pas nécessairement le même effet dans deux formules |
| SVD et PPMI | Résumer les cooccurrences de notes | Cooccurrence documentaire et proximité perceptuelle diffèrent |
| Composites explicites | Pondérer contenu et métadonnées avec des coefficients lisibles | La marque peut devenir un raccourci |
| Régression et arbres | Apprendre sur des caractéristiques de paires | Les jugements absents ne sont pas des négatifs certains |
| LambdaRank et gains gradués | Optimiser le classement des rapprochements connus | La cible reste construite à partir des jugements disponibles |
| Encodeurs linéaires et MLP | Apprendre un espace contrastif résiduel à partir du contenu | La supervision est limitée et la compression peut perdre des détails |
| DeepSets et Transformer | Apprendre directement sur les tokens et les étages | Une architecture plus riche n’assure pas un meilleur classement |
| Diffusion et transfert ridge | Exploiter les relations du train via les descriptions | Une requête sans liens ne permet pas une recommandation purement collaborative |
| Coefficients par note | Ajuster une contribution explicite par descripteur partagé | Les coefficients ne sont pas des effets sensoriels mesurés |
| Fusion de scores et de rangs | Combiner les complémentarités entre finalistes | Les poids doivent être choisis avant la validation finale |

Le [registre des configurations](search_inventory.csv) compte des réglages évalués, pas autant d’architectures distinctes. Les répétitions de graines et les réentraînements sont documentés séparément. Les modèles qui régressent restent dans les résultats et les finalistes de leurs familles participent aussi à la recherche de combinaisons. Le composite à marques brutes est exclu de cette fusion au profit de sa version normalisée, selon la règle déclarée dans son registre.

Les finalistes des encodeurs linéaires et MLP sont réentraînés avec les trois graines fixées 42, 7 et 2026, puis leurs scores sont moyennés. La meilleure graine n’est pas sélectionnée après observation de la validation. Les finalistes DeepSets et Transformer utilisent chacun la seule graine 42 ; leur variabilité entre réentraînements n’est donc pas mesurée. Les arbres comparent notes seules, métadonnées et noms commerciaux. Cette dernière branche peut reconnaître des déclinaisons de produits ; elle doit être interprétée comme une information commerciale supplémentaire.

Pour les classeurs de paires et les coefficients par note, l’apprentissage combine des jugements positifs et négatifs observés avec des paires non jugées de poids réduit : 0,15 dans l’échantillonnage initial et 0,05 dans l’extension de voisins difficiles. Leurs deux extrémités appartiennent aux identités d’entraînement. La sélection de paires difficiles peut utiliser la marque, y compris pour entraîner une branche sans variable de marque dans son score. Les modèles contrastifs utilisent aussi des négatifs implicites issus des mini-lots et renforcent les négatifs explicitement observés. Ces mécanismes ne transforment pas les paires non jugées en dissemblances vérifiées. Les positifs connus du train et leurs relations inverses sont protégés de l’échantillonnage négatif ; les labels réservés ne sont pas consultés pour construire ces masques. Les extensions de caractéristiques par degrés retirent la relation observée du calcul de ses propres caractéristiques pendant l’apprentissage.

## Lecture des résultats

La NDCG@10 pondérée tient compte du rang et du poids des rapprochements observés. Hit@10 est la proportion de requêtes avec au moins un rapprochement observé dans les dix premières réponses. Le MRR repose sur le rang du premier rapprochement observé. Une réponse non annotée ne reçoit pas de gain dans ces métriques, sans que cela établisse sa dissemblance sensorielle. Aucune de ces mesures n’est une probabilité de satisfaction ou un taux de précision sensorielle.

La démonstration permet aussi d’exclure la marque de départ pour découvrir d’autres maisons. Ce filtre change les candidats proposés ; les métriques principales correspondent au catalogue complet avant ce filtre et ne valident pas séparément ce mode d’exploration.

Le [tableau complet de validation](comparison.md) et ses [données par finaliste](model_comparison.csv) sont calculés depuis les sorties par requête. Le notebook [02_model_search.ipynb](../../notebooks/02_model_search.ipynb) relit les artefacts, recalcule la comparaison retenue et utilise le même modèle que la démonstration.

## Marque, exemples et utilisation locale

Le diagnostic de validation sépare les requêtes selon leurs rapprochements annotés. Pour les 218 requêtes sans positive observée de la même marque, la NDCG pondérée passe de 0,0723 à 0,0890 : delta +0,0167, intervalle descriptif à 95 % [+0,0025 ; +0,0326]. Pour les 131 requêtes avec au moins une positive de la même marque, elle passe de 0,4665 à 0,5493. Le gain existe donc dans les deux groupes observés, avec un niveau de performance très différent. Ces groupes ne constituent pas une expérience causale sur la marque.

Le modèle propose aussi moins de résultats de la marque de départ que la référence : 32,9 % contre 50,6 % dans le premier groupe, et 58,9 % contre 65,1 % dans le second. Cela ne supprime pas les raccourcis commerciaux.

La sensibilité après moyenne des requêtes d'une même identité conserve un gain de +0,0417 de NDCG sur 347 identités, intervalle [+0,0218 ; +0,0628]. Elle ne remplace pas le critère principal par requête.

Le moteur confirmé est installé dans `outputs/recommender/selection.json` et utilisé par défaut dans la démonstration. La médiane locale est de **0,174 seconde** et le 95e percentile de **0,204 seconde** sur 349 requêtes, après chargement du modèle et un échauffement, classement et explications compris. Cette mesure dépend de la machine et de sa charge ; elle ne constitue pas une garantie de latence web. Le [notebook](../../notebooks/02_model_search.ipynb) a exécuté ses huit cellules avec le modèle installé.

## Ce que l’expérience ne permet pas de conclure

Le catalogue décrit des parfums, sans formules, données moléculaires, concentrations, évolution sur peau ni mesures de panel sensoriel. Les annotations sont incomplètes et peuvent refléter la notoriété, les gammes ou les habitudes de comparaison. Il n’existe pas de préférences individuelles permettant une validation personnalisée.

Les requêtes réservées sont peu nombreuses au regard des paires possibles. La sélection interne comporte de nombreuses comparaisons sur un même échantillon. Une confirmation locale, même positive, ne démontre donc pas une supériorité universelle. « Meilleur modèle » désigne ici le meilleur candidat mesuré et admissible dans cette campagne, pour ce catalogue, ces annotations et ce protocole.

La prochaine amélioration réellement distincte demanderait des jugements nouveaux : comparaisons aveugles, pertinence vérifiée hors marque ou historique de préférences consenti. Sans ces données, augmenter indéfiniment la taille d’un réseau ou le nombre d’essais ne donne pas une preuve plus forte sur l’odeur.

## Parcours de reproduction

Les paramètres et les empreintes sont conservés sous `outputs/research_20260906/`. Chaque famille a un programme de recherche dans `scripts/` et un rapport associé. Les réexécutions doivent utiliser un nouveau répertoire pour conserver les preuves existantes. Le programme de confirmation est volontairement à usage unique pour cette sélection ; il ne doit pas être relancé pour choisir un autre modèle sur le même test.

- [Protocole et sources méthodologiques](protocol.md)
- [Fusion finale](ensemble.md)
- [Classement supervisé](ranker.md)
- [Objectif gradué](graded_ranker.md) et [combinaison avec monotonie](graded_ranker_monotone.md)
- [Recherche neuronale](neural.md)
- [Encodeurs de tokens](token.md)
- [Transfert régularisé](association.md)
- [Index des recherches de contenu et de graphe](content_search_registry.md)
- [Environnement logiciel](runtime.json)

Les poids sauvegardés sont des artefacts locaux de confiance. Les identifiants des lignes et colonnes, les empreintes et la reproduction des classements relient chaque résultat au modèle qui le produit. Une future diffusion publique devra aussi établir les droits de réutilisation des données ; la campagne locale ne les suppose pas acquis.

## Vérification du moteur

Au moment de la campagne, les 227 tests de la vérification complète ont réussi. Les empreintes de code de cette campagne décrivent la version expérimentale. La démo autonome et ses tests ont été ajoutés depuis. Neuf finalistes LambdaRank sont convertis en arbres NumPy autonomes : 76 263 480 scores ont été comparés au moteur natif, avec une erreur exactement nulle, ainsi que tous les classements de validation. Des tests indépendants couvrent les seuils, les valeurs manquantes et la somme des feuilles. Les fichiers d’entraînement restent conservés.

Cette conversion évite le conflit local entre les bibliothèques natives LightGBM et PyTorch. La [FAQ officielle LightGBM](https://lightgbm.readthedocs.io/en/v4.6.0/FAQ.html) décrit ce type de conflit OpenMP ; la solution du projet est de garder le moteur natif des arbres hors du service mixte, sans modifier les bibliothèques globales. Le chargement de tous les composants et le parcours de la démonstration ont été vérifiés.

Les [preuves de qualité](quality_checks.json) enregistrent les sources, les tests et les empreintes des quatre exports stables, qui correspondent toujours à leur état historique. Les paramètres, les graines et les [versions logicielles](runtime.json) permettent de situer la reproduction.

La vérification finale de l'interface suit sept étapes avec la sélection réelle : chargement, recherche de parfum, choix explicite de Shalimar Eau de Parfum, cinq voisins, autres marques, notes et requêtes inconnues. Les tableaux de recommandation correspondent au service, sans exception. La ligne de commande et ses CSV sont également vérifiés. Une recherche textuelle ambiguë précise la première fiche retenue ; on peut choisir une fiche exacte avec son identifiant. Les preuves CLI (fichier local `outputs/research_20260906/qa_final/cli_qa.json`), les preuves d'interface (fichier local `outputs/research_20260906/qa_final/streamlit_qa.json`) et le [contrôle final d'intégrité](final_integrity_check.json) sont conservés.

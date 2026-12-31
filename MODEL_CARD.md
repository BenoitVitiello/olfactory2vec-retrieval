# Fiche du moteur Olfactory2Vec

La fiche complète est [docs/model_card.md](docs/model_card.md). Le système de la campagne commencée le 6 septembre 2026 classe les voisins d'un parfum dans un catalogue de **24 280 fiches**, à partir de descriptions et de relations de similarité communautaire. Son score n'est ni une distance sensorielle mesurée ni une préférence personnelle prédite.

La recherche comporte **799 configurations individuelles et 2 111 configurations de fusion**, soit **2 910 configurations**, avec 28 finalistes et 3 références évalués sur validation officielle. Les réglages utilisent 666 requêtes internes représentant 663 identités ; les finalistes sont comparés sur 349 requêtes officielles représentant 347 identités. La fusion disposait de 26 composants candidats.

Le moteur retenu, `ensemble_2779`, combine 75 % de LambdaRank gradué avec noms commerciaux et 25 % d'un composite descriptif et de métadonnées avec diffusion du graphe, après normalisation min–max par requête. Le poids de diffusion interne à la seconde branche est de 0,15. Les finalistes LambdaRank utilisent des conversions NumPy vérifiées pour éviter l'incompatibilité native LightGBM/PyTorch observée localement ; les modèles entraînés restent conservés.

Sur le test réservé de **360 requêtes**, ouvert une seule fois après gel, la NDCG@10 pondérée atteint **0,286243 contre 0,236426** pour la référence composite corrigée, soit **+21,1 %**. L'intervalle bootstrap à 95 % du delta est `[+0,026396 ; +0,073403]`. Hit@10 progresse de 7,5 points et le MRR de 0,041243. Le reçu final (fichier local `outputs/research_20260906/final_confirmation/confirmation.json`) confirme ce gain local ; `outputs/recommender/selection.json` décrit le modèle effectivement installé et son statut.

Le gain de validation face au meilleur arbre individuel n'est pas établi : +0,005670, intervalle `[−0,003981 ; +0,016328]`. Le test compare uniquement les références prévues. Ces résultats ne démontrent pas une supériorité sur tous les modèles ni une précision sensorielle.

Voir le [rapport de campagne](reports/research_20260906/report.md), la [description des données](docs/data_statement.md) et la [reproductibilité](docs/reproducibility.md). Les [résultats v2 du 27 août](reports/scientific_reset_v2/validation_decision_development.md) restent historiques et précèdent la correction des accords. Les quatre exports stables sont conservés ; leurs embeddings n'entrent pas dans la nouvelle recherche.

Le catalogue ne contient ni formules, ni données moléculaires, ni concentrations, ni mesures de drydown ou de panel sensoriel. Les annotations et les métadonnées commerciales peuvent favoriser les variantes de marque. Les droits de redistribution restent à établir avant une diffusion publique.

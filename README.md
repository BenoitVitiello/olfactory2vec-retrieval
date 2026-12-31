# Olfactory2Vec

[![Tests](https://github.com/BenoitVitiello/olfactory2vec-retrieval/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BenoitVitiello/olfactory2vec-retrieval/actions/workflows/ci.yml)

**Un moteur de recherche de parfums similaires, étudié sur les pyramides de notes et les rapprochements communautaires.**

À partir d’un parfum, Olfactory2Vec classe les autres fiches du catalogue et affiche leurs notes communes. Le projet compare des méthodes de contenu, des modèles de classement, des réseaux neuronaux et des méthodes de graphe. Les résultats portent sur un signal communautaire de similarité ; ils ne mesurent pas directement la distance entre deux odeurs.

## Essayer la démo après clonage

Avec Python 3.11, lancez une première recherche puis ouvrez l’interface Streamlit.

```bash
git clone https://github.com/BenoitVitiello/olfactory2vec-retrieval.git
cd olfactory2vec-retrieval
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo]'
python demo/query_cli.py --sample --query "Iris clair" --top-k 3
make demo
```

Sans dossier `outputs/embeddings/`, la démo ouvre **dix fiches fictives**. Comparez les voisins d’*Iris clair* avec les deux méthodes, puis recherchez `vanilla, amber, incense` dans le second onglet. Les classements sont calculés sur place à partir des fiches. Aucun modèle entraîné ni catalogue privé n’est nécessaire.

Les CSV de démonstration portent la mention `source=synthetic_demo`. Les [instructions de la démo](demo/README.md) expliquent comment charger un export local. Les mesures de recherche ci-dessous proviennent exclusivement du catalogue de la campagne.

## Expériences sur le catalogue privé

La campagne commencée le 6 septembre 2026 a évalué **2 910 configurations** : 799 réglages individuels et 2 111 configurations de fusion, choisies sur un sous-ensemble interne du train. Cela ne représente pas 2 910 architectures ou entraînements distincts. Le catalogue local contient **24 280 fiches**, regroupées en **24 057 identités**.

### Résultat de la campagne

Le meilleur candidat sur validation combine un **LambdaRank gradué avec noms commerciaux (75 %)** et une **branche de contenu avec diffusion du graphe d’entraînement (25 %)**. Les deux scores sont normalisés par requête avant leur combinaison. Ces poids décrivent le score ; ils ne mesurent pas l’importance causale de chaque information.

| Validation officielle, 349 requêtes | NDCG@10 pondérée | Hit@10 | MRR |
|---|---:|---:|---:|
| Référence composite corrigée | 0,220274 | 0,383954 | 0,285124 |
| LambdaRank individuel avec noms | 0,256115 | 0,432665 | 0,325428 |
| Fusion retenue sur validation | **0,261786** | **0,449857** | **0,326247** |

La fusion gagne **18,8 %** en NDCG pondérée par rapport à la référence corrigée. Le test réservé confirme le gain sur 360 requêtes : **0,2862 contre 0,2364** de NDCG pondérée (**+21,1 %**), intervalle à 95 % du delta **[+0,0264 ; +0,0734]**. Hit@10 passe de **42,2 % à 49,7 %** ; MRR de **0,3016 à 0,3428**. Le modèle a été figé avant cette unique confirmation, sans nouveau réglage ensuite. Le tableau ci-dessus reste celui de validation. Le [rapport de recherche](reports/research_20260906/report.md), le [tableau complet](reports/research_20260906/comparison.md) et la [décision de sélection](reports/research_20260906/selection_decision.json) permettent d’examiner le choix.

Les noms et les marques peuvent reconnaître des gammes ou des habitudes de comparaison. Le score ne prédit ni vos préférences personnelles ni une ressemblance sensorielle certaine. Une version sans noms est évaluée séparément. Avec le modèle local, la démonstration propose aussi de découvrir d’autres marques ; les métriques ci-dessus ne sont pas recalculées pour ce filtre.

## Lire et utiliser le projet

- [Notebook de la campagne](notebooks/02_model_search.ipynb) : données, comparaison des finalistes, intervalles et utilisation du modèle enregistré.
- [Rapport de recherche](reports/research_20260906/report.md) : protocole, résultats, limites et preuves.
- [Carte du modèle](docs/model_card.md) et [description des données](docs/data_statement.md).
- [Carte du code](docs/project_map.md) et [reproductibilité](docs/reproducibility.md).

### Lancer les tests

Dans l’environnement Python 3.11 activé ci-dessus, installez les [dépendances de recherche](requirements-research.lock) pour tester aussi les modèles et les procédures d’évaluation.

```bash
python -m pip install -r requirements-research.lock -e '.[research,demo,dev]'
make test
```

Les tests utilisent des exemples synthétiques. Le contrôle d’intégrité de l’export privé est ignoré lorsque les fichiers sont absents. Pour tester uniquement la démo sans installer les dépendances de recherche, exécutez `python -m pip install -e '.[demo,dev]'` puis `python -m pytest -q tests/test_demo*.py`.

### Utiliser le modèle de recherche local

La sélection `outputs/recommender/selection.json`, les poids et le catalogue ne sont pas inclus dans le dépôt. Les commandes suivantes nécessitent les artefacts correspondants de la campagne.

```bash
make research-summary
make notebook-research
python demo/recommend.py --query shalimar --top-k 5
python demo/recommend.py --query shalimar --top-k 5 --different-brand
```

## Ce qui rend la comparaison contrôlable

Les identités des requêtes réservées n’apparaissent dans aucune relation d’entraînement incidente, y compris dans le sens inverse. Les descriptions du catalogue restent connues : le protocole est inductif par rapport aux relations, pas par rapport à un catalogue entièrement nouveau.

Les hyperparamètres sont choisis sur **666 requêtes internes / 663 identités**. Les finalistes supervisés sont réentraînés sur tout le train, puis comparés sur **349 requêtes / 347 identités**. Le classement porte toujours sur le catalogue complet, avec exclusion des alias de la requête et résolution déterministe des égalités. Le test réservé ne sert qu’à une confirmation après gel du candidat et de ses preuves.

Un défaut du prétraitement effaçait les accords pourtant présents dans **24 063 fiches**. Leur restauration fait passer la référence de **0,204724 à 0,220274** sur validation. Tous les gains actuels utilisent la référence corrigée ; les anciennes mesures restent conservées comme historique.

Les neuf finalistes LambdaRank ont une copie d’inférence en NumPy pour éviter un conflit entre les bibliothèques natives locales. Cette conversion conserve exactement **76 263 480 scores vérifiés** et leurs classements. Elle ne réentraîne pas les modèles. Lors de la campagne, les **227 tests** de la vérification complète ont réussi ; les [preuves de qualité](reports/research_20260906/quality_checks.json) relient ces contrôles aux sources.

## Données locales et export historique

La recherche utilise les données déjà présentes, sans collecte supplémentaire ni poids préentraîné externe. `data/` et `outputs/` sont ignorés par Git. Les droits de redistribution des données et des sorties dérivées restent à établir avant une diffusion publique de ces fichiers ou d’un site utilisant ce catalogue.

Le contrat d’export historique est conservé à l’identique :

```text
outputs/embeddings/perfume_embeddings.npy
outputs/embeddings/perfume_metadata.csv
outputs/embeddings/note_embeddings.npy
outputs/embeddings/note_metadata.csv
```

Cet export comporte 24 280 vecteurs de parfums et 1 679 vecteurs de notes, de dimension 256. Sa provenance ne permet pas d’établir l’exclusion des relations réservées par le protocole actuel. Il reste donc un contrôle historique exclu de la sélection, et n’entre pas dans le nouveau moteur. `make validate-export` vérifie son interface et son alignement.

## Limites et historique

Les annotations sont incomplètes : 168 requêtes de validation n’ont qu’un seul rapprochement positif observé. Un voisin absent de ces annotations n’est pas nécessairement mauvais. Une meilleure NDCG sur ce catalogue ne prouve pas une supériorité universelle.

Le projet n’a ni formules, ni données moléculaires, ni concentrations, ni mesures d’évolution sur peau, ni panel sensoriel. Il ne dispose pas non plus d’historiques individuels permettant de valider une recommandation personnalisée.

Les expériences v2 du 27 août 2026 restent accessibles dans le [premier notebook](notebooks/01_retrieval_study.ipynb), le [rapport académique historique](reports/academic/report.md) et la [décision v2](reports/scientific_reset_v2/validation_decision_development.md). Elles précèdent la correction des accords et ne décrivent pas le modèle actuellement étudié.

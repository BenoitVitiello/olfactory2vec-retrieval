# Carte du projet

Le parcours principal est la campagne de recherche commencée le 6 septembre 2026. Elle reprend les partitions inductives v2, corrige le prétraitement des accords et compare des familles de modèles sur une sélection interne distincte de la validation officielle. Les générations précédentes restent conservées comme historique.

## Parcours principal

| Pour comprendre… | Lire… |
|---|---|
| Le résultat retenu et ses limites | [README](../README.md), [rapport de recherche](../reports/research_20260906/report.md) |
| L'étude reproductible actuelle | [02_model_search.ipynb](../notebooks/02_model_search.ipynb) |
| La sélection interne et la confirmation finale | [protocole](../reports/research_20260906/protocol.md), [research_common.py](../olfactory2vec/experiments/research_common.py) |
| Les identités et les partitions v2 | [scientific_reset_protocol.py](../olfactory2vec/evaluation/scientific_reset_protocol.py) |
| Les descripteurs, graphes, arbres et encodeurs | [experiments/](../olfactory2vec/experiments/), [comparatif par famille](../reports/research_20260906/comparison.md) |
| Les métriques et les ex aequo | [scientific_reset_metrics.py](../olfactory2vec/evaluation/scientific_reset_metrics.py) |
| Les combinaisons de modèles | [ensemble.py](../olfactory2vec/experiments/ensemble.py), [run_ensemble_search.py](../scripts/run_ensemble_search.py) |
| Le gel avant ouverture unique du test | [final_confirmation.py](../olfactory2vec/experiments/final_confirmation.py) |
| La provenance des fichiers | [scientific_reset_provenance.py](../olfactory2vec/evaluation/scientific_reset_provenance.py) |
| La construction du comparatif | [summarize_research_campaign.py](../scripts/summarize_research_campaign.py), lancé par `make research-summary` |
| Les versions de bibliothèques utilisées | [runtime.json](../reports/research_20260906/runtime.json) |

Les tests couvrent les partitions par identité, les négatifs non observés, le calcul des rangs, l'alignement des scores, la reconstruction des modèles et la confirmation unique sur données synthétiques. [test_stable_export_contract.py](../tests/test_stable_export_contract.py) contrôle aussi les fichiers d'export existants.

## Démonstration et interface

[recommender.py](../olfactory2vec/serving/recommender.py) charge le modèle désigné par `outputs/recommender/selection.json` après vérification des empreintes. Il exclut les autres fiches de la même identité et fournit les éléments communs présents dans le catalogue. Les scores restent des scores de classement.

[demo/recommend.py](../demo/recommend.py) fournit la commande du modèle sélectionné. [demo/app.py](../demo/app.py) l'intègre dans une interface Streamlit, avec recherche par nom, exploration d'autres marques et export CSV. [demo/query_cli.py](../demo/query_cli.py) conserve les références et la recherche par notes.

La [démo](../demo/README.md) fonctionne sur dix parfums fictifs en l’absence du catalogue local. Le contrat des quatre fichiers sous `outputs/embeddings/` reste inchangé ; les nouveaux modèles sont enregistrés séparément sous `outputs/research_20260906/`.

## Expériences historiques

| Ensemble conservé | Rôle dans le dépôt | Précaution de lecture |
| --- | --- | --- |
| [V2 du 27 août et premier carnet](../notebooks/01_retrieval_study.ipynb) | Deux encodeurs contrastifs et références avant correction des accords | Les chiffres sont conservés comme historique de développement |
| [`olfactory2vec/model.py`](../olfactory2vec/model.py) et configurations contextuelles | Représentations de pyramides par modèles contextuels et objectifs auxiliaires | Ce n'est pas l'architecture des deux candidats v2 |
| [`docs/triplet_model.md`](triplet_model.md) | Premiers essais d'apprentissage métrique par triplets | Ancien découpage et anciennes conventions d'évaluation |
| [`docs/multiview_model.md`](multiview_model.md) | Expériences de vues multiples et de supervision par graphe | Leurs scores ne sont pas comparables directement à v2 |
| [`docs/perception_research_pipeline.md`](perception_research_pipeline.md) | Ensemble exploratoire de modèles et d'analyses de signaux | Le vocabulaire « perception » désigne une supervision indirecte |
| `outputs/experiments/` hors v2 | Sorties locales des anciennes expériences | Fichiers ignorés par Git ; leur présence ne valide pas leur protocole |

Certaines anciennes pages décrivent un export « production » ou un candidat « publication ». Ces termes sont historiques. Le statut du modèle actuel est indiqué dans le rapport de la nouvelle campagne et dans son fichier de sélection. Les embeddings historiques restent exclus de la nouvelle recherche à cause du risque de contamination non résolu.

## Données et environnement

Les commandes à utiliser sont dans [reproductibilité](reproducibility.md). La [description des données](data_statement.md) distingue les fichiers présents, les entrées absentes et les droits non vérifiés. L'ouverture d'un site public reste une étape ultérieure.

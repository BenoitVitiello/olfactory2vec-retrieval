# Importance apprise des notes atomiques — 7 septembre 2026

Cette extension de la campagne commencée le 6 septembre apprend directement un coefficient par descripteur partagé, sans projection SVD. Le meilleur modèle de contenu atteint **0,197957** de NDCG pondéré@10 officiel. La variante métadonnées atteint **0,224392**, sous sa base transparente normalisée à **0,228449**. Cette famille ne remplace donc pas cette meilleure base prise isolément.

## Modèle et supervision

La représentation contient **5 144 variables** : notes atomiques globales, couples couche–note et accords. Les variables sont pondérées par TF-IDF et la représentation d'un parfum est normalisée en L2. Pour une paire de parfums, le modèle utilise le produit élément par élément des deux vecteurs. Une note composée reste une variable entière. Il n'y a ni goulot de compression ni interaction apprise entre deux notes différentes : les coefficients pondèrent les descripteurs exactement partagés.

Une régression logistique avec pénalisation **L2** est ajustée sur cette matrice creuse. Le terme « creux » décrit la matrice d'entrée ; il ne désigne pas une pénalisation L1 des coefficients. Le régime métadonnées ajoute quatre variables, soit 5 148 au total : même marque canonique, même public, proximité d'année et note moyenne de la cible. Les noms commerciaux et le nombre d'avis ne sont pas utilisés dans les variables du modèle.

Les paires d'apprentissage reprennent l'échantillonnage du classeur de paires : relations positives et négatives train observées, symétrisation, puis paires non jugées tirées parmi les seules identités d'entraînement. La sélection de candidats difficiles utilise les notes et la marque, y compris pour entraîner la branche dont les scores n'utilisent ensuite que les descripteurs. Les paires non jugées reçoivent le poids 0,15 ; les négatives observées reçoivent un facteur 0,5 multiplié par leur pondération de confiance. Une paire non jugée peut être pertinente : elle ne devient pas une dissemblance établie.

L'apprentissage interne contient 124 468 paires directionnelles, dont 31 778 observées et 92 690 non jugées, couvrant 9 713 fiches d'entraînement. Le réentraînement final utilise 158 635 paires, dont 43 416 observées et 115 219 non jugées, couvrant 11 449 fiches. Les identités des requêtes retenues pour chaque évaluation sont absentes des paires utilisées pour son apprentissage. Les indices, comptes et empreintes des paires sont conservés dans les fichiers de provenance.

## Grille et sélection

La grille contient **18 configurations**, fixées avant ses résultats : `C` vaut 0,1, 1 ou 10, avec deux régimes, et la part du score appris vaut 0,1, 0,3 ou 0,6. Le score appris est le logit, normalisé min-max sur le catalogue pour chaque requête ; il est mélangé au score de la base, normalisé de la même manière. La base est BM25 pour le contenu et le mélange transparent normalisé pour les métadonnées.

Cette famille est proposée après les premières validations de la campagne. Ses coefficients utilisent seulement les paires train ; les choix de `C` et de mélange utilisent uniquement les 666 requêtes internes. Un finaliste par régime est gelé avant son réentraînement sur train complet et son évaluation sur les 349 requêtes officielles. Aucun test final n'est ouvert.

Les deux finalistes retiennent **C=1** et **10 % de score appris**. Les régressions internes sélectionnées convergent en neuf itérations du solveur `liblinear`, avec une graine de 42. Une absence de convergence dans la limite fixée de 2 000 itérations provoquerait un échec explicite.

## Résultats

| Régime | NDCG pondéré@10 interne | NDCG pondéré@10 officiel | Hit@10 officiel | MRR officiel |
|---|---:|---:|---:|---:|
| content | 0.206301 | 0.197957 | 0.338109 | 0.269407 |
| metadata | 0.261518 | 0.224392 | 0.392550 | 0.290708 |

Le contenu passe de 0,204402 à 0,206301 en interne par rapport à BM25, puis de 0,193478 à 0,197957 en officiel. Ce petit écart officiel n'est pas présenté comme statistiquement confirmé. La variante métadonnées ne conserve pas son très faible gain interne sur la base transparente : 0,261518 contre 0,260483 en interne, mais 0,224392 contre 0,228449 en officiel. Une plus forte part de score appris dégrade plusieurs configurations internes.

Les coefficients exportés permettent d'examiner les associations apprises par le modèle. Ils ne mesurent pas l'importance sensorielle ou la concentration d'une note ; leur effet dépend du TF-IDF, de la normalisation de la pyramide et du recouvrement des variables globales et par couche.

## Reproduction et preuves

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python3 scripts/run_sparse_note_weights.py
python3 -m pytest tests/test_sparse_note_weights.py tests/test_content_models.py tests/test_transparent_hybrid.py tests/test_graph_diffusion.py -q
```

Le dossier `outputs/research_20260906/sparse_note_weights/` contient la grille, les copies du code au démarrage, les empreintes des sources et les deux tables de provenance d'apprentissage. Chaque dossier `finalists/<nom>/` contient `inner_model.pkl`, `model.pkl` pour le modèle réentraîné, `feature_weights.csv`, la configuration, les scores et leurs identifiants.

Les matrices ont 24 280 colonnes et respectivement 666 ou 349 lignes, ordonnées par identifiant de requête. Le modèle expose directement `perfume_ids`. Les scores sont finis et des requêtes réparties dans les deux splits sont reproduites exactement après rechargement. Les **19 tests** des quatre modules de cette sous-campagne passent ; les nouveaux tests comparent notamment le calcul complet des scores aux produits de caractéristiques utilisés à l'ajustement.

Le signal reste la similarité déclarée par une communauté. Il manque des préférences individuelles, des formules, des données moléculaires, des concentrations, un suivi sur peau et un panel sensoriel. Ces résultats évaluent une recherche de similarité de parfums sur le catalogue local, sans établir un meilleur algorithme olfactif général.

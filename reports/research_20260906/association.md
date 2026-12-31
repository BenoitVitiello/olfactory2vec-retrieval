# Transfert régularisé des profils de voisins

Cette famille teste si les relations d'entraînement permettent d'améliorer un score de contenu pour des requêtes sans relation connue. Les 72 configurations restent sous la référence de métadonnées corrigée. Le finaliste atteint 0.192189 de NDCG@10 pondérée sur validation, contre 0,220274 pour cette référence.

## Modèle

Les notes atomiques, leur étage et les accords produisent une représentation TF-IDF. Une SVD donne une base normalisée X. Pour chaque parfum ayant des voisins positifs d'entraînement, la cible est leur profil moyen, pondéré par les relations. Une variante soustrait le profil des voisins explicitement négatifs.

La régression ridge ajuste W = (XᵀX + λI)⁻¹XᵀY sur ces seuls parfums. Les profils prédits sont normalisés. Un score combine le cosinus lexical et le rapprochement entre profil prédit et profil du candidat ; la variante symétrique fait la moyenne des deux directions. Il n'y a aucun accès aux relations des requêtes internes tenues à l'écart, ni aux relations de validation.

## Grille et sélection

- Dimensions SVD : 96 ou 192.
- Pénalité ridge : 1, 10 ou 100.
- Contribution des négatifs observés à la cible : 0 ou 0,25.
- Contribution du transfert au score : 0,25, 0,50 ou 0,75.
- Score dirigé ou symétrique.

Ces 72 combinaisons sont évaluées sur les 666 requêtes internes. Une seule configuration est retenue, puis réajustée sur tout le train et évaluée sur les 349 requêtes de validation.

Configuration retenue : `{"dimension": 96, "mixture": 0.25, "negative_weight": 0.0, "ridge": 1.0, "symmetric": true}`.

| Séparation | NDCG@10 pondérée | Hit@10 | MRR |
|---|---:|---:|---:|
| Interne | 0.199558 | 0.385886 | 0.296670 |
| Validation | 0.192189 | 0.335244 | 0.261458 |

## Lecture du résultat

Le modèle retenu conserve 75 % de score lexical. Il n'utilise pas le terme négatif et choisit la pénalité la plus faible de la grille. Ces choix ne prouvent pas que les négatifs ou la régularisation seraient inutiles en général ; ils décrivent ce protocole et cette grille. Le transfert de profils ne fournit pas ici une amélioration suffisante pour sélectionner ce modèle seul.

## Reproduction

```bash
python3 scripts/run_association_search.py
```

Sources : [modèle](../../olfactory2vec/experiments/association_models.py), [recherche](../../scripts/run_association_search.py), grille enregistrée (fichier local `outputs/research_20260906/association/search_plan.json`), essais internes (fichier local `outputs/research_20260906/association/inner_search.csv`), métriques du finaliste (fichier local `outputs/research_20260906/association/finalist/validation/metrics.json`). Les caches de scores conservent les identifiants des requêtes et du catalogue. Les données restent des descriptions et un signal communautaire, sans mesures sensorielles. Le script n'ouvre pas le test final.

# Explorer les parfums avec Olfactory2Vec

Cette démo permet de partir d'un parfum, de consulter des fiches voisines et de lire leurs notes en commun. Une seconde recherche accepte des notes ou accords du catalogue. L'interface est en français; les termes des fiches restent dans leur langue d'origine, principalement l'anglais.

## Lancer la démo

Depuis la racine du projet, dans un environnement Python 3.11 activé, installez les dépendances et ouvrez l’application.

```bash
python -m pip install -e '.[demo]'
python -m streamlit run demo/app.py
```

### Démarrer sans les données privées

En l’absence de `outputs/embeddings/`, la démo propose dix fiches fictives définies dans [catalog.py](catalog.py). Le premier onglet affiche immédiatement les voisins d’*Iris clair*. Changez de parfum ou de méthode pour comparer les notes communes par étage. Le second onglet accepte des notes et des accords, par exemple `rose` ou `amber, incense`.

En ligne de commande, l’option `--sample` force le même catalogue, y compris si un export local existe.

```bash
python demo/query_cli.py --sample --query "Iris clair" --top-k 3
python demo/query_cli.py --sample --perfume-id demo-03 --scorer note_overlap
python demo/query_cli.py --sample --query-notes "rose" --output outputs/demo_queries/roses.csv
```

Ces fiches pédagogiques restent en mémoire. Les deux méthodes disponibles exploitent les notes seules ou les notes et les métadonnées. Aucun embedding entraîné, avis réel ou modèle de la campagne n’est utilisé. Les exports CSV indiquent `source=synthetic_demo` et les identifiants commencent par `demo-`.

### Utiliser un export local

Désactivez **Utiliser les fiches fictives** dans la barre latérale pour choisir le dossier d’export. La démo lit ces quatre fichiers sans les modifier.

```text
outputs/embeddings/
  perfume_embeddings.npy
  perfume_metadata.csv
  note_embeddings.npy
  note_metadata.csv
```

Un dossier d’export incomplet ou spécifié à tort déclenche une erreur explicite. Aucun fichier privé n’est remplacé ni téléchargé. Pour ouvrir le modèle de recherche, installez également `python -m pip install -e '.[research]'` et conservez le chemin d’export par défaut. Les méthodes historiques restent disponibles avec un autre export complet.

## Modèle de recherche et données locales

La sélection de la campagne du 6 septembre est enregistrée dans
`outputs/recommender/selection.json` avec le statut confirmé sur le test local réservé. Elle relie
le modèle, le catalogue et les résultats par leurs empreintes. La commande suivante
charge cette sélection, vérifie les fichiers et affiche son statut de validation :

```bash
python3 demo/recommend.py --query shalimar --top-k 5
python3 demo/recommend.py --query shalimar --different-brand --top-k 5
python3 demo/recommend.py --query shalimar --output outputs/demo_queries/research_neighbors.csv
```

Ce moteur exclut les autres fiches de la même identité et départage les scores égaux
par identifiant. L'option `--different-brand` retire les parfums de la marque de
départ. Elle propose un autre angle d'exploration ; les métriques de la campagne
portent sur le classement complet, sans ce filtre. Si la sélection n'est pas
présente, la commande indique le fichier manquant.

Avec le catalogue local, la ligne de commande permet aussi des recherches sans Streamlit.

```bash
python3 demo/query_cli.py --query shalimar --top-k 5
python3 demo/query_cli.py --query shalimar --scorer note_overlap --top-k 5
python3 demo/query_cli.py --query-notes "vanilla, amber, incense" --top-k 5
python3 demo/query_cli.py --query shalimar --output outputs/demo_queries/voisins.csv
```

`--embeddings-dir` permet de charger un autre dossier respectant le contrat. Si plusieurs fiches correspondent, la commande indique celle qu'elle retient et quelques identifiants; `--perfume-id` permet de choisir une fiche précise. `--top-k` doit être positif et le nombre de résultats est limité aux candidats disponibles. Les recherches par notes éliminent les résultats sans aucun terme commun et conservent l'ordre du catalogue en cas d'égalité. Un terme inconnu produit une aide, au lieu d'une liste arbitraire de parfums.

Le téléchargement CSV depuis l'interface contient les identifiants, les scores, la méthode et les éléments présents dans les fiches. La commande `--output` fonctionne aussi pour une recherche par notes.

## Lire les résultats

Lorsque la sélection de recherche est présente, l'interface la propose en premier et affiche son statut. Sinon, la référence par défaut, `metadata_composite`, combine les notes par étage, les accords, la marque, le public indiqué, l'année et la note moyenne des avis. Elle peut donc favoriser une même marque ou un parfum bien noté. L'option `note_overlap` permet d'explorer uniquement le recouvrement des notes, avec les poids tête 0,25, cœur 0,35 et fond 0,40.

La [décision du 27 août 2026](../reports/scientific_reset_v2/validation_decision_development.md) reste une observation historique : le prétraitement utilisé dans ces expériences perdait les accords. La [campagne du 6 septembre](../reports/research_20260906/protocol.md) réévalue la référence corrigée et de nouvelles familles. Les signaux de marque, de nom commercial et d'avis sont des raccourcis possibles ; la validation n'établit pas une mesure de la perception olfactive.

Les modes `embedding_cosine` et `hybrid` restent accessibles dans les options expérimentales et en ligne de commande. L'export historique utilisé par ces modes est exclu de la sélection v2 à cause d'un risque de contamination non résolu. Leur classement sert à l'exploration du travail antérieur. Il ne faut pas présenter ses résultats comme les performances validées d'un modèle actuel.

Les références exploratoires excluent la ligne choisie. Le modèle de recherche applique aussi l'exclusion par identité du protocole scientifique. Les notes communes affichées proviennent des fiches et ne remplacent pas l'évaluation sur les relations tenues à l'écart de l'entraînement.

Les scores servent à ordonner les fiches. Ils ne sont ni des probabilités de ressemblance, ni des estimations de préférence, et ne sont pas directement comparables entre méthodes. Les notes communes affichées sont des éléments du catalogue; elles ne décrivent pas toute la contribution au score.

## Périmètre

La démo réutilise [les fonctions de recherche](../olfactory2vec/research.py) et [les scores du projet](../olfactory2vec/scoring.py). Le code de présentation reste séparé du calcul des scores. Elle ne réentraîne aucun modèle et n'appelle aucun service externe.

Les données disponibles ne contiennent ni formules, ni mesures moléculaires, ni concentrations, ni suivi de l'évolution sur la peau, ni panel sensoriel. Le projet étudie la recherche de parfums similaires à partir de descriptions et d'un signal communautaire. La démo fonctionne en local. Toute mise en ligne du catalogue de recherche demanderait de vérifier au préalable les conditions de réutilisation des données.

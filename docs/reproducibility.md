# Reproductibilité

## Ce qui peut être reproduit

Le code des protocoles et les tests utilisent des données synthétiques et peuvent être exécutés sans le catalogue privé local. La [démo](../demo/README.md) utilise des fiches fictives sans export privé. La validation des exports et les expériences complètes demandent les fichiers de `data/` ou `outputs/`, selon la commande. Ces répertoires sont ignorés par Git.

Les sorties Scientific Reset v2 conservées datent du 27 août 2026 et sont marquées `development_only: true`. Elles documentent une exécution, sans prouver que le code actuellement modifié est identique à celui de cette exécution. Les manifestes enregistrent les empreintes de fichiers, les entrées et la configuration nécessaires à cette comparaison.

Le 6 septembre 2026, une erreur de préparation est corrigée : les accords déjà présents dans 24 063 des 24 280 fiches étaient effacés à la lecture de la colonne exportée `accords`. Les validations historiques restent associées à l'ancien prétraitement. La [nouvelle campagne](../reports/research_20260906/protocol.md) conserve ces chiffres, recalcule les références avec les accords restaurés et stocke ses résultats sous `outputs/research_20260906/`. Aucune collecte supplémentaire n'est nécessaire pour cette correction.

La campagne compte **799 configurations individuelles et 2 111 configurations de fusion, soit 2 910 configurations**, avec 28 finalistes et 3 références comparés sur validation officielle. La fusion disposait de 26 composants candidats ; `ensemble_2779` en retient deux. Les réglages sont documentés dans le [registre individuel](../reports/research_20260906/search_inventory.csv) et les comptes de fusion (fichier local `outputs/research_20260906/ensemble/search_counts.json`).

Le reçu final (fichier local `outputs/research_20260906/final_confirmation/confirmation.json`) confirme le gain d'`ensemble_2779` face au composite corrigé sur 360 requêtes réservées : NDCG@10 pondérée de 0,286243 contre 0,236426, soit +21,1 % en relatif. L'intervalle bootstrap apparié à 95 % du delta vaut `[+0,026396 ; +0,073403]`, avec 5 000 tirages et la graine 42. Le test a été ouvert une seule fois et ne doit pas servir à une nouvelle sélection. Le statut effectivement installé reste celui de `outputs/recommender/selection.json`.

## Environnement

La campagne utilise Python 3.11.9 sur macOS arm64. [`requirements-research.lock`](../requirements-research.lock) consigne les versions directes réellement installées, avec le contexte de la machine dans [`runtime.json`](../reports/research_20260906/runtime.json). Depuis la racine du dépôt, dans un environnement dédié :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.lock
python -m pip install -e . --no-deps
make test
```

Le parcours de recherche exécute le notebook avec IPython, déjà présent dans ce relevé de dépendances :

```bash
make notebook-research
```

Cette commande exécute `notebooks/02_model_search.ipynb` dans l'ordre, dans un processus local, et enregistre ses sorties. Elle demande les résultats locaux et une sélection installée pour ses cellules de démonstration. `make notebook` reste le parcours historique `01_retrieval_study.ipynb`. Ces commandes ne nécessitent pas de serveur Jupyter. Pour utiliser un noyau séparé, installer les outils optionnels avec `python -m pip install -e '.[notebook]'`, puis exécuter le notebook avec `nbconvert` ; ce mode séparé n'a pas été vérifié dans l'environnement restreint de la révision historique.

[`requirements-v2.lock`](../requirements-v2.lock) enregistre les versions exactes des dépendances directes utilisées par le parcours v2 historique. Pour se rapprocher de cet environnement, les installer dans un environnement Python 3.11 séparé :

```bash
python -m pip install -r requirements-v2.lock
```

Ces deux fichiers de versions ne verrouillent pas toutes les dépendances transitives et ne décrivent pas le système d'exploitation complet. La graine fixe les tirages prévus par le code ; elle ne garantit pas à elle seule des résultats identiques sur tous les matériels et toutes les versions de bibliothèques.

## Lire la campagne actuelle et préparer les ensembles

```bash
make research-summary
make notebook-research
```

La première commande appelle `scripts/summarize_research_campaign.py --registry reports/research_20260906/model_registry.json`. Elle recalcule les moyennes et comparaisons appariées à partir des tables par requête, puis écrit `model_comparison.csv`, `comparison.md`, les figures et `comparison_evidence.json` sous `reports/research_20260906/`. Elle ne charge aucun modèle ni aucune table de relations. Les résultats manquants restent indiqués comme tels. Le notebook relit cette campagne, les preuves du modèle sélectionné et le reçu associé ; il ne rouvre pas les relations du test.

Les listes parsées non vides couvrent 24 274 fiches pour les notes de tête, 24 273 pour le cœur, 24 275 pour le fond et 24 063 pour les accords. Ces nombres viennent de [`data_profile.json`](../reports/research_20260906/data_profile.json). Ils ne doivent pas être remplacés par le contrôle historique plus large de champs non vides. Le profil distingue aussi les 666 requêtes / 663 identités internes des 349 requêtes / 347 identités officielles.

La préparation des ensembles vérifie les artefacts des finalistes, leurs empreintes et leurs identifiants. Les commandes suivantes reproduisent uniquement la recherche interne et la validation dans un dossier distinct. Elles ne définissent pas un nouveau candidat à confirmer sur le test déjà utilisé :

```bash
python scripts/prepare_ensemble_registry.py \
  --report-registry reports/research_20260906/model_registry.json \
  --output-dir outputs/research_20260906/ensemble_components_reproduction
python scripts/run_ensemble_search.py \
  --registry outputs/research_20260906/ensemble_components_reproduction/registry.json \
  --output-dir outputs/research_20260906/ensemble_reproduction
```

La recherche compare des modèles seuls et des paires, puis ajoute un troisième composant à la meilleure paire interne de chaque périmètre, selon les poids déclarés avant exécution. Les périmètres avec et sans noms commerciaux sont séparés. Les réglages utilisent seulement le split interne ; un finaliste par périmètre passe en validation officielle. `search_plan.json`, `generated_triples.json` et `search_counts.json` distinguent les lignes par périmètre des configurations uniques. Une reprise identique vérifie et réutilise les matrices complètes ; elle refuse un plan ou des entrées modifiés.

## Compatibilité des modèles LambdaRank

Sur cette machine, les bibliothèques natives LightGBM et PyTorch ont provoqué des erreurs de segmentation ou des blocages dans un même processus. Un simple changement de l'ordre d'import n'a pas suffi. Les finalistes LambdaRank utilisés en inférence sont donc convertis en copies NumPy autonomes de leurs arbres, sans réentraînement et sans modification des modèles originaux.

`scripts/export_numpy_rankers.py` accepte `--registry`, `--output` et `--workers`. Par défaut, il lit `reports/research_20260906/model_registry.json` et écrit sous `outputs/research_20260906/numpy_rankers/`, dans des processus isolés. Pour chaque copie complète, il compare exactement les scores natifs et convertis sur les 349 requêtes de validation et les 24 280 candidats, puis reproduit les métriques sauvegardées. Les empreintes et vérifications figurent dans `<nom>/conversion.json`. L'option `--limit` ne produit qu'un contrôle partiel, refusé par la préparation des ensembles.

La préparation utilise les conversions vérifiées du répertoire `numpy_rankers/` et leurs matrices de validation. Elle refuse une conversion incomplète, modifiée ou ne reproduisant pas ses preuves. Ces fichiers supplémentaires n'altèrent pas le contrat des quatre exports historiques. Aucun résultat de test ne sert à cette conversion.

## Examiner les résultats historiques du 27 août 2026

Le [notebook](../notebooks/01_retrieval_study.ipynb) est le parcours de lecture. Le [rapport de décision](../reports/scientific_reset_v2/validation_decision_development.md) contient les tableaux de référence.

```bash
make summary
```

Cette commande vérifie les empreintes des fichiers des dix validations historiques et recalcule les moyennes depuis les résultats par requête. Elle écrit la synthèse dans `reports/academic/validation_summary.csv`. Elle vérifie les preuves sauvegardées sans réentraîner de modèle ni consulter le test final.

Les preuves locales d'un résultat se trouvent dans :

```text
outputs/protocols/scientific_reset_v2/<protocole>/
  catalog.csv
  train.csv
  val.csv
  test.csv
  audit.json
  manifest.json

outputs/experiments/scientific_reset_v2/<protocole>/<système>/validation/
  metrics.json
  queries.csv
  manifest.json
```

Les candidats appris ont également une configuration et un historique d'entraînement. Le champ `stage` doit valoir `validation`. Les manifestes d'évaluation actuels déclarent `test_split_read: false`.

## Vérifier l'export et ouvrir la démonstration

```bash
make validate-export
make demo
```

Les deux commandes sont indépendantes. La seconde fonctionne sans les données privées. Le premier contrôle vérifie notamment l'alignement entre vecteurs et lignes de métadonnées. Les dimensions attendues pour l'export historique présent sont 24 280 parfums, 1 679 notes et 256 composantes. Un échec en l'absence des fichiers locaux est attendu ; aucun téléchargement automatique ne les remplace.

La vérification de l'export ne valide pas la provenance des données d'entraînement. Les vecteurs restent un contrôle historique exclu de la sélection v2.

## Reconstruire les partitions

Les entrées requises sont le catalogue stable et les trois fichiers `outputs/splits/reminds_me_{train,val,test}.csv`. Le constructeur rassemble les relations historiques, ignore leur ancien découpage et attribue les partitions v2 de façon déterministe.

Pour une nouvelle exécution de développement, utiliser un répertoire distinct des preuves conservées :

```bash
python scripts/build_scientific_reset_protocols.py \
  --config configs/scientific_reset_v2.yaml \
  --metadata outputs/embeddings/perfume_metadata.csv \
  --relations-dir outputs/splits \
  --output-root outputs/protocols/scientific_reset_v2_local \
  --allow-dirty-development
```

Cette option marque explicitement les sorties non canoniques lorsque le code est modifié. Une exécution canonique demande une révision Git propre du code revu, puis la même commande sans `--allow-dirty-development`. Il ne faut pas retirer manuellement les marqueurs de développement dans les manifestes.

## Réévaluer les références

Pour vérifier les deux références admissibles avec les partitions v2 déjà présentes :

```bash
make validate-v2
```

Les nouveaux résultats sont écrits séparément dans `outputs/experiments/academic_reference_check/`. Avec le code corrigé, le composite atteint 0,220274 de NDCG@10 pondérée sur la validation inductive, contre 0,204724 dans les sorties historiques. Une différence entre ces deux fichiers de résultats est donc attendue : le calcul conserve désormais les accords. Le diagnostic sans accords est conservé séparément dans `outputs/research_20260906/baselines/metadata_composite_historical_missing_accords/` ; il ne faut pas réintroduire l'erreur dans le prétraitement pour obtenir une égalité historique.

Pour utiliser les partitions nouvellement construites :

```bash
python scripts/run_scientific_reset.py \
  --config configs/scientific_reset_v2.yaml \
  --protocol inductive \
  --system metadata_composite \
  --system tfidf_notes \
  --protocol-root outputs/protocols/scientific_reset_v2_local \
  --output-root outputs/experiments/scientific_reset_v2_local
```

Le script classe chaque requête face au catalogue complet, exclut son identité et utilise l'identifiant du parfum pour départager les égalités. Les statistiques de TF-IDF utilisent le catalogue connu. La métrique principale est la moyenne par requête de la NDCG@10 pondérée.

Pour le diagnostic transductif, remplacer `--protocol inductive` par `--protocol transductive_catalog`. Les relations positives d'entraînement sont alors retirées des candidats à retrouver. Les deux protocoles se rapportent séparément.

## Réentraîner un candidat fixe

```bash
python scripts/run_scientific_reset.py \
  --config configs/scientific_reset_v2.yaml \
  --protocol inductive \
  --system graph_free_note_accord \
  --protocol-root outputs/protocols/scientific_reset_v2_local \
  --output-root outputs/experiments/scientific_reset_v2_local
```

Le second candidat se nomme `graph_aware_note_accord_masked`. Les paramètres sont définis dans la configuration ; ce parcours historique sélectionne l'époque sur la validation. Un nouvel entraînement avec le code corrigé voit les accords restaurés et ne constitue donc pas une reproduction stricte du point de sauvegarde du 27 août. La campagne `research_20260906` emploie une sélection interne issue du train avant l'évaluation des finalistes. Une évaluation complète à chaque époque peut être longue sur processeur.

Ces commandes ne publient pas de nouvel export stable. Le chemin `outputs/embeddings/` doit conserver ses quatre fichiers obligatoires tant qu'aucun candidat n'a passé le processus explicite de promotion.

## Geler un candidat et enregistrer sa confirmation unique

Le script v2 historique accepte uniquement l'étape `validation`. Les candidats du 27 août régressaient face à la référence sur la validation principale ; leur évaluation finale n'avait pas été ouverte. Pour la campagne du 6 septembre, les hyperparamètres ont été recherchés sur le sous-ensemble interne du train, puis le candidat a été figé avant sa confirmation. `ensemble_2779` a maintenant consommé cette ouverture unique, conformément au [protocole](../reports/research_20260906/protocol.md).

Les deux actions appartiennent au même script. Les exemples suivants documentent le mécanisme de gel et de confirmation ; ils ne sont plus des étapes à relancer pour cette campagne. Consulter le reçu conservé pour en relire le résultat, sans changer de répertoire pour contourner l'usage unique. Les variables du gel désignent le modèle retenu et ses preuves :

```bash
python scripts/confirm_research_candidate.py freeze \
  --model "$CANDIDATE_MODEL" \
  --validation-dir "$CANDIDATE_VALIDATION_DIR" \
  --name "$CANDIDATE_NAME" \
  --description "$CANDIDATE_DESCRIPTION" \
  --output-dir outputs/research_20260906/final_confirmation
```

Le gel exige un intervalle bootstrap apparié à 95 % du gain de NDCG@10 pondérée strictement positif, ainsi que des écarts ponctuels non négatifs de Hit@10 et MRR. Il reproduit les rangs de validation, puis lie le modèle, le catalogue, le train, les deux preuves de validation et les sources dans `selection.json`. Les empreintes incluent les modules Python, les scripts, les alias de notes, `pyproject.toml` et `requirements-research.lock`. L'empreinte attendue du test est copiée depuis son manifeste sans lire le fichier test.

Après le gel, l'action séparée de confirmation employait la sélection figée :

```bash
python scripts/confirm_research_candidate.py confirm \
  outputs/research_20260906/final_confirmation/selection.json
```

Cette action vérifie le gel puis crée `test_opened.json` avant la lecture des issues réservées. Elle compare le candidat à la référence composite corrigée et au TF-IDF, puis écrit `confirmation.json`. Un second appel est refusé, y compris après une interruption survenue après l'ouverture. Ce reçu doit être conservé ; il ne sert pas à choisir de nouveaux réglages ni à essayer un autre candidat sur le même test.

La configuration retenue combine 75 % de `graded_name_15` et 25 % de `diffusion_metadata_8bb4d80857`, après normalisation min–max par requête. Cette seconde branche mélange un composite descriptif et de métadonnées avec une diffusion du graphe de poids interne 0,15. La validation officielle atteint 0,261786 contre 0,220274 pour la référence. L'écart de validation face au meilleur arbre individuel, +0,005670, a un intervalle `[−0,003981 ; +0,016328]` : sa supériorité sur cet arbre n'est pas établie. Le test final compare uniquement les références prévues, pas tous les finalistes de la campagne.

`scripts/select_recommender.py` installe ensuite un pointeur local avec `--model`, `--name`, `--description` et `--validation-queries`. L'argument optionnel `--confirmation` attache un reçu existant du modèle exact. Le programme reproduit la validation avant de remplacer `outputs/recommender/selection.json` ; il ne rouvre pas les relations du test. Son champ `status_label` est la référence pour le statut courant. Une sélection sans reçu demeure une sélection de développement sur validation. `scripts/diagnose_selected_recommender.py --selection outputs/recommender/selection.json` vérifie les preuves puis produit des diagnostics de validation, sans changer les paramètres.

Les scripts d'évaluation historiques et les anciennes commandes de génération d'articles suivent d'autres protocoles. Ils sont décrits dans la [carte du projet](project_map.md) et ne doivent pas remplacer le parcours v2 pour établir les résultats actuels.

## Limites d'accès

Les extractions brutes Fragrantica mentionnées dans les anciens scripts sont absentes sous leurs chemins attendus. Les droits de redistribution du catalogue, des relations et des vecteurs ne sont pas vérifiés. Voir [description des données](data_statement.md). Le projet ne comprend pas de formules, de données moléculaires, de concentrations, de mesures de drydown ou de panel sensoriel.

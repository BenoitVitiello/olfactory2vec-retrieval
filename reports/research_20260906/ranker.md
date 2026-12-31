# Classement supervisé de paires de parfums

Cette expérience apprend à retrouver les rapprochements exprimés dans les
relations communautaires locales. La cible n'est ni une distance sensorielle
mesurée ni la préférence personnelle d'un utilisateur.

## Protocole

Le catalogue comporte 24 280 lignes. Les caractéristiques sont construites sur
les descriptions du catalogue, sans embeddings historiques. L'entraînement
utilise exclusivement les relations du protocole inductif Scientific Reset v2.
Une validation interne retire toutes les relations incidentes à 663 identités
de requête sélectionnées par hachage déterministe, représentant 666 requêtes. Les hyperparamètres sont
choisis sur ces 666 requêtes. Les 349 requêtes de validation officielle sont
réservées à un finaliste par ensemble de caractéristiques.

Chaque requête est classée contre l'ensemble du catalogue. Le calcul des
métriques exclut ses alias d'identité et départage les égalités par identifiant.
Le fichier de test n'est pas lu par cette recherche.

## Représentations comparées

- **Notes seules** : Jaccard, cosinus binaire, couvertures dans les deux sens,
  intersections, tailles des listes, cosinus TF-IDF et Jaccard pondéré par IDF ;
  calculs sur les notes réunies, les positions de la pyramide et chaque étage.
  Les notes composées de plusieurs mots restent des unités distinctes.
- **Notes et métadonnées** : caractéristiques précédentes, accords, disponibilité
  des champs, marque commune, genre commercial, année, notes des utilisateurs
  et nombre d'évaluations.
- **Diagnostic avec noms** : caractéristiques précédentes et proximité des noms
  par mots et fragments de 3 à 5 caractères. Cette branche peut reconnaître des
  familles de produits et des variantes ; elle ne constitue pas une preuve de
  similarité olfactive.

Une correction commune du chargement préserve les accords déjà présents dans
le catalogue : 24 063 descriptions en disposent. Cette correction n'ajoute
aucune donnée et impose de comparer les modèles aux références recalculées.

## Apprentissage et sélection

La grille fixée avant la recherche comporte 30 configurations : régression
logistique, ExtraTrees, HistGradientBoosting, classification LightGBM et
LambdaRank, avec deux réglages par famille et trois ensembles de
caractéristiques. La sélection maximise le weighted nDCG@10 interne.
Les graines sont fixées et le calcul est limité à deux threads.

Les relations observées sont augmentées par leur direction inverse et
dédupliquées. Leur poids vaut la racine du champ `edge_weight`, plafonné entre
0,1 et 10 avant cette racine. Ce champ local dépend du nombre de votes : il ne
constitue pas une mesure de certitude sensorielle. Les négatifs observés ont un
multiplicateur de 0,5.
Des candidats tirés aléatoirement et par partage de notes ou de marque sont
ajoutés avec un poids de 0,15. Leur pertinence est **inconnue** : ils ne sont pas
présentés comme des négatifs vérifiés. Leurs deux extrémités appartiennent aux
identités d'entraînement. Une identité tenue à l'écart ne reçoit donc pas de
pseudo-étiquette.

La construction interne fournit 124 468 paires, dont 31 778 relations observées
après augmentation et 92 690 paires sans jugement connu. Le plan complet se
trouve dans `outputs/research_20260906/ranker/search_plan.json`.

Deux extensions limitées à quatre configurations chacune ont été fixées au vu
des résultats internes, avant leur propre évaluation. La première ajoute la
popularité relationnelle des candidats : nombres de voisins positifs et
négatifs, total, poids cumulé des liens positifs et fraction positive. Une
relation réciproque ne compte qu'une fois. Le calcul utilise exclusivement les
relations d'entraînement. Pour une paire d'entraînement observée, sa propre
relation est retirée du calcul du degré ; cette précaution évite que son
étiquette soit encodée dans ses caractéristiques.

La seconde extension compare deux modèles LightGBM/LambdaRank avec contraintes
monotones sur les similarités et deux modèles entraînés avec des paires
inconnues plus difficiles. Ces dernières sont tirées parmi les 64 meilleurs
voisins d'un score descriptif fixe et reçoivent un poids de 0,05. La monotonie
exprime un choix de modélisation : à autres caractéristiques fixées, augmenter
une mesure de proximité des descriptions ne doit pas abaisser le score. Elle
n'établit pas une loi de la perception.

## Résultats

Les **38 configurations** prévues ont été évaluées sur les 666 requêtes internes. Un finaliste de chaque régime a ensuite été ajusté sur tout l’entraînement et évalué sur les 349 requêtes de validation officielle. Aucun résultat de test final n’entre dans ce rapport.

| Régime | Finaliste | nDCG pondéré interne | nDCG pondéré validation | Hit@10 validation | MRR validation |
|---|---|---:|---:|---:|---:|
| Notes seules | LambdaRank, 15 feuilles | 0.1818 | 0.1797 | 0.3181 | 0.2444 |
| Notes, accords, métadonnées | LambdaRank, 15 feuilles | 0.2493 | 0.2405 | 0.3983 | 0.3027 |
| Métadonnées et noms | LambdaRank, 15 feuilles | 0.2916 | 0.2561 | 0.4327 | 0.3254 |
| Métadonnées et degrés | LambdaRank, 15 feuilles | 0.2438 | 0.2218 | 0.3811 | 0.2790 |
| Métadonnées, monotonie | LambdaRank, 15 feuilles | 0.2553 | 0.2421 | 0.4155 | 0.3005 |

La référence commune avec accords préservés atteint **0,2203** sur la validation officielle. Le modèle avec noms atteint **0,2561** ; son apport inclut la reconnaissance lexicale de familles de produits. Le modèle sans noms atteint **0,2405**, et la variante monotone **0,2421**. Ces écarts sont des observations de développement : la confirmation indépendante appartient au protocole final de la campagne.

L’ajout des degrés communautaires n’améliore pas ici le modèle de métadonnées. Le réglage qui traite des voisins très proches mais non jugés comme des exemples négatifs de faible poids dégrade aussi le classement interne : **0,2234** pour LightGBM et **0,2227** pour LambdaRank. Ce résultat est compatible avec la présence de faux négatifs dans les paires non jugées ; il ne permet pas d’en mesurer directement la proportion.

Chaque dossier de finaliste contient le modèle ajusté sur tout l’entraînement, sa configuration et les résultats par requête. Le dossier interne contient également un modèle autonome, les scores float64 et les identifiants dans leur ordre exact. Une reconstruction indépendante a reproduit les métriques à une tolérance de 1e-10. Le tableau complet des 38 essais est conservé dans `outputs/research_20260906/ranker/all_38_inner_models.csv`.

## Limites

Le nombre de relations observées est faible par rapport aux paires possibles.
Une recommandation absente des annotations peut être pertinente. Les noms,
marques et nombres d'avis peuvent capturer des habitudes de comparaison ou de
popularité. Les observations n'identifient pas des utilisateurs individuels :
cette tâche évalue la recherche de parfums apparentés, pas une recommandation
personnalisée. Aucune donnée de formule, molécule, concentration, évolution
temporelle du parfum ou panel sensoriel n'est disponible.

## Chargement local sur macOS

La coexistence des bibliothèques natives locales LightGBM et PyTorch a provoqué une erreur de segmentation au chargement d’un booster, puis un blocage sur une vraie opération neuronale. Changer l’ordre d’import ne suffisait pas. Les premiers contrôles `import_order_verification.json` et `mixed_runtime_verification.json` ne couvraient donc pas ce second cas et ne constituent pas la validation finale du chargement.

L’inférence utilise désormais une copie des seuils et feuilles des finalistes LambdaRank, évaluée avec NumPy. L’export conserve l’ordre des arbres, les comparaisons en double précision et les règles de valeurs manquantes ; il refuse les catégories, les objectifs de classification et les feuilles linéaires. Les modèles entraînés restent intacts. `scripts/export_numpy_rankers.py` travaille dans des processus séparés et compare chaque score converti au prédicteur natif sur les 349 requêtes de validation et les 24 280 candidats, puis reproduit les métriques enregistrées. Chaque copie possède son manifeste `outputs/research_20260906/numpy_rankers/<nom>/conversion.json`.

Le service refuse un ancien artefact contenant encore un booster natif avant de charger celui-ci. Les encodeurs neuronaux sont conservés avec leurs vecteurs déjà appris. Les tests natifs de LightGBM s’exécutent dans des processus bornés, séparés des tests PyTorch. Un noyau ayant déjà chargé les deux bibliothèques doit être redémarré ; aucun remplacement de bibliothèque système ni contournement d’OpenMP n’est utilisé.

Les neuf conversions ont conservé exactement **76 263 480 scores**, avec une erreur maximale nulle. La revue indépendante a également comparé les quatre matrices graduées aux caches historiques : leurs **33 894 880 valeurs**, leurs identifiants et les empreintes des fichiers `.npy` sont identiques. Les preuves sont dans `numpy_rankers/independent_graded_cache_audit.json` et `ranker/portable_runtime_verification.json`. La suite complète termine avec **227 tests réussis**.

Le parcours Streamlit a été contrôlé avec le vrai modèle de métadonnées converti : recherche de Shalimar, cinq résultats, filtre d’autres marques, recherche de notes et saisies inconnues. Les sept étapes ne produisent aucune erreur ni exception et la sélection par défaut reste inchangée. Le compte rendu et les résultats sont conservés dans `ranker/streamlit_portable_app_qa.json` et les trois fichiers `streamlit_portable_*_results.csv`.

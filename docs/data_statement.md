# Description des données

## Périmètre et provenance

Cette version utilise les fichiers déjà présents dans l'espace de travail. Aucune nouvelle collecte n'a été effectuée pour la refonte académique. Les champs du catalogue et les fichiers de relations portent des références à Fragrantica ; la chaîne complète de collecte, les conditions de réutilisation et les autorisations de redistribution ne sont pas documentées de façon suffisante.

La redistribution des données de recherche et de leurs extraits reste à vérifier. L'existence d'un fichier local ne vaut pas autorisation de le redistribuer.

## Données de la campagne locale

Le tableau décrit l’environnement de recherche initial. Le dépôt fournit dix fiches fictives dans [demo/catalog.py](../demo/catalog.py) pour essayer la recherche. Les exemples de démonstration sont indépendants du catalogue de recherche.

L'inventaire historique a été vérifié le 6 septembre 2026 ; les entrées de la campagne commencée ce jour sont précisées ci-dessous. Les chemins sont relatifs à la racine du dépôt.

| Chemin | État | Usage |
| --- | --- | --- |
| `data/fra_cleaned.csv` | Présent localement | Table historique nettoyée ; non utilisée directement par le protocole v2 |
| `data/fragrantica/fragrantica_flaresolverr.jsonl` | Absent | Extraction brute mentionnée par d'anciennes recettes |
| `data/fragrantica/fragrantica_flaresolverr.csv` | Absent | Autre format brut mentionné par d'anciennes recettes |
| `outputs/embeddings/perfume_metadata.csv` | Présent localement | Source du catalogue v2 historique ; conservée dans l'export stable |
| Les quatre fichiers de l'export stable | Présents localement | Interface existante, contrôle historique pour les vecteurs |
| `outputs/splits/reminds_me_train.csv` | Présent localement | Source de relations déjà résolues |
| `outputs/splits/reminds_me_val.csv` | Présent localement | Source de relations déjà résolues |
| `outputs/splits/reminds_me_test.csv` | Présent localement | Source de relations déjà résolues |
| `outputs/protocols/scientific_reset_v2/` | Présent localement | Nouvelles partitions v2 et audits |
| `outputs/experiments/scientific_reset_v2/` | Présent localement | Résultats de validation, manifestes et points de sauvegarde |
| `outputs/protocols/scientific_reset_v2/inductive/catalog.csv` | Présent localement | Catalogue ordonné de la campagne et du nouveau moteur sélectionné |
| `outputs/research_20260906/` | Présent localement | Grilles, modèles, preuves internes/de validation et reçu de confirmation unique |

`data/` et `outputs/` sont ignorés par Git. Un clone du dépôt ne fournit donc pas ces données, même si des rapports textuels suivis par Git en décrivent les résultats.

Le contrat d'export comporte exactement ces quatre fichiers obligatoires :

```text
outputs/embeddings/perfume_embeddings.npy
outputs/embeddings/perfume_metadata.csv
outputs/embeddings/note_embeddings.npy
outputs/embeddings/note_metadata.csv
```

## Unités et champs

Une ligne du catalogue correspond à un identifiant de parfum. Le regroupement d'identités v2 distingue les alias et doublons de catalogue : 24 280 lignes correspondent à 24 057 groupes d'identité. Les requêtes de classement restent définies au niveau de l'identifiant de parfum.

Le catalogue inclut les noms, marques, genres commerciaux, années, notes moyennes et nombres de votes, les notes de tête/cœur/fond, les accords, des URL et des identifiants. La disponibilité d'une colonne ne garantit pas un contenu exploitable.

Couverture des **listes parsées non vides**, recalculée pour la campagne dans le [profil des données](../reports/research_20260906/data_profile.json), avec l'empreinte du catalogue source :

| Liste parsée | Lignes couvertes | Total |
| --- | ---: | ---: |
| Notes de tête | 24 274 | 24 280 |
| Notes de cœur | 24 273 | 24 280 |
| Notes de fond | 24 275 | 24 280 |
| Accords | 24 063 | 24 280 |

Le manifeste historique v2 indiquait une couverture globale de la pyramide de 24 280 lignes. Ce contrôle de champs non vides n'avait pas la même définition que le comptage des listes après parsing : il ne garantit pas que chaque étage contient une note exploitable. Les couvertures historiques des autres métadonnées sont conservées séparément :

| Champ exploitable | Lignes couvertes | Total |
| --- | ---: | ---: |
| Marque | 24 280 | 24 280 |
| Genre commercial | 24 063 | 24 280 |
| Note moyenne | 24 063 | 24 280 |
| Nombre de votes | 24 063 | 24 280 |
| Année | 22 026 | 24 280 |

Le manifeste historique indiquait zéro ligne exploitable pour les accords. La cause est désormais identifiée : le prétraitement ignorait la colonne exportée `accords` et la remplaçait par une liste vide quand les anciennes colonnes `mainaccord*` étaient absentes. Les données sources locales contenaient donc déjà ces accords ; aucune nouvelle collecte n'a été nécessaire. La correction les conserve et laisse 217 fiches sans accords. Les résultats historiques restent associés au prétraitement défectueux ; la [campagne du 6 septembre](../reports/research_20260906/protocol.md) recalcule les références avant de comparer de nouveaux modèles.

## Construction du protocole v2

Les trois tables historiques de relations sont réunies et leurs anciennes étiquettes de partition sont ignorées. Il ne faut pas confondre le fichier historique nommé `reminds_me_test.csv`, qui est une source de ce repartitionnement, avec le test final v2 tenu à l'écart de la recherche de modèles.

L'[audit v2](../reports/scientific_reset_v2/protocol_audit_development.md) compte 71 006 lignes de relations orientées : 15 477 positives, 33 719 négatives et 21 810 neutres avant exclusions. Les conflits de labels concernent 711 lignes ; 70 lignes relient une identité à elle-même. Les doublons, relations réciproques et alias font l'objet de contrôles explicites.

Les règles sont fixées dans [`configs/scientific_reset_v2.yaml`](../configs/scientific_reset_v2.yaml) :

- une borne de Wilson d'au moins 0,50 définit une relation positive ;
- une borne d'au plus 0,25 définit un signal négatif ; une règle complémentaire s'applique lorsque les votes négatifs dépassent les positifs et qu'au moins un vote négatif est présent ;
- les partitions sont déterministes avec la graine 42 ;
- en inductif, aucune ancre de validation ou de test n'est incidente à une relation d'entraînement retenue ;
- en transductif, chaque groupe de relation non orientée appartient à une seule partition.

Les catalogues complets restent disponibles pour les caractéristiques des deux protocoles. Les résultats actuels ne décrivent pas une collecte prospective ni un découpage temporel.

## Usage dans la campagne commencée le 6 septembre

La campagne comprend **799 configurations individuelles et 2 111 configurations de fusion, soit 2 910 au total**, contrôles et extensions compris. Elle a comparé 28 finalistes et 3 références sur validation officielle. La recherche de fusion disposait de 26 composants ; le moteur retenu en utilise deux. Ces nombres comptent des réglages, pas autant d'architectures. Voir le [registre des recherches individuelles](../reports/research_20260906/search_inventory.csv) et le [rapport de campagne](../reports/research_20260906/report.md).

La recherche de paramètres utilise les seuls fichiers `catalog.csv`, `train.csv` et `val.csv` du protocole inductif v2. Le sous-ensemble interne contient 666 requêtes correspondant à 663 identités ; la validation officielle contient 349 requêtes correspondant à 347 identités. Toutes les relations incidentes aux identités internes sont retirées de leur train d'ajustement. Les vocabulaires, IDF et représentations non supervisées peuvent utiliser les descriptions du catalogue complet connu. Après gel du candidat, une confirmation unique a porté sur 360 requêtes du test réservé. Aucune nouvelle sélection n'a suivi cette ouverture.

Les modèles supervisés distinguent les relations positives et négatives observées des paires non jugées employées pour l'apprentissage. Ces dernières peuvent être pertinentes ; leur échantillonnage ne constitue pas une nouvelle annotation. Les métriques classent tous les candidats admissibles et ne donnent de gain qu'aux rapprochements positifs observés.

Les copies NumPy des finalistes LambdaRank sont des conversions vérifiées des modèles locaux, nécessaires à la coexistence avec les modèles PyTorch sur cette machine. Elles n'ajoutent ni données ni apprentissage. Les modèles entraînés et les quatre exports stables sont conservés. Le reçu de confirmation (fichier local `outputs/research_20260906/final_confirmation/confirmation.json`) établit l'amélioration d'`ensemble_2779` face à la référence composite corrigée sur le test local. Le statut du moteur effectivement installé figure dans `outputs/recommender/selection.json` ; le reçu de recherche et l'installation du service restent deux opérations distinctes.

## Biais et informations manquantes

Les pyramides publiées reflètent des choix de description. Les votes communautaires peuvent dépendre de la notoriété, de la disponibilité, des variantes de marque et du public du site. Les absences de relations sont des observations manquantes, pas des dissemblances confirmées.

Le projet ne contient pas de formules, de données moléculaires, de concentrations, de mesures du drydown ou de panel sensoriel. Les labels ne permettent pas d'interpréter les scores comme une distance sensorielle objective.

Les explications de la démonstration doivent rester attachées aux données observées, par exemple les notes communes ou les métadonnées affichées. Elles ne doivent pas déduire une composition réelle, un dosage ou une évolution sur peau.

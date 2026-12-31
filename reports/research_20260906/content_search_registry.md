# Registre des expériences de contenu, de mélange et de diffusion

État du 7 septembre 2026, pour la campagne commencée le 6. Ce registre couvre une partie de la campagne, distincte des classeurs de paires à caractéristiques agrégées, des encodeurs neuronaux et des ensembles pilotés dans les autres rapports.

**665 configurations ont été évaluées sur le split interne**, contrôles et variantes de préparation compris. Elles ne représentent pas 665 architectures différentes : plusieurs configurations changent seulement un poids, une normalisation ou le nombre de graines. Les six dossiers de recherche contiennent chacun une grille enregistrée avant leurs évaluations et autant de preuves internes que de configurations prévues. Douze finalistes ont été évalués sur la validation officielle ; aucune de ces expériences n'a ouvert le test final.

| Série | Configurations internes | Finalistes officiels | Grille et paramètres | Preuves de validation | Rapport |
|---|---:|---:|---|---|---|
| Cosinus atomique, Tversky, BM25, SVD | 117 | 4 | Grille contenu (fichier local `outputs/research_20260906/content/grid.json`) | Finalistes (fichier local `outputs/research_20260906/content/finalists.json`) | [Contenu](content.md) |
| Cooccurrences PPMI–SVD | 12 | 1 | Grille PPMI (fichier local `outputs/research_20260906/content/ppmi/grid.json`) | Finaliste (fichier local `outputs/research_20260906/content/ppmi/finalists.json`) | [Contenu](content.md) |
| Mélanges transparents, contenu et métadonnées brutes | 273 | 2 | Grille des mélanges (fichier local `outputs/research_20260906/transparent/grid.json`) | Finalistes (fichier local `outputs/research_20260906/transparent/finalists.json`) | Mélanges (fichier local `outputs/research_20260906/transparent/report.md`) |
| Même grille métadonnées avec marques normalisées | 137 | 1 | Grille de normalisation (fichier local `outputs/research_20260906/transparent/normalized/grid.json`) | Finaliste (fichier local `outputs/research_20260906/transparent/normalized/finalists.json`) | Normalisation et marque (fichier local `outputs/research_20260906/transparent/normalized/report.md`) |
| Diffusion du graphe à partir de graines de contenu | 108 | 2 | Grille de diffusion (fichier local `outputs/research_20260906/diffusion/grid.json`) | Finalistes (fichier local `outputs/research_20260906/diffusion/finalists.json`) | [Diffusion](diffusion.md) |
| Coefficients appris par note atomique, sans SVD | 18 | 2 | Grille des poids de notes (fichier local `outputs/research_20260906/sparse_note_weights/grid.json`) | Finalistes (fichier local `outputs/research_20260906/sparse_note_weights/finalists.json`) | [Poids de notes](sparse_note_weights.md) |
| **Total de cette sous-campagne** | **665** | **12** | | | |

Dans les 117 premières configurations, le cosinus compte 33 essais, Tversky 39, BM25 27 et SVD 18. Les 12 variantes PPMI portent donc la recherche initiale de descripteurs à 129 configurations réparties en cinq familles. L'hybride brut comprend 136 configurations de contenu et 137 de métadonnées. L'extension normalisée reprend ces mêmes 137 poids de métadonnées, sans changer la plage de recherche après les résultats officiels.

## Sources de code et de données

| Élément | Source exécutable | Vérifications dédiées |
|---|---|---|
| Notes atomiques, Tversky, BM25, SVD et PPMI | [content_models.py](../../olfactory2vec/experiments/content_models.py), [runner](../../scripts/run_content_search.py) | [test_content_models.py](../../tests/test_content_models.py) |
| Composantes explicites, Sobol et normalisation des marques | [transparent_hybrid.py](../../olfactory2vec/experiments/transparent_hybrid.py), [runner](../../scripts/run_transparent_hybrid_search.py) | [test_transparent_hybrid.py](../../tests/test_transparent_hybrid.py) |
| Graphe ajusté sur train, choix des graines et diffusion | [graph_diffusion.py](../../olfactory2vec/experiments/graph_diffusion.py), [runner](../../scripts/run_graph_diffusion_search.py) | [test_graph_diffusion.py](../../tests/test_graph_diffusion.py) |
| Produits de notes atomiques et régression logistique L2 | [sparse_note_weights.py](../../olfactory2vec/experiments/sparse_note_weights.py), [runner](../../scripts/run_sparse_note_weights.py) | [test_sparse_note_weights.py](../../tests/test_sparse_note_weights.py) |
| Chargement vérifié et split interne commun | [research_common.py](../../olfactory2vec/experiments/research_common.py) | Protocole et empreintes des entrées (fichier local `outputs/research_20260906/search_protocol.json`) |
| Métriques, filtrage des identités et ex æquo | [scientific_reset_metrics.py](../../olfactory2vec/evaluation/scientific_reset_metrics.py) | Résultats `queries.csv` et `evidence.json` de chaque essai |

Les données proviennent exclusivement de `catalog.csv`, `train.csv` et `val.csv` du protocole inductif v2 local, chargés avec vérification des manifestes. La correction des accords utilise les valeurs déjà présentes. Les descripteurs du catalogue connu peuvent entrer dans les statistiques non supervisées ; les labels réservés aux requêtes internes ne sont jamais utilisés pour ajuster les graphes. Les essais gardent les 24 280 candidats du catalogue avant exclusion de l'identité de la requête.

Les marqueurs de développement et les fichiers historiques sont conservés. Les chemins sous `outputs/` pointent vers les preuves locales, ignorées par Git : un clone seul ne suffit pas à les ouvrir. Le gel d'un candidat final doit inclure les empreintes du modèle, du code et des entrées ; ce registre n'affirme pas que le code est resté identique entre toutes les étapes de développement.

## Ordre de développement et résultats à retenir

La grille de contenu et l'extension PPMI sont déclarées avant leurs propres résultats officiels. Les mélanges transparents sont proposés ensuite, puis leur normalisation, puis la diffusion et enfin la pondération supervisée des notes individuelles. Chaque extension documente ce contexte ; il ne s'agit pas d'un plan intégralement fixé avant toute la campagne. Dans chaque série, les réglages utilisent seulement les 666 requêtes internes, puis un finaliste par famille ou régime est évalué sur les 349 requêtes officielles.

Le meilleur hybride brut ou normalisé atteint 0,228449 de NDCG@10 pondérée officielle, contre 0,220274 pour la référence corrigée. Le gain apparié de 0,008175 n'est pas confirmé par son intervalle bootstrap à 95 % `[−0,000705 ; 0,017747]`. Une analyse diagnostique montre qu'il est surtout concentré sur les requêtes ayant des positives de même marque. Les deux diffusions gagnent sur le split interne et perdent en validation officielle. Ces constats sont conservés, sans supprimer les essais défavorables ni attribuer leurs gains à une fidélité sensorielle démontrée.

Les 19 tests dédiés aux quatre modules passent. Les matrices sont finies, alignées avec leurs identifiants, et les modèles rechargés reproduisent les scores vérifiés. Aucun de ces résultats ne mesure les préférences individuelles, la composition chimique ou l'évolution sur peau. Le catalogue ne contient pas de formules, de données moléculaires, de concentrations, de mesures de drydown ou de panel sensoriel.

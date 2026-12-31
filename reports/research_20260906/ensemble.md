# Fusion des finalistes

La recherche combine 26 composants choisis dans les familles individuelles. Chaque famille a retenu ses réglages sur les requêtes internes ; leurs scores internes viennent de modèles ajustés sans les relations de ces requêtes. Les modèles de validation sont réajustés sur tout le train officiel lorsque la méthode est supervisée.

Le plan de fusion a été écrit avant ses évaluations. Il contient des scores isolés et toutes les paires, avec les poids 0,25/0,75, 0,50/0,50 et 0,75/0,25. Chaque paire est examinée après normalisation min-max ou fusion des rangs RRF60. La recherche distingue l’accès ou non aux noms commerciaux. Les configurations communes aux deux périmètres sont calculées une seule fois.

Une extension déclarée dans ce plan ajoute un troisième composant à la meilleure paire interne de chaque périmètre. Son poids est 0,10, 0,25 ou 0,50 ; la proportion entre les deux premiers et leur normalisation sont conservées. Les triples sont comparés aux scores isolés et aux paires sur les mêmes requêtes internes. Seul le gagnant de chaque périmètre passe ensuite sur validation.

Le total est de **1 976 configurations uniques de scores isolés/paires et 135 triples**, soit **2 111 configurations de fusion**. Les deux périmètres produisent 3 652 lignes de résultats, dont certaines répètent la même configuration. Avec les 799 configurations individuelles, la campagne compte **2 910 configurations**, pas autant d’architectures ou d’entraînements distincts.

## Résultats des deux finalistes

| Périmètre | Partition | NDCG pondérée | Hit@10 | MRR |
|---|---|---:|---:|---:|
| Sans noms | inner | 0.286983 | 0.509009 | 0.403396 |
| Sans noms | validation | 0.242172 | 0.418338 | 0.304846 |
| Avec noms | inner | 0.330902 | 0.567568 | 0.465703 |
| Avec noms | validation | 0.261786 | 0.449857 | 0.326247 |

Les résultats internes et officiels portent sur des requêtes différentes. Le niveau interne plus élevé ne constitue pas un gain attendu sur de nouvelles requêtes.

## Modèles retenus

La fusion sans noms utilise 37,5 % de la branche de contenu/métadonnées avec diffusion, 37,5 % du LambdaRank gradué sans noms et 25 % de la diffusion fondée sur le contenu seul. Son score officiel de 0,242172 est très proche du LambdaRank monotone individuel sans noms (0,242147).

La fusion avec noms utilise **75 % de LambdaRank gradué** et **25 % de la branche de contenu/métadonnées avec diffusion**. Les deux scores sont normalisés min-max séparément pour chaque requête. Le minimum et le maximum portent sur les scores du catalogue entier, comme pendant la sélection ; l’exclusion des alias intervient ensuite dans le classement évalué.

La branche de diffusion mélange elle-même son score de contenu et un score transféré par les relations du train, avec un coefficient de diffusion de 0,15. Elle part de dix voisins descriptifs, sans correction par degré et sans pénalité négative dans le réglage retenu. Le poids de 25 % ne signifie donc pas que le modèle final attribue 25 % d’importance causale au graphe.

La fusion avec noms est la meilleure moyenne officielle parmi les candidats admissibles. Face à la référence corrigée (0,220274), elle obtient 0,261786 de NDCG pondérée, un delta de +0,041512 et un intervalle apparié à 95 % de [+0,021555 ; +0,062882]. Hit@10 et MRR progressent aussi. Les poids restent ceux choisis en interne.

Face au meilleur arbre individuel avec noms, le delta est seulement +0.005670, avec un intervalle à 95 % [-0.003981 ; +0.016328]. Cet intervalle contient zéro : la validation n’établit pas un avantage net sur ce second candidat. La confirmation finale a comparé le modèle figé à la référence composite corrigée et au TF-IDF historique, sans évaluer tous les finalistes sur le test. Sur 360 requêtes, la fusion atteint 0,286243 de NDCG pondérée contre 0,236426 pour la référence corrigée (+21,1 %). Le delta apparié est de +0,049817, intervalle à 95 % [+0,026396 ; +0,073403]. Le [rapport final](report.md) et le reçu de confirmation (fichier local `outputs/research_20260906/final_confirmation/confirmation.json`) conservent les trois métriques et la preuve du gel préalable.

## Preuves et reproduction

- `outputs/research_20260906/ensemble/search_plan.json` : grille, règle des triples et empreintes des entrées/sources.
- `generated_triples.json`, `inner_search.csv`, `search_counts.json` et `selected_configs.json` : extension, résultats et sélection internes.
- `finalists/<nom>/model.pkl`, `inner/` et `validation/` : modèles autonomes et preuves par requête.
- [Décision de sélection](selection_decision.json) : règle d’admissibilité et candidat retenu.
- [Comparaison descriptive avec l’arbre individuel](fusion_vs_individual.json).

Les deux modèles sont des moteurs de recherche de similarité communautaire dans un catalogue connu. Ils n’utilisent ni formule, donnée moléculaire, concentration, évolution sur peau, panel sensoriel, ni préférence individuelle. Les noms, la marque et la popularité peuvent apporter des raccourcis de catalogue. Les intervalles de validation ne corrigent pas la multiplicité de la recherche.

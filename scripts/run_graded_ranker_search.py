#!/usr/bin/env python3
# ruff: noqa: E402
"""Four graded LambdaRank candidates, selected on the inner split only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from olfactory2vec.evaluation.scientific_reset_metrics import paired_bootstrap_delta
from olfactory2vec.evaluation.scientific_reset_provenance import sha256_file
from olfactory2vec.experiments.graded_ranker import (
    check_gain_recovery,
    fit_graded_ranker,
)
from olfactory2vec.experiments.pair_ranker import PairFeatures, sample_training_pairs
from olfactory2vec.experiments.research_common import (
    load_research_data,
    evaluate_scores,
    save_evaluation,
    save_search_protocol,
)

SOURCES = (
    "scripts/run_graded_ranker_search.py",
    "olfactory2vec/experiments/graded_ranker.py",
    "olfactory2vec/experiments/pair_ranker.py",
    "olfactory2vec/experiments/research_common.py",
    "olfactory2vec/preprocessing.py",
    "olfactory2vec/evaluation/scientific_reset_metrics.py",
    "tests/test_graded_ranker.py",
)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def fixed_grid(monotone=False):
    grid = [
        {
            "name": f"graded_{mode}_{leaves}",
            "features": mode,
            "family": "graded_lambdarank",
            "leaves": leaves,
            "min_leaf": min_leaf,
            "l2": l2,
            "rounds": 250,
            "seed": 42,
            "reverse": True,
            "random_per_anchor": 8,
            "hard_per_anchor": 8,
            "unknown_weight": 0.15,
            "negative_weight": 0.5,
        }
        for mode in ("metadata", "name")
        for leaves, min_leaf, l2 in ((15, 80, 10), (31, 120, 30))
    ]
    if monotone:
        return [
            {**item, "name": f"graded_{item['features']}_monotone_15", "monotone": True}
            for item in grid
            if item["leaves"] == 15
        ]
    return grid


def freeze_plan(out, monotone=False):
    plan = {
        "grid": fixed_grid(monotone),
        "selection_metric": "weighted_ndcg_at_10",
        "tie_break": "MRR then name ascending",
        "finalists": "One per information regime",
        "motivation": "Align positive LambdaRank gains with the weighted retrieval relevance",
        "gains": "Sorted unique squares of sampled positive weights; label_gain[0]=0",
        "positive_sample_weight": 1.0,
        "other_sample_weights": "Unchanged from the binary LambdaRank sampler",
        "shared_parameters": {
            "learning_rate": 0.05,
            "colsample_bytree": 0.9,
            "lambdarank_truncation_level": 15,
            "threads": 2,
        },
        "unknown_pairs": "Unjudged, not verified negatives; fitting endpoints only",
        "metadata_regime": "Notes, accords and metadata; no perfume-name features",
        "name_regime": "Additional product-name similarities; product-family diagnostic",
        "test_split_read": False,
        "new_data": False,
        "stable_embeddings_used": False,
        "full_catalog_scoring": True,
        "sources": {source: sha256_file(ROOT / source) for source in SOURCES},
    }
    if monotone:
        plan["motivation"] = (
            "Graded gains and monotonicity each improved inner results separately; "
            "test their combination in exactly two configurations"
        )
        plan["finalists"] = "Both predeclared regimes; one configuration per regime"
        plan["monotonicity"] = {
            "method": "advanced",
            "increasing_suffixes": [
                "_jaccard",
                "_cosine",
                "_coverage_source",
                "_coverage_target",
                "_shared_log",
                "_tfidf",
            ],
            "other_increasing_features": ["same_brand", "same_gender"],
            "other_features": "Unconstrained",
        }
    path = out / "search_plan.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if {key: value for key, value in saved.items() if key != "frozen_utc"} != plan:
            raise ValueError(
                "Frozen plan or source changed; use a fresh output directory"
            )
        return saved
    plan["frozen_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, plan)
    for source in SOURCES:
        destination = out / "source_snapshot" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, destination)
    return plan


def record_fitting_provenance(data, out, split):
    train = data.inner_train if split == "inner" else data.train
    check_gain_recovery(train)
    endpoint_indices = sorted(
        set(train.source_idx.astype(int)) | set(train.target_idx.astype(int))
    )
    identities = sorted(
        set(data.catalog.iloc[endpoint_indices].identity_group_id.astype(str))
    )
    if split == "inner" and set(identities).intersection(data.inner_anchor_groups):
        raise ValueError("An inner held-out identity entered the fitting relations")
    directory = out / "fitting_provenance" / split
    directory.mkdir(parents=True, exist_ok=True)
    columns = [
        name
        for name in (
            "source_id",
            "target_id",
            "source_idx",
            "target_idx",
            "label_class",
            "edge_weight",
            "split",
        )
        if name in train
    ]
    relation_path = directory / "relations.csv"
    serialized = train[columns].to_csv(index=False)
    if relation_path.exists() and relation_path.read_text() != serialized:
        raise ValueError("Saved fitting relations changed")
    relation_path.write_text(serialized)
    write_json(directory / "identity_ids.json", identities)
    payload = {
        "split": split,
        "fitting_source": "inner_train" if split == "inner" else "train",
        "fitting_rows": len(train),
        "fitting_identities": len(identities),
        "relations_sha256": sha256_file(relation_path),
        "identity_ids_sha256": sha256_file(directory / "identity_ids.json"),
        "inner_heldout_incident_relations_removed": split == "inner",
        "test_split_read": False,
    }
    write_json(directory / "manifest.json", payload)
    return payload


def save_model(model, directory):
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "model.partial.pkl"
    with temporary.open("wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(directory / "model.pkl")
    write_json(directory / "config.json", model.config)
    write_json(directory / "label_gain.json", model.label_gain.tolist())
    pd.DataFrame(
        {
            "feature": model.training_summary["feature_names"],
            "importance": model.estimator.feature_importances_,
        }
    ).sort_values("importance", ascending=False).to_csv(
        directory / "feature_importance.csv", index=False
    )


def verify_existing(directory, query_ids, perfume_ids):
    manifest = json.loads((directory / "score_cache.json").read_text())
    for filename, expected in manifest["sha256"].items():
        if sha256_file(directory / filename) != expected:
            raise ValueError(f"Cache checksum mismatch: {directory / filename}")
    if json.loads((directory / "query_ids.json").read_text()) != query_ids:
        raise ValueError("Cached query IDs differ from the declared evaluation")
    if json.loads((directory / "perfume_ids.json").read_text()) != perfume_ids:
        raise ValueError("Cached catalogue IDs differ from the declared evaluation")
    return json.loads((directory / "metrics.json").read_text())["metrics"]


def evaluate_and_cache(data, models, out, split, fitting_provenance):
    """Reuse each query's features across tree sizes; keep float64 raw scores."""
    queries = data.inner_queries if split == "inner" else data.validation_queries
    query_ids = [str(query.query_id) for query in queries]
    perfume_ids = data.catalog.perfume_id.astype(str).tolist()
    lookup = data.id_to_index
    positions = {lookup[query_id]: i for i, query_id in enumerate(query_ids)}
    pending, records = [], []
    for model in models:
        directory = out / split / model.config["name"]
        if (directory / "score_cache.json").exists():
            metrics = verify_existing(directory, query_ids, perfume_ids)
            records.append({**model.config, **metrics})
            continue
        save_model(model, directory)
        cache = np.lib.format.open_memmap(
            directory / "scores.partial.npy",
            mode="w+",
            dtype=np.float64,
            shape=(len(queries), len(data.catalog)),
        )
        pending.append((model, directory, cache))
    if not pending:
        return records
    if len({model.config["features"] for model, _, _ in pending}) != 1:
        raise ValueError("Only a common feature regime can share query matrices")
    started = time.monotonic()
    first = pending[0][0]
    for i, query_id in enumerate(query_ids):
        with threadpool_limits(limits=2):
            values = first.features.for_source(
                lookup[query_id], first.config["features"]
            )
            for model, _, cache in pending:
                prediction = model.predict_features(values)
                if not np.isfinite(prediction).all():
                    raise ValueError("Non-finite full-catalogue score")
                cache[i] = prediction
        if (i + 1) % 50 == 0 or i + 1 == len(query_ids):
            print(
                f"CACHE {split}/{first.config['features']} {i + 1}/{len(query_ids)} "
                f"seconds={time.monotonic() - started:.1f}",
                flush=True,
            )
    for model, directory, cache in pending:
        cache.flush()
        result = evaluate_scores(
            data,
            lambda index, scores=cache: scores[positions[index]],
            split=split,
            name=model.config["name"],
        )
        save_evaluation(
            result,
            directory,
            metadata={
                "config": model.config,
                "training": model.training_summary,
                "fitting_provenance": fitting_provenance,
                "selection": "Maximum inner weighted_ndcg_at_10 per regime; MRR breaks ties",
            },
        )
        # The pickle is independently loadable and reproduces raw scores exactly.
        with (directory / "model.pkl").open("rb") as handle:
            restored = pickle.load(handle)
        np.testing.assert_array_equal(restored.score(lookup[query_ids[0]]), cache[0])
        del restored
        del cache
        (directory / "scores.partial.npy").replace(directory / "scores.npy")
        write_json(directory / "query_ids.json", query_ids)
        write_json(directory / "perfume_ids.json", perfume_ids)
        files = (
            "model.pkl",
            "scores.npy",
            "query_ids.json",
            "perfume_ids.json",
            "label_gain.json",
            "config.json",
            "metrics.json",
            "queries.csv",
        )
        write_json(
            directory / "score_cache.json",
            {
                "split": split,
                "shape": [len(query_ids), len(perfume_ids)],
                "dtype": "float64",
                "rows": "query_ids.json",
                "columns": "perfume_ids.json",
                "score": "Raw LambdaRank prediction",
                "pickle_roundtrip_exact": True,
                "test_split_read": False,
                "fitting_provenance": fitting_provenance,
                "sha256": {
                    filename: sha256_file(directory / filename) for filename in files
                },
            },
        )
        record = {**model.config, **result.metrics}
        records.append(record)
        print("RESULT " + json.dumps({"split": split, **record}), flush=True)
    return records


def write_report(out, report, inner_records, final_records, monotone=False):
    comparisons = []
    reference = (
        ROOT
        / "outputs/research_20260906/baselines/metadata_composite_restored/validation/queries.csv"
    )
    if reference.exists():
        baseline = pd.read_csv(reference, dtype={"query_id": str})
        for record in final_records:
            rows = pd.read_csv(
                out / "validation" / record["name"] / "queries.csv",
                dtype={"query_id": str},
            )
            for metric in ("weighted_ndcg_at_10", "hit_at_10", "mrr"):
                comparisons.append(
                    {
                        "name": record["name"],
                        **paired_bootstrap_delta(
                            rows, baseline, metric, n_bootstrap=2000, seed=42
                        ),
                    }
                )
        write_json(
            out / "paired_baseline_comparison.json",
            {
                "reference": str(reference.relative_to(ROOT)),
                "reference_sha256": sha256_file(reference),
                "comparisons": comparisons,
                "used_for_selection": False,
            },
        )
    lines = [
        "# LambdaRank gradué avec contraintes monotones"
        if monotone
        else "# LambdaRank à pertinence graduée",
        "",
        "Cette extension teste un écart précis entre la perte et la mesure de retrieval. Le LambdaRank "
        "binaire attribuait le même gain à toutes les relations positives, avec un poids d’apprentissage "
        "égal à la racine du poids de relation. La NDCG pondérée tient compte de ces poids de relation.",
        "",
        (
            "Deux configurations ont été gelées : metadata et name, avec 15 feuilles, min_leaf=80 et L2=10. "
            "Les gains gradués et les contraintes monotones avaient chacun progressé séparément sur "
            "la validation interne ; cette extension teste leur combinaison. Les mêmes similarités "
            "que dans l’extension binaire sont contraintes à être croissantes, ainsi que same_brand "
            "et same_gender. Les effectifs, disponibilités, notes moyennes et popularités restent libres. "
            "Chaque régime est évalué comme finaliste préannoncé, sans autre recherche interne. "
            "Les paramètres restants sont inchangés : 250 arbres, pas de 0,05, fraction de colonnes de 0,9, "
            "troncature à 15, graine 42 et deux threads. Il n’y a pas d’arrêt anticipé sur validation."
        )
        if monotone
        else (
            "La grille de quatre configurations a été gelée avant les résultats : metadata ou name, puis "
            "15 feuilles (min_leaf=80, L2=10) ou 31 feuilles (min_leaf=120, L2=30). Les autres paramètres "
            "du LambdaRank précédent sont conservés : 250 arbres, pas de 0,05, fraction de colonnes de 0,9, "
            "troncature à 15, graine 42 et deux threads. Il n’y a pas d’arrêt anticipé sur validation."
        ),
        "",
        "Les grades entiers indexent les gains positifs triés, calculés comme le carré du poids fourni "
        "par le sampler. Ce calcul retrouve edge_weight car aucun poids positif ne dépasse son seuil "
        "de clipping. Le poids d’apprentissage de chaque positif est ramené à 1 pour éviter un double "
        "comptage ; les poids des négatifs observés et des paires inconnues restent inchangés. Les "
        "gains représentent la force du signal communautaire, pas une intensité olfactive mesurée.",
        "",
        "Le régime metadata emploie notes, accords et métadonnées, sans caractéristique de nom. Le "
        "régime name ajoute des similarités entre noms de produits : son éventuel avantage peut venir "
        "des familles commerciales. Les paires inconnues restent susceptibles de faux négatifs. "
        "Le calcul du gradient utilise des candidats échantillonnés ; il n’optimise donc pas "
        "directement la NDCG sur les 24 280 lignes du catalogue.",
        "",
        "## Validation interne",
        "",
        "Les 666 requêtes internes proviennent de train uniquement. Toutes les relations incidentes "
        "aux identités retenues ont été retirées de l’entraînement. Le vocabulaire des descripteurs "
        "utilise le catalogue connu. Un finaliste par régime est choisi sur la NDCG@10 pondérée interne.",
        "",
        "| Configuration | NDCG@10 pondérée | Hit@10 | MRR |",
        "| --- | ---: | ---: | ---: |",
    ]
    for item in inner_records:
        lines.append(
            f"| {item['name']} | {item['weighted_ndcg_at_10']:.6f} | {item['hit_at_10']:.6f} | {item['mrr']:.6f} |"
        )
    lines += [
        "",
        "## Validation officielle",
        "",
        "Les deux finalistes sont réentraînés sur train complet puis évalués une fois sur les "
        "349 requêtes officielles. Ces résultats n’ont pas servi à modifier la grille.",
        "",
        "| Finaliste | NDCG@10 pondérée | Hit@10 | MRR |",
        "| --- | ---: | ---: | ---: |",
    ]
    for item in final_records:
        lines.append(
            f"| {item['name']} | {item['weighted_ndcg_at_10']:.6f} | {item['hit_at_10']:.6f} | {item['mrr']:.6f} |"
        )
    if comparisons:
        lines += [
            "",
            "Différences appariées face à la référence composite avec accords restaurés. "
            "Intervalles bootstrap à 95 %, 2 000 réplications, graine 42 ; ils ne corrigent pas "
            "la multiplicité de la campagne de développement.",
            "",
            "| Finaliste | Mesure | Différence | Intervalle à 95 % |",
            "| --- | --- | ---: | --- |",
        ]
        for item in comparisons:
            lines.append(
                f"| {item['name']} | {item['metric']} | {item['delta']:+.6f} | "
                f"[{item['ci_lower']:+.6f}, {item['ci_upper']:+.6f}] |"
            )
    lines += [
        "",
        "## Reproduction et limites",
        "",
        "Chaque configuration interne et chaque finaliste officiel conserve son modèle autonome "
        "model.pkl, ses gains, ses résultats par requête et une matrice de scores float64. "
        "query_ids.json et perfume_ids.json donnent l’ordre exact des lignes et des colonnes. "
        "Les empreintes des modèles, scores et preuves sont enregistrées. Les identités et "
        "relations utilisées pour les deux entraînements sont dans fitting_provenance/.",
        "",
        "Les sources exactes du lancement sont copiées dans source_snapshot/. Pour une nouvelle "
        "exécution, utiliser un autre répertoire afin de conserver les preuves existantes :",
        "",
        "```bash",
        "python scripts/run_graded_ranker_search.py "
        + ("--monotone-extension " if monotone else "")
        + "\\",
        "  --output outputs/research_20260906/graded_ranker_rerun \\",
        "  --report reports/research_20260906/graded_ranker_rerun.md",
        "```",
        "",
        "Une seule graine est utilisée ; cette comparaison ne mesure pas la variabilité entre "
        "réentraînements. Aucun test final, embedding historique ou jeu de données externe n’a "
        "été utilisé. Les votes restent une supervision indirecte, sans formule, structure "
        "moléculaire, concentration, mesure de drydown ni panel sensoriel. Les droits de "
        "redistribution des données locales restent non vérifiés.",
        "",
    ]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/research_20260906/graded_ranker")
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
    )
    parser.add_argument("--monotone-extension", action="store_true")
    parser.add_argument("--freeze-plan", action="store_true")
    args = parser.parse_args()
    out = args.output / "monotone_extension" if args.monotone_extension else args.output
    report = args.report or Path("reports/research_20260906") / (
        "graded_ranker_monotone.md" if args.monotone_extension else "graded_ranker.md"
    )
    out.mkdir(parents=True, exist_ok=True)
    plan = freeze_plan(out, args.monotone_extension)
    print("PLAN " + plan["frozen_utc"], flush=True)
    if args.freeze_plan:
        return
    data = load_research_data()
    save_search_protocol(data, out / "research_protocol.json")
    provenance = {
        split: record_fitting_provenance(data, out, split)
        for split in ("inner", "validation")
    }
    print(
        json.dumps(
            {
                "catalog": len(data.catalog),
                "inner_queries": len(data.inner_queries),
                "validation_queries": len(data.validation_queries),
            }
        ),
        flush=True,
    )
    features = PairFeatures(data.catalog)
    grid = plan["grid"]
    inner_rows = sample_training_pairs(features, data.inner_train, grid[0])
    inner_records = []
    for mode in ("metadata", "name"):
        x = features.training_pairs(inner_rows, mode)
        models = []
        for config in [item for item in grid if item["features"] == mode]:
            directory = out / "inner" / config["name"]
            if (directory / "model.pkl").exists():
                with (directory / "model.pkl").open("rb") as handle:
                    model = pickle.load(handle)
            else:
                print("FIT INNER " + config["name"], flush=True)
                model = fit_graded_ranker(features, inner_rows, config, x)
            models.append(model)
        inner_records.extend(
            evaluate_and_cache(data, models, out, "inner", provenance["inner"])
        )
        del models, x
    pd.DataFrame(inner_records).to_csv(out / "inner_search.csv", index=False)
    finalists = []
    for mode in ("metadata", "name"):
        ranked = sorted(
            [item for item in inner_records if item["features"] == mode],
            key=lambda item: (-item["weighted_ndcg_at_10"], -item["mrr"], item["name"]),
        )
        finalists.append(
            next(item for item in grid if item["name"] == ranked[0]["name"])
        )
    selection_path = out / "selected_finalists.json"
    if selection_path.exists():
        saved_selection = json.loads(selection_path.read_text())
        if saved_selection["configs"] != finalists:
            raise ValueError("Inner selection changed after finalists were frozen")
    else:
        write_json(
            selection_path,
            {
                "selection_split": "inner",
                "metric": "weighted_ndcg_at_10",
                "configs": finalists,
                "selected_before_official_validation_utc": datetime.now(
                    timezone.utc
                ).isoformat(),
            },
        )
    final_rows = sample_training_pairs(features, data.train, grid[0])
    final_records = []
    for config in finalists:
        directory = out / "validation" / config["name"]
        if (directory / "model.pkl").exists():
            with (directory / "model.pkl").open("rb") as handle:
                model = pickle.load(handle)
        else:
            print("FIT FULLTRAIN " + config["name"], flush=True)
            model = fit_graded_ranker(features, final_rows, config)
        final_records.extend(
            evaluate_and_cache(
                data, [model], out, "validation", provenance["validation"]
            )
        )
    pd.DataFrame(final_records).to_csv(out / "validation_finalists.csv", index=False)
    write_report(out, report, inner_records, final_records, args.monotone_extension)
    print("COMPLETE " + str(report), flush=True)


if __name__ == "__main__":
    main()

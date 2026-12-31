#!/usr/bin/env python3
"""Describe a frozen selection's brand shortcuts and actual catalog results.

Diagnostics use validation only and never change a model or its parameters.
Examples are sampled from validation queries with seed 42, before their outputs.
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from olfactory2vec.experiments.ensemble import MetadataReference
from olfactory2vec.experiments.final_confirmation import source_fingerprints
from olfactory2vec.experiments.research_common import load_research_data
from olfactory2vec.evaluation.scientific_reset_metrics import paired_bootstrap_delta
from olfactory2vec.evaluation.scientific_reset_provenance import (
    sha256_file,
    write_json_atomic,
)
from olfactory2vec.serving.recommender import OlfactoryRecommender
from olfactory2vec.research import row_title


def load_diagnostic_rows(information, queries, *, root=ROOT):
    """Verify both evidence files and the complete declared query population."""
    if information.get("source_sha256") != source_fingerprints():
        raise ValueError("Selected source changed; diagnostic evidence is stale")
    paths = []
    frames = []
    expected = sorted(str(query.query_id) for query in queries)
    for path_key, hash_key in (
        ("validation_queries", "validation_sha256"),
        ("baseline_validation_queries", "baseline_validation_sha256"),
    ):
        path = root / information[path_key]
        if sha256_file(path) != information[hash_key]:
            raise ValueError(f"Diagnostic validation evidence changed: {path_key}")
        frame = pd.read_csv(path, dtype={"query_id": str})
        if sorted(frame.query_id.tolist()) != expected:
            raise ValueError("Diagnostic query population does not match validation")
        paths.append(path)
        frames.append(frame)
    columns = ["query_id", "candidate_count", "positive_count"]
    pd.testing.assert_frame_equal(
        frames[0][columns].sort_values("query_id").reset_index(drop=True),
        frames[1][columns].sort_values("query_id").reset_index(drop=True),
    )
    return (*paths, *frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection", type=Path, default=ROOT / "outputs/recommender/selection.json"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports/research_20260906/diagnostics",
    )
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = load_research_data()
    selected = OlfactoryRecommender.load(args.selection)
    reference = OlfactoryRecommender(
        MetadataReference.from_catalog(data.catalog), data.catalog
    )
    if selected.ids.tolist() != reference.ids.tolist():
        raise ValueError("Diagnostic catalogs do not align")
    queries = sorted(data.validation_queries, key=lambda query: query.query_id)
    if not queries:
        raise ValueError("Diagnostics require at least one validation query")
    candidate_path, reference_path, candidate_rows, reference_rows = (
        load_diagnostic_rows(selected.information, queries)
    )
    rng = np.random.default_rng(42)
    example_ids = sorted(
        rng.choice(
            [query.query_id for query in queries],
            size=min(3, len(queries)),
            replace=False,
        ).tolist()
    )
    examples, groups, elapsed = {}, [], []
    selected.recommend(
        queries[0].query_id, top_k=10
    )  # One warm-up, excluded from timing.
    for i, query in enumerate(queries):
        source = selected.index[query.query_id]
        source_brand = selected.brands[source]
        same_brand_positive = (
            any(
                selected.brands[selected.index[value]] == source_brand
                for value in query.positive_ids
            )
            if source_brand
            else False
        )
        started = time.perf_counter()
        results = selected.recommend(query.query_id, top_k=10)
        elapsed.append(time.perf_counter() - started)
        baseline_results = reference.recommend(query.query_id, top_k=10)

        def same_brand_share(rows):
            if not source_brand:
                return np.nan
            return float(
                np.mean(
                    [
                        selected.brands[selected.index[value]] == source_brand
                        for value in rows.perfume_id
                    ]
                )
            )

        groups.append(
            {
                "query_id": query.query_id,
                "has_same_brand_positive": same_brand_positive,
                "selected_same_brand_share_at_10": same_brand_share(results),
                "reference_same_brand_share_at_10": same_brand_share(baseline_results),
            }
        )
        if query.query_id in example_ids:
            examples[query.query_id] = results
        if (i + 1) % 100 == 0:
            print("DIAGNOSTIC", i + 1, "/", len(queries), flush=True)
    groups = pd.DataFrame(groups)
    groups.to_csv(output / "query_brand_groups.csv", index=False)
    records = []
    for same_brand, members in groups.groupby("has_same_brand_positive"):
        query_ids = set(members.query_id)
        left = candidate_rows.loc[candidate_rows.query_id.isin(query_ids)]
        right = reference_rows.loc[reference_rows.query_id.isin(query_ids)]
        delta = paired_bootstrap_delta(
            left, right, "weighted_ndcg_at_10", n_bootstrap=5000, seed=42
        )
        records.append(
            {
                "group": "au moins une positive de même marque"
                if same_brand
                else "aucune positive de même marque",
                "queries": len(members),
                "selected_ndcg": float(left.weighted_ndcg_at_10.mean()),
                "reference_ndcg": float(right.weighted_ndcg_at_10.mean()),
                "delta": delta["delta"],
                "ci_lower": delta["ci_lower"],
                "ci_upper": delta["ci_upper"],
                "selected_same_brand_top10_share": float(
                    members.selected_same_brand_share_at_10.mean()
                ),
                "reference_same_brand_top10_share": float(
                    members.reference_same_brand_share_at_10.mean()
                ),
            }
        )
    summary = pd.DataFrame(records)
    summary.to_csv(output / "brand_summary.csv", index=False)
    identity_lookup = data.catalog.set_index("perfume_id").identity_group_id
    identity_tables = []
    for frame in (candidate_rows, reference_rows):
        frame = frame.copy()
        frame["identity"] = frame.query_id.map(identity_lookup)
        if frame.identity.isna().any():
            raise ValueError("Missing identity for a validation query")
        identity_tables.append(
            frame.groupby("identity")[["weighted_ndcg_at_10", "hit_at_10", "mrr"]]
            .mean()
            .rename_axis("query_id")
            .reset_index()
        )
    identity_delta = paired_bootstrap_delta(
        *identity_tables, "weighted_ndcg_at_10", n_bootstrap=5000, seed=42
    )
    write_json_atomic(
        output / "identity_sensitivity.json",
        {
            "aggregation": "mean within identity, then macro mean across identities",
            "comparison": identity_delta,
            "selection_criterion_changed": False,
        },
    )
    lines = [
        "# Diagnostics du modèle sélectionné",
        "",
        "Ces analyses décrivent les résultats après sélection. Elles ne servent pas à réajuster les poids. "
        "Une positive désigne ici un rapprochement communautaire observé.",
        "",
        "| Requêtes | Nombre | NDCG sélection | NDCG référence | Delta et IC 95 % | Même marque dans le top 10 |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.group} | {row.queries} | {row.selected_ndcg:.4f} | {row.reference_ndcg:.4f} | "
            f"{row.delta:+.4f} [{row.ci_lower:+.4f} ; {row.ci_upper:+.4f}] | {row.selected_same_brand_top10_share:.1%} |"
        )
    lines += [
        "",
        "Ces groupes décrivent la composition des jugements disponibles. Ils ne constituent pas "
        "une expérience causale sur la marque. Les intervalles sont descriptifs et les annotations sont incomplètes.",
        "",
        f"Sensibilité après moyenne des requêtes d'une même identité : {identity_delta['queries']} identités, "
        f"delta de NDCG {identity_delta['delta']:+.4f}, intervalle à 95 % "
        f"[{identity_delta['ci_lower']:+.4f} ; {identity_delta['ci_upper']:+.4f}]. "
        "Cette agrégation complémentaire ne modifie pas le critère principal par requête.",
        "",
        "## Exemples tirés au sort",
        "",
        "Trois requêtes de validation ont été tirées uniformément, graine 42, avant de calculer leurs sorties. "
        "Les exemples défavorables sont conservés. Les tableaux complets gardent les identifiants et les éléments communs du catalogue.",
        "",
    ]
    for query_id in example_ids:
        anchor = selected.catalog.iloc[selected.index[query_id]]
        examples[query_id].to_csv(output / f"{query_id}_neighbors.csv", index=False)
        lines += [
            f"### {row_title(anchor)}",
            "",
            f"Identifiant : `{query_id}`.",
            "",
            "| Rang | Parfum | Marque |",
            "|---:|---|---|",
        ]
        for row in examples[query_id].itertuples():
            lines.append(
                f"| {row.rank} | {str(row.perfume).replace(chr(124), chr(47))} | {str(row.brand).replace(chr(124), chr(47))} |"
            )
        lines.append("")
    timing = {
        "queries": len(elapsed),
        "median_seconds": float(np.median(elapsed)),
        "p95_seconds": float(np.quantile(elapsed, 0.95)),
        "warmup_queries": 1,
        "includes": "ranking, alias filtering and metadata explanations",
        "environment": "local CPU, process already loaded; not a web latency guarantee",
    }
    write_json_atomic(output / "latency.json", timing)
    lines += [
        "## Temps de réponse local",
        "",
        f"Médiane : {timing['median_seconds']:.3f} s ; 95e percentile : {timing['p95_seconds']:.3f} s. "
        "Mesure après un échauffement, modèle chargé en mémoire, classement et explications compris. "
        "Ce temps dépend de la machine et de sa charge ; il ne prédit pas la latence d’un site public.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    write_json_atomic(
        output / "evidence.json",
        {
            "selection_sha256": sha256_file(args.selection),
            "candidate_rows_sha256": sha256_file(candidate_path),
            "reference_rows_sha256": sha256_file(reference_path),
            "example_query_ids": example_ids,
            "seed": 42,
            "test_relations_read": False,
            "parameters_changed": False,
        },
    )
    print(output)


if __name__ == "__main__":
    main()

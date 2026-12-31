#!/usr/bin/env python3
"""Build a source-backed comparison from recorded inner and validation results.

The explicit registry keeps refits, random seeds and family finalists separate.
No relation split is read, and missing results are never replaced by estimates.
"""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/olfactory2vec-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/olfactory2vec-cache")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from olfactory2vec.evaluation.scientific_reset_provenance import (
    sha256_file,
    write_json_atomic,
)
from olfactory2vec.experiments.final_confirmation import validation_gate

METRICS = ("weighted_ndcg_at_10", "hit_at_10", "mrr")


def result_rows(directory):
    directory = ROOT / directory
    if "test" in directory.parts:
        raise ValueError("This report only consolidates inner and validation evidence")
    path = directory / "queries.csv"
    frame = pd.read_csv(path, dtype={"query_id": str})
    if frame.query_id.duplicated().any():
        raise ValueError(f"Duplicate query IDs: {path}")
    return frame, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "reports/research_20260906"
    )
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    baseline, baseline_path = result_rows(registry["baseline_validation"])
    rows, sources, missing = [], {}, []
    for model in registry["models"]:
        try:
            inner, inner_path = result_rows(model["inner"])
            validation, validation_path = result_rows(model["validation"])
        except FileNotFoundError as exc:
            missing.append(
                f"TODO : {model['label']} — résultat manquant : {exc.filename}"
            )
            continue
        passed, comparisons = validation_gate(validation, baseline)
        delta = comparisons[METRICS[0]]
        row = {
            "name": model["name"],
            "label": model["label"],
            "family": model["family"],
            "regime": model["regime"],
            "inner_queries": len(inner),
            "validation_queries": len(validation),
            "validation_gate_passed": passed,
            "weighted_ndcg_delta": delta["delta"],
            "delta_ci_lower": delta["ci_lower"],
            "delta_ci_upper": delta["ci_upper"],
            "inner_evidence": model["inner"],
            "validation_evidence": model["validation"],
        }
        for metric in METRICS:
            row["inner_" + metric] = float(inner[metric].mean())
            row["validation_" + metric] = float(validation[metric].mean())
        rows.append(row)
        for path in (inner_path, validation_path):
            sources[str(path.relative_to(ROOT))] = sha256_file(path)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No complete model results are available")
    frame.to_csv(output / "model_comparison.csv", index=False)

    # A paired delta plot shows uncertainty instead of suggesting that every
    # small difference in a leaderboard establishes an improvement.
    plotted = frame.sort_values("validation_weighted_ndcg_at_10").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.39 * len(plotted) + 1.7)))
    for i, row in plotted.iterrows():
        color = "#26726b" if row.validation_gate_passed else "#686c77"
        ax.plot(
            [row.delta_ci_lower, row.delta_ci_upper], [i, i], color=color, linewidth=1.7
        )
        ax.scatter(row.weighted_ndcg_delta, i, s=28, color=color, zorder=3)
    ax.axvline(0, color="#222831", linestyle="--", linewidth=0.9)
    ax.set_yticks(range(len(plotted)), plotted.label)
    ax.set_xlabel("Différence de NDCG@10 pondérée par rapport à la référence corrigée")
    ax.set_title(
        "Validation : gain mesuré et intervalle apparié à 95 %", loc="left", pad=17
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.15)
    ax.tick_params(axis="y", length=0)
    fig.text(
        0.02,
        0.01,
        f"{len(baseline)} requêtes · bootstrap apparié, 5 000 tirages, graine 42 · intervalles non corrigés pour comparaisons multiples",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output / "validation_comparison.png", dpi=200)
    fig.savefig(output / "validation_comparison.svg")
    plt.close(fig)

    lines = [
        "# Comparatif enregistré de la campagne",
        "",
        "Les hyperparamètres de chaque ligne sont choisis sur la sélection interne. "
        "La validation compare les finalistes ; ses intervalles restent descriptifs après "
        "la comparaison de plusieurs familles. Seule une confirmation indépendante, "
        "réalisée après le gel du candidat, permet de conclure à une amélioration sur le test.",
        "",
        "| Modèle | Informations | NDCG interne | NDCG validation | Hit@10 | MRR | Delta et IC 95 % |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in frame.sort_values(
        "validation_weighted_ndcg_at_10", ascending=False
    ).itertuples():
        lines.append(
            f"| {row.label} | {row.regime} | {row.inner_weighted_ndcg_at_10:.4f} | "
            f"{row.validation_weighted_ndcg_at_10:.4f} | {row.validation_hit_at_10:.4f} | "
            f"{row.validation_mrr:.4f} | {row.weighted_ndcg_delta:+.4f} "
            f"[{row.delta_ci_lower:+.4f} ; {row.delta_ci_upper:+.4f}] |"
        )
    lines += [
        "",
        "![Comparaison des modèles](validation_comparison.png)",
        "",
        "Le score porte sur des rapprochements communautaires. Les termes « métadonnées » "
        "et « noms » signalent des informations commerciales susceptibles de faciliter le classement. "
        "Ces résultats ne mesurent pas directement la perception olfactive.",
        "",
        "## Sources locales",
        "",
        f"- Référence : `{baseline_path.relative_to(ROOT)}`.",
        f"- Registre explicite : `{args.registry.resolve().relative_to(ROOT)}`.",
        "- Les chemins des preuves par modèle figurent dans `model_comparison.csv`.",
        "- Les empreintes des tables lues figurent dans `comparison_evidence.json`.",
        "",
    ]
    lines.extend(missing)
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    sources[str(baseline_path.relative_to(ROOT))] = sha256_file(baseline_path)
    write_json_atomic(
        output / "comparison_evidence.json",
        {
            "registry_sha256": sha256_file(args.registry),
            "sources_sha256": sources,
            "missing_results": missing,
            "test_relations_read": False,
            "rows": len(frame),
            "bootstrap_iterations": 5000,
            "seed": 42,
        },
    )
    print(
        f"{len(frame)} complete finalists; {len(missing)} missing results. Saved to {output}"
    )


if __name__ == "__main__":
    main()

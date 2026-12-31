#!/usr/bin/env python3
"""Run a bounded neural search on inner training holdouts, then fixed finalists."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from olfactory2vec.experiments.neural_retrieval import (
    NeuralConfig,
    NeuralRetrievalModel,
    NeuralSeedEnsemble,
    build_lexical_features,
    fit_neural_model,
)
from olfactory2vec.experiments.research_common import (
    load_research_data,
    evaluate_scores,
    save_evaluation,
    save_search_protocol,
)

DEFAULT_OUTPUT = ROOT / "outputs/research_20260906/neural"
FINAL_SEEDS = (42, 7, 2026)


def fixed_grid() -> dict[str, NeuralConfig]:
    """Define every trial before evaluating any inner query."""
    grid = {}
    for architecture in ("linear", "mlp"):
        for epochs in (4, 12):
            for mixture in (0.25, 0.50):
                name = f"{architecture}_notes_accords_e{epochs}_m{int(100 * mixture)}"
                grid[name] = NeuralConfig(
                    architecture=architecture,
                    include_accords=True,
                    epochs=epochs,
                    mixture=mixture,
                )
        name = f"{architecture}_notes_e8_m50"
        grid[name] = NeuralConfig(
            architecture=architecture,
            include_accords=False,
            epochs=8,
            mixture=0.50,
        )
    return grid


def freeze_plan(output: Path) -> dict:
    plan = {
        "selection_split": "inner",
        "selection_metric": "weighted_ndcg_at_10",
        "tie_breakers": ["hit_at_10", "mrr", "name_ascending"],
        "finalists": "One inner winner per architecture, before official validation",
        "final_seeds": list(FINAL_SEEDS),
        "grid": {name: asdict(config) for name, config in fixed_grid().items()},
        "test_split_read": False,
        "legacy_embeddings_used": False,
        "known_catalog_features": True,
        "thread_limit": 2,
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                ROOT / "olfactory2vec/experiments/neural_retrieval.py",
            )
        },
    }
    target = output / "search_plan.json"
    if target.exists():
        existing = json.loads(target.read_text())
        if existing != plan:
            raise ValueError(
                "Existing plan differs; use a new output directory, not silent retuning"
            )
    else:
        target.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return plan


def read_metrics(directory: Path):
    return json.loads((directory / "metrics.json").read_text())["metrics"]


def record_result(
    data, model, directory: Path, *, split: str, name: str, metadata=None
):
    result = evaluate_scores(data, model, split=split, name=name)
    save_evaluation(result, directory, metadata=metadata)
    return dict(result.metrics)


def write_report(
    output: Path,
    report: Path,
    inner: list[dict],
    finalists: dict,
    validation: list[dict],
):
    columns = ["name", "weighted_ndcg_at_10", "hit_at_10", "mrr"]
    inner_table = pd.DataFrame(inner).sort_values(
        "weighted_ndcg_at_10", ascending=False
    )
    inner_table.to_csv(output / "inner_summary.csv", index=False)

    def table(frame):
        lines = ["| " + " | ".join(columns) + " |", "| --- | ---: | ---: | ---: |"]
        for row in frame.to_dict("records"):
            lines.append(
                "| "
                + str(row["name"])
                + " | "
                + " | ".join(f"{float(row[key]):.6f}" for key in columns[1:])
                + " |"
            )
        return "\n".join(lines)

    text = [
        "# Recherche neuronale du 6 septembre 2026",
        "",
        "Recherche en développement. Dix configurations ont été fixées dans `search_plan.json` avant les évaluations internes. Le choix utilise exclusivement un sous-ensemble de validation construit à partir du train v2. Aucun test final ni embedding historique n'est utilisé.",
        "",
        "Les notes composées restent des tokens entiers. Les caractéristiques combinent notes globales, notes par étage et, selon la configuration, accords. Le TF-IDF et la projection SVD sont ajustés sur le catalogue connu, avec une graine de base fixe de 42. Le protocole reste inductif vis-à-vis des relations supervisées.",
        "",
        "Un encodeur résiduel linéaire ou MLP apprend avec une perte contrastive multi-positive. Les alias et positifs connus, dans les deux directions, sont exclus des négatifs ; les relations explicitement négatives sont échantillonnées et pondérées. Des relations inconnues du mini-lot restent des négatifs implicites, avec un risque résiduel de faux négatifs.",
        "",
        "Le score final mélange cosinus lexical exact et cosinus appris. Une pénalité limite l'écart à la base lexicale. Les accords sont des tokens dans cette même représentation : aucune perte d'alignement d'une vue d'accords séparée n'est utilisée.",
        "",
        "## Validation interne",
        "",
        table(inner_table),
        "",
        "Finalistes choisis avant validation officielle : "
        + ", ".join(finalists.values())
        + ".",
        "",
    ]
    if validation:
        frame = pd.DataFrame(validation)
        frame.to_csv(output / "validation_summary.csv", index=False)
        text.extend(
            [
                "## Validation officielle des finalistes",
                "",
                "Chaque finaliste est réentraîné sur toutes les relations train v2 avec les graines 42, 7 et 2026 prévues à l'avance. Les hyperparamètres et le nombre d'époques ne sont pas révisés après ces résultats.",
                "",
                table(frame),
                "",
            ]
        )
        for architecture in ("linear", "mlp"):
            selected = frame.loc[
                frame.architecture.eq(architecture), "weighted_ndcg_at_10"
            ]
            if len(selected) > 1:
                text.append(
                    f"{architecture} : NDCG@10 pondérée moyenne {selected.mean():.6f}, écart-type entre graines {selected.std(ddof=1):.6f} (n={len(selected)})."
                )
                text.append("")
    text.extend(
        [
            "## Limites et artefacts",
            "",
            "Les modèles, vocabulaires, IDF, projections SVD, poids et historiques restent dans `outputs/research_20260906/neural/`. Le chargement reconstruit les embeddings depuis les poids et vérifie leur accord avec les vecteurs sauvegardés. Les résultats par requête et leurs empreintes accompagnent chaque évaluation.",
            "",
            "Ces résultats restent de validation et ne prouvent pas une proximité sensorielle objective. Les données ne comportent pas de formules, de structures moléculaires, de concentrations, de mesures de drydown ou de panel sensoriel. La recherche utilise les métadonnées déjà présentes ; leurs droits de redistribution restent non vérifiés.",
            "",
        ]
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(text))


def run_seed_ensembles(data, output: Path, report: Path):
    """Use the predeclared seeds uniformly; keep inner and full refits separate."""
    selection = json.loads((output / "finalists.json").read_text())
    frozen_grid = json.loads((output / "search_plan.json").read_text())["grid"]
    ensemble_plan = {
        "aggregation": "arithmetic_mean_of_seed_scores",
        "seeds": list(FINAL_SEEDS),
        "finalists": selection["finalists"],
        "inner_supervision": "inner_train",
        "validation_supervision": "train",
        "test_split_read": False,
        "select_best_seed": False,
    }
    (output / "ensemble_plan.json").write_text(
        json.dumps(ensemble_plan, indent=2) + "\n"
    )
    rows = []
    for split in ("inner", "validation"):
        for architecture, name in selection["finalists"].items():
            paths = []
            models = []
            for seed in FINAL_SEEDS:
                if split == "inner" and seed == 42:
                    path = output / "inner" / name / "model"
                elif split == "inner":
                    path = (
                        output / "inner_seed_repeats" / f"{name}_seed{seed}" / "model"
                    )
                else:
                    path = output / "validation" / f"{name}_seed{seed}" / "model"
                if (path / "weights.pt").exists():
                    model = NeuralRetrievalModel.load(path)
                elif split == "inner":
                    config = replace(NeuralConfig(**frozen_grid[name]), seed=seed)
                    model = fit_neural_model(data.catalog, data.inner_train, config)
                    model.save(path)
                else:
                    raise ValueError(f"Missing full-train finalist: {path}")
                paths.append(path)
                models.append(model)
            ensemble = NeuralSeedEnsemble(models)
            directory = output / "seed_ensemble" / split / architecture
            if (directory / "metrics.json").exists():
                metrics = read_metrics(directory)
            else:
                ensemble.save(directory / "model", paths)
                metrics = record_result(
                    data,
                    ensemble,
                    directory,
                    split=split,
                    name=f"{architecture}_seed_mean",
                    metadata=ensemble_plan,
                )
            rows.append({"split": split, "architecture": architecture, **metrics})
            print(
                f"ENSEMBLE {split} {architecture}: wNDCG={metrics['weighted_ndcg_at_10']:.6f} Hit={metrics['hit_at_10']:.6f} MRR={metrics['mrr']:.6f}",
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "seed_ensemble_summary.csv", index=False)
    marker = "## Moyenne des trois graines"
    body = report.read_text().split(marker)[0].rstrip()
    lines = [
        "",
        "",
        marker,
        "",
        "Agrégation fixée : moyenne arithmétique des scores des graines 42, 7 et 2026, sans choix de la meilleure graine. Les ensembles internes utilisent exclusivement des modèles ajustés sur `inner_train`. Les ensembles de validation utilisent les réentraînements sur `train`.",
        "",
        "| Partition | Architecture | NDCG@10 pondérée | Hit@10 | MRR |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['architecture']} | {row['weighted_ndcg_at_10']:.6f} | {row['hit_at_10']:.6f} | {row['mrr']:.6f} |"
        )
    report.write_text(body + "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports/research_20260906/neural.md"
    )
    parser.add_argument(
        "--stage", choices=("all", "inner", "finalists", "ensemble"), default="all"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if (
        output == (ROOT / "outputs/embeddings").resolve()
        or (ROOT / "outputs/embeddings").resolve() in output.parents
    ):
        raise ValueError("This experiment cannot write to the stable export")
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "ensemble":
        with threadpool_limits(limits=2):
            run_seed_ensembles(load_research_data(), output, args.report)
        return
    freeze_plan(output)
    data = load_research_data()
    save_search_protocol(data, output / "split_protocol.json")
    print(
        f"Inner queries={len(data.inner_queries)}; official validation={len(data.validation_queries)}",
        flush=True,
    )
    print(
        f"Nonempty accords={sum(bool(x) for x in data.catalog.accords)}/{len(data.catalog)}",
        flush=True,
    )
    with threadpool_limits(limits=2):
        features = {
            include: build_lexical_features(data.catalog, 192, include_accords=include)
            for include in (False, True)
        }
        inner = []
        for name, config in fixed_grid().items():
            directory = output / "inner" / name
            if (directory / "metrics.json").exists():
                metrics = read_metrics(directory)
            elif args.stage == "finalists":
                raise ValueError(
                    f"Missing inner result {name}; complete inner search first"
                )
            else:
                start = time.monotonic()
                model = fit_neural_model(
                    data.catalog,
                    data.inner_train,
                    config,
                    features=features[config.include_accords],
                )
                model.save(directory / "model")
                metrics = record_result(
                    data,
                    model,
                    directory,
                    split="inner",
                    name=name,
                    metadata={"config": asdict(config)},
                )
                print(
                    f"INNER {name}: wNDCG={metrics['weighted_ndcg_at_10']:.6f} Hit={metrics['hit_at_10']:.6f} MRR={metrics['mrr']:.6f}; {time.monotonic() - start:.1f}s",
                    flush=True,
                )
            inner.append({"name": name, "architecture": config.architecture, **metrics})
        finalists = {}
        for architecture in ("linear", "mlp"):
            candidates = [row for row in inner if row["architecture"] == architecture]
            winner = min(
                candidates,
                key=lambda row: (
                    -row["weighted_ndcg_at_10"],
                    -row["hit_at_10"],
                    -row["mrr"],
                    row["name"],
                ),
            )
            finalists[architecture] = winner["name"]
        selection = {
            "selected_on": "inner",
            "finalists": finalists,
            "final_seeds": list(FINAL_SEEDS),
        }
        (output / "finalists.json").write_text(json.dumps(selection, indent=2) + "\n")
        write_report(output, args.report, inner, finalists, [])
        print("Frozen finalists: " + json.dumps(finalists), flush=True)
        if args.stage == "inner":
            return
        validation = []
        for architecture, name in finalists.items():
            for seed in FINAL_SEEDS:
                run_name = f"{name}_seed{seed}"
                directory = output / "validation" / run_name
                if (directory / "metrics.json").exists():
                    metrics = read_metrics(directory)
                else:
                    start = time.monotonic()
                    config = replace(fixed_grid()[name], seed=seed)
                    model = fit_neural_model(
                        data.catalog,
                        data.train,
                        config,
                        features=features[config.include_accords],
                    )
                    model.save(directory / "model")
                    metrics = record_result(
                        data,
                        model,
                        directory,
                        split="validation",
                        name=run_name,
                        metadata={"config": asdict(config), "selected_on": "inner"},
                    )
                    print(
                        f"VALIDATION {run_name}: wNDCG={metrics['weighted_ndcg_at_10']:.6f} Hit={metrics['hit_at_10']:.6f} MRR={metrics['mrr']:.6f}; {time.monotonic() - start:.1f}s",
                        flush=True,
                    )
                validation.append(
                    {
                        "name": run_name,
                        "architecture": architecture,
                        "seed": seed,
                        **metrics,
                    }
                )
                write_report(output, args.report, inner, finalists, validation)
        run_seed_ensembles(data, output, args.report)


if __name__ == "__main__":
    main()

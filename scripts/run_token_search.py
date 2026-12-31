#!/usr/bin/env python3
"""Compare two token architectures using a fixed inner-validation grid."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from threadpoolctl import threadpool_limits

from olfactory2vec.experiments.token_retrieval import (
    TokenConfig,
    build_token_inputs,
    fit_token_model,
)
from olfactory2vec.experiments.research_common import (
    load_research_data,
    evaluate_scores,
    save_evaluation,
    save_search_protocol,
)

DEFAULT_OUTPUT = ROOT / "outputs/research_20260906/token"


def fixed_grid():
    return {
        f"{architecture}_e{epochs}_m{int(mixture * 100)}": TokenConfig(
            architecture=architecture, epochs=epochs, mixture=mixture
        )
        for architecture in ("deepsets", "transformer")
        for epochs in (8, 20)
        for mixture in (0.25, 0.50)
    }


def freeze_plan(output):
    sources = [
        Path(__file__),
        ROOT / "olfactory2vec/experiments/token_retrieval.py",
        ROOT / "olfactory2vec/experiments/neural_retrieval.py",
        ROOT / "olfactory2vec/experiments/research_common.py",
        ROOT / "olfactory2vec/preprocessing.py",
    ]
    plan = {
        "grid": {name: asdict(config) for name, config in fixed_grid().items()},
        "selection_split": "inner",
        "selection_metric": "weighted_ndcg_at_10",
        "tie_breakers": ["hit_at_10", "mrr", "name_ascending"],
        "finalists": "one inner winner per architecture; refit on train at seed 42",
        "initialization": "random trainable atomic token embeddings; no external pretraining",
        "lexical_features": "known catalog note and accord TF-IDF; no SVD used by encoder",
        "test_split_read": False,
        "legacy_embeddings_used": False,
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
    }
    path = output / "search_plan.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Existing token plan differs; use a new output directory")
    else:
        path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        snapshots = output / "source_snapshot"
        snapshots.mkdir()
        for source in sources:
            shutil.copy2(source, snapshots / source.name)


def progress(name):
    return lambda epoch, loss: print(
        f"TRAIN {name} epoch={epoch} loss={loss:.4f}", flush=True
    )


def run_one(data, inputs, directory, name, config, split):
    metrics_path = directory / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text())["metrics"]
    start = time.monotonic()
    train = data.inner_train if split == "inner" else data.train
    model = fit_token_model(
        data.catalog, train, config, inputs=inputs, progress=progress(name)
    )
    model.save(directory / "model")
    result = evaluate_scores(data, model, split=split, name=name)
    save_evaluation(
        result, directory, metadata={"config": asdict(config), "selected_on": "inner"}
    )
    metrics = dict(result.metrics)
    print(
        f"{split.upper()} {name}: wNDCG={metrics['weighted_ndcg_at_10']:.6f} Hit={metrics['hit_at_10']:.6f} MRR={metrics['mrr']:.6f}; {time.monotonic() - start:.1f}s",
        flush=True,
    )
    return metrics


def write_report(output, report, inner, finalists, validation, inputs):
    def table(rows):
        lines = [
            "| Modèle | NDCG@10 pondérée | Hit@10 | MRR |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in rows:
            lines.append(
                f"| {row['name']} | {row['weighted_ndcg_at_10']:.6f} | {row['hit_at_10']:.6f} | {row['mrr']:.6f} |"
            )
        return "\n".join(lines)

    pd.DataFrame(inner).to_csv(output / "inner_summary.csv", index=False)
    text = [
        "# Apprentissage de tokens de notes et d'accords",
        "",
        "Huit configurations ont été fixées avant leurs résultats internes : DeepSets et Transformer, 8 ou 20 époques, contribution apprise de 0,25 ou 0,50 au score lexical. La validation interne provient uniquement des relations train v2, avec exclusion des identités retenues et de toutes leurs relations incidentes.",
        "",
        "Les embeddings de tokens sont appris depuis une initialisation aléatoire. Une note composée est un token entier, partagé entre les étages de la pyramide. Les accords utilisent un espace de noms distinct. DeepSets transforme les tokens puis agrège séparément les quatre champs. Le Transformer comporte deux couches de dimension 64 et quatre têtes, avec embeddings d'étage et sans position arbitraire à l'intérieur d'un étage.",
        "",
        f"La séquence est limitée à 48 tokens : un token CLS, jusqu'à 12 notes par étage et 11 accords. {inputs.truncated_perfumes} parfums ont au moins un champ tronqué ; les tokens d'IDF le plus élevé sont retenus, sans supposer de concentration. L'IDF et le vocabulaire utilisent le catalogue connu.",
        "",
        "La supervision emploie les relations positives d'entraînement et les négatifs explicitement retenus, avec une perte contrastive multi-positive et un échantillonnage équilibré entre identités sources. Les alias, conflits et positifs connus dans les deux directions sont masqués parmi les négatifs. Les relations non observées utilisées comme négatifs implicites peuvent encore contenir des faux négatifs.",
        "",
        "Le score est un mélange fixé de cosinus lexical exact et de cosinus de l'embedding appris. Le réseau n'utilise ni la projection SVD, ni les embeddings historiques, ni une donnée externe. Les vues d'accords ne font pas l'objet d'une perte d'alignement indépendante.",
        "",
        "## Validation interne",
        "",
        table(inner),
        "",
        "Finalistes choisis sur la NDCG@10 pondérée interne : "
        + ", ".join(finalists.values())
        + ".",
        "",
    ]
    if validation:
        pd.DataFrame(validation).to_csv(output / "validation_summary.csv", index=False)
        text.extend(
            [
                "## Validation officielle",
                "",
                "Chaque finaliste est réentraîné sur toutes les relations train avec la graine 42. Le nombre d'époques et le mélange restent ceux retenus en interne. Aucun réglage ne suit ces scores de validation.",
                "",
                table(validation),
                "",
            ]
        )
    text.extend(
        [
            "## Portée",
            "",
            "Les modèles et leurs états sont sauvegardés dans `outputs/research_20260906/token/`, avec les tokens, IDF, résultats par requête et empreintes des sources. Le test final reste fermé. Cette comparaison de développement utilise une seule graine pour les finalistes token ; elle ne quantifie donc pas l'incertitude entre réentraînements.",
            "",
            "Les votes sont un signal communautaire indirect. Le projet ne dispose pas de formules, de structures moléculaires, de concentrations, de mesures de drydown ou de panel sensoriel. Les droits de redistribution des données locales restent non vérifiés.",
            "",
        ]
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports/research_20260906/token.md"
    )
    parser.add_argument("--stage", choices=("all", "inner", "finalists"), default="all")
    args = parser.parse_args()
    output = args.output.resolve()
    stable = (ROOT / "outputs/embeddings").resolve()
    if output == stable or stable in output.parents:
        raise ValueError("Token experiments cannot write to the stable export")
    output.mkdir(parents=True, exist_ok=True)
    freeze_plan(output)
    data = load_research_data()
    save_search_protocol(data, output / "split_protocol.json")
    with threadpool_limits(limits=2):
        inputs = build_token_inputs(data.catalog)
        print(
            f"Token vocabulary={len(inputs.vocabulary)}; truncated={inputs.truncated_perfumes}; inner={len(data.inner_queries)}; validation={len(data.validation_queries)}",
            flush=True,
        )
        inner = []
        for name, config in fixed_grid().items():
            directory = output / "inner" / name
            if args.stage == "finalists" and not (directory / "metrics.json").exists():
                raise ValueError(f"Missing inner trial {name}")
            metrics = run_one(data, inputs, directory, name, config, "inner")
            inner.append({"name": name, "architecture": config.architecture, **metrics})
        finalists = {}
        for architecture in ("deepsets", "transformer"):
            selected = min(
                (row for row in inner if row["architecture"] == architecture),
                key=lambda row: (
                    -row["weighted_ndcg_at_10"],
                    -row["hit_at_10"],
                    -row["mrr"],
                    row["name"],
                ),
            )
            finalists[architecture] = selected["name"]
        (output / "finalists.json").write_text(
            json.dumps(
                {
                    "selected_on": "inner",
                    "finalists": finalists,
                    "seed": 42,
                },
                indent=2,
            )
            + "\n"
        )
        write_report(output, args.report, inner, finalists, [], inputs)
        print("Frozen token finalists: " + json.dumps(finalists), flush=True)
        if args.stage == "inner":
            return
        validation = []
        for architecture, name in finalists.items():
            metrics = run_one(
                data,
                inputs,
                output / "validation" / name,
                name,
                fixed_grid()[name],
                "validation",
            )
            validation.append({"name": name, "architecture": architecture, **metrics})
            write_report(output, args.report, inner, finalists, validation, inputs)


if __name__ == "__main__":
    main()

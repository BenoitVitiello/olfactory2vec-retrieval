#!/usr/bin/env python3
"""Package family finalists and their inner scores for the fixed fusion grid."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse
import json
import pickle
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from olfactory2vec.experiments.research_common import load_research_data, SEARCH_ROOT
from olfactory2vec.experiments.ensemble import MetadataReference, check_model_catalog
from olfactory2vec._native_runtime import load_inference_pickle
from olfactory2vec.evaluation.scientific_reset_provenance import sha256_file


def portable_ranker(entry, data):
    """Accept only a complete conversion tied to its original model and ranks."""
    directory = SEARCH_ROOT / "numpy_rankers" / entry["name"]
    manifest = json.loads((directory / "conversion.json").read_text())
    source = ROOT / entry["validation"] / "model.pkl"
    checks = {
        source: "source_model_sha256",
        ROOT / entry["validation"] / "queries.csv": "source_validation_sha256",
        directory / "model.pkl": "model_sha256",
        directory / "validation_scores.npy": "validation_scores_sha256",
        directory / "validation_query_ids.json": "query_ids_sha256",
        directory / "catalog_ids.json": "catalog_ids_sha256",
    }
    for path, key in checks.items():
        if sha256_file(path) != manifest[key]:
            raise ValueError(f"Stale tree conversion: {path}")
    for path, expected in manifest["export_source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError(f"Tree conversion source changed: {path}")
    if (not manifest["all_saved_validation_rows_reproduced"]
            or manifest["maximum_absolute_error"] != 0.0
            or manifest["validation_query_count"] != len(data.validation_queries)):
        raise ValueError("Tree conversion has incomplete numerical verification")
    model = load_inference_pickle(directory / "model.pkl")
    check_model_catalog(model, data.catalog.perfume_id)
    return directory / "model.pkl"


def package_model(entry, data, output):
    validation = ROOT / entry["validation"]
    family = entry["family"]
    if "ranker" in family or family == "graded_monotone":
        return portable_ranker(entry, data)
    direct = validation / "model.pkl"
    if direct.exists():
        return direct
    sibling = validation.parent / "model.pkl"
    if sibling.exists():
        return sibling
    target = output / f"{entry['name']}.pkl"
    if family in {"content", "ppmi"}:
        from olfactory2vec.experiments.content_models import build_content_model

        config = json.loads((validation.parent / "config.json").read_text())
        model = build_content_model(data.catalog, config)
    elif family == "neural":
        from olfactory2vec.experiments.neural_retrieval import NeuralSeedEnsemble

        model = NeuralSeedEnsemble.load(validation / "model")
    elif family == "token":
        from olfactory2vec.experiments.token_retrieval import TokenRetrievalModel

        model = TokenRetrievalModel.load(validation / "model")
    else:
        raise ValueError(f"No packaging rule or saved model for {entry['name']}")
    check_model_catalog(model, data.catalog.perfume_id)
    if not hasattr(model, "perfume_ids"):
        model.perfume_ids = data.catalog.perfume_id.to_numpy(str)
    with target.open("wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return target


def inner_cache(entry):
    inner = ROOT / entry["inner"]
    validation = ROOT / entry["validation"]
    if (inner / "inner_scores.npy").exists():
        return {
            "inner_scores": str(inner / "inner_scores.npy"),
            "inner_query_ids": str(inner / "inner_query_ids.json"),
            "inner_perfume_ids": str(inner / "inner_catalog_ids.json"),
        }
    if (inner / "scores.npy").exists():
        return {
            "inner_scores": str(inner / "scores.npy"),
            "inner_query_ids": str(inner / "query_ids.json"),
            "inner_perfume_ids": str(inner / "perfume_ids.json"),
        }
    finalist = validation.parent
    if (finalist / "inner_scores.npz").exists():
        return {"inner_scores": str(finalist / "inner_scores.npz")}
    if (finalist / "inner_scores.npy").exists():
        family_root = finalist.parents[1]
        return {
            "inner_scores": str(finalist / "inner_scores.npy"),
            "inner_query_ids": str(finalist / "inner_query_ids.json"),
            "inner_perfume_ids": str(family_root / "catalog_ids.json"),
        }
    raise FileNotFoundError(f"Inner score cache missing for {entry['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-registry",
        type=Path,
        default=ROOT / "reports/research_20260906/model_registry.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=SEARCH_ROOT / "ensemble_components"
    )
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = load_research_data()
    registry = json.loads(args.report_registry.read_text())
    names = [entry["name"] for entry in registry["models"]]
    if len(set(names)) != len(names):
        raise ValueError("Report registry model names must be unique")

    reference_path = output / "metadata_reference.pkl"
    reference = MetadataReference.from_catalog(data.catalog, normalize_brand=True)
    reference.perfume_ids = data.catalog.perfume_id.to_numpy(str)
    with reference_path.open("wb") as handle:
        pickle.dump(reference, handle, protocol=pickle.HIGHEST_PROTOCOL)
    specs = [
        {
            "name": "metadata_reference",
            "regime": "metadata",
            "inner_model": str(reference_path),
            "validation_model": str(reference_path),
        }
    ]
    for entry in registry["models"]:
        if (
            entry["family"] in {"reference", "ensemble"}
            or entry["name"] == "transparent_metadata_f0474e9a73"
        ):
            continue
        model_path = package_model(entry, data, output)
        config_path = ROOT / entry["validation"] / "config.json"
        if not config_path.exists():
            config_path = config_path.parent.parent / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        uses_names = entry.get("uses_names", False) or config.get("features") == "name"
        spec = {
            "name": entry["name"],
            "regime": "names" if uses_names else "metadata_or_content",
            "validation_model": str(model_path),
            **inner_cache(entry),
        }
        if model_path.parent.parent == SEARCH_ROOT / "numpy_rankers":
            spec.update({
                "validation_scores": str(model_path.parent / "validation_scores.npy"),
                "validation_query_ids": str(model_path.parent / "validation_query_ids.json"),
                "validation_perfume_ids": str(model_path.parent / "catalog_ids.json"),
            })
        for key, value in spec.items():
            if (
                key.endswith(("_scores", "_query_ids", "_perfume_ids", "_model"))
                and not Path(value).is_file()
            ):
                raise FileNotFoundError(value)
        specs.append(spec)
    payload = {
        "models": specs,
        "inclusion_rule": "All family/regime finalists selected on inner; canonical metadata reference; duplicate raw-brand hybrid excluded in favour of its canonical version.",
        "report_registry": str(args.report_registry),
        "test_split_read": False,
    }
    target = output / "registry.json"
    target.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{len(specs)} components packaged: {target}")


if __name__ == "__main__":
    main()

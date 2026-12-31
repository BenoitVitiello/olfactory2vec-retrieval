"""Deterministic validation runner for Scientific Reset v2 reference systems."""

from __future__ import annotations

import json
import os
import platform
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from olfactory2vec.evaluation.baselines import BaselineScorer, build_baseline_scorers
from olfactory2vec.evaluation.scientific_reset_metrics import (
    EvaluationResult,
    RankingPolicy,
    evaluate_protocol,
    queries_from_relations,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    read_and_verify_manifest,
    sha256_file,
    sha256_json,
    write_json_atomic,
)
from olfactory2vec.preprocessing import preprocess_perfumes


VALIDATION_STAGE = "validation"


@dataclass(frozen=True)
class ReferenceSystem:
    """Declared reference system and its model-selection status."""

    name: str
    scorer_name: str
    eligible_for_selection: bool
    diagnostic_only: bool = False
    leakage_status: str = "not_applicable"
    shortcut_sensitive: bool = False


REFERENCE_SYSTEMS: Mapping[str, ReferenceSystem] = {
    "tfidf_notes": ReferenceSystem(
        name="tfidf_notes",
        scorer_name="tfidf_layered_notes",
        eligible_for_selection=True,
    ),
    "metadata_composite": ReferenceSystem(
        name="metadata_composite",
        scorer_name="metadata_composite",
        eligible_for_selection=True,
        shortcut_sensitive=True,
    ),
    "legacy_contaminated_control": ReferenceSystem(
        name="legacy_contaminated_control",
        scorer_name="current_model_embeddings",
        eligible_for_selection=False,
        diagnostic_only=True,
        leakage_status="contaminated_legacy",
    ),
}


@dataclass(frozen=True)
class ProtocolInputs:
    """Verified validation inputs from one immutable protocol package."""

    protocol: str
    directory: Path
    manifest: Mapping[str, Any]
    audit: Mapping[str, Any]
    catalog: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    verified_files: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class ReferenceEvaluation:
    """One reference system result and the metadata needed for export."""

    system: ReferenceSystem
    result: EvaluationResult


def load_validation_inputs(protocol_dir: str | Path) -> ProtocolInputs:
    """Load and verify validation inputs without opening ``test.csv``."""

    directory = Path(protocol_dir)
    manifest = read_and_verify_manifest(directory / "manifest.json")
    audit = read_and_verify_manifest(directory / "audit.json")
    protocol = str(manifest.get("protocol", ""))
    if protocol not in {"inductive", "transductive_catalog"}:
        raise ValueError(f"Unsupported protocol in manifest: {protocol!r}")
    if not bool(manifest.get("audit_passed")) or not bool(audit.get("passed")):
        raise RuntimeError(f"Protocol audit is not passing: {directory}")
    if str(audit.get("protocol")) != protocol:
        raise ValueError("Protocol manifest and audit disagree on protocol name")

    required_names = ("catalog.csv", "train.csv", "val.csv", "audit.json")
    verified_files = _verify_declared_files(directory, manifest, required_names)
    catalog = pd.read_csv(directory / "catalog.csv")
    train = pd.read_csv(directory / "train.csv")
    validation = pd.read_csv(directory / "val.csv")
    _validate_catalog_alignment(catalog)
    return ProtocolInputs(
        protocol=protocol,
        directory=directory,
        manifest=manifest,
        audit=audit,
        catalog=catalog,
        train=train,
        validation=validation,
        verified_files=verified_files,
    )


def evaluate_reference_systems(
    inputs: ProtocolInputs,
    system_names: Iterable[str],
    *,
    embeddings_dir: str | Path,
    hit_k: Sequence[int] = (1, 5, 10),
    recall_k: Sequence[int] = (5, 10, 50),
    ndcg_k: Sequence[int] = (10,),
    seed: int = 42,
) -> tuple[ReferenceEvaluation, ...]:
    """Evaluate named references through the canonical query evaluator."""

    names = _normalize_system_names(system_names)
    systems = tuple(REFERENCE_SYSTEMS[name] for name in names)
    needs_legacy_embeddings = any(
        system.scorer_name == "current_model_embeddings" for system in systems
    )
    catalog = preprocess_perfumes(inputs.catalog.reset_index(drop=True))
    scorers = {
        scorer.name: scorer
        for scorer in build_baseline_scorers(
            catalog,
            embeddings_dir=embeddings_dir if needs_legacy_embeddings else None,
            seed=int(seed),
        )
    }
    index_by_id = {
        str(perfume_id): index
        for index, perfume_id in enumerate(catalog["perfume_id"].astype(str))
    }
    queries = queries_from_relations(inputs.validation, inputs.train)
    expected_queries = (
        inputs.manifest.get("counts", {})
        .get("evaluable_positive_queries", {})
        .get("val")
    )
    if expected_queries is not None and int(expected_queries) != len(queries):
        raise RuntimeError(
            "Protocol query count does not match canonical evaluator input: "
            f"manifest={expected_queries}, evaluator={len(queries)}"
        )
    policy = RankingPolicy(
        protocol=inputs.protocol,
        exclude_self=True,
        filter_train_positives=inputs.protocol == "transductive_catalog",
    )

    evaluations: list[ReferenceEvaluation] = []
    for system in systems:
        scorer = _required_scorer(scorers, system, embeddings_dir)

        def score_provider(query_id: str, *, selected: BaselineScorer = scorer) -> np.ndarray:
            try:
                source_index = index_by_id[str(query_id)]
            except KeyError as exc:
                raise ValueError(f"Query perfume_id is missing from catalog: {query_id}") from exc
            return selected.score_for_source(source_index)

        result = evaluate_protocol(
            queries,
            score_provider,
            catalog,
            policy,
            hit_k=hit_k,
            recall_k=recall_k,
            ndcg_k=ndcg_k,
            scorer_name=system.name,
        )
        evaluations.append(ReferenceEvaluation(system=system, result=result))
    return tuple(evaluations)


def run_reference_validations(
    config_path: str | Path,
    protocol: str,
    system_names: Iterable[str],
    *,
    protocol_root: str | Path | None = None,
    output_root: str | Path | None = None,
    embeddings_dir: str | Path | None = None,
    stage: str = VALIDATION_STAGE,
) -> tuple[dict[str, Any], ...]:
    """Run reference validation and write deterministic, self-described outputs."""

    if str(stage) != VALIDATION_STAGE:
        raise ValueError(
            "Scientific Reset reference execution is validation-only until a model is "
            "selected; the final test split remains locked."
        )
    configuration_file = Path(config_path)
    config = yaml.safe_load(configuration_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {configuration_file}")
    if str(config.get("protocol_version")) != "scientific_reset_v2":
        raise ValueError("Runner requires protocol_version=scientific_reset_v2")
    if protocol not in {"inductive", "transductive_catalog"}:
        raise ValueError(f"Unsupported protocol: {protocol}")

    names = _normalize_system_names(system_names)
    configured_systems = config.get("reference_systems", {})
    undeclared = [name for name in names if name not in configured_systems]
    if undeclared:
        raise ValueError(f"Reference systems absent from configuration: {undeclared}")

    paths = config.get("outputs", {})
    source_protocol_root = Path(protocol_root or paths["protocol_root"])
    destination_root = Path(output_root or paths["experiment_root"])
    stable_embeddings = Path(embeddings_dir or paths["stable_export"])
    inputs = load_validation_inputs(source_protocol_root / protocol)
    if inputs.protocol != protocol:
        raise ValueError(
            f"Requested protocol {protocol!r} does not match package {inputs.protocol!r}"
        )
    assert_protocol_configuration(inputs.manifest, config)

    evaluation_config = config.get("evaluation", {})
    evaluations = evaluate_reference_systems(
        inputs,
        names,
        embeddings_dir=stable_embeddings,
        hit_k=evaluation_config.get("hit_k", (1, 5, 10)),
        recall_k=evaluation_config.get("recall_k", (5, 10, 50)),
        ndcg_k=evaluation_config.get("ndcg_k", (10,)),
        seed=int(config.get("seed", 42)),
    )

    destinations = {
        evaluation.system.name: destination_root
        / protocol
        / evaluation.system.name
        / VALIDATION_STAGE
        for evaluation in evaluations
    }
    existing = [str(path) for path in destinations.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing evaluation outputs: " + ", ".join(existing)
        )

    summaries: list[dict[str, Any]] = []
    for evaluation in evaluations:
        destination = destinations[evaluation.system.name]
        manifest = _write_evaluation_directory(
            destination=destination,
            evaluation=evaluation,
            inputs=inputs,
            config=config,
            config_path=configuration_file,
            embeddings_dir=stable_embeddings,
        )
        summaries.append(
            {
                "protocol": protocol,
                "stage": VALIDATION_STAGE,
                "system": evaluation.system.name,
                "output": str(destination),
                "development_only": bool(manifest["development_only"]),
                "eligible_for_selection": evaluation.system.eligible_for_selection,
                "evaluated_queries": int(evaluation.result.metrics["evaluated_queries"]),
                "manifest_sha256": str(manifest["manifest_sha256"]),
            }
        )
    return tuple(summaries)


def _write_evaluation_directory(
    *,
    destination: Path,
    evaluation: ReferenceEvaluation,
    inputs: ProtocolInputs,
    config: Mapping[str, Any],
    config_path: Path,
    embeddings_dir: Path,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        metrics_payload = {
            "schema_version": "olfactory2vec_scientific_reset_metrics_v1",
            "protocol_version": str(config["protocol_version"]),
            "protocol": inputs.protocol,
            "stage": VALIDATION_STAGE,
            "system": _system_payload(evaluation.system),
            "development_only": bool(inputs.manifest.get("development_only", True)),
            "metrics": dict(evaluation.result.metrics),
            "candidate_policy": _candidate_policy_payload(inputs.protocol),
            "metadata_coverage": _metadata_coverage(inputs.catalog),
            "scope": (
                "Fragrance similarity retrieval using note-pyramid metadata and "
                "community-similarity proxy supervision."
            ),
            "limitations": list(config.get("limitations", [])),
        }
        write_json_atomic(temporary / "metrics.json", metrics_payload)
        evaluation.result.rows.to_csv(
            temporary / "queries.csv",
            index=False,
            lineterminator="\n",
            float_format="%.17g",
        )
        output_files = [
            _file_record(temporary / filename)
            for filename in ("metrics.json", "queries.csv")
        ]
        input_files = [dict(record) for record in inputs.verified_files]
        if evaluation.system.scorer_name == "current_model_embeddings":
            input_files.append(
                {
                    "name": "perfume_embeddings.npy",
                    "bytes": (embeddings_dir / "perfume_embeddings.npy").stat().st_size,
                    "sha256": sha256_file(embeddings_dir / "perfume_embeddings.npy"),
                    "role": "legacy_contaminated_control",
                }
            )
        manifest = attach_manifest_hash(
            {
                "schema_version": "olfactory2vec_scientific_reset_evaluation_manifest_v1",
                "protocol_version": str(config["protocol_version"]),
                "protocol": inputs.protocol,
                "stage": VALIDATION_STAGE,
                "test_split_read": False,
                "system": _system_payload(evaluation.system),
                "canonical": bool(inputs.manifest.get("canonical", False)),
                "development_only": bool(inputs.manifest.get("development_only", True)),
                "protocol_manifest_sha256": str(inputs.manifest["manifest_sha256"]),
                "configuration": {
                    "name": config_path.name,
                    "sha256": sha256_file(config_path),
                    "resolved_sha256": sha256_json(config),
                    "seed": int(config.get("seed", 42)),
                },
                "runtime": {
                    "python": platform.python_version(),
                    "implementation": platform.python_implementation(),
                },
                "source_files": _source_file_records(),
                "inputs": input_files,
                "files": output_files,
                "metrics": dict(evaluation.result.metrics),
                "candidate_policy": _candidate_policy_payload(inputs.protocol),
                "metadata_coverage": _metadata_coverage(inputs.catalog),
                "limitations": list(config.get("limitations", [])),
            }
        )
        write_json_atomic(temporary / "manifest.json", manifest)
        os.replace(temporary, destination)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _verify_declared_files(
    directory: Path,
    manifest: Mapping[str, Any],
    required_names: Sequence[str],
) -> tuple[Mapping[str, Any], ...]:
    records = {
        str(record.get("name")): record
        for record in manifest.get("files", [])
        if isinstance(record, dict)
    }
    verified: list[Mapping[str, Any]] = []
    for name in required_names:
        if name not in records:
            raise ValueError(f"Protocol manifest does not declare required file: {name}")
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(path)
        record = records[name]
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        if int(record.get("bytes", -1)) != actual_size or record.get("sha256") != actual_hash:
            raise ValueError(f"Protocol file integrity check failed: {path}")
        verified.append(
            {
                "name": name,
                "bytes": actual_size,
                "sha256": actual_hash,
                "role": "protocol_validation_input",
            }
        )
    return tuple(verified)


def assert_protocol_configuration(
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    """Reject a protocol built from a different resolved v2 configuration."""

    recorded = manifest.get("configuration", {}).get("resolved_sha256")
    if not recorded:
        raise ValueError("Protocol manifest has no resolved configuration fingerprint")
    actual = sha256_json(config)
    if str(recorded) != actual:
        raise ValueError(
            "Protocol configuration fingerprint mismatch: "
            f"manifest={recorded}, current={actual}"
        )


def _validate_catalog_alignment(catalog: pd.DataFrame) -> None:
    required = {"perfume_id", "metadata_index"}
    missing = sorted(required.difference(catalog.columns))
    if missing:
        raise ValueError(f"Catalog is missing alignment columns: {missing}")
    ids = catalog["perfume_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError("Catalog contains duplicate perfume_id values")
    indices = pd.to_numeric(catalog["metadata_index"], errors="coerce").to_numpy()
    expected = np.arange(len(catalog), dtype=np.int64)
    if indices.shape != expected.shape or not np.array_equal(indices, expected):
        raise ValueError(
            "Catalog metadata_index must be contiguous and aligned with stable embedding rows"
        )


def _normalize_system_names(system_names: Iterable[str]) -> tuple[str, ...]:
    names = tuple(dict.fromkeys(str(name).strip() for name in system_names if str(name).strip()))
    if not names:
        raise ValueError("At least one reference system is required")
    unknown = [name for name in names if name not in REFERENCE_SYSTEMS]
    if unknown:
        raise ValueError(f"Unknown reference systems: {unknown}")
    return names


def _required_scorer(
    scorers: Mapping[str, BaselineScorer],
    system: ReferenceSystem,
    embeddings_dir: str | Path,
) -> BaselineScorer:
    if system.scorer_name not in scorers:
        if system.scorer_name == "current_model_embeddings":
            raise FileNotFoundError(
                Path(embeddings_dir) / "perfume_embeddings.npy"
            )
        raise RuntimeError(f"Baseline scorer was not built: {system.scorer_name}")
    return scorers[system.scorer_name]


def _system_payload(system: ReferenceSystem) -> dict[str, Any]:
    return {
        "name": system.name,
        "scorer": system.scorer_name,
        "eligible_for_selection": system.eligible_for_selection,
        "diagnostic_only": system.diagnostic_only,
        "leakage_status": system.leakage_status,
        "shortcut_sensitive": system.shortcut_sensitive,
    }


def _candidate_policy_payload(protocol: str) -> dict[str, Any]:
    return {
        "catalog": "complete_metadata_export",
        "exclude_self_identity": True,
        "filter_train_positives": protocol == "transductive_catalog",
        "score_order": "descending",
        "tie_breaker": "perfume_id_ascending",
    }


def _metadata_coverage(catalog: pd.DataFrame) -> dict[str, float | int]:
    prepared = preprocess_perfumes(catalog)
    note_available = prepared[["top_notes", "heart_notes", "base_notes"]].apply(
        lambda row: any(bool(value) for value in row), axis=1
    )
    accord_available = prepared["accords"].map(bool)
    coverage: dict[str, float | int] = {
        "catalog_rows": int(len(prepared)),
        "note_pyramid_rows": int(note_available.sum()),
        "accord_rows": int(accord_available.sum()),
    }
    for column in ("brand", "gender", "year", "rating_value", "rating_count"):
        if column not in prepared.columns:
            coverage[f"{column}_rows"] = 0
            continue
        values = prepared[column]
        if column in {"year", "rating_value", "rating_count"}:
            available = pd.to_numeric(values, errors="coerce").notna()
        else:
            available = values.fillna("").astype(str).str.strip().ne("")
        coverage[f"{column}_rows"] = int(available.sum())
    return coverage


def _source_file_records() -> list[dict[str, str]]:
    repository = Path(__file__).resolve().parents[2]
    paths = (
        Path(__file__),
        repository / "olfactory2vec/evaluation/baselines.py",
        repository / "olfactory2vec/evaluation/scientific_reset_metrics.py",
    )
    return [{"name": path.name, "sha256": sha256_file(path)} for path in paths]


def _file_record(path: Path) -> dict[str, Any]:
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }

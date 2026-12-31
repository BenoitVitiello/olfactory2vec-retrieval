"""Signal-quality analysis for fragrance similarity retrieval.

This module does not add a new model architecture. It audits which local signals
best approximate community-perceived smell similarity and builds explainable
diagnostics around those signals.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize

from olfactory2vec.config import LAYER_COLUMNS, LAYER_WEIGHTS
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.evaluation.split_user_pairs import assign_splits
from olfactory2vec.perception.data_audit import ResearchData, load_research_data, write_schema_audit
from olfactory2vec.perception.evaluation import evaluate_retrieval
from olfactory2vec.perception.features import FeatureBlock, build_feature_blocks, combine_blocks
from olfactory2vec.perception.models import (
    build_graph_svd_artifact,
    l2_normalize,
    reduce_feature_matrix,
)
from olfactory2vec.perception.similarity_dataset import SimilarityDataset, build_similarity_dataset
from olfactory2vec.preprocessing import normalize_note


LOGGER = logging.getLogger(__name__)
ScoreProvider = Callable[[int], np.ndarray]


def run_signal_quality_audit(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run the local signal-quality audit and write reports/diagnostics."""

    config = load_signal_quality_config(config_path)
    seed = int(config.get("seed", 42))
    np.random.seed(seed)
    logging.basicConfig(level=str(config.get("logging", {}).get("level", "WARNING")).upper())
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    output_dir = Path(config.get("output_dir", "outputs/experiments/signal_quality"))
    reports_dir = output_dir / "reports"
    figures_dir = output_dir / "figures"
    graph_dir = output_dir / "graphs"
    notes_dir = output_dir / "note_relationships"
    benchmark_dir = output_dir / "benchmarks"
    for directory in (reports_dir, figures_dir, graph_dir, notes_dir, benchmark_dir):
        directory.mkdir(parents=True, exist_ok=True)

    data = _load_data(config)
    df = _merge_auxiliary_text(data.df, config.get("data", {}).get("auxiliary_perfumes_csv"))
    data = ResearchData(
        raw_df=data.raw_df,
        df=df,
        perfume_csv=data.perfume_csv,
        reminds_me_path=data.reminds_me_path,
        source_notes=data.source_notes,
    )

    similarity = _build_similarity(data, config)
    split_edges = _split_edges(similarity.edges, config)
    train_edges = split_edges.loc[split_edges["split"].eq("train")].copy() if not split_edges.empty else pd.DataFrame()
    test_edges = split_edges.loc[split_edges["split"].eq("test")].copy() if not split_edges.empty else pd.DataFrame()

    audit_summary = write_schema_audit(data, reports_dir, edges=similarity.edges)
    vocab = EntityVocabulary.build(
        df,
        min_note_freq=int(config.get("features", {}).get("min_note_freq", 2)),
        min_accord_freq=int(config.get("features", {}).get("min_accord_freq", 1)),
    )
    blocks = build_feature_blocks(
        df,
        max_text_features=int(config.get("features", {}).get("max_text_features", 4096)),
        include_metadata=True,
    )

    providers, embeddings = _build_signal_providers(df, vocab, blocks, train_edges, config, output_dir)
    availability = signal_availability_table(df, similarity, config)
    availability.to_csv(reports_dir / "signal_availability.csv", index=False)

    signal_evidence, rank_tables = evaluate_signal_information(
        df=df,
        providers=providers,
        train_edges=train_edges,
        test_edges=test_edges,
        all_edges=similarity.edges,
        config=config,
    )
    signal_evidence.to_csv(reports_dir / "signal_information_ranking.csv", index=False)
    for name, table in rank_tables.items():
        table.to_csv(reports_dir / f"rank_table_{_slug(name)}.csv", index=False)

    weighted_edges = build_confidence_weighted_graph_edges(df, similarity.edges, providers, config)
    weighted_edges.to_csv(graph_dir / "confidence_weighted_edges.csv", index=False)
    graph = graph_from_edges(weighted_edges, len(df))

    cluster_result = discover_perfume_clusters(
        df=df,
        graph=graph,
        embeddings=embeddings["full_hybrid_signal"],
        output_dir=output_dir,
        config=config,
        seed=seed,
    )

    note_result = analyze_note_relationships(df, vocab, output_dir=output_dir, config=config, seed=seed)

    family_by_perfume = dominant_family_by_perfume(df, cluster_result["louvain_assignments"], cluster_result["cluster_summary"])
    explanation = build_explainable_retrieval(
        df=df,
        provider=providers["full_hybrid_signal"],
        graph=graph,
        split_edges=split_edges,
        cluster_assignments=cluster_result["louvain_assignments"],
        family_by_perfume=family_by_perfume,
        config=config,
    )
    explanation.to_csv(reports_dir / "explainable_retrieval_examples.csv", index=False)

    human_eval = build_human_evaluation_set(
        df=df,
        provider=providers["full_hybrid_signal"],
        graph=graph,
        cluster_assignments=cluster_result["louvain_assignments"],
        family_by_perfume=family_by_perfume,
        source_count=int(config.get("human_eval", {}).get("source_count", 100)),
        neighbors_per_source=int(config.get("human_eval", {}).get("neighbors_per_source", 10)),
    )
    human_eval_path = benchmark_dir / "human_olfactory_similarity_v1.csv"
    human_eval.to_csv(human_eval_path, index=False)
    permanent_dir = Path(config.get("human_eval", {}).get("permanent_dir", "benchmarks"))
    permanent_dir.mkdir(parents=True, exist_ok=True)
    human_eval.to_csv(permanent_dir / "human_olfactory_similarity_v1.csv", index=False)

    marginal = marginal_signal_contribution(signal_evidence)
    marginal.to_csv(reports_dir / "marginal_signal_contribution.csv", index=False)

    _write_visualizations(signal_evidence, availability, cluster_result, note_result, figures_dir)
    report_path = reports_dir / "signal_quality_report.md"
    write_signal_quality_report(
        path=report_path,
        data=data,
        audit_summary=audit_summary,
        similarity=similarity,
        availability=availability,
        signal_evidence=signal_evidence,
        marginal=marginal,
        weighted_edges=weighted_edges,
        cluster_result=cluster_result,
        note_result=note_result,
        human_eval_path=human_eval_path,
        config=config,
    )

    manifest = {
        "config_path": str(config_path) if config_path else None,
        "output_dir": str(output_dir),
        "report_path": str(report_path),
        "perfumes": int(len(df)),
        "resolved_reminds_me_edges": int(len(similarity.edges)),
        "unresolved_reminds_me_mentions": int(len(similarity.unresolved)),
        "confidence_weighted_edges": int(len(weighted_edges)),
        "best_single_signal": _best_single_signal(signal_evidence),
        "notes": data.source_notes,
    }
    (output_dir / "signal_quality_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def load_signal_quality_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load signal-quality audit configuration."""

    defaults: dict[str, Any] = {
        "seed": 42,
        "output_dir": "outputs/experiments/signal_quality",
        "data": {
            "perfume_csv": "data/fra_cleaned.csv",
            "reminds_me_jsonl": None,
            "augment_from_reminds_me": True,
            "auxiliary_perfumes_csv": "data/fra_perfumes.csv",
        },
        "features": {
            "min_note_freq": 2,
            "min_accord_freq": 1,
            "max_text_features": 4096,
        },
        "graph": {
            "min_total_votes": 3.0,
            "wilson_z": 1.64,
            "similarity_formula": "wilson",
            "confidence_formula": "log",
            "confidence_tau": 10.0,
            "note_top_k": 4,
            "accord_top_k": 4,
            "min_note_similarity": 0.34,
            "min_accord_similarity": 0.40,
            "indirect_top_k": 6,
        },
        "split": {
            "mode": "source",
            "train_fraction": 0.8,
            "val_fraction": 0.1,
        },
        "evaluation": {
            "positive_threshold": 0.5,
            "k_values": [5, 10, 20],
            "max_pair_diagnostics": 6000,
        },
        "clustering": {
            "max_nodes": 3000,
            "spectral_clusters": 24,
            "louvain_resolution": 1.0,
            "umap_neighbors": 25,
            "umap_min_dist": 0.10,
        },
        "note_relationships": {
            "embedding_dim": 64,
            "min_note_frequency": 2,
            "substitute_top_k": 6,
            "negative_pair_top_notes": 350,
        },
        "human_eval": {
            "source_count": 100,
            "neighbors_per_source": 10,
            "permanent_dir": "benchmarks",
        },
    }
    if config_path is None:
        return defaults
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Signal-quality config not found: {path}")
    if path.suffix.lower() == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            import yaml
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError("PyYAML is required for YAML configs.") from exc
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Signal-quality config must be a mapping: {path}")
    return _deep_merge(defaults, loaded)


def signal_availability_table(df: pd.DataFrame, similarity: SimilarityDataset, config: dict[str, Any]) -> pd.DataFrame:
    """Return coverage and prior information-content estimates for local signals."""

    rows: list[dict[str, object]] = []
    source_nodes = set(similarity.edges.get("source_idx", pd.Series(dtype=int)).astype(int).tolist()) if not similarity.edges.empty else set()
    target_nodes = set(similarity.edges.get("target_idx", pd.Series(dtype=int)).astype(int).tolist()) if not similarity.edges.empty else set()
    edge_nodes = source_nodes | target_nodes

    def add(signal: str, coverage: int, unique: int, category: str, prior: str, notes: str) -> None:
        rows.append(
            {
                "signal": signal,
                "available_perfumes": int(coverage),
                "coverage_fraction": float(coverage / max(len(df), 1)),
                "unique_values_or_edges": int(unique),
                "estimated_information_content": prior,
                "signal_category": category,
                "notes": notes,
            }
        )

    all_notes = df.apply(lambda row: _note_set(row), axis=1)
    add("notes", int(all_notes.map(bool).sum()), int(len(set().union(*all_notes.tolist())) if len(all_notes) else 0), "structured smell metadata", "strong", "Normalized top, heart, and base notes.")
    for layer, column in (("top_notes", "top_notes"), ("heart_notes", "heart_notes"), ("base_notes", "base_notes")):
        values = df[column].apply(lambda value: bool(value)) if column in df else pd.Series(False, index=df.index)
        uniques = sorted({note for notes in df.get(column, []) for note in (notes or [])})
        add(layer, int(values.sum()), len(uniques), "note-pyramid representation", "strong", f"Layer-specific note list from `{column}`.")
    accords = df.get("accords", pd.Series([[]] * len(df))).apply(lambda value: bool(value))
    accord_terms = sorted({accord for values in df.get("accords", []) for accord in (values or [])})
    add("accords", int(accords.sum()), len(accord_terms), "community-derived smell metadata", "strong", "Main accords are coarse but directly smell-oriented.")
    add("ratings", int(pd.to_numeric(df.get("rating_value", pd.Series(index=df.index)), errors="coerce").notna().sum()), 0, "preference metadata", "weak", "Rating value is preference/quality signal, not a smell-similarity label.")
    add("votes", int(pd.to_numeric(df.get("rating_count", pd.Series(index=df.index)), errors="coerce").fillna(0).gt(0).sum()), 0, "popularity metadata", "weak", "Rating count measures visibility and confidence more than smell.")
    add("gender", int(df.get("gender", pd.Series("", index=df.index)).fillna("").astype(str).str.len().gt(0).sum()), int(df.get("gender", pd.Series(dtype=object)).nunique()), "metadata", "weak", "Useful for stratification, risky as a shortcut.")
    add("brand", int(df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str).str.len().gt(0).sum()), int(df.get("brand", pd.Series(dtype=object)).nunique()), "metadata", "weak", "Brand can indicate style but is not direct olfactory supervision.")
    add("reminds_me", len(edge_nodes), len(similarity.edges), "community-similarity signal", "very strong", "Direct human comparison signal; sparse and popularity-biased.")
    add("people_who_like_this_also_like", 0, 0, "collaborative preference signal", "unavailable", "No structured local field was found.")
    text_coverage = _text_coverage(df)
    add("description_or_review_text", text_coverage, 0, "text signal", "medium", "Local descriptions are available; structured user review text is not cleanly separated.")
    add("perfumer", int(_has_any_column_text(df, ["Perfumer1", "Perfumer2", "perfumers_aux"]).sum()), 0, "creator metadata", "weak", "Potential stylistic prior, not direct smell similarity.")
    add("country", int(_has_any_column_text(df, ["Country"]).sum()), int(df.get("Country", pd.Series(dtype=object)).nunique()), "metadata", "weak", "Potential market/style prior.")
    add("year", int(pd.to_numeric(df.get("year", pd.Series(index=df.index)), errors="coerce").notna().sum()), 0, "metadata", "weak", "Temporal trend signal, not direct smell similarity.")
    return pd.DataFrame(rows)


def evaluate_signal_information(
    df: pd.DataFrame,
    providers: dict[str, ScoreProvider],
    train_edges: pd.DataFrame,
    test_edges: pd.DataFrame,
    all_edges: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate each signal against held-out community-similarity edges."""

    k_values = config.get("evaluation", {}).get("k_values", [5, 10, 20])
    positive_threshold = float(config.get("evaluation", {}).get("positive_threshold", 0.5))
    pair_rows = _sample_pair_diagnostics(
        num_items=len(df),
        positives=test_edges,
        all_edges=all_edges,
        max_pairs=int(config.get("evaluation", {}).get("max_pair_diagnostics", 6000)),
        seed=int(config.get("seed", 42)),
    )
    evidence_rows: list[dict[str, object]] = []
    rank_tables: dict[str, pd.DataFrame] = {}
    for name, provider in providers.items():
        if name.startswith("_"):
            continue
        retrieval = evaluate_retrieval(
            edges=test_edges,
            score_provider=provider,
            num_items=len(df),
            scorer_name=name,
            train_edges=train_edges,
            positive_threshold=positive_threshold,
            k_values=k_values,
        )
        metrics = dict(retrieval.metrics)
        rank_tables[name] = retrieval.rank_rows
        pair_metrics = _pair_signal_metrics(pair_rows, provider) if not pair_rows.empty else {}
        row = {
            "signal": name,
            "source_group": _source_group(name),
            **metrics,
            **pair_metrics,
        }
        row["evidence_score"] = _evidence_score(row)
        evidence_rows.append(row)
    evidence = pd.DataFrame(evidence_rows)
    if not evidence.empty:
        evidence = evidence.sort_values(["evidence_score", "ndcg_at_10", "mrr"], ascending=False).reset_index(drop=True)
        evidence.insert(0, "rank", np.arange(1, len(evidence) + 1))
    return evidence, rank_tables


def build_confidence_weighted_graph_edges(
    df: pd.DataFrame,
    reminds_edges: pd.DataFrame,
    providers: dict[str, ScoreProvider],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build a multi-source confidence-weighted directed graph edge table."""

    rows: list[dict[str, object]] = []
    if not reminds_edges.empty:
        max_votes = max(float(reminds_edges.get("total_votes", pd.Series([1.0])).max()), 1.0)
        direct_lookup = set()
        for row in reminds_edges.itertuples(index=False):
            source = int(row.source_idx)
            target = int(row.target_idx)
            direct_lookup.add((source, target))
            total_votes = float(getattr(row, "total_votes", 1.0) or 1.0)
            wilson = float(getattr(row, "wilson_score", 0.0) or 0.0)
            confidence = float(np.clip(0.35 + 0.50 * wilson + 0.15 * (math.log1p(total_votes) / math.log1p(max_votes)), 0.0, 1.0))
            rows.append(_edge_row(df, source, target, "direct_reminds_me", confidence, wilson, f"votes={total_votes:g}"))

        reciprocal_pairs = {(src, tgt) for src, tgt in direct_lookup if (tgt, src) in direct_lookup}
        for source, target in reciprocal_pairs:
            rows.append(_edge_row(df, source, target, "reciprocal_reminds_me", 0.95, 1.0, "bidirectional community link"))

        by_source: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for row in reminds_edges.itertuples(index=False):
            by_source[int(row.source_idx)].append((int(row.target_idx), float(getattr(row, "wilson_score", 0.0) or 0.0)))
        top_k = int(config.get("graph", {}).get("indirect_top_k", 6))
        for source, direct_targets in by_source.items():
            for mid, first_score in sorted(direct_targets, key=lambda item: item[1], reverse=True)[:top_k]:
                for target, second_score in sorted(by_source.get(mid, []), key=lambda item: item[1], reverse=True)[:top_k]:
                    if target == source or (source, target) in direct_lookup:
                        continue
                    confidence = float(np.clip(0.25 * min(first_score, second_score), 0.0, 0.30))
                    if confidence > 0:
                        rows.append(_edge_row(df, source, target, "two_hop_reminds_me", confidence, min(first_score, second_score), f"via={mid}"))

    graph_cfg = config.get("graph", {})
    note_edges = _top_sparse_similarity_edges(
        providers["_weighted_notes_matrix"],
        top_k=int(graph_cfg.get("note_top_k", 4)),
        min_score=float(graph_cfg.get("min_note_similarity", 0.34)),
    )
    for source, target, score in note_edges:
        rows.append(_edge_row(df, source, target, "shared_weighted_notes", min(0.62, 0.55 * score), score, "cosine(weighted_notes)"))
    accord_edges = _top_sparse_similarity_edges(
        providers["_accord_matrix"],
        top_k=int(graph_cfg.get("accord_top_k", 4)),
        min_score=float(graph_cfg.get("min_accord_similarity", 0.40)),
    )
    for source, target, score in accord_edges:
        rows.append(_edge_row(df, source, target, "shared_accords", min(0.68, 0.60 * score), score, "cosine(accords)"))

    if not rows:
        return pd.DataFrame(columns=_edge_columns())
    raw = pd.DataFrame(rows)
    grouped_rows: list[dict[str, object]] = []
    for (source, target), group in raw.groupby(["source_idx", "target_idx"], sort=False):
        confidences = group["confidence_score"].astype(float).clip(0, 1).to_numpy()
        combined = float(1.0 - np.prod(1.0 - confidences))
        first = group.iloc[0]
        grouped_rows.append(
            {
                "source_idx": int(source),
                "target_idx": int(target),
                "source_perfume_id": first["source_perfume_id"],
                "target_perfume_id": first["target_perfume_id"],
                "source_name": first["source_name"],
                "source_brand": first["source_brand"],
                "target_name": first["target_name"],
                "target_brand": first["target_brand"],
                "confidence_score": combined,
                "max_similarity_score": float(group["similarity_score"].astype(float).max()),
                "evidence_source": "+".join(sorted(group["evidence_source"].astype(str).unique())),
                "evidence_count": int(len(group)),
                "evidence_detail": " | ".join(group["evidence_detail"].astype(str).head(6)),
            }
        )
    return pd.DataFrame(grouped_rows).sort_values("confidence_score", ascending=False).reset_index(drop=True)


def graph_from_edges(edges: pd.DataFrame, num_nodes: int) -> nx.Graph:
    """Build an undirected weighted graph from confidence-weighted edges."""

    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    if edges.empty:
        return graph
    for row in edges.itertuples(index=False):
        source = int(row.source_idx)
        target = int(row.target_idx)
        weight = float(getattr(row, "confidence_score", 0.0) or 0.0)
        if source == target or weight <= 0:
            continue
        if graph.has_edge(source, target):
            graph[source][target]["weight"] = max(float(graph[source][target].get("weight", 0.0)), weight)
        else:
            graph.add_edge(source, target, weight=weight)
    return graph


def discover_perfume_clusters(
    df: pd.DataFrame,
    graph: nx.Graph,
    embeddings: np.ndarray,
    output_dir: Path,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Run graph and embedding clustering diagnostics."""

    cluster_dir = output_dir / "clusters"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    resolution = float(config.get("clustering", {}).get("louvain_resolution", 1.0))
    try:
        communities = nx.algorithms.community.louvain_communities(
            graph,
            weight="weight",
            resolution=resolution,
            seed=seed,
        )
        louvain_status = "ok"
    except Exception as exc:  # pragma: no cover - version dependent fallback
        LOGGER.warning("Louvain unavailable, using greedy modularity: %s", exc)
        communities = list(nx.algorithms.community.greedy_modularity_communities(graph, weight="weight"))
        louvain_status = f"fallback_greedy_modularity: {type(exc).__name__}"

    louvain_assignments = {}
    for community_id, nodes in enumerate(sorted(communities, key=lambda values: (-len(values), min(values) if values else 0))):
        for node in nodes:
            louvain_assignments[int(node)] = int(community_id)

    assignments = _cluster_assignment_frame(df, louvain_assignments, "louvain")
    assignments.to_csv(cluster_dir / "louvain_assignments.csv", index=False)
    cluster_summary = summarize_clusters(df, louvain_assignments, method="louvain")
    cluster_summary.to_csv(cluster_dir / "louvain_cluster_summary.csv", index=False)

    spectral_assignments, spectral_status = _run_spectral_clustering(graph, df, config, seed)
    spectral_assignments.to_csv(cluster_dir / "spectral_assignments.csv", index=False)
    spectral_summary = (
        summarize_clusters(df, dict(zip(spectral_assignments["perfume_idx"], spectral_assignments["cluster_id"], strict=False)), "spectral")
        if not spectral_assignments.empty
        else pd.DataFrame()
    )
    spectral_summary.to_csv(cluster_dir / "spectral_cluster_summary.csv", index=False)

    hdbscan_assignments, hdbscan_status = _run_hdbscan_if_available(df, embeddings, config, seed)
    hdbscan_assignments.to_csv(cluster_dir / "hdbscan_assignments.csv", index=False)

    projection = _embedding_projection(df, embeddings, louvain_assignments, config, seed)
    projection.to_csv(cluster_dir / "embedding_projection_louvain.csv", index=False)

    method_summary = pd.DataFrame(
        [
            {"method": "louvain", "status": louvain_status, "assigned_perfumes": int(len(assignments)), "clusters": int(assignments["cluster_id"].nunique()) if not assignments.empty else 0},
            {"method": "leiden", "status": "skipped: leidenalg/igraph not installed in local environment", "assigned_perfumes": 0, "clusters": 0},
            {"method": "spectral", "status": spectral_status, "assigned_perfumes": int(len(spectral_assignments)), "clusters": int(spectral_assignments["cluster_id"].nunique()) if not spectral_assignments.empty else 0},
            {"method": "hdbscan", "status": hdbscan_status, "assigned_perfumes": int(len(hdbscan_assignments)), "clusters": int(hdbscan_assignments["cluster_id"].nunique()) if not hdbscan_assignments.empty else 0},
        ]
    )
    method_summary.to_csv(cluster_dir / "cluster_method_summary.csv", index=False)

    return {
        "louvain_assignments": louvain_assignments,
        "cluster_summary": cluster_summary,
        "spectral_summary": spectral_summary,
        "method_summary": method_summary,
        "projection": projection,
        "cluster_dir": str(cluster_dir),
    }


def analyze_note_relationships(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    output_dir: Path,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Build note co-occurrence graph, note embeddings, substitutes, and ontology."""

    note_dir = output_dir / "note_relationships"
    note_dir.mkdir(parents=True, exist_ok=True)
    min_freq = int(config.get("note_relationships", {}).get("min_note_frequency", 2))
    note_matrix, notes = _note_occurrence_matrix(df, min_freq=min_freq)
    cooc = (note_matrix.T @ note_matrix).astype(np.float32).tocsr()
    cooc.setdiag(0)
    cooc.eliminate_zeros()
    frequencies = np.asarray((note_matrix > 0).sum(axis=0)).ravel().astype(float)
    ppmi = _ppmi(cooc, frequencies, max(len(df), 1))
    dim = int(config.get("note_relationships", {}).get("embedding_dim", 64))
    note_embeddings = _reduce_note_matrix(ppmi, dim, seed)
    np.save(note_dir / "note_embeddings.npy", note_embeddings.astype(np.float32))
    np.save(note_dir / "note_embedding.npy", note_embeddings.astype(np.float32))

    metadata = pd.DataFrame(
        {
            "note_id": np.arange(len(notes), dtype=int),
            "note": notes,
            "frequency": frequencies.astype(int),
        }
    )
    metadata.to_csv(note_dir / "note_metadata.csv", index=False)

    cooccurring = _top_cooccurring_notes(cooc, notes, frequencies)
    cooccurring.to_csv(note_dir / "note_cooccurrence_edges.csv", index=False)
    rare_pairs = _low_coexistence_pairs(cooc, notes, frequencies, len(df), config)
    rare_pairs.to_csv(note_dir / "note_rare_coexistence_pairs.csv", index=False)
    substitutes = _note_substitutes(cooc, notes, note_embeddings, config)
    substitutes.to_csv(note_dir / "note_substitutes.csv", index=False)

    note_graph = _note_graph_from_cooccurrence(cooc, notes)
    ontology_rows, ontology_payload = _note_ontology(note_graph, cooc, notes, frequencies)
    ontology = pd.DataFrame(ontology_rows)
    ontology.to_csv(note_dir / "note_ontology.csv", index=False)
    (note_dir / "note_ontology.json").write_text(
        json.dumps(ontology_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    community_summary = _note_community_summary(ontology)
    community_summary.to_csv(note_dir / "note_community_summary.csv", index=False)

    return {
        "note_dir": str(note_dir),
        "note_metadata": metadata,
        "cooccurring": cooccurring,
        "rare_pairs": rare_pairs,
        "substitutes": substitutes,
        "ontology": ontology,
        "community_summary": community_summary,
        "note_embeddings_path": str(note_dir / "note_embeddings.npy"),
    }


def build_explainable_retrieval(
    df: pd.DataFrame,
    provider: ScoreProvider,
    graph: nx.Graph,
    split_edges: pd.DataFrame,
    cluster_assignments: dict[int, int],
    family_by_perfume: dict[int, str],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build retrieval diagnostics with shared notes, accords, graph proximity, and families."""

    max_sources = int(config.get("human_eval", {}).get("source_count", 100))
    top_k = int(config.get("human_eval", {}).get("neighbors_per_source", 10))
    sources = _famous_source_indices(df, max_sources)
    relation_lookup = _relation_lookup(split_edges)
    rows: list[dict[str, object]] = []
    for source in sources:
        scores = provider(source).copy()
        scores[source] = -np.inf
        order = np.argsort(scores)[::-1][:top_k]
        for rank, target in enumerate(order, start=1):
            rows.append(
                _retrieval_explanation_row(
                    df=df,
                    source=int(source),
                    target=int(target),
                    rank=rank,
                    score=float(scores[target]),
                    graph=graph,
                    relation_lookup=relation_lookup,
                    cluster_assignments=cluster_assignments,
                    family_by_perfume=family_by_perfume,
                )
            )
    return pd.DataFrame(rows)


def build_human_evaluation_set(
    df: pd.DataFrame,
    provider: ScoreProvider,
    graph: nx.Graph,
    cluster_assignments: dict[int, int],
    family_by_perfume: dict[int, str],
    source_count: int = 100,
    neighbors_per_source: int = 10,
) -> pd.DataFrame:
    """Create a stable manual-review benchmark from famous perfumes and neighbors."""

    sources = _famous_source_indices(df, source_count)
    rows: list[dict[str, object]] = []
    for source_rank, source in enumerate(sources, start=1):
        scores = provider(source).copy()
        scores[source] = -np.inf
        order = np.argsort(scores)[::-1][:neighbors_per_source]
        for neighbor_rank, target in enumerate(order, start=1):
            row = _retrieval_explanation_row(
                df=df,
                source=int(source),
                target=int(target),
                rank=neighbor_rank,
                score=float(scores[target]),
                graph=graph,
                relation_lookup={},
                cluster_assignments=cluster_assignments,
                family_by_perfume=family_by_perfume,
            )
            row.update(
                {
                    "source_popularity_rank": source_rank,
                    "manual_similarity_rating_0_3": "",
                    "manual_reviewer_notes": "",
                    "benchmark_version": "human_olfactory_similarity_v1",
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def marginal_signal_contribution(signal_evidence: pd.DataFrame) -> pd.DataFrame:
    """Summarize marginal contributions from single-source and combined signals."""

    if signal_evidence.empty:
        return pd.DataFrame()
    metric = "ndcg_at_10" if "ndcg_at_10" in signal_evidence.columns else "evidence_score"
    lookup = {row["signal"]: float(row.get(metric, 0.0)) for _, row in signal_evidence.iterrows()}
    rows = []
    for signal in ("graph_train_only", "weighted_notes", "accords", "text_tfidf", "graph_plus_notes", "graph_plus_notes_accords", "full_hybrid_signal"):
        if signal not in lookup:
            continue
        baseline = 0.0
        if signal == "graph_plus_notes":
            baseline = max(lookup.get("graph_train_only", 0.0), lookup.get("weighted_notes", 0.0))
        elif signal == "graph_plus_notes_accords":
            baseline = lookup.get("graph_plus_notes", max(lookup.get("graph_train_only", 0.0), lookup.get("weighted_notes", 0.0)))
        elif signal == "full_hybrid_signal":
            baseline = lookup.get("graph_plus_notes_accords", 0.0)
        rows.append(
            {
                "signal_or_combination": signal,
                metric: lookup[signal],
                "baseline_for_delta": baseline,
                "marginal_delta": lookup[signal] - baseline,
            }
        )
    return pd.DataFrame(rows)


def write_signal_quality_report(
    path: Path,
    data: ResearchData,
    audit_summary: dict[str, Any],
    similarity: SimilarityDataset,
    availability: pd.DataFrame,
    signal_evidence: pd.DataFrame,
    marginal: pd.DataFrame,
    weighted_edges: pd.DataFrame,
    cluster_result: dict[str, Any],
    note_result: dict[str, Any],
    human_eval_path: Path,
    config: dict[str, Any],
) -> None:
    """Write the final Markdown research report."""

    best_single = _best_single_signal(signal_evidence)
    best_overall = signal_evidence.iloc[0]["signal"] if not signal_evidence.empty else "TODO unavailable"
    graph_row = _row_for_signal(signal_evidence, "graph_train_only")
    text_row = _row_for_signal(signal_evidence, "text_tfidf")
    notes_row = _row_for_signal(signal_evidence, "weighted_notes")
    accords_row = _row_for_signal(signal_evidence, "accords")
    lines = [
        "# Olfactory Similarity Signal Quality Report",
        "",
        "## Executive Summary",
        "",
        f"- The best single signal in this local audit is `{best_single}`; the best overall simple representation is `{best_overall}`.",
        "- `structured_document_tfidf` is reported separately because it includes structured labels such as notes and accords; it should not be interpreted as pure NLP or review-text evidence.",
        "- `reminds_me` remains the strongest available proxy perceptual supervision because it directly asks users for similarity, but it is sparse and biased toward perfumes with enough community attention.",
        "- Notes and accords preserve substantial smell-oriented structure; metadata fields such as brand, gender, ratings, and vote counts are useful diagnostics but weak supervision targets.",
        "- The report does not claim objective olfactory similarity. It analyzes local proxy perceptual supervision and structured fragrance embeddings only.",
        "",
        "## Context And Constraints",
        "",
        f"- Perfume rows analyzed: {len(data.df):,}",
        f"- Source perfume CSV: `{data.perfume_csv}`",
        f"- Community-similarity source: `{data.reminds_me_path}`" if data.reminds_me_path else "- Community-similarity source: TODO missing local source",
        f"- Resolved `reminds_me` edges: {len(similarity.edges):,}",
        f"- Unresolved `reminds_me` mentions: {len(similarity.unresolved):,}",
        f"- Confidence-weighted graph edges: {len(weighted_edges):,}",
        "",
    ]
    if data.source_notes:
        lines.extend(["### Source Notes", ""])
        lines.extend(f"- {note}" for note in data.source_notes)
        lines.append("")

    lines.extend(
        [
            "## Methods",
            "",
            "Signals were evaluated by retrieval against held-out `reminds_me` edges, using train edges only for graph-derived representations. Pair-separation diagnostics compare held-out positive edges with sampled non-edge negatives. Confidence graph construction combines direct community links, reciprocal links, two-hop community links, shared weighted-note similarity, and shared-accord similarity.",
            "",
            "Pure text is built only from local description/review fields. The separate `structured_document_tfidf` row uses the repository's broader document construction and includes structured labels; it is useful as a diagnostic but not as evidence that NLP alone is sufficient.",
            "",
            "Cluster analysis uses Louvain on the confidence-weighted graph, spectral clustering on a bounded high-degree graph subset, and HDBSCAN only when the local package is installed. Leiden is reported as skipped when `leidenalg`/`igraph` are unavailable.",
            "",
            "## Signal Availability",
            "",
            _frame_as_markdown(availability[["signal", "coverage_fraction", "unique_values_or_edges", "estimated_information_content", "notes"]]),
            "",
            "## Signal Ranking Evidence",
            "",
            _frame_as_markdown(_report_columns(signal_evidence).head(20)),
            "",
            "## Marginal Source Contribution",
            "",
            _frame_as_markdown(marginal),
            "",
            "## Single-Signal Answer",
            "",
            _single_signal_answer(best_single, notes_row, accords_row, text_row, graph_row),
            "",
            "## Cluster Analysis",
            "",
            _frame_as_markdown(cluster_result["method_summary"]),
            "",
            "Top Louvain communities:",
            "",
            _frame_as_markdown(cluster_result["cluster_summary"].head(15)),
            "",
            "## Note Relationships And Ontology",
            "",
            f"- Note embeddings exported to `{note_result['note_embeddings_path']}`.",
            "- The ontology is graph-detected from note co-occurrence structure; family names are post-hoc descriptive labels based on dominant community terms.",
            "",
            "Most frequent co-occurring note pairs:",
            "",
            _frame_as_markdown(note_result["cooccurring"].head(15)),
            "",
            "Candidate substitute notes:",
            "",
            _frame_as_markdown(note_result["substitutes"].head(15)),
            "",
            "Detected note communities:",
            "",
            _frame_as_markdown(note_result["community_summary"].head(20)),
            "",
            "## Explainability And Human Review",
            "",
            f"- Explainable retrieval examples: `{path.parent / 'explainable_retrieval_examples.csv'}`",
            f"- Permanent human review benchmark: `{human_eval_path}`",
            f"- A copy was also written to `{Path(config.get('human_eval', {}).get('permanent_dir', 'benchmarks')) / 'human_olfactory_similarity_v1.csv'}`.",
            "",
            "Each reviewed neighbor includes cosine similarity, shared notes, shared accords, graph distance, split/direct-edge status, Louvain community, and dominant olfactory family.",
            "",
            "## Recommendations",
            "",
            "- Treat direct and reciprocal `reminds_me` edges as the highest-confidence supervision signal, but keep popularity and hub downweighting because the graph is sparse and visibly biased.",
            "- Use notes and accords as the primary dense fallback for cold-start perfumes with no community edges.",
            "- Do not use same-brand, gender, rating, or vote-count similarity as positives. Keep them as stress-test and shortcut diagnostics.",
            "- Use the human benchmark before promoting a new production export. It is designed to reveal whether graph-supervised retrieval improves perceived fragrance similarity beyond note and text baselines.",
            "",
            "## Limitations",
            "",
            "- No formula-level, molecular, concentration, drydown, or sensory-panel data is present.",
            "- Structured `people who like this also like` data was not found locally.",
            "- User review text is not available as a clean structured table; local descriptions are used as the text signal.",
            "- The full local `fragrantica_flaresolverr.jsonl` file is missing when the pipeline falls back to the partial JSONL, so graph conclusions are qualified.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_data(config: dict[str, Any]) -> ResearchData:
    data_cfg = config.get("data", {})
    return load_research_data(
        perfume_csv=data_cfg.get("perfume_csv"),
        reminds_me_path=data_cfg.get("reminds_me_jsonl") or data_cfg.get("reminds_me_path"),
        augment_from_reminds_me=bool(data_cfg.get("augment_from_reminds_me", True)),
        max_rows=int(data_cfg.get("max_rows", 0) or 0),
    )


def _merge_auxiliary_text(df: pd.DataFrame, auxiliary_path: str | Path | None) -> pd.DataFrame:
    output = df.copy()
    if not auxiliary_path:
        return output
    path = Path(auxiliary_path)
    if not path.exists() or "url" not in output.columns:
        return output
    try:
        aux = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover
        LOGGER.warning("Could not read auxiliary perfume text %s: %s", path, exc)
        return output
    if "url" not in aux.columns:
        return output
    columns = [column for column in ["url", "Description", "Perfumers", "Main Accords"] if column in aux.columns]
    aux = aux[columns].drop_duplicates("url")
    aux = aux.rename(
        columns={
            "Description": "description",
            "Perfumers": "perfumers_aux",
            "Main Accords": "main_accords",
        }
    )
    return output.merge(aux, on="url", how="left")


def _build_similarity(data: ResearchData, config: dict[str, Any]) -> SimilarityDataset:
    if data.reminds_me_path is None:
        return SimilarityDataset(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})
    graph_cfg = config.get("graph", {})
    return build_similarity_dataset(
        data.df,
        data.reminds_me_path,
        min_total_votes=float(graph_cfg.get("min_total_votes", 3.0)),
        wilson_z=float(graph_cfg.get("wilson_z", 1.64)),
        similarity_formula=str(graph_cfg.get("similarity_formula", "wilson")),
        confidence_formula=str(graph_cfg.get("confidence_formula", "log")),
        confidence_tau=float(graph_cfg.get("confidence_tau", 10.0)),
        positive_threshold=float(config.get("evaluation", {}).get("positive_threshold", 0.5)),
    )


def _split_edges(edges: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if edges.empty:
        output = edges.copy()
        output["split"] = []
        return output
    split_cfg = config.get("split", {})
    return assign_splits(
        edges,
        seed=int(config.get("seed", 42)),
        split_mode=str(split_cfg.get("mode", "source")),
        train_fraction=float(split_cfg.get("train_fraction", 0.8)),
        val_fraction=float(split_cfg.get("val_fraction", 0.1)),
    )


def _build_signal_providers(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    blocks: dict[str, FeatureBlock],
    train_edges: pd.DataFrame,
    config: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, ScoreProvider], dict[str, np.ndarray]]:
    seed = int(config.get("seed", 42))
    dimension = int(config.get("models", {}).get("dimension", 128))
    weighted_notes = _normalize_sparse(blocks["weighted_notes"].matrix)
    note_bag = _normalize_sparse(blocks["note_bag"].matrix)
    accords = _normalize_sparse(blocks["accords"].matrix)
    structured_text = _normalize_sparse(blocks["text"].matrix)
    description_text = _description_text_matrix(df, int(config.get("features", {}).get("max_text_features", 4096)))
    metadata = _normalize_sparse(blocks["metadata"].matrix) if "metadata" in blocks else sp.csr_matrix((len(df), 0), dtype=np.float32)
    top = _normalize_sparse(_layer_matrix(df, "top_notes"))
    heart = _normalize_sparse(_layer_matrix(df, "heart_notes"))
    base = _normalize_sparse(_layer_matrix(df, "base_notes"))
    brand = _normalize_sparse(_one_hot_column(df, "brand"))
    gender = _normalize_sparse(_one_hot_column(df, "gender"))

    graph_artifact = build_graph_svd_artifact(
        df=df,
        vocab=vocab,
        train_edges=train_edges,
        fallback_matrix=weighted_notes,
        dimension=dimension,
        seed=seed,
        walk_window=int(config.get("models", {}).get("walk_window", 3)),
    )
    feature_weights = config.get("models", {}).get(
        "feature_weights",
        {"weighted_notes": 1.0, "accords": 0.8, "text": 0.45, "metadata": 0.15},
    )
    hybrid_matrix = normalize(
        sp.hstack(
            [
                weighted_notes * float(feature_weights.get("weighted_notes", 1.0)),
                accords * float(feature_weights.get("accords", 0.8)),
                description_text * float(feature_weights.get("text", 0.45)),
                metadata * float(feature_weights.get("metadata", 0.15)),
            ],
            format="csr",
        ),
        norm="l2",
        copy=False,
    )
    hybrid_embeddings, _ = reduce_feature_matrix(hybrid_matrix, dimension=dimension, seed=seed)
    full_hybrid_embeddings = l2_normalize(
        np.hstack(
            [
                hybrid_embeddings * 0.70,
                graph_artifact.perfume_embeddings * 0.30,
            ]
        )
    )

    providers: dict[str, ScoreProvider] = {
        "weighted_notes": _sparse_provider(weighted_notes),
        "note_bag": _sparse_provider(note_bag),
        "top_notes": _sparse_provider(top),
        "heart_notes": _sparse_provider(heart),
        "base_notes": _sparse_provider(base),
        "accords": _sparse_provider(accords),
        "text_tfidf": _sparse_provider(description_text),
        "structured_document_tfidf": _sparse_provider(structured_text),
        "brand": _sparse_provider(brand),
        "gender": _sparse_provider(gender),
        "metadata": _sparse_provider(metadata),
        "rating_value": _numeric_provider(df.get("rating_value", pd.Series(index=df.index))),
        "rating_count_popularity": _numeric_provider(np.log1p(pd.to_numeric(df.get("rating_count", pd.Series(0, index=df.index)), errors="coerce").fillna(0.0))),
        "graph_train_only": _dense_provider(graph_artifact.perfume_embeddings),
        "graph_plus_notes": _combined_provider({"graph": _dense_provider(graph_artifact.perfume_embeddings), "notes": _sparse_provider(weighted_notes)}, {"graph": 0.55, "notes": 0.45}),
        "graph_plus_notes_accords": _combined_provider({"graph": _dense_provider(graph_artifact.perfume_embeddings), "notes": _sparse_provider(weighted_notes), "accords": _sparse_provider(accords)}, {"graph": 0.45, "notes": 0.35, "accords": 0.20}),
        "full_hybrid_signal": _dense_provider(full_hybrid_embeddings),
        "_weighted_notes_matrix": weighted_notes,
        "_accord_matrix": accords,
    }
    embeddings = {
        "graph_train_only": graph_artifact.perfume_embeddings,
        "hybrid_metadata_signal": hybrid_embeddings,
        "full_hybrid_signal": full_hybrid_embeddings,
    }
    np.save(output_dir / "full_hybrid_signal_embeddings.npy", full_hybrid_embeddings.astype(np.float32))
    return providers, embeddings


def _sparse_provider(matrix: sp.spmatrix) -> ScoreProvider:
    matrix = matrix.tocsr().astype(np.float32)

    def score(source_idx: int) -> np.ndarray:
        if matrix.shape[1] == 0:
            return np.zeros(matrix.shape[0], dtype=np.float32)
        return _dense_sparse_scores(matrix, int(source_idx))

    return score


def _dense_provider(embeddings: np.ndarray) -> ScoreProvider:
    normalized = l2_normalize(embeddings.astype(np.float32))

    def score(source_idx: int) -> np.ndarray:
        return (normalized @ normalized[int(source_idx)]).astype(np.float32)

    return score


def _numeric_provider(values: Any) -> ScoreProvider:
    series = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    fill = float(series.median()) if series.notna().any() else 0.0
    values_array = series.fillna(fill).to_numpy(dtype=np.float32)
    lo = float(np.nanmin(values_array)) if len(values_array) else 0.0
    hi = float(np.nanmax(values_array)) if len(values_array) else 1.0
    scaled = (values_array - lo) / max(hi - lo, 1e-12)

    def score(source_idx: int) -> np.ndarray:
        return (1.0 - np.abs(scaled - scaled[int(source_idx)])).astype(np.float32)

    return score


def _combined_provider(providers: dict[str, ScoreProvider], weights: dict[str, float]) -> ScoreProvider:
    total = sum(max(float(value), 0.0) for value in weights.values()) or 1.0

    def score(source_idx: int) -> np.ndarray:
        combined: np.ndarray | None = None
        for name, provider in providers.items():
            values = provider(source_idx).astype(np.float32) * (float(weights.get(name, 1.0)) / total)
            combined = values if combined is None else combined + values
        return combined if combined is not None else np.zeros(0, dtype=np.float32)

    return score


def _sample_pair_diagnostics(
    num_items: int,
    positives: pd.DataFrame,
    all_edges: pd.DataFrame,
    max_pairs: int,
    seed: int,
) -> pd.DataFrame:
    if positives.empty:
        return pd.DataFrame(columns=["source_idx", "target_idx", "label"])
    rng = np.random.default_rng(seed)
    known = {
        int(source): set(group["target_idx"].astype(int).tolist())
        for source, group in all_edges.groupby("source_idx")
    } if not all_edges.empty else {}
    positive_rows = positives[["source_idx", "target_idx"]].drop_duplicates().copy()
    if len(positive_rows) > max_pairs:
        positive_rows = positive_rows.sample(max_pairs, random_state=seed)
    rows = [
        {"source_idx": int(row.source_idx), "target_idx": int(row.target_idx), "label": 1}
        for row in positive_rows.itertuples(index=False)
    ]
    for row in positive_rows.itertuples(index=False):
        source = int(row.source_idx)
        blocked = known.get(source, set()) | {source}
        for _ in range(100):
            target = int(rng.integers(0, num_items))
            if target not in blocked:
                rows.append({"source_idx": source, "target_idx": target, "label": 0})
                break
    return pd.DataFrame(rows)


def _pair_signal_metrics(pair_rows: pd.DataFrame, provider: ScoreProvider) -> dict[str, float]:
    labels = pair_rows["label"].astype(int).to_numpy()
    if len(np.unique(labels)) < 2:
        return {"pair_auc": float("nan"), "pair_average_precision": float("nan")}
    scores = []
    cache: dict[int, np.ndarray] = {}
    for row in pair_rows.itertuples(index=False):
        source = int(row.source_idx)
        if source not in cache:
            cache[source] = provider(source)
        scores.append(float(cache[source][int(row.target_idx)]))
    try:
        auc = float(roc_auc_score(labels, scores))
    except ValueError:
        auc = float("nan")
    try:
        ap = float(average_precision_score(labels, scores))
    except ValueError:
        ap = float("nan")
    return {"pair_auc": auc, "pair_average_precision": ap}


def _evidence_score(row: dict[str, Any]) -> float:
    ndcg = float(row.get("ndcg_at_10", 0.0) or 0.0)
    mrr = float(row.get("mrr", 0.0) or 0.0)
    auc = float(row.get("pair_auc", 0.5) or 0.5)
    if math.isnan(auc):
        auc = 0.5
    return float(0.55 * ndcg + 0.25 * mrr + 0.20 * max(auc - 0.5, 0.0) * 2.0)


def _top_sparse_similarity_edges(matrix: sp.spmatrix, top_k: int, min_score: float) -> list[tuple[int, int, float]]:
    matrix = matrix.tocsr().astype(np.float32)
    rows: list[tuple[int, int, float]] = []
    if matrix.shape[1] == 0 or top_k <= 0:
        return rows
    for source in range(matrix.shape[0]):
        sparse_scores = matrix @ matrix[source].T
        if not sp.issparse(sparse_scores):
            scores = np.asarray(sparse_scores).ravel().astype(np.float32)
            scores[source] = -np.inf
            if not np.isfinite(scores).any():
                continue
            candidate_count = min(top_k, max(matrix.shape[0] - 1, 0))
            if candidate_count <= 0:
                continue
            candidates = np.argpartition(scores, -candidate_count)[-candidate_count:]
            candidates = candidates[np.argsort(scores[candidates])[::-1]]
            for target in candidates:
                score = float(scores[target])
                if score >= min_score:
                    rows.append((int(source), int(target), score))
            continue

        coo = sparse_scores.tocoo()
        keep = coo.row != source
        candidate_rows = coo.row[keep]
        candidate_scores = coo.data[keep]
        if len(candidate_rows) == 0:
            continue
        if len(candidate_rows) > top_k:
            selection = np.argpartition(candidate_scores, -top_k)[-top_k:]
            candidate_rows = candidate_rows[selection]
            candidate_scores = candidate_scores[selection]
        order = np.argsort(candidate_scores)[::-1]
        for offset in order:
            target = int(candidate_rows[offset])
            score = float(candidate_scores[offset])
            if score >= min_score:
                rows.append((int(source), target, score))
    return rows


def _dense_sparse_scores(matrix: sp.csr_matrix, source_idx: int) -> np.ndarray:
    values = matrix @ matrix[int(source_idx)].T
    if sp.issparse(values):
        return np.asarray(values.toarray()).ravel().astype(np.float32)
    return np.asarray(values).ravel().astype(np.float32)


def _edge_row(df: pd.DataFrame, source: int, target: int, evidence: str, confidence: float, similarity: float, detail: str) -> dict[str, object]:
    source_row = df.iloc[int(source)]
    target_row = df.iloc[int(target)]
    return {
        "source_idx": int(source),
        "target_idx": int(target),
        "source_perfume_id": str(source_row.get("perfume_id", "")),
        "target_perfume_id": str(target_row.get("perfume_id", "")),
        "source_name": str(source_row.get("perfume_name", "")),
        "source_brand": str(source_row.get("brand", "")),
        "target_name": str(target_row.get("perfume_name", "")),
        "target_brand": str(target_row.get("brand", "")),
        "confidence_score": float(confidence),
        "similarity_score": float(similarity),
        "evidence_source": evidence,
        "evidence_detail": detail,
    }


def _run_spectral_clustering(graph: nx.Graph, df: pd.DataFrame, config: dict[str, Any], seed: int) -> tuple[pd.DataFrame, str]:
    max_nodes = int(config.get("clustering", {}).get("max_nodes", 3000))
    degree = sorted(graph.degree(weight="weight"), key=lambda item: item[1], reverse=True)
    nodes = [int(node) for node, value in degree if value > 0][:max_nodes]
    if len(nodes) < 20:
        return pd.DataFrame(columns=["method", "perfume_idx", "perfume_id", "perfume_name", "brand", "cluster_id"]), "skipped: fewer than 20 graph-connected nodes"
    subgraph = graph.subgraph(nodes)
    adjacency = nx.to_numpy_array(subgraph, nodelist=nodes, weight="weight", dtype=np.float32)
    clusters = min(int(config.get("clustering", {}).get("spectral_clusters", 24)), max(2, len(nodes) // 20))
    try:
        labels = SpectralClustering(
            n_clusters=clusters,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=seed,
        ).fit_predict(adjacency)
        assignments = {node: int(label) for node, label in zip(nodes, labels, strict=False)}
        return _cluster_assignment_frame(df, assignments, "spectral"), "ok"
    except Exception as exc:
        return pd.DataFrame(columns=["method", "perfume_idx", "perfume_id", "perfume_name", "brand", "cluster_id"]), f"skipped: {type(exc).__name__}: {exc}"


def _run_hdbscan_if_available(df: pd.DataFrame, embeddings: np.ndarray, config: dict[str, Any], seed: int) -> tuple[pd.DataFrame, str]:
    try:
        import hdbscan  # type: ignore
    except Exception:
        return pd.DataFrame(columns=["method", "perfume_idx", "perfume_id", "perfume_name", "brand", "cluster_id"]), "skipped: hdbscan not installed"
    max_nodes = int(config.get("clustering", {}).get("max_nodes", 3000))
    sources = _famous_source_indices(df, max_nodes)
    labels = hdbscan.HDBSCAN(min_cluster_size=20, metric="euclidean").fit_predict(embeddings[sources])
    assignments = {int(node): int(label) for node, label in zip(sources, labels, strict=False)}
    return _cluster_assignment_frame(df, assignments, "hdbscan"), "ok"


def _embedding_projection(df: pd.DataFrame, embeddings: np.ndarray, assignments: dict[int, int], config: dict[str, Any], seed: int) -> pd.DataFrame:
    max_nodes = int(config.get("clustering", {}).get("max_nodes", 3000))
    nodes = _famous_source_indices(df, max_nodes)
    vectors = embeddings[nodes]
    try:
        import umap  # type: ignore

        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=int(config.get("clustering", {}).get("umap_neighbors", 25)),
            min_dist=float(config.get("clustering", {}).get("umap_min_dist", 0.10)),
            random_state=seed,
        )
        coords = reducer.fit_transform(vectors)
        method = "umap"
    except Exception:
        reducer = TruncatedSVD(n_components=2, random_state=seed)
        coords = reducer.fit_transform(vectors)
        method = "svd_fallback"
    rows = []
    for idx, node in enumerate(nodes):
        row = df.iloc[int(node)]
        rows.append(
            {
                "projection_method": method,
                "perfume_idx": int(node),
                "perfume_id": str(row.get("perfume_id", "")),
                "perfume_name": str(row.get("perfume_name", "")),
                "brand": str(row.get("brand", "")),
                "cluster_id": int(assignments.get(int(node), -1)),
                "x": float(coords[idx, 0]),
                "y": float(coords[idx, 1]),
            }
        )
    return pd.DataFrame(rows)


def summarize_clusters(df: pd.DataFrame, assignments: dict[int, int], method: str) -> pd.DataFrame:
    rows = []
    grouped: dict[int, list[int]] = defaultdict(list)
    for node, cluster_id in assignments.items():
        grouped[int(cluster_id)].append(int(node))
    for cluster_id, nodes in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        if cluster_id < 0:
            continue
        subset = df.iloc[nodes]
        top_notes = _top_terms(subset, ["top_notes", "heart_notes", "base_notes"], 8)
        top_accords = _top_terms(subset, ["accords"], 8)
        rows.append(
            {
                "method": method,
                "cluster_id": int(cluster_id),
                "size": int(len(nodes)),
                "suggested_family": _suggest_family_label(top_notes + top_accords),
                "top_notes": ", ".join(top_notes),
                "top_accords": ", ".join(top_accords),
                "top_brands": ", ".join(subset.get("brand", pd.Series(dtype=object)).fillna("").astype(str).value_counts().head(6).index.tolist()),
                "mean_rating_count": float(pd.to_numeric(subset.get("rating_count", pd.Series(0, index=subset.index)), errors="coerce").fillna(0).mean()),
                "example_perfumes": " | ".join((_label(subset.iloc[i]) for i in range(min(5, len(subset))))),
            }
        )
    return pd.DataFrame(rows)


def dominant_family_by_perfume(df: pd.DataFrame, assignments: dict[int, int], cluster_summary: pd.DataFrame) -> dict[int, str]:
    family_by_cluster = {}
    if not cluster_summary.empty:
        for row in cluster_summary.itertuples(index=False):
            family_by_cluster[int(row.cluster_id)] = str(row.suggested_family)
    return {int(idx): family_by_cluster.get(int(cluster_id), "") for idx, cluster_id in assignments.items()}


def _note_occurrence_matrix(df: pd.DataFrame, min_freq: int) -> tuple[sp.csr_matrix, list[str]]:
    counts: Counter[str] = Counter()
    rows_as_dicts = []
    for _, row in df.iterrows():
        features: dict[str, float] = {}
        for layer, column in LAYER_COLUMNS.items():
            for note in row.get(column, []) or []:
                normalized_note = normalize_note(note)
                if normalized_note:
                    features[normalized_note] = max(features.get(normalized_note, 0.0), float(LAYER_WEIGHTS.get(layer, 1.0)))
                    counts[normalized_note] += 1
        rows_as_dicts.append(features)
    keep = {note for note, count in counts.items() if count >= min_freq}
    filtered = [{note: value for note, value in row.items() if note in keep} for row in rows_as_dicts]
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(filtered).astype(np.float32)
    return matrix, list(vectorizer.get_feature_names_out())


def _ppmi(cooc: sp.csr_matrix, frequencies: np.ndarray, total_perfumes: int) -> sp.csr_matrix:
    coo = cooc.tocoo()
    if coo.nnz == 0:
        return cooc
    total = float(max(total_perfumes, 1))
    expected = (frequencies[coo.row] * frequencies[coo.col]) / total
    values = np.log((coo.data + 1e-9) / np.maximum(expected, 1e-9))
    values = np.maximum(values, 0.0)
    keep = values > 0
    return sp.csr_matrix((values[keep].astype(np.float32), (coo.row[keep], coo.col[keep])), shape=cooc.shape)


def _reduce_note_matrix(ppmi: sp.csr_matrix, dim: int, seed: int) -> np.ndarray:
    if ppmi.shape[0] == 0:
        return np.empty((0, dim), dtype=np.float32)
    if ppmi.nnz == 0 or ppmi.shape[1] <= 2:
        rng = np.random.default_rng(seed)
        return l2_normalize(rng.normal(size=(ppmi.shape[0], dim)).astype(np.float32))
    n_components = min(dim, max(1, min(ppmi.shape[0] - 1, ppmi.shape[1] - 1)))
    dense = TruncatedSVD(n_components=n_components, random_state=seed).fit_transform(ppmi).astype(np.float32)
    if dense.shape[1] < dim:
        dense = np.pad(dense, ((0, 0), (0, dim - dense.shape[1])), mode="constant")
    return l2_normalize(dense[:, :dim])


def _top_cooccurring_notes(cooc: sp.csr_matrix, notes: list[str], frequencies: np.ndarray) -> pd.DataFrame:
    coo = sp.triu(cooc, k=1).tocoo()
    rows = []
    for left, right, count in zip(coo.row, coo.col, coo.data, strict=False):
        rows.append(
            {
                "note_a": notes[int(left)],
                "note_b": notes[int(right)],
                "cooccurrence_count": float(count),
                "note_a_frequency": int(frequencies[int(left)]),
                "note_b_frequency": int(frequencies[int(right)]),
            }
        )
    return pd.DataFrame(rows).sort_values("cooccurrence_count", ascending=False).head(500).reset_index(drop=True) if rows else pd.DataFrame()


def _low_coexistence_pairs(cooc: sp.csr_matrix, notes: list[str], frequencies: np.ndarray, total_perfumes: int, config: dict[str, Any]) -> pd.DataFrame:
    top_n = min(int(config.get("note_relationships", {}).get("negative_pair_top_notes", 350)), len(notes))
    top_indices = np.argsort(frequencies)[::-1][:top_n]
    cooc_csr = cooc.tocsr()
    rows = []
    for offset, left in enumerate(top_indices):
        for right in top_indices[offset + 1 :]:
            expected = float(frequencies[left] * frequencies[right] / max(total_perfumes, 1))
            observed = float(cooc_csr[int(left), int(right)])
            if expected >= 10.0 and observed <= max(1.0, expected * 0.08):
                rows.append(
                    {
                        "note_a": notes[int(left)],
                        "note_b": notes[int(right)],
                        "observed_cooccurrence": observed,
                        "expected_if_independent": expected,
                        "observed_expected_ratio": observed / max(expected, 1e-9),
                    }
                )
    return pd.DataFrame(rows).sort_values(["observed_expected_ratio", "expected_if_independent"], ascending=[True, False]).head(300).reset_index(drop=True) if rows else pd.DataFrame()


def _note_substitutes(cooc: sp.csr_matrix, notes: list[str], embeddings: np.ndarray, config: dict[str, Any]) -> pd.DataFrame:
    top_k = int(config.get("note_relationships", {}).get("substitute_top_k", 6))
    if embeddings.size == 0:
        return pd.DataFrame()
    scores = embeddings @ embeddings.T
    cooc_csr = cooc.tocsr()
    rows = []
    for idx, note in enumerate(notes):
        order = np.argsort(scores[idx])[::-1]
        added = 0
        for target in order:
            if int(target) == idx:
                continue
            if float(cooc_csr[idx, int(target)]) > 2:
                continue
            rows.append(
                {
                    "note": note,
                    "candidate_substitute": notes[int(target)],
                    "context_cosine": float(scores[idx, int(target)]),
                    "direct_cooccurrence": float(cooc_csr[idx, int(target)]),
                }
            )
            added += 1
            if added >= top_k:
                break
    return pd.DataFrame(rows).sort_values("context_cosine", ascending=False).head(600).reset_index(drop=True)


def _note_graph_from_cooccurrence(cooc: sp.csr_matrix, notes: list[str]) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(len(notes)))
    if cooc.nnz == 0:
        return graph
    coo = sp.triu(cooc, k=1).tocoo()
    values = np.asarray(coo.data, dtype=float)
    threshold = float(np.quantile(values, 0.75)) if len(values) else 1.0
    for left, right, count in zip(coo.row, coo.col, coo.data, strict=False):
        if count >= threshold and count > 0:
            graph.add_edge(int(left), int(right), weight=float(count))
    return graph


def _note_ontology(graph: nx.Graph, cooc: sp.csr_matrix, notes: list[str], frequencies: np.ndarray) -> tuple[list[dict[str, object]], dict[str, object]]:
    try:
        communities = nx.algorithms.community.louvain_communities(graph, weight="weight", seed=42)
    except Exception:  # pragma: no cover
        communities = list(nx.algorithms.community.greedy_modularity_communities(graph, weight="weight"))
    rows = []
    payload = {"root": "note_cooccurrence_ontology", "communities": []}
    for community_id, nodes in enumerate(sorted(communities, key=lambda values: (-len(values), min(values) if values else 0))):
        ordered = sorted((int(node) for node in nodes), key=lambda node: frequencies[node], reverse=True)
        top_terms = [notes[node] for node in ordered[:10]]
        label = _suggest_family_label(top_terms)
        payload["communities"].append(
            {
                "community_id": int(community_id),
                "suggested_family": label,
                "top_terms": top_terms,
                "notes": [notes[node] for node in ordered],
            }
        )
        for node in ordered:
            rows.append(
                {
                    "community_id": int(community_id),
                    "suggested_family": label,
                    "note": notes[node],
                    "frequency": int(frequencies[node]),
                    "community_rank": int(ordered.index(node) + 1),
                }
            )
    return rows, payload


def _note_community_summary(ontology: pd.DataFrame) -> pd.DataFrame:
    if ontology.empty:
        return pd.DataFrame()
    rows = []
    for community_id, group in ontology.groupby("community_id"):
        group = group.sort_values("community_rank")
        rows.append(
            {
                "community_id": int(community_id),
                "suggested_family": str(group["suggested_family"].iloc[0]),
                "size": int(len(group)),
                "top_notes": ", ".join(group["note"].head(12).astype(str).tolist()),
            }
        )
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)


def _retrieval_explanation_row(
    df: pd.DataFrame,
    source: int,
    target: int,
    rank: int,
    score: float,
    graph: nx.Graph,
    relation_lookup: dict[tuple[int, int], str],
    cluster_assignments: dict[int, int],
    family_by_perfume: dict[int, str],
) -> dict[str, object]:
    source_row = df.iloc[source]
    target_row = df.iloc[target]
    shared_notes = sorted(_note_set(source_row) & _note_set(target_row))
    shared_accords = sorted(set(source_row.get("accords", []) or []) & set(target_row.get("accords", []) or []))
    try:
        distance: int | str = int(nx.shortest_path_length(graph, source=source, target=target))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        distance = "unconnected"
    source_cluster = int(cluster_assignments.get(source, -1))
    target_cluster = int(cluster_assignments.get(target, -1))
    return {
        "source_idx": int(source),
        "target_idx": int(target),
        "source_id": str(source_row.get("perfume_id", "")),
        "target_id": str(target_row.get("perfume_id", "")),
        "source": _label(source_row),
        "target": _label(target_row),
        "rank": int(rank),
        "cosine_similarity": float(score),
        "shared_notes": ", ".join(shared_notes),
        "shared_note_count": int(len(shared_notes)),
        "shared_accords": ", ".join(shared_accords),
        "shared_accord_count": int(len(shared_accords)),
        "graph_distance": distance,
        "relation_split_or_direct_link": relation_lookup.get((source, target), ""),
        "same_louvain_community": bool(source_cluster >= 0 and source_cluster == target_cluster),
        "source_community": source_cluster,
        "target_community": target_cluster,
        "source_family": family_by_perfume.get(source, ""),
        "target_family": family_by_perfume.get(target, ""),
        "explanation": _neighbor_explanation(shared_notes, shared_accords, distance, source_cluster == target_cluster, family_by_perfume.get(target, "")),
    }


def _write_visualizations(
    signal_evidence: pd.DataFrame,
    availability: pd.DataFrame,
    cluster_result: dict[str, Any],
    note_result: dict[str, Any],
    figures_dir: Path,
) -> None:
    try:
        import os

        mpl_config_dir = figures_dir / ".matplotlib"
        mpl_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        LOGGER.warning("Skipping visualizations: %s", exc)
        return
    if not signal_evidence.empty and "ndcg_at_10" in signal_evidence.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        top = signal_evidence.head(15).iloc[::-1]
        ax.barh(top["signal"], top["ndcg_at_10"], color="#357266")
        ax.set_xlabel("NDCG@10 on held-out reminds_me edges")
        ax.set_title("Signal quality ranking")
        fig.tight_layout()
        fig.savefig(figures_dir / "signal_quality_ndcg10.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    top_availability = availability.sort_values("coverage_fraction", ascending=True)
    ax.barh(top_availability["signal"], top_availability["coverage_fraction"], color="#7a6f9b")
    ax.set_xlabel("Perfume coverage fraction")
    ax.set_title("Available local signals")
    fig.tight_layout()
    fig.savefig(figures_dir / "signal_availability.png", dpi=180)
    plt.close(fig)

    projection = cluster_result.get("projection", pd.DataFrame())
    if not projection.empty:
        fig, ax = plt.subplots(figsize=(7, 6))
        scatter = ax.scatter(projection["x"], projection["y"], c=projection["cluster_id"], s=8, cmap="tab20", alpha=0.75)
        ax.set_title("Perfume embedding projection colored by Louvain community")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(scatter, ax=ax, fraction=0.035, pad=0.02)
        fig.tight_layout()
        fig.savefig(figures_dir / "perfume_clusters_projection.png", dpi=180)
        plt.close(fig)

    community_summary = note_result.get("community_summary", pd.DataFrame())
    if not community_summary.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        top = community_summary.head(15).iloc[::-1]
        ax.barh(top["suggested_family"] + " #" + top["community_id"].astype(str), top["size"], color="#c06c4f")
        ax.set_xlabel("Notes in community")
        ax.set_title("Detected note ontology communities")
        fig.tight_layout()
        fig.savefig(figures_dir / "note_ontology_communities.png", dpi=180)
        plt.close(fig)


def _normalize_sparse(matrix: sp.spmatrix) -> sp.csr_matrix:
    if matrix.shape[1] == 0:
        return matrix.tocsr().astype(np.float32)
    return normalize(matrix.tocsr().astype(np.float32), norm="l2", copy=False)


def _layer_matrix(df: pd.DataFrame, column: str) -> sp.csr_matrix:
    rows = [{normalize_note(note): 1.0 for note in (row.get(column, []) or []) if normalize_note(note)} for _, row in df.iterrows()]
    return DictVectorizer(sparse=True).fit_transform(rows).astype(np.float32)


def _one_hot_column(df: pd.DataFrame, column: str) -> sp.csr_matrix:
    rows = []
    for value in df.get(column, pd.Series("", index=df.index)).fillna("").astype(str):
        token = _safe_token(value)
        rows.append({token: 1.0} if token else {})
    return DictVectorizer(sparse=True).fit_transform(rows).astype(np.float32)


def _description_text_matrix(df: pd.DataFrame, max_features: int) -> sp.csr_matrix:
    documents = []
    for _, row in df.iterrows():
        parts = []
        for column in ("description", "Description", "review", "reviews"):
            value = row.get(column)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
        documents.append(" ".join(parts))
    if not documents or all(not document for document in documents):
        return sp.csr_matrix((len(df), 0), dtype=np.float32)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        max_features=max(1, int(max_features)),
        min_df=1,
        ngram_range=(1, 2),
        sublinear_tf=True,
        norm="l2",
    )
    return vectorizer.fit_transform(documents).astype(np.float32)


def _note_set(row: pd.Series) -> set[str]:
    notes: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        notes.update(normalize_note(note) for note in (row.get(column, []) or []) if normalize_note(note))
    return notes


def _top_terms(df: pd.DataFrame, columns: list[str], n: int) -> list[str]:
    counts: Counter[str] = Counter()
    for _, row in df.iterrows():
        for column in columns:
            counts.update(normalize_note(value) for value in (row.get(column, []) or []) if normalize_note(value))
    return [term for term, _ in counts.most_common(n)]


def _suggest_family_label(terms: list[str]) -> str:
    text = " ".join(terms).lower()
    families = {
        "citrus": ["bergamot", "lemon", "orange", "grapefruit", "mandarin", "citrus", "yuzu", "lime"],
        "woody": ["cedar", "sandalwood", "vetiver", "wood", "oud", "agarwood", "pine"],
        "musks": ["musk", "musky", "white musk"],
        "floral": ["rose", "jasmine", "orange blossom", "tuberose", "iris", "violet", "lily", "floral"],
        "resin_amber": ["amber", "benzoin", "labdanum", "myrrh", "frankincense", "resin", "opoponax"],
        "spice": ["pepper", "cinnamon", "clove", "cardamom", "saffron", "nutmeg", "spicy"],
        "fruit": ["apple", "peach", "pear", "berry", "plum", "cherry", "fruit", "fruity"],
        "gourmand": ["vanilla", "tonka", "caramel", "chocolate", "coffee", "cacao", "honey", "sugar", "gourmand"],
        "green_aromatic": ["lavender", "aromatic", "green", "herbal", "mint", "basil", "sage", "rosemary"],
        "aquatic_clean": ["aquatic", "marine", "water", "ozonic", "fresh", "clean", "aldehyde"],
        "tobacco_leather": ["tobacco", "leather", "suede", "smoke", "birch tar"],
    }
    scores = {
        family: sum(1 for keyword in keywords if keyword in text)
        for family, keywords in families.items()
    }
    best, score = max(scores.items(), key=lambda item: item[1])
    return best if score > 0 else "mixed_or_sparse"


def _famous_source_indices(df: pd.DataFrame, count: int) -> list[int]:
    popularity = pd.to_numeric(df.get("rating_count", pd.Series(0, index=df.index)), errors="coerce").fillna(0)
    candidates = pd.DataFrame({"idx": np.arange(len(df)), "popularity": popularity})
    if {"top_notes", "heart_notes", "base_notes"}.issubset(df.columns):
        has_notes = df.apply(lambda row: bool(_note_set(row)), axis=1).to_numpy()
        candidates = candidates.loc[has_notes]
    return candidates.sort_values(["popularity", "idx"], ascending=[False, True]).head(count)["idx"].astype(int).tolist()


def _cluster_assignment_frame(df: pd.DataFrame, assignments: dict[int, int], method: str) -> pd.DataFrame:
    rows = []
    for idx, cluster_id in sorted(assignments.items()):
        row = df.iloc[int(idx)]
        rows.append(
            {
                "method": method,
                "perfume_idx": int(idx),
                "perfume_id": str(row.get("perfume_id", "")),
                "perfume_name": str(row.get("perfume_name", "")),
                "brand": str(row.get("brand", "")),
                "cluster_id": int(cluster_id),
            }
        )
    return pd.DataFrame(rows)


def _relation_lookup(split_edges: pd.DataFrame) -> dict[tuple[int, int], str]:
    if split_edges.empty:
        return {}
    lookup = {}
    for row in split_edges.itertuples(index=False):
        lookup[(int(row.source_idx), int(row.target_idx))] = f"direct_reminds_me:{getattr(row, 'split', '')}"
    return lookup


def _neighbor_explanation(shared_notes: list[str], shared_accords: list[str], distance: int | str, same_cluster: bool, family: str) -> str:
    parts = []
    if shared_notes:
        parts.append("shared notes: " + ", ".join(shared_notes[:5]))
    if shared_accords:
        parts.append("shared accords: " + ", ".join(shared_accords[:4]))
    if same_cluster:
        parts.append("same confidence-graph community")
    if distance != "unconnected":
        parts.append(f"graph distance {distance}")
    if family:
        parts.append(f"target family {family}")
    return "; ".join(parts) if parts else "retrieved by dense signal similarity without obvious shared structured terms"


def _has_any_column_text(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    for column in columns:
        if column in df.columns:
            mask = mask | df[column].fillna("").astype(str).str.strip().ne("")
    return mask


def _text_coverage(df: pd.DataFrame) -> int:
    return int(_has_any_column_text(df, ["description", "Description", "review", "reviews", "main_accords"]).sum())


def _source_group(name: str) -> str:
    if "graph" in name:
        return "graph"
    if "note" in name:
        return "notes"
    if "accord" in name:
        return "accords"
    if "text" in name:
        return "text"
    if name in {"brand", "gender", "metadata", "rating_value", "rating_count_popularity"}:
        return "metadata"
    if name == "full_hybrid_signal":
        return "combined"
    return "other"


def _best_single_signal(signal_evidence: pd.DataFrame) -> str:
    if signal_evidence.empty:
        return "TODO unavailable"
    singles = signal_evidence.loc[
        ~signal_evidence["signal"].astype(str).str.contains("plus|full_hybrid|structured_document", regex=True)
    ].copy()
    if singles.empty:
        singles = signal_evidence
    return str(singles.iloc[0]["signal"])


def _row_for_signal(signal_evidence: pd.DataFrame, signal: str) -> dict[str, object]:
    if signal_evidence.empty or signal not in set(signal_evidence["signal"]):
        return {}
    return dict(signal_evidence.loc[signal_evidence["signal"].eq(signal)].iloc[0])


def _single_signal_answer(best_single: str, notes_row: dict[str, object], accords_row: dict[str, object], text_row: dict[str, object], graph_row: dict[str, object]) -> str:
    def value(row: dict[str, object], metric: str = "ndcg_at_10") -> str:
        raw = row.get(metric)
        return "NA" if raw is None or raw == "" else f"{float(raw):.4f}"

    selected = f"notes (`{best_single}` variant)" if "note" in best_single else f"`{best_single}`"
    return (
        f"If only one signal family can be kept among notes, accords, text, and graph, the current local evidence selects {selected}. "
        f"NDCG@10 evidence: notes={value(notes_row)}, accords={value(accords_row)}, text={value(text_row)}, graph={value(graph_row)}. "
        "This is a proxy-perception result tied to the available `reminds_me` graph, not an external sensory-panel conclusion."
    )


def _report_columns(signal_evidence: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "rank",
        "signal",
        "source_group",
        "recall_at_10",
        "precision_at_10",
        "map_at_10",
        "ndcg_at_10",
        "mrr",
        "median_rank",
        "pair_auc",
        "pair_average_precision",
        "evidence_score",
    ]
    return signal_evidence[[column for column in columns if column in signal_evidence.columns]]


def _frame_as_markdown(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "_No rows available._"
    display = frame.copy()
    columns = [str(column) for column in display.columns]
    rows = []
    for _, row in display.iterrows():
        rows.append([_markdown_cell(row[column]) for column in display.columns])
    header = "| " + " | ".join(_markdown_cell(column) for column in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(values) + " |" for values in rows]
    return "\n".join([header, divider, *body])


def _markdown_cell(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        text = ""
    elif isinstance(value, float):
        text = f"{value:.4f}" if abs(value) < 1000 else f"{value:.1f}"
    else:
        text = str(value)
    text = text.replace("\n", " ").replace("|", "\\|")
    return text[:240]


def _label(row: pd.Series) -> str:
    brand = str(row.get("brand", "") or "").strip()
    name = str(row.get("perfume_name", "") or "").strip()
    return f"{brand} - {name}".strip(" -")


def _safe_token(value: object) -> str:
    text = normalize_note(value)
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _edge_columns() -> list[str]:
    return [
        "source_idx",
        "target_idx",
        "source_perfume_id",
        "target_perfume_id",
        "source_name",
        "source_brand",
        "target_name",
        "target_brand",
        "confidence_score",
        "max_similarity_score",
        "evidence_source",
        "evidence_count",
        "evidence_detail",
    ]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    output = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(output.get(key), dict):
            output[key] = _deep_merge(output[key], value)
        else:
            output[key] = value
    return output

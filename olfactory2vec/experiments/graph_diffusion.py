"""Transfer a content query through a graph fitted only on training relations."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

import numpy as np
import pandas as pd
from scipy import sparse


def unit_scale(values):
    values = np.maximum(np.asarray(values, dtype=np.float64), 0)
    return values / max(float(values.max()), 1e-12)


@dataclass
class TrainingGraph:
    positive: sparse.csr_matrix
    negative: sparse.csr_matrix
    endpoint_indices: np.ndarray
    positive_degree: np.ndarray
    perfume_ids: np.ndarray
    identities: np.ndarray
    provenance: dict
    _transitions: dict = field(default_factory=dict)

    @classmethod
    def from_relations(cls, catalog: pd.DataFrame, relations: pd.DataFrame):
        if "split" in relations and not relations["split"].eq("train").all():
            raise ValueError("Graph fitting accepts training relations only")
        ids = catalog.perfume_id.astype(str).to_numpy()
        lookup = {value: index for index, value in enumerate(ids)}
        identities = catalog.identity_group_id.astype(str).to_numpy()
        matrices = []
        endpoint_indices = set()
        counts = {}
        selected = relations.loc[
            relations.label_class.isin(["positive", "negative"])
        ].copy()
        for label in ("positive", "negative"):
            frame = selected.loc[selected.label_class.eq(label)]
            rows, cols, weights = [], [], []
            for relation in frame.to_dict("records"):
                source, target = (
                    lookup[str(relation["source_id"])],
                    lookup[str(relation["target_id"])],
                )
                if identities[source] == identities[target]:
                    continue
                weight = float(relation.get("edge_weight", 1.0))
                if not np.isfinite(weight) or weight < 0:
                    raise ValueError(
                        "Graph relation weights must be finite and nonnegative"
                    )
                if weight == 0:
                    continue
                rows.extend((source, target))
                cols.extend((target, source))
                weights.extend((weight, weight))
                endpoint_indices.update((source, target))
            matrices.append(
                sparse.csr_matrix((weights, (rows, cols)), shape=(len(ids), len(ids)))
            )
            counts[label] = len(weights) // 2
        positive, negative = matrices
        degree = np.asarray(positive.sum(axis=1)).ravel()
        endpoints = np.asarray(
            sorted(endpoint_indices, key=lambda index: ids[index]), dtype=np.int64
        )
        columns = [
            column
            for column in (
                "source_id",
                "target_id",
                "label_class",
                "edge_weight",
                "canonical_row_id",
            )
            if column in selected
        ]
        provenance = {
            "relations_sha256": hashlib.sha256(
                selected[columns].to_csv(index=False).encode()
            ).hexdigest(),
            "relation_counts": counts,
            "training_endpoint_ids": ids[endpoints].tolist(),
            "training_endpoint_count": len(endpoints),
            "directed_positive_edges": int(positive.nnz),
            "directed_negative_edges": int(negative.nnz),
            "edge_weight_field": "edge_weight",
            "symmetrized": True,
        }
        return cls(positive, negative, endpoints, degree, ids, identities, provenance)

    def assert_unseen_queries(self, query_ids):
        lookup = {value: index for index, value in enumerate(self.perfume_ids)}
        held_out = {self.identities[lookup[str(query)]] for query in query_ids}
        overlap = held_out.intersection(self.identities[self.endpoint_indices])
        if overlap:
            raise ValueError(
                f"Held-out query identities occur in the training graph: {len(overlap)}"
            )

    def transitions(self, degree_power: float):
        key = float(degree_power)
        if key not in self._transitions:
            target_correction = np.maximum(self.positive_degree, 1.0) ** (-key)
            result = []
            for adjacency in (self.positive, self.negative):
                row_mass = np.asarray(adjacency.sum(axis=1)).ravel()
                transition = adjacency.multiply(
                    1 / np.maximum(row_mass, 1e-12)[:, None]
                )
                result.append(transition.multiply(target_correction).tocsr())
            self._transitions[key] = tuple(result)
        return self._transitions[key]


@dataclass
class GraphDiffusion:
    base_model: object
    graph: TrainingGraph
    config: dict

    def components(self, source_idx: int, base_values=None):
        base = unit_scale(
            self.base_model.score(source_idx) if base_values is None else base_values
        )
        eligible = self.graph.endpoint_indices
        eligible = eligible[
            self.graph.identities[eligible] != self.graph.identities[source_idx]
        ]
        k = min(int(self.config["seed_count"]), len(eligible))
        # Endpoints already follow perfume ID, so a stable sort resolves ties.
        seeds = eligible[np.argsort(-base[eligible], kind="stable")[:k]]
        seed_values = base[seeds]
        mass = float(seed_values.sum())
        if mass <= 0:
            zeros = np.zeros_like(base)
            return base, zeros, zeros
        seed_values = seed_values / mass
        positive, negative = self.graph.transitions(float(self.config["degree_power"]))
        pos = np.asarray(positive[seeds].T @ seed_values).ravel()
        neg = np.asarray(negative[seeds].T @ seed_values).ravel()
        return base, unit_scale(pos), unit_scale(neg)

    def score(self, source_idx: int):
        base, positive, negative = self.components(source_idx)
        return mix_diffusion(base, positive, negative, self.config)


def mix_diffusion(base, positive, negative, config):
    mix = float(config["mix"])
    penalty = float(config["negative_penalty"])
    return (1 - mix) * base + mix * (positive - penalty * negative)


def predefined_diffusion_grid():
    return [
        dict(
            base=base,
            seed_count=k,
            degree_power=degree,
            mix=mix,
            negative_penalty=negative,
        )
        for base in ("content", "metadata")
        for k in (10, 30, 100)
        for degree in (0.0, 0.5, 1.0)
        for mix in (0.05, 0.15, 0.35)
        for negative in (0.0, 0.1)
    ]

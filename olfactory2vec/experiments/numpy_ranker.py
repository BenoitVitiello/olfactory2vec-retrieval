"""Read-only numerical trees for serving the frozen LambdaRank finalists.

The export contains the fitted thresholds and leaves. It neither fits another
model nor imports LightGBM, so neural and tree scores can share one process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits


@dataclass
class NumericalTree:
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    default_left: np.ndarray
    missing_type: np.ndarray

    @classmethod
    def from_dump(cls, tree: dict) -> "NumericalTree":
        rows = []

        def visit(node):
            index = len(rows)
            rows.append(None)
            if "leaf_value" in node:
                if "leaf_coeff" in node or "leaf_const" in node:
                    raise ValueError("Linear leaves are not supported")
                rows[index] = (-1, 0.0, -1, -1, node["leaf_value"], False, 0)
            else:
                if node["decision_type"] != "<=":
                    raise ValueError("Only numerical <= tree splits are supported")
                missing = {"None": 0, "NaN": 1, "Zero": 2}.get(node["missing_type"])
                if missing is None:
                    raise ValueError("Unknown tree missing-value rule")
                left, right = visit(node["left_child"]), visit(node["right_child"])
                rows[index] = (node["split_feature"], node["threshold"], left, right,
                               0.0, node["default_left"], missing)
            return index

        visit(tree)
        columns = list(zip(*rows))
        return cls(*(np.asarray(column, dtype=dtype) for column, dtype in zip(
            columns, (np.int32, np.float64, np.int32, np.int32, np.float64, bool, np.int8)
        )))

    def predict(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        result = np.empty(len(values), dtype=np.float64)
        pending = [(0, np.arange(len(values), dtype=np.int32))]
        while pending:
            node, rows = pending.pop()
            if not len(rows):
                continue
            feature = self.feature[node]
            if feature < 0:
                result[rows] = self.value[node]
                continue
            observed = values[rows, feature]
            missing = np.isnan(observed)
            # LightGBM treats NaN as zero unless this split learned a NaN rule.
            if self.missing_type[node] != 1:
                observed = np.where(missing, 0.0, observed)
                missing = np.zeros(len(rows), dtype=bool)
            if self.missing_type[node] == 2:
                missing = np.abs(observed) <= np.float64(np.float32(1e-35))
            go_left = observed <= self.threshold[node]
            go_left[missing] = self.default_left[node]
            pending.append((self.right[node], rows[~go_left]))
            pending.append((self.left[node], rows[go_left]))
        return result


@dataclass
class NumericalRanker:
    trees: list[NumericalTree]
    feature_names: list[str]

    @classmethod
    def from_dump(cls, payload: dict) -> "NumericalRanker":
        objective = str(payload.get("objective", "")).split()[0]
        if objective not in {"lambdarank", "rank_xendcg"}:
            raise ValueError("This serving export is restricted to ranking objectives")
        if payload.get("num_class", 1) != 1 or payload.get("num_tree_per_iteration", 1) != 1:
            raise ValueError("Only one-output ranking trees are supported")
        if payload.get("average_output", False):
            raise ValueError("Averaged tree output is not supported")
        if payload.get("pandas_categorical"):
            raise ValueError("Categorical features are not supported")
        return cls([NumericalTree.from_dump(tree["tree_structure"])
                    for tree in payload["tree_info"]], list(payload["feature_names"]))

    def predict(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.feature_names):
            raise ValueError("Tree input does not match the exported feature columns")
        result = np.zeros(len(values), dtype=np.float64)
        for tree in self.trees:
            # Keep the native predictor's tree order and float64 accumulation.
            result += tree.predict(values)
        return result


@dataclass
class PortablePairRanker:
    features: Any
    estimator: NumericalRanker
    config: dict
    training_summary: dict
    perfume_ids: list[str]
    source_model_sha256: str

    def predict_features(self, values: np.ndarray) -> np.ndarray:
        return self.estimator.predict(values)

    def score(self, source_idx: int) -> np.ndarray:
        with threadpool_limits(limits=2):
            values = self.features.for_source(source_idx, self.config["features"])
            return self.predict_features(values)

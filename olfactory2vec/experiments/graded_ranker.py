"""LambdaRank with gains matched to the weighted community-retrieval metric.

The existing pair sampler assigns sqrt(edge_weight) to positive rows. Squaring
that value recovers the gain; positive sample weights are then set to one so
that confidence is not counted a second time in the loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from olfactory2vec.experiments.pair_ranker import PairFeatures, sample_training_pairs


@dataclass(frozen=True)
class GradedTargets:
    labels: np.ndarray
    gains: np.ndarray
    sample_weights: np.ndarray
    groups: np.ndarray


def prepare_graded_targets(rows: pd.DataFrame) -> GradedTargets:
    """Encode gains as sorted integer grades, without changing row order."""
    required = {"source_idx", "target_idx", "label", "weight", "origin"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"Missing sampled pair columns: {sorted(missing)}")
    if "split" in rows and not rows["split"].eq("train").all():
        raise ValueError("Only split='train' rows may provide ranking relevance")
    if not rows.source_idx.is_monotonic_increasing:
        raise ValueError(
            "Pairs must be sorted by source_idx so ranking groups are contiguous"
        )
    if not rows.label.isin([0, 1]).all():
        raise ValueError("Expected binary labels from sample_training_pairs")
    positive = rows.label.eq(1).to_numpy()
    if not positive.any():
        raise ValueError("No positive fitting relation")
    if not rows.loc[positive, "origin"].eq("observed").all():
        raise ValueError("Unobserved pairs cannot define a positive relevance gain")
    weights = rows.weight.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Training pair weights must be finite and positive")
    positive_gains = weights[positive] ** 2
    gains = np.concatenate(([0.0], np.unique(positive_gains)))
    labels = np.zeros(len(rows), dtype=np.int32)
    labels[positive] = np.searchsorted(gains, positive_gains).astype(np.int32)
    weights[positive] = 1.0
    groups = rows.groupby("source_idx", sort=False).size().to_numpy(dtype=np.int32)
    if int(groups.sum()) != len(rows):
        raise ValueError("Ranking group sizes do not cover every sampled pair")
    return GradedTargets(labels, gains, weights, groups)


def check_gain_recovery(train: pd.DataFrame) -> None:
    """Refuse a source where the sampler's clipping would lose positive gains."""
    if "split" in train and not train["split"].eq("train").all():
        raise ValueError("Only split='train' relations may be fitted")
    if "edge_weight" not in train:
        raise ValueError("Graded relevance requires original edge_weight values")
    gains = pd.to_numeric(
        train.loc[train.label_class.eq("positive"), "edge_weight"], errors="coerce"
    )
    if (
        gains.empty
        or not np.isfinite(gains).all()
        or not gains.between(0.1, 10.0).all()
    ):
        raise ValueError(
            "Positive edge_weight must be in [0.1, 10] for exact unclipped gain recovery"
        )


@dataclass
class GradedPairRanker:
    features: PairFeatures
    estimator: Any
    config: dict
    label_gain: np.ndarray
    training_summary: dict

    def predict_features(self, values: np.ndarray) -> np.ndarray:
        # Giving the wrapper its recorded column names avoids sklearn warnings;
        # feature values and their order remain those of the binary baseline.
        frame = pd.DataFrame(values, columns=self.estimator.feature_name_)
        return np.asarray(self.estimator.predict(frame), dtype=np.float64)

    def score(self, source_idx: int) -> np.ndarray:
        with threadpool_limits(limits=2):
            values = self.features.for_source(source_idx, self.config["features"])
            return self.predict_features(values)


def fit_graded_ranker(
    features: PairFeatures,
    rows: pd.DataFrame,
    config: dict,
    training_features: np.ndarray | None = None,
) -> GradedPairRanker:
    """Fit one configuration without accepting a validation table or query set."""
    from lightgbm import LGBMRanker

    mode = config.get("features", "metadata")
    if mode not in {"metadata", "name"}:
        raise ValueError("This fixed experiment permits only metadata and name regimes")
    targets = prepare_graded_targets(rows)
    x = (
        training_features
        if training_features is not None
        else features.training_pairs(rows, mode)
    )
    if len(x) != len(rows):
        raise ValueError("Training features and graded labels are not row-aligned")
    names = features.feature_names[mode]
    if mode == "metadata" and any("name_" in name or "_name" in name for name in names):
        raise ValueError("The metadata regime must not contain name features")
    extra = {}
    if config.get("monotone", False):
        # Same increasing similarities as the separate binary-ranker extension.
        # Descriptor counts, availability, ratings and popularity remain free.
        positive_suffixes = (
            "_jaccard",
            "_cosine",
            "_coverage_source",
            "_coverage_target",
            "_shared_log",
            "_tfidf",
        )
        extra["monotone_constraints"] = [
            int(
                name.endswith(positive_suffixes)
                or name in ("same_brand", "same_gender")
            )
            for name in names
        ]
        extra["monotone_constraints_method"] = "advanced"
    estimator = LGBMRanker(
        objective="lambdarank",
        label_gain=targets.gains.tolist(),
        lambdarank_truncation_level=15,
        n_estimators=int(config.get("rounds", 250)),
        learning_rate=0.05,
        num_leaves=int(config.get("leaves", 15)),
        min_child_samples=int(config.get("min_leaf", 80)),
        reg_lambda=float(config.get("l2", 10)),
        colsample_bytree=0.9,
        n_jobs=2,
        random_state=int(config.get("seed", 42)),
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        **extra,
    )
    with threadpool_limits(limits=2):
        estimator.fit(
            x,
            targets.labels,
            sample_weight=targets.sample_weights,
            group=targets.groups,
        )
    summary = {
        "rows": len(rows),
        "positives": int(np.count_nonzero(targets.labels)),
        "observed_negatives": int(
            ((rows.origin == "observed") & (rows.label == 0)).sum()
        ),
        "unobserved_pairs": int((rows.origin == "unobserved").sum()),
        "queries": len(targets.groups),
        "features": int(x.shape[1]),
        "positive_gain_levels": len(targets.gains) - 1,
        "minimum_positive_gain": float(targets.gains[1]),
        "maximum_positive_gain": float(targets.gains[-1]),
        "positive_sample_weight": 1.0,
        "negative_and_unknown_weights": "unchanged from sampler",
        "gain_definition": "sampled positive weight squared = unclipped edge_weight",
        "feature_names": list(names),
        "monotone_constraints": extra.get("monotone_constraints"),
        "seed": int(config.get("seed", 42)),
    }
    return GradedPairRanker(features, estimator, dict(config), targets.gains, summary)


def build_graded_ranker(
    catalog: pd.DataFrame, train: pd.DataFrame, config: dict
) -> GradedPairRanker:
    check_gain_recovery(train)
    features = PairFeatures(catalog)
    rows = sample_training_pairs(features, train, config)
    return fit_graded_ranker(features, rows, config)

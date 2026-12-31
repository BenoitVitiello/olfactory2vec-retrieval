"""Learn retrieval scores from pairs of catalogue descriptions.

The target is the local community-similarity signal. Sampled catalogue pairs
have unknown relevance; they receive less weight than observed negatives.
No exported embedding or evaluation relation is used by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def _terms(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return {str(x).strip() for x in value if str(x).strip()}
    if value is None or pd.isna(value):
        return set()
    return {x.strip() for x in str(value).split(",") if x.strip()}


def _matrix(rows: list[set[str]]) -> sparse.csr_matrix:
    # DictVectorizer preserves multiword notes as a single feature.
    if not any(rows):
        return sparse.csr_matrix((len(rows), 1), dtype=np.float32)
    return DictVectorizer(dtype=np.float32).fit_transform(
        [{term: 1.0 for term in row} for row in rows]
    ).tocsr()


def _require_training_relations(frame: pd.DataFrame) -> None:
    if "split" in frame and not frame["split"].eq("train").all():
        raise ValueError("Only fitting relations with split='train' may enter the ranker")


class PairFeatures:
    """Reusable sparse metadata representations and vectorized pair features."""

    def __init__(self, catalog: pd.DataFrame):
        self.catalog = catalog.reset_index(drop=True)
        self.size = len(catalog)
        self.term_sets = {
            layer: [_terms(x) for x in catalog[column]]
            for layer, column in (("top", "top_notes"), ("heart", "heart_notes"), ("base", "base_notes"), ("accord", "accords"))
        }
        self.term_sets["notes"] = [set().union(*items) for items in zip(
            self.term_sets["top"], self.term_sets["heart"], self.term_sets["base"]
        )]
        self.term_sets["layered"] = [
            {f"{layer}:{term}" for layer in ("top", "heart", "base") for term in self.term_sets[layer][i]}
            for i in range(self.size)
        ]
        self.binary = {key: _matrix(rows) for key, rows in self.term_sets.items()}
        self.counts = {key: np.asarray(matrix.sum(axis=1)).ravel() for key, matrix in self.binary.items()}
        self.tfidf = {key: TfidfTransformer().fit_transform(matrix).astype(np.float32)
                      for key, matrix in self.binary.items()}
        self.idf_binary = {}
        self.idf_counts = {}
        for key, matrix in self.binary.items():
            idf = np.log((1 + self.size) / (1 + np.asarray((matrix > 0).sum(axis=0)).ravel())) + 1
            self.idf_binary[key] = matrix.multiply(np.sqrt(idf)).tocsr()
            self.idf_counts[key] = np.asarray(matrix.multiply(idf).sum(axis=1)).ravel()
        self.brands = catalog.get("brand_normalized", catalog["brand"]).fillna("").astype(str).str.casefold().to_numpy()
        self.genders = catalog["gender"].fillna("").astype(str).str.casefold().to_numpy()
        self.identities = catalog.get("identity_group_id", catalog["perfume_id"]).astype(str).to_numpy()
        self.names = catalog.get("perfume_name_normalized", catalog["perfume_name"]).fillna("").astype(str).str.casefold().str.replace("-", " ").to_numpy()
        self.name_sets = [set(name.split()) for name in self.names]
        self.name_binary = _matrix(self.name_sets)
        self.name_counts = np.asarray(self.name_binary.sum(axis=1)).ravel()
        # Character features can identify product families. They are a labelled
        # diagnostic branch, not evidence of olfactory understanding.
        if any(self.names):
            self.name_chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                            min_df=1 if self.size < 10 else 2,
                                            max_features=40000, dtype=np.float32).fit_transform(self.names)
        else:
            self.name_chars = sparse.csr_matrix((self.size, 1), dtype=np.float32)
        self.numeric = {}
        self.available = {}
        for column in ("year", "rating_value", "rating_count"):
            values = pd.to_numeric(catalog.get(column, pd.Series(np.nan, index=catalog.index)), errors="coerce").to_numpy(dtype=np.float32)
            self.available[column] = np.isfinite(values)
            if column == "rating_count":
                values = np.log1p(np.maximum(values, 0))
            self.numeric[column] = np.where(np.isfinite(values), values, 0)
        self.feature_names: dict[str, list[str]] = {}
        self.graph_values: np.ndarray | None = None
        self.graph_names: list[str] = []
        self.graph_raw: np.ndarray | None = None
        self.graph_relation_contribution: dict[tuple[int, int], np.ndarray] = {}

    @staticmethod
    def _degree_transform(raw: np.ndarray) -> np.ndarray:
        positive_degree, negative_degree, confidence_degree = raw.T
        return np.column_stack([
            np.log1p(positive_degree), np.log1p(negative_degree), np.log1p(positive_degree + negative_degree),
            np.log1p(confidence_degree), positive_degree / np.maximum(positive_degree + negative_degree, 1)
        ]).astype(np.float32)

    def fit_graph_degrees(self, train: pd.DataFrame):
        """Attach relation popularity computed exclusively from fitting labels."""
        _require_training_relations(train)
        frame = train.loc[train.label_class.isin(["positive", "negative"])].copy()
        frame["_left"] = np.minimum(frame.source_idx, frame.target_idx)
        frame["_right"] = np.maximum(frame.source_idx, frame.target_idx)
        # A reciprocal scrape is one neighbour, not a second independent link.
        if "edge_weight" in frame:
            frame = frame.sort_values("edge_weight", ascending=False, kind="stable")
        frame = frame.drop_duplicates(["_left", "_right"])
        source = frame.source_idx.to_numpy(dtype=np.int64)
        target = frame.target_idx.to_numpy(dtype=np.int64)
        positive = frame.label_class.eq("positive").to_numpy()
        confidence = np.asarray(pd.to_numeric(frame.get("edge_weight", pd.Series(1.0, index=frame.index)), errors="coerce").fillna(0), dtype=np.float64)
        positive_degree = np.bincount(np.concatenate([source[positive], target[positive]]), minlength=self.size)
        negative_degree = np.bincount(np.concatenate([source[~positive], target[~positive]]), minlength=self.size)
        confidence_degree = np.bincount(np.concatenate([source[positive], target[positive]]),
                                         weights=np.tile(confidence[positive], 2), minlength=self.size)
        self.graph_names = ["positive_degree", "negative_degree", "total_degree", "positive_confidence", "positive_fraction"]
        self.graph_raw = np.column_stack([positive_degree, negative_degree, confidence_degree]).astype(np.float64)
        self.graph_values = self._degree_transform(self.graph_raw)
        self.graph_relation_contribution = {}
        for left, right, label, weight in zip(source, target, positive, confidence):
            key = (min(int(left), int(right)), max(int(left), int(right)))
            self.graph_relation_contribution.setdefault(key, np.zeros(3))
            self.graph_relation_contribution[key] += [float(label), float(not label), float(weight) if label else 0]

    def training_pairs(self, rows: pd.DataFrame, mode: str) -> np.ndarray:
        """Use leave-one-relation-out degrees to avoid encoding a pair's label."""
        source, target = rows.source_idx.to_numpy(dtype=np.int64), rows.target_idx.to_numpy(dtype=np.int64)
        values = self.pairs(source, target, mode)
        if mode == "metadata_graph":
            raw = self.graph_raw[target].copy()
            for position, (left, right, origin) in enumerate(zip(source, target, rows.origin)):
                if origin == "observed":
                    key = (min(int(left), int(right)), max(int(left), int(right)))
                    raw[position] -= self.graph_relation_contribution.get(key, np.zeros(3))
            values[:, -5:] = self._degree_transform(np.maximum(raw, 0))
        return values

    @staticmethod
    def _dot(matrix, source: np.ndarray, target: np.ndarray, *, binary: bool = False) -> np.ndarray:
        # Integer intersections can use one sparse matrix-vector product.
        # Weighted products keep their original reduction order for exact
        # reproducibility of the already evaluated scores.
        if binary and len(source) and np.all(source == source[0]):
            return (matrix @ matrix[int(source[0])].T).toarray().ravel()[target]
        return np.asarray(matrix[source].multiply(matrix[target]).sum(axis=1)).ravel()

    def pairs(self, source: np.ndarray, target: np.ndarray, mode: str = "metadata") -> np.ndarray:
        source, target = np.asarray(source, dtype=np.int64), np.asarray(target, dtype=np.int64)
        if source.shape != target.shape:
            raise ValueError("Source and target indices must have the same shape")
        if mode not in ("notes", "metadata", "name", "metadata_graph"):
            raise ValueError(f"Unknown feature mode: {mode}")
        values, names = [], []

        def add(name: str, value):
            names.append(name)
            values.append(np.asarray(value, dtype=np.float32))

        for key in ("notes", "layered", "top", "heart", "base", "accord"):
            if key == "accord" and mode == "notes":
                continue
            shared = self._dot(self.binary[key], source, target, binary=True)
            left, right = self.counts[key][source], self.counts[key][target]
            add(f"{key}_jaccard", shared / np.maximum(left + right - shared, 1))
            add(f"{key}_cosine", shared / np.sqrt(np.maximum(left * right, 1)))
            add(f"{key}_coverage_source", shared / np.maximum(left, 1))
            add(f"{key}_coverage_target", shared / np.maximum(right, 1))
            add(f"{key}_shared_log", np.log1p(shared))
            add(f"{key}_source_count", np.log1p(left))
            add(f"{key}_target_count", np.log1p(right))
            add(f"{key}_tfidf", self._dot(self.tfidf[key], source, target))
            weighted_shared = self._dot(self.idf_binary[key], source, target)
            union = self.idf_counts[key][source] + self.idf_counts[key][target] - weighted_shared
            add(f"{key}_idf_jaccard", weighted_shared / np.maximum(union, 1))
            add(f"{key}_both_available", (left > 0) & (right > 0))

        if mode != "notes":
            brand_match = (self.brands[source] == self.brands[target]) & (self.brands[source] != "")
            gender_match = (self.genders[source] == self.genders[target]) & (self.genders[source] != "")
            add("same_brand", brand_match)
            add("same_gender", gender_match)
            add("target_unisex", self.genders[target] == "unisex")
            add("source_unisex", self.genders[source] == "unisex")
            add("gender_men_women", ((self.genders[source] == "men") & (self.genders[target] == "women")) |
                                      ((self.genders[source] == "women") & (self.genders[target] == "men")))
            for key in ("year", "rating_value", "rating_count"):
                left, right = self.numeric[key][source], self.numeric[key][target]
                both = self.available[key][source] & self.available[key][target]
                add(f"{key}_source", left)
                add(f"{key}_target", right)
                add(f"{key}_abs_difference", np.where(both, np.abs(left - right), 0))
                add(f"{key}_both_available", both)
            add("same_brand_note_jaccard", brand_match * values[0])
            add("same_gender_note_jaccard", gender_match * values[0])

        if mode == "name":
            shared = self._dot(self.name_binary, source, target, binary=True)
            left, right = self.name_counts[source], self.name_counts[target]
            add("name_token_jaccard", shared / np.maximum(left + right - shared, 1))
            add("name_token_containment", shared / np.maximum(np.minimum(left, right), 1))
            char_cosine = self._dot(self.name_chars, source, target)
            add("name_char_tfidf", char_cosine)
            add("same_brand_name_char", char_cosine * brand_match)
            add("name_char_note_jaccard", char_cosine * values[0])
        if mode == "metadata_graph":
            if self.graph_values is None:
                raise ValueError("Graph-degree features must be fitted on training relations first")
            for i, name in enumerate(self.graph_names):
                add(f"candidate_train_{name}", self.graph_values[target, i])
        self.feature_names[mode] = names
        return np.column_stack(values).astype(np.float32, copy=False)

    def for_source(self, source_idx: int, mode: str = "metadata") -> np.ndarray:
        return self.pairs(np.full(self.size, source_idx), np.arange(self.size), mode)

    def mining_scores(self, source_idx: int) -> np.ndarray:
        """A fixed descriptor score for finding difficult unjudged candidates."""
        intersection, union = np.zeros(self.size), np.zeros(self.size)
        for key, weight in (("top", 0.25), ("heart", 0.35), ("base", 0.40)):
            shared = (self.binary[key] @ self.binary[key][source_idx].T).toarray().ravel()
            intersection += weight * shared
            union += weight * (self.counts[key] + self.counts[key][source_idx] - shared)
        score = 0.5 * intersection / np.maximum(union, 1e-12)
        shared = (self.binary["accord"] @ self.binary["accord"][source_idx].T).toarray().ravel()
        score += 0.18 * shared / np.maximum(self.counts["accord"] + self.counts["accord"][source_idx] - shared, 1)
        score += 0.12 * ((self.brands == self.brands[source_idx]) & (self.brands != ""))
        score += 0.08 * ((self.genders == self.genders[source_idx]) & (self.genders != ""))
        year = self.numeric["year"]
        year_available = self.available["year"] & self.available["year"][source_idx]
        score += 0.07 * np.where(year_available, 1 - np.minimum(np.abs(year - year[source_idx]), 50) / 50, 0)
        rating = self.numeric["rating_value"]
        score += 0.05 * (rating - rating.min()) / max(float(np.ptp(rating)), 1e-6)
        return score


def sample_training_pairs(features: PairFeatures, train: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Observed labels plus deterministic, explicitly lower-weight unknown pairs."""
    _require_training_relations(train)
    rng = np.random.default_rng(int(config.get("seed", 42)))
    selected = train.loc[train.label_class.isin(["positive", "negative"])].copy()
    selected["label"] = (selected.label_class == "positive").astype(np.int32)
    # Duplicate scrape rows are not additional evidence.
    selected = selected.sort_values(["source_idx", "target_idx", "label"], kind="stable").drop_duplicates(["source_idx", "target_idx"])
    selected["origin"] = "observed"
    confidence = np.sqrt(np.clip(pd.to_numeric(selected.get("edge_weight", 1), errors="coerce"), 0.1, 10))
    selected["weight"] = confidence * np.where(selected.label == 1, 1.0, float(config.get("negative_weight", 0.5)))
    columns = ["source_idx", "target_idx", "label", "weight", "origin"]
    selected = selected[columns]
    if config.get("reverse", True):
        reverse = selected.rename(columns={"source_idx": "target_idx", "target_idx": "source_idx"})[columns]
        selected = pd.concat([selected, reverse], ignore_index=True).drop_duplicates(["source_idx", "target_idx"])

    known: dict[int, set[int]] = {}
    for row in selected.itertuples(index=False):
        known.setdefault(int(row.source_idx), set()).add(int(row.target_idx))
    groups = {brand: np.flatnonzero(features.brands == brand) for brand in set(features.brands) if brand}
    postings: dict[str, list[int]] = {}
    for i, terms in enumerate(features.term_sets["notes"]):
        for term in sorted(terms):
            postings.setdefault(term, []).append(i)
    anchors = sorted(set(selected.loc[selected.label.eq(1), "source_idx"].astype(int)))
    # Only identities that occur in fitting relations can receive synthetic
    # labels. This preserves the held-out-anchor contract of the caller.
    allowed = set(selected.source_idx.astype(int)) | set(selected.target_idx.astype(int))
    allowed_array = np.asarray(sorted(allowed), dtype=np.int64)
    unknown = []
    for anchor in anchors:
        blocked = known.get(anchor, set()) | {anchor}
        pool = list(rng.choice(allowed_array, size=int(config.get("random_per_anchor", 8)) * 2))
        hard = []
        terms = sorted(features.term_sets["notes"][anchor])
        for _ in range(int(config.get("hard_per_anchor", 8)) * 3):
            if terms:
                term = terms[int(rng.integers(len(terms)))]
                posting = postings[term]
                hard.append(posting[int(rng.integers(len(posting)))])
        if features.brands[anchor]:
            peers = groups[features.brands[anchor]]
            hard.extend(rng.choice(peers, size=min(8, len(peers)), replace=False).tolist())
        if config.get("hard_strategy") == "nearest":
            scores = features.mining_scores(anchor)
            eligible = allowed_array[(features.identities[allowed_array] != features.identities[anchor]) &
                                     ~np.isin(allowed_array, list(blocked))]
            pool_size = min(len(eligible), max(64, int(config.get("hard_per_anchor", 8)) * 4))
            if pool_size:
                top = eligible[np.argpartition(-scores[eligible], pool_size - 1)[:pool_size]]
                hard = rng.permutation(top).tolist()
            else:
                hard = []
        used = set(blocked)
        for candidates, limit in ((pool, int(config.get("random_per_anchor", 8))), (hard, int(config.get("hard_per_anchor", 8)))):
            if limit <= 0:
                continue
            count = 0
            for candidate in candidates:
                candidate = int(candidate)
                if candidate not in allowed or candidate in used or features.identities[candidate] == features.identities[anchor]:
                    continue
                used.add(candidate)
                unknown.append((anchor, candidate, 0, float(config.get("unknown_weight", 0.15)), "unobserved"))
                count += 1
                if count >= limit:
                    break
    rows = pd.concat([selected, pd.DataFrame(unknown, columns=columns)], ignore_index=True) if unknown else selected.copy()
    return rows.sort_values(["source_idx", "target_idx"], kind="stable").reset_index(drop=True)


@dataclass
class PairRanker:
    features: PairFeatures
    estimator: Any
    config: dict
    scaler: Any = None
    training_summary: dict | None = None

    def predict_features(self, values: np.ndarray) -> np.ndarray:
        if self.scaler is not None:
            values = self.scaler.transform(values)
        if self.config["family"] in ("lightgbm", "lambdarank"):
            # LightGBM records generated column names even when fitted on an
            # array. Supplying those names prevents a warning at every query;
            # the underlying numeric values and prediction remain identical.
            values = pd.DataFrame(values, columns=self.estimator.feature_name_)
        if self.config["family"] == "lambdarank":
            return self.estimator.predict(values)
        if hasattr(self.estimator, "decision_function"):
            return self.estimator.decision_function(values)
        return self.estimator.predict_proba(values)[:, 1]

    def score(self, source_idx: int) -> np.ndarray:
        values = self.features.for_source(source_idx, self.config.get("features", "metadata"))
        with threadpool_limits(limits=2):
            return np.asarray(self.predict_features(values), dtype=np.float64)


def fit_pair_ranker(features: PairFeatures, rows: pd.DataFrame, config: dict,
                    training_features: np.ndarray | None = None) -> PairRanker:
    """Fit one fixed configuration; validation data cannot enter this API."""
    mode = config.get("features", "metadata")
    x = training_features if training_features is not None else features.training_pairs(rows, mode)
    y, weights = rows.label.to_numpy(dtype=np.int32), rows.weight.to_numpy(dtype=np.float64)
    seed, family = int(config.get("seed", 42)), config["family"]
    scaler = None
    if family == "logistic":
        scaler = StandardScaler().fit(x)
        x = scaler.transform(x)
        estimator = LogisticRegression(C=float(config.get("C", 1)), max_iter=600, random_state=seed)
    elif family == "extra_trees":
        estimator = ExtraTreesClassifier(n_estimators=int(config.get("trees", 180)), min_samples_leaf=int(config.get("min_leaf", 12)),
                                         max_features=0.8, max_depth=20, n_jobs=2, random_state=seed)
    elif family == "hist_gradient":
        estimator = HistGradientBoostingClassifier(max_iter=int(config.get("rounds", 220)), learning_rate=0.06,
                                                   max_leaf_nodes=int(config.get("leaves", 15)), min_samples_leaf=int(config.get("min_leaf", 50)),
                                                   l2_regularization=float(config.get("l2", 10)), early_stopping=False, random_state=seed)
    elif family in ("lightgbm", "lambdarank"):
        from lightgbm import LGBMClassifier, LGBMRanker
        cls = LGBMRanker if family == "lambdarank" else LGBMClassifier
        extra = {}
        if config.get("monotone", False):
            # Similarity should not decrease the score when other descriptors
            # are held fixed. Counts, availability and popularity stay free.
            positive_suffixes = ("_jaccard", "_cosine", "_coverage_source", "_coverage_target", "_shared_log", "_tfidf")
            extra["monotone_constraints"] = [int(name.endswith(positive_suffixes) or name in ("same_brand", "same_gender"))
                                               for name in features.feature_names[mode]]
            extra["monotone_constraints_method"] = "advanced"
        estimator = cls(n_estimators=int(config.get("rounds", 250)), learning_rate=0.05,
                        num_leaves=int(config.get("leaves", 15)), min_child_samples=int(config.get("min_leaf", 80)),
                        reg_lambda=float(config.get("l2", 10)), colsample_bytree=0.9, n_jobs=2,
                        random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True,
                        **extra,
                        **({"objective": "lambdarank", "lambdarank_truncation_level": 15} if family == "lambdarank" else {}))
    else:
        raise ValueError(f"Unknown model family: {family}")
    with threadpool_limits(limits=2):
        kwargs = {"sample_weight": weights}
        if family == "lambdarank":
            kwargs["group"] = rows.groupby("source_idx", sort=False).size().to_numpy()
        estimator.fit(x, y, **kwargs)
    summary = {"rows": len(rows), "positives": int(y.sum()), "observed_negatives": int(((rows.origin == "observed") & (rows.label == 0)).sum()),
               "unobserved_pairs": int((rows.origin == "unobserved").sum()), "features": int(x.shape[1]),
               "unknown_weight": float(config.get("unknown_weight", 0.15)), "seed": seed}
    return PairRanker(features, estimator, dict(config), scaler, summary)


def build_pair_ranker(catalog: pd.DataFrame, train: pd.DataFrame, config: dict) -> PairRanker:
    features = PairFeatures(catalog)
    if config.get("features") == "metadata_graph":
        features.fit_graph_degrees(train)
    rows = sample_training_pairs(features, train, config)
    return fit_pair_ranker(features, rows, config)

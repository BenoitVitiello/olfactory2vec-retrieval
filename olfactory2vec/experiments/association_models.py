"""Learn a regularized map from descriptors to train-neighbor descriptors.

The map can score a perfume with no training edge. Only rows passed as `train`
contribute to the target profiles; catalog descriptors are known without labels.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from olfactory2vec.experiments.content_models import build_content_model


@dataclass
class AssociationModel:
    config: dict
    lexical: sparse.csr_matrix
    basis: np.ndarray
    predicted: np.ndarray
    components: np.ndarray
    coefficients: np.ndarray
    trained_source_ids: tuple

    def semantic_scores(self, indices):
        indices = np.asarray(indices, dtype=int)
        forward = self.predicted[indices] @ self.basis.T
        if self.config.get("symmetric", True):
            forward = (forward + self.basis[indices] @ self.predicted.T) / 2
        return forward

    def score(self, source_idx):
        lexical = (self.lexical @ self.lexical[source_idx].T).toarray().ravel()
        semantic = self.semantic_scores([source_idx])[0]
        mixture = self.config.get("mixture", 0.5)
        return (1 - mixture) * lexical + mixture * semantic


def descriptor_basis(catalog, dimension=192):
    model = build_content_model(
        catalog,
        {"family": "cosine", "layer_mix": 0.5, "accord_weight": 0.5, "idf_power": 0.75},
    )
    svd = TruncatedSVD(
        n_components=min(dimension, min(model.matrix.shape) - 1),
        n_iter=7,
        random_state=42,
    )
    basis = normalize(svd.fit_transform(model.matrix)).astype(np.float32)
    return model.matrix.astype(np.float32), basis, svd.components_.astype(np.float32)


def fit_association_model(catalog, train, config, *, features=None):
    lexical, basis, components = (
        features
        if features is not None
        else descriptor_basis(catalog, int(config.get("dimension", 192)))
    )
    n = len(catalog)
    positives = train.loc[train.label_class.eq("positive")]
    if positives.empty:
        raise ValueError("At least one positive training relation is required")

    def graph(rows):
        weights = (
            np.clip(rows.edge_weight.to_numpy(float), 1e-6, None)
            if "edge_weight" in rows
            else np.ones(len(rows))
        )
        matrix = sparse.coo_matrix(
            (weights, (rows.source_idx.to_numpy(int), rows.target_idx.to_numpy(int))),
            shape=(n, n),
        ).tocsr()
        # Use both directions, since a positive relation is treated as undirected.
        matrix = matrix.maximum(matrix.T)
        mass = np.asarray(matrix.sum(axis=1)).ravel()
        return sparse.diags(1 / np.maximum(mass, 1e-12)) @ matrix, mass > 0

    positive_graph, has_target = graph(positives)
    targets = np.asarray(positive_graph @ basis, dtype=np.float64)
    negative_weight = float(config.get("negative_weight", 0))
    if negative_weight:
        negative_graph, _ = graph(train.loc[train.label_class.eq("negative")])
        targets -= negative_weight * np.asarray(negative_graph @ basis)
    x = basis[has_target].astype(np.float64)
    y = targets[has_target]
    penalty = float(config.get("ridge", 10.0))
    if penalty <= 0:
        raise ValueError("ridge must be positive")
    coefficients = np.linalg.solve(
        x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y
    ).astype(np.float32)
    predicted = normalize(basis @ coefficients).astype(np.float32)
    return AssociationModel(
        dict(config),
        lexical,
        basis,
        predicted,
        components,
        coefficients,
        tuple(catalog.perfume_id[has_target].astype(str)),
    )

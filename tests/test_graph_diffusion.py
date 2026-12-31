"""Train-only graph provenance and cold-query diffusion checks."""

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.experiments.graph_diffusion import (
    GraphDiffusion,
    TrainingGraph,
    predefined_diffusion_grid,
)


class FixedContent:
    def score(self, source_idx):
        return np.asarray([1, 0.8, 0.4, 0.1, 0.0])


def make_graph():
    catalog = pd.DataFrame(
        {"perfume_id": list("qabcd"), "identity_group_id": list("qabcd")}
    )
    train = pd.DataFrame(
        {
            "source_id": ["a", "a"],
            "target_id": ["b", "c"],
            "label_class": ["positive", "negative"],
            "edge_weight": [2.0, 3.0],
        }
    )
    return TrainingGraph.from_relations(catalog, train)


def test_cold_query_has_no_edges_and_propagates_only_through_train_seeds():
    graph = make_graph()
    graph.assert_unseen_queries(["q", "d"])
    assert set(graph.provenance["training_endpoint_ids"]) == set("abc")
    assert graph.positive[0].nnz == graph.negative[0].nnz == 0
    config = dict(
        base="content", seed_count=1, degree_power=0.0, mix=0.35, negative_penalty=0.1
    )
    model = GraphDiffusion(FixedContent(), graph, config)
    base, pos, neg = model.components(0)
    assert pos[2] == 1 and np.count_nonzero(pos) == 1
    assert neg[3] == 1 and np.count_nonzero(neg) == 1
    assert model.score(0)[2] == pytest.approx(0.65 * 0.4 + 0.35)
    assert model.score(0)[3] == pytest.approx(0.65 * 0.1 - 0.035)
    assert model.score(0)[4] == 0


def test_heldout_endpoint_is_rejected_including_identity_aliases():
    graph = make_graph()
    with pytest.raises(ValueError, match="Held-out query"):
        graph.assert_unseen_queries(["a"])
    graph.identities[0] = graph.identities[1]
    with pytest.raises(ValueError, match="Held-out query"):
        graph.assert_unseen_queries(["q"])


def test_grid_is_fixed_and_all_configurations_have_finite_scores():
    grid = predefined_diffusion_grid()
    assert len(grid) == 108
    assert grid == predefined_diffusion_grid()
    graph = make_graph()
    for config in grid:
        assert np.isfinite(GraphDiffusion(FixedContent(), graph, config).score(0)).all()


def test_protocol_validation_relations_cannot_enter_graph_fitting():
    catalog = pd.DataFrame({"perfume_id": ["a", "b"], "identity_group_id": ["a", "b"]})
    relation = pd.DataFrame(
        {
            "source_id": ["a"],
            "target_id": ["b"],
            "label_class": ["positive"],
            "split": ["val"],
        }
    )
    with pytest.raises(ValueError, match="training relations only"):
        TrainingGraph.from_relations(catalog, relation)

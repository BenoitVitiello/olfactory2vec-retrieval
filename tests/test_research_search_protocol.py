import numpy as np
import pandas as pd
import pytest

from olfactory2vec.experiments.research_common import split_training_relations
from olfactory2vec.experiments.association_models import fit_association_model


def fixture_catalog():
    return pd.DataFrame(
        {
            "perfume_id": ["a", "a_alias", "b", "c", "d", "e"],
            "identity_group_id": ["A", "A", "B", "C", "D", "E"],
            "top_notes": [
                ["lemon"],
                ["lemon"],
                ["orange blossom"],
                ["rose"],
                ["iris"],
                ["mint"],
            ],
            "heart_notes": [[], [], ["jasmine"], ["jasmine"], [], []],
            "base_notes": [["musk"], ["musk"], ["wood"], ["wood"], ["musk"], []],
            "accords": [
                ["citrus"],
                ["citrus"],
                ["floral"],
                ["floral"],
                ["powdery"],
                ["green"],
            ],
        }
    )


def fixture_relations():
    catalog = fixture_catalog()
    rows = []
    for source, target, label in [
        (0, 2, "positive"),
        (2, 0, "positive"),
        (1, 3, "negative"),
        (3, 4, "positive"),
        (4, 3, "positive"),
        (5, 2, "positive"),
        (2, 5, "positive"),
        (4, 5, "negative"),
    ]:
        rows.append(
            dict(
                source_idx=source,
                target_idx=target,
                source_id=catalog.perfume_id[source],
                target_id=catalog.perfume_id[target],
                label_class=label,
                edge_weight=1.0,
                query_eligible=True,
            )
        )
    return pd.DataFrame(rows)


def test_inner_split_removes_all_alias_incidence_and_both_directions():
    catalog, relations = fixture_catalog(), fixture_relations()
    train, val, groups = split_training_relations(
        catalog, relations, seed=17, fraction=0.4
    )
    identity = catalog.set_index("perfume_id").identity_group_id
    assert not set(train.source_id.map(identity)) & set(groups)
    assert not set(train.target_id.map(identity)) & set(groups)
    assert set(val.source_id.map(identity)) <= set(groups)
    shuffled = relations.sample(frac=1, random_state=4)
    again = split_training_relations(catalog, shuffled, seed=17, fraction=0.4)
    assert groups == again[2]
    assert set(map(tuple, train[["source_id", "target_id"]].values)) == set(
        map(tuple, again[0][["source_id", "target_id"]].values)
    )


def test_association_map_uses_only_provided_train_sources():
    catalog, relations = fixture_catalog(), fixture_relations()
    relation = relations.iloc[[0]]
    model = fit_association_model(
        catalog, relation, dict(dimension=3, ridge=1.0, mixture=0.5)
    )
    assert set(model.trained_source_ids) == {"a", "b"}
    scores = model.score(5)  # This query has no fitted relation.
    assert scores.shape == (len(catalog),)
    assert np.isfinite(scores).all()


def test_association_requires_positive_training_evidence():
    with pytest.raises(ValueError, match="positive"):
        fit_association_model(
            fixture_catalog(),
            fixture_relations().query("label_class == 'negative'"),
            dict(dimension=3),
        )

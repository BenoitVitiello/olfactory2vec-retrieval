import numpy as np
import pandas as pd
import pytest
from olfactory2vec.serving.recommender import OlfactoryRecommender


class FixedModel:
    def score(self, index):
        return np.array([1.0, 0.99, 0.8, 0.8])


def example():
    catalog = pd.DataFrame(
        {
            "perfume_id": ["q", "q-alias", "b", "a"],
            "identity_group_id": ["Q", "Q", "B", "A"],
            "brand": ["Brand", "Brand", "Brand", "Other"],
            "top_notes": [
                ["orange blossom"],
                [],
                ["orange blossom"],
                ["orange blossom"],
            ],
            "accords": ["floral", "floral", "floral", "floral"],
        }
    )
    return OlfactoryRecommender(FixedModel(), catalog)


def test_selected_recommender_excludes_identity_aliases_and_ties_by_id():
    result = example().recommend("q", 10)
    assert result.perfume_id.tolist() == ["a", "b"]
    assert result.shared_top_notes.tolist() == ["orange blossom", "orange blossom"]
    assert result.shared_accords.tolist() == ["floral", "floral"]


def test_other_brands_filter_and_errors():
    model = example()
    assert model.recommend("q", different_brand=True).perfume_id.tolist() == ["a"]
    with pytest.raises(KeyError):
        model.recommend("missing")
    with pytest.raises(ValueError, match="positive"):
        model.recommend("q", 0)


def test_catalog_alignment_is_checked_when_model_carries_ids():
    fixed = FixedModel()
    fixed.perfume_ids = ["a", "b", "q-alias", "q"]
    with pytest.raises(ValueError, match="order differ"):
        OlfactoryRecommender(fixed, example().catalog)


def test_loading_rejects_modified_model_and_catalog(tmp_path):
    import pickle
    from olfactory2vec.evaluation.scientific_reset_provenance import (
        attach_manifest_hash,
        sha256_file,
        write_json_atomic,
    )

    model_path = tmp_path / "model.pkl"
    catalog_path = tmp_path / "catalog.csv"
    selection_path = tmp_path / "selection.json"
    model_path.write_bytes(pickle.dumps(FixedModel()))
    example().catalog.to_csv(catalog_path, index=False)
    payload = {
        "schema_version": "olfactory2vec_recommender_selection_v1",
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "catalog_path": str(catalog_path),
        "catalog_sha256": sha256_file(catalog_path),
    }
    write_json_atomic(selection_path, attach_manifest_hash(payload))
    assert len(OlfactoryRecommender.load(selection_path).ids) == 4
    original = model_path.read_bytes()
    model_path.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="model checksum"):
        OlfactoryRecommender.load(selection_path)
    model_path.write_bytes(original)
    catalog_path.write_text(catalog_path.read_text() + "\n")
    with pytest.raises(ValueError, match="catalog checksum"):
        OlfactoryRecommender.load(selection_path)

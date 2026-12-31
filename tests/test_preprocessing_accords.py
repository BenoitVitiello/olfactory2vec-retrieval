import numpy as np
import pandas as pd

from olfactory2vec.preprocessing import preprocess_perfumes


def test_exported_accords_survive_repeated_preprocessing():
    frame = pd.DataFrame(
        {"accords": ["white floral, fresh spicy", ["woody", "amber"], np.nan]}
    )
    once = preprocess_perfumes(frame)
    twice = preprocess_perfumes(once)
    assert once.accords.tolist() == [
        ["white floral", "fresh spicy"],
        ["woody", "amber"],
        [],
    ]
    pd.testing.assert_frame_equal(once, twice)


def test_raw_and_exported_accords_merge_without_duplicates():
    frame = pd.DataFrame(
        {
            "accords": ["woody, amber", None],
            "mainaccord1": ["woody", "floral"],
            "mainaccord2": ["citrus", None],
        }
    )
    assert preprocess_perfumes(frame).accords.tolist() == [
        ["woody", "amber", "citrus"],
        ["floral"],
    ]


def test_absent_accord_sources_stay_empty():
    assert preprocess_perfumes(
        pd.DataFrame({"perfume_name": ["fixture"]})
    ).accords.tolist() == [[]]

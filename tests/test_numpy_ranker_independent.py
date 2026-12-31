"""Independent edge-case audit of the frozen-tree serving conversion.

The native comparison constructs literal model text in an isolated process.
It does not fit a tree, load research labels, or open an evaluation split.
"""

from copy import deepcopy
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from olfactory2vec.experiments.numpy_ranker import NumericalRanker, NumericalTree


def stump(threshold=0.5, missing="None", default_left=False):
    return {
        "split_feature": 0,
        "threshold": threshold,
        "decision_type": "<=",
        "default_left": default_left,
        "missing_type": missing,
        "left_child": {"leaf_value": -3.5},
        "right_child": {"leaf_value": 8.75},
    }


def dump(trees, objective="lambdarank"):
    return {
        "objective": objective,
        "num_class": 1,
        "num_tree_per_iteration": 1,
        "feature_names": ["x"],
        "tree_info": [{"tree_structure": tree, "shrinkage": 0.05} for tree in trees],
    }


def test_exact_threshold_and_both_neighbours_follow_less_than_or_equal():
    threshold = 0.5
    values = np.array(
        [
            -np.inf,
            np.nextafter(threshold, -np.inf),
            threshold,
            np.nextafter(threshold, np.inf),
            np.inf,
        ],
        dtype=np.float64,
    )[:, None]
    np.testing.assert_array_equal(
        NumericalRanker.from_dump(dump([stump(threshold)])).predict(values),
        [-3.5, -3.5, -3.5, 8.75, 8.75],
    )


def test_float32_features_do_not_round_a_float64_threshold():
    # This threshold lies strictly between two adjacent float32 values.
    first = np.float32(0.1)
    second = np.nextafter(first, np.float32(np.inf))
    threshold = float(first) + (float(second) - float(first)) * 0.75
    values = np.array([[first], [second]], dtype=np.float32)
    ranker = NumericalRanker.from_dump(dump([stump(threshold)]))
    np.testing.assert_array_equal(ranker.predict(values), [-3.5, 8.75])
    np.testing.assert_array_equal(
        ranker.predict(values.astype(np.float64)), [-3.5, 8.75]
    )


def test_nan_without_missing_rule_is_compared_as_zero():
    values = np.array([[np.nan], [0.0], [-1.0], [1.0]])
    # default_left=True deliberately contradicts the zero comparison here.
    tree = NumericalTree.from_dump(stump(-0.5, missing="None", default_left=True))
    np.testing.assert_array_equal(tree.predict(values), [8.75, 8.75, -3.5, 8.75])


def test_nested_tree_routes_and_raw_ranking_leaf_sum():
    structure = stump(0.5)
    structure["left_child"] = stump(-0.5, missing="NaN", default_left=True)
    structure["right_child"] = {"leaf_value": 4.0}
    np.testing.assert_array_equal(
        NumericalTree.from_dump(structure).predict(
            np.array([[-1.0], [0.0], [1.0], [np.nan]])
        ),
        # Converting NaN to zero at the root does not overwrite the input;
        # the child applies its own NaN rule to the original missing value.
        [-3.5, 8.75, 4.0, -3.5],
    )
    # Leaf values already contain shrinkage. Also preserve sequential float64
    # accumulation: regrouping these three terms can change the result.
    ranker = NumericalRanker.from_dump(
        dump([{"leaf_value": 1e16}, {"leaf_value": -1e16}, {"leaf_value": 0.125}])
    )
    np.testing.assert_array_equal(ranker.predict(np.zeros((3, 1))), [0.125] * 3)
    np.testing.assert_array_equal(
        NumericalRanker.from_dump(dump([{"leaf_value": -3.5}])).predict(
            np.zeros((2, 1))
        ),
        [-3.5, -3.5],
    )


@pytest.mark.parametrize(
    "objective", ["binary sigmoid:1", "multiclass num_class:3", "regression"]
)
def test_classification_and_regression_are_rejected(objective):
    with pytest.raises(ValueError, match="ranking"):
        NumericalRanker.from_dump(dump([stump()], objective=objective))


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_class", 3),
        ("num_tree_per_iteration", 2),
        ("average_output", True),
        ("pandas_categorical", [[1, 2]]),
    ],
)
def test_unsupported_ensemble_layouts_fail_closed(field, value):
    payload = dump([stump()])
    payload[field] = value
    with pytest.raises(ValueError):
        NumericalRanker.from_dump(payload)


def test_categorical_and_linear_nodes_are_rejected():
    categorical = stump()
    categorical.update(decision_type="==", threshold="1||3")
    with pytest.raises(ValueError, match="numerical"):
        NumericalTree.from_dump(categorical)
    with pytest.raises(ValueError, match="Linear"):
        NumericalTree.from_dump(
            {"leaf_value": 0.0, "leaf_coeff": [1.0], "leaf_const": 0.0}
        )


def literal_native_model(threshold, missing_type, default_left):
    # LightGBM text-model bits: bit 1 = default-left; bits 2-3 = missing rule.
    decision_type = {"None": 0, "Zero": 4, "NaN": 8}[missing_type] + 2 * default_left
    tree = (
        "\n".join(
            [
                "Tree=0",
                "num_leaves=2",
                "num_cat=0",
                "split_feature=0",
                "split_gain=1",
                f"threshold={threshold}",
                f"decision_type={decision_type}",
                "left_child=-1",
                "right_child=-2",
                "leaf_value=-3.5 8.75",
                "leaf_weight=1 1",
                "leaf_count=1 1",
                "internal_value=0",
                "internal_weight=2",
                "internal_count=2",
                "is_linear=0",
                "shrinkage=0.05",
            ]
        )
        + "\n\n\n"
    )
    header = "\n".join(
        [
            "tree",
            "version=v4",
            "num_class=1",
            "num_tree_per_iteration=1",
            "label_index=0",
            "max_feature_idx=0",
            "objective=lambdarank",
            "feature_names=x",
            "feature_infos=[-10:10]",
            f"tree_sizes={len(tree.encode())}",
        ]
    )
    return header + "\n\n" + tree + "end of trees\n\n"


def test_native_missing_boundaries_in_isolated_process_without_fitting():
    if importlib.util.find_spec("lightgbm") is None:
        pytest.skip("Optional native LightGBM is unavailable for the export audit")
    boundary = float(np.float32(1e-35))
    values = np.array(
        [
            np.nan,
            -np.inf,
            -1.0,
            0.0,
            1.0,
            np.inf,
            -boundary,
            boundary,
            -np.nextafter(boundary, np.inf),
            np.nextafter(boundary, np.inf),
            -np.nextafter(boundary, 0.0),
            np.nextafter(boundary, 0.0),
            -1e-35,
            1e-35,
            -np.nextafter(1e-35, np.inf),
            np.nextafter(1e-35, np.inf),
        ]
    )[:, None]
    configurations = [
        (rule, default_left, threshold)
        for rule in ("None", "Zero", "NaN")
        for default_left in (False, True)
        for threshold in (-1.0, 1.0)
    ]
    request = {
        "values": values.tolist(),
        "models": [
            literal_native_model(threshold, rule, default_left)
            for rule, default_left, threshold in configurations
        ],
    }
    program = """
import json, sys
import lightgbm
import numpy as np
request = json.load(sys.stdin)
values = np.asarray(request['values'], dtype=np.float64)
results = []
for text in request['models']:
    booster = lightgbm.Booster(model_str=text)
    results.append({'dump': booster.dump_model(),
                    'scores': booster.predict(values, num_threads=2).tolist()})
json.dump(results, sys.stdout)
"""
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "MPLCONFIGDIR": "/tmp/olfactory2vec-matplotlib",
    }
    completed = subprocess.run(
        [sys.executable, "-c", program],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
        env=environment,
    )
    examples = json.loads(completed.stdout)
    for configuration, example in zip(configurations, examples):
        converted = NumericalRanker.from_dump(deepcopy(example["dump"]))
        np.testing.assert_array_equal(
            converted.predict(values), example["scores"], err_msg=str(configuration)
        )

#!/usr/bin/env python3
"""Compare the old missing-accord baseline with corrected local references."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from olfactory2vec.experiments.research_common import (
    load_research_data,
    evaluate_scores,
    save_evaluation,
    SEARCH_ROOT,
)
from olfactory2vec.evaluation.baselines import build_baseline_scorers
import pandas as pd


def main():
    data = load_research_data()
    rows = []
    for restored in (False, True):
        catalog = data.catalog.copy()
        if not restored:
            catalog["accords"] = [[] for _ in range(len(catalog))]
        scorers = build_baseline_scorers(catalog)
        names = (
            ("metadata_composite",)
            if not restored
            else (
                "metadata_composite",
                "layer_weighted_note_jaccard",
                "tfidf_layered_notes",
                "accord_jaccard",
                "popularity_rating",
                "random",
            )
        )
        for scorer in scorers:
            if scorer.name not in names:
                continue
            name = scorer.name + (
                "_restored" if restored else "_historical_missing_accords"
            )
            for split in ("inner", "validation"):
                result = evaluate_scores(
                    data, scorer.score_for_source, split=split, name=name
                )
                save_evaluation(
                    result,
                    SEARCH_ROOT / "baselines" / name / split,
                    metadata={
                        "accords_restored": restored,
                        "split": split,
                        "supervised": False,
                    },
                )
                rows.append({"name": name, "split": split, **result.metrics})
                print(
                    name,
                    split,
                    {
                        key: result.metrics[key]
                        for key in ("weighted_ndcg_at_10", "hit_at_10", "mrr")
                    },
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(SEARCH_ROOT / "baselines" / "summary.csv", index=False)


if __name__ == "__main__":
    main()

"""Query the locally selected research model by perfume ID or name."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from olfactory2vec.serving.recommender import OlfactoryRecommender
from olfactory2vec.research import search_perfumes, row_title


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection", type=Path, default=ROOT / "outputs/recommender/selection.json"
    )
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--perfume-id")
    query.add_argument("--query")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--different-brand", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Enregistrer les suggestions en CSV"
    )
    args = parser.parse_args()
    model = OlfactoryRecommender.load(args.selection)
    perfume_id = args.perfume_id
    if args.query:
        matches = search_perfumes(model.catalog, args.query, limit=10)
        if not matches:
            raise SystemExit("Aucun parfum trouvé pour cette recherche.")
        if len(matches) > 1:
            print(
                "Plusieurs fiches correspondent; première utilisée. Identifiants pour préciser :"
            )
            for index in matches:
                row = model.catalog.iloc[index]
                print(row.perfume_id, ":", row_title(row))
        perfume_id = model.catalog.iloc[matches[0]].perfume_id
    results = model.recommend(
        perfume_id, args.top_k, different_brand=args.different_brand
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False, encoding="utf-8-sig")
    print("Modèle :", model.information.get("name", "recherche locale"))
    print("Statut :", model.information.get("status", "développement"))
    print(results.to_string(index=False))
    print(
        "Notes communes issues des fiches. Le score ne mesure pas une probabilité de ressemblance sensorielle."
    )


if __name__ == "__main__":
    main()

"""Explorer les fiches fictives ou un export local, sans lancer l'interface web."""

from __future__ import annotations

import argparse
from difflib import get_close_matches
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.catalog import DEFAULT_EXPORT, SAMPLE_NOTICE, SAMPLE_QUERY, load_catalog
from olfactory2vec.research import (
    build_scored_neighbor_rows,
    join_terms,
    known_metadata_terms,
    note_overlap_query_scores,
    parse_query_terms,
    row_title,
    search_perfumes,
)
from olfactory2vec.scoring import ScoringContext, load_hybrid_weights


SCORER_LABELS = {
    "metadata_composite": "Notes et fiche du parfum",
    "note_overlap": "Notes déclarées seulement",
    "embedding_cosine": "Embeddings historiques — expérimental",
    "hybrid": "Mélange avec embeddings — expérimental",
}
EXPERIMENTAL_SCORERS = {"embedding_cosine", "hybrid"}
EXPERIMENTAL_NOTICE = (
    "Ce mode utilise les embeddings de l'export chargé. L'export historique du projet "
    "est exclu de la sélection v2 en raison d'un risque de contamination non résolu. "
    "Ce classement exploratoire ne constitue pas un résultat validé."
)
COLUMN_LABELS = {
    "rank": "Rang",
    "brand": "Marque",
    "perfume": "Parfum",
    "score": "Score de classement",
    "shared_top_notes": "Tête en commun",
    "shared_heart_notes": "Cœur en commun",
    "shared_base_notes": "Fond en commun",
    "shared_accords": "Accords en commun",
    "top_notes": "Tête",
    "heart_notes": "Cœur",
    "base_notes": "Fond",
    "accords": "Accords",
}


def display_table(results: pd.DataFrame) -> pd.DataFrame:
    """Garder les colonnes utiles à la lecture; le CSV garde les identifiants."""
    columns = [column for column in COLUMN_LABELS if column in results.columns]
    return results[columns].round({"score": 4}).rename(columns=COLUMN_LABELS)


def perfume_neighbors(
    context: ScoringContext,
    query_index: int,
    top_k: int,
    scorer: str = "metadata_composite",
    hybrid_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Classer les candidats et décrire les éléments communs dans leurs fiches."""
    if top_k < 1:
        raise ValueError("Le nombre de résultats doit être supérieur à zéro.")
    if len(context.metadata) < 2:
        raise ValueError("Il faut au moins deux parfums pour chercher des voisins.")
    rows = build_scored_neighbor_rows(
        context,
        query_index=query_index,
        top_k=top_k,
        scorer=scorer,
        hybrid_weights=hybrid_weights,
    )
    for row in rows:
        if scorer not in EXPERIMENTAL_SCORERS:
            row.pop("cosine_similarity", None)
        evidence = [
            f"{COLUMN_LABELS[column]} : {row[column]}"
            for column in (
                "shared_top_notes", "shared_heart_notes", "shared_base_notes", "shared_accords"
            )
            if row[column]
        ]
        row["explanation"] = "; ".join(evidence) if evidence else (
            "Aucune note au même étage ni aucun accord en commun dans les fiches."
        )
        row["scorer"] = scorer
    return pd.DataFrame(rows)


def note_query_results(
    metadata: pd.DataFrame,
    note_metadata: pd.DataFrame | None,
    query: str,
    top_k: int,
) -> tuple[list[str], pd.DataFrame]:
    """Rechercher des termes présents dans le catalogue; départager par ordre de ligne."""
    if top_k < 1:
        raise ValueError("Le nombre de résultats doit être supérieur à zéro.")
    vocabulary = known_metadata_terms(metadata, note_metadata)
    terms = [term for term in parse_query_terms(query, vocabulary) if term in vocabulary]
    if not terms:
        suggestions = get_close_matches(query.strip().lower(), sorted(vocabulary), n=4)
        examples = suggestions or sorted(vocabulary)[:4]
        raise ValueError(
            "Aucune note ou aucun accord reconnu. Utilisez les termes du catalogue "
            "(principalement en anglais), séparés par des virgules. "
            f"Exemples présents : {', '.join(examples) or 'aucun; TODO : vérifier les données'}."
        )

    scores = note_overlap_query_scores(metadata, terms)
    # Les ex aequo gardent l'ordre du catalogue, et un score nul n'est pas un résultat.
    ordered = np.argsort(-scores, kind="stable")
    ordered = ordered[scores[ordered] > 0][:top_k]
    if not len(ordered):
        raise ValueError("Ces termes sont connus, mais aucune fiche de parfum ne les contient.")
    rows = []
    for rank, index in enumerate(ordered, start=1):
        row = metadata.iloc[int(index)]
        rows.append(
            {
                "rank": rank,
                "perfume_id": row.get("perfume_id", ""),
                "brand": row.get("brand", ""),
                "perfume": row.get("perfume_name", ""),
                "score": float(scores[index]),
                "scorer": "note_query_overlap",
                "query_terms": ", ".join(terms),
                **{column: join_terms(row.get(column, [])) for column in (
                    "top_notes", "heart_notes", "base_notes", "accords"
                )},
            }
        )
    return terms, pd.DataFrame(rows)


def positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Un entier positif est attendu.") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("Le nombre de résultats doit être supérieur à zéro.")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sample", action="store_true", help="Forcer le catalogue fictif.")
    source.add_argument("--embeddings-dir", type=Path, help="Charger un export local complet.")
    query_group = parser.add_mutually_exclusive_group()
    query_group.add_argument("--query", help="Nom de parfum ou marque.")
    query_group.add_argument("--perfume-id", help="Identifiant exact, pour lever une ambiguïté.")
    query_group.add_argument("--query-notes", help="Notes ou accords, avec le vocabulaire du catalogue.")
    parser.add_argument("--top-k", type=positive_integer, default=10)
    parser.add_argument(
        "--scorer", choices=tuple(SCORER_LABELS), default="metadata_composite",
        help="Méthode de recherche par parfum; sans effet sur --query-notes.",
    )
    parser.add_argument(
        "--hybrid-weights", default=str(ROOT / "outputs/evaluation/hybrid_ranker/hybrid_weights.json"),
        help="Fichier de poids du mode hybride expérimental.",
    )
    parser.add_argument("--output", help="Chemin du CSV à enregistrer.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        directory = args.embeddings_dir
        if directory is None and not args.sample and DEFAULT_EXPORT.exists():
            directory = DEFAULT_EXPORT
        catalog = load_catalog(directory)
        metadata = catalog.context.metadata
        if catalog.sample:
            print(SAMPLE_NOTICE)
            if args.query_notes is None and args.scorer in EXPERIMENTAL_SCORERS:
                raise ValueError("Cette méthode nécessite un export local avec embeddings.")
        if args.query_notes is not None:
            terms, results = note_query_results(metadata, catalog.note_metadata, args.query_notes, args.top_k)
            print(f"Termes retenus : {', '.join(terms)}")
        else:
            query = args.query or (SAMPLE_QUERY if catalog.sample else "shalimar")
            if args.perfume_id is not None:
                matches = metadata.index[metadata["perfume_id"].eq(args.perfume_id)].tolist()
                query = args.perfume_id
            else:
                matches = search_perfumes(metadata, query, limit=25)
            if not matches:
                names = metadata["perfume_name"].dropna().astype(str).unique().tolist()
                suggestions = get_close_matches(query, names, n=3, cutoff=0.45)
                hint = f" Noms proches : {', '.join(suggestions)}." if suggestions else (
                    " Essayez un fragment du nom ou le nom de la marque."
                )
                raise ValueError(f"Aucun parfum trouvé pour « {query} ».{hint}")
            query_index = int(matches[0])
            row = metadata.iloc[query_index]
            if len(matches) > 1:
                print("Plusieurs fiches correspondent; la première est retenue.")
                print("Utilisez --perfume-id pour choisir une fiche précise :")
                for index in matches[:5]:
                    match = metadata.iloc[index]
                    print(f"  {match['perfume_id']} : {row_title(match)}")
            print(f"Parfum : {row_title(row)} [{row['perfume_id']}]")
            for column, label in (("top_notes", "Tête"), ("heart_notes", "Cœur"), ("base_notes", "Fond")):
                print(f"{label} : {join_terms(row.get(column, [])) or 'non renseigné'}")
            print(f"Méthode : {SCORER_LABELS[args.scorer]}")
            if args.scorer in EXPERIMENTAL_SCORERS:
                print(EXPERIMENTAL_NOTICE)
            weights = load_hybrid_weights(args.hybrid_weights) if args.scorer == "hybrid" else None
            results = perfume_neighbors(catalog.context, query_index, args.top_k, args.scorer, weights)
        print("Le score sert à classer les fiches; ce n'est pas une probabilité de ressemblance ou de préférence.\n")
        print(display_table(results).to_string(index=False))
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            catalog.export_rows(results).to_csv(output_path, index=False)
            print(f"\nCSV enregistré : {output_path}")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Recherche impossible : {exc}") from exc


if __name__ == "__main__":
    main()

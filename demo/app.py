"""Démo locale : partir d'un parfum et explorer les fiches voisines."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import streamlit as st
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Streamlit n'est pas installé. Lancez `python3 demo/query_cli.py --sample` "
        "ou installez les dépendances avec `python3 -m pip install -r requirements.txt`."
    ) from exc

from demo.catalog import DEFAULT_EXPORT, SAMPLE_NOTICE, DemoCatalog, load_catalog
from demo.query_cli import (
    EXPERIMENTAL_NOTICE,
    EXPERIMENTAL_SCORERS,
    SCORER_LABELS,
    display_table,
    note_query_results,
    perfume_neighbors,
)
from olfactory2vec.research import (
    join_terms,
    maybe_year,
    row_title,
    search_perfumes,
)
from olfactory2vec.scoring import load_hybrid_weights

SELECTION_PATH = ROOT / "outputs/recommender/selection.json"


@st.cache_resource(show_spinner="Chargement du modèle de recherche…")
def load_selected_model(selection_path: str, modified_at: int):
    # The timestamp invalidates Streamlit's cache when a new selection is saved.
    from olfactory2vec.serving.recommender import OlfactoryRecommender

    return OlfactoryRecommender.load(selection_path)


@st.cache_resource(show_spinner="Chargement du catalogue local…")
def cached_catalog(directory: Path | None) -> DemoCatalog:
    return load_catalog(directory)


def show_results(results, filename: str, catalog: DemoCatalog) -> None:
    if catalog.sample:
        filename = "demo_" + filename
    st.dataframe(display_table(results), width="stretch", hide_index=True)
    if "shared_top_notes" in results.columns:
        st.caption(
            "Les notes communes sont celles des fiches, au même étage de la pyramide."
        )
    st.download_button(
        "Télécharger les résultats (CSV)",
        data=catalog.export_rows(results).to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=filename,
    )


def show_method(selected=None) -> None:
    with st.expander("Comment le classement est-il construit ?"):
        if selected is not None:
            st.markdown(
                f"**Modèle de recherche : {selected.information['name']}.** "
                + selected.information["description"]
            )
            st.caption(selected.information["status_label"])
        st.markdown(
            "**Notes et fiche du parfum** combine le recouvrement des notes (50 %), "
            "des accords (18 %), la marque (12 %), le public indiqué dans le catalogue (8 %), "
            "la proximité des années (7 %) et la note moyenne des avis (5 %). Ces poids décrivent "
            "la formule du score, pas l'importance mesurée de chaque facteur. "
            "La marque et les avis peuvent favoriser certains résultats.\n\n"
            "**Notes déclarées seulement** utilise le recouvrement des notes, pondéré "
            "par étage : tête 0,25, cœur 0,35 et fond 0,40. "
            "Les noms des notes restent dans la langue du catalogue, principalement l'anglais.\n\n"
            "**Recherche par notes** classe les fiches selon la présence des termes saisis. "
            "Seuls les résultats contenant au moins un de ces termes sont affichés. "
            "Les scores de méthodes différentes ne sont pas directement comparables. "
            "Le modèle de recherche exclut les autres fiches de la même identité. "
            "Les références exploratoires excluent la ligne sélectionnée."
        )
        if selected is None:
            st.markdown(
                "**État de la recherche.** Aucune sélection de la nouvelle campagne "
                "n'est utilisée dans ce mode. Les méthodes proposées "
                "ici sont des références exploratoires fondées sur le catalogue."
            )
        st.caption(
            "Le projet utilise des descriptions de parfums et un signal communautaire de similarité. "
            "Il ne dispose pas des formules, de données moléculaires, des concentrations, "
            "de mesures d'évolution sur la peau ou d'un panel sensoriel. "
            "Une note déclarée ne suffit donc pas à prédire le rendu d'un parfum."
        )


def main() -> None:
    st.set_page_config(
        page_title="Olfactory2Vec · Explorer les parfums", page_icon="◌", layout="wide"
    )
    st.title("Olfactory2Vec")
    st.write(
        "Un parfum comme point de départ. Des notes communes pour explorer la suite."
    )
    st.caption(
        "Projet de recherche de parfums similaires. "
        "Le score classe les fiches; il ne prédit ni une ressemblance sensorielle ni vos préférences."
    )

    with st.sidebar:
        st.subheader("Catalogue")
        sample = st.toggle("Utiliser les fiches fictives", value=not DEFAULT_EXPORT.exists())
        directory = None
        if not sample:
            directory = Path(st.text_input("Dossier de l'export", str(DEFAULT_EXPORT)))
            st.caption("Les quatre fichiers de l'export sont chargés en lecture seule.")

    try:
        source = cached_catalog(directory)
    except (OSError, ValueError) as exc:
        st.error(f"Le catalogue local ne peut pas être chargé. {exc}")
        st.info("Activez les fiches fictives ou vérifiez les quatre fichiers décrits dans demo/README.md.")
        st.stop()
    context = source.context
    size = len(context.metadata)
    if size < 2:
        st.error("Il faut au moins deux parfums pour explorer des voisins.")
        st.stop()

    selected = None
    if directory == DEFAULT_EXPORT and SELECTION_PATH.exists():
        try:
            selected = load_selected_model(
                str(SELECTION_PATH), SELECTION_PATH.stat().st_mtime_ns
            )
        except (OSError, ValueError, KeyError, ImportError) as exc:
            st.warning(f"Modèle enregistré indisponible. {exc}")

    with st.sidebar:
        st.subheader("Votre recherche")
        limit = min(30, size - 1)
        top_k = st.slider("Nombre de suggestions", 1, limit, min(5 if sample else 10, limit)) if limit > 1 else 1
        experimental = not sample and st.checkbox("Afficher les méthodes expérimentales", value=False)
        methods = (
            list(SCORER_LABELS)
            if experimental
            else ["metadata_composite", "note_overlap"]
        )
        if selected is not None:
            methods.insert(0, "research_selected")
        labels = {
            **SCORER_LABELS,
            "research_selected": "Modèle de la campagne de recherche",
        }
        scorer = st.selectbox("Méthode", methods, format_func=labels.get, key="scorer")
        different_brand = scorer == "research_selected" and st.checkbox("Découvrir d'autres marques")

    if sample:
        st.info(SAMPLE_NOTICE)
    else:
        st.caption(f"{size:,} fiches de parfums dans le catalogue local.".replace(",", " "))
    if scorer in EXPERIMENTAL_SCORERS:
        st.warning(EXPERIMENTAL_NOTICE)
    elif scorer == "metadata_composite":
        st.caption(
            "Le classement combine notamment les notes, les accords et la marque."
            if sample else
            "Le classement tient aussi compte de la marque, du public indiqué, de l'année et de la note moyenne des avis."
        )
    elif scorer == "research_selected":
        st.caption(selected.information["status_label"])

    perfume_tab, notes_tab = st.tabs(["À partir d'un parfum", "À partir de notes"])
    with perfume_tab:
        if sample:
            query = st.selectbox("Parfum de départ", context.metadata["perfume_name"].tolist())
        else:
            query = st.text_input(
                "Nom du parfum ou marque", placeholder="Saisir un nom…", key="perfume_query"
            )
        if not query.strip():
            st.info("Saisissez un nom, puis choisissez la fiche qui vous intéresse.")
        else:
            catalog = (
                selected.catalog
                if scorer == "research_selected"
                else context.metadata
            )
            matches = search_perfumes(catalog, query, limit=100)
            if not matches:
                st.info(
                    "Aucune fiche trouvée. Essayez un fragment du nom ou le nom de la marque."
                )
            else:

                def option_label(index: int) -> str:
                    row = catalog.iloc[index]
                    year = maybe_year(row.get("year"))
                    suffix = f" ({year})" if year else ""
                    return f"{row_title(row)}{suffix}"

                index = matches[0] if sample else st.selectbox(
                    "Choisir la fiche",
                    matches,
                    format_func=option_label,
                    key="perfume_selection",
                )
                row = catalog.iloc[index]
                st.subheader(row_title(row))
                for column, (field, title) in zip(
                    st.columns(3),
                    (
                        ("top_notes", "Tête"),
                        ("heart_notes", "Cœur"),
                        ("base_notes", "Fond"),
                    ),
                ):
                    column.markdown(f"**{title}**")
                    column.write(join_terms(row.get(field, [])) or "Non renseigné")
                st.subheader("Parfums à explorer")
                if scorer == "research_selected":
                    results = selected.recommend(
                        str(row.perfume_id), top_k, different_brand=different_brand
                    )
                else:
                    weights = (
                        load_hybrid_weights(
                            ROOT
                            / "outputs/evaluation/hybrid_ranker/hybrid_weights.json"
                        )
                        if scorer == "hybrid"
                        else None
                    )
                    results = perfume_neighbors(context, index, top_k, scorer, weights)
                show_results(results, "parfums_voisins.csv", source)
                st.caption(
                    "Les notes en commun aident à lire le résultat ; elles n’expliquent pas à elles seules le classement."
                )

    with notes_tab:
        st.write(
            "Rechercher les notes ou accords présents dans les fiches, avec leur nom dans le catalogue."
        )
        with st.form("note_search"):
            query_notes = st.text_input(
                "Notes ou accords",
                value="vanilla, amber, incense" if sample else "",
                placeholder="vanilla, amber, incense",
                key="note_query",
            )
            submitted = st.form_submit_button("Rechercher ces notes")
        if submitted:
            st.session_state["last_note_query"] = query_notes
        if "last_note_query" in st.session_state:
            try:
                terms, results = note_query_results(
                    context.metadata,
                    source.note_metadata,
                    st.session_state["last_note_query"],
                    top_k,
                )
                st.caption(
                    f"Termes retenus : {', '.join(terms)}. Ce mode utilise uniquement leur présence dans les fiches."
                )
                show_results(results, "recherche_notes.csv", source)
            except ValueError as exc:
                st.info(str(exc))

    show_method(selected)


if __name__ == "__main__":
    main()

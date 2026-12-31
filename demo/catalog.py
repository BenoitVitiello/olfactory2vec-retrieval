"""Catalogues de la démo. Le jeu pédagogique reste en mémoire."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from olfactory2vec.experiments.ensemble import MetadataReference
from olfactory2vec.research import load_research_export
from olfactory2vec.scoring import ScoringContext

DEFAULT_EXPORT = Path(__file__).resolve().parents[1] / "outputs" / "embeddings"
SAMPLE_QUERY = "Iris clair"
SAMPLE_NOTICE = (
    "Catalogue fictif de démonstration. Les fiches servent à tester les recherches "
    "sans les données privées ni le modèle entraîné."
)


@dataclass(frozen=True)
class DemoCatalog:
    context: ScoringContext
    note_metadata: pd.DataFrame | None
    sample: bool

    def export_rows(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Conserver la provenance des exemples même après téléchargement."""
        return rows.assign(source="synthetic_demo") if self.sample else rows


def sample_catalog() -> DemoCatalog:
    """Petits cas synthétiques de recouvrement par étage, sans avis ni vecteurs appris."""
    columns = ["brand", "perfume_name", "top_notes", "heart_notes", "base_notes", "accords"]
    rows = [
        ("Atelier A", SAMPLE_QUERY, "bergamot, lemon", "iris, violet", "cedar, musk", "floral, woody"),
        ("Atelier B", "Iris de nuit", "bergamot", "iris, violet", "cedar, amber", "floral, woody"),
        ("Atelier C", "Bois tendre", "lemon", "iris", "cedar, musk", "woody"),
        ("Atelier A", "Zeste blanc", "bergamot, lemon", "orange blossom", "musk", "citrus, fresh"),
        ("Atelier B", "Brume verte", "lemon, mint", "lavender", "cedar, vetiver", "fresh, woody"),
        ("Atelier C", "Ambre voilé", "pepper", "incense", "amber, vanilla", "warm spicy, amber"),
        ("Atelier A", "Feu de cèdre", "pepper", "incense, iris", "cedar, amber", "woody, amber"),
        ("Atelier B", "Vanille pâle", "bergamot", "orange blossom", "vanilla, musk", "sweet, floral"),
        ("Atelier C", "Rose givrée", "mint", "rose, violet", "musk", "fresh, floral"),
        ("Atelier A", "Rose ambrée", "pepper", "rose, incense", "amber, vanilla", "floral, amber"),
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame["perfume_id"] = [f"demo-{index:02}" for index in range(1, len(frame) + 1)]
    reference = MetadataReference.from_catalog(frame)
    return DemoCatalog(reference.context, None, sample=True)


def load_catalog(directory: Path | None) -> DemoCatalog:
    """Une demande explicite d'export incomplet doit échouer sans basculer en démo."""
    if directory is None:
        return sample_catalog()
    bundle = load_research_export(directory)
    context = ScoringContext(bundle.perfume_metadata, bundle.perfume_embeddings)
    return DemoCatalog(context, bundle.note_metadata, sample=False)

"""Configurable olfactory-note matching for note-driven exploration."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable

import numpy as np

from olfactory2vec.preprocessing import normalize_note


NOTE_FAMILIES: dict[str, tuple[str, ...]] = {
    "citrus": ("lemon", "bergamot", "orange", "mandarin orange", "grapefruit"),
    "vanilla_gourmand": ("vanilla", "tonka bean", "caramel", "honey", "almond"),
    "musk": ("musk", "white musk", "clean musk", "skin musk"),
    "woody": ("cedar", "sandalwood", "agarwood", "vetiver", "patchouli"),
    "floral": ("rose", "jasmine", "iris", "violet", "orange blossom"),
    "spicy": ("pepper", "cinnamon", "cardamom", "saffron", "clove"),
    "fresh_aromatic": ("lavender", "mint", "basil", "rosemary", "sage"),
}

NOTE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "lemon": ("citron", "citron jaune"),
    "mandarin orange": ("mandarine", "mandarin"),
    "cedar": ("cedarwood", "cedar wood"),
    "jasmine": ("jasmin",),
    "agarwood": ("oud", "agarwood (oud)"),
}


@dataclass(frozen=True)
class NoteMatchWeights:
    exact: float = 1.0
    family: float = 0.55
    synonym: float = 0.75
    accord: float = 0.25
    negative: float = -1.0


class NoteMatchScorer:
    """Score perfume rows against selected notes without requiring vectors."""

    def __init__(
        self,
        note_families: dict[str, Iterable[str]] | None = None,
        synonyms: dict[str, Iterable[str]] | None = None,
        weights: NoteMatchWeights | None = None,
    ) -> None:
        self.note_families = {
            family: tuple(normalize_note(note) for note in notes)
            for family, notes in (note_families or NOTE_FAMILIES).items()
        }
        self.synonyms = {
            normalize_note(note): tuple(normalize_note(alias) for alias in aliases)
            for note, aliases in (synonyms or NOTE_SYNONYMS).items()
        }
        self.weights = weights or NoteMatchWeights()
        self.family_by_note = {
            note: family
            for family, notes in self.note_families.items()
            for note in notes
            if note
        }

    def score(
        self,
        selected_notes: Iterable[str],
        perfume_notes: Iterable[str],
        perfume_accords: Iterable[str] = (),
        negative_notes: Iterable[str] = (),
    ) -> float:
        selected = [normalize_note(note) for note in selected_notes if normalize_note(note)]
        negatives = [normalize_note(note) for note in negative_notes if normalize_note(note)]
        notes = {normalize_note(note) for note in perfume_notes if normalize_note(note)}
        accords = {normalize_note(accord) for accord in perfume_accords if normalize_note(accord)}
        if not selected and not negatives:
            return 0.0

        score = 0.0
        for note in selected:
            score += self._positive_score(note, notes, accords)
        for note in negatives:
            if self._positive_score(note, notes, accords) > 0:
                score += self.weights.negative
        return float(score)

    def scores_for_rows(
        self,
        selected_notes: Iterable[str],
        note_rows: Iterable[Iterable[str]],
        accord_rows: Iterable[Iterable[str]],
        negative_notes: Iterable[str] = (),
    ) -> np.ndarray:
        return np.asarray(
            [
                self.score(selected_notes, notes, accords, negative_notes=negative_notes)
                for notes, accords in zip(note_rows, accord_rows, strict=True)
            ],
            dtype=np.float32,
        )

    def _positive_score(self, query_note: str, notes: set[str], accords: set[str]) -> float:
        if query_note in notes:
            return self.weights.exact
        if notes.intersection(self.synonyms.get(query_note, ())):
            return self.weights.synonym
        family = self.family_by_note.get(query_note)
        if family and notes.intersection(self.note_families.get(family, ())):
            return self.weights.family
        if query_note in accords:
            return self.weights.accord
        return 0.0

"""Structured vocabularies and metadata for olfactory entities."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from olfactory2vec.config import LAYER_COLUMNS, LAYER_IDS, NOTE_COLUMNS, UNK_TOKEN
from olfactory2vec.preprocessing import normalize_note
from olfactory2vec.taxonomy import family_for_term


@dataclass
class EntityVocabulary:
    """ID mappings for all entities used by the advanced ML pipeline."""

    note_to_id: dict[str, int]
    id_to_note: list[str]
    accord_to_id: dict[str, int]
    id_to_accord: list[str]
    perfume_to_id: dict[str, int]
    id_to_perfume: list[str]
    brand_to_id: dict[str, int]
    id_to_brand: list[str]
    gender_to_id: dict[str, int]
    id_to_gender: list[str]
    note_frequencies: dict[str, int]
    accord_frequencies: dict[str, int]
    min_note_freq: int = 2
    min_accord_freq: int = 1
    layer_ids: dict[str, int] = field(default_factory=lambda: dict(LAYER_IDS))

    @classmethod
    def build(
        cls,
        df: pd.DataFrame,
        min_note_freq: int = 2,
        min_accord_freq: int = 1,
    ) -> "EntityVocabulary":
        """Build multi-entity vocabularies from a preprocessed perfume frame."""

        note_counts: Counter[str] = Counter()
        accord_counts: Counter[str] = Counter()
        for column in NOTE_COLUMNS:
            if column in df.columns:
                for notes in df[column]:
                    note_counts.update(normalize_note(note) for note in notes or [] if normalize_note(note))
        if "accords" in df.columns:
            for accords in df["accords"]:
                accord_counts.update(
                    normalize_note(accord) for accord in accords or [] if normalize_note(accord)
                )

        id_to_note = [
            UNK_TOKEN,
            *[
                note
                for note, count in sorted(note_counts.items(), key=lambda item: (-item[1], item[0]))
                if count >= min_note_freq
            ],
        ]
        id_to_accord = [
            accord
            for accord, count in sorted(accord_counts.items(), key=lambda item: (-item[1], item[0]))
            if count >= min_accord_freq
        ]

        perfume_ids = _stable_string_series(df, "perfume_id", prefix="perfume")
        brands = _ranked_unique(df.get("brand", pd.Series(dtype=object)))
        genders = _ranked_unique(df.get("gender", pd.Series(dtype=object)))

        return cls(
            note_to_id={note: idx for idx, note in enumerate(id_to_note)},
            id_to_note=id_to_note,
            accord_to_id={accord: idx for idx, accord in enumerate(id_to_accord)},
            id_to_accord=id_to_accord,
            perfume_to_id={perfume_id: idx for idx, perfume_id in enumerate(perfume_ids)},
            id_to_perfume=perfume_ids,
            brand_to_id={brand: idx for idx, brand in enumerate(brands)},
            id_to_brand=brands,
            gender_to_id={gender: idx for idx, gender in enumerate(genders)},
            id_to_gender=genders,
            note_frequencies={note: int(note_counts.get(note, 0)) for note in id_to_note},
            accord_frequencies={accord: int(accord_counts.get(accord, 0)) for accord in id_to_accord},
            min_note_freq=min_note_freq,
            min_accord_freq=min_accord_freq,
        )

    def note_id(self, note: object) -> int:
        normalized = normalize_note(note)
        return self.note_to_id.get(normalized, self.note_to_id[UNK_TOKEN])

    def accord_id(self, accord: object) -> int | None:
        normalized = normalize_note(accord)
        return self.accord_to_id.get(normalized)

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "EntityVocabulary":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            note_to_id={str(k): int(v) for k, v in payload["note_to_id"].items()},
            id_to_note=[str(value) for value in payload["id_to_note"]],
            accord_to_id={str(k): int(v) for k, v in payload["accord_to_id"].items()},
            id_to_accord=[str(value) for value in payload["id_to_accord"]],
            perfume_to_id={str(k): int(v) for k, v in payload["perfume_to_id"].items()},
            id_to_perfume=[str(value) for value in payload["id_to_perfume"]],
            brand_to_id={str(k): int(v) for k, v in payload["brand_to_id"].items()},
            id_to_brand=[str(value) for value in payload["id_to_brand"]],
            gender_to_id={str(k): int(v) for k, v in payload["gender_to_id"].items()},
            id_to_gender=[str(value) for value in payload["id_to_gender"]],
            note_frequencies={str(k): int(v) for k, v in payload["note_frequencies"].items()},
            accord_frequencies={str(k): int(v) for k, v in payload["accord_frequencies"].items()},
            min_note_freq=int(payload.get("min_note_freq", 2)),
            min_accord_freq=int(payload.get("min_accord_freq", 1)),
            layer_ids={str(k): int(v) for k, v in payload.get("layer_ids", LAYER_IDS).items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "note_to_id": self.note_to_id,
            "id_to_note": self.id_to_note,
            "accord_to_id": self.accord_to_id,
            "id_to_accord": self.id_to_accord,
            "perfume_to_id": self.perfume_to_id,
            "id_to_perfume": self.id_to_perfume,
            "brand_to_id": self.brand_to_id,
            "id_to_brand": self.id_to_brand,
            "gender_to_id": self.gender_to_id,
            "id_to_gender": self.id_to_gender,
            "note_frequencies": self.note_frequencies,
            "accord_frequencies": self.accord_frequencies,
            "min_note_freq": self.min_note_freq,
            "min_accord_freq": self.min_accord_freq,
            "layer_ids": self.layer_ids,
        }


def build_note_metadata(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    centrality: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build note metadata with layer counts, rarity, and family labels."""

    centrality = centrality or {}
    layer_counts = {layer: Counter() for layer in LAYER_COLUMNS}
    for layer, column in LAYER_COLUMNS.items():
        if column not in df.columns:
            continue
        for notes in df[column]:
            layer_counts[layer].update(normalize_note(note) for note in notes or [] if normalize_note(note))

    total_perfumes = max(len(df), 1)
    rows: list[dict[str, Any]] = []
    for note_id, note in enumerate(vocab.id_to_note):
        frequency = int(vocab.note_frequencies.get(note, 0))
        rows.append(
            {
                "note_id": note_id,
                "note": note,
                "frequency": frequency,
                "rarity": 1.0 - min(frequency / total_perfumes, 1.0),
                "family": family_for_term(note),
                "top_count": int(layer_counts["top"].get(note, 0)),
                "heart_count": int(layer_counts["heart"].get(note, 0)),
                "base_count": int(layer_counts["base"].get(note, 0)),
                "centrality": float(centrality.get(note, 0.0)),
            }
        )
    return pd.DataFrame(rows)


def build_accord_metadata(df: pd.DataFrame, vocab: EntityVocabulary) -> pd.DataFrame:
    """Build accord metadata."""

    total_perfumes = max(len(df), 1)
    rows = []
    for accord_id, accord in enumerate(vocab.id_to_accord):
        frequency = int(vocab.accord_frequencies.get(accord, 0))
        rows.append(
            {
                "accord_id": accord_id,
                "accord": accord,
                "frequency": frequency,
                "rarity": 1.0 - min(frequency / total_perfumes, 1.0),
                "family": family_for_term(accord),
            }
        )
    return pd.DataFrame(rows)


def build_perfume_metadata(df: pd.DataFrame, vocab: EntityVocabulary) -> pd.DataFrame:
    """Build legacy-compatible perfume metadata plus entity ids."""

    metadata = df.copy().reset_index(drop=True)
    if "perfume_id" not in metadata.columns:
        metadata.insert(0, "perfume_id", vocab.id_to_perfume)
    metadata["perfume_entity_id"] = metadata["perfume_id"].astype(str).map(vocab.perfume_to_id)
    metadata["brand_id"] = _column_as_str(metadata, "brand").map(vocab.brand_to_id)
    metadata["gender_id"] = _column_as_str(metadata, "gender").map(vocab.gender_to_id)
    for column in ("top_notes", "heart_notes", "base_notes", "accords"):
        if column in metadata.columns:
            metadata[column] = metadata[column].apply(_join_list)
    return metadata


def note_layer_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return counts by note and layer."""

    rows: list[dict[str, Any]] = []
    for layer, column in LAYER_COLUMNS.items():
        counts: Counter[str] = Counter()
        for notes in df.get(column, []):
            counts.update(normalize_note(note) for note in notes or [] if normalize_note(note))
        rows.extend({"layer": layer, "note": note, "count": int(count)} for note, count in counts.items())
    return pd.DataFrame(rows).sort_values(["layer", "count", "note"], ascending=[True, False, True])


def _stable_string_series(df: pd.DataFrame, column: str, prefix: str) -> list[str]:
    if column in df.columns:
        values = df[column].fillna("").astype(str).tolist()
    else:
        values = [f"{prefix}_{idx}" for idx in range(len(df))]
    return [value if value else f"{prefix}_{idx}" for idx, value in enumerate(values)]


def _ranked_unique(series: pd.Series) -> list[str]:
    values = series.fillna("").astype(str).str.strip()
    counts = values[values != ""].value_counts()
    return [str(value) for value in counts.index]


def _join_list(value: object) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return "" if value is None else str(value)


def _column_as_str(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([""] * len(frame), index=frame.index, dtype=object)
    return frame[column].fillna("").astype(str)

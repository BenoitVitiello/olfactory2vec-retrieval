"""Note vocabulary construction and serialization."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from olfactory2vec.config import LAYER_IDS, NOTE_COLUMNS, UNK_TOKEN
from olfactory2vec.preprocessing import normalize_note


@dataclass
class NoteVocabulary:
    """Mapping between normalized note labels and integer ids."""

    note_to_id: dict[str, int]
    id_to_note: list[str]
    frequencies: dict[str, int]
    min_freq: int = 3
    unk_token: str = UNK_TOKEN
    layer_ids: dict[str, int] = field(default_factory=lambda: dict(LAYER_IDS))

    @classmethod
    def build(cls, df: pd.DataFrame, min_freq: int = 3) -> "NoteVocabulary":
        """Build a note vocabulary from top, heart, and base note columns."""

        counter: Counter[str] = Counter()
        for column in NOTE_COLUMNS:
            if column not in df.columns:
                continue
            for notes in df[column]:
                for note in notes or []:
                    normalized = normalize_note(note)
                    if normalized:
                        counter[normalized] += 1

        kept_notes = [
            note
            for note, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
            if count >= min_freq
        ]
        id_to_note = [UNK_TOKEN, *kept_notes]
        note_to_id = {note: idx for idx, note in enumerate(id_to_note)}
        frequencies = {note: int(counter.get(note, 0)) for note in id_to_note}

        return cls(
            note_to_id=note_to_id,
            id_to_note=id_to_note,
            frequencies=frequencies,
            min_freq=min_freq,
        )

    def __len__(self) -> int:
        return len(self.id_to_note)

    def get_id(self, note: object) -> int:
        """Return the id for a note, mapping rare or unknown notes to <unk>."""

        normalized = normalize_note(note)
        return self.note_to_id.get(normalized, self.note_to_id[self.unk_token])

    def get_note(self, note_id: int) -> str:
        """Return a note label for an integer id."""

        if note_id < 0 or note_id >= len(self.id_to_note):
            raise IndexError(f"note_id {note_id} is outside vocabulary size {len(self)}")
        return self.id_to_note[note_id]

    def save(self, path: str | Path) -> None:
        """Save vocabulary metadata to JSON."""

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "note_to_id": self.note_to_id,
            "id_to_note": self.id_to_note,
            "frequencies": self.frequencies,
            "min_freq": self.min_freq,
            "unk_token": self.unk_token,
            "layer_ids": self.layer_ids,
        }
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NoteVocabulary":
        """Load vocabulary metadata from JSON."""

        vocab_path = Path(path)
        if not vocab_path.exists():
            raise FileNotFoundError(f"Vocabulary not found at {vocab_path}. Run train first.")

        payload = json.loads(vocab_path.read_text(encoding="utf-8"))
        return cls(
            note_to_id={str(k): int(v) for k, v in payload["note_to_id"].items()},
            id_to_note=[str(note) for note in payload["id_to_note"]],
            frequencies={str(k): int(v) for k, v in payload["frequencies"].items()},
            min_freq=int(payload.get("min_freq", 3)),
            unk_token=str(payload.get("unk_token", UNK_TOKEN)),
            layer_ids={str(k): int(v) for k, v in payload.get("layer_ids", LAYER_IDS).items()},
        )


def build_vocabulary(df: pd.DataFrame, min_freq: int = 3) -> NoteVocabulary:
    """Convenience wrapper for NoteVocabulary.build."""

    return NoteVocabulary.build(df, min_freq=min_freq)

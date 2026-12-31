"""Embedding search for perfumes and notes."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import torch

from olfactory2vec.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_EMBEDDINGS_DIR,
    LAYER_COLUMNS,
    LAYER_IDS,
    LAYER_WEIGHTS,
    UNK_TOKEN,
)
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.model import load_model_checkpoint
from olfactory2vec.preprocessing import normalize_note
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.train import resolve_device
from olfactory2vec.vocabulary import NoteVocabulary


def load_embeddings(embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR) -> dict[str, Any]:
    """Load saved perfume and note embedding indexes."""

    directory = Path(embeddings_dir)
    required = {
        "perfume_embeddings": directory / "perfume_embeddings.npy",
        "perfume_metadata": directory / "perfume_metadata.csv",
        "note_embeddings": directory / "note_embeddings.npy",
        "note_metadata": directory / "note_metadata.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing embedding artifacts. Run `python3 -m olfactory2vec.cli embed` first. "
            f"Missing: {', '.join(missing)}"
        )

    perfume_embeddings = np.load(required["perfume_embeddings"])
    note_embeddings = np.load(required["note_embeddings"])
    perfume_metadata = pd.read_csv(required["perfume_metadata"])
    note_metadata = pd.read_csv(required["note_metadata"])

    if len(perfume_metadata) != perfume_embeddings.shape[0]:
        raise ValueError("Perfume metadata row count does not match perfume embeddings.")
    if len(note_metadata) != note_embeddings.shape[0]:
        raise ValueError("Note metadata row count does not match note embeddings.")

    return {
        "perfume_embeddings": _l2_normalize(perfume_embeddings.astype(np.float32)),
        "perfume_metadata": perfume_metadata,
        "note_embeddings": _l2_normalize(note_embeddings.astype(np.float32)),
        "note_metadata": note_metadata,
    }


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between one query vector and a matrix."""

    query_2d = np.asarray(query, dtype=np.float32).reshape(1, -1)
    matrix = np.asarray(matrix, dtype=np.float32)
    query_2d = _l2_normalize(query_2d)
    matrix = _l2_normalize(matrix)
    return (matrix @ query_2d.T).ravel()


def search_by_perfume(
    query_name_or_id: str,
    top_k: int = 10,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    rating_weight: float = 0.0,
    popularity_weight: float = 0.0,
    gender: str | None = None,
) -> list[dict[str, Any]]:
    """Find perfumes nearest to an exact id or approximate perfume name."""

    index = load_embeddings(embeddings_dir)
    metadata = index["perfume_metadata"]
    embeddings = index["perfume_embeddings"]
    query_idx = _resolve_perfume_query(metadata, query_name_or_id)
    similarities = cosine_similarity(embeddings[query_idx], embeddings)
    similarities[query_idx] = -np.inf
    scores = _hybrid_scores(
        similarities,
        metadata,
        rating_weight=rating_weight,
        popularity_weight=popularity_weight,
        gender=gender,
    )
    top_indices = _top_indices(scores, top_k)
    return _perfume_results(metadata, top_indices, scores, embedding_scores=similarities)


def search_by_notes(
    query: str,
    top_k: int = 10,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    rating_weight: float = 0.0,
    popularity_weight: float = 0.0,
    accord_weight: float = 0.0,
    gender: str | None = None,
) -> list[dict[str, Any]]:
    """Search perfumes with note algebra such as 'bergamot + coconut - tobacco'."""

    positives, negatives = parse_note_query(query)
    if not positives and not negatives:
        raise ValueError("Note query is empty. Use a query like 'lemon + coconut'.")

    index = load_embeddings(embeddings_dir)
    note_metadata = index["note_metadata"]
    note_embeddings = index["note_embeddings"]
    perfume_embeddings = index["perfume_embeddings"]
    note_lookup = _note_lookup(note_metadata)

    query_vector = np.zeros(note_embeddings.shape[1], dtype=np.float32)
    unknown_terms: list[str] = []

    for note in positives:
        note_idx = note_lookup.get(note)
        if note_idx is None:
            unknown_terms.append(note)
        else:
            query_vector += note_embeddings[note_idx]

    for note in negatives:
        note_idx = note_lookup.get(note)
        if note_idx is None:
            unknown_terms.append(note)
        else:
            query_vector -= note_embeddings[note_idx]

    if np.linalg.norm(query_vector) == 0:
        raise ValueError(
            "None of the query notes were found in the trained vocabulary: "
            + ", ".join(sorted(set(unknown_terms)))
        )

    similarities = cosine_similarity(query_vector, perfume_embeddings)
    scores = _hybrid_scores(
        similarities,
        index["perfume_metadata"],
        positives=positives,
        rating_weight=rating_weight,
        popularity_weight=popularity_weight,
        accord_weight=accord_weight,
        gender=gender,
    )
    top_indices = _top_indices(scores, top_k)
    return _perfume_results(index["perfume_metadata"], top_indices, scores, embedding_scores=similarities)


def search_similar_notes(
    note: str,
    top_k: int = 10,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
) -> list[dict[str, Any]]:
    """Find notes nearest to a query note in learned note space."""

    index = load_embeddings(embeddings_dir)
    note_metadata = index["note_metadata"]
    note_embeddings = index["note_embeddings"]
    note_lookup = _note_lookup(note_metadata)
    normalized = normalize_note(note)
    query_idx = note_lookup.get(normalized)

    if query_idx is None:
        candidates = note_metadata[
            note_metadata["note"].fillna("").str.contains(normalized, case=False, regex=False)
        ]
        if len(candidates) == 1:
            query_idx = int(candidates.iloc[0]["note_id"])
        else:
            raise ValueError(f"Note not found in vocabulary: {note}")

    similarities = cosine_similarity(note_embeddings[query_idx], note_embeddings)
    similarities[query_idx] = -np.inf
    if UNK_TOKEN in note_lookup:
        similarities[note_lookup[UNK_TOKEN]] = -np.inf

    top_indices = _top_indices(similarities, top_k)
    results: list[dict[str, Any]] = []
    for idx in top_indices:
        row = note_metadata.iloc[idx]
        results.append(
            {
                "note_id": int(row["note_id"]),
                "note": str(row["note"]),
                "frequency": int(row.get("frequency", 0)),
                "score": float(similarities[idx]),
            }
        )
    return results


def search_substitute_notes(
    note: str,
    top_k: int = 10,
    data_path: str | Path = DEFAULT_DATA_PATH,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    batch_size: int = 256,
    max_contexts: int = 3000,
    prior_correction: float = 0.0,
    min_frequency: int = 20,
    bidirectional: bool = True,
    bidirectional_candidates: int = 100,
    max_reverse_contexts: int = 1000,
    same_layer: str | None = None,
    candidate_absent: bool = False,
    cooccurrence_penalty: float = 0.0,
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Find notes that can replace a query note in MLM-style contexts."""

    directory = Path(embeddings_dir)
    model_path = directory / "model.pt"
    vocab_path = directory / "vocab.json"
    note_metadata_path = directory / "note_metadata.csv"
    missing = [path for path in (model_path, vocab_path, note_metadata_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing contextual model artifacts. Train and export a contextual model first. "
            f"Missing: {', '.join(str(path) for path in missing)}"
        )

    vocab = NoteVocabulary.load(vocab_path)
    model, checkpoint = load_model_checkpoint(model_path, map_location="cpu")
    if not hasattr(model, "predict_masked_occurrences"):
        raise ValueError("Substitution search requires a contextual_transformer checkpoint.")
    if checkpoint.get("masked_note_objective") != "token_mlm":
        raise ValueError(
            "This checkpoint was not trained with token-level MLM. "
            "Retrain with `python3 -m olfactory2vec.cli train-contextual-transformer`."
        )

    normalized = normalize_note(note)
    query_id = vocab.note_to_id.get(normalized)
    if query_id is None:
        candidates = [
            (note_text, note_id)
            for note_text, note_id in vocab.note_to_id.items()
            if normalized in note_text
        ]
        if len(candidates) == 1:
            normalized, query_id = candidates[0]
        else:
            raise ValueError(f"Note not found in vocabulary: {note}")

    df = preprocess_perfumes(load_perfume_csv(data_path)).reset_index(drop=True)
    occurrences = [_perfume_occurrences_for_substitution(row, vocab) for _, row in df.iterrows()]
    contexts_by_note = _contexts_by_note(occurrences)
    contexts = contexts_by_note.get(query_id, [])
    layer_filter = _layer_filter_id(same_layer)
    if layer_filter is not None:
        contexts = _filter_contexts_by_layer(contexts, occurrences, layer_filter)
    if not contexts:
        raise ValueError(f"No occurrences found for note: {note}")

    if max_contexts > 0 and len(contexts) > max_contexts:
        contexts = _sample_contexts(contexts, max_contexts, seed=42)

    torch_device = resolve_device(device)
    model.to(torch_device)
    model.eval()

    mean_probability, context_count = _mean_mask_probabilities(
        model=model,
        contexts=contexts,
        occurrences=occurrences,
        vocab_size=len(vocab),
        batch_size=batch_size,
        device=torch_device,
    )
    frequencies = np.asarray(
        [float(vocab.frequencies.get(note_text, 0)) for note_text in vocab.id_to_note],
        dtype=np.float64,
    )
    prior = (frequencies + 1.0) / (frequencies.sum() + len(frequencies))
    scores = mean_probability / np.power(prior, max(float(prior_correction), 0.0))
    scores[query_id] = -np.inf
    if vocab.unk_token in vocab.note_to_id:
        scores[vocab.note_to_id[vocab.unk_token]] = -np.inf
    if min_frequency > 0:
        scores[frequencies < float(min_frequency)] = -np.inf

    perfume_note_sets = _perfume_note_sets(occurrences)
    cooccurrence_rate = _cooccurrence_rate_for_contexts(
        contexts=contexts,
        perfume_note_sets=perfume_note_sets,
        vocab_size=len(vocab),
    )
    if cooccurrence_penalty > 0:
        scores = scores - float(cooccurrence_penalty) * cooccurrence_rate

    reverse_probability = np.full(len(vocab), np.nan, dtype=np.float64)
    forward_probability = mean_probability.copy()
    forward_context_count = np.full(len(vocab), context_count, dtype=np.int64)
    if bidirectional:
        candidate_pool = _top_indices(
            scores.astype(np.float32),
            max(int(top_k), int(bidirectional_candidates)),
        )
        symmetric_scores = np.full(len(vocab), -np.inf, dtype=np.float64)
        for candidate_id in candidate_pool:
            candidate_forward_probability = float(mean_probability[int(candidate_id)])
            if candidate_absent:
                forward_contexts = [
                    context
                    for context in contexts
                    if int(candidate_id) not in perfume_note_sets[context[0]]
                ]
                if max_contexts > 0 and len(forward_contexts) > max_contexts:
                    forward_contexts = _sample_contexts(
                        forward_contexts,
                        max_contexts,
                        seed=20_000 + int(candidate_id),
                    )
                if len(forward_contexts) < 2:
                    continue
                candidate_probabilities, candidate_context_count = _mean_mask_probabilities(
                    model=model,
                    contexts=forward_contexts,
                    occurrences=occurrences,
                    vocab_size=len(vocab),
                    batch_size=batch_size,
                    device=torch_device,
                )
                candidate_forward_probability = float(candidate_probabilities[int(candidate_id)])
                forward_probability[int(candidate_id)] = candidate_forward_probability
                forward_context_count[int(candidate_id)] = candidate_context_count

            reverse_contexts = contexts_by_note.get(int(candidate_id), [])
            if layer_filter is not None:
                reverse_contexts = _filter_contexts_by_layer(
                    reverse_contexts,
                    occurrences,
                    layer_filter,
                )
            if candidate_absent:
                reverse_contexts = [
                    context for context in reverse_contexts if query_id not in perfume_note_sets[context[0]]
                ]
            if not reverse_contexts:
                continue
            if max_reverse_contexts > 0 and len(reverse_contexts) > max_reverse_contexts:
                reverse_contexts = _sample_contexts(
                    reverse_contexts,
                    max_reverse_contexts,
                    seed=10_000 + int(candidate_id),
                )
            candidate_probabilities, _ = _mean_mask_probabilities(
                model=model,
                contexts=reverse_contexts,
                occurrences=occurrences,
                vocab_size=len(vocab),
                batch_size=batch_size,
                device=torch_device,
            )
            reverse = float(candidate_probabilities[query_id])
            reverse_probability[int(candidate_id)] = reverse
            symmetric = np.sqrt(
                max(candidate_forward_probability, 1e-12)
                * max(reverse, 1e-12)
            )
            symmetric_scores[int(candidate_id)] = symmetric / np.power(
                prior[int(candidate_id)], max(float(prior_correction), 0.0)
            )
            if cooccurrence_penalty > 0:
                symmetric_scores[int(candidate_id)] -= (
                    float(cooccurrence_penalty) * cooccurrence_rate[int(candidate_id)]
                )
        scores = symmetric_scores

    note_metadata = pd.read_csv(note_metadata_path)
    top_indices = _top_indices(scores.astype(np.float32), top_k)
    results: list[dict[str, Any]] = []
    for idx in top_indices:
        note_text = vocab.get_note(int(idx))
        metadata_row = note_metadata.iloc[int(idx)] if int(idx) < len(note_metadata) else {}
        results.append(
            {
                "note_id": int(idx),
                "note": note_text,
                "frequency": int(vocab.frequencies.get(note_text, metadata_row.get("frequency", 0))),
                "score": float(scores[int(idx)]),
                "probability": float(forward_probability[int(idx)]),
                "reverse_probability": (
                    ""
                    if np.isnan(reverse_probability[int(idx)])
                    else float(reverse_probability[int(idx)])
                ),
                "contexts": int(forward_context_count[int(idx)]),
                "cooccurrence_rate": float(cooccurrence_rate[int(idx)]),
                "query_note": normalized,
            }
        )
    return results


def parse_note_query(query: str) -> tuple[list[str], list[str]]:
    """Parse plus/minus note algebra into normalized positive and negative notes."""

    positives: list[str] = []
    negatives: list[str] = []
    for sign, raw_term in _tokenize_note_query(query):
        term = normalize_note(raw_term)
        if not term:
            continue
        if sign == "-":
            negatives.append(term)
        else:
            positives.append(term)
    return positives, negatives


def _tokenize_note_query(query: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    sign = "+"
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        term = "".join(buffer).strip()
        if term:
            tokens.append((sign, term))
        buffer = []

    for idx, char in enumerate(query):
        if char == "+":
            flush()
            sign = "+"
            continue
        if char == "-" and _is_minus_operator(query, idx):
            flush()
            sign = "-"
            continue
        buffer.append(char)

    flush()
    return tokens


def _is_minus_operator(query: str, idx: int) -> bool:
    before = query[idx - 1] if idx > 0 else ""
    after = query[idx + 1] if idx + 1 < len(query) else ""
    return idx == 0 or before.isspace() or after.isspace()


def _resolve_perfume_query(metadata: pd.DataFrame, query: str) -> int:
    query = str(query).strip()
    if not query:
        raise ValueError("Perfume query is empty.")

    ids = metadata["perfume_id"].astype(str)
    exact_id_matches = metadata.index[ids == query].tolist()
    if exact_id_matches:
        return int(exact_id_matches[0])

    names = metadata["perfume_name"].fillna("").astype(str)
    name_matches = metadata.index[names.str.contains(query, case=False, regex=False)].tolist()
    if name_matches:
        return int(name_matches[0])

    normalized_query = _normalize_search_text(query)
    normalized_names = names.apply(_normalize_search_text)
    normalized_matches = metadata.index[
        normalized_names.str.contains(normalized_query, case=False, regex=False)
    ].tolist()
    if normalized_matches:
        return int(normalized_matches[0])

    query_tokens = [token for token in normalized_query.split(" ") if token]
    if query_tokens:
        first_token_matches = metadata.index[
            normalized_names.str.contains(query_tokens[0], case=False, regex=False)
        ].tolist()
        if first_token_matches:
            return int(first_token_matches[0])

        any_token_pattern = "|".join(re.escape(token) for token in query_tokens)
        token_matches = metadata.index[
            normalized_names.str.contains(any_token_pattern, case=False, regex=True)
        ].tolist()
        if token_matches:
            return int(token_matches[0])

    raise ValueError(f"No perfume id or name match found for: {query}")


def _perfume_results(
    metadata: pd.DataFrame,
    indices: np.ndarray,
    scores: np.ndarray,
    embedding_scores: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for idx in indices:
        row = metadata.iloc[int(idx)]
        embedding_score = scores[int(idx)] if embedding_scores is None else embedding_scores[int(idx)]
        results.append(
            {
                "perfume_id": _clean_value(row.get("perfume_id")),
                "brand": _clean_value(row.get("brand")),
                "perfume_name": _clean_value(row.get("perfume_name")),
                "gender": _clean_value(row.get("gender")),
                "year": _clean_value(row.get("year")),
                "rating_value": _clean_value(row.get("rating_value")),
                "rating_count": _clean_value(row.get("rating_count")),
                "top_notes": _clean_value(row.get("top_notes")),
                "heart_notes": _clean_value(row.get("heart_notes")),
                "base_notes": _clean_value(row.get("base_notes")),
                "accords": _clean_value(row.get("accords")),
                "score": float(scores[int(idx)]),
                "embedding_score": float(embedding_score),
            }
        )
    return results


def _note_lookup(note_metadata: pd.DataFrame) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for _, row in note_metadata.iterrows():
        lookup[normalize_note(row["note"])] = int(row["note_id"])
    return lookup


def _top_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    finite = np.where(np.isfinite(scores))[0]
    if finite.size == 0:
        return np.array([], dtype=int)
    ranked = finite[np.argsort(scores[finite])[::-1]]
    return ranked[:top_k]


def _l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def _clean_value(value: object) -> object:
    if pd.isna(value):
        return ""
    return value


def _hybrid_scores(
    embedding_scores: np.ndarray,
    metadata: pd.DataFrame,
    positives: list[str] | None = None,
    rating_weight: float = 0.0,
    popularity_weight: float = 0.0,
    accord_weight: float = 0.0,
    gender: str | None = None,
) -> np.ndarray:
    scores = np.asarray(embedding_scores, dtype=np.float32).copy()

    if rating_weight:
        ratings = pd.to_numeric(metadata.get("rating_value"), errors="coerce").fillna(0).to_numpy()
        scores += float(rating_weight) * np.clip(ratings / 5.0, 0.0, 1.0)

    if popularity_weight:
        counts = pd.to_numeric(metadata.get("rating_count"), errors="coerce").fillna(0).to_numpy()
        popularity = np.log1p(counts)
        if popularity.max() > 0:
            popularity = popularity / popularity.max()
        scores += float(popularity_weight) * popularity.astype(np.float32)

    if accord_weight and positives and "accords" in metadata.columns:
        normalized_positives = {normalize_note(note) for note in positives}
        accords = metadata["accords"].fillna("").astype(str).apply(_normalize_search_text)
        bonuses = np.zeros(len(metadata), dtype=np.float32)
        for note in normalized_positives:
            needle = _normalize_search_text(note)
            bonuses += accords.str.contains(needle, case=False, regex=False).to_numpy(dtype=np.float32)
        scores += float(accord_weight) * np.clip(bonuses, 0.0, 1.0)

    if gender:
        wanted = _normalize_search_text(gender)
        genders = metadata.get("gender", pd.Series([""] * len(metadata))).fillna("").astype(str)
        keep = genders.apply(_normalize_search_text).str.contains(wanted, case=False, regex=False)
        scores[~keep.to_numpy()] = -np.inf

    return scores


def _normalize_search_text(value: object) -> str:
    text = str(value).lower()
    text = re.sub(r"[-_/\\]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _perfume_occurrences_for_substitution(
    row: pd.Series,
    vocab: NoteVocabulary,
) -> list[tuple[int, int, float]]:
    occurrences: list[tuple[int, int, float]] = []
    for layer_name, column in LAYER_COLUMNS.items():
        layer_id = LAYER_IDS[layer_name]
        layer_weight = float(LAYER_WEIGHTS[layer_name])
        for note in row.get(column, []) or []:
            note_id = vocab.get_id(note)
            if note_id != 0:
                occurrences.append((note_id, layer_id, layer_weight))
    if not occurrences:
        occurrences.append((0, LAYER_IDS["heart"], 1.0))
    return occurrences


def _collate_substitution_contexts(
    contexts: list[tuple[int, int]],
    occurrences: list[list[tuple[int, int, float]]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    batch_occurrences = [occurrences[perfume_idx] for perfume_idx, _ in contexts]
    max_len = max(len(perfume_occurrences) for perfume_occurrences in batch_occurrences)
    batch_size = len(batch_occurrences)
    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    masked_occurrence_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)

    for row_idx, ((_, masked_idx), perfume_occurrences) in enumerate(
        zip(contexts, batch_occurrences, strict=True)
    ):
        for col_idx, (note_id, layer_id, weight) in enumerate(perfume_occurrences):
            note_ids[row_idx, col_idx] = int(note_id)
            layer_ids[row_idx, col_idx] = int(layer_id)
            weights[row_idx, col_idx] = float(weight)
            mask[row_idx, col_idx] = True
        masked_occurrence_mask[row_idx, int(masked_idx)] = True

    return {
        "note_ids": note_ids,
        "layer_ids": layer_ids,
        "weights": weights,
        "mask": mask,
        "masked_occurrence_mask": masked_occurrence_mask,
    }


def _contexts_by_note(
    occurrences: list[list[tuple[int, int, float]]],
) -> dict[int, list[tuple[int, int]]]:
    contexts: dict[int, list[tuple[int, int]]] = {}
    for perfume_idx, perfume_occurrences in enumerate(occurrences):
        for occurrence_idx, (note_id, _, _) in enumerate(perfume_occurrences):
            if note_id == 0:
                continue
            contexts.setdefault(int(note_id), []).append((perfume_idx, occurrence_idx))
    return contexts


def _perfume_note_sets(
    occurrences: list[list[tuple[int, int, float]]],
) -> list[set[int]]:
    return [{int(note_id) for note_id, _, _ in row if int(note_id) != 0} for row in occurrences]


def _cooccurrence_rate_for_contexts(
    contexts: list[tuple[int, int]],
    perfume_note_sets: list[set[int]],
    vocab_size: int,
) -> np.ndarray:
    rates = np.zeros(vocab_size, dtype=np.float64)
    perfume_indices = {int(perfume_idx) for perfume_idx, _ in contexts}
    for perfume_idx in perfume_indices:
        for note_id in perfume_note_sets[perfume_idx]:
            rates[note_id] += 1.0
    return rates / max(len(perfume_indices), 1)


def _layer_filter_id(layer: str | None) -> int | None:
    if layer is None:
        return None
    normalized = str(layer).strip().lower()
    aliases = {"middle": "heart", "coeur": "heart", "fond": "base", "tete": "top"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in LAYER_IDS:
        raise ValueError("same_layer must be one of: top, heart, base")
    return int(LAYER_IDS[normalized])


def _filter_contexts_by_layer(
    contexts: list[tuple[int, int]],
    occurrences: list[list[tuple[int, int, float]]],
    layer_id: int,
) -> list[tuple[int, int]]:
    return [
        context
        for context in contexts
        if int(occurrences[context[0]][context[1]][1]) == int(layer_id)
    ]


def _sample_contexts(
    contexts: list[tuple[int, int]],
    max_contexts: int,
    seed: int,
) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    sampled = rng.choice(len(contexts), size=max_contexts, replace=False)
    return [contexts[int(idx)] for idx in np.sort(sampled)]


def _mean_mask_probabilities(
    model: Any,
    contexts: list[tuple[int, int]],
    occurrences: list[list[tuple[int, int, float]]],
    vocab_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, int]:
    probability_sum = np.zeros(vocab_size, dtype=np.float64)
    context_count = 0
    for start in range(0, len(contexts), batch_size):
        batch_contexts = contexts[start : start + batch_size]
        batch = _collate_substitution_contexts(batch_contexts, occurrences, device)
        with torch.no_grad():
            logits = model.predict_masked_occurrences(
                batch["note_ids"],
                batch["layer_ids"],
                batch["weights"],
                batch["mask"],
                batch["masked_occurrence_mask"],
            )
            probabilities = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        probability_sum += probabilities.sum(axis=0)
        context_count += probabilities.shape[0]
    return probability_sum / max(context_count, 1), context_count

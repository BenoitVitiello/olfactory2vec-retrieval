"""Command line interface for the Olfactory2Vec MVP."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from olfactory2vec.config import DEFAULT_DATA_PATH, DEFAULT_EMBEDDINGS_DIR, DEFAULT_OUTPUT_DIR
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.vocabulary import NoteVocabulary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="olfactory2vec")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect the local perfume CSV")
    inspect_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    inspect_parser.add_argument("--min-freq", type=int, default=3)
    inspect_parser.set_defaults(func=cmd_inspect)

    train_parser = subparsers.add_parser("train", help="Train the masked-note model")
    train_parser.add_argument("--config", default=None, help="YAML config for advanced training")
    train_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--embedding-dim", type=int, default=64)
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--min-freq", type=int, default=3)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--device", default="auto")
    train_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    train_parser.add_argument("--model-type", choices=("mean", "transformer"), default="mean")
    train_parser.add_argument(
        "--attention-mode",
        choices=("full", "olfactory_causal"),
        default="olfactory_causal",
    )
    train_parser.add_argument("--num-heads", type=int, default=4)
    train_parser.add_argument("--num-layers", type=int, default=2)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--early-stopping-patience", type=int, default=0)
    train_parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    train_parser.add_argument("--contrastive-weight", type=float, default=0.0)
    train_parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    train_parser.set_defaults(func=cmd_train)

    note2vec_parser = subparsers.add_parser(
        "train-note2vec",
        help="Train skip-gram note embeddings with optional perfume-pair supervision",
    )
    note2vec_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    note2vec_parser.add_argument("--pairs", default="data/perfume_similarity_pairs.csv")
    note2vec_parser.add_argument("--epochs", type=int, default=10)
    note2vec_parser.add_argument("--embedding-dim", type=int, default=128)
    note2vec_parser.add_argument("--batch-size", type=int, default=2048)
    note2vec_parser.add_argument("--min-freq", type=int, default=3)
    note2vec_parser.add_argument("--learning-rate", type=float, default=2e-3)
    note2vec_parser.add_argument("--negative-samples", type=int, default=10)
    note2vec_parser.add_argument("--max-pairs-per-perfume", type=int, default=120)
    note2vec_parser.add_argument("--pair-weight", type=float, default=1.0)
    note2vec_parser.add_argument("--pair-batch-size", type=int, default=32)
    note2vec_parser.add_argument("--pair-negative-samples", type=int, default=16)
    note2vec_parser.add_argument("--pair-temperature", type=float, default=0.12)
    note2vec_parser.add_argument("--seed", type=int, default=42)
    note2vec_parser.add_argument("--device", default="auto")
    note2vec_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    note2vec_parser.set_defaults(func=cmd_train_note2vec)

    graph_parser = subparsers.add_parser(
        "train-graph-transformer",
        help="Train Version 1: graph-augmented Transformer from user similarity votes",
    )
    _add_perceptual_training_args(graph_parser)
    graph_parser.set_defaults(func=cmd_train_graph_transformer)

    topology_parser = subparsers.add_parser(
        "train-topology-transformer",
        help="Train Version 2: note-topology Transformer from empirical vote distances",
    )
    _add_perceptual_training_args(topology_parser)
    topology_parser.set_defaults(func=cmd_train_topology_transformer)

    contextual_parser = subparsers.add_parser(
        "train-contextual-transformer",
        help="Train NLP-style contextual note Transformer from empirical vote distances",
    )
    _add_perceptual_training_args(contextual_parser)
    contextual_parser.set_defaults(func=cmd_train_contextual_transformer)

    lm_parser = subparsers.add_parser(
        "pretrain-olfactory-lm",
        help="Pretrain the contextual Transformer with token-level masked note prediction",
    )
    lm_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    lm_parser.add_argument("--epochs", type=int, default=20)
    lm_parser.add_argument("--embedding-dim", type=int, default=128)
    lm_parser.add_argument("--batch-size", type=int, default=256)
    lm_parser.add_argument("--min-freq", type=int, default=3)
    lm_parser.add_argument("--learning-rate", type=float, default=8e-4)
    lm_parser.add_argument("--seed", type=int, default=42)
    lm_parser.add_argument("--device", default="auto")
    lm_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    lm_parser.add_argument(
        "--attention-mode",
        choices=("full", "olfactory_causal"),
        default="olfactory_causal",
    )
    lm_parser.add_argument("--num-heads", type=int, default=4)
    lm_parser.add_argument("--num-layers", type=int, default=2)
    lm_parser.add_argument("--dropout", type=float, default=0.1)
    lm_parser.add_argument("--masks-per-perfume", type=int, default=1)
    lm_parser.add_argument("--context-negative-weight", type=float, default=0.2)
    lm_parser.add_argument("--context-negative-margin", type=float, default=1.0)
    lm_parser.add_argument("--replaced-note-weight", type=float, default=0.2)
    lm_parser.add_argument("--replacement-context-probability", type=float, default=0.7)
    lm_parser.add_argument("--early-stopping-patience", type=int, default=5)
    lm_parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    lm_parser.add_argument("--no-export", action="store_true")
    lm_parser.set_defaults(func=cmd_pretrain_olfactory_lm)

    embed_parser = subparsers.add_parser("embed", help="Export perfume and note embeddings")
    embed_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    embed_parser.add_argument("--batch-size", type=int, default=512)
    embed_parser.add_argument("--device", default="auto")
    embed_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    embed_parser.set_defaults(func=cmd_embed)

    search_notes_parser = subparsers.add_parser("search-notes", help="Search perfumes by note query")
    search_notes_parser.add_argument("query")
    search_notes_parser.add_argument("--top-k", type=int, default=10)
    search_notes_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    search_notes_parser.add_argument("--rating-weight", type=float, default=0.0)
    search_notes_parser.add_argument("--popularity-weight", type=float, default=0.0)
    search_notes_parser.add_argument("--accord-weight", type=float, default=0.0)
    search_notes_parser.add_argument("--gender", default=None)
    search_notes_parser.set_defaults(func=cmd_search_notes)

    search_perfume_parser = subparsers.add_parser(
        "search-perfume", help="Search perfumes similar to a perfume"
    )
    search_perfume_parser.add_argument("query")
    search_perfume_parser.add_argument("--top-k", type=int, default=10)
    search_perfume_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    search_perfume_parser.add_argument("--rating-weight", type=float, default=0.0)
    search_perfume_parser.add_argument("--popularity-weight", type=float, default=0.0)
    search_perfume_parser.add_argument("--gender", default=None)
    search_perfume_parser.set_defaults(func=cmd_search_perfume)

    similar_notes_parser = subparsers.add_parser("similar-notes", help="Search notes similar to a note")
    similar_notes_parser.add_argument("note")
    similar_notes_parser.add_argument("--top-k", type=int, default=10)
    similar_notes_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    similar_notes_parser.set_defaults(func=cmd_similar_notes)

    substitute_notes_parser = subparsers.add_parser(
        "substitute-notes",
        help="Search notes that can replace a note in contextual MLM masks",
    )
    substitute_notes_parser.add_argument("note")
    substitute_notes_parser.add_argument("--top-k", type=int, default=10)
    substitute_notes_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    substitute_notes_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    substitute_notes_parser.add_argument("--batch-size", type=int, default=256)
    substitute_notes_parser.add_argument("--max-contexts", type=int, default=3000)
    substitute_notes_parser.add_argument("--prior-correction", type=float, default=0.0)
    substitute_notes_parser.add_argument("--min-frequency", type=int, default=20)
    substitute_notes_parser.add_argument("--no-bidirectional", action="store_true")
    substitute_notes_parser.add_argument("--bidirectional-candidates", type=int, default=100)
    substitute_notes_parser.add_argument("--max-reverse-contexts", type=int, default=1000)
    substitute_notes_parser.add_argument(
        "--same-layer",
        choices=("top", "heart", "base"),
        default=None,
        help="Only score substitutions from contexts where the query occurs in this layer.",
    )
    substitute_notes_parser.add_argument(
        "--candidate-absent",
        action="store_true",
        help="Rescore each candidate only in query contexts where that candidate is absent.",
    )
    substitute_notes_parser.add_argument(
        "--cooccurrence-penalty",
        type=float,
        default=0.0,
        help="Subtract a penalty for notes that often co-occur with the query.",
    )
    substitute_notes_parser.add_argument("--device", default="auto")
    substitute_notes_parser.set_defaults(func=cmd_substitute_notes)

    visualize_parser = subparsers.add_parser("visualize", help="Create 2D embedding maps")
    visualize_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    visualize_parser.add_argument("--figures-dir", default=str(DEFAULT_OUTPUT_DIR / "figures"))
    visualize_parser.set_defaults(func=cmd_visualize)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a trained checkpoint")
    evaluate_parser.add_argument("--run", default=None, help="Advanced run directory or embeddings dir")
    evaluate_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    evaluate_parser.add_argument("--batch-size", type=int, default=512)
    evaluate_parser.add_argument("--seed", type=int, default=42)
    evaluate_parser.add_argument("--device", default="auto")
    evaluate_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    evaluate_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    evaluate_parser.set_defaults(func=cmd_evaluate)

    diagnose_parser = subparsers.add_parser(
        "diagnose-space", help="Measure embedding-space distance contrast"
    )
    diagnose_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    diagnose_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    diagnose_parser.add_argument("--sample-pairs", type=int, default=100000)
    diagnose_parser.add_argument("--nn-sample", type=int, default=2000)
    diagnose_parser.add_argument("--seed", type=int, default=42)
    diagnose_parser.set_defaults(func=cmd_diagnose_space)

    family_parser = subparsers.add_parser(
        "evaluate-families", help="Run a supervised family probe if family labels exist"
    )
    family_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    family_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    family_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    family_parser.add_argument("--min-family-count", type=int, default=20)
    family_parser.add_argument("--seed", type=int, default=42)
    family_parser.set_defaults(func=cmd_evaluate_families)

    pair_eval_parser = subparsers.add_parser(
        "evaluate-pairs", help="Evaluate labeled perfume-pair ranks"
    )
    pair_eval_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    pair_eval_parser.add_argument("--pairs", default="data/perfume_similarity_pairs.csv")
    pair_eval_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    pair_eval_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    pair_eval_parser.set_defaults(func=cmd_evaluate_pairs)

    user_pair_eval_parser = subparsers.add_parser(
        "evaluate-user-pairs",
        help="Evaluate retrieval ranks against local user-vote similarity edges",
    )
    user_pair_eval_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    user_pair_eval_parser.add_argument("--pairs", required=True)
    user_pair_eval_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    user_pair_eval_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    user_pair_eval_parser.add_argument("--min-total-votes", type=float, default=1.0)
    user_pair_eval_parser.add_argument("--wilson-z", type=float, default=1.64)
    user_pair_eval_parser.add_argument(
        "--similarity-formula",
        choices=("wilson", "ratio", "ratio_confidence"),
        default="wilson",
    )
    user_pair_eval_parser.add_argument(
        "--confidence-formula",
        choices=("log", "sqrt", "bounded", "none"),
        default="log",
    )
    user_pair_eval_parser.add_argument("--confidence-tau", type=float, default=10.0)
    user_pair_eval_parser.add_argument("--augment-from-pairs", action="store_true")
    user_pair_eval_parser.add_argument(
        "--scraped-only",
        action="store_true",
        help="Evaluate only on clean scraped source perfumes with usable reminds_me signal.",
    )
    user_pair_eval_parser.add_argument("--max-scraped-perfumes", type=int, default=0)
    user_pair_eval_parser.set_defaults(func=cmd_evaluate_user_pairs)

    export_parser = subparsers.add_parser("export", help="Copy an advanced run export to a target dir")
    export_parser.add_argument("--run", required=True)
    export_parser.add_argument("--target", required=True)
    export_parser.set_defaults(func=cmd_export)

    validate_export_parser = subparsers.add_parser(
        "validate-export",
        help="Validate the stable embedding export consumed by the web app",
    )
    validate_export_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    validate_export_parser.add_argument("--expected-dim", type=int, default=None)
    validate_export_parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write export_manifest.json after validation.",
    )
    validate_export_parser.set_defaults(func=cmd_validate_export)

    perception_parser = subparsers.add_parser(
        "perception-research",
        help="Run the perception-oriented model suite, evaluation, and versioned export",
    )
    perception_parser.add_argument(
        "--config",
        default="configs/ml/perception_research.yaml",
        help="YAML/JSON config for the perception research pipeline",
    )
    perception_parser.set_defaults(func=cmd_perception_research)

    smoke_parser = subparsers.add_parser("smoke-test", help="Run a fast end-to-end ML smoke check")
    smoke_parser.add_argument("--config", default="ml/debug.yaml")
    smoke_parser.set_defaults(func=cmd_smoke_test)

    return parser


def cmd_inspect(args: argparse.Namespace) -> None:
    raw_df = load_perfume_csv(args.data)
    df = preprocess_perfumes(raw_df)
    vocab = NoteVocabulary.build(df, min_freq=args.min_freq)
    note_counts = _note_counts(df)

    print(f"perfumes: {len(df):,}")
    print(f"brands: {df['brand'].replace('', None).nunique(dropna=True):,}")
    print(f"unique notes: {len(note_counts):,}")
    print(f"vocabulary size at min_freq={args.min_freq}: {len(vocab):,}")

    print("\ntop 30 notes:")
    for note, count in note_counts.most_common(30):
        print(f"  {note}: {count}")

    print("\nmissing values:")
    missing = raw_df.isna().sum().sort_values(ascending=False)
    for column, count in missing.items():
        if int(count) > 0:
            print(f"  {column}: {int(count)}")
    if not (missing > 0).any():
        print("  none")

    print("\nexamples:")
    for _, row in df.head(3).iterrows():
        print(f"  [{row['perfume_id']}] {row['brand']} - {row['perfume_name']}")
        print(f"    top: {', '.join(row['top_notes'])}")
        print(f"    heart: {', '.join(row['heart_notes'])}")
        print(f"    base: {', '.join(row['base_notes'])}")


def cmd_train(args: argparse.Namespace) -> None:
    if args.config:
        from olfactory2vec.advanced_train import train_from_config

        result = train_from_config(args.config)
        print(f"saved run: {result['run_dir']}")
        print(f"saved embeddings: {result['embeddings_dir']}")
        print(f"saved evaluation report: {result['evaluation_report']}")
        for component in result.get("components", []):
            print(f"component: {component.get('name')} weight={component.get('weight')}")
        return

    from olfactory2vec.train import TrainConfig, train_model

    config = TrainConfig(
        data_path=args.data,
        output_dir=args.output_dir,
        min_freq=args.min_freq,
        embedding_dim=args.embedding_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
        model_type=args.model_type,
        attention_mode=args.attention_mode,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        contrastive_weight=args.contrastive_weight,
        contrastive_temperature=args.contrastive_temperature,
    )
    _, vocab, metrics = train_model(config)
    print(f"saved model: {Path(args.output_dir) / 'embeddings' / 'model.pt'}")
    print(f"saved vocabulary: {Path(args.output_dir) / 'embeddings' / 'vocab.json'}")
    print(f"saved metrics: {Path(args.output_dir) / 'reports' / 'training_metrics.csv'}")
    print(f"vocabulary size: {len(vocab):,}")
    print(f"final train loss: {metrics.iloc[-1]['train_loss']:.4f}")
    print(f"model type: {args.model_type}")


def cmd_train_note2vec(args: argparse.Namespace) -> None:
    from olfactory2vec.note2vec import Note2VecConfig, train_note2vec

    pairs_path = Path(args.pairs)
    config = Note2VecConfig(
        data_path=args.data,
        output_dir=args.output_dir,
        pairs_path=pairs_path if pairs_path.exists() else None,
        min_freq=args.min_freq,
        embedding_dim=args.embedding_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        negative_samples=args.negative_samples,
        max_pairs_per_perfume=args.max_pairs_per_perfume,
        pair_weight=args.pair_weight,
        pair_batch_size=args.pair_batch_size,
        pair_negative_samples=args.pair_negative_samples,
        pair_temperature=args.pair_temperature,
        seed=args.seed,
        device=args.device,
    )
    _, vocab, metrics = train_note2vec(config)
    print(f"saved model: {Path(args.output_dir) / 'embeddings' / 'model.pt'}")
    print(f"saved vocabulary: {Path(args.output_dir) / 'embeddings' / 'vocab.json'}")
    print(f"saved note2vec metrics: {Path(args.output_dir) / 'reports' / 'note2vec_training_metrics.csv'}")
    print(f"vocabulary size: {len(vocab):,}")
    print(f"final loss: {metrics.iloc[-1]['loss']:.4f}")
    print("model type: note2vec")


def cmd_train_graph_transformer(args: argparse.Namespace) -> None:
    from olfactory2vec.perceptual import PerceptualTrainingConfig, train_graph_transformer

    config = _perceptual_config_from_args(args)
    _, vocab, metrics = train_graph_transformer(config)
    _print_perceptual_training_summary(args, vocab, metrics, "graph_transformer")


def cmd_train_topology_transformer(args: argparse.Namespace) -> None:
    from olfactory2vec.perceptual import PerceptualTrainingConfig, train_topology_transformer

    config = _perceptual_config_from_args(args)
    _, vocab, metrics = train_topology_transformer(config)
    _print_perceptual_training_summary(args, vocab, metrics, "topology_transformer")


def cmd_train_contextual_transformer(args: argparse.Namespace) -> None:
    from olfactory2vec.perceptual import PerceptualTrainingConfig, train_contextual_transformer

    config = _perceptual_config_from_args(args)
    _, vocab, metrics = train_contextual_transformer(config)
    _print_perceptual_training_summary(args, vocab, metrics, "contextual_transformer")


def cmd_pretrain_olfactory_lm(args: argparse.Namespace) -> None:
    from olfactory2vec.language_model import OlfactoryLMConfig, train_olfactory_language_model

    config = OlfactoryLMConfig(
        data_path=args.data,
        output_dir=args.output_dir,
        min_freq=args.min_freq,
        embedding_dim=args.embedding_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
        attention_mode=args.attention_mode,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        masks_per_perfume=args.masks_per_perfume,
        context_negative_weight=args.context_negative_weight,
        context_negative_margin=args.context_negative_margin,
        replaced_note_weight=args.replaced_note_weight,
        replacement_context_probability=args.replacement_context_probability,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        export_after_training=not args.no_export,
    )
    _, vocab, metrics = train_olfactory_language_model(config)
    print(f"saved model: {Path(args.output_dir) / 'embeddings' / 'model.pt'}")
    print(f"saved vocabulary: {Path(args.output_dir) / 'embeddings' / 'vocab.json'}")
    print(f"saved metrics: {Path(args.output_dir) / 'reports' / 'olfactory_lm_training_metrics.csv'}")
    print(f"vocabulary size: {len(vocab):,}")
    print(f"final train loss: {metrics.iloc[-1]['train_loss']:.4f}")
    print("model type: contextual_transformer pretraining")


def cmd_embed(args: argparse.Namespace) -> None:
    from olfactory2vec.embed import export_embeddings

    perfume_embeddings, note_embeddings = export_embeddings(
        data_path=args.data,
        embeddings_dir=args.embeddings_dir,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(f"saved perfume embeddings: {Path(args.embeddings_dir) / 'perfume_embeddings.npy'}")
    print(f"saved note embeddings: {Path(args.embeddings_dir) / 'note_embeddings.npy'}")
    print(f"perfume embeddings shape: {perfume_embeddings.shape}")
    print(f"note embeddings shape: {note_embeddings.shape}")


def cmd_search_notes(args: argparse.Namespace) -> None:
    from olfactory2vec.search import search_by_notes

    results = search_by_notes(
        args.query,
        top_k=args.top_k,
        embeddings_dir=args.embeddings_dir,
        rating_weight=args.rating_weight,
        popularity_weight=args.popularity_weight,
        accord_weight=args.accord_weight,
        gender=args.gender,
    )
    _print_perfume_results(results)


def cmd_search_perfume(args: argparse.Namespace) -> None:
    from olfactory2vec.search import search_by_perfume

    results = search_by_perfume(
        args.query,
        top_k=args.top_k,
        embeddings_dir=args.embeddings_dir,
        rating_weight=args.rating_weight,
        popularity_weight=args.popularity_weight,
        gender=args.gender,
    )
    _print_perfume_results(results)


def cmd_similar_notes(args: argparse.Namespace) -> None:
    from olfactory2vec.search import search_similar_notes

    results = search_similar_notes(args.note, top_k=args.top_k, embeddings_dir=args.embeddings_dir)
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank:>2}. {result['note']:<28} "
            f"score={result['score']:.3f} freq={result['frequency']}"
        )


def cmd_substitute_notes(args: argparse.Namespace) -> None:
    from olfactory2vec.search import search_substitute_notes

    results = search_substitute_notes(
        args.note,
        top_k=args.top_k,
        data_path=args.data,
        embeddings_dir=args.embeddings_dir,
        batch_size=args.batch_size,
        max_contexts=args.max_contexts,
        prior_correction=args.prior_correction,
        min_frequency=args.min_frequency,
        bidirectional=not args.no_bidirectional,
        bidirectional_candidates=args.bidirectional_candidates,
        max_reverse_contexts=args.max_reverse_contexts,
        same_layer=args.same_layer,
        candidate_absent=args.candidate_absent,
        cooccurrence_penalty=args.cooccurrence_penalty,
        device=args.device,
    )
    for rank, result in enumerate(results, start=1):
        reverse = result.get("reverse_probability")
        reverse_text = "" if reverse == "" else f" rev={float(reverse):.5f}"
        print(
            f"{rank:>2}. {result['note']:<28} "
            f"score={result['score']:.4f} prob={result['probability']:.5f} "
            f"{reverse_text} freq={result['frequency']} "
            f"cooc={float(result.get('cooccurrence_rate', 0.0)):.3f} "
            f"contexts={result['contexts']}"
        )


def cmd_visualize(args: argparse.Namespace) -> None:
    from olfactory2vec.visualize import visualize_embeddings

    notes_path, perfumes_path = visualize_embeddings(
        embeddings_dir=args.embeddings_dir,
        figures_dir=args.figures_dir,
    )
    print(f"saved notes map: {notes_path}")
    print(f"saved perfumes map: {perfumes_path}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    if args.run:
        from olfactory2vec.advanced_evaluate import evaluate_run

        metrics, report_path = evaluate_run(
            run=args.run,
            output_dir=Path(args.output_dir) / "reports" if args.output_dir else None,
            top_k=10,
            seed=args.seed,
        )
        print(f"saved evaluation report: {report_path}")
        print(f"note_sanity_hit_rate: {metrics['note_sanity'].get('hit_rate', 0):.4f}")
        print(
            "retrieval_mean_note_jaccard: "
            f"{metrics['perfume_retrieval'].get('mean_topk_note_jaccard', 0):.4f}"
        )
        return

    from olfactory2vec.evaluate import evaluate_model

    metrics, report_path, metrics_path = evaluate_model(
        data_path=args.data,
        output_dir=args.output_dir,
        embeddings_dir=args.embeddings_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )
    print(f"saved evaluation report: {report_path}")
    print(f"saved evaluation metrics: {metrics_path}")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


def cmd_diagnose_space(args: argparse.Namespace) -> None:
    from olfactory2vec.diagnostics import diagnose_embedding_space

    metrics, metrics_path, figure_path = diagnose_embedding_space(
        embeddings_dir=args.embeddings_dir,
        output_dir=args.output_dir,
        sample_pairs=args.sample_pairs,
        nn_sample=args.nn_sample,
        seed=args.seed,
    )
    print(f"saved distance metrics: {metrics_path}")
    print(f"saved distance figure: {figure_path}")
    print(metrics.to_string(index=False))


def cmd_evaluate_families(args: argparse.Namespace) -> None:
    from olfactory2vec.diagnostics import evaluate_family_probe

    result, report_path = evaluate_family_probe(
        data_path=args.data,
        embeddings_dir=args.embeddings_dir,
        output_dir=args.output_dir,
        min_family_count=args.min_family_count,
        seed=args.seed,
    )
    print(f"saved family report: {report_path}")
    for key, value in result.items():
        print(f"{key}: {value}")


def cmd_evaluate_pairs(args: argparse.Namespace) -> None:
    from olfactory2vec.note2vec import evaluate_similarity_pairs

    output_dir = Path(args.output_dir)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report = evaluate_similarity_pairs(
        pairs_path=args.pairs,
        embeddings_dir=args.embeddings_dir,
        data_path=args.data,
    )
    report_path = reports_dir / "pair_similarity_report.csv"
    report.to_csv(report_path, index=False)
    print(f"saved pair report: {report_path}")
    if report.empty:
        print("no resolved pairs")
    else:
        print(report.to_string(index=False))


def cmd_evaluate_user_pairs(args: argparse.Namespace) -> None:
    from olfactory2vec.perceptual import evaluate_user_similarity_pairs

    metrics, report_path, metrics_path = evaluate_user_similarity_pairs(
        data_path=args.data,
        pairs_path=args.pairs,
        embeddings_dir=args.embeddings_dir,
        output_dir=args.output_dir,
        min_total_votes=args.min_total_votes,
        wilson_z=args.wilson_z,
        similarity_formula=args.similarity_formula,
        confidence_formula=args.confidence_formula,
        confidence_tau=args.confidence_tau,
        augment_from_pairs=args.augment_from_pairs,
        scraped_only=args.scraped_only,
        max_scraped_perfumes=args.max_scraped_perfumes,
    )
    print(f"saved user-pair report: {report_path}")
    print(f"saved user-pair metrics: {metrics_path}")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


def cmd_export(args: argparse.Namespace) -> None:
    from olfactory2vec.advanced_export import copy_embedding_export

    target = copy_embedding_export(args.run, args.target)
    print(f"exported embeddings: {target}")


def cmd_validate_export(args: argparse.Namespace) -> None:
    from olfactory2vec.advanced_export import validate_embedding_export, write_export_manifest

    result = validate_embedding_export(args.embeddings_dir, expected_dim=args.expected_dim)
    print(f"valid export: {result['embeddings_dir']}")
    print(f"perfumes: {result['perfume_count']:,}")
    print(f"notes: {result['note_count']:,}")
    print(f"embedding_dim: {result['embedding_dim']}")
    if args.write_manifest:
        manifest_path = write_export_manifest(args.embeddings_dir, expected_dim=args.expected_dim)
        print(f"manifest: {manifest_path}")


def cmd_perception_research(args: argparse.Namespace) -> None:
    from olfactory2vec.perception import run_perception_research

    result = run_perception_research(args.config)
    print(f"saved perception run: {result['output_dir']}")
    print(f"best model: {result['best_model']}")
    print(f"best export: {result['best_export']['best_model']}")
    print(f"comparison: {result['comparison_csv']}")
    print(f"report: {result['report']}")


def cmd_smoke_test(args: argparse.Namespace) -> None:
    from olfactory2vec.advanced_train import smoke_test

    result = smoke_test(args.config)
    print(f"smoke test ok: {result['run_dir']}")
    print(f"embeddings: {result['embeddings_dir']}")
    print(f"evaluation: {result['evaluation_report']}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except ModuleNotFoundError as exc:
        print(
            f"error: missing Python dependency '{exc.name}'. Run `pip install -r requirements.txt`.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _note_counts(df) -> Counter[str]:
    counts: Counter[str] = Counter()
    for column in ("top_notes", "heart_notes", "base_notes"):
        for notes in df[column]:
            counts.update(notes or [])
    return counts


def _print_perfume_results(results: list[dict[str, Any]]) -> None:
    if not results:
        print("no results")
        return

    for rank, result in enumerate(results, start=1):
        name = _clip(str(result["perfume_name"]), 44)
        brand = _clip(str(result["brand"]), 24)
        year = _format_year(result.get("year"))
        gender = result.get("gender") or ""
        rating = _format_number(result.get("rating_value"), decimals=2)
        print(
            f"{rank:>2}. {brand:<24} {name:<44} "
            f"score={result['score']:.3f} year={year} gender={gender} rating={rating}"
        )
        print(f"    top: {_clip(str(result.get('top_notes', '')), 110)}")
        print(f"    heart: {_clip(str(result.get('heart_notes', '')), 110)}")
        print(f"    base: {_clip(str(result.get('base_notes', '')), 110)}")


def _clip(text: str, max_len: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _format_year(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "" if value is None else str(value)
    if number != number:
        return ""
    return str(int(number)) if number.is_integer() else str(value)


def _format_number(value: object, decimals: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "" if value is None else str(value)
    if number != number:
        return ""
    return f"{number:.{decimals}f}"


def _add_perceptual_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--attention-mode",
        choices=("full", "olfactory_causal"),
        default="olfactory_causal",
    )
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--min-total-votes", type=float, default=1.0)
    parser.add_argument("--wilson-z", type=float, default=1.64)
    parser.add_argument(
        "--similarity-formula",
        choices=("wilson", "ratio", "ratio_confidence"),
        default="wilson",
        help="Vote-to-similarity target: conservative Wilson, raw ratio, or ratio damped by vote count.",
    )
    parser.add_argument(
        "--confidence-formula",
        choices=("log", "sqrt", "bounded", "none"),
        default="log",
        help="Training weight attached to total vote count.",
    )
    parser.add_argument("--confidence-tau", type=float, default=10.0)
    parser.add_argument("--distance-weight", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=0.5)
    parser.add_argument("--user-negative-weight", type=float, default=0.5)
    parser.add_argument("--negative-threshold", type=float, default=0.25)
    parser.add_argument("--negative-min-votes-no", type=float, default=3.0)
    parser.add_argument("--negative-margin", type=float, default=0.05)
    parser.add_argument("--negative-temperature", type=float, default=0.12)
    parser.add_argument("--masked-note-weight", type=float, default=0.2)
    parser.add_argument("--graph-regularization-weight", type=float, default=0.2)
    parser.add_argument("--note-cooccurrence-weight", type=float, default=0.0)
    parser.add_argument("--note-substitution-weight", type=float, default=0.2)
    parser.add_argument(
        "--hard-negatives-path",
        default=None,
        help="CSV produced by olfactory2vec.training.mine_hard_negatives.",
    )
    parser.add_argument(
        "--hard-negative-weight",
        type=float,
        default=0.0,
        help="Weight for mined hard-negative ranking loss.",
    )
    parser.add_argument("--hard-negative-margin", type=float, default=0.15)
    parser.add_argument("--hard-negative-temperature", type=float, default=0.12)
    parser.add_argument("--hard-negative-samples", type=int, default=4)
    parser.add_argument(
        "--explicit-negative-multiplier",
        type=float,
        default=2.0,
        help="Extra weight multiplier for explicit community negative examples.",
    )
    parser.add_argument(
        "--popularity-debiasing",
        action="store_true",
        help="Down-weight high-degree perfume-pair edges during supervised training.",
    )
    parser.add_argument(
        "--alignment-weight",
        type=float,
        default=0.0,
        help="Weight for preserving the initialized perfume geometry during fine-tuning.",
    )
    parser.add_argument(
        "--checkpoint-metric",
        default="val_loss",
        help="Validation metric used for best-checkpoint selection, e.g. val_weighted_ndcg_at_10.",
    )
    parser.add_argument(
        "--validation-ranking-max-edges",
        type=int,
        default=2000,
        help="Maximum positive validation edges used for in-epoch retrieval ranking.",
    )
    parser.add_argument(
        "--contextual-alignment-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for aligning contextual note occurrence embeddings across "
            "user-similar perfumes."
        ),
    )
    parser.add_argument(
        "--contextual-transport-weight",
        type=float,
        default=0.0,
        help="Weight for Sinkhorn optimal-transport alignment of contextual note tokens.",
    )
    parser.add_argument("--transport-epsilon", type=float, default=0.08)
    parser.add_argument("--transport-iterations", type=int, default=20)
    parser.add_argument("--transport-layer-mismatch-penalty", type=float, default=0.15)
    parser.add_argument("--transport-companion-penalty", type=float, default=0.25)
    parser.add_argument("--context-negative-weight", type=float, default=0.0)
    parser.add_argument("--context-negative-margin", type=float, default=1.0)
    parser.add_argument("--replaced-note-weight", type=float, default=0.0)
    parser.add_argument("--replacement-context-probability", type=float, default=0.7)
    parser.add_argument(
        "--augment-from-pairs",
        action="store_true",
        help="Append locally scraped perfumes with usable pyramids from --pairs before training.",
    )
    parser.add_argument(
        "--train-scraped-only",
        action="store_true",
        help="Train only on clean scraped source perfumes with usable reminds_me signal.",
    )
    parser.add_argument(
        "--max-scraped-perfumes",
        type=int,
        default=0,
        help="Limit --train-scraped-only to the top N scraped perfumes by vote signal; 0 keeps all.",
    )
    parser.add_argument(
        "--substitution-cooccurrence-max-rate",
        type=float,
        default=1.0,
        help=(
            "When <1, ignore note-substitution matches between notes that co-occur "
            "above this rate; useful to separate companions from substitutes."
        ),
    )
    parser.add_argument("--note-uniformity-weight", type=float, default=0.05)
    parser.add_argument("--perfume-uniformity-weight", type=float, default=0.02)
    parser.add_argument("--negative-samples", type=int, default=8)
    parser.add_argument("--note-negative-samples", type=int, default=16)
    parser.add_argument("--note-pairs-per-batch", type=int, default=512)
    parser.add_argument("--ranking-temperature", type=float, default=0.12)
    parser.add_argument("--note-temperature", type=float, default=0.08)
    parser.add_argument("--positive-threshold", type=float, default=0.5)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Initialize from a compatible checkpoint before vote fine-tuning.",
    )
    parser.add_argument("--no-export", action="store_true")


def _perceptual_config_from_args(args: argparse.Namespace):
    from olfactory2vec.perceptual import PerceptualTrainingConfig

    return PerceptualTrainingConfig(
        data_path=args.data,
        pairs_path=args.pairs,
        output_dir=args.output_dir,
        min_freq=args.min_freq,
        embedding_dim=args.embedding_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
        attention_mode=args.attention_mode,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        min_total_votes=args.min_total_votes,
        wilson_z=args.wilson_z,
        similarity_formula=args.similarity_formula,
        confidence_formula=args.confidence_formula,
        confidence_tau=args.confidence_tau,
        distance_weight=args.distance_weight,
        ranking_weight=args.ranking_weight,
        user_negative_weight=args.user_negative_weight,
        negative_threshold=args.negative_threshold,
        negative_min_votes_no=args.negative_min_votes_no,
        negative_margin=args.negative_margin,
        negative_temperature=args.negative_temperature,
        masked_note_weight=args.masked_note_weight,
        graph_regularization_weight=args.graph_regularization_weight,
        note_cooccurrence_weight=args.note_cooccurrence_weight,
        note_substitution_weight=args.note_substitution_weight,
        hard_negatives_path=args.hard_negatives_path,
        hard_negative_weight=args.hard_negative_weight,
        hard_negative_margin=args.hard_negative_margin,
        hard_negative_temperature=args.hard_negative_temperature,
        hard_negative_samples=args.hard_negative_samples,
        explicit_negative_multiplier=args.explicit_negative_multiplier,
        popularity_debiasing=args.popularity_debiasing,
        alignment_weight=args.alignment_weight,
        checkpoint_metric=args.checkpoint_metric,
        validation_ranking_max_edges=args.validation_ranking_max_edges,
        contextual_alignment_weight=args.contextual_alignment_weight,
        contextual_transport_weight=args.contextual_transport_weight,
        transport_epsilon=args.transport_epsilon,
        transport_iterations=args.transport_iterations,
        transport_layer_mismatch_penalty=args.transport_layer_mismatch_penalty,
        transport_companion_penalty=args.transport_companion_penalty,
        context_negative_weight=args.context_negative_weight,
        context_negative_margin=args.context_negative_margin,
        replaced_note_weight=args.replaced_note_weight,
        replacement_context_probability=args.replacement_context_probability,
        note_uniformity_weight=args.note_uniformity_weight,
        perfume_uniformity_weight=args.perfume_uniformity_weight,
        negative_samples=args.negative_samples,
        note_negative_samples=args.note_negative_samples,
        note_pairs_per_batch=args.note_pairs_per_batch,
        ranking_temperature=args.ranking_temperature,
        note_temperature=args.note_temperature,
        positive_threshold=args.positive_threshold,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        export_after_training=not args.no_export,
        init_checkpoint=args.init_checkpoint,
        augment_from_pairs=args.augment_from_pairs,
        substitution_cooccurrence_max_rate=args.substitution_cooccurrence_max_rate,
        train_scraped_only=args.train_scraped_only,
        max_scraped_perfumes=args.max_scraped_perfumes,
    )


def _print_perceptual_training_summary(
    args: argparse.Namespace,
    vocab: NoteVocabulary,
    metrics,
    model_type: str,
) -> None:
    metrics_path = Path(args.output_dir) / "reports" / f"{model_type}_training_metrics.csv"
    print(f"saved model: {Path(args.output_dir) / 'embeddings' / 'model.pt'}")
    print(f"saved vocabulary: {Path(args.output_dir) / 'embeddings' / 'vocab.json'}")
    print(f"saved metrics: {metrics_path}")
    print(f"vocabulary size: {len(vocab):,}")
    print(f"final train loss: {metrics.iloc[-1]['train_loss']:.4f}")
    print(f"model type: {model_type}")


if __name__ == "__main__":
    main()

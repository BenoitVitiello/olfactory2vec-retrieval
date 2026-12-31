"""Validate the stable Olfactory2Vec embedding export contract."""

from __future__ import annotations

import argparse

from olfactory2vec.advanced_export import validate_embedding_export, write_export_manifest


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = validate_embedding_export(args.embeddings_dir, expected_dim=args.expected_dim)
    print(f"valid export: {result['embeddings_dir']}")
    print(f"perfumes: {result['perfume_count']:,}")
    print(f"notes: {result['note_count']:,}")
    print(f"embedding_dim: {result['embedding_dim']}")
    if args.write_manifest:
        manifest_path = write_export_manifest(args.embeddings_dir, expected_dim=args.expected_dim)
        print(f"manifest: {manifest_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--expected-dim", type=int, default=None)
    parser.add_argument("--write-manifest", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()

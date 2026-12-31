# Serving Layer

This package contains reusable product-facing logic for perfume exploration.

It is intentionally separate from `web/`:

- `olfactory2vec.serving` owns catalog loading, metadata normalization, filters, note queries, and similarity ranking.
- `web/` owns FastAPI routes, Jinja templates, static assets, and HTTP concerns.
- `olfactory2vec` root modules such as `model.py`, `train.py`, `embed.py`, `search.py`, and `perceptual.py` remain the ML/research foundation.

Future production adapters should be added here before they are exposed through the web app:

- database-backed catalog repositories,
- vector index adapters such as NumPy, pgvector, FAISS, or Qdrant,
- configurable note-family matching,
- cached embedding projection pipelines for visual exploration,
- recommendation-service composition,
- price and article service boundaries.

Current modules:

- `perfume_service.py`: product-facing facade used by FastAPI.
- `embedding_projection.py`: deterministic PCA projection helper for embedding-space visualizations.
- `vector_index.py`: exported embedding artifact loading and vector ranking primitives.
- `note_matching.py`: configurable family/synonym note matching for non-vector note exploration.
- `text.py`: shared formatting and search-text normalization helpers.
- `price_service.py`: local-first price offers, summary ranking, and retailer adapter stubs.
- `product_services.py`: article service boundaries and compatibility exports.
- `legacy_search_service.py`: older embedding search service kept outside `web/` for compatibility.

"""Perception-oriented research pipeline for Olfactory2Vec.

The modules in this package use local note-pyramid metadata and local
community-similarity edges. They do not scrape, download, or assume sensory
panel, formula-level, molecular, concentration, or drydown data.
"""

from olfactory2vec.perception.pipeline import run_perception_research

__all__ = ["run_perception_research"]

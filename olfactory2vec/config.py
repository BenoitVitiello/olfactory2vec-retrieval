"""Project defaults and shared constants."""

from pathlib import Path


def _find_project_root() -> Path:
    """Find the repository root for both flat and src-based package layouts."""

    package_file = Path(__file__).resolve()
    for parent in package_file.parents:
        has_package = (parent / "olfactory2vec").exists() or (parent / "src" / "olfactory2vec").exists()
        if (parent / ".git").exists() and has_package:
            return parent
        if (parent / "README.md").exists() and has_package:
            return parent
    return package_file.parents[2] if package_file.parents[1].name == "src" else package_file.parents[1]


PROJECT_ROOT = _find_project_root()

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "fra_cleaned.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_EMBEDDINGS_DIR = DEFAULT_OUTPUT_DIR / "embeddings"
DEFAULT_FIGURES_DIR = DEFAULT_OUTPUT_DIR / "figures"
DEFAULT_REPORTS_DIR = DEFAULT_OUTPUT_DIR / "reports"
DEFAULT_NOTE_ALIASES_PATH = PROJECT_ROOT / "data" / "note_aliases.json"

NOTE_COLUMNS = ("top_notes", "heart_notes", "base_notes")
ACCORD_COLUMNS = ("mainaccord1", "mainaccord2", "mainaccord3", "mainaccord4", "mainaccord5")

LAYER_IDS = {"top": 0, "heart": 1, "base": 2}
LAYER_COLUMNS = {"top": "top_notes", "heart": "heart_notes", "base": "base_notes"}
LAYER_WEIGHTS = {"top": 1.0, "heart": 1.2, "base": 1.4}

UNK_TOKEN = "<unk>"

"""Olfactory label normalization and coarse family taxonomy.

The mappings here are intentionally conservative: exact misspellings and
language variants are merged, while meaningful subtypes such as ``sicilian
lemon`` and ``lemon blossom`` remain separate unless the caller asks only for a
family/group label.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

try:  # pandas is a project dependency, but keep this module importable in isolation.
    import pandas as pd
except Exception:  # pragma: no cover - defensive fallback
    pd = None  # type: ignore[assignment]


DASH_TRANSLATION = str.maketrans({chr(codepoint): "-" for codepoint in range(0x2010, 0x2016)})
DASH_TRANSLATION.update(str.maketrans({chr(0x2212): "-"}))

EXACT_ALIASES = {
    "agarwood (oud)": "agarwood",
    "oud": "agarwood",
    "ouhd": "agarwood",
    "aoud": "agarwood",
    "almonds": "almond",
    "ambergris": "ambergris",
    "ambrox": "ambroxan",
    "ambroxide": "ambroxan",
    "benzoin siam": "benzoin",
    "bergamot orange": "bergamot",
    "bergamote": "bergamot",
    "blond woods": "blonde woods",
    "cedar wood": "cedar",
    "cedarwood": "cedar",
    "cedre": "cedar",
    "cinammon": "cinnamon",
    "citron": "lemon",
    "citron jaune": "lemon",
    "citruses": "citrus",
    "citrus notes": "citrus",
    "clean musk": "white musk",
    "frankinsence": "frankincense",
    "jasmin": "jasmine",
    "labdanum absolute": "labdanum",
    "lily of the valley": "lily-of-the-valley",
    "muguet": "lily-of-the-valley",
    "mandarin": "mandarin orange",
    "mandarine": "mandarin orange",
    "musks": "musk",
    "oak moss": "oakmoss",
    "orris root": "orris",
    "patchouly": "patchouli",
    "pink peppercorn": "pink pepper",
    "sandal wood": "sandalwood",
    "sandalowood": "sandalwood",
    "tangerine orange": "tangerine",
    "tonka": "tonka bean",
    "vetyver": "vetiver",
    "vanila": "vanilla",
    "vanille": "vanilla",
    "vanilla husk": "vanilla",
    "black vanilla husk": "vanilla",
    "virginia cedarwood": "virginia cedar",
    "white musks": "white musk",
    "woodsy notes": "woody notes",
    "ylang ylang": "ylang-ylang",
}

FAMILY_TERMS: dict[str, set[str]] = {
    "citrus": {
        "bergamot",
        "bitter orange",
        "blood orange",
        "citron",
        "citrus",
        "grapefruit",
        "lemon",
        "lime",
        "mandarin orange",
        "neroli",
        "orange",
        "petitgrain",
        "tangerine",
        "yuzu",
    },
    "vanilla_gourmand": {
        "almond",
        "benzoin",
        "butterscotch",
        "cacao",
        "caramel",
        "chocolate",
        "coffee",
        "cotton candy",
        "honey",
        "milk",
        "praline",
        "sugar",
        "tonka bean",
        "vanilla",
    },
    "musk": {
        "ambrette",
        "clean",
        "clean musk",
        "musk",
        "skin",
        "white musk",
    },
    "woody_resin": {
        "agarwood",
        "benzoin",
        "birch",
        "blonde woods",
        "cashmere wood",
        "cedar",
        "cedarwood",
        "cypress",
        "guaiac wood",
        "incense",
        "labdanum",
        "oak",
        "olibanum",
        "patchouli",
        "pine",
        "sandalwood",
        "vetiver",
        "woody notes",
    },
    "floral": {
        "carnation",
        "freesia",
        "gardenia",
        "geranium",
        "iris",
        "jasmine",
        "lavender",
        "lily",
        "lily-of-the-valley",
        "magnolia",
        "orange blossom",
        "orris",
        "peony",
        "rose",
        "tuberose",
        "violet",
        "ylang-ylang",
    },
    "spicy": {
        "cardamom",
        "cinnamon",
        "clove",
        "coriander",
        "ginger",
        "nutmeg",
        "pepper",
        "pink pepper",
        "saffron",
        "spices",
    },
    "fresh_aromatic": {
        "aromatic notes",
        "basil",
        "clary sage",
        "eucalyptus",
        "juniper",
        "lavender",
        "mint",
        "rosemary",
        "sage",
        "thyme",
    },
    "green": {
        "fig leaf",
        "galbanum",
        "grass",
        "green apple",
        "green leaves",
        "green notes",
        "ivy",
        "tomato leaf",
        "violet leaf",
    },
    "fruity": {
        "apple",
        "apricot",
        "berries",
        "black currant",
        "cherry",
        "fig",
        "fruity notes",
        "peach",
        "pear",
        "pineapple",
        "plum",
        "raspberry",
    },
    "aquatic_marine": {
        "aquatic notes",
        "calone",
        "marine notes",
        "ozonic notes",
        "sea notes",
        "water notes",
    },
    "amber_balsamic": {
        "amber",
        "amberwood",
        "balsamic notes",
        "benzoin",
        "labdanum",
        "myrrh",
        "opoponax",
        "resins",
    },
    "smoky_leather": {
        "birch tar",
        "castoreum",
        "leather",
        "smoke",
        "suede",
        "tobacco",
    },
    "powdery": {
        "heliotrope",
        "iris",
        "musk",
        "orris",
        "powdery notes",
        "violet",
    },
}

FAMILY_PRIORITY = (
    "citrus",
    "vanilla_gourmand",
    "musk",
    "woody_resin",
    "floral",
    "spicy",
    "fresh_aromatic",
    "green",
    "fruity",
    "aquatic_marine",
    "amber_balsamic",
    "smoky_leather",
    "powdery",
)


def normalize_label(value: object, merge_aliases: bool = True) -> str:
    """Normalize one note, accord, brand, or gender label."""

    if value is None:
        return ""
    if pd is not None:
        try:
            if pd.isna(value):
                return ""
        except (TypeError, ValueError):
            pass

    text = str(value).strip().lower().translate(DASH_TRANSLATION)
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("&", " and ")
    text = re.sub(r"[/|]+", ",", text)
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"[^a-z0-9,.'()\- ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" \t\r\n,;.")
    text = _singularize_known_plural(text)
    if merge_aliases:
        text = EXACT_ALIASES.get(text, text)
    return text


def canonicalize_label(value: object) -> str:
    """Normalize and merge exact aliases."""

    return normalize_label(value, merge_aliases=True)


def family_for_term(value: object) -> str:
    """Return the best coarse olfactory family for a normalized term."""

    term = canonicalize_label(value)
    if not term:
        return "unknown"

    for family in FAMILY_PRIORITY:
        terms = FAMILY_TERMS[family]
        if term in terms:
            return family

    for family in FAMILY_PRIORITY:
        for family_term in FAMILY_TERMS[family]:
            if _contains_term(term, family_term):
                return family

    if "wood" in term or "cedar" in term:
        return "woody_resin"
    if "musk" in term or term in {"clean", "skin"}:
        return "musk"
    if "vanilla" in term or "tonka" in term or "gourmand" in term:
        return "vanilla_gourmand"
    if "flower" in term or "blossom" in term:
        return "floral"
    if "spice" in term or "pepper" in term:
        return "spicy"
    return "other"


def family_terms(family: str) -> list[str]:
    """Return canonical terms known for a family."""

    return sorted(FAMILY_TERMS.get(family, set()))


def normalize_many(values: Iterable[object], merge_aliases: bool = True) -> list[str]:
    """Normalize an iterable and drop empty labels while preserving order."""

    seen: set[str] = set()
    normalized: list[str] = []
    for value in values:
        label = normalize_label(value, merge_aliases=merge_aliases)
        if label and label not in seen:
            seen.add(label)
            normalized.append(label)
    return normalized


def _singularize_known_plural(text: str) -> str:
    known = {
        "almonds": "almond",
        "citruses": "citrus",
        "citrus notes": "citrus",
        "musks": "musk",
        "white musks": "white musk",
    }
    return known.get(text, text)


def _contains_term(text: str, candidate: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(candidate)}(?![a-z0-9])"
    return re.search(pattern, text) is not None

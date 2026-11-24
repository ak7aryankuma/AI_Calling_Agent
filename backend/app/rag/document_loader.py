"""
document_loader.py — EstateVoice AI Phase 3

Loads raw content from:
  - data/properties.json  → one Document per property
  - docs/*.md             → one Document per file

Every Document carries metadata so that chunking and retrieval
can trace results back to their source.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Internal representation
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A single piece of text with provenance metadata."""

    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.text = self.text.strip()

    def __repr__(self) -> str:
        source = self.metadata.get("source", "?")
        snippet = self.text[:60].replace("\n", " ")
        return f"Document(source={source!r}, text={snippet!r}...)"


# ---------------------------------------------------------------------------
# Path resolution helpers
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    """
    Resolve the repository root (3 levels above this file):
      backend/app/rag/document_loader.py  →  3 parents  →  backend/
      then one more                        →  repo root
    """
    return Path(__file__).resolve().parents[3]


def _data_path() -> Path:
    return _repo_root() / "data" / "properties.json"


def _docs_path() -> Path:
    return _repo_root() / "docs"


# ---------------------------------------------------------------------------
# Property loader
# ---------------------------------------------------------------------------

def _property_to_text(prop: Dict[str, Any]) -> str:
    """Convert a property record dict into a readable natural-language string."""
    lines = [
        f"Property: {prop.get('title', '')}",
        f"ID: {prop.get('property_id', '')}",
        f"Location: {prop.get('location', '')}",
        f"Type: {prop.get('property_type', '')}",
        f"Transaction: {prop.get('transaction_type', '')}",
        f"Price: AED {prop.get('price', 0):,.0f}",
        f"Bedrooms: {prop.get('bedrooms', 0)}",
        f"Bathrooms: {prop.get('bathrooms', 0)}",
        f"Size: {prop.get('size_sqft', 0):,.0f} sqft",
        f"Furnished: {'Yes' if prop.get('furnished') else 'No'}",
        f"Parking: {prop.get('parking', 0)} space(s)",
        f"Status: {prop.get('availability_status', '')}",
        f"Viewing hours: {prop.get('viewing_hours', '')}",
        f"Description: {prop.get('description', '')}",
        f"Features: {', '.join(prop.get('property_features', []))}",
        f"Amenities: {', '.join(prop.get('amenities', []))}",
    ]
    return "\n".join(lines)


def load_property_documents() -> List[Document]:
    """Load all property records and return one Document per property."""
    path = _data_path()
    if not path.exists():
        raise FileNotFoundError(f"Property dataset not found: {path}")

    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)

    docs: List[Document] = []
    for prop in raw.get("properties", []):
        text = _property_to_text(prop)
        docs.append(
            Document(
                text=text,
                metadata={
                    "source": "data/properties.json",
                    "doc_type": "property",
                    "property_id": prop.get("property_id"),
                    "location": prop.get("location"),
                    "transaction_type": prop.get("transaction_type"),
                    "property_type": prop.get("property_type"),
                    "price": prop.get("price"),
                    "bedrooms": prop.get("bedrooms"),
                    "furnished": prop.get("furnished"),
                    "availability_status": prop.get("availability_status"),
                },
            )
        )
    return docs


# ---------------------------------------------------------------------------
# Markdown document loader
# ---------------------------------------------------------------------------

# Maps filename stem → friendly doc_type tag
_DOCTYPE_MAP: Dict[str, str] = {
    "company_profile": "company_profile",
    "buying_process": "buying_process",
    "rental_process": "rental_process",
    "frequently_asked_questions": "faq",
    "viewing_policy": "viewing_policy",
    "documentation_requirements": "documentation_requirements",
}


def _clean_markdown(text: str) -> str:
    """Remove heavy markdown syntax, keeping readable prose and structure."""
    # Remove HTML comments and tags
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_company_documents() -> List[Document]:
    """Load all markdown documents from docs/ and return one Document per file."""
    docs_dir = _docs_path()
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    docs: List[Document] = []
    for md_file in sorted(docs_dir.glob("*.md")):
        if md_file.stem in (".gitkeep", "AI_EVALUATION_REPORT"):
            continue
        # Also ensure only company knowledge docs or files in DOCTYPE_MAP are processed
        if md_file.stem not in _DOCTYPE_MAP:
            continue
        raw_text = md_file.read_text(encoding="utf-8")
        cleaned = _clean_markdown(raw_text)
        if not cleaned:
            continue

        doc_type = _DOCTYPE_MAP.get(md_file.stem, md_file.stem)
        docs.append(
            Document(
                text=cleaned,
                metadata={
                    "source": f"docs/{md_file.name}",
                    "doc_type": doc_type,
                    "property_id": None,
                    "location": None,
                    "transaction_type": None,
                },
            )
        )
    return docs


# ---------------------------------------------------------------------------
# Combined loader
# ---------------------------------------------------------------------------

def load_all_documents() -> List[Document]:
    """Load property records and company documents and return them together."""
    property_docs = load_property_documents()
    company_docs = load_company_documents()
    return property_docs + company_docs
